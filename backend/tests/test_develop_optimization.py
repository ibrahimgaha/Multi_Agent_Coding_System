import asyncio
import hashlib
import os
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from redis.asyncio import Redis
from test_execution_graph import RoutingService, start
from test_groq_budget import FakeChat, api_error, make_worker, settings

from app.schemas.execution import EditBatch, FileSelection
from app.services.llm import ModelProvider, ProviderUnavailable
from app.services.source_selection import expand_selection, new_files_only, rank_sources
from app.services.token_budget import (
    edit_output_estimate,
    output_allowance,
    reserve_tokens,
    settle_tokens,
)
from app.services.workspace import WorkspaceError


def test_new_task_avoids_unrelated_repository_context(tmp_path):
    _, workspace, _ = make_worker(tmp_path, 70)
    request = "Create calculator.py and tests/test_calculator.py for add and subtract."
    assert new_files_only(request, workspace.files())
    assert not new_files_only("Update module_0.py", workspace.files())


def test_rank_and_retain_local_dependencies(tmp_path):
    _, workspace, _ = make_worker(tmp_path, 1)
    from app.schemas.execution import FileEdit

    workspace.apply([
        FileEdit(path="calculator.py", operation="create", content="from arithmetic import add\n"),
        FileEdit(path="arithmetic.py", operation="create", content="def add(a, b): return a+b\n"),
        FileEdit(path="unrelated.py", operation="create", content="def other(): pass\n"),
    ], [])
    ranked, explicit, dependencies = rank_sources(
        workspace, workspace.files(), "Update calculator.py"
    )
    assert ranked[0] == "calculator.py"
    assert "unrelated.py" not in ranked
    assert expand_selection(["calculator.py"], explicit, dependencies, 3) == [
        "calculator.py", "arithmetic.py"
    ]
    with pytest.raises(WorkspaceError, match="exceeds"):
        expand_selection(["calculator.py"], explicit, dependencies, 1)


def test_edit_output_reservation_is_capped_independently_of_source():
    config = settings()
    assert edit_output_estimate({"a.py": "x" * 1000}) > edit_output_estimate({"a.py": "x"})
    assert output_allowance(config, EditBatch, {"contents": {}}) == 2048
    assert output_allowance(config, EditBatch, {"contents": {"a.py": "x" * 50000}}) == 2048


def test_daily_quota_is_not_retried(monkeypatch):
    provider = ModelProvider(settings())
    chat = FakeChat([api_error(429, "Requests per day quota exhausted", {"retry-after": "30"})])
    monkeypatch.setattr(provider, "_chat_model", lambda: chat)
    sleep = AsyncMock()
    monkeypatch.setattr("app.services.llm.asyncio.sleep", sleep)
    with pytest.raises(ProviderUnavailable, match="requests per day"):
        asyncio.run(provider.structured(FileSelection, "Select", {}))
    assert len(chat.calls) == 1
    sleep.assert_not_awaited()


def test_shared_budget_rechecks_after_early_wakeup(monkeypatch):
    provider = ModelProvider(settings())
    chat = FakeChat([FileSelection(paths=[])])
    monkeypatch.setattr(provider, "_chat_model", lambda: chat)

    @asynccontextmanager
    async def slot():
        yield object(), "test-key"

    reserve = AsyncMock(side_effect=[(None, 0.01), (None, 0.01), ("reservation", 0)])
    monkeypatch.setattr(provider, "_groq_slot", slot)
    monkeypatch.setattr("app.services.llm.reserve_tokens", reserve)
    monkeypatch.setattr("app.services.llm.settle_tokens", AsyncMock())
    sleep = AsyncMock()
    monkeypatch.setattr("app.services.llm.asyncio.sleep", sleep)
    result, _ = asyncio.run(provider.structured(FileSelection, "Select", {}))
    assert result.paths == []
    assert reserve.await_count == 3
    assert sleep.await_count == 2
    assert len(chat.calls) == 1


def test_no_workspace_changes_cannot_complete():
    class NoChanges(RoutingService):
        def refresh(self, task_id, report):
            report.changed_files = []

    service = NoChanges()
    _, _, result = asyncio.run(start(service, 1))
    assert result["current_status"] == "failed"
    assert "no workspace changes" in result["error"]
    assert service.calls == ["develop"]


@pytest.mark.skipif(not os.getenv("TEST_REDIS_URL"), reason="Requires disposable Redis key")
def test_shared_rolling_reservations():
    async def run():
        key = "test:groq:tokens:" + uuid4().hex
        async with Redis.from_url(os.environ["TEST_REDIS_URL"]) as redis:
            try:
                first, _ = await reserve_tokens(redis, key, 600, 1000)
                second, delay = await reserve_tokens(redis, key, 500, 1000)
                assert first and second is None and 0 < delay <= 60
                await settle_tokens(redis, key, first, 300)
                second, _ = await reserve_tokens(redis, key, 500, 1000)
                assert second
            finally:
                await redis.delete(key)

    asyncio.run(run())


@pytest.mark.skipif(not os.getenv("TEST_REDIS_URL"), reason="Requires disposable Redis key")
def test_concurrent_providers_share_the_request_slot(monkeypatch):
    async def run():
        config = settings(groq_redis_lock=True, redis_url=os.environ["TEST_REDIS_URL"])
        config = config.model_copy(update={"llm_model": "test-" + uuid4().hex})
        providers = [ModelProvider(config), ModelProvider(config)]
        active = maximum = 0

        class Chat:
            def with_structured_output(self, schema, **kwargs):
                return self

            async def ainvoke(self, messages):
                nonlocal active, maximum
                active += 1
                maximum = max(maximum, active)
                await asyncio.sleep(0.05)
                active -= 1
                return {"parsed": FileSelection(paths=[]),
                        "raw": SimpleNamespace(usage_metadata={"total_tokens": 20})}

        for provider in providers:
            monkeypatch.setattr(provider, "_chat_model", Chat)
        digest = hashlib.sha256(("test-key:" + config.llm_model).encode()).hexdigest()
        async with Redis.from_url(config.redis_url) as redis:
            try:
                await asyncio.gather(*(
                    p.structured(FileSelection, "Select", {}) for p in providers
                ))
                assert maximum == 1
                assert await redis.zcard("groq:tokens:" + digest) == 2
            finally:
                await redis.delete("groq:tokens:" + digest, "groq:request:" + digest)

    asyncio.run(run())
