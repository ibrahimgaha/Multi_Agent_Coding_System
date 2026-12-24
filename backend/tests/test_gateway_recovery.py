import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from a2a.client.errors import A2AClientHTTPError
from openai import APIConnectionError
from test_groq_budget import FakeChat, api_error, settings
from test_orchestration import StubProvider

from app.core.config import Settings
from app.schemas.execution import FileSelection
from app.schemas.tasks import Assessment, CreateTask
from app.services.a2a_client import fetch_agent_card
from app.services.llm import ModelProvider, ProviderUnavailable
from app.services.task_store import TaskError
from app.services.tasks import TaskService


def test_groq_transient_retry_and_exhaustion(monkeypatch):
    provider = ModelProvider(settings(llm_transient_retries=2))
    chat = FakeChat([api_error(502, "gateway test-key"), api_error(503, "unavailable"),
                     FileSelection(paths=[])])
    sleep = AsyncMock()
    monkeypatch.setattr(provider, "_chat_model", lambda: chat)
    monkeypatch.setattr("app.services.llm.asyncio.sleep", sleep)
    reports = []
    result, _ = asyncio.run(provider.structured(FileSelection, "Select", {}, diagnostics=reports))
    assert result.paths == []
    assert [r.status for r in reports] == [
        "upstream_unavailable", "upstream_unavailable", "completed"
    ]
    assert [call.args[0] for call in sleep.await_args_list] == [0.5, 1.0]
    assert "test-key" not in str(reports)

    chat = FakeChat([api_error(502, "bad gateway")] * 3)
    monkeypatch.setattr(provider, "_chat_model", lambda: chat)
    with pytest.raises(ProviderUnavailable, match="HTTP 502"):
        asyncio.run(provider.structured(FileSelection, "Select", {}))
    assert len(chat.calls) == 3


def test_groq_connection_retry(monkeypatch):
    import httpx

    provider = ModelProvider(settings())
    chat = FakeChat([APIConnectionError(request=httpx.Request("POST", "https://example.com")),
                     FileSelection(paths=[])])
    monkeypatch.setattr(provider, "_chat_model", lambda: chat)
    monkeypatch.setattr("app.services.llm.asyncio.sleep", AsyncMock())
    result, _ = asyncio.run(provider.structured(FileSelection, "Select", {}))
    assert result.paths == []
    assert len(chat.calls) == 2


def test_daily_groq_quota_reports_reset_without_waiting(monkeypatch):
    provider = ModelProvider(settings(groq_max_backoff_seconds=65))
    chat = FakeChat([api_error(429, "Requests per day (RPD): Limit 100, Used 100, Requested 1",
                               {"retry-after": "864"})])
    sleep = AsyncMock()
    monkeypatch.setattr(provider, "_chat_model", lambda: chat)
    monkeypatch.setattr("app.services.llm.asyncio.sleep", sleep)
    with pytest.raises(ProviderUnavailable, match="requests per day.*864 seconds"):
        asyncio.run(provider.structured(FileSelection, "Select", {}))
    assert len(chat.calls) == 1
    sleep.assert_not_awaited()


def test_agent_discovery_retries_only_temporary_errors(monkeypatch):
    card = SimpleNamespace(skills=[])
    discover = AsyncMock(side_effect=[A2AClientHTTPError(503, "unavailable"), card])
    monkeypatch.setattr("app.services.a2a_client.A2ACardResolver",
                        lambda *args: SimpleNamespace(get_agent_card=discover))
    sleep = AsyncMock()
    monkeypatch.setattr("app.services.a2a_client.asyncio.sleep", sleep)
    assert asyncio.run(fetch_agent_card(None, "http://agent", "test")) is card
    assert discover.await_count == 2
    sleep.assert_awaited_once_with(0.5)
    discover.side_effect = A2AClientHTTPError(401, "unauthorized")
    with pytest.raises(A2AClientHTTPError):
        asyncio.run(fetch_agent_card(None, "http://agent", "test"))
    assert discover.await_count == 3


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="Requires disposable PostgreSQL")
def test_concurrent_creation_is_idempotent():
    async def run():
        service = TaskService(Settings(database_url=os.environ["TEST_DATABASE_URL"]))
        entered, release = asyncio.Event(), asyncio.Event()

        class BlockingProvider(StubProvider):
            calls = 0

            async def structured(self, schema, instruction, data):
                if schema is Assessment:
                    self.calls += 1
                    entered.set()
                    await release.wait()
                return await super().structured(schema, instruction, data)

        provider = BlockingProvider()
        service.provider = provider
        key = uuid4()
        first = asyncio.create_task(service.create(CreateTask(request="Fix API"), "owner", key))
        try:
            await asyncio.wait_for(entered.wait(), 10)
            replay = await service.create(CreateTask(request="Fix API"), "owner", key)
            with pytest.raises(TaskError) as exc:
                await service.create(CreateTask(request="Different request"), "owner", key)
            assert exc.value.status == 409
            release.set()
            original = await first
            assert original.task_id == replay.task_id
            assert provider.calls == 1
            assert await service.store.list_ids("owner") == [original.task_id]
            await service.delete(original.task_id, "owner")
        finally:
            release.set()
            await asyncio.gather(first, return_exceptions=True)
            await service.store.close()

    asyncio.run(run())
