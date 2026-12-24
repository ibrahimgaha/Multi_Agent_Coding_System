import asyncio
import os
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from redis.exceptions import RedisError
from test_orchestration import StubProvider

from app.core.config import Settings
from app.main import create_app
from app.schemas.tasks import CreateTask
from app.services.task_cancellation import TaskStopped, cancellation_key, run_cancellable
from app.services.task_store import TaskError
from app.services.tasks import TaskService


class FakeRedis:
    def __init__(self, *, unavailable=False):
        self.cancelled = False
        self.unavailable = unavailable

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def exists(self, key):
        if self.unavailable:
            raise RedisError("unavailable")
        return self.cancelled


def test_worker_cancellation_and_unavailable_signal(monkeypatch):
    async def run():
        redis = FakeRedis()
        monkeypatch.setattr("app.services.task_cancellation.Redis.from_url", lambda *a, **kw: redis)
        started, cleaned = asyncio.Event(), asyncio.Event()

        async def work():
            started.set()
            try:
                await asyncio.sleep(30)
            finally:
                cleaned.set()

        task_id = uuid4()
        assert cancellation_key(task_id).endswith(str(task_id))
        running = asyncio.create_task(run_cancellable(task_id, Settings(), work()))
        await started.wait()
        redis.cancelled = True
        with pytest.raises(TaskStopped):
            await asyncio.wait_for(running, 3)
        assert cleaned.is_set()

        redis.unavailable = True
        from app.services.workspace import WorkspaceError

        with pytest.raises(WorkspaceError, match="unavailable"):
            await run_cancellable(uuid4(), Settings(), asyncio.sleep(30))

    asyncio.run(run())


def test_controls_require_workspace_key():
    with TestClient(create_app(Settings())) as client:
        task_id = uuid4()
        assert client.post(f"/api/v1/tasks/{task_id}/stop").status_code == 401
        assert client.delete(f"/api/v1/tasks/{task_id}").status_code == 401


@pytest.mark.skipif(
    not (os.getenv("TEST_DATABASE_URL") and os.getenv("TEST_REDIS_URL")),
    reason="Requires disposable PostgreSQL and Redis",
)
def test_stop_running_task_and_delete_history():
    async def run():
        service = TaskService(Settings(
            database_url=os.environ["TEST_DATABASE_URL"], redis_url=os.environ["TEST_REDIS_URL"]
        ))
        service.provider = StubProvider()
        started, cleaned = asyncio.Event(), asyncio.Event()

        class BlockingAgent:
            async def analyze(self, request):
                started.set()
                try:
                    await asyncio.sleep(30)
                finally:
                    cleaned.set()

        service.agent = BlockingAgent()
        try:
            task = await service.create(CreateTask(request="Fix API"), "owner")
            task = await service.resume(task.task_id, "owner", "chat", "Return 404")
            running = asyncio.create_task(service.resume(task.task_id, "owner", "approve", True))
            await asyncio.wait_for(started.wait(), 10)
            with pytest.raises(TaskError) as exc:
                await service.stop(task.task_id, "other")
            assert exc.value.status == 404
            with pytest.raises(TaskError) as exc:
                await service.delete(task.task_id, "owner")
            assert exc.value.status == 409
            await service.stop(task.task_id, "owner")
            result = await asyncio.wait_for(running, 10)
            assert result.current_status == "stopped"
            assert cleaned.is_set()
            assert (await service.get(task.task_id, "owner")).current_status == "stopped"
            with pytest.raises(TaskError) as exc:
                await service.resume(task.task_id, "owner", "approve", True)
            assert exc.value.status == 409
            with pytest.raises(TaskError) as exc:
                await service.delete(task.task_id, "other")
            assert exc.value.status == 404
            await service.delete(task.task_id, "owner")
            assert task.task_id not in await service.store.list_ids("owner")
            async with service.store.connection() as conn:
                for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes"):
                    cursor = await conn.execute(
                        f"SELECT count(*) AS count FROM {table} WHERE thread_id = %s",
                        (task.thread_id,),
                    )
                    assert (await cursor.fetchone())["count"] == 0
            with pytest.raises(TaskError) as exc:
                await service.get(task.task_id, "owner")
            assert exc.value.status == 404
        finally:
            await service.store.close()

    asyncio.run(run())


@pytest.mark.skipif(
    not (os.getenv("TEST_DATABASE_URL") and os.getenv("TEST_REDIS_URL")),
    reason="Requires disposable PostgreSQL and Redis",
)
def test_controls_api_for_paused_task(monkeypatch):
    monkeypatch.setattr("app.services.tasks.ModelProvider", lambda settings: StubProvider())
    settings = Settings(
        database_url=os.environ["TEST_DATABASE_URL"], redis_url=os.environ["TEST_REDIS_URL"]
    )
    owner = {"X-Workspace-Key": "a" * 64}
    other = {"X-Workspace-Key": "b" * 64}
    with TestClient(create_app(settings)) as client:
        response = client.post("/api/v1/tasks", headers=owner, json={"request": "Fix API"})
        assert response.status_code == 201
        task_id = response.json()["task_id"]
        path = f"/api/v1/tasks/{task_id}"
        assert client.post(path + "/stop", headers=other).status_code == 404
        assert client.delete(path, headers=other).status_code == 404

        async def unavailable(*args):
            raise RedisError("unavailable")

        with monkeypatch.context() as patch:
            patch.setattr("app.services.tasks.signal_stop", unavailable)
            assert client.post(path + "/stop", headers=owner).status_code == 503
            status = client.get(path, headers=owner).json()["current_status"]
            assert status == "awaiting_clarification"

        assert client.post(path + "/stop", headers=owner).status_code == 204
        assert client.get(path, headers=owner).json()["current_status"] == "stopped"
        assert client.post(path + "/approve", headers=owner).status_code == 409
        assert client.delete(path, headers=owner).status_code == 204
        assert client.get(path, headers=owner).status_code == 404
