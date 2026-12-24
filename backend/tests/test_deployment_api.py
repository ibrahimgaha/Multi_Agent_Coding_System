import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.task_store import TaskError
from app.services.tasks import TaskService


def test_deployment_endpoints_require_a_workspace_key_and_explicit_payload():
    task_id = uuid4()
    with TestClient(create_app(Settings())) as client:
        resume = AsyncMock(return_value={
            "task_id": task_id, "thread_id": "thread", "user_id": "owner",
            "original_request": "Change", "current_status": "completed", "current_step": "report",
        })
        client.app.state.tasks.resume = resume
        path = f"/api/v1/tasks/{task_id}"
        headers = {"X-Workspace-Key": "a" * 64}
        assert client.post(path + "/deploy", json={}).status_code == 401
        assert client.post(path + "/deploy", headers=headers, json={}).status_code == 422
        body = {"branch": "feature", "snapshot_digest": "a" * 64}
        assert client.post(path + "/deploy", headers=headers, json=body).status_code == 200
        assert resume.await_args.args[2:] == ("deploy", {"action": "deploy", "approval": body})
        assert client.post(path + "/reject-deployment", headers=headers).status_code == 200
        assert resume.await_args.args[2:] == ("reject_deployment", {"action": "reject"})


def test_resume_checks_transition_branch_and_review_digest(monkeypatch):
    async def run():
        service = TaskService(Settings())
        digest = "a" * 64
        snapshot = SimpleNamespace(
            values={"current_status": "awaiting_commit_approval",
                    "execution": {"snapshot_digest": digest}},
            next=("commit_approval",),
        )

        class Store:
            find = AsyncMock(return_value={"thread_id": "thread", "stopped_at": None})
            record_status = AsyncMock()

            @asynccontextmanager
            async def lock_task(self, task_id):
                yield

        service.store = Store()
        graph = SimpleNamespace(aget_state=AsyncMock(return_value=snapshot))
        monkeypatch.setattr(service, "ready", AsyncMock(return_value=graph))
        invoke = AsyncMock(return_value="result")
        monkeypatch.setattr(service, "invoke", invoke)
        task_id = uuid4()
        with pytest.raises(TaskError) as exc:
            await service.resume(task_id, "owner", "approve", True)
        assert exc.value.status == 409
        for branch, supplied, status in (("main", digest, 422), ("feature", "b" * 64, 409)):
            with pytest.raises(TaskError) as exc:
                await service.resume(task_id, "owner", "deploy", {
                    "action": "deploy", "approval": {"branch": branch, "snapshot_digest": supplied},
                })
            assert exc.value.status == status
        invoke.assert_not_awaited()
        assert await service.resume(task_id, "owner", "deploy", {
            "action": "deploy", "approval": {"branch": "feature", "snapshot_digest": digest},
        }) == "result"
        service.store.record_status.assert_awaited_once_with(task_id, "committing")

    asyncio.run(run())
