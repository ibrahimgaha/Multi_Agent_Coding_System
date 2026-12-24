"""Opt-in integration test. TEST_DATABASE_URL must point to a disposable PostgreSQL database."""

import asyncio
import os

import pytest
from fastapi.testclient import TestClient
from test_orchestration import StubProvider

from app.core.config import Settings
from app.main import create_app
from app.schemas.tasks import AgentResult, Analysis
from app.services.task_store import TaskStore

pytestmark = pytest.mark.skipif(
    not os.getenv("TEST_DATABASE_URL"), reason="Requires a disposable PostgreSQL database"
)


class StubAgent:
    async def analyze(self, request):
        return AgentResult(
            task_id=str(request.task_id),
            analysis=Analysis(
                approach="Test analysis", affected_areas=["API"], risks=[], verification=["Test"]
            ),
        )


def test_parallel_checkpoint_initialization():
    async def run():
        settings = Settings(database_url=os.environ["TEST_DATABASE_URL"])
        stores = [TaskStore(settings), TaskStore(settings)]
        try:
            async with asyncio.timeout(60):
                await asyncio.gather(*(store.ensure() for store in stores))
            assert all(store.saver is not None for store in stores)
        finally:
            await asyncio.gather(*(store.close() for store in stores))

    asyncio.run(run())


def test_execution_commit_approval_survives_restart():
    from langgraph.types import Command
    from test_execution_graph import AnalysisAgent, RoutingService
    from test_orchestration import initial_state

    from app.orchestration.graph import build_graph

    async def run():
        settings = Settings(database_url=os.environ["TEST_DATABASE_URL"])
        store = TaskStore(settings)
        state = initial_state()
        config = {"configurable": {"thread_id": state["thread_id"]}}
        try:
            graph = build_graph(
                StubProvider(),
                AnalysisAgent(),
                await store.ensure(),
                3,
                RoutingService(fail_tests=1),
                2,
            )
            await graph.ainvoke(state, config, durability="sync")
            await graph.ainvoke(Command(resume="Return 404"), config, durability="sync")
            result = await graph.ainvoke(Command(resume=True), config, durability="sync")
            assert result["current_status"] == "awaiting_commit_approval"
        finally:
            await store.close()
        reopened = TaskStore(settings)
        try:
            graph = build_graph(
                StubProvider(), AnalysisAgent(), await reopened.ensure(), 3, RoutingService(), 2
            )
            result = await graph.ainvoke(Command(resume={
                "action": "deploy", "approval": {
                    "branch": "feature", "snapshot_digest": result["execution"]["snapshot_digest"],
                },
            }), config, durability="sync")
            assert result["current_status"] == "completed"
            assert result["execution"]["repair_attempts"] == 1
            assert result["execution"]["commit"] == "abc123"
        finally:
            await reopened.close()

    asyncio.run(run())


def test_postgres_api_resume_and_user_isolation(monkeypatch):
    monkeypatch.setattr("app.services.tasks.ModelProvider", lambda settings: StubProvider())
    monkeypatch.setattr("app.services.tasks.DevelopmentClient", lambda settings: StubAgent())
    settings = Settings(database_url=os.environ["TEST_DATABASE_URL"])
    owner = {"X-Workspace-Key": "a" * 64}
    other = {"X-Workspace-Key": "b" * 64}
    with TestClient(create_app(settings)) as client:
        response = client.post("/api/v1/tasks", headers=owner, json={"request": "Fix API"})
        assert response.status_code == 201, response.text
        task = response.json()
        task_id = task["task_id"]
        assert task["current_status"] == "awaiting_clarification"
        assert client.get(f"/api/v1/tasks/{task_id}", headers=other).status_code == 404
        assert client.get("/api/v1/tasks", headers=other).json() == []
        response = client.post(
            "/api/v1/chat",
            headers=owner,
            json={"task_id": task_id, "message": "Return 404 for missing IDs"},
        )
        assert response.json()["current_status"] == "awaiting_approval"
        assert client.get(f"/api/v1/tasks/{task_id}/plan", headers=owner).status_code == 200

    # New application and pool, same persisted checkpoint.
    with TestClient(create_app(settings)) as client:
        response = client.post(f"/api/v1/tasks/{task_id}/approve", headers=owner)
        assert response.status_code == 200, response.text
        assert response.json()["current_status"] == "completed"
        assert response.json()["agent_results"][0]["analysis"]["approach"] == "Test analysis"
        assert client.post(f"/api/v1/tasks/{task_id}/approve", headers=owner).status_code == 409
        assert client.post(f"/api/v1/tasks/{task_id}/reject", headers=other).status_code == 404
