import asyncio
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from test_orchestration import StubProvider, initial_state

from app.orchestration.graph import build_graph
from app.schemas.execution import DeploymentReport, ExecutionReport, Finding, Review, WorkerResult
from app.schemas.execution import TestReport as PytestResult
from app.schemas.tasks import AgentResult, Analysis


class AnalysisAgent:
    async def analyze(self, request):
        return AgentResult(
            task_id=str(request.task_id),
            analysis=Analysis(approach="Analyze", affected_areas=[], risks=[], verification=[]),
        )


class RoutingService:
    """Deterministic boundary for testing graph routing, without external services."""

    def __init__(self, fail_tests=0, critical=False, missing_test_command=False):
        self.fail_tests = fail_tests
        self.critical = critical
        self.missing_test_command = missing_test_command
        self.calls = []
        self.commits = 0
        self.preparations = 0

    def prepare(self, task_id, deletions):
        return ExecutionReport(
            workspace_id=task_id, started_at=datetime.now(UTC)
        )

    async def run(self, operation, state, feedback=""):
        self.calls.append(operation)
        if operation == "test":
            failed = self.fail_tests > 0
            self.fail_tests -= 1
            return WorkerResult(
                operation=operation,
                task_id=state["task_id"],
                test=PytestResult(
                    command=[] if self.missing_test_command else [
                        "python", "-m", "pytest", "-q", "test_example.py"
                    ],
                    exit_code=int(failed),
                    stdout="pytest output",
                    stderr="",
                    duration_seconds=0.1,
                    timed_out=False,
                ),
            )
        if operation == "review":
            findings = (
                [Finding(severity="critical", path="module.py", description="Bug")]
                if (self.critical)
                else []
            )
            return WorkerResult(
                operation=operation,
                task_id=state["task_id"],
                review=Review(findings=findings, summary="Reviewed"),
            )
        return WorkerResult(operation=operation, task_id=state["task_id"], summary="Edited")

    def refresh(self, task_id, report):
        report.changed_files = ["module.py"]
        report.diff = "+ value = 2"
        report.snapshot_digest = f"{self.calls.count('develop'):064x}"

    def prepare_deployment(self, task_id, report, branch):
        self.preparations += 1
        return DeploymentReport(
            status="prepared", branch=branch, commit="abc123", checkout_id=uuid4()
        )

    def push_deployment(self, task_id, report):
        self.commits += 1
        return report.deployment.model_copy(update={
            "status": "deployed", "url": "https://github.com/example/repo/tree/feature",
        })


async def start(service, limit):
    graph = build_graph(StubProvider(), AnalysisAgent(), InMemorySaver(), 3, service, limit)
    state = initial_state()
    config = {"configurable": {"thread_id": state["thread_id"]}}
    await graph.ainvoke(state, config)
    await graph.ainvoke(Command(resume="Return 404"), config)
    result = await graph.ainvoke(Command(resume=True), config)
    return graph, config, result


def test_repair_then_review_and_commit_approval():
    async def run():
        service = RoutingService(fail_tests=1)
        graph, config, result = await start(service, 3)
        assert result["current_status"] == "awaiting_commit_approval"
        assert service.calls == ["develop", "test", "develop", "test", "review"]
        assert result["execution"]["repair_attempts"] == 1
        assert service.commits == 0
        assert (await graph.aget_state(config)).next == ("commit_approval",)
        final = await graph.ainvoke(Command(resume={
            "action": "deploy", "approval": {
                "branch": "feature", "snapshot_digest": result["execution"]["snapshot_digest"],
            },
        }), config)
        assert final["current_status"] == "completed"
        assert final["execution"]["commit"] == "abc123"
        assert service.commits == 1

    asyncio.run(run())


def test_failed_tests_and_critical_reviews_are_bounded():
    async def run():
        for service in (RoutingService(fail_tests=9), RoutingService(critical=True)):
            _, _, result = await start(service, 2)
            assert result["current_status"] == "failed"
            assert result["execution"]["repair_attempts"] == 2
            assert service.commits == 0
            assert service.calls.count("develop") == 3

    asyncio.run(run())


def test_repeated_workspace_and_failure_do_not_trigger_another_repair():
    class CyclingService(RoutingService):
        def refresh(self, task_id, report):
            super().refresh(task_id, report)
            report.snapshot_digest = ("a", "b")[(self.calls.count("develop") - 1) % 2]

    service = CyclingService(fail_tests=9)
    _, _, result = asyncio.run(start(service, 3))
    assert result["current_status"] == "failed"
    assert "identical attempt" in result["error"]
    assert result["execution"]["repair_attempts"] == 2
    assert service.calls.count("develop") == 3


def test_declining_commit_preserves_changes():
    async def run():
        service = RoutingService()
        graph, config, _ = await start(service, 0)
        result = await graph.ainvoke(Command(resume={"action": "reject"}), config)
        assert result["current_status"] == "rejected"
        assert result["execution"]["commit"] is None
        assert service.commits == 0

    asyncio.run(run())


@pytest.mark.parametrize("decision", [
    True,
    {"action": "deploy", "approval": {"branch": "main", "snapshot_digest": "a" * 64}},
    {"action": "deploy", "approval": {"branch": "feature", "snapshot_digest": "a" * 64}},
])
def test_invalid_or_stale_approval_never_prepares_or_pushes(decision):
    async def run():
        service = RoutingService()
        graph, config, _ = await start(service, 0)
        result = await graph.ainvoke(Command(resume=decision), config)
        assert result["current_status"] == "failed"
        assert service.preparations == service.commits == 0

    asyncio.run(run())


def test_task_fails_if_pytest_was_not_confirmed():
    _, _, result = asyncio.run(start(RoutingService(missing_test_command=True), 1))
    assert result["current_status"] == "failed"
    assert "did not confirm that pytest was executed" in result["error"]
