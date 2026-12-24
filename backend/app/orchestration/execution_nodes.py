import asyncio
import hashlib
import json
import logging
import time
from datetime import UTC, datetime

from langgraph.graph import END
from langgraph.types import interrupt

from app.schemas.execution import ExecutionEvent, ExecutionReport
from app.services.execution import ExecutionService
from app.services.worker_client import WorkerUnavailable
from app.services.workspace import WorkspaceError

logger = logging.getLogger(__name__)


def test_feedback(report) -> str:
    def excerpt(text):
        if len(text) <= 2400:
            return text
        return text[:600] + "\n[output shortened]\n" + text[-1800:]

    return json.dumps({
        "command": report.command, "exit_code": report.exit_code,
        "timed_out": report.timed_out, "error": report.error,
        "stdout": excerpt(report.stdout), "stderr": excerpt(report.stderr),
    }, ensure_ascii=False)


async def finish_blocking(function, *args):
    """Keep the task lock until an already-started filesystem operation finishes."""
    work = asyncio.create_task(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        await work
        raise


def install_execution(graph, service: ExecutionService, max_repairs: int):
    def report_of(state):
        return ExecutionReport.model_validate(state["execution"])

    def update(report, **values):
        return {"execution": report.model_dump(mode="json"), **values}

    def fail(report, message):
        report.finished_at = datetime.now(UTC)
        return update(report, current_status="failed", error=message)

    async def inspect(state):
        try:
            report = await finish_blocking(
                service.prepare, state["task_id"], state.get("allowed_deletions", [])
            )
            return update(report, current_status="developing", current_step="develop")
        except (WorkspaceError, OSError) as exc:
            return {
                "current_status": "failed",
                "current_step": "inspect",
                "error": str(exc)
                if isinstance(exc, WorkspaceError)
                else "Workspace preparation failed.",
            }

    async def worker(state, operation, next_status, next_step):
        report = report_of(state)
        start = time.monotonic()
        try:
            result = await service.run(operation, state, state.get("feedback", ""))
            previous_digest = report.snapshot_digest
            await finish_blocking(service.refresh, state["task_id"], report)
            if operation == "develop" and (
                not report.changed_files
                or (previous_digest and previous_digest == report.snapshot_digest)
            ):
                report.history.append(ExecutionEvent(
                    agent=operation, status="failed", timestamp=datetime.now(UTC),
                    duration_seconds=time.monotonic() - start, result=result,
                    error="Development produced no workspace changes.",
                    llm_requests=result.llm_requests,
                ))
                return fail(report, "Development produced no workspace changes. "
                            "The task cannot be verified as completed.")
            report.history.append(
                ExecutionEvent(
                    agent=operation,
                    status="completed",
                    timestamp=datetime.now(UTC),
                    duration_seconds=time.monotonic() - start,
                    result=result,
                    llm_requests=result.llm_requests,
                )
            )
            usage = state.get("token_usage", {}).copy()
            for key, value in result.token_usage.items():
                usage[key] = usage.get(key, 0) + value
            return update(
                report, current_status=next_status, current_step=next_step, token_usage=usage
            )
        except (WorkerUnavailable, WorkspaceError, OSError) as exc:
            message = (
                str(exc)
                if isinstance(exc, (WorkerUnavailable, WorkspaceError))
                else ("Workspace operation failed.")
            )
            report.history.append(
                ExecutionEvent(
                    agent=operation,
                    status="failed",
                    timestamp=datetime.now(UTC),
                    duration_seconds=time.monotonic() - start,
                    error=message,
                    llm_requests=exc.diagnostics if isinstance(exc, WorkerUnavailable) else [],
                )
            )
            return fail(report, message)

    async def develop(state):
        return await worker(state, "develop", "testing", "test")

    async def test(state):
        result = await worker(state, "test", "reviewing", "review")
        if result["current_status"] == "failed":
            return result
        report = ExecutionReport.model_validate(result["execution"])
        test_result = report.history[-1].result
        if not test_result or not test_result.test:
            return fail(report, "Testing Agent did not return a test report.")
        if test_result.test.command[:3] != ["python", "-m", "pytest"]:
            return fail(report, "Testing Agent did not confirm that pytest was executed.")
        if not test_result.test.passed:
            result.update(
                current_status="repairing",
                current_step="repair",
                feedback=test_feedback(test_result.test),
            )
        return result

    async def review(state):
        result = await worker(state, "review", "awaiting_commit_approval", "commit_approval")
        if result["current_status"] == "failed":
            return result
        report = ExecutionReport.model_validate(result["execution"])
        review_result = report.history[-1].result
        if not review_result or not review_result.review:
            return fail(report, "Code Review Agent did not return a review.")
        if any(f.severity == "critical" for f in review_result.review.findings):
            result.update(
                current_status="repairing",
                current_step="repair",
                feedback=review_result.review.model_dump_json()[:16000],
            )
        elif not report.branch or not report.changed_files:
            report.finished_at = datetime.now(UTC)
            result = update(report, current_status="completed", current_step="report")
        return result

    def route_review(state):
        return {
            "failed": "end",
            "repairing": "repair",
            "completed": "end",
            "awaiting_commit_approval": "approval",
        }[state["current_status"]]

    def repair(state):
        report = report_of(state)
        if report.repair_attempts >= max_repairs:
            return fail(
                report, "Repair limit reached with unresolved failures or critical findings."
            )
        signature = hashlib.sha256(json.dumps(
            [report.snapshot_digest, " ".join(state.get("feedback", "").split())],
            ensure_ascii=False,
        ).encode()).hexdigest()
        if signature in report.repair_signatures:
            return fail(report, "The same failure and workspace state already triggered a repair. "
                        "Stopping to avoid repeating an identical attempt.")
        report.repair_signatures.append(signature)
        report.repair_attempts += 1
        return update(report, current_status="developing", current_step="develop")

    def approval(state):
        report = report_of(state)
        approved = interrupt(
            {
                "type": "commit_approval",
                "changed_files": report.changed_files,
                "branch": report.branch,
                "diff": report.diff,
            }
        )
        return {"commit_approved": approved is True, "current_step": "commit"}

    async def commit(state):
        report = report_of(state)
        if not state.get("commit_approved"):
            report.git_note = "Commit declined. Changes remain in the isolated workspace."
        else:
            try:
                report.commit = await finish_blocking(
                    service.commit, state["task_id"], report.snapshot_digest
                )
            except WorkspaceError as exc:
                return fail(report, str(exc))
        report.finished_at = datetime.now(UTC)
        return update(report, current_status="completed", current_step="report")

    for name, node in (
        ("inspect", inspect),
        ("develop", develop),
        ("test", test),
        ("review", review),
        ("repair", repair),
        ("commit_approval", approval),
        ("commit", commit),
    ):
        graph.add_node(name, node)
    graph.add_conditional_edges(
        "inspect",
        lambda s: "develop" if s["current_status"] == "developing" else "end",
        {"develop": "develop", "end": END},
    )
    graph.add_conditional_edges(
        "develop",
        lambda s: "test" if s["current_status"] == "testing" else "end",
        {"test": "test", "end": END},
    )
    graph.add_conditional_edges(
        "test",
        lambda s: {"failed": "end", "repairing": "repair", "reviewing": "review"}[
            s["current_status"]
        ],
        {"end": END, "repair": "repair", "review": "review"},
    )
    graph.add_conditional_edges(
        "review", route_review, {"end": END, "repair": "repair", "approval": "commit_approval"}
    )
    graph.add_conditional_edges(
        "repair",
        lambda s: "end" if s["current_status"] == "failed" else "develop",
        {"end": END, "develop": "develop"},
    )
    graph.add_edge("commit_approval", "commit")
    graph.add_edge("commit", END)
