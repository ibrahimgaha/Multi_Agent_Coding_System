from datetime import UTC, datetime
from uuid import UUID

from app.core.config import Settings
from app.schemas.execution import ExecutionReport, WorkerRequest
from app.schemas.tasks import Plan
from app.services.worker_client import WorkerClient
from app.services.workspace import Workspace, WorkspaceError, safe_relative


class ExecutionService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = WorkerClient(settings)

    def workspace(self, task_id: str) -> Workspace:
        return Workspace(self.settings.workspace_root, UUID(task_id))

    def prepare(self, task_id: str, deletions: list[str]) -> ExecutionReport:
        s = self.settings
        if not s.repository_root or not s.repository_root.is_absolute():
            raise WorkspaceError("Configure an absolute REPOSITORY_ROOT for execution.")
        if not s.sandbox_token or not s.sandbox_token.get_secret_value():
            raise WorkspaceError("Configure SANDBOX_TOKEN for execution.")
        for path in deletions:
            safe_relative(path)
        workspace = self.workspace(task_id)
        is_git = workspace.prepare(s.repository_root)
        report = ExecutionReport(workspace_id=task_id, started_at=datetime.now(UTC))
        if is_git:
            report.branch = workspace.init_git(UUID(task_id))
            report.git_note = "Independent task snapshot with a new baseline commit."
        else:
            report.git_note = "Source is not a Git repository. Git commit is unavailable."
        report.snapshot_digest = workspace.digest()
        return report

    async def run(self, operation: str, state: dict, feedback: str = ""):
        request = WorkerRequest(
            operation=operation,
            task_id=state["task_id"],
            request=state["original_request"],
            plan=Plan.model_validate(state["plan"]),
            allowed_deletions=state.get("allowed_deletions", []),
            feedback=feedback[:16000],
        )
        return await self.client.run(request)

    def refresh(self, task_id: str, report: ExecutionReport):
        workspace = self.workspace(task_id)
        report.changed_files, report.diff = workspace.changes()
        report.snapshot_digest = workspace.digest()

    def commit(self, task_id: str, expected_digest: str) -> str:
        workspace = self.workspace(task_id)
        if not expected_digest or workspace.digest() != expected_digest:
            raise WorkspaceError("Workspace changed after review. Commit was not created.")
        return workspace.commit(UUID(task_id))
