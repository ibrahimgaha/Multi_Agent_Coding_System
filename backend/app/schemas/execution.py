from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.schemas.llm import LLMRequestReport
from app.schemas.tasks import Plan


class FileEdit(BaseModel):
    path: str = Field(min_length=1, max_length=300)
    operation: Literal["create", "modify", "delete"]
    content: str = Field(max_length=100_000)


class EditBatch(BaseModel):
    edits: list[FileEdit] = Field(max_length=20)
    summary: str = Field(max_length=2000)
    implementation_tasks: list[str] = Field(min_length=1, max_length=12)


class TextPatch(BaseModel):
    path: str = Field(min_length=1, max_length=300)
    before: str = Field(min_length=1, max_length=30_000)
    after: str = Field(max_length=30_000)


class TargetedBatch(BaseModel):
    patches: list[TextPatch] = Field(max_length=20)
    file_edits: list[FileEdit] = Field(max_length=20)
    summary: str = Field(max_length=2000)
    implementation_tasks: list[str] = Field(min_length=1, max_length=12)


class FileSelection(BaseModel):
    paths: list[str] = Field(max_length=12)


class GeneratedTest(BaseModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,60}$")
    content: str = Field(max_length=100_000)


class TestAdditions(BaseModel):
    tests: list[GeneratedTest] = Field(max_length=10)
    summary: str = Field(max_length=2000)


class TestReport(BaseModel):
    command: list[str] = Field(default_factory=list)
    exit_code: int | None
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.exit_code == 0 and not self.timed_out and self.error is None


class Finding(BaseModel):
    severity: Literal["critical", "high", "medium", "low", "info"]
    path: str
    description: str


class Review(BaseModel):
    findings: list[Finding] = Field(max_length=50)
    summary: str = Field(max_length=3000)


class WorkerRequest(BaseModel):
    operation: Literal["develop", "test", "review"]
    task_id: UUID
    request: str
    plan: Plan
    allowed_deletions: list[str] = Field(default_factory=list, max_length=20)
    feedback: str = Field(default="", max_length=16000)
    issued_at: int = 0
    signature: str = ""


class WorkerResult(BaseModel):
    operation: Literal["develop", "test", "review"]
    task_id: UUID
    summary: str = ""
    changed_files: list[str] = Field(default_factory=list)
    implementation_tasks: list[str] = Field(default_factory=list)
    test: TestReport | None = None
    review: Review | None = None
    token_usage: dict[str, int] = Field(default_factory=dict)
    llm_requests: list[LLMRequestReport] = Field(default_factory=list)


class ExecutionEvent(BaseModel):
    agent: str
    status: str
    timestamp: datetime
    duration_seconds: float
    result: WorkerResult | None = None
    error: str | None = None
    llm_requests: list[LLMRequestReport] = Field(default_factory=list)


class DeploymentApproval(BaseModel):
    branch: str = Field(min_length=1, max_length=200)
    snapshot_digest: str = Field(pattern=r"^[0-9a-f]{64}$")


class DeploymentReport(BaseModel):
    status: Literal["approved", "prepared", "deployed", "rejected", "failed", "uncertain"]
    branch: str | None = None
    commit: str | None = None
    url: str | None = None
    error: str | None = None
    checkout_id: UUID | None = None


class ExecutionReport(BaseModel):
    workspace_id: UUID
    branch: str | None = None
    commit: str | None = None
    git_note: str | None = None
    deployment: DeploymentReport | None = None
    changed_files: list[str] = Field(default_factory=list)
    diff: str = ""
    snapshot_digest: str = ""
    repair_attempts: int = 0
    repair_signatures: list[str] = Field(default_factory=list)
    history: list[ExecutionEvent] = Field(default_factory=list)
    started_at: datetime
    finished_at: datetime | None = None
