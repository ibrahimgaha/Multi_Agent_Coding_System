from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, StringConstraints

RequestText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=12000)
]
Criterion = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]

TaskStatus = Literal[
    "assessing",
    "awaiting_clarification",
    "planning",
    "awaiting_approval",
    "approved",
    "rejected",
    "analyzing",
    "inspecting",
    "developing",
    "testing",
    "reviewing",
    "repairing",
    "awaiting_commit_approval",
    "completed",
    "failed",
    "provider_unavailable",
    "limit_reached",
    "stopped",
    "committing",
]


class PlanStep(BaseModel):
    title: str = Field(min_length=1, max_length=160)
    description: str = Field(min_length=1, max_length=2000)
    expected_outcome: str = Field(min_length=1, max_length=1000)


class Plan(BaseModel):
    summary: str = Field(min_length=1, max_length=2000)
    steps: list[PlanStep] = Field(min_length=1, max_length=12)


class Assessment(BaseModel):
    sufficient: bool
    acceptance_criteria: list[str] = Field(max_length=12)
    questions: list[str] = Field(max_length=5)


class AnalysisRequest(BaseModel):
    task_id: UUID
    request: str = Field(min_length=1, max_length=12000)
    acceptance_criteria: list[str]
    clarifications: list[str]
    plan: Plan


class Analysis(BaseModel):
    approach: str = Field(min_length=1, max_length=4000)
    affected_areas: list[str] = Field(max_length=20)
    risks: list[str] = Field(max_length=20)
    verification: list[str] = Field(max_length=20)


class AgentResult(BaseModel):
    task_id: str
    source: Literal["llm"] = "llm"
    analysis: Analysis
    token_usage: dict[str, int] = Field(default_factory=dict)


class CreateTask(BaseModel):
    request: RequestText
    acceptance_criteria: list[Criterion] = Field(default_factory=list, max_length=12)
    allowed_deletions: list[str] = Field(default_factory=list, max_length=20)


class ChatMessage(BaseModel):
    task_id: UUID
    message: RequestText


class TaskView(BaseModel):
    task_id: UUID
    thread_id: str
    user_id: str
    original_request: str
    acceptance_criteria: list[str] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)
    clarifications: list[str] = Field(default_factory=list)
    plan: Plan | None = None
    current_status: TaskStatus
    current_step: str
    agent_results: list[AgentResult] = Field(default_factory=list)
    approval_status: Literal["pending", "approved", "rejected"] = "pending"
    iteration_count: int = 0
    token_usage: dict[str, int] = Field(default_factory=dict)
    error: str | None = None
    allowed_deletions: list[str] = Field(default_factory=list)
    execution: dict[str, Any] | None = None
