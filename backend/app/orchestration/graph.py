import logging
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.orchestration.execution_nodes import install_execution
from app.schemas.tasks import AnalysisRequest, Assessment, Plan
from app.services.a2a_client import AgentUnavailable, DevelopmentClient
from app.services.llm import ModelProvider, ProviderUnavailable

logger = logging.getLogger(__name__)


class TaskState(TypedDict, total=False):
    task_id: str
    thread_id: str
    user_id: str
    original_request: str
    acceptance_criteria: list[str]
    clarification_questions: list[str]
    clarifications: list[str]
    plan: dict[str, Any] | None
    current_status: str
    current_step: str
    agent_results: list[dict[str, Any]]
    approval_status: str
    iteration_count: int
    token_usage: dict[str, int]
    error: str | None
    allowed_deletions: list[str]
    execution: dict[str, Any] | None
    feedback: str
    commit_approved: bool


def add_usage(state: TaskState, usage: dict[str, int]) -> dict[str, int]:
    total = state.get("token_usage", {}).copy()
    for key, value in usage.items():
        total[key] = total.get(key, 0) + value
    return total


def task_data(state: TaskState) -> dict[str, Any]:
    return {
        "request": state["original_request"],
        "acceptance_criteria": state.get("acceptance_criteria", []),
        "clarifications": state.get("clarifications", []),
    }


def build_graph(
    provider: ModelProvider, agent: DevelopmentClient, checkpointer: Any, max_clarifications: int,
    execution=None, max_repairs: int = 3,
):
    async def assess(state: TaskState) -> TaskState:
        try:
            assessment, usage = await provider.structured(
                Assessment,
                "Assess whether the request has enough detail to plan a coding change. "
                "Extract concrete acceptance criteria from the request and answers. "
                "If essential scope or verification is missing, ask concise questions.",
                task_data(state),
            )
        except ProviderUnavailable as exc:
            logger.warning("Task %s assess provider failure=%s", state["task_id"], str(exc))
            return {
                "current_status": "provider_unavailable",
                "current_step": "assess",
                "error": str(exc),
            }
        criteria = state.get("acceptance_criteria", []) or [
            item.strip() for item in assessment.acceptance_criteria if item.strip()
        ]
        update: TaskState = {
            "acceptance_criteria": criteria[:12],
            "token_usage": add_usage(state, usage),
            "current_step": "assess",
        }
        if assessment.sufficient and criteria:
            update["current_status"] = "planning"
            update["clarification_questions"] = []
        elif state.get("iteration_count", 0) >= max_clarifications:
            update["current_status"] = "limit_reached"
            update["error"] = "Clarification limit reached. Start a new task with more detail."
        else:
            update["current_status"] = "awaiting_clarification"
            update["clarification_questions"] = [q for q in assessment.questions if q.strip()] or [
                "What change is required, and how should its success be verified?"
            ]
        return update

    def after_assess(state: TaskState) -> Literal["clarify", "plan", "end"]:
        return {"awaiting_clarification": "clarify", "planning": "plan"}.get(
            state["current_status"], "end"
        )

    def clarify(state: TaskState) -> TaskState:
        answer = interrupt({"type": "clarification", "questions": state["clarification_questions"]})
        return {
            "clarifications": [*state.get("clarifications", []), str(answer)],
            "iteration_count": state.get("iteration_count", 0) + 1,
            "current_status": "assessing",
            "current_step": "assess",
        }

    async def plan(state: TaskState) -> TaskState:
        try:
            result, usage = await provider.structured(
                Plan,
                "Create a concrete proposed plan with ordered steps, descriptions and expected "
                "outcomes. Planning only. Do not claim work has been completed.",
                task_data(state),
            )
            return {
                "plan": result.model_dump(mode="json"),
                "token_usage": add_usage(state, usage),
                "current_status": "awaiting_approval",
                "current_step": "approval",
            }
        except ProviderUnavailable as exc:
            logger.warning("Task %s plan provider failure=%s", state["task_id"], str(exc))
            return {
                "current_status": "provider_unavailable",
                "current_step": "plan",
                "error": str(exc),
            }

    def approval(state: TaskState) -> TaskState:
        approved = interrupt({"type": "approval", "plan": state["plan"]})
        if approved is True:
            return {
                "approval_status": "approved",
                "current_status": "analyzing",
                "current_step": "development_analysis",
            }
        return {
            "approval_status": "rejected",
            "current_status": "rejected",
            "current_step": "approval",
        }

    async def analyze(state: TaskState) -> TaskState:
        if state["approval_status"] != "approved":
            return {"current_status": "failed", "error": "Approval is required."}
        try:
            request = AnalysisRequest(
                task_id=state["task_id"],
                request=state["original_request"],
                acceptance_criteria=state["acceptance_criteria"],
                clarifications=state.get("clarifications", []),
                plan=state["plan"],
            )
            result = await agent.analyze(request)
            return {
                "agent_results": [result.model_dump(mode="json")],
                "token_usage": add_usage(state, result.token_usage),
                "current_status": "inspecting" if execution else "completed",
                "current_step": "development_analysis",
            }
        except AgentUnavailable as exc:
            logger.warning("Task %s development failure=%s", state["task_id"], str(exc))
            return {
                "current_status": "failed",
                "error": str(exc),
                "current_step": "development_analysis",
            }

    graph = StateGraph(TaskState)
    graph.add_node("assess", assess)
    graph.add_node("clarify", clarify)
    graph.add_node("plan", plan)
    graph.add_node("approval", approval)
    graph.add_node("analyze", analyze)
    graph.add_edge(START, "assess")
    graph.add_conditional_edges(
        "assess",
        after_assess,
        {
            "clarify": "clarify",
            "plan": "plan",
            "end": END,
        },
    )
    graph.add_edge("clarify", "assess")
    graph.add_conditional_edges(
        "plan",
        lambda s: ("approval" if s["current_status"] == "awaiting_approval" else "end"),
        {"approval": "approval", "end": END},
    )
    graph.add_conditional_edges(
        "approval",
        lambda s: ("analyze" if s["approval_status"] == "approved" else "end"),
        {"analyze": "analyze", "end": END},
    )
    if execution:
        install_execution(graph, execution, max_repairs)
        graph.add_conditional_edges(
            "analyze", lambda s: "inspect" if s["current_status"] == "inspecting" else "end",
            {"inspect": "inspect", "end": END},
        )
    else:
        graph.add_edge("analyze", END)
    return graph.compile(checkpointer=checkpointer)
