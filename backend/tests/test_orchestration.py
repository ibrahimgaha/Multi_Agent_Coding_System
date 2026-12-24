import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import ValidationError

from app.core.config import Settings
from app.main import create_app
from app.orchestration.graph import build_graph
from app.schemas.tasks import Analysis, Assessment, Plan
from app.services.llm import ModelProvider, ProviderUnavailable, safe_error_details


class StubProvider:
    """Test-only deterministic model substitute."""

    def __init__(self, always_clarify=False):
        self.always_clarify = always_clarify

    def validate(self):
        pass

    async def structured(self, schema, instruction, data):
        if schema is Assessment:
            sufficient = bool(data["clarifications"]) and not self.always_clarify
            return Assessment(
                sufficient=sufficient,
                acceptance_criteria=["A failing test passes"] if sufficient else [],
                questions=[] if sufficient else ["Which behavior should change?"],
            ), {"total_tokens": 2}
        if schema is Plan:
            return Plan(
                summary="Test plan",
                steps=[
                    {
                        "title": "Inspect",
                        "description": "Inspect the relevant code",
                        "expected_outcome": "Identify the change",
                    }
                ],
            ), {"total_tokens": 3}
        if schema is Analysis:
            return Analysis(
                approach="Test analysis",
                affected_areas=["API"],
                risks=[],
                verification=["Run tests"],
            ), {"total_tokens": 4}
        raise AssertionError("Unexpected schema")


class NeverAgent:
    async def analyze(self, request):
        raise AssertionError("Agent must not run before approval")


def initial_state():
    task_id = str(uuid4())
    return {
        "task_id": task_id,
        "thread_id": "test:" + task_id,
        "user_id": "test",
        "original_request": "Fix the API",
        "acceptance_criteria": [],
        "clarifications": [],
        "clarification_questions": [],
        "plan": None,
        "current_status": "assessing",
        "current_step": "assess",
        "agent_results": [],
        "approval_status": "pending",
        "iteration_count": 0,
        "token_usage": {},
        "error": None,
    }


def test_provider_configuration_and_api_validation():
    import pytest

    with pytest.raises(ProviderUnavailable, match="LLM_PROVIDER"):
        ModelProvider(Settings(llm_provider="none", llm_model="")).validate()
    with pytest.raises(ProviderUnavailable, match="OPENAI_API_KEY"):
        ModelProvider(
            Settings(llm_provider="openai", llm_model="test", openai_api_key=None)
        ).validate()
    ModelProvider(Settings(llm_provider="ollama", llm_model="test")).validate()
    with TestClient(create_app(Settings(llm_provider="none", llm_model=""))) as client:
        headers = {"X-Workspace-Key": "a" * 64}
        assert client.post("/api/v1/tasks", json={"request": "x"}).status_code == 401
        assert (
            client.post("/api/v1/tasks", headers=headers, json={"request": " "}).status_code == 422
        )
        response = client.post("/api/v1/tasks", headers=headers, json={"request": "Fix API"})
        assert response.status_code == 503
        assert response.json()["error"] == "provider_unavailable"


def test_clarify_then_reject_and_checkpoint():
    async def run():
        graph = build_graph(StubProvider(), NeverAgent(), InMemorySaver(), 3)
        state = initial_state()
        config = {"configurable": {"thread_id": state["thread_id"]}}
        first = await graph.ainvoke(state, config)
        assert first["current_status"] == "awaiting_clarification"
        assert first["__interrupt__"]
        second = await graph.ainvoke(Command(resume="Return 404 for missing IDs"), config)
        assert second["current_status"] == "awaiting_approval"
        assert Plan.model_validate(second["plan"]).steps[0].expected_outcome
        assert (await graph.aget_state(config)).next == ("approval",)
        final = await graph.ainvoke(Command(resume=False), config)
        assert final["current_status"] == "rejected"
        assert final["agent_results"] == []
        assert final["token_usage"]["total_tokens"] == 7

    asyncio.run(run())


def test_clarification_limit():
    async def run():
        graph = build_graph(StubProvider(always_clarify=True), NeverAgent(), InMemorySaver(), 2)
        state = initial_state()
        config = {"configurable": {"thread_id": state["thread_id"]}}
        await graph.ainvoke(state, config)
        await graph.ainvoke(Command(resume="Answer one"), config)
        final = await graph.ainvoke(Command(resume="Answer two"), config)
        assert final["current_status"] == "limit_reached"
        assert final["iteration_count"] == 2
        assert not (await graph.aget_state(config)).next

    asyncio.run(run())


def test_plan_requires_steps_and_outcomes():
    import pytest

    with pytest.raises(ValidationError):
        Plan.model_validate({"summary": "A plan", "steps": []})
    with pytest.raises(ValidationError):
        Plan.model_validate({"summary": "A plan", "steps": [{"title": "Inspect"}]})


def test_provider_records_reported_usage(monkeypatch):
    plan = Plan(summary="Test", steps=[{
        "title": "Inspect", "description": "Inspect API", "expected_outcome": "Find route"
    }])
    model = MagicMock()
    model.with_structured_output.return_value.ainvoke = AsyncMock(return_value={
        "parsed": plan,
        "raw": SimpleNamespace(usage_metadata={"input_tokens": 8, "output_tokens": 4,
                                               "total_tokens": 12}),
    })
    monkeypatch.setattr("app.services.llm.ChatOpenAI", lambda **kwargs: model)
    provider = ModelProvider(
        Settings(llm_provider="openai", llm_model="test", openai_api_key="test")
    )
    result, usage = asyncio.run(provider.structured(Plan, "Plan only", {"request": "Fix API"}))
    assert result == plan
    assert usage == {"input_tokens": 8, "output_tokens": 4, "total_tokens": 12}


def test_xai_provider_configuration(monkeypatch):
    import pytest

    with pytest.raises(ProviderUnavailable, match="XAI_API_KEY"):
        ModelProvider(Settings(llm_provider="xai", llm_model="grok", xai_api_key=None)).validate()

    plan = Plan(summary="Test", steps=[{
        "title": "Inspect", "description": "Inspect API", "expected_outcome": "Find route"
    }])
    model = MagicMock()
    model.with_structured_output.return_value.ainvoke = AsyncMock(return_value={
        "parsed": plan, "raw": SimpleNamespace(usage_metadata={"total_tokens": 5})
    })
    constructor = MagicMock(return_value=model)
    monkeypatch.setattr("app.services.llm.ChatOpenAI", constructor)
    provider = ModelProvider(Settings(llm_provider="xai", llm_model="grok", xai_api_key="test"))
    result, usage = asyncio.run(provider.structured(Plan, "Plan only", {"request": "Fix API"}))
    assert result == plan
    assert usage == {"total_tokens": 5}
    assert constructor.call_args.kwargs["base_url"] == "https://api.x.ai/v1"
    assert constructor.call_args.kwargs["api_key"].get_secret_value() == "test"


def test_xai_error_details_redact_credentials():
    details = safe_error_details(
        {"error": {"message": "Rejected xai-secret123 and Bearer othersecret",
                   "type": "invalid_request", "param": "api_key"}},
        "xai-secret123",
    )
    assert details["type"] == "invalid_request"
    assert details["param"] == "api_key"
    assert "xai-secret123" not in details["message"]
    assert "othersecret" not in details["message"]
    assert safe_error_details({"error": "Incorrect API key provided."}, "") == {
        "message": "Incorrect API key provided."
    }


def test_groq_provider_configuration():
    import pytest

    with pytest.raises(ProviderUnavailable, match="GROQ_API_KEY"):
        ModelProvider(
            Settings(llm_provider="groq", llm_model="openai/gpt-oss-120b", groq_api_key=None)
        ).validate()

    provider = ModelProvider(
        Settings(llm_provider="groq", llm_model="openai/gpt-oss-120b", groq_api_key="test")
    )
    provider.validate()
    model = provider._chat_model()
    assert model.openai_api_base == "https://api.groq.com/openai/v1"
    assert model.model_name == "openai/gpt-oss-120b"
    assert model.max_retries == 0


def test_groq_key_is_redacted():
    details = safe_error_details({"error": {"message": "Rejected gsk_exampleSecret"}}, "")
    assert "gsk_exampleSecret" not in details["message"]
