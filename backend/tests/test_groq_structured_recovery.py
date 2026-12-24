import asyncio
import json

import httpx
import pytest
from langchain_openai import ChatOpenAI
from openai import APIStatusError
from test_groq_budget import FakeChat, make_worker, settings

from app.schemas.execution import EditBatch, FileSelection
from app.schemas.tasks import Plan
from app.services.llm import (
    ModelProvider,
    ProviderUnavailable,
    StructuredOutputRejected,
    generation_summary,
    safe_error_details,
)
from app.services.workers import run_worker


def rejected():
    body = {"error": {
        "message": "Generated JSON is missing required properties: 'summary', "
                   "'implementation_tasks'.",
        "type": "invalid_request_error",
        "code": "json_validate_failed",
        "failed_generation": '{"edits": []}',
    }}
    response = httpx.Response(400, request=httpx.Request("POST", "https://example.com"), json=body)
    return APIStatusError("invalid JSON", response=response, body=body)


def test_groq_wire_format_and_successful_parse(monkeypatch):
    async def run():
        captured = []

        async def handle(request):
            payload = json.loads(request.content)
            captured.append(payload)
            result = {"edits": [], "summary": "No changes", "implementation_tasks": ["Inspect"]}
            return httpx.Response(200, json={
                "id": "test", "object": "chat.completion", "created": 1,
                "model": "openai/gpt-oss-120b",
                "choices": [{"index": 0, "message": {"role": "assistant",
                    "content": json.dumps(result), "refusal": None}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            })

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            model = ChatOpenAI(model="openai/gpt-oss-120b", api_key="test-only",
                               base_url="https://example.com/v1", http_async_client=client,
                               max_retries=0)
            provider = ModelProvider(settings())
            monkeypatch.setattr(provider, "_chat_model", lambda: model)
            result, _ = await provider.structured(EditBatch, "Edit", {})
        assert result.summary == "No changes"
        payload = captured[0]
        assert payload["max_completion_tokens"] == 2048
        assert payload["response_format"]["type"] == "json_schema"
        assert payload["response_format"]["json_schema"]["strict"] is True
        assert not {"stop", "temperature", "reasoning_effort"} & payload.keys()

    asyncio.run(run())


def test_sdk_length_exception_retries_with_larger_allowance(monkeypatch):
    async def run():
        calls = []

        async def handle(request):
            payload = json.loads(request.content)
            calls.append(payload["max_completion_tokens"])
            content = json.dumps({"summary": "Plan", "steps": [{
                "title": "Implement", "description": "Implement change",
                "expected_outcome": "Tests pass",
            }]})
            return httpx.Response(200, json={
                "id": "test", "object": "chat.completion", "created": 1,
                "model": "openai/gpt-oss-120b",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                             "finish_reason": "length" if len(calls) == 1 else "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            })

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            model = ChatOpenAI(model="openai/gpt-oss-120b", api_key="test-only",
                               base_url="https://example.com/v1", http_async_client=client,
                               max_retries=0)
            provider = ModelProvider(settings())
            monkeypatch.setattr(provider, "_chat_model", lambda: model)
            reports = []
            result, _ = await provider.structured(Plan, "Plan", {}, diagnostics=reports)
        assert result.summary == "Plan"
        assert calls == [1536, 3072]
        assert [r.status for r in reports] == ["over_budget", "completed"]

    asyncio.run(run())


def test_sdk_schema_error_is_retried_with_a_bound(monkeypatch):
    async def run():
        calls = []

        async def handle(request):
            payload = json.loads(request.content)
            calls.append(payload["max_completion_tokens"])
            content = '{}' if len(calls) == 1 else json.dumps({
                "summary": "Plan", "steps": [{"title": "Implement", "description": "Edit",
                                               "expected_outcome": "Tests pass"}],
            })
            return httpx.Response(200, json={
                "id": "test", "object": "chat.completion", "created": 1,
                "model": "openai/gpt-oss-120b",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            })

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            model = ChatOpenAI(model="openai/gpt-oss-120b", api_key="test-only",
                               base_url="https://example.com/v1", http_async_client=client,
                               max_retries=0)
            provider = ModelProvider(settings())
            monkeypatch.setattr(provider, "_chat_model", lambda: model)
            result, _ = await provider.structured(Plan, "Plan", {})
        assert result.summary == "Plan"
        assert calls == [1536, 3072]

    asyncio.run(run())


def test_json_error_reports_safe_details_without_generated_source(monkeypatch):
    provider = ModelProvider(settings())
    chat = FakeChat([rejected(), rejected(), rejected(), rejected()])
    monkeypatch.setattr(provider, "_chat_model", lambda: chat)
    with pytest.raises(StructuredOutputRejected, match="HTTP 400, json_validate_failed") as exc:
        asyncio.run(provider.structured(EditBatch, "Edit", {}))
    assert len(chat.calls) == 3
    assert exc.value.diagnostics[-1].status == "failed"
    summary = generation_summary(rejected().body, EditBatch)
    assert summary["json_valid"] is True
    assert summary["schema_valid"] is False
    assert summary["error_types"] == ["missing", "missing"]
    assert "failed_generation" not in safe_error_details(rejected().body, "test")


def test_single_file_json_rejection_retries_with_explicit_edit_batch_fields(monkeypatch):
    provider = ModelProvider(settings())

    class RepairChat:
        def __init__(self):
            self.calls = []
            self.responses = [
                rejected(),
                rejected(),
                EditBatch(edits=[], summary="No changes", implementation_tasks=["Inspect"]),
            ]

        def with_structured_output(self, schema, **kwargs):
            self.schema = schema
            return self

        async def ainvoke(self, messages, **kwargs):
            self.calls.append(messages[0].content)
            response = self.responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return {"parsed": response, "raw": None}

    chat = RepairChat()
    monkeypatch.setattr(provider, "_chat_model", lambda: chat)
    reports = []
    result, _ = asyncio.run(provider.structured(
        EditBatch,
        "Implement the approved change.",
        {"contents": {"module.py": "value = 1\n"}},
        implementation=True,
        diagnostics=reports,
    ))

    assert result.summary == "No changes"
    assert len(chat.calls) == 3
    assert "required top-level keys" not in chat.calls[0]
    assert "required top-level keys" in chat.calls[1]
    assert "required top-level keys" in chat.calls[2]
    assert [report.status for report in reports] == ["failed", "failed", "completed"]


def test_json_mode_fallback_returns_pydantic_edit_batch(monkeypatch):
    async def run():
        captured = []

        async def handle(request):
            payload = json.loads(request.content)
            captured.append(payload)
            if len(captured) <= 2:
                return httpx.Response(400, request=request, json=rejected().body)
            result = {
                "edits": [],
                "summary": "No changes",
                "implementation_tasks": ["Inspect the supplied module"],
            }
            return httpx.Response(200, request=request, json={
                "id": "test", "object": "chat.completion", "created": 1,
                "model": "openai/gpt-oss-120b",
                "choices": [{"index": 0, "message": {"role": "assistant",
                    "content": json.dumps(result), "refusal": None}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            })

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            model = ChatOpenAI(model="openai/gpt-oss-120b", api_key="test-only",
                               base_url="https://example.com/v1", http_async_client=client,
                               max_retries=0)
            provider = ModelProvider(settings())
            monkeypatch.setattr(provider, "_chat_model", lambda: model)
            reports = []
            result, _ = await provider.structured(
                EditBatch,
                "Implement the approved change.",
                {"contents": {"module.py": "value = 1\n"}},
                implementation=True,
                diagnostics=reports,
            )
        return captured, reports, result

    captured, reports, result = asyncio.run(run())
    assert isinstance(result, EditBatch)
    assert result.implementation_tasks == ["Inspect the supplied module"]
    assert [call["response_format"]["type"] for call in captured] == [
        "json_schema", "json_schema", "json_object",
    ]
    assert all(call["response_format"]["json_schema"]["strict"] is True for call in captured[:2])
    assert "required top-level keys" in captured[1]["messages"][0]["content"]
    assert "required top-level keys" in captured[2]["messages"][0]["content"]
    assert [report.status for report in reports] == ["failed", "failed", "completed"]
    assert reports[-1].reduction_reason == (
        "Fell back to JSON mode after repeated strict schema rejection."
    )


def test_json_mode_fallback_still_rejects_schema_invalid_json(monkeypatch):
    async def run():
        captured = []

        async def handle(request):
            payload = json.loads(request.content)
            captured.append(payload)
            if len(captured) <= 2:
                return httpx.Response(400, request=request, json=rejected().body)
            return httpx.Response(200, request=request, json={
                "id": "test", "object": "chat.completion", "created": 1,
                "model": "openai/gpt-oss-120b",
                "choices": [{"index": 0, "message": {"role": "assistant",
                    "content": '{"edits": []}', "refusal": None}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
            })

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            model = ChatOpenAI(model="openai/gpt-oss-120b", api_key="test-only",
                               base_url="https://example.com/v1", http_async_client=client,
                               max_retries=0)
            provider = ModelProvider(settings())
            monkeypatch.setattr(provider, "_chat_model", lambda: model)
            with pytest.raises(StructuredOutputRejected):
                await provider.structured(
                    EditBatch,
                    "Implement the approved change.",
                    {"contents": {"module.py": "value = 1\n"}},
                    implementation=True,
                )
        return captured

    captured = asyncio.run(run())
    assert len(captured) == 3
    assert captured[-1]["response_format"] == {"type": "json_object"}


def test_edit_batches_preserve_source_and_prior_changes(tmp_path, monkeypatch):
    config, workspace, request = make_worker(tmp_path, 2)
    provider = ModelProvider(config)
    batches = []

    class Chat:
        def with_structured_output(self, schema, **kwargs):
            self.schema = schema
            return self

        async def ainvoke(self, messages, **kwargs):
            data = json.loads(messages[1].content)
            if self.schema is FileSelection:
                result = FileSelection(paths=data["files"])
            else:
                batches.append(data["contents"])
                if len(batches) > 1:
                    assert data["previous_changes"][0]["path"] == "module_0.py"
                    assert data["previous_changes"][0]["content"].endswith("# edit\n")
                result = EditBatch(edits=[
                    {"path": p, "operation": "modify", "content": c + "# edit\n"}
                    for p, c in data["contents"].items()],
                                   summary="Updated", implementation_tasks=["Edit"])
            return {"parsed": result, "raw": None}

    monkeypatch.setattr(provider, "_chat_model", Chat)
    result = asyncio.run(run_worker(request, config, provider))
    assert [len(batch) for batch in batches] == [1, 1]
    assert len(result.changed_files) == 2
    assert all(workspace.read(path).endswith("# edit\n") for path in result.changed_files)


def test_single_file_validation_failure_does_not_retry_or_write(tmp_path, monkeypatch):
    config, workspace, request = make_worker(tmp_path, 1)
    provider = ModelProvider(config)
    chat = FakeChat([
        FileSelection(paths=workspace.files()), rejected(), rejected(), rejected(), rejected(),
    ])
    monkeypatch.setattr(provider, "_chat_model", lambda: chat)
    with pytest.raises(ProviderUnavailable, match="did not match the EditBatch schema"):
        asyncio.run(run_worker(request, config, provider))
    assert len(chat.calls) == 4
    assert workspace.changes()[0] == []
