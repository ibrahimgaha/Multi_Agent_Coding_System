import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from langchain_openai import ChatOpenAI
from test_groq_budget import make_worker, settings

from app.schemas.execution import (
    EditBatch,
    FileEdit,
    FileSelection,
    TargetedBatch,
    TextPatch,
)
from app.services.llm import CompletionLimitReached, ModelProvider, ProviderUnavailable
from app.services.token_budget import edit_output_cap, estimate_input_tokens, fits, output_allowance
from app.services.workers import run_worker, sign


def test_named_new_files_are_generated_separately_with_prior_code(tmp_path):
    config, workspace, request = make_worker(tmp_path, 0)
    request = sign(request.model_copy(update={
        "request": "Create grades.py and tests/test_grades.py",
    }), config)
    calls = []

    class Provider:
        async def structured(self, schema, instruction, data, **kwargs):
            assert schema is EditBatch
            path, = data["files"]
            calls.append(data)
            content = ("def grade():\n    return 10\n" if path == "grades.py" else
                       "from grades import grade\n\ndef test_grade():\n    assert grade() == 10\n")
            return EditBatch(edits=[FileEdit(path=path, operation="create", content=content)],
                             summary="Created", implementation_tasks=["Implement"]), {}

    result = asyncio.run(run_worker(request, config, Provider()))
    assert set(result.changed_files) == {"grades.py", "tests/test_grades.py"}
    assert len(calls) == 2
    assert calls[1]["previous_changes"][0]["content"] == workspace.read("grades.py")
    assert all(call["plan"] == request.plan.model_dump(mode="json") for call in calls)


def test_unnamed_new_files_use_path_planning_before_editing(tmp_path):
    config, workspace, request = make_worker(tmp_path, 0)
    request = sign(request.model_copy(update={
        "request": "Create a calculator and its tests",
    }), config)
    stages = []

    class Provider:
        async def structured(self, schema, instruction, data, **kwargs):
            stages.append(kwargs["stage"])
            if schema is FileSelection:
                return FileSelection(paths=["calculator.py", "test_calculator.py"]), {}
            path, = data["files"]
            return EditBatch(edits=[FileEdit(path=path, operation="create", content="# code\n")],
                             summary="Created", implementation_tasks=["Implement"]), {}

    result = asyncio.run(run_worker(request, config, Provider()))
    assert stages == ["develop.targets", "develop.edit", "develop.edit"]
    assert len(result.changed_files) == 2


@pytest.mark.parametrize("schema", [EditBatch, TargetedBatch])
def test_groq_truncated_edit_is_not_retried_or_parsed(monkeypatch, schema):
    async def run():
        calls = []

        async def handle(request):
            payload = json.loads(request.content)
            calls.append(payload)
            return httpx.Response(200, request=request, json={
                "id": "test", "object": "chat.completion", "created": 1,
                "model": "openai/gpt-oss-120b",
                "choices": [{"index": 0, "message": {"role": "assistant",
                    "content": '{"partial":'}, "finish_reason": "length"}],
            })

        config = settings(groq_edit_output_tokens=4096)
        provider = ModelProvider(config)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            model = ChatOpenAI(model="openai/gpt-oss-120b", api_key="test-only",
                               base_url="https://example.com/v1", http_async_client=client,
                               max_retries=0)
            monkeypatch.setattr(provider, "_chat_model", lambda: model)
            reports = []
            with pytest.raises(CompletionLimitReached):
                await provider.structured(schema, "Edit", {"contents": {"a.py": "x = 1\n"}},
                                          implementation=True, diagnostics=reports)
        assert len(calls) == 1
        assert calls[0]["max_completion_tokens"] == 2048
        assert reports[-1].status == "over_budget"

    asyncio.run(run())


def test_input_and_output_reservation_respects_legacy_cap():
    config = settings(groq_edit_output_tokens=4096)
    assert edit_output_cap(config) == 2048
    assert output_allowance(config, TargetedBatch, {}) == 2048
    estimate = estimate_input_tokens(EditBatch, "Edit", {"contents": {"a.py": "x" * 12000}})
    assert not fits(config, estimate, output_allowance(config, EditBatch, {}))


def test_even_parseable_length_finished_edit_is_rejected(monkeypatch):
    class Chat:
        def with_structured_output(self, schema, **kwargs):
            return self

        async def ainvoke(self, messages):
            return {
                "parsed": EditBatch(edits=[], summary="Partial", implementation_tasks=["Edit"]),
                "raw": SimpleNamespace(response_metadata={"finish_reason": "length"}),
            }

    provider = ModelProvider(settings())
    monkeypatch.setattr(provider, "_chat_model", Chat)
    with pytest.raises(CompletionLimitReached):
        asyncio.run(provider.structured(EditBatch, "Edit", {}, implementation=True))


def test_full_file_limit_recovers_with_patch_without_writing_partial(tmp_path):
    config, workspace, request = make_worker(tmp_path, 1)
    original = workspace.read("module_0.py")
    calls = []

    class Provider:
        async def structured(self, schema, instruction, data, **kwargs):
            if schema is FileSelection:
                return FileSelection(paths=["module_0.py"]), {}
            calls.append(schema)
            assert workspace.read("module_0.py") == original
            if schema is EditBatch:
                raise CompletionLimitReached("Completion token limit reached")
            return TargetedBatch(
                patches=[TextPatch(path="module_0.py", before=original,
                                   after=original + "# fixed\n")],
                file_edits=[], summary="Fixed", implementation_tasks=["Fix"],
            ), {}

    result = asyncio.run(run_worker(request, config, Provider()))
    assert calls == [EditBatch, TargetedBatch]
    assert result.changed_files == ["module_0.py"]
    assert workspace.read("module_0.py") == original + "# fixed\n"


def test_new_file_limit_leaves_all_files_unmodified(tmp_path):
    config, workspace, request = make_worker(tmp_path, 0)
    request = sign(request.model_copy(update={"request": "Create a.py and b.py"}), config)
    calls = []

    class Provider:
        async def structured(self, schema, instruction, data, **kwargs):
            path, = data["files"]
            calls.append(path)
            if path == "b.py":
                raise CompletionLimitReached("Completion token limit reached")
            return EditBatch(edits=[FileEdit(path=path, operation="create", content="x = 1\n")],
                             summary="Created", implementation_tasks=["Implement"]), {}

    with pytest.raises(ProviderUnavailable, match="No edits were applied"):
        asyncio.run(run_worker(request, config, Provider()))
    assert calls == ["a.py", "b.py"]
    assert workspace.changes()[0] == []


def test_targeted_limit_retries_only_with_safely_focused_source(tmp_path):
    config, workspace, request = make_worker(tmp_path, 0)
    original = "".join(f"def unrelated_{i}():\n    return {i}\n\n" for i in range(100))
    original += "def calculate_average(values):\n    return sum(values)\n"
    workspace.apply([FileEdit(path="stats.py", operation="create", content=original)], [])
    request = sign(request.model_copy(update={
        "request": "Update calculate_average in stats.py", "feedback": "Divide by count",
    }), config)
    sources = []

    class Provider:
        async def structured(self, schema, instruction, data, **kwargs):
            if schema is FileSelection:
                return FileSelection(paths=["stats.py"]), {}
            source = data["contents"]["stats.py"]
            sources.append(source)
            if len(sources) == 1:
                raise CompletionLimitReached("Completion token limit reached")
            assert "def calculate_average" in source
            return TargetedBatch(
                patches=[TextPatch(path="stats.py", before="return sum(values)",
                                   after="return sum(values) / len(values)")],
                file_edits=[], summary="Fixed", implementation_tasks=["Fix average"],
            ), {}

    asyncio.run(run_worker(request, config, Provider()))
    assert len(sources) == 2 and len(sources[1]) < len(sources[0])
    assert workspace.read("stats.py") == original.replace(
        "return sum(values)", "return sum(values) / len(values)"
    )


def test_targeted_limit_does_not_repeat_unchanged_source(tmp_path):
    config, workspace, request = make_worker(tmp_path, 1)
    request = sign(request.model_copy(update={"feedback": "Change the module"}), config)
    calls = []

    class Provider:
        async def structured(self, schema, instruction, data, **kwargs):
            if schema is FileSelection:
                return FileSelection(paths=["module_0.py"]), {}
            calls.append(data)
            raise CompletionLimitReached("Completion token limit reached")

    with pytest.raises(ProviderUnavailable, match="No further safe file split"):
        asyncio.run(run_worker(request, config, Provider()))
    assert len(calls) == 1
    assert workspace.changes()[0] == []
