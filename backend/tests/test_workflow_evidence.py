import asyncio
import subprocess
import sys
from uuid import uuid4

import pytest
from test_groq_budget import FakeChat
from test_groq_budget import settings as groq_settings
from test_groq_structured_recovery import rejected

from app.core.config import Settings
from app.schemas.execution import (
    EditBatch,
    FileEdit,
    FileSelection,
    Finding,
    Review,
    TargetedBatch,
    TextPatch,
    WorkerRequest,
)
from app.schemas.execution import (
    TestAdditions as Additions,
)
from app.schemas.execution import (
    TestReport as PytestResult,
)
from app.schemas.tasks import Plan
from app.services.llm import ModelProvider
from app.services.review_evidence import verified_findings
from app.services.workers import run_worker, sign
from app.services.workspace import Workspace


def make_task(tmp_path, request):
    source = tmp_path / "source"
    source.mkdir()
    settings = Settings(
        execution_enabled=True,
        workspace_root=tmp_path / "tasks",
        sandbox_token="test-signing-secret",
        llm_provider="groq",
        llm_model="test",
        groq_api_key="test-key",
    )
    task_id = uuid4()
    workspace = Workspace(settings.workspace_root, task_id)
    workspace.prepare(source)
    message = WorkerRequest(
        operation="develop",
        task_id=task_id,
        request=request,
        plan=Plan(
            summary="Implement grades",
            steps=[
                {
                    "title": "Implement",
                    "description": "Add grade statistics and tests",
                    "expected_outcome": "Tests pass",
                }
            ],
        ),
    )
    return settings, workspace, message


def test_agents_review_the_same_current_files(tmp_path, monkeypatch):
    settings, workspace, request = make_task(
        tmp_path, "Create csv_stats.py and test_csv_stats.py for grade statistics."
    )

    class Provider:
        async def structured(self, schema, instruction, data, **kwargs):
            if schema is EditBatch:
                return EditBatch(
                    edits=[
                        FileEdit(
                            path="csv_stats.py",
                            operation="create",
                            content=(
                                "def get_stats(values):\n    return sum(values) / len(values)\n"
                            ),
                        ),
                        FileEdit(
                            path="test_csv_stats.py",
                            operation="create",
                            content=(
                                "from csv_stats import get_stats\n\ndef test_average():\n"
                                "    assert get_stats([10, 20, 30]) == 20\n"
                            ),
                        ),
                    ],
                    summary="Created",
                    implementation_tasks=["Implement and test"],
                ), {}
            if schema is Additions:
                assert "csv_stats.py" in data["diff"]
                return Additions(tests=[], summary="Existing tests suffice"), {}
            assert schema is Review
            assert data["workspace_file_exists"] == {
                "csv_stats.py": True,
                "test_csv_stats.py": True,
            }
            assert "def get_stats" in data["current_contents"]["csv_stats.py"]
            assert "def test_average" in data["diff"]
            return Review(
                findings=[
                    Finding(
                        severity="critical",
                        path="csv_stats.py",
                        description="File csv_stats.py is missing.",
                    ),
                    Finding(
                        severity="critical",
                        path="test_csv_stats.py",
                        description="The test_csv_stats.py was never added.",
                    ),
                    Finding(
                        severity="low",
                        path="csv_stats.py",
                        description=(
                            "Returns float values; the specification expects integer results "
                            "(20 instead of 20.0), causing a type mismatch."
                        ),
                    ),
                ],
                summary="Reviewed",
            ), {}

    async def real_pytest(task_workspace, _settings):
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
            cwd=task_workspace.work,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return PytestResult(
            command=["python", "-m", "pytest"],
            exit_code=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
            duration_seconds=0.1,
            timed_out=False,
        )

    monkeypatch.setattr("app.services.workers.run_pytest", real_pytest)
    provider = Provider()
    developed = asyncio.run(run_worker(sign(request, settings), settings, provider))
    assert set(developed.changed_files) == {"csv_stats.py", "test_csv_stats.py"}
    tested = asyncio.run(
        run_worker(
            sign(request.model_copy(update={"operation": "test"}), settings), settings, provider
        )
    )
    assert tested.test.passed and "1 passed" in tested.test.stdout
    reviewed = asyncio.run(
        run_worker(
            sign(request.model_copy(update={"operation": "review"}), settings), settings, provider
        )
    )
    assert reviewed.review.findings == []
    assert set(workspace.changes()[0]) == set(developed.changed_files)


def test_review_keeps_real_defects_and_explicit_strict_types():
    findings = [
        Finding(severity="critical", path="absent.py", description="File absent.py is missing."),
        Finding(
            severity="low",
            path="stats.py",
            description=("Float 20.0 differs from integer 20 in strict type assertions."),
        ),
        Finding(severity="high", path="stats.py", description="The average divides by zero."),
    ]
    assert (
        verified_findings(findings, {"stats.py"}, "Return an integer with strict type checks")
        == findings
    )
    assert verified_findings(findings, {"stats.py"}, "The result must be an integer") == findings


def test_review_keeps_mixed_claims_when_the_other_defect_is_real():
    missing_function = Finding(
        severity="critical",
        path="stats.py",
        description="File stats.py is missing. The get_stats function is not implemented.",
    )
    mixed_numeric = Finding(
        severity="low",
        path="stats.py",
        description=("Float 20.0 differs from integer 20 in type assertions "
                     "and crashes on empty input."),
    )
    assert verified_findings(
        [missing_function, mixed_numeric],
        {"stats.py"},
        "Calculate statistics",
        lambda _: "def other():\n    pass\n",
    ) == [missing_function, mixed_numeric]
    assert (
        verified_findings(
            [missing_function],
            {"stats.py"},
            "Calculate statistics",
            lambda _: "def get_stats():\n    pass\n",
        )
        == []
    )


def test_targeted_repair_fits_budget_without_rewriting_file(tmp_path, monkeypatch):
    settings, workspace, request = make_task(tmp_path, "Fix calculate_average in stats.py")
    original = "\n".join(f"def unrelated_{i}():\n    return {i}\n" for i in range(800))
    original += "\ndef calculate_average(values):\n    return sum(values)\n"
    workspace.apply([FileEdit(path="stats.py", operation="create", content=original)], [])
    request = request.model_copy(update={"feedback": "calculate_average must divide by the count"})
    calls = []

    class Chat:
        def with_structured_output(self, schema, **kwargs):
            self.schema = schema
            return self

        async def ainvoke(self, messages, **kwargs):
            import json

            data = json.loads(messages[1].content)
            calls.append((self.schema, data))
            if self.schema is FileSelection:
                parsed = FileSelection(paths=["stats.py"])
            else:
                assert self.schema is TargetedBatch
                assert "def calculate_average" in data["contents"]["stats.py"]
                assert len(data["contents"]["stats.py"]) < len(original)
                parsed = TargetedBatch(
                    patches=[
                        TextPatch(
                            path="stats.py",
                            before="return sum(values)",
                            after="return sum(values) / len(values)",
                        )
                    ],
                    file_edits=[],
                    summary="Fixed",
                    implementation_tasks=["Fix average"],
                )
            from types import SimpleNamespace

            return {"parsed": parsed, "raw": SimpleNamespace(usage_metadata={})}

    provider = ModelProvider(settings)
    monkeypatch.setattr(provider, "_chat_model", Chat)
    result = asyncio.run(run_worker(sign(request, settings), settings, provider))
    assert result.changed_files == ["stats.py"]
    assert workspace.read("stats.py") == original.replace(
        "return sum(values)", "return sum(values) / len(values)"
    )
    assert len(calls) == 2
    assert any(report.status == "over_budget" for report in result.llm_requests)


def test_invalid_patch_retries_without_writing(tmp_path):
    settings, workspace, request = make_task(tmp_path, "Fix stats.py")
    original = "value = 1\n"
    workspace.apply([FileEdit(path="stats.py", operation="create", content=original)], [])
    request = request.model_copy(update={"feedback": "Fix value"})
    attempts = []

    class Provider:
        async def structured(self, schema, instruction, data, **kwargs):
            if schema is FileSelection:
                return FileSelection(paths=["stats.py"]), {}
            attempts.append(data["previous_issue"])
            return TargetedBatch(
                patches=[TextPatch(path="stats.py", before="missing", after="new")],
                file_edits=[],
                summary="Fix",
                implementation_tasks=["Fix"],
            ), {}

    from app.services.workspace import WorkspaceError

    with pytest.raises(WorkspaceError, match="bounded retries"):
        asyncio.run(run_worker(sign(request, settings), settings, Provider()))
    assert len(attempts) == 2 and attempts[0] != attempts[1]
    assert workspace.read("stats.py") == original


def test_targeted_schema_recovery_still_validates_output(monkeypatch):
    class Chat(FakeChat):
        def __init__(self, responses):
            super().__init__(responses)
            self.systems = []

        async def ainvoke(self, messages, **kwargs):
            self.systems.append(messages[0].content)
            return await super().ainvoke(messages, **kwargs)

    valid = TargetedBatch(
        patches=[], file_edits=[], summary="No changes", implementation_tasks=["Inspect"]
    )
    chat = Chat([rejected(), rejected(), valid])
    provider = ModelProvider(groq_settings())
    monkeypatch.setattr(provider, "_chat_model", lambda: chat)
    result, _ = asyncio.run(provider.structured(TargetedBatch, "Edit", {"contents": {}}))
    assert result == valid
    assert len(chat.calls) == 3
    assert "TargetedBatch validation" in chat.systems[-1]
