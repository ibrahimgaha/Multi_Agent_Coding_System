import asyncio

import pytest
from test_groq_budget import make_worker

from app.schemas.execution import EditBatch, FileEdit, FileSelection
from app.services.llm import ProviderUnavailable, RequestTooLarge, StructuredOutputRejected
from app.services.workers import EDIT_RESOLUTION_ATTEMPTS, run_worker, sign, unique_variants
from app.services.workspace import WorkspaceError, normalize_repository_path


def edit(path, content, operation="modify"):
    return FileEdit(path=path, operation=operation, content=content)


def batch(edits):
    return EditBatch(edits=edits, summary="Updated", implementation_tasks=["Update files"])


@pytest.mark.parametrize("path", ["./src//module.py", r"src\module.py", "src/./module.py"])
def test_normalized_paths_group_identical_edits(path):
    assert normalize_repository_path(path) == "src/module.py"
    groups = unique_variants([edit(path, "same"), edit("src/module.py", "same")])
    assert len(groups) == 1 and len(groups[0]) == 1
    assert groups[0][0].path == "src/module.py"


@pytest.mark.parametrize("path", ["../module.py", "src/../module.py", "/src/a.py", r"C:\a.py",
                                  r"\\server\a.py", "src/.env", "src/token.json"])
def test_normalization_rejects_unsafe_paths(path):
    with pytest.raises(WorkspaceError):
        normalize_repository_path(path)


def test_workspace_rejects_duplicate_aliases_before_writing(tmp_path):
    _, workspace, _ = make_worker(tmp_path, 1)
    original = workspace.read("module_0.py")
    with pytest.raises(WorkspaceError, match="Duplicate edit target"):
        workspace.apply([edit("module_0.py", "one"), edit("./module_0.py", "two")], [])
    assert workspace.read("module_0.py") == original


def test_conflicting_batches_are_resolved_with_all_candidates(tmp_path):
    config, workspace, request = make_worker(tmp_path, 2)
    calls = []

    class Provider:
        async def structured(self, schema, instruction, data, **kwargs):
            stage = kwargs["stage"]
            if schema is FileSelection:
                return FileSelection(paths=["./" + p for p in data["files"]]), {}
            if stage == "develop.edit":
                if len(data["files"]) > 1:
                    raise RequestTooLarge("split")
                path = data["files"][0]
                return batch([
                    edit(path, data["contents"][path] + "# updated\n"),
                    edit("./shared.py", f"# from {path}\n", "create"),
                ]), {"total_tokens": 2}
            assert stage == "develop.resolve"
            calls.append(data)
            if len(calls) == 1:
                return batch([edit("shared.py", data["candidates"][0]["content"], "create")]), {}
            merged = "# from module_0.py\n# from module_1.py\n"
            return batch([edit("shared.py", merged, "create")]), {
                "total_tokens": 3
            }

    result = asyncio.run(run_worker(request, config, Provider()))
    assert len(calls) == 2
    assert len(calls[0]["candidates"]) == 2
    assert calls[0]["original_content"] is None
    assert "repeated" in calls[1]["previous_issue"]
    assert workspace.read("shared.py") == "# from module_0.py\n# from module_1.py\n"
    assert set(result.changed_files) == {"module_0.py", "module_1.py", "shared.py"}
    assert result.token_usage["total_tokens"] == 7


def test_conflicting_edits_exhaust_retries_without_writing(tmp_path):
    config, workspace, request = make_worker(tmp_path, 1)
    attempts = []
    original = workspace.read("module_0.py")

    class Provider:
        async def structured(self, schema, instruction, data, **kwargs):
            if schema is FileSelection:
                return FileSelection(paths=data["files"]), {}
            if kwargs["stage"] == "develop.edit":
                return batch([edit("module_0.py", "one"), edit("./module_0.py", "two")]), {}
            attempts.append(data)
            if len(attempts) == 1:
                raise StructuredOutputRejected("invalid JSON")
            return batch([edit("module_0.py", "one")]), {}

    with pytest.raises(ProviderUnavailable, match="could not be safely reconciled"):
        asyncio.run(run_worker(request, config, Provider()))
    assert len(attempts) == EDIT_RESOLUTION_ATTEMPTS
    assert attempts[0]["original_content"] == original
    assert len(attempts[0]["candidates"]) == 2
    assert workspace.read("module_0.py") == original
    assert workspace.changes()[0] == []


def test_delete_conflict_fails_closed(tmp_path):
    config, workspace, request = make_worker(tmp_path, 1)
    request = sign(request.model_copy(update={"allowed_deletions": ["module_0.py"]}), config)

    class Provider:
        async def structured(self, schema, instruction, data, **kwargs):
            if schema is FileSelection:
                return FileSelection(paths=data["files"]), {}
            assert kwargs["stage"] == "develop.edit"
            return batch([edit("module_0.py", "", "delete"), edit("module_0.py", "new")]), {}

    with pytest.raises(WorkspaceError, match="Conflicting operations"):
        asyncio.run(run_worker(request, config, Provider()))
    assert workspace.changes()[0] == []
