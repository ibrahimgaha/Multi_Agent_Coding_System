import asyncio

import pytest
from test_groq_budget import make_worker

from app.schemas.execution import EditBatch, FileEdit, FileSelection
from app.services.llm import RequestTooLarge
from app.services.workers import SELECTION_ATTEMPTS, run_worker
from app.services.workspace import WorkspaceError


def test_unlisted_selection_is_corrected_before_editing(tmp_path):
    config, workspace, request = make_worker(tmp_path, 1)
    selections = []

    class Provider:
        async def structured(self, schema, instruction, data, **kwargs):
            if schema is FileSelection:
                selections.append((instruction, kwargs["retry_attempts"]))
                paths = ["invented.py"] if len(selections) == 1 else ["./module_0.py"]
                return FileSelection(paths=paths), {"total_tokens": 2}
            assert data["files"] == ["module_0.py"]
            return EditBatch(
                edits=[FileEdit(path="module_0.py", operation="modify", content="updated\n")],
                summary="Updated", implementation_tasks=["Update module"],
            ), {"total_tokens": 3}

    result = asyncio.run(run_worker(request, config, Provider()))
    assert len(selections) == 2
    assert "corrected complete selection" in selections[1][0]
    assert selections[1][1] == 1
    assert result.token_usage["total_tokens"] == 7
    assert workspace.read("module_0.py") == "updated\n"


@pytest.mark.parametrize("bad_path", ["invented.py", "../module_0.py", ".env"])
def test_invalid_selection_exhausts_without_edits(tmp_path, bad_path):
    config, workspace, request = make_worker(tmp_path, 1)
    attempts = []

    class Provider:
        async def structured(self, schema, instruction, data, **kwargs):
            assert schema is FileSelection
            attempts.append(kwargs["retry_attempts"])
            return FileSelection(paths=[bad_path]), {}

    with pytest.raises(WorkspaceError, match=f"after {SELECTION_ATTEMPTS} attempts"):
        asyncio.run(run_worker(request, config, Provider()))
    assert attempts == list(range(SELECTION_ATTEMPTS))
    assert workspace.changes()[0] == []


def test_selection_cannot_escape_its_split_batch(tmp_path):
    config, workspace, request = make_worker(tmp_path, 2)
    attempts = []

    class Provider:
        async def structured(self, schema, instruction, data, **kwargs):
            if schema is FileSelection:
                files = data["files"]
                if len(files) > 1:
                    raise RequestTooLarge("split")
                attempts.append(files[0])
                if files == ["module_0.py"] and attempts.count("module_0.py") == 1:
                    return FileSelection(paths=["module_1.py"]), {}
                return FileSelection(paths=files), {}
            return EditBatch(edits=[], summary="No changes", implementation_tasks=["Inspect"]), {}

    result = asyncio.run(run_worker(request, config, Provider()))
    assert attempts == ["module_0.py", "module_0.py", "module_1.py"]
    assert result.changed_files == []
    assert workspace.changes()[0] == []
