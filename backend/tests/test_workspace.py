import asyncio
import os
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from app.core.config import Settings
from app.schemas.execution import ExecutionReport, FileEdit, WorkerRequest
from app.schemas.tasks import Plan
from app.services.deployment import DeploymentError
from app.services.execution import ExecutionService
from app.services.workers import authorize, run_worker, sign
from app.services.workspace import Workspace, WorkspaceError, safe_relative


@pytest.fixture
def workspace(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "module.py").write_text("value = 1\n", encoding="utf-8")
    (source / ".env").write_text("SECRET=hidden", encoding="utf-8")
    (source / "credentials.json").write_text("{}", encoding="utf-8")
    work = Workspace(tmp_path / "tasks", uuid4())
    work.prepare(source)
    return work


@pytest.mark.parametrize(
    "path",
    [
        "../outside.py",
        "/etc/passwd",
        "C:/outside.py",
        "a\\b.py",
        ".env",
        ".env.local",
        "a/../b.py",
        "credentials.json",
        "app_password_store.json",
        "passwords.txt",
        "token.json",
        "api_key.pem",
        "private_key.key",
        "a/.git/file.py",
        "a//b.py",
    ],
)
def test_reject_paths(path):
    with pytest.raises(WorkspaceError):
        safe_relative(path)


@pytest.mark.parametrize(
    "path",
    [
        "password_checker.py",
        "tests/test_password_checker.py",
        "secret_utils.py",
        "token_budget.py",
        "tests/test_token_validation.py",
        "credentials_checker.py",
    ],
)
def test_legitimate_source_names_with_sensitive_words_are_allowed(path):
    assert safe_relative(path).as_posix() == path


def test_edits_are_isolated_and_deletion_requires_permission(workspace):
    assert workspace.files() == ["module.py"]
    edit = FileEdit(path="module.py", operation="modify", content="value = 2\n")
    workspace.apply([edit], [])
    assert workspace.read("module.py") == "value = 2\n"
    assert workspace.base.joinpath("module.py").read_text() == "value = 1\n"
    assert workspace.task.parent.parent.joinpath("source/module.py").read_text() == "value = 1\n"
    deletion = FileEdit(path="module.py", operation="delete", content="")
    with pytest.raises(WorkspaceError):
        workspace.apply([deletion], [])
    assert workspace.changes()[0] == ["module.py"]
    workspace.apply([deletion], ["module.py"])
    assert not workspace.work.joinpath("module.py").exists()


def test_link_and_sensitive_content_rejected(workspace):
    with pytest.raises(WorkspaceError):
        workspace.apply(
            [FileEdit(path="bad.py", operation="create", content="-----BEGIN PRIVATE KEY-----")], []
        )
    with pytest.raises(WorkspaceError):
        workspace.apply(
            [FileEdit(path="module.py", operation="modify", content="x")], [], tests_only=True
        )


def test_task_workspace_has_no_automatic_git_branch(workspace):
    workspace.apply([FileEdit(path="module.py", operation="modify", content="value = 2\n")], [])
    assert not (workspace.work / ".git").exists()
    assert not (workspace.task / "deployments").exists()
    assert workspace.changes()[0] == ["module.py"]


def test_deployment_rejects_changes_after_review(workspace):
    settings = Settings(workspace_root=workspace.task.parent)
    service = ExecutionService(settings)
    report = ExecutionReport(
        workspace_id=workspace.task_id, snapshot_digest=workspace.digest(),
        started_at=datetime.now(UTC),
    )
    workspace.apply([FileEdit(path="module.py", operation="modify", content="value = 3\n")], [])
    with pytest.raises(DeploymentError, match="after review"):
        service.deployment.approved_changes(workspace, report)


def test_hard_links_are_rejected(workspace, tmp_path):
    os.link(workspace.work / "module.py", tmp_path / "linked.py")
    with pytest.raises(WorkspaceError):
        workspace.read("module.py")


def test_worker_requires_signature_and_writes_real_files(tmp_path):
    settings = Settings(
        execution_enabled=True,
        workspace_root=tmp_path / "tasks",
        sandbox_token="test-only-signing-secret",
    )
    task_id = uuid4()
    source = tmp_path / "source"
    source.mkdir()
    (source / "module.py").write_text("value = 1\n")
    workspace = Workspace(settings.workspace_root, task_id)
    workspace.prepare(source)
    request = WorkerRequest(
        operation="develop",
        task_id=task_id,
        request="Change value",
        plan=Plan(
            summary="Change",
            steps=[
                {"title": "Edit", "description": "Change value", "expected_outcome": "Value is 2"}
            ],
        ),
    )
    with pytest.raises(WorkspaceError):
        authorize(request, settings)

    class TestModel:
        async def structured(self, schema, instruction, data, **kwargs):
            if schema.__name__ == "FileSelection":
                return schema(paths=["module.py"]), {}
            assert data["contents"]["module.py"] == "value = 1\n"
            return schema(
                edits=[{"path": "module.py", "operation": "modify", "content": "value = 2\n"}],
                summary="Updated value",
                implementation_tasks=["Update value"],
            ), {}

    result = asyncio.run(run_worker(sign(request, settings), settings, TestModel()))
    assert result.changed_files == ["module.py"]
    assert workspace.read("module.py") == "value = 2\n"
