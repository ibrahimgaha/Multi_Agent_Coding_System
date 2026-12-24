import subprocess
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from app.core.config import Settings
from app.schemas.execution import (
    DeploymentReport,
    ExecutionEvent,
    ExecutionReport,
    FileEdit,
    Review,
    WorkerResult,
)
from app.schemas.execution import (
    TestReport as PytestReport,
)
from app.services.deployment import (
    DeploymentAgent,
    DeploymentError,
    Git,
    repository_url,
    validate_branch_name,
    validate_deployment_content,
)
from app.services.workspace import Workspace, WorkspaceError

URL = "https://github.com/ibrahimgaha/agent-generated-projects.git"


def prepare_approved(agent, workspace, report, branch):
    report.deployment = DeploymentReport(status="approved", branch=branch)
    return agent.prepare(workspace, report, branch)


def git_command(*args, cwd=None):
    result = subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "core.hooksPath=disabled-hooks",
            *args,
        ],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


class LocalGit:
    def __init__(self, remote):
        self.remote = remote
        self.calls = []
        self.before_push = None

    def run(self, args, cwd=None):
        self.calls.append(args[0])
        if args[0] == "push" and self.before_push:
            self.before_push()
        mapped = [str(self.remote) if arg == URL else arg for arg in args]
        try:
            return git_command(*mapped, cwd=cwd)
        except subprocess.CalledProcessError:
            raise DeploymentError("Git operation failed.") from None


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "module.py").write_text("value = 1\n", encoding="utf-8")
    workspace = Workspace(tmp_path / "tasks", uuid4())
    workspace.prepare(source)
    workspace.apply(
        [
            FileEdit(path="module.py", operation="modify", content="value = 2\n"),
            FileEdit(path="new.py", operation="create", content="answer = 42\n"),
        ],
        [],
    )
    paths, diff = workspace.changes()
    now = datetime.now(UTC)
    report = ExecutionReport(
        workspace_id=workspace.task_id,
        started_at=now,
        changed_files=paths,
        diff=diff,
        snapshot_digest=workspace.digest(),
        history=[
            ExecutionEvent(
                agent="test",
                status="completed",
                timestamp=now,
                duration_seconds=0,
                result=WorkerResult(
                    operation="test",
                    task_id=workspace.task_id,
                    test=PytestReport(
                        command=["python", "-m", "pytest"],
                        exit_code=0,
                        stdout="passed",
                        stderr="",
                        duration_seconds=0,
                        timed_out=False,
                    ),
                ),
            ),
            ExecutionEvent(
                agent="review",
                status="completed",
                timestamp=now,
                duration_seconds=0,
                result=WorkerResult(
                    operation="review",
                    task_id=workspace.task_id,
                    review=Review(findings=[], summary="Approved"),
                ),
            ),
        ],
    )
    remote = tmp_path / "remote.git"
    git_command("init", "--bare", "--initial-branch=main", str(remote))
    local = LocalGit(remote)
    agent = DeploymentAgent(Settings(github_token="test-only"))
    monkeypatch.setattr(agent, "connection", lambda: (local, URL))
    return agent, local, workspace, report, remote, source


def seed_remote(remote, source, tmp_path):
    seed = tmp_path / "seed"
    git_command("init", "--initial-branch=main", str(seed))
    (seed / "module.py").write_text(
        (source / "module.py").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (seed / "unrelated.py").write_text("keep = True\n", encoding="utf-8")
    git_command("add", ".", cwd=seed)
    git_command("commit", "-m", "Initial", cwd=seed)
    git_command("push", str(remote), "HEAD:refs/heads/main", cwd=seed)


@pytest.mark.parametrize(
    "branch",
    [
        "",
        "main",
        "MAIN",
        "master",
        "HEAD",
        "-option",
        "../bad",
        "a..b",
        "a//b",
        "a/.hidden",
        "a.lock",
        "a/",
        "a.",
        "a b",
        "a@{b}",
        "refs/heads/../main",
    ],
)
def test_invalid_branches(branch):
    with pytest.raises(DeploymentError):
        validate_branch_name(branch)


def test_repository_and_secret_validation():
    assert validate_branch_name("feature/grade-1") == "feature/grade-1"
    assert repository_url(URL) == URL
    for url in (
        "https://user:token@github.com/a/b",
        "https://example.com/a/b",
        "https://github.com/a/../b",
    ):
        with pytest.raises(DeploymentError):
            repository_url(url)
    for path in (".env", "config/credentials.json", "../escape.py", "credentials.json"):
        with pytest.raises(WorkspaceError):
            validate_deployment_content(path, "value = 1")
    with pytest.raises(DeploymentError):
        validate_deployment_content("module.py", "token = '" + "ghp_" + "A" * 36 + "'")
    with pytest.raises(DeploymentError, match="credentials"):
        validate_deployment_content("settings.py", 'GITHUB_TOKEN = "test-secret-value"')
    with pytest.raises(DeploymentError, match="credentials"):
        validate_deployment_content("ghp_" + "A" * 36 + ".py", "value = 1")


def test_git_errors_do_not_expose_credentials(monkeypatch, tmp_path):
    token = "test-only-credential"
    seen = []

    def failing(command, **kwargs):
        seen.append((command, kwargs["env"]))
        return subprocess.CompletedProcess(command, 1, "", f"Authentication failed {token}")

    monkeypatch.setattr(subprocess, "run", failing)
    with pytest.raises(DeploymentError, match="authentication") as exc:
        Git(token).run(["ls-remote", URL], tmp_path)
    command, env = seen[0]
    assert token not in " ".join(command)
    assert token not in str(exc.value)
    assert env["GIT_CONFIG_KEY_0"] == "http.https://github.com/.extraHeader"


@pytest.mark.parametrize("empty", [True, False])
def test_real_git_create_only_deployment(deployment, tmp_path, empty):
    agent, local, workspace, report, remote, source = deployment
    if not empty:
        seed_remote(remote, source, tmp_path)
    assert not (workspace.work / ".git").exists()
    assert not (workspace.task / "deployments").exists()
    prepared = prepare_approved(agent, workspace, report, "feature/grades")
    assert prepared.status == "prepared"
    assert "push" not in local.calls
    report.deployment = prepared
    deployed = agent.push(workspace, report)
    assert deployed.status == "deployed"
    assert (
        deployed.url
        == "https://github.com/ibrahimgaha/agent-generated-projects/tree/feature/grades"
    )
    assert (
        git_command("--git-dir", str(remote), "rev-parse", "refs/heads/feature/grades")
        == deployed.commit
    )
    assert git_command("--git-dir", str(remote), "show", "feature/grades:module.py") == "value = 2"
    if not empty:
        assert git_command("--git-dir", str(remote), "show", "main:module.py") == "value = 1"
        assert (
            git_command("--git-dir", str(remote), "show", "feature/grades:unrelated.py")
            == "keep = True"
        )
    assert workspace.read("module.py") == "value = 2\n"
    pushes = local.calls.count("push")
    assert agent.push(workspace, report).commit == deployed.commit
    assert local.calls.count("push") == pushes


def test_existing_and_concurrently_created_branches_are_never_overwritten(deployment, tmp_path):
    agent, local, workspace, report, remote, source = deployment
    seed_remote(remote, source, tmp_path)
    with pytest.raises(DeploymentError):
        prepare_approved(agent, workspace, report, "main")
    main = git_command("--git-dir", str(remote), "rev-parse", "main")
    git_command("--git-dir", str(remote), "update-ref", "refs/heads/existing", main)
    with pytest.raises(DeploymentError, match="already exists"):
        prepare_approved(agent, workspace, report, "existing")
    report.deployment = prepare_approved(agent, workspace, report, "racing")
    local.before_push = lambda: git_command(
        "--git-dir", str(remote), "update-ref", "refs/heads/racing", main
    )
    with pytest.raises(DeploymentError):
        agent.push(workspace, report)
    assert git_command("--git-dir", str(remote), "rev-parse", "racing") == main
    assert workspace.read("module.py") == "value = 2\n"


def test_baseline_conflict_and_git_failure_preserve_workspace(deployment, tmp_path):
    agent, local, workspace, report, remote, source = deployment
    (source / "module.py").write_text("value = 99\n", encoding="utf-8")
    seed_remote(remote, source, tmp_path)
    with pytest.raises(DeploymentError, match="differs"):
        prepare_approved(agent, workspace, report, "feature")
    assert "push" not in local.calls
    assert workspace.read("module.py") == "value = 2\n"


def test_stale_review_and_secrets_block_deployment(deployment):
    agent, local, workspace, report, _, _ = deployment
    (workspace.work / "module.py").write_text("value = 3\n", encoding="utf-8")
    with pytest.raises(DeploymentError, match="after review"):
        prepare_approved(agent, workspace, report, "feature")
    assert "push" not in local.calls
    secret = "ghp_" + "A" * 36
    (workspace.work / "module.py").write_text(f"value = '{secret}'\n", encoding="utf-8")
    report.changed_files, report.diff = workspace.changes()
    report.snapshot_digest = workspace.digest()
    with pytest.raises(DeploymentError, match="credentials"):
        prepare_approved(agent, workspace, report, "feature")
    assert "push" not in local.calls


def test_missing_review_and_credentials_fail_closed(deployment):
    agent, local, workspace, report, _, _ = deployment
    report.history.pop()
    with pytest.raises(DeploymentError, match="review"):
        prepare_approved(agent, workspace, report, "feature")
    with pytest.raises(DeploymentError, match="GITHUB_TOKEN"):
        DeploymentAgent(Settings(github_token=None)).connection()
    assert "push" not in local.calls


def test_no_git_operations_without_explicit_approval(deployment):
    agent, local, workspace, report, _, _ = deployment
    with pytest.raises(DeploymentError, match="Explicit deployment approval"):
        agent.prepare(workspace, report, "feature")
    report.deployment = DeploymentReport(status="approved", branch="different")
    with pytest.raises(DeploymentError, match="Explicit deployment approval"):
        agent.prepare(workspace, report, "feature")
    with pytest.raises(DeploymentError, match="Prepared deployment"):
        agent.push(workspace, report)
    assert local.calls == []


def test_uncertain_push_is_reconciled_without_overwriting(deployment, monkeypatch):
    agent, local, workspace, report, remote, _ = deployment
    report.deployment = prepare_approved(agent, workspace, report, "feature")
    original = local.run
    pushed = False

    def interrupted(args, cwd=None):
        nonlocal pushed
        if args[0] == "push":
            original(args, cwd)
            pushed = True
            raise DeploymentError("Git timed out.")
        if pushed and args[0] == "ls-remote":
            raise DeploymentError("GitHub could not be reached.")
        return original(args, cwd)

    monkeypatch.setattr(local, "run", interrupted)
    result = agent.push(workspace, report)
    assert result.status == "uncertain"
    assert result.commit == git_command("--git-dir", str(remote), "rev-parse", "feature")
    monkeypatch.setattr(local, "run", original)
    assert agent.push(workspace, report).status == "deployed"
    assert local.calls.count("push") == 1
