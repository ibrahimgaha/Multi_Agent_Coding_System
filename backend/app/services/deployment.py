"""Deterministic, create-only GitHub deployment of an approved workspace."""

import base64
import hashlib
import os
import re
import subprocess
import tempfile
from contextlib import nullcontext
from pathlib import Path
from urllib.parse import quote
from uuid import UUID, uuid4

from app.core.config import Settings
from app.schemas.execution import DeploymentReport, ExecutionReport
from app.services.workspace import (
    Workspace,
    checked_path,
    linked,
    read_text,
    safe_relative,
    validate_edit_content,
)


class DeploymentError(Exception):
    """A safe, user-facing deployment error."""


def validate_branch_name(branch: str) -> str:
    if (
        not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._/-]{0,199}", branch)
        or branch.casefold() in {"main", "master", "head"}
        or branch.lower().startswith("refs/")
        or ".." in branch
        or "//" in branch
        or branch.endswith(("/", "."))
        or any(part.startswith(".") or part.lower().endswith(".lock") for part in branch.split("/"))
    ):
        raise DeploymentError("Use a valid new branch name other than main or master.")
    return branch


def repository_url(value: str) -> str:
    match = re.fullmatch(
        r"https://github\.com/([A-Za-z0-9][A-Za-z0-9-]*)/([A-Za-z0-9_.-]+?)(?:\.git)?",
        value,
    )
    if not match or match.group(2) in {".", ".."}:
        raise DeploymentError("Configure a valid HTTPS GitHub repository URL.")
    return f"https://github.com/{match.group(1)}/{match.group(2)}.git"


def validate_deployment_content(path: str, content: str) -> None:
    safe_relative(path)
    validate_edit_content(content)
    if re.search(r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
                 r"(?:AKIA|ASIA)[A-Z0-9]{16}|(?:sk-|xai-|gsk_)[A-Za-z0-9_-]{16,}", path):
        raise DeploymentError("A file path contains possible credentials.")
    if re.search(
        r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
        r"AKIA[A-Z0-9]{16}|ASIA[A-Z0-9]{16})\b|"
        r"^\s*(?:export\s+)?(?:[A-Z0-9_]*(?:PASSWORD|SECRET|TOKEN|API_KEY|PRIVATE_KEY))"
        r"\s*=\s*[^\s#'\"\x00]{8,}\s*$",
        content,
        re.MULTILINE,
    ) or re.search(
        r"""(?i)\b(?:[a-z0-9_]*(?:password|secret|token|api_key|private_key|access_key))"""
        r"""['"]?\s*[:=]\s*['"][^'"\s]{8,}['"]""",
        content,
    ):
        raise DeploymentError("A changed file contains possible credentials. Remove them first.")


class Git:
    def __init__(self, token: str):
        self.token = token

    def run(self, args: list[str], cwd: Path | None = None) -> str:
        auth = base64.b64encode(f"x-access-token:{self.token}".encode()).decode()
        env = {
            key: value
            for key, value in os.environ.items()
            if key.upper() in {"PATH", "SYSTEMROOT", "HOME", "TEMP", "TMP"}
        }
        env.update(
            {
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_TERMINAL_PROMPT": "0",
                "GIT_CONFIG_COUNT": "1",
                "GIT_CONFIG_KEY_0": "http.https://github.com/.extraHeader",
                "GIT_CONFIG_VALUE_0": f"Authorization: Basic {auth}",
                "GIT_ALLOW_PROTOCOL": "https",
            }
        )
        command = [
            "git",
            "-c",
            f"core.hooksPath={os.devnull}",
            "-c",
            "credential.helper=",
            "-c",
            "http.followRedirects=false",
            "-c",
            "core.autocrlf=false",
            "-c",
            "user.name=Coding System",
            "-c",
            "user.email=coding-system@localhost",
            *args,
        ]
        try:
            with (tempfile.TemporaryDirectory() if cwd is None else nullcontext(cwd)) as directory:
                if cwd is None:
                    env["GIT_CEILING_DIRECTORIES"] = str(directory)
                result = subprocess.run(
                    command,
                    cwd=directory,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=120,
                    check=False,
                )
        except subprocess.TimeoutExpired:
            raise DeploymentError("Git timed out. Check the remote before retrying.") from None
        except (OSError, UnicodeError):
            raise DeploymentError("Git could not be started.") from None
        if result.returncode:
            error = result.stderr.lower()
            if any(word in error for word in ("authentication", "403", "401", "permission denied")):
                message = "GitHub authentication or repository permission failed."
            elif "stale info" in error or "already exists" in error:
                message = "The remote branch already exists."
            elif any(word in error for word in ("resolve host", "connection", "network")):
                message = "GitHub could not be reached."
            else:
                message = "Git operation failed. Check repository access and branch rules."
            raise DeploymentError(message)
        return result.stdout.strip()


class DeploymentAgent:
    def __init__(self, settings: Settings):
        self.settings = settings

    def connection(self) -> tuple[Git, str]:
        token = self.settings.github_token
        if not token or not token.get_secret_value().strip():
            raise DeploymentError("Configure GITHUB_TOKEN on the backend before deploying.")
        return Git(token.get_secret_value()), repository_url(self.settings.github_repository_url)

    @staticmethod
    def remote_refs(git: Git, url: str) -> tuple[str | None, dict[str, str]]:
        output = git.run(["ls-remote", "--symref", url, "HEAD", "refs/heads/*"])
        default, refs = None, {}
        for line in output.splitlines():
            value, _, ref = line.partition("\t")
            if value.startswith("ref: ") and ref == "HEAD":
                default = value[5:].removeprefix("refs/heads/")
            elif ref.startswith("refs/heads/") and re.fullmatch(r"[0-9a-f]{40,64}", value):
                refs[ref.removeprefix("refs/heads/")] = value
        return default, refs

    @staticmethod
    def approved_changes(workspace: Workspace, report: ExecutionReport) -> dict[str, str | None]:
        if not report.snapshot_digest or workspace.digest() != report.snapshot_digest:
            raise DeploymentError("Workspace changed after review. Deployment was not started.")
        test = next((event for event in reversed(report.history) if event.agent == "test"), None)
        review = next(
            (event for event in reversed(report.history) if event.agent == "review"), None
        )
        if (
            not test
            or test.status != "completed"
            or not test.result
            or not test.result.test
            or not test.result.test.passed
            or test.result.test.command[:3] != ["python", "-m", "pytest"]
            or test.result.task_id != workspace.task_id
            or not review
            or review.status != "completed"
            or not review.result
            or not review.result.review
            or review.result.task_id != workspace.task_id
            or any(f.severity == "critical" for f in review.result.review.findings)
        ):
            raise DeploymentError("A passing test run and completed review are required.")
        paths, diff = workspace.changes()
        if not paths or paths != report.changed_files or diff != report.diff:
            raise DeploymentError("The approved change set no longer matches the workspace.")
        files = set(workspace.files())
        changes = {}
        for path in paths:
            safe_relative(path)
            content = workspace.read(path) if path in files else None
            validate_deployment_content(path, content or "")
            changes[path] = content
        if workspace.digest() != report.snapshot_digest:
            raise DeploymentError("Workspace changed while preparing deployment.")
        return changes

    @staticmethod
    def checkout_path(workspace: Workspace, checkout_id: UUID) -> Path:
        parent = workspace.task / "deployments"
        if not workspace.task.is_dir() or linked(workspace.task):
            raise DeploymentError("Task workspace is unavailable.")
        if parent.exists() and linked(parent):
            raise DeploymentError("Deployment directory is protected.")
        parent.mkdir(exist_ok=True)
        path = parent / str(checkout_id)
        if path.exists() and linked(path):
            raise DeploymentError("Deployment directory is protected.")
        return path

    def prepare(
        self, workspace: Workspace, report: ExecutionReport, branch: str
    ) -> DeploymentReport:
        branch = validate_branch_name(branch)
        if (
            not report.deployment
            or report.deployment.status != "approved"
            or (report.deployment.branch != branch)
        ):
            raise DeploymentError("Explicit deployment approval is required.")
        git, url = self.connection()
        git.run(["check-ref-format", f"refs/heads/{branch}"])
        changes = self.approved_changes(workspace, report)
        default, refs = self.remote_refs(git, url)
        if branch in refs or (default and branch.casefold() == default.casefold()):
            raise DeploymentError("The requested branch already exists or is the default branch.")
        if refs and (not default or default not in refs):
            raise DeploymentError("The repository has no usable default branch.")
        checkout_id = uuid4()
        checkout = self.checkout_path(workspace, checkout_id)
        if refs:
            git.run(["clone", "--no-tags", "--single-branch", "--", url, str(checkout)])
            git.run(["switch", "--no-track", "-c", branch], checkout)
        else:
            checkout.mkdir()
            git.run(["init", f"--initial-branch={branch}"], checkout)
            git.run(["remote", "add", "origin", url], checkout)
        base_files = set(workspace.files(base=True))
        for path, content in changes.items():
            target = checked_path(checkout, path)
            if refs:
                baseline = (
                    read_text(checked_path(workspace.base, path)) if path in base_files else None
                )
                remote = read_text(target) if target.exists() else None
                if remote != baseline:
                    raise DeploymentError(
                        f"Target repository differs from the task baseline at {path}."
                    )
            if content is None:
                if target.exists():
                    target.unlink()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8", newline="")
        staged = [path for path, content in changes.items() if refs or content is not None]
        if not staged:
            raise DeploymentError("There are no files to deploy to the empty repository.")
        git.run(["--literal-pathspecs", "add", "--force", "--all", "--", *staged], checkout)
        indexed = git.run(
            ["--literal-pathspecs", "ls-files", "--stage", "-z", "--", *staged], checkout
        )
        entries = {}
        for entry in indexed.split("\0"):
            if not entry:
                continue
            metadata, _, path = entry.partition("\t")
            mode, blob, stage = metadata.split()
            if mode not in {"100644", "100755"} or stage != "0":
                raise DeploymentError("The staged files contain an unsupported Git entry.")
            entries[path] = blob
        for path, content in changes.items():
            if content is None:
                if path in entries:
                    raise DeploymentError("A deleted file remains in the Git index.")
            else:
                data = content.encode("utf-8")
                expected = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                if entries.get(path) != expected:
                    raise DeploymentError(f"Git changed the approved content of {path}.")
        changed_index = set(filter(None, git.run(
            ["diff", "--cached", "--name-only", "--no-renames", "-z"], checkout
        ).split("\0")))
        if changed_index != set(staged):
            raise DeploymentError("The Git index does not match the approved change set.")
        git.run(["commit", "-m", f"Implement task {workspace.task_id}"], checkout)
        commit = git.run(["rev-parse", "HEAD"], checkout)
        return DeploymentReport(
            status="prepared", branch=branch, commit=commit, checkout_id=checkout_id
        )

    def push(self, workspace: Workspace, report: ExecutionReport) -> DeploymentReport:
        deployment = report.deployment
        if (
            not deployment
            or deployment.status != "prepared"
            or not deployment.branch
            or not deployment.commit
            or not deployment.checkout_id
        ):
            raise DeploymentError("Prepared deployment is missing.")
        branch = validate_branch_name(deployment.branch)
        git, url = self.connection()
        self.approved_changes(workspace, report)
        checkout = self.checkout_path(workspace, deployment.checkout_id)
        if git.run(["rev-parse", "HEAD"], checkout) != deployment.commit:
            raise DeploymentError("Prepared commit changed. Deployment was stopped.")
        default, refs = self.remote_refs(git, url)
        if refs.get(branch) == deployment.commit:
            return self.success(url, branch, deployment.commit, deployment.checkout_id)
        if branch in refs or (default and branch.casefold() == default.casefold()):
            raise DeploymentError("The requested branch already exists.")
        ref = f"refs/heads/{branch}"
        try:
            git.run(
                [
                    "push",
                    "--no-follow-tags",
                    f"--force-with-lease={ref}:",
                    url,
                    f"{deployment.commit}:{ref}",
                ],
                checkout,
            )
        except DeploymentError:
            # A timeout may occur after GitHub accepted the push. Never overwrite on retry.
            try:
                _, after = self.remote_refs(git, url)
            except DeploymentError:
                return deployment.model_copy(
                    update={
                        "status": "uncertain",
                        "error": "Push outcome is unknown. Check GitHub for the reported commit.",
                    }
                )
            if after.get(branch) == deployment.commit:
                return self.success(url, branch, deployment.commit, deployment.checkout_id)
            raise
        return self.success(url, branch, deployment.commit, deployment.checkout_id)

    @staticmethod
    def success(url: str, branch: str, commit: str, checkout_id: UUID) -> DeploymentReport:
        page = url.removesuffix(".git") + "/tree/" + quote(branch, safe="/")
        return DeploymentReport(
            status="deployed", branch=branch, commit=commit, url=page, checkout_id=checkout_id
        )
