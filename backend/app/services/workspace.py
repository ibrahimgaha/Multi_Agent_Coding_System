"""Bounded, task-local repository access. No shell or source-tree writes."""

import difflib
import hashlib
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path, PurePosixPath, PureWindowsPath
from uuid import UUID

from app.schemas.execution import FileEdit

MAX_FILE = 100_000
MAX_FILES = 1500
MAX_TOTAL = 20_000_000
EXTENSIONS = {
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".css",
    ".html",
    ".md",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".sql",
    ".txt",
    ".sh",
    ".go",
    ".rs",
    ".java",
}
EXCLUDED = {
    "node_modules",
    "venv",
    "__pycache__",
    "dist",
    "build",
    "coverage",
    "vendor",
    "secrets",
    "credentials",
    "config",
    "private",
}
SENSITIVE = re.compile(
    r"(?i)(?<![a-z0-9])(?:secrets?|credentials?|passwords?|passwd|tokens?|"
    r"api[._-]?keys?|private[._-]?keys?)(?![a-z0-9])"
)
SENSITIVE_DIRECTORIES = re.compile(
    r"(?i)^(?:secrets?|credentials?|passwords?|passwd|tokens?|api[._-]?keys?|"
    r"private[._-]?keys?)$"
)
SENSITIVE_STORAGE_SUFFIXES = {
    ".json", ".yaml", ".yml", ".toml", ".ini", ".env", ".txt", ".pem", ".key",
    ".cfg", ".conf", ".db", ".sqlite", ".sqlite3",
}
RESERVED = re.compile(r"(?i)^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)")
KEY_MATERIAL = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:sk-|xai-|gsk_)[A-Za-z0-9_-]{16,}"
    r"|(?i:(?:password|api_key|secret|access_token)\s*[:=]\s*['\"][^'\"\s]{8,}['\"])"
    r"|(?i:(?:postgres(?:ql)?|mysql|redis)://[^\s/:]+:[^\s/@]+@)"
)


class WorkspaceError(Exception):
    pass


def sensitive_filename(name: str) -> bool:
    if name.lower().startswith(".env"):
        return True
    suffix = Path(name).suffix.lower()
    return suffix in SENSITIVE_STORAGE_SUFFIXES and bool(SENSITIVE.search(Path(name).stem))


def linked(path: Path) -> bool:
    info = path.lstat()
    return (
        stat.S_ISLNK(info.st_mode)
        or bool(
            getattr(info, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        )
        or (stat.S_ISREG(info.st_mode) and info.st_nlink > 1)
    )


def safe_relative(value: str) -> Path:
    posix = PurePosixPath(value)
    if (
        not value
        or "\\" in value
        or ":" in value
        or "\x00" in value
        or posix.is_absolute()
        or PureWindowsPath(value).drive
        or any(p in ("", ".", "..") for p in value.split("/"))
    ):
        raise WorkspaceError("Invalid repository path.")
    if (
        any(p.startswith(".") or p.lower() in EXCLUDED for p in posix.parts)
        or any(SENSITIVE_DIRECTORIES.fullmatch(p) for p in posix.parts[:-1])
        or sensitive_filename(posix.name)
    ):
        raise WorkspaceError("Protected repository path.")
    if any(
        RESERVED.match(p) or p.endswith((" ", ".")) or any(ord(c) < 32 for c in p)
        for p in posix.parts
    ):
        raise WorkspaceError("Invalid repository path.")
    if Path(posix.name).suffix.lower() not in EXTENSIONS and posix.name not in {
        "Dockerfile",
        "Makefile",
    }:
        raise WorkspaceError("Unsupported file type.")
    return Path(*posix.parts)


def normalize_repository_path(value: str) -> str:
    """Normalize model path spelling while rejecting traversal and absolute paths."""
    value = value.replace("\\", "/")
    if value.startswith("/") or ".." in value.split("/"):
        raise WorkspaceError("Invalid repository path.")
    normalized = "/".join(part for part in value.split("/") if part not in ("", "."))
    safe_relative(normalized)
    return normalized


def validate_edit_content(content: str) -> None:
    if KEY_MATERIAL.search(content) or "\x00" in content:
        raise WorkspaceError("Protected file content.")


def checked_path(root: Path, value: str) -> Path:
    relative = safe_relative(value)
    path = root
    if not root.is_dir() or linked(root):
        raise WorkspaceError("Workspace is unavailable.")
    for part in relative.parts:
        path = path / part
        if path.exists() or path.is_symlink():
            if linked(path):
                raise WorkspaceError("Links are not permitted.")
    if not path.resolve().is_relative_to(root.resolve()):
        raise WorkspaceError("Path is outside the workspace.")
    return path


def read_text(path: Path) -> str:
    if not path.is_file() or path.stat().st_size > MAX_FILE or linked(path):
        raise WorkspaceError("File is unavailable or exceeds the size limit.")
    try:
        content = path.read_text(encoding="utf-8")
    except (UnicodeError, OSError):
        raise WorkspaceError("File is not readable UTF-8 text.") from None
    if "\x00" in content or KEY_MATERIAL.search(content):
        raise WorkspaceError("Protected file content.")
    return content


class Workspace:
    def __init__(self, root: Path, task_id: UUID):
        self.task_id = task_id
        self.task = root.resolve() / str(task_id)
        self.work = self.task / "work"
        self.base = self.task / "base"

    def prepare(self, source: Path) -> bool:
        source = source.resolve()
        if (
            not source.is_dir()
            or linked(source)
            or source.is_relative_to(self.task)
            or self.task.is_relative_to(source)
        ):
            raise WorkspaceError("Source and workspace must be separate directories.")
        if self.task.exists():
            raise WorkspaceError("Task workspace already exists.")
        self.work.mkdir(parents=True)
        self.base.mkdir()
        count = total = 0
        try:
            for directory, dirs, files in os.walk(source, followlinks=False):
                folder = Path(directory)
                dirs[:] = [
                    d
                    for d in dirs
                    if not d.startswith(".")
                    and d.lower() not in EXCLUDED
                    and not SENSITIVE_DIRECTORIES.fullmatch(d)
                    and not linked(folder / d)
                ]
                for name in files:
                    rel = (folder / name).relative_to(source).as_posix()
                    try:
                        safe_relative(rel)
                        content = read_text(folder / name)
                    except WorkspaceError:
                        continue
                    count += 1
                    total += len(content.encode("utf-8"))
                    if count > MAX_FILES or total > MAX_TOTAL:
                        raise WorkspaceError("Repository exceeds snapshot limits.")
                    for root in (self.work, self.base):
                        target = checked_path(root, rel)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_text(content, encoding="utf-8", newline="")
        except Exception:
            shutil.rmtree(self.task)
            raise
        return (source / ".git").is_dir() and not linked(source / ".git")

    def files(self, base: bool = False) -> list[str]:
        root = self.base if base else self.work
        result = []
        for directory, dirs, files in os.walk(root, followlinks=False):
            folder = Path(directory)
            dirs[:] = [d for d in dirs if not d.startswith(".") and not linked(folder / d)]
            for name in files:
                rel = (folder / name).relative_to(root).as_posix()
                try:
                    checked_path(root, rel)
                except WorkspaceError:
                    continue
                result.append(rel)
        return sorted(result)

    def read(self, path: str) -> str:
        return read_text(checked_path(self.work, path))

    def search(self, term: str) -> list[str]:
        if not term or len(term) > 200:
            raise WorkspaceError("Invalid search term.")
        return [p for p in self.files() if term.casefold() in self.read(p).casefold()][:100]

    def apply(self, edits: list[FileEdit], deletions: list[str], tests_only: bool = False):
        seen = set()
        targets = []
        for edit in edits:
            name = normalize_repository_path(edit.path)
            path = checked_path(self.work, name)
            key = os.path.normcase(str(path))
            if key in seen:
                raise WorkspaceError(f"Duplicate edit target: {name}.")
            seen.add(key)
            if tests_only and not (
                any(p in {"test", "tests"} for p in name.split("/")[:-1])
                or path.name.startswith("test_")
            ):
                raise WorkspaceError("Testing Agent may only edit test files.")
            if tests_only and edit.operation != "create":
                raise WorkspaceError("Testing Agent may only add tests.")
            if edit.operation == "delete" and name not in deletions:
                raise WorkspaceError("Deletion was not explicitly approved.")
            if (edit.operation == "create") == path.exists():
                raise WorkspaceError("Edit operation does not match file state.")
            validate_edit_content(edit.content)
            targets.append((edit, path, name))
        for edit, path, _ in targets:
            if edit.operation == "delete":
                path.unlink()
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(edit.content, encoding="utf-8", newline="")
        return sorted(name for _, _, name in targets)

    def changes(self) -> tuple[list[str], str]:
        before, after = set(self.files(True)), set(self.files())
        changed, chunks = [], []
        for name in sorted(before | after):
            old = read_text(checked_path(self.base, name)) if name in before else ""
            new = self.read(name) if name in after else ""
            if old == new and name in before and name in after:
                continue
            changed.append(name)
            chunks.extend(
                difflib.unified_diff(
                    old.splitlines(keepends=True),
                    new.splitlines(keepends=True),
                    fromfile="a/" + name,
                    tofile="b/" + name,
                )
            )
        diff = "".join(chunks)
        if len(diff) > 60_000:
            raise WorkspaceError(
                "Changes exceed the review limit. Split the task into smaller changes."
            )
        return changed, diff

    def digest(self) -> str:
        digest = hashlib.sha256()
        for name in self.files():
            data = self.read(name).encode("utf-8")
            digest.update(name.encode("utf-8") + b"\x00")
            digest.update(len(data).to_bytes(8, "big") + data)
        return digest.hexdigest()

    def git(self, *args: str) -> str:
        # Ignore host Git configuration and hooks. Arguments are selected by application code.
        env = {k: v for k, v in os.environ.items() if k in {"PATH", "SYSTEMROOT", "HOME"}}
        env.update(
            {
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_TERMINAL_PROMPT": "0",
            }
        )
        try:
            result = subprocess.run(
                [
                    "git",
                    "-c",
                    "core.hooksPath=" + os.devnull,
                    "-c",
                    "user.name=Coding System",
                    "-c",
                    "user.email=coding-system@localhost",
                    *args,
                ],
                cwd=self.work,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
        except (OSError, subprocess.SubprocessError):
            raise WorkspaceError("Git operation failed.") from None
        return result.stdout.strip()

    def init_git(self, task_id: UUID) -> str:
        branch = f"task/{task_id}"
        self.git("init", "-b", branch)
        self.git("add", "--all")
        self.git("commit", "--allow-empty", "-m", "Task workspace baseline")
        return branch

    def commit(self, task_id: UUID) -> str:
        changed, _ = self.changes()
        self.git("--literal-pathspecs", "add", "--all", "--", *changed)
        self.git("commit", "-m", f"Implement task {task_id}")
        return self.git("rev-parse", "HEAD")
