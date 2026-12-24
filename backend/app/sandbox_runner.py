"""Internal fixed-purpose Docker runner. The Docker socket is never given to agents."""

import hmac
import io
import os
import re
import subprocess
import tarfile
import threading
import time
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from redis import Redis
from redis.exceptions import RedisError

from app.schemas.execution import TestReport
from app.services.task_cancellation import cancellation_key
from app.services.workspace import MAX_FILE, MAX_FILES, MAX_TOTAL, WorkspaceError, safe_relative

app = FastAPI()
IMAGE = "coding-system-pytest:phase3"
OUTPUT_LIMIT = 64000


class TestInput(BaseModel):
    files: dict[str, str] = Field(max_length=MAX_FILES)
    task_id: UUID | None = None
    test_paths: list[str] | None = Field(default=None, min_length=1, max_length=MAX_FILES)


@app.middleware("http")
async def authenticate(request: Request, call_next):
    if request.url.path != "/health":
        token = os.environ.get("SANDBOX_TOKEN", "")
        if not token or not hmac.compare_digest(request.headers.get("X-Sandbox-Token", ""), token):
            return __import__("starlette.responses", fromlist=["JSONResponse"]).JSONResponse(
                {"detail": "Unauthorized"}, status_code=401
            )
        try:
            size = int(request.headers.get("content-length", "0"))
        except ValueError:
            size = MAX_TOTAL * 3
        if size > MAX_TOTAL * 3:
            return __import__("starlette.responses", fromlist=["JSONResponse"]).JSONResponse(
                {"detail": "Request too large"}, status_code=413
            )
    return await call_next(request)


@app.get("/health")
def health():
    return {"status": "ok"}


def docker(*args: str, data: bytes | None = None, timeout: int = 30) -> bytes:
    result = subprocess.run(
        ["docker", *args], input=data, capture_output=True, timeout=timeout, check=True
    )
    return result.stdout


def redact(text: str) -> str:
    token = os.environ.get("SANDBOX_TOKEN", "")
    if token:
        text = text.replace(token, "[REDACTED]")
    return re.sub(r"(?i)(?:sk-|xai-|gsk_)[a-z0-9_-]{16,}", "[REDACTED]", text)


def execute_pytest(
    files: dict[str, str], timeout: int, task_id: UUID | None = None,
    test_paths: list[str] | None = None,
) -> TestReport:
    if test_paths is not None:
        for path in test_paths:
            try:
                safe_relative(path)
            except WorkspaceError:
                raise HTTPException(400, "Invalid test path.") from None
            name = path.rsplit("/", 1)[-1]
            if path not in files or not name.endswith(".py") or not (
                name.startswith("test_") or name.endswith("_test.py")
            ):
                raise HTTPException(400, "Invalid test path.")
        if not test_paths:
            raise HTTPException(400, "No test paths supplied.")
    command = ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider",
               *(["--", *test_paths] if test_paths else [])]
    buffer = io.BytesIO()
    total = 0
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for path, content in files.items():
            try:
                safe_relative(path)
            except WorkspaceError:
                raise HTTPException(400, "Invalid file path.") from None
            data = content.encode()
            total += len(data)
            if len(data) > MAX_FILE or total > MAX_TOTAL:
                raise HTTPException(400, "Snapshot exceeds limits.")
            info = tarfile.TarInfo(path)
            info.size, info.mode = len(data), 0o644
            archive.addfile(info, io.BytesIO(data))
    name = "coding-test-" + uuid4().hex
    started = time.monotonic()
    created = False
    redis = None
    try:
        if task_id:
            redis = Redis.from_url(
                os.environ.get("REDIS_URL", "redis://localhost:6379/0"),
                socket_connect_timeout=1, socket_timeout=1,
            )
            if redis.exists(cancellation_key(task_id)):
                raise RedisError("Task stopped")
        docker(
            "create",
            "--name",
            name,
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--memory",
            "512m",
            "--cpus",
            "1",
            "--pids-limit",
            "128",
            "--user",
            "65534:65534",
            "--tmpfs",
            "/tmp:rw,nosuid,nodev,size=128m",
            "--mount",
            "type=volume,destination=/workspace",
            "--workdir",
            "/workspace",
            "-e",
            "HOME=/tmp",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
            IMAGE,
            *command,
        )
        created = True
        docker("cp", "-", name + ":/workspace", data=buffer.getvalue())
        process = subprocess.Popen(
            ["docker", "start", "-a", name], stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        outputs = [bytearray(), bytearray()]

        def drain(stream, target):
            while chunk := stream.read(4096):
                remaining = OUTPUT_LIMIT - len(target)
                if remaining > 0:
                    target.extend(chunk[:remaining])

        threads = [
            threading.Thread(target=drain, args=(stream, target), daemon=True)
            for stream, target in zip((process.stdout, process.stderr), outputs, strict=True)
        ]
        for thread in threads:
            thread.start()
        timed_out = False
        while True:
            try:
                process.wait(timeout=min(0.3, timeout))
                break
            except subprocess.TimeoutExpired:
                if redis and redis.exists(cancellation_key(task_id)):
                    raise RedisError("Task stopped") from None
                if time.monotonic() - started >= timeout:
                    timed_out = True
                    docker("kill", name)
                    process.wait(timeout=15)
                    break
        for thread in threads:
            thread.join(timeout=5)
        code = (
            None if timed_out else int(docker("inspect", "--format", "{{.State.ExitCode}}", name))
        )
        return TestReport(
            command=command,
            exit_code=code,
            stdout=redact(outputs[0].decode(errors="replace")),
            stderr=redact(outputs[1].decode(errors="replace")),
            duration_seconds=time.monotonic() - started,
            timed_out=timed_out,
        )
    except RedisError:
        return TestReport(
            exit_code=None, stdout="", stderr="", timed_out=False,
            duration_seconds=time.monotonic() - started,
            error="Task stopped or cancellation service unavailable.",
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return TestReport(
            exit_code=None,
            stdout="",
            stderr="",
            timed_out=False,
            duration_seconds=time.monotonic() - started,
            error="Docker sandbox could not execute pytest.",
        )
    finally:
        if redis:
            redis.close()
        if created:
            try:
                docker("rm", "-f", "-v", name)
            except (OSError, subprocess.SubprocessError):
                pass


@app.post("/pytest", response_model=TestReport)
def pytest(body: TestInput):
    timeout = int(os.environ.get("SANDBOX_TIMEOUT_SECONDS", "120"))
    return execute_pytest(body.files, min(max(timeout, 5), 600), body.task_id, body.test_paths)
