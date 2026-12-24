import os
import threading
from uuid import uuid4

import pytest
from fastapi import HTTPException

from app.sandbox_runner import execute_pytest
from app.services.task_cancellation import cancellation_key
from app.services.workers import related_test_paths


@pytest.mark.skipif(not os.getenv("RUN_DOCKER_TESTS"), reason="Requires Docker and sandbox image")
def test_real_sandbox_pytest_success_and_failure():
    passed = execute_pytest({"test_example.py": "def test_ok():\n    assert 1 == 1\n"}, 30)
    assert passed.passed, passed.model_dump()
    assert "1 passed" in passed.stdout
    failed = execute_pytest({"test_example.py": "def test_bad():\n    assert 1 == 2\n"}, 30)
    assert failed.exit_code == 1
    assert "test_bad" in failed.stdout


@pytest.mark.skipif(not os.getenv("RUN_DOCKER_TESTS"), reason="Requires Docker and sandbox image")
def test_real_sandbox_scopes_tests_and_records_command():
    report = execute_pytest({
        "calculator.py": "def add(a, b): return a + b\n",
        "tests/test_calculator.py": (
            "from calculator import add\ndef test_add(): assert add(1, 2) == 3\n"
        ),
        "other/test_unrelated.py": "import nonexistent_dependency\n",
    }, 30, test_paths=["tests/test_calculator.py"])
    assert report.passed, report.model_dump()
    assert "1 passed" in report.stdout
    assert report.command[-1] == "tests/test_calculator.py"


def test_scoped_tests_reject_unlisted_or_unsafe_paths():
    for path in ("../test_escape.py", "missing_test.py", "module.py", "-q"):
        with pytest.raises(HTTPException):
            execute_pytest({"module.py": ""}, 30, test_paths=[path])


def test_related_tests_include_changed_and_matching_files():
    files = ["calculator.py", "tests/test_calculator.py", "tests/test_other.py"]
    assert related_test_paths(files, ["calculator.py"]) == ["tests/test_calculator.py"]
    assert related_test_paths(files, ["tests/test_other.py"]) == ["tests/test_other.py"]


@pytest.mark.skipif(
    not (os.getenv("RUN_DOCKER_TESTS") and os.getenv("TEST_REDIS_URL")),
    reason="Requires Docker, sandbox image and Redis",
)
def test_running_sandbox_stops_on_signal(monkeypatch):
    from redis import Redis

    url = os.environ["TEST_REDIS_URL"]
    monkeypatch.setenv("REDIS_URL", url)
    task_id = uuid4()
    with Redis.from_url(url) as redis:
        def stop():
            redis.set(cancellation_key(task_id), "1", ex=60)

        timer = threading.Timer(5, stop)
        timer.start()
        try:
            report = execute_pytest(
                {"test_slow.py": "import time\ndef test_slow():\n    time.sleep(60)\n"},
                30, task_id,
            )
            assert report.error == "Task stopped or cancellation service unavailable."
            assert report.duration_seconds < 30
        finally:
            timer.join()
            redis.delete(cancellation_key(task_id))
