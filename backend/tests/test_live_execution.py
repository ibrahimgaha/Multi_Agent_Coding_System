"""Opt-in live model, A2A and Docker smoke test on a synthetic repository."""

import asyncio
import os
import secrets
import socket
import subprocess
from uuid import uuid4

import pytest
import uvicorn
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.core.config import Settings
from app.development_agent import create_agent
from app.orchestration.graph import build_graph
from app.sandbox_runner import app as sandbox_app
from app.services.a2a_client import DevelopmentClient
from app.services.execution import ExecutionService
from app.services.llm import ModelProvider


@pytest.mark.skipif(not os.getenv("RUN_LIVE_LLM_TESTS"), reason="Requires a live model and Docker")
def test_live_execution(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "calculator.py").write_text("def add(a, b):\n    return a - b\n")
    (source / "test_calculator.py").write_text(
        "from calculator import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    )
    subprocess.run(["git", "init", str(source)], capture_output=True, check=True)
    token = secrets.token_urlsafe(32)
    monkeypatch.setenv("SANDBOX_TOKEN", token)
    sockets = []
    for _ in range(4):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.listen(128)
        sockets.append(sock)
    urls = [f"http://127.0.0.1:{sock.getsockname()[1]}" for sock in sockets]
    settings = Settings(
        execution_enabled=True,
        repository_root=source,
        workspace_root=tmp_path / "tasks",
        sandbox_token=token,
        development_agent_url=urls[0],
        agent_public_url=urls[0] + "/",
        testing_agent_url=urls[1],
        review_agent_url=urls[2],
        sandbox_url=urls[3],
        sandbox_timeout_seconds=30,
        max_repairs=1,
    )

    async def run():
        provider = ModelProvider(settings)
        provider.validate()
        apps = [create_agent(settings, operation=op) for op in ("develop", "test", "review")]
        apps.append(sandbox_app)
        servers = [
            uvicorn.Server(uvicorn.Config(app, log_level="critical", lifespan="off"))
            for app in apps
        ]
        tasks = [
            asyncio.create_task(server.serve(sockets=[sock]))
            for server, sock in zip(servers, sockets, strict=True)
        ]
        try:
            for _ in range(200):
                if all(server.started for server in servers):
                    break
                await asyncio.sleep(0.05)
            assert all(server.started for server in servers)
            graph = build_graph(
                provider,
                DevelopmentClient(settings),
                InMemorySaver(),
                3,
                ExecutionService(settings),
                1,
            )
            task_id = str(uuid4())
            config = {"configurable": {"thread_id": task_id}, "recursion_limit": 50}
            state = {
                "task_id": task_id,
                "thread_id": task_id,
                "user_id": "smoke",
                "original_request": "Fix add in calculator.py to return the sum of a and b. "
                "Run the existing pytest test. Preserve the public function signature.",
                "acceptance_criteria": ["add(2, 3) returns 5 and pytest passes"],
                "clarifications": [],
                "agent_results": [],
                "approval_status": "pending",
                "iteration_count": 0,
                "token_usage": {},
                "error": None,
            }
            result = await graph.ainvoke(state, config)
            for _ in range(3):
                if result["current_status"] != "awaiting_clarification":
                    break
                result = await graph.ainvoke(
                    Command(resume="Only fix add; pytest must pass."), config
                )
            assert result["current_status"] == "awaiting_approval", result.get("error")
            result = await graph.ainvoke(Command(resume=True), config)
            assert result["current_status"] == "awaiting_commit_approval", result.get("error")
            result = await graph.ainvoke(Command(resume={"action": "reject"}), config)
            assert result["current_status"] == "rejected", result.get("error")
            assert result["execution"]["deployment"]["status"] == "rejected"
            assert (source / "calculator.py").read_text().endswith("return a - b\n")
        finally:
            for server in servers:
                server.should_exit = True
            await asyncio.gather(*tasks)
            for sock in sockets:
                sock.close()

    asyncio.run(run())
