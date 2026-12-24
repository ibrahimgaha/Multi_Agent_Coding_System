import asyncio
import socket

import uvicorn
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from test_orchestration import StubProvider, initial_state

from app.core.config import Settings
from app.development_agent import create_agent
from app.orchestration.graph import build_graph
from app.services.a2a_client import DevelopmentClient


def test_agent_card():
    with TestClient(create_agent(Settings(), StubProvider())) as client:
        card = client.get("/.well-known/agent-card.json").json()
        assert card["name"] == "Development Analysis Agent"
        assert card["skills"][0]["id"] == "technical-analysis"
        assert card["url"]


def test_orchestrator_calls_agent_over_http_only_after_approval():
    async def run():
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.listen(128)
        port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        settings = Settings(development_agent_url=url, agent_public_url=url + "/")
        server = uvicorn.Server(
            uvicorn.Config(
                create_agent(settings, StubProvider()), log_level="critical", lifespan="off"
            )
        )
        serving = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            for _ in range(200):
                if server.started:
                    break
                await asyncio.sleep(0.05)
            assert server.started
            graph = build_graph(StubProvider(), DevelopmentClient(settings), InMemorySaver(), 3)
            state = initial_state()
            config = {"configurable": {"thread_id": state["thread_id"]}}
            await graph.ainvoke(state, config)
            paused = await graph.ainvoke(Command(resume="Return 404"), config)
            assert paused["current_status"] == "awaiting_approval"
            assert not paused["agent_results"]
            final = await graph.ainvoke(Command(resume=True), config)
            assert final["current_status"] == "completed", final.get("error")
            assert final["agent_results"][0]["analysis"]["approach"] == "Test analysis"
            assert final["agent_results"][0]["task_id"] == state["task_id"]
        finally:
            server.should_exit = True
            await serving
            sock.close()

    asyncio.run(run())
