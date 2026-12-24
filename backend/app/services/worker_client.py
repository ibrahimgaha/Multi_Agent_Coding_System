import logging
from uuid import uuid4

import httpx
from a2a.client import ClientConfig, ClientFactory
from a2a.types import DataPart, Message, Part, Role, Task, TaskState, TextPart

from app.core.config import Settings
from app.schemas.execution import WorkerRequest, WorkerResult
from app.schemas.llm import LLMRequestReport
from app.services.a2a_client import fetch_agent_card
from app.services.workers import sign

logger = logging.getLogger(__name__)


class WorkerUnavailable(Exception):
    def __init__(self, message: str, diagnostics: list[LLMRequestReport] | None = None):
        super().__init__(message)
        self.diagnostics = diagnostics or []


class WorkerClient:
    def __init__(self, settings: Settings):
        self.settings = settings

    async def run(self, request: WorkerRequest) -> WorkerResult:
        s = self.settings
        urls = {
            "develop": s.development_agent_url,
            "test": s.testing_agent_url,
            "review": s.review_agent_url,
        }
        url = urls[request.operation].rstrip("/")
        try:
            request = sign(request, s)
            timeout = max(s.agent_timeout_seconds, s.execution_agent_timeout_seconds)
            async with httpx.AsyncClient(timeout=timeout, trust_env=False) as http:
                card = await fetch_agent_card(http, url, request.operation)
                if not any(skill.id == request.operation for skill in card.skills):
                    raise ValueError("Worker skill unavailable")
                card = card.model_copy(
                    update={
                        "url": url + "/",
                        "additional_interfaces": [],
                        "preferred_transport": "JSONRPC",
                    }
                )
                client = ClientFactory(ClientConfig(streaming=False, httpx_client=http)).create(
                    card
                )
                message = Message(
                    message_id=str(uuid4()),
                    context_id=str(request.task_id),
                    role=Role.user,
                    parts=[Part(root=DataPart(data=request.model_dump(mode="json")))],
                )
                async for event in client.send_message(message):
                    if not isinstance(event, tuple) or not isinstance(event[0], Task):
                        continue
                    task = event[0]
                    if task.status.state != TaskState.completed:
                        message = task.status.message
                        if message:
                            diagnostics = []
                            for part in message.parts:
                                if isinstance(part.root, DataPart):
                                    diagnostics.extend(
                                        LLMRequestReport.model_validate(d)
                                        for d in part.root.data.get("llm_diagnostics", [])
                                    )
                            for part in message.parts:
                                if isinstance(part.root, TextPart):
                                    raise WorkerUnavailable(
                                        f"{request.operation} agent: {part.root.text[:300]}",
                                        diagnostics,
                                    )
                        raise ValueError("Worker failed")
                    for artifact in task.artifacts or []:
                        for part in artifact.parts:
                            if isinstance(part.root, DataPart):
                                result = WorkerResult.model_validate(part.root.data)
                                if result.task_id != request.task_id or (
                                    result.operation != request.operation
                                ):
                                    raise ValueError("Worker result mismatch")
                                return result
                raise ValueError("Missing worker result")
        except WorkerUnavailable:
            raise
        except Exception as exc:
            logger.warning("Worker operation=%s task=%s failure=%s", request.operation,
                           request.task_id, type(exc).__name__)
            raise WorkerUnavailable(
                f"{request.operation} agent failed ({type(exc).__name__}). Check service logs."
            ) from None
