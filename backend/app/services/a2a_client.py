import asyncio
import logging
from uuid import uuid4

import httpx
from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from a2a.client.errors import A2AClientHTTPError
from a2a.types import DataPart, Message, Part, Role, Task, TaskState, TextPart

from app.core.config import Settings
from app.schemas.tasks import AgentResult, AnalysisRequest
from app.services.llm import safe_error_details

logger = logging.getLogger(__name__)


async def fetch_agent_card(http: httpx.AsyncClient, url: str, label: str):
    """Retry discovery only. Sending a task may already have started upstream work."""
    for attempt in range(3):
        try:
            return await A2ACardResolver(http, url).get_agent_card()
        except A2AClientHTTPError as exc:
            logger.warning("Agent discovery service=%s status=%s attempt=%s",
                           label, exc.status_code, attempt + 1)
            if exc.status_code not in (502, 503, 504) or attempt == 2:
                raise
            await asyncio.sleep(0.5 * 2 ** attempt)
    raise AssertionError("Unreachable")


class AgentUnavailable(Exception):
    pass


class DevelopmentClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.url = settings.development_agent_url.rstrip("/")
        self.timeout = settings.agent_timeout_seconds

    async def analyze(self, request: AnalysisRequest) -> AgentResult:
        try:
            async with httpx.AsyncClient(timeout=self.timeout, trust_env=False) as http:
                card = await fetch_agent_card(http, self.url, "development")
                if not any(skill.id == "technical-analysis" for skill in card.skills):
                    raise ValueError("Required skill unavailable")
                # Route only to the configured service, even if a card advertises another host.
                card = card.model_copy(
                    update={
                        "url": self.url + "/",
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
                        secret = self.settings.groq_api_key
                        details = safe_error_details(
                            {"message": " ".join(
                                part.root.text for part in (task.status.message.parts
                                if task.status.message else []) if isinstance(part.root, TextPart)
                            )}, secret.get_secret_value() if secret else "",
                        )
                        reason = details.get("message") or str(task.status.state)
                        logger.warning("Development agent task=%s state=%s reason=%s",
                                       request.task_id, task.status.state, reason)
                        raise AgentUnavailable(f"Development Agent failed: {reason}")
                    for artifact in task.artifacts or []:
                        for part in artifact.parts:
                            if isinstance(part.root, DataPart):
                                result = AgentResult.model_validate(part.root.data)
                                if result.task_id != str(request.task_id):
                                    raise ValueError("Task mismatch")
                                return result
                raise ValueError("No analysis artifact")
        except AgentUnavailable:
            raise
        except Exception as exc:
            logger.warning("Development agent task=%s failure=%s", request.task_id,
                           type(exc).__name__)
            raise AgentUnavailable(
                f"Development Agent unavailable ({type(exc).__name__}). Check agent logs."
            ) from None
