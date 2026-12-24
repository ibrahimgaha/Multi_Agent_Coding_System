"""A2A development service and independent testing and review service factories."""

import logging

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.apps import A2AStarletteApplication
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import AgentCapabilities, AgentCard, AgentSkill, DataPart, Part, TextPart
from a2a.utils import new_task
from pydantic import ValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from app.core.config import Settings, get_settings
from app.schemas.execution import WorkerRequest
from app.schemas.tasks import AgentResult, Analysis, AnalysisRequest
from app.services.llm import ModelProvider, ProviderUnavailable
from app.services.task_cancellation import TaskStopped, check_running, run_cancellable
from app.services.workers import run_worker
from app.services.workspace import WorkspaceError

logger = logging.getLogger(__name__)


class DevelopmentExecutor(AgentExecutor):
    def __init__(self, provider: ModelProvider, settings: Settings, operation: str) -> None:
        self.provider = provider
        self.settings = settings
        self.operation = operation

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task
        if task is None:
            if context.message is None:
                raise ValueError("A message is required")
            task = new_task(context.message)
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.start_work()
        try:
            parts = context.message.parts if context.message else []
            data = next(p.root.data for p in parts if isinstance(p.root, DataPart))
            if "operation" in data:
                request = WorkerRequest.model_validate(data)
                if request.operation != self.operation:
                    raise WorkspaceError("Unsupported worker operation.")
                result = await run_cancellable(
                    request.task_id, self.settings,
                    run_worker(
                        request, self.settings, self.provider,
                        lambda: check_running(request.task_id, self.settings),
                    ),
                )
                await updater.add_artifact(
                    [Part(root=DataPart(data=result.model_dump(mode="json")))],
                    name=f"{self.operation}-result",
                )
                await updater.complete()
                return
            if self.operation != "develop":
                raise WorkspaceError("Unsupported worker operation.")
            request = AnalysisRequest.model_validate(data)
            analysis, usage = await run_cancellable(
                request.task_id, self.settings, self.provider.structured(
                    Analysis,
                    "Analyze the proposed task and plan. Describe a technical approach, likely "
                    "affected areas, risks and verification. Areas are hypotheses "
                    "without repository access.",
                    request.model_dump(mode="json"),
                ), required=False,
            )
            result = AgentResult(task_id=str(request.task_id), analysis=analysis, token_usage=usage)
            await updater.add_artifact(
                [Part(root=DataPart(data=result.model_dump(mode="json")))],
                name="development-analysis",
            )
            await updater.complete()
        except TaskStopped:
            await updater.cancel()
        except (StopIteration, ValidationError):
            await updater.failed(
                updater.new_agent_message(
                    [Part(root=TextPart(text="Invalid structured analysis request."))]
                )
            )
        except ProviderUnavailable as exc:
            logger.warning("Agent operation=%s provider failure=%s", self.operation, str(exc))
            await updater.failed(
                updater.new_agent_message(
                    [
                        Part(root=TextPart(text=str(exc))),
                        Part(
                            root=DataPart(
                                data={
                                    "llm_diagnostics": [
                                        d.model_dump(mode="json") for d in exc.diagnostics
                                    ]
                                }
                            )
                        ),
                    ]
                )
            )
        except WorkspaceError as exc:
            await updater.failed(updater.new_agent_message([Part(root=TextPart(text=str(exc)))]))
        except Exception as exc:
            logger.error("Agent operation=%s failure=%s", self.operation, type(exc).__name__)
            await updater.failed(
                updater.new_agent_message(
                    [Part(root=TextPart(text="Development analysis failed."))]
                )
            )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        if context.task_id and context.context_id:
            await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


def create_agent(
    settings: Settings | None = None,
    provider: ModelProvider | None = None,
    operation: str = "develop",
):
    config = settings or get_settings()
    urls = {
        "develop": config.agent_public_url,
        "test": config.testing_agent_url,
        "review": config.review_agent_url,
    }
    names = {"develop": "Development", "test": "Testing", "review": "Code Review"}
    card = AgentCard(
        name="Development Analysis Agent"
        if operation == "develop"
        else f"{names[operation]} Agent",
        description=f"Performs approved {operation} tasks in an isolated workspace.",
        url=urls[operation],
        version="0.3.0",
        capabilities=AgentCapabilities(streaming=False),
        default_input_modes=["application/json"],
        default_output_modes=["application/json"],
        skills=[
            *(
                [
                    AgentSkill(
                        id="technical-analysis",
                        name="Technical analysis",
                        description="Analyze an approved coding plan and suggest verification.",
                        tags=["development", "analysis"],
                    )
                ]
                if operation == "develop"
                else []
            ),
            AgentSkill(
                id=operation,
                name=names[operation],
                description=f"Execute the {operation} stage.",
                tags=[operation],
            ),
        ],
    )
    handler = DefaultRequestHandler(
        agent_executor=DevelopmentExecutor(provider or ModelProvider(config), config, operation),
        task_store=InMemoryTaskStore(),
    )
    application = A2AStarletteApplication(agent_card=card, http_handler=handler).build()

    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    application.router.routes.insert(0, Route("/health", health))
    return application


app = create_agent()
