import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from app.api.system import router
from app.api.tasks import router as tasks_router
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.schemas.system import ErrorResponse
from app.services.infrastructure import Infrastructure
from app.services.task_store import TaskError
from app.services.tasks import TaskService

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or get_settings()
    configure_logging(config.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        infrastructure = Infrastructure(config)
        tasks = TaskService(config)
        application.state.infrastructure = infrastructure
        application.state.tasks = tasks
        try:
            yield
        finally:
            await tasks.store.close()
            await infrastructure.close()

    application = FastAPI(title=config.app_name, version="0.1.0", lifespan=lifespan)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )

    @application.middleware("http")
    async def request_id(request: Request, call_next):
        request.state.request_id = str(uuid4())
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    def error_response(request: Request, status: int, code: str, message: str) -> JSONResponse:
        identifier = getattr(request.state, "request_id", str(uuid4()))
        body = ErrorResponse(error=code, message=message, request_id=identifier)
        return JSONResponse(
            status_code=status, content=body.model_dump(), headers={"X-Request-ID": identifier}
        )

    @application.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        return error_response(request, exc.status_code, "http_error", str(exc.detail))

    @application.exception_handler(TaskError)
    async def task_error(request: Request, exc: TaskError) -> JSONResponse:
        return error_response(request, exc.status, exc.code, exc.message)

    @application.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return error_response(request, 422, "validation_error", "Request validation failed")

    @application.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled request error (%s)", type(exc).__name__)
        return error_response(request, 500, "internal_error", "An unexpected error occurred")

    application.include_router(router)
    application.include_router(tasks_router)
    return application


app = create_app()
