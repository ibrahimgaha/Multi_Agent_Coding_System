from datetime import UTC, datetime

from fastapi import APIRouter, Request

from app.schemas.system import HealthResponse, SystemStatus
from app.services.infrastructure import Infrastructure

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    return HealthResponse()


@router.get("/api/v1/system/status", response_model=SystemStatus, tags=["system"])
async def system_status(request: Request) -> SystemStatus:
    infrastructure: Infrastructure = request.app.state.infrastructure
    services = await infrastructure.status()
    healthy = all(service.status == "healthy" for service in services.values())
    return SystemStatus(
        status="healthy" if healthy else "degraded",
        checked_at=datetime.now(UTC),
        services=services,
    )
