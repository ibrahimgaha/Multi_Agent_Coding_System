from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ServiceHealth(BaseModel):
    status: Literal["healthy", "unavailable"]
    latency_ms: float | None = None


class SystemStatus(BaseModel):
    status: Literal["healthy", "degraded"]
    checked_at: datetime
    services: dict[str, ServiceHealth]


class ErrorResponse(BaseModel):
    error: str
    message: str
    request_id: str
