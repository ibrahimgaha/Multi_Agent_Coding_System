import asyncio
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.infrastructure import Infrastructure


def test_liveness_and_request_id():
    with TestClient(create_app(Settings())) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["X-Request-ID"]


def test_status_reports_real_probe_results(monkeypatch):
    monkeypatch.setattr(Infrastructure, "check_database", AsyncMock())
    monkeypatch.setattr(Infrastructure, "check_redis", AsyncMock(side_effect=ConnectionError()))
    with TestClient(create_app(Settings())) as client:
        response = client.get("/api/v1/system/status")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["services"]["postgres"]["status"] == "healthy"
    assert body["services"]["redis"]["status"] == "unavailable"


def test_all_healthy(monkeypatch):
    monkeypatch.setattr(Infrastructure, "check_database", AsyncMock())
    monkeypatch.setattr(Infrastructure, "check_redis", AsyncMock())
    with TestClient(create_app(Settings())) as client:
        response = client.get("/api/v1/system/status")
    assert response.json()["status"] == "healthy"
    assert response.json()["services"]["redis"]["latency_ms"] is not None


def test_not_found_is_structured():
    with TestClient(create_app(Settings())) as client:
        response = client.get("/missing")
    assert response.status_code == 404
    assert response.json()["error"] == "http_error"
    assert response.json()["request_id"] == response.headers["X-Request-ID"]


def test_probe_timeout_is_reported(monkeypatch):
    async def slow_check(self):
        await asyncio.sleep(1)

    monkeypatch.setattr(Infrastructure, "check_database", slow_check)
    monkeypatch.setattr(Infrastructure, "check_redis", AsyncMock())
    with TestClient(create_app(Settings(health_timeout_seconds=0.05))) as client:
        response = client.get("/api/v1/system/status")
    assert response.json()["status"] == "degraded"
    assert response.json()["services"]["postgres"]["status"] == "unavailable"


def test_unexpected_errors_do_not_expose_details():
    application = create_app(Settings())

    @application.get("/test-error")
    async def fail():
        raise RuntimeError("private detail")

    with TestClient(application, raise_server_exceptions=False) as client:
        response = client.get("/test-error")
    assert response.status_code == 500
    assert response.json()["error"] == "internal_error"
    assert "private detail" not in response.text
    assert response.json()["request_id"] == response.headers["X-Request-ID"]
