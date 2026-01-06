"""Tests for /healthz and /readyz."""

from __future__ import annotations

from fastapi.testclient import TestClient

from relay_gateway.config import Settings
from relay_gateway.main import create_app


def _client(settings: Settings | None = None) -> TestClient:
    return TestClient(create_app(settings=settings or Settings()))


def test_healthz_always_ok() -> None:
    r = _client().get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_readyz_with_no_deps() -> None:
    r = _client().get("/readyz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "checks" in body


def test_readyz_reports_configured_redis() -> None:
    s = Settings(redis_url="redis://localhost:6379/0")
    r = _client(settings=s).get("/readyz")
    assert r.json()["checks"]["redis"] == "configured"
