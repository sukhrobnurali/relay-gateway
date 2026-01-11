"""Smoke tests for the metrics endpoint and the request log middleware."""

from __future__ import annotations

from fastapi.testclient import TestClient

from relay_gateway.config import Settings
from relay_gateway.main import create_app


def test_metrics_endpoint_serves_prometheus_text() -> None:
    with TestClient(create_app(settings=Settings(auth_enabled=False))) as client:
        # Generate some traffic so the counters have non-zero values.
        client.get("/healthz")
        client.get("/v1/models")
        r = client.get("/metrics")
    assert r.status_code == 200
    body = r.text
    assert "relay_gateway_requests_total" in body
    assert "relay_gateway_request_duration_seconds" in body


def test_request_id_round_trips_when_supplied() -> None:
    with TestClient(create_app(settings=Settings(auth_enabled=False))) as client:
        r = client.get("/healthz", headers={"X-Request-Id": "abc-123"})
    assert r.headers["X-Request-Id"] == "abc-123"


def test_request_id_generated_when_absent() -> None:
    with TestClient(create_app(settings=Settings(auth_enabled=False))) as client:
        r = client.get("/healthz")
    assert "X-Request-Id" in r.headers
    assert len(r.headers["X-Request-Id"]) >= 16
