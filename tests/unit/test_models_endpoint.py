"""Tests for ``GET /v1/models``."""

from __future__ import annotations

from fastapi.testclient import TestClient

from relay_gateway.config import BackendConfig, ModelRoute, Settings
from relay_gateway.main import create_app


def _settings_with_models() -> Settings:
    return Settings(
        auth_enabled=False,
        backends={
            "ollama-local": BackendConfig(type="ollama", base_url="http://localhost:11434"),  # type: ignore[arg-type]
        },
        models={
            "qwen2.5-7b": ModelRoute(backend="ollama-local"),
            "llama3.3-70b": ModelRoute(backend="ollama-local"),
        },
    )


def test_models_endpoint_returns_configured() -> None:
    client = TestClient(create_app(settings=_settings_with_models()))
    r = client.get("/v1/models")
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "list"
    ids = sorted(m["id"] for m in body["data"])
    assert ids == ["llama3.3-70b", "qwen2.5-7b"]
    for m in body["data"]:
        assert m["object"] == "model"
        assert m["owned_by"] == "relay-gateway"


def test_models_endpoint_empty_when_no_config() -> None:
    client = TestClient(create_app(settings=Settings(auth_enabled=False)))
    r = client.get("/v1/models")
    assert r.status_code == 200
    assert r.json() == {"object": "list", "data": []}
