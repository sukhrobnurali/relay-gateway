"""End-to-end tests for the AuthMiddleware."""

from __future__ import annotations

import respx
from fastapi.testclient import TestClient
from httpx import Response
from pydantic import SecretStr

from relay_gateway.auth.api_key import hash_key
from relay_gateway.config import APIKey, BackendConfig, ModelRoute, Settings
from relay_gateway.main import create_app


def _settings(*, auth_enabled: bool = True) -> Settings:
    return Settings(
        auth_enabled=auth_enabled,
        api_keys=[
            APIKey(name="alice", hash=SecretStr(hash_key("alice-secret"))),
        ],
        backends={
            "ollama": BackendConfig(type="ollama", base_url="http://ollama:11434"),  # type: ignore[arg-type]
        },
        models={"qwen2.5": ModelRoute(backend="ollama", upstream_model="qwen2.5:7b")},
    )


def test_missing_authorization_returns_401() -> None:
    with TestClient(create_app(settings=_settings())) as client:
        r = client.post(
            "/v1/chat/completions",
            json={"model": "qwen2.5", "messages": [{"role": "user", "content": "?"}]},
        )
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_authorization_header"


def test_invalid_token_returns_401() -> None:
    with TestClient(create_app(settings=_settings())) as client:
        r = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer nope"},
            json={"model": "qwen2.5", "messages": [{"role": "user", "content": "?"}]},
        )
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_api_key"


@respx.mock
def test_valid_token_allows_request() -> None:
    respx.post("http://ollama:11434/api/chat").mock(
        return_value=Response(
            200,
            json={
                "model": "qwen2.5:7b",
                "message": {"role": "assistant", "content": "hi"},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 1,
                "eval_count": 1,
            },
        )
    )
    with TestClient(create_app(settings=_settings())) as client:
        r = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer alice-secret"},
            json={"model": "qwen2.5", "messages": [{"role": "user", "content": "?"}]},
        )
    assert r.status_code == 200


def test_health_path_skips_auth() -> None:
    with TestClient(create_app(settings=_settings())) as client:
        r = client.get("/healthz")
    assert r.status_code == 200


def test_auth_disabled_skips_check() -> None:
    with TestClient(create_app(settings=_settings(auth_enabled=False))) as client:
        # No Authorization header but auth is off, so this should pass through
        # (and end up as 404 because we have no /no-such route).
        r = client.get("/v1/models")
    assert r.status_code == 200
