"""End-to-end tests for ``RateLimitMiddleware`` and ``enforce_tpm``.

Uses ``fakeredis.aioredis.FakeRedis`` to back the limiter; we monkeypatch
``relay_gateway.main.make_redis_client`` so creating the app picks up the
fake instead of trying to talk to a real Redis.
"""

from __future__ import annotations

from typing import cast

import fakeredis.aioredis
import pytest
import respx
from fastapi.testclient import TestClient
from httpx import Response
from pydantic import SecretStr

from relay_gateway.auth.api_key import hash_key
from relay_gateway.config import APIKey, BackendConfig, ModelRoute, RateLimit, Settings
from relay_gateway.main import create_app


@pytest.fixture(autouse=True)
def _patch_redis(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "relay_gateway.main.make_redis_client",
        lambda _url, **_kw: cast("object", fakeredis.aioredis.FakeRedis()),
    )


def _ollama_chat_ok() -> dict[str, object]:
    return {
        "model": "qwen2.5:7b",
        "message": {"role": "assistant", "content": "hi"},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 4,
        "eval_count": 1,
    }


def _settings(rpm: int | None = 5, tpm: int | None = None) -> Settings:
    return Settings(
        redis_url="redis://fake:6379/0",
        rate_limit_enabled=True,
        api_keys=[
            APIKey(
                name="alice",
                hash=SecretStr(hash_key("alice-secret")),
                limits=RateLimit(rpm=rpm, tpm=tpm),
            ),
        ],
        backends={
            "ollama": BackendConfig(type="ollama", base_url="http://ollama:11434"),  # type: ignore[arg-type]
        },
        models={"qwen2.5": ModelRoute(backend="ollama", upstream_model="qwen2.5:7b")},
    )


def _post(client: TestClient) -> Response:
    return client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer alice-secret"},
        json={"model": "qwen2.5", "messages": [{"role": "user", "content": "?"}]},
    )


@respx.mock
def test_rpm_blocks_after_limit() -> None:
    respx.post("http://ollama:11434/api/chat").mock(
        return_value=Response(200, json=_ollama_chat_ok())
    )
    with TestClient(create_app(settings=_settings(rpm=2))) as client:
        assert _post(client).status_code == 200
        assert _post(client).status_code == 200
        third = _post(client)
    assert third.status_code == 429
    assert third.headers.get("Retry-After") is not None
    assert third.json()["error"]["type"] == "rate_limit_exceeded"


@respx.mock
def test_no_limits_means_unlimited() -> None:
    respx.post("http://ollama:11434/api/chat").mock(
        return_value=Response(200, json=_ollama_chat_ok())
    )
    with TestClient(create_app(settings=_settings(rpm=None))) as client:
        for _ in range(5):
            assert _post(client).status_code == 200


@respx.mock
def test_tpm_blocks_when_input_too_large() -> None:
    respx.post("http://ollama:11434/api/chat").mock(
        return_value=Response(200, json=_ollama_chat_ok())
    )
    with TestClient(create_app(settings=_settings(rpm=100, tpm=10))) as client:
        # 10-token TPM budget; one big request should exhaust it.
        big = "the quick brown fox jumps over the lazy dog " * 20
        r = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer alice-secret"},
            json={"model": "qwen2.5", "messages": [{"role": "user", "content": big}]},
        )
    assert r.status_code == 429
    assert r.json()["error"]["code"] == "tpm_exceeded"


def test_health_endpoint_is_not_rate_limited() -> None:
    with TestClient(create_app(settings=_settings(rpm=1))) as client:
        for _ in range(3):
            assert client.get("/healthz").status_code == 200
