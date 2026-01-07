"""End-to-end test for ``POST /v1/chat/completions`` against a mocked Ollama."""

from __future__ import annotations

import respx
from fastapi.testclient import TestClient
from httpx import Response

from relay_gateway.config import BackendConfig, ModelRoute, Settings
from relay_gateway.main import create_app


def _settings() -> Settings:
    return Settings(
        backends={
            "ollama": BackendConfig(type="ollama", base_url="http://ollama:11434"),  # type: ignore[arg-type]
        },
        models={
            "qwen2.5": ModelRoute(backend="ollama", upstream_model="qwen2.5:7b"),
        },
    )


@respx.mock
def test_chat_completion_happy_path() -> None:
    respx.post("http://ollama:11434/api/chat").mock(
        return_value=Response(
            200,
            json={
                "model": "qwen2.5:7b",
                "message": {"role": "assistant", "content": "hello there"},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 11,
                "eval_count": 4,
            },
        )
    )
    with TestClient(create_app(settings=_settings())) as client:
        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen2.5",
                "messages": [{"role": "user", "content": "say hi"}],
            },
        )
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "qwen2.5"
    assert body["choices"][0]["message"]["content"] == "hello there"
    assert body["usage"] == {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15}


def test_unknown_model_returns_404() -> None:
    with TestClient(create_app(settings=_settings())) as client:
        r = client.post(
            "/v1/chat/completions",
            json={"model": "ghost", "messages": [{"role": "user", "content": "?"}]},
        )
    assert r.status_code == 404


def test_streaming_returns_501_for_now() -> None:
    with TestClient(create_app(settings=_settings())) as client:
        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen2.5",
                "messages": [{"role": "user", "content": "x"}],
                "stream": True,
            },
        )
    assert r.status_code == 501
