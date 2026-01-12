"""Streaming chat integration: feed Ollama NDJSON, expect OpenAI SSE."""

from __future__ import annotations

import json
from typing import cast

import respx
from fastapi.testclient import TestClient
from httpx import Response

from relay_gateway.config import BackendConfig, ModelRoute, Settings
from relay_gateway.main import create_app


def _settings() -> Settings:
    return Settings(
        auth_enabled=False,
        backends={
            "ollama": BackendConfig(type="ollama", base_url="http://ollama:11434"),  # type: ignore[arg-type]
        },
        models={"qwen": ModelRoute(backend="ollama", upstream_model="qwen2.5:7b")},
    )


def _ndjson(*objs: dict[str, object]) -> str:
    return "\n".join(json.dumps(o) for o in objs) + "\n"


@respx.mock
def test_streaming_chat_emits_sse_chunks_and_done() -> None:
    body = _ndjson(
        {
            "model": "qwen2.5:7b",
            "message": {"role": "assistant", "content": "Hi"},
            "done": False,
        },
        {
            "model": "qwen2.5:7b",
            "message": {"role": "assistant", "content": " there"},
            "done": False,
        },
        {
            "model": "qwen2.5:7b",
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 5,
            "eval_count": 2,
        },
    )
    respx.post("http://ollama:11434/api/chat").mock(
        return_value=Response(200, content=body.encode())
    )

    with (
        TestClient(create_app(settings=_settings())) as client,
        client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "qwen",
                "messages": [{"role": "user", "content": "say hi"}],
                "stream": True,
            },
        ) as r,
    ):
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        events: list[dict[str, object]] = []
        saw_done = False
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[len("data:") :].strip()
            if payload == "[DONE]":
                saw_done = True
                continue
            events.append(json.loads(payload))

    assert saw_done
    # one event per upstream NDJSON line
    assert len(events) == 3

    def _delta(event: dict[str, object]) -> dict[str, object]:
        choices = cast("list[dict[str, object]]", event["choices"])
        return cast("dict[str, object]", choices[0]["delta"])

    def _finish(event: dict[str, object]) -> object:
        choices = cast("list[dict[str, object]]", event["choices"])
        return choices[0]["finish_reason"]

    # role only on the first delta
    assert _delta(events[0]).get("role") == "assistant"
    assert "role" not in _delta(events[1])
    # final chunk carries finish_reason and usage; intermediate ones do not.
    assert _finish(events[-1]) == "stop"
    assert events[-1]["usage"] == {
        "prompt_tokens": 5,
        "completion_tokens": 2,
        "total_tokens": 7,
    }
    assert "usage" not in events[0]


@respx.mock
def test_legacy_completions_round_trip() -> None:
    respx.post("http://ollama:11434/api/generate").mock(
        return_value=Response(
            200,
            json={
                "model": "qwen2.5:7b",
                "response": "the answer is 42",
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 4,
                "eval_count": 5,
            },
        )
    )
    with TestClient(create_app(settings=_settings())) as client:
        r = client.post(
            "/v1/completions",
            json={"model": "qwen", "prompt": "what's the answer?"},
        )
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "text_completion"
    assert body["choices"][0]["text"] == "the answer is 42"
    assert body["usage"]["total_tokens"] == 9
