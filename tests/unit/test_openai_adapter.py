"""Unit tests for the OpenAI cloud adapter (subclass of vLLM passthrough)."""

from __future__ import annotations

import httpx
import respx
from httpx import Response
from pydantic import SecretStr

from relay_gateway.backends.openai import OpenAIBackend
from relay_gateway.config import BackendConfig
from relay_gateway.schemas.openai import ChatCompletionRequest, ChatMessage


def _backend(client: httpx.AsyncClient, *, key: str = "sk-test") -> OpenAIBackend:
    cfg = BackendConfig(
        type="openai",
        base_url="https://api.openai.com",  # type: ignore[arg-type]
        api_key=SecretStr(key),
    )
    return OpenAIBackend("openai", cfg, client=client)


@respx.mock
async def test_authorization_header_is_set() -> None:
    captured: dict[str, str] = {}

    def _capture(request: httpx.Request) -> Response:
        captured["auth"] = request.headers.get("authorization", "")
        return Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    respx.post("https://api.openai.com/v1/chat/completions").mock(side_effect=_capture)
    async with httpx.AsyncClient() as client:
        backend = _backend(client, key="sk-secret")
        req = ChatCompletionRequest(
            model="gpt-4o-mini",
            messages=[ChatMessage(role="user", content="hi")],
        )
        await backend.chat_completion(req, "gpt-4o-mini")

    assert captured["auth"] == "Bearer sk-secret"


@respx.mock
async def test_health_pings_models_endpoint() -> None:
    respx.get("https://api.openai.com/v1/models").mock(return_value=Response(200, json={}))
    async with httpx.AsyncClient() as client:
        backend = _backend(client)
        assert await backend.health() is True


@respx.mock
async def test_health_returns_false_on_error() -> None:
    respx.get("https://api.openai.com/v1/models").mock(
        side_effect=httpx.ConnectError("boom")
    )
    async with httpx.AsyncClient() as client:
        backend = _backend(client)
        assert await backend.health() is False
