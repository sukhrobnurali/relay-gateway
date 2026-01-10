"""Router fallback chain: primary -> first-fallback -> second-fallback."""

from __future__ import annotations

import httpx
import respx
from httpx import Response

from relay_gateway.config import BackendConfig, ModelRoute, Settings
from relay_gateway.routing.router import Router
from relay_gateway.schemas.openai import ChatCompletionRequest, ChatMessage


def _settings() -> Settings:
    return Settings(
        auth_enabled=False,
        backends={
            "primary": BackendConfig(type="vllm", base_url="http://primary:8000"),  # type: ignore[arg-type]
            "secondary": BackendConfig(type="vllm", base_url="http://secondary:8000"),  # type: ignore[arg-type]
        },
        models={
            "main": ModelRoute(
                backend="primary",
                upstream_model="big-model",
                fallbacks=["backup"],
            ),
            "backup": ModelRoute(backend="secondary", upstream_model="small-model"),
        },
    )


def _ok_response(content: str, model: str) -> dict[str, object]:
    return {
        "id": "chatcmpl-x",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


@respx.mock
async def test_falls_over_on_primary_5xx() -> None:
    respx.post("http://primary:8000/v1/chat/completions").mock(
        return_value=Response(503, json={"error": "primary down"})
    )
    fallback = respx.post("http://secondary:8000/v1/chat/completions").mock(
        return_value=Response(200, json=_ok_response("from-backup", "small-model"))
    )

    rt = Router(_settings())
    try:
        req = ChatCompletionRequest(
            model="main", messages=[ChatMessage(role="user", content="hi")]
        )
        out = await rt.execute_chat(req)
    finally:
        await rt.aclose()

    assert fallback.called
    assert out.choices[0].message.content == "from-backup"
    # Client asked for "main"; the gateway preserves that alias regardless
    # of which underlying route actually served the response.
    assert out.model == "main"


@respx.mock
async def test_4xx_on_primary_does_not_fail_over() -> None:
    respx.post("http://primary:8000/v1/chat/completions").mock(
        return_value=Response(400, json={"error": "bad input"})
    )
    fallback = respx.post("http://secondary:8000/v1/chat/completions").mock(
        return_value=Response(200, json=_ok_response("never-called", "small-model"))
    )

    rt = Router(_settings())
    try:
        req = ChatCompletionRequest(
            model="main", messages=[ChatMessage(role="user", content="hi")]
        )
        try:
            await rt.execute_chat(req)
        except httpx.HTTPStatusError as e:
            assert e.response.status_code == 400
        else:
            raise AssertionError("expected HTTPStatusError")
    finally:
        await rt.aclose()

    assert not fallback.called


@respx.mock
async def test_connection_error_falls_over() -> None:
    respx.post("http://primary:8000/v1/chat/completions").mock(
        side_effect=httpx.ConnectError("refused")
    )
    fallback = respx.post("http://secondary:8000/v1/chat/completions").mock(
        return_value=Response(200, json=_ok_response("from-backup", "small-model"))
    )

    rt = Router(_settings())
    try:
        req = ChatCompletionRequest(
            model="main", messages=[ChatMessage(role="user", content="hi")]
        )
        out = await rt.execute_chat(req)
    finally:
        await rt.aclose()

    assert fallback.called
    assert out.choices[0].message.content == "from-backup"


@respx.mock
async def test_all_backends_failing_surfaces_last_error() -> None:
    respx.post("http://primary:8000/v1/chat/completions").mock(
        return_value=Response(502, json={})
    )
    respx.post("http://secondary:8000/v1/chat/completions").mock(
        return_value=Response(504, json={})
    )

    rt = Router(_settings())
    try:
        req = ChatCompletionRequest(
            model="main", messages=[ChatMessage(role="user", content="hi")]
        )
        try:
            await rt.execute_chat(req)
        except httpx.HTTPStatusError as e:
            assert e.response.status_code == 504
        else:
            raise AssertionError("expected HTTPStatusError")
    finally:
        await rt.aclose()
