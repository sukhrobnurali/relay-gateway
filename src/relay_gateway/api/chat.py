"""``POST /v1/chat/completions`` - the gateway's main path."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from relay_gateway.backends.base import Backend
from relay_gateway.errors import GatewayError
from relay_gateway.ratelimit.middleware import enforce_tpm
from relay_gateway.ratelimit.tokenization import count_request_tokens
from relay_gateway.routing.router import Router
from relay_gateway.schemas.openai import (
    APIErrorBody,
    APIErrorResponse,
    ChatCompletionRequest,
    ChatCompletionResponse,
)

router = APIRouter(prefix="/v1", tags=["chat"])


def _get_router(request: Request) -> Router:
    rt: Router | None = getattr(request.app.state, "router", None)
    if rt is None:
        raise GatewayError("router not initialised", code="router_not_ready")
    return rt


async def _sse_chat_stream(
    backend: Backend,
    body: ChatCompletionRequest,
    upstream_model: str,
    request: Request,
) -> AsyncIterator[bytes]:
    """Translate a backend chunk stream into OpenAI SSE bytes.

    Polls ``request.is_disconnected()`` between chunks; on disconnect we exit
    the loop, which triggers the upstream stream's ``__aexit__`` and closes the
    httpx connection. That stops vLLM/Ollama from continuing to generate tokens
    nobody will read.
    """
    # Bail out before we open the upstream if the client is already gone -
    # the previous version only checked after the first chunk arrived.
    if await request.is_disconnected():
        return
    try:
        async for chunk in backend.stream_chat_completion(body, upstream_model):
            if await request.is_disconnected():
                return
            payload = chunk.model_dump_json(exclude_none=True)
            yield f"data: {payload}\n\n".encode()
        yield b"data: [DONE]\n\n"
    except httpx.HTTPError as e:
        err = APIErrorResponse(
            error=APIErrorBody(message=str(e), type="upstream_error", code="upstream_error")
        )
        yield f"data: {err.model_dump_json(exclude_none=True)}\n\n".encode()


@router.post("/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
):
    await enforce_tpm(request, body)
    rt = _get_router(request)
    primary, _ = rt.resolve(body.model)
    request.state.model = body.model
    request.state.backend = primary.name
    request.state.tokens_in = count_request_tokens(body)

    if body.stream:
        # Streaming uses only the primary route - we can't roll back already
        # emitted chunks if a mid-stream failure happens.
        upstream_model = rt.resolve(body.model)[1]
        return StreamingResponse(
            _sse_chat_stream(primary, body, upstream_model, request),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",  # tell nginx not to buffer
            },
        )

    response = await rt.execute_chat(body)
    if response.usage is not None:
        request.state.tokens_out = response.usage.completion_tokens
    return response
