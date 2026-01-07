"""``POST /v1/chat/completions`` - the gateway's main path."""

from __future__ import annotations

from fastapi import APIRouter, Request

from relay_gateway.errors import GatewayError
from relay_gateway.routing.router import Router
from relay_gateway.schemas.openai import ChatCompletionRequest, ChatCompletionResponse

router = APIRouter(prefix="/v1", tags=["chat"])


class StreamingNotImplementedError(GatewayError):
    status_code = 501
    error_type = "server_error"
    code = "streaming_unimplemented"


def _get_router(request: Request) -> Router:
    rt: Router | None = getattr(request.app.state, "router", None)
    if rt is None:
        raise GatewayError("router not initialised", code="router_not_ready")
    return rt


@router.post("/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
) -> ChatCompletionResponse:
    rt = _get_router(request)
    backend, upstream_model = rt.resolve(body.model)

    if body.stream:
        # Streaming lands in the next batch of commits.
        raise StreamingNotImplementedError("streaming chat completions not yet implemented")

    return await backend.chat_completion(body, upstream_model)
