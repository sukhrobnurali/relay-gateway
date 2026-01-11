"""``POST /v1/completions`` - the legacy text-completion endpoint.

Mostly translated by each backend; we keep it thin here.
"""

from __future__ import annotations

from fastapi import APIRouter, Request

from relay_gateway.errors import GatewayError
from relay_gateway.ratelimit.middleware import enforce_tpm
from relay_gateway.ratelimit.tokenization import count_request_tokens
from relay_gateway.routing.router import Router
from relay_gateway.schemas.openai import CompletionRequest, CompletionResponse

router = APIRouter(prefix="/v1", tags=["completions"])


def _get_router(request: Request) -> Router:
    rt: Router | None = getattr(request.app.state, "router", None)
    if rt is None:
        raise GatewayError("router not initialised", code="router_not_ready")
    return rt


class StreamingNotImplementedError(GatewayError):
    status_code = 501
    error_type = "server_error"
    code = "streaming_unimplemented"


@router.post("/completions", response_model=CompletionResponse)
async def completions(
    body: CompletionRequest,
    request: Request,
) -> CompletionResponse:
    if body.stream:
        raise StreamingNotImplementedError("streaming legacy completions are not supported in v0.1")
    await enforce_tpm(request, body)
    rt = _get_router(request)
    primary, _ = rt.resolve(body.model)
    request.state.model = body.model
    request.state.backend = primary.name
    request.state.tokens_in = count_request_tokens(body)
    response = await rt.execute_completion(body)
    if response.usage is not None:
        request.state.tokens_out = response.usage.completion_tokens
    return response
