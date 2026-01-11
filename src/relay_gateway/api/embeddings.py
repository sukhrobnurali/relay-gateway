"""``POST /v1/embeddings``."""

from __future__ import annotations

from fastapi import APIRouter, Request

from relay_gateway.errors import GatewayError
from relay_gateway.ratelimit.middleware import enforce_tpm
from relay_gateway.ratelimit.tokenization import count_request_tokens
from relay_gateway.routing.router import Router
from relay_gateway.schemas.openai import EmbeddingsRequest, EmbeddingsResponse

router = APIRouter(prefix="/v1", tags=["embeddings"])


def _get_router(request: Request) -> Router:
    rt: Router | None = getattr(request.app.state, "router", None)
    if rt is None:
        raise GatewayError("router not initialised", code="router_not_ready")
    return rt


@router.post("/embeddings", response_model=EmbeddingsResponse)
async def embeddings(
    body: EmbeddingsRequest,
    request: Request,
) -> EmbeddingsResponse:
    await enforce_tpm(request, body)
    rt = _get_router(request)
    primary, _ = rt.resolve(body.model)
    request.state.model = body.model
    request.state.backend = primary.name
    request.state.tokens_in = count_request_tokens(body)
    response = await rt.execute_embeddings(body)
    request.state.tokens_out = 0
    return response
