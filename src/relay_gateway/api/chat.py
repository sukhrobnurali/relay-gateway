"""``POST /v1/chat/completions`` - the gateway's main path."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status

from relay_gateway.routing.router import (
    BackendNotConfiguredError,
    ModelNotFoundError,
    Router,
)
from relay_gateway.schemas.openai import ChatCompletionRequest, ChatCompletionResponse

router = APIRouter(prefix="/v1", tags=["chat"])


def _get_router(request: Request) -> Router:
    rt: Router | None = getattr(request.app.state, "router", None)
    if rt is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="router not initialised",
        )
    return rt


@router.post("/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
) -> ChatCompletionResponse:
    rt = _get_router(request)
    try:
        backend, upstream_model = rt.resolve(body.model)
    except ModelNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except BackendNotConfiguredError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e

    if body.stream:
        # Streaming lands in the next batch of commits.
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="streaming chat completions not yet implemented",
        )

    return await backend.chat_completion(body, upstream_model)
