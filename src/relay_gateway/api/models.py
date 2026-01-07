"""``GET /v1/models`` - returns the configured model list in OpenAI shape."""

from __future__ import annotations

from fastapi import APIRouter, Request

from relay_gateway.schemas.openai import ModelList, ModelObject

router = APIRouter(prefix="/v1", tags=["models"])


@router.get("/models", response_model=ModelList)
async def list_models(request: Request) -> ModelList:
    settings = request.app.state.settings
    return ModelList(data=[ModelObject(id=name) for name in settings.models])
