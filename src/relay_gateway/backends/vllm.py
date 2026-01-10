"""vLLM backend adapter.

vLLM exposes an OpenAI-compatible API at ``{base_url}/v1/...`` so the bulk of
this adapter is passthrough. We swap the ``model`` field for the configured
upstream id on the way in, and substitute the gateway alias back on the way
out so clients never see the internal name.

Streaming chunks arrive as OpenAI SSE already; we strip the ``data:`` prefix
and parse each one back into ``ChatCompletionChunk`` so downstream code is
adapter-agnostic.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from relay_gateway.config import BackendConfig
from relay_gateway.schemas.openai import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionRequest,
    CompletionResponse,
    EmbeddingsRequest,
    EmbeddingsResponse,
)


class VLLMBackend:
    """Adapter for an OpenAI-compatible vLLM server."""

    name: str
    config: BackendConfig

    def __init__(
        self,
        name: str,
        config: BackendConfig,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = name
        self.config = config
        self._client = client or httpx.AsyncClient(timeout=config.timeout)
        self._owns_client = client is None

    @property
    def base_url(self) -> str:
        return str(self.config.base_url).rstrip("/")

    def _headers(self) -> dict[str, str]:
        if self.config.api_key is None:
            return {}
        return {"Authorization": f"Bearer {self.config.api_key.get_secret_value()}"}

    def _payload(
        self,
        request: ChatCompletionRequest | CompletionRequest | EmbeddingsRequest,
        upstream_model: str,
        *,
        stream: bool | None = None,
    ) -> dict[str, Any]:
        body = request.model_dump(exclude_none=True)
        body["model"] = upstream_model
        if stream is not None:
            body["stream"] = stream
        return body

    async def chat_completion(
        self,
        request: ChatCompletionRequest,
        upstream_model: str,
    ) -> ChatCompletionResponse:
        body = self._payload(request, upstream_model, stream=False)
        resp = await self._client.post(
            f"{self.base_url}/v1/chat/completions", json=body, headers=self._headers()
        )
        resp.raise_for_status()
        data = resp.json()
        data["model"] = request.model
        return ChatCompletionResponse.model_validate(data)

    async def stream_chat_completion(
        self,
        request: ChatCompletionRequest,
        upstream_model: str,
    ) -> AsyncIterator[ChatCompletionChunk]:
        body = self._payload(request, upstream_model, stream=True)
        async with self._client.stream(
            "POST",
            f"{self.base_url}/v1/chat/completions",
            json=body,
            headers=self._headers(),
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                payload = line[len("data:") :].strip()
                if payload == "[DONE]":
                    return
                data = json.loads(payload)
                data["model"] = request.model
                yield ChatCompletionChunk.model_validate(data)

    async def completion(
        self,
        request: CompletionRequest,
        upstream_model: str,
    ) -> CompletionResponse:
        body = self._payload(request, upstream_model, stream=False)
        resp = await self._client.post(
            f"{self.base_url}/v1/completions", json=body, headers=self._headers()
        )
        resp.raise_for_status()
        data = resp.json()
        data["model"] = request.model
        return CompletionResponse.model_validate(data)

    async def embeddings(
        self,
        request: EmbeddingsRequest,
        upstream_model: str,
    ) -> EmbeddingsResponse:
        body = self._payload(request, upstream_model)
        resp = await self._client.post(
            f"{self.base_url}/v1/embeddings", json=body, headers=self._headers()
        )
        resp.raise_for_status()
        data = resp.json()
        data["model"] = request.model
        return EmbeddingsResponse.model_validate(data)

    async def list_models(self) -> list[str]:
        resp = await self._client.get(f"{self.base_url}/v1/models", headers=self._headers())
        resp.raise_for_status()
        data = resp.json()
        return [m.get("id", "") for m in data.get("data", []) if m.get("id")]

    async def health(self) -> bool:
        try:
            r = await self._client.get(f"{self.base_url}/health", timeout=5.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
