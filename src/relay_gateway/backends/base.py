"""Common protocol all backend adapters implement."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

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


@runtime_checkable
class Backend(Protocol):
    """A backend adapter speaks to one upstream LLM server.

    Implementations translate between the OpenAI request/response shapes used
    inside the gateway and whatever the upstream actually expects.
    """

    name: str
    config: BackendConfig

    async def chat_completion(
        self,
        request: ChatCompletionRequest,
        upstream_model: str,
    ) -> ChatCompletionResponse: ...

    def stream_chat_completion(
        self,
        request: ChatCompletionRequest,
        upstream_model: str,
    ) -> AsyncIterator[ChatCompletionChunk]: ...

    async def completion(
        self,
        request: CompletionRequest,
        upstream_model: str,
    ) -> CompletionResponse: ...

    async def embeddings(
        self,
        request: EmbeddingsRequest,
        upstream_model: str,
    ) -> EmbeddingsResponse: ...

    async def list_models(self) -> list[str]: ...

    async def health(self) -> bool: ...

    async def aclose(self) -> None: ...
