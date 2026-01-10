"""Model -> backend resolution and the registry of backend instances.

The router owns a single shared ``httpx.AsyncClient`` and instantiates one
backend adapter per configured backend in the settings. Adapters are
constructed at app startup; ``resolve()`` returns one based on the model the
client asked for, and ``resolve_chain()`` extends that with the configured
fallback list so non-streaming requests can survive an upstream blip.
"""

from __future__ import annotations

import httpx

from relay_gateway.backends.base import Backend
from relay_gateway.backends.ollama import OllamaBackend
from relay_gateway.backends.openai import OpenAIBackend
from relay_gateway.backends.vllm import VLLMBackend
from relay_gateway.config import BackendConfig, Settings
from relay_gateway.schemas.openai import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionRequest,
    CompletionResponse,
    EmbeddingsRequest,
    EmbeddingsResponse,
)


class ModelNotFoundError(Exception):
    """The client asked for a model that has no route in the config."""

    def __init__(self, model: str) -> None:
        super().__init__(f"model not found: {model}")
        self.model = model


class BackendNotConfiguredError(Exception):
    """A model route points at a backend name that doesn't exist."""

    def __init__(self, backend_name: str) -> None:
        super().__init__(f"backend not configured: {backend_name}")
        self.backend_name = backend_name


class UnsupportedBackendTypeError(Exception):
    def __init__(self, backend_type: str) -> None:
        super().__init__(f"unsupported backend type: {backend_type}")
        self.backend_type = backend_type


def _build_backend(name: str, config: BackendConfig, client: httpx.AsyncClient) -> Backend:
    match config.type:
        case "ollama":
            return OllamaBackend(name, config, client=client)
        case "vllm":
            return VLLMBackend(name, config, client=client)
        case "openai":
            return OpenAIBackend(name, config, client=client)
        case _:  # pragma: no cover - exhaustive over the Literal
            raise UnsupportedBackendTypeError(config.type)


class Router:
    """Owns the backend registry and the shared HTTP client."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._client = client or httpx.AsyncClient()
        self._owns_client = client is None
        self._backends: dict[str, Backend] = {}
        for name, cfg in settings.backends.items():
            try:
                self._backends[name] = _build_backend(name, cfg, self._client)
            except UnsupportedBackendTypeError:
                # Skip unsupported types - they'll surface as BackendNotConfiguredError
                # if a route points at them. Real registration happens once each
                # adapter exists.
                continue

    @property
    def backends(self) -> dict[str, Backend]:
        return dict(self._backends)

    def resolve(self, model: str) -> tuple[Backend, str]:
        """Look up ``model`` in the routing table and return ``(backend, upstream_name)``.

        Raises ``ModelNotFoundError`` if no route exists, or
        ``BackendNotConfiguredError`` if the route names a backend we don't have.
        """
        route = self.settings.resolve_route(model)
        if route is None:
            raise ModelNotFoundError(model)
        backend = self._backends.get(route.backend)
        if backend is None:
            raise BackendNotConfiguredError(route.backend)
        return backend, route.upstream_model or model

    def resolve_chain(self, model: str) -> list[tuple[Backend, str]]:
        """Return the primary route plus configured fallbacks, in order.

        Fallbacks that point at unknown models or unconfigured backends are
        skipped silently (we don't want to fail the whole request for a stale
        fallback entry); the primary route still raises if it's broken.
        """
        # Resolve the primary up front so a missing primary surfaces before
        # we silently skip everything.
        chain: list[tuple[Backend, str]] = [self.resolve(model)]
        seen: set[str] = {model}
        queue: list[str] = []
        primary_route = self.settings.resolve_route(model)
        if primary_route is not None:
            queue.extend(primary_route.fallbacks)
        while queue:
            m = queue.pop(0)
            if m in seen:
                continue
            seen.add(m)
            route = self.settings.resolve_route(m)
            if route is None:
                continue
            backend = self._backends.get(route.backend)
            if backend is None:
                continue
            chain.append((backend, route.upstream_model or m))
            queue.extend(route.fallbacks)
        return chain

    async def execute_chat(
        self, request: ChatCompletionRequest
    ) -> ChatCompletionResponse:
        """Try the primary route and any fallbacks until one succeeds."""
        chain = self.resolve_chain(request.model)
        last_err: httpx.HTTPError | None = None
        for backend, upstream_model in chain:
            try:
                return await backend.chat_completion(request, upstream_model)
            except httpx.HTTPStatusError as e:
                # 4xx is the client's fault - failing over wouldn't help.
                if e.response.status_code < 500:
                    raise
                last_err = e
            except httpx.HTTPError as e:
                last_err = e
        raise last_err  # type: ignore[misc]

    async def execute_completion(
        self, request: CompletionRequest
    ) -> CompletionResponse:
        chain = self.resolve_chain(request.model)
        last_err: httpx.HTTPError | None = None
        for backend, upstream_model in chain:
            try:
                return await backend.completion(request, upstream_model)
            except httpx.HTTPStatusError as e:
                if e.response.status_code < 500:
                    raise
                last_err = e
            except httpx.HTTPError as e:
                last_err = e
        raise last_err  # type: ignore[misc]

    async def execute_embeddings(
        self, request: EmbeddingsRequest
    ) -> EmbeddingsResponse:
        chain = self.resolve_chain(request.model)
        last_err: httpx.HTTPError | None = None
        for backend, upstream_model in chain:
            try:
                return await backend.embeddings(request, upstream_model)
            except httpx.HTTPStatusError as e:
                if e.response.status_code < 500:
                    raise
                last_err = e
            except httpx.HTTPError as e:
                last_err = e
        raise last_err  # type: ignore[misc]

    async def aclose(self) -> None:
        for b in self._backends.values():
            await b.aclose()
        if self._owns_client:
            await self._client.aclose()
