"""Model -> backend resolution and the registry of backend instances.

The router owns a single shared ``httpx.AsyncClient`` and instantiates one
backend adapter per configured backend in the settings. Adapters are
constructed at app startup; ``resolve()`` returns one based on the model the
client asked for.
"""

from __future__ import annotations

import httpx

from relay_gateway.backends.base import Backend
from relay_gateway.backends.ollama import OllamaBackend
from relay_gateway.backends.openai import OpenAIBackend
from relay_gateway.backends.vllm import VLLMBackend
from relay_gateway.config import BackendConfig, Settings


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

    async def aclose(self) -> None:
        for b in self._backends.values():
            await b.aclose()
        if self._owns_client:
            await self._client.aclose()
