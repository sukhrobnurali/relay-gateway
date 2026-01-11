"""ASGI middleware that enforces a per-API-key sliding-window RPM budget.

Sits outside FastAPI's exception-handler middleware (added at app construction
time, so it's the outermost layer), which means raised exceptions here would
bypass the ``GatewayError`` handler. To keep the OpenAI-shaped 429 body
consistent we build the ``JSONResponse`` directly instead of raising
``RateLimitedError``.

The caller's ``APIKey`` is read from ``request.state.api_key``, which the
``AuthMiddleware`` sets when wrapped *outside* this layer.

TPM (tokens-per-minute) enforcement happens inside route handlers via
``enforce_tpm`` because the parsed request body isn't available at the
middleware layer without fragile body-buffering tricks.
"""

from __future__ import annotations

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

from relay_gateway.config import APIKey, Settings
from relay_gateway.errors import RateLimitedError
from relay_gateway.ratelimit.sliding_window import SlidingWindowLimiter, retry_after_seconds
from relay_gateway.ratelimit.tokenization import count_request_tokens
from relay_gateway.schemas.openai import (
    ChatCompletionRequest,
    CompletionRequest,
    EmbeddingsRequest,
)

_SKIP_PREFIXES = ("/healthz", "/readyz")
_WINDOW_MS = 60_000


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Per-API-key, per-path sliding-window RPM enforcement."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        settings: Settings,
        limiter: SlidingWindowLimiter,
    ) -> None:
        super().__init__(app)
        self._settings = settings
        self._limiter = limiter

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        if not self._should_check(request):
            return await call_next(request)

        api_key = self._resolve_api_key(request)
        if api_key is None:
            # No identifiable caller -> let the auth dependency reject (or pass
            # through if auth is disabled). We don't rate-limit anonymous traffic.
            return await call_next(request)

        request.state.api_key = api_key

        limits = api_key.limits or self._settings.default_limits
        if limits is None or limits.rpm is None:
            return await call_next(request)

        bucket = f"rl:{api_key.name}:{request.url.path}:rpm"
        allowed, _current, retry_ms = await self._limiter.consume(
            bucket,
            limit=limits.rpm,
            window_ms=_WINDOW_MS,
            cost=1,
        )
        if allowed:
            return await call_next(request)

        retry_after = retry_after_seconds(retry_ms)
        return JSONResponse(
            status_code=429,
            content={
                "error": {
                    "message": f"rate limit exceeded for key `{api_key.name}`",
                    "type": "rate_limit_exceeded",
                    "code": "rate_limit_exceeded",
                    "param": None,
                }
            },
            headers={"Retry-After": str(retry_after)},
        )

    def _should_check(self, request: Request) -> bool:
        if not self._settings.rate_limit_enabled:
            return False
        path = request.url.path
        return not any(path.startswith(p) for p in _SKIP_PREFIXES)

    def _resolve_api_key(self, request: Request) -> APIKey | None:
        cached = getattr(request.state, "api_key", None)
        return cached if isinstance(cached, APIKey) else None


async def enforce_tpm(
    request: Request,
    body: ChatCompletionRequest | CompletionRequest | EmbeddingsRequest,
) -> None:
    """Charge the input-token cost of ``body`` against the caller's TPM bucket.

    Reads the ``APIKey`` and ``SlidingWindowLimiter`` off ``request.state`` /
    ``request.app.state``; no-ops when either isn't configured. Raises
    ``RateLimitedError`` (HTTP 429) when the budget is exhausted.
    """
    api_key = getattr(request.state, "api_key", None)
    if not isinstance(api_key, APIKey):
        return
    limiter: SlidingWindowLimiter | None = getattr(
        request.app.state, "limiter", None
    )
    if limiter is None:
        return

    settings: Settings | None = getattr(request.app.state, "settings", None)
    if settings is None or not settings.rate_limit_enabled:
        return
    limits = api_key.limits or settings.default_limits
    if limits is None or limits.tpm is None:
        return

    cost = max(1, count_request_tokens(body))
    bucket = f"rl:{api_key.name}:{body.model}:tpm"
    allowed, _current, retry_ms = await limiter.consume(
        bucket,
        limit=limits.tpm,
        window_ms=_WINDOW_MS,
        cost=cost,
    )
    if allowed:
        return
    raise RateLimitedError(
        f"tpm budget exhausted for key `{api_key.name}` on model `{body.model}`",
        retry_after=retry_after_seconds(retry_ms),
        code="tpm_exceeded",
    )
