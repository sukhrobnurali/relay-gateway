"""ASGI middleware that enforces a per-API-key sliding-window RPM budget.

Sits outside FastAPI's exception-handler middleware (added at app construction
time, so it's the outermost layer), which means raised exceptions here would
bypass the ``GatewayError`` handler. To keep the OpenAI-shaped 429 body
consistent we build the ``JSONResponse`` directly instead of raising
``RateLimitedError``.

Auth duplication note: the middleware re-extracts the bearer token because the
``authenticate`` dependency runs *after* middleware in the request lifecycle.
The auth-into-middleware refactor on Day 4 collapses that.
"""

from __future__ import annotations

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

from relay_gateway.auth.api_key import extract_bearer_token, find_matching_key
from relay_gateway.config import APIKey, Settings
from relay_gateway.ratelimit.sliding_window import SlidingWindowLimiter, retry_after_seconds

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
        if isinstance(cached, APIKey):
            return cached
        if not self._settings.auth_enabled:
            return None
        token = extract_bearer_token(request.headers.get("authorization"))
        if token is None:
            return None
        return find_matching_key(token, self._settings.api_keys)
