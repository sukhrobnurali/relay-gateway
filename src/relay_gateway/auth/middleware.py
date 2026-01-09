"""Bearer-token auth as ASGI middleware.

Sits as the outermost middleware so the rate limiter (and any later layer)
can rely on ``request.state.api_key`` being present. Returns OpenAI-shaped
401 directly because BaseHTTPMiddleware-raised exceptions skip the FastAPI
exception handlers.
"""

from __future__ import annotations

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

from relay_gateway.auth.api_key import extract_bearer_token, find_matching_key
from relay_gateway.config import Settings

_SKIP_PREFIXES = ("/healthz", "/readyz")


def _unauthorized(message: str, code: str) -> JSONResponse:
    return JSONResponse(
        status_code=401,
        content={
            "error": {
                "message": message,
                "type": "authentication_error",
                "code": code,
                "param": None,
            }
        },
    )


class AuthMiddleware(BaseHTTPMiddleware):
    """Resolve the caller's API key and stash it on ``request.state``."""

    def __init__(self, app: ASGIApp, *, settings: Settings) -> None:
        super().__init__(app)
        self._settings = settings

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        if not self._settings.auth_enabled:
            return await call_next(request)

        path = request.url.path
        if any(path.startswith(p) for p in _SKIP_PREFIXES):
            return await call_next(request)

        token = extract_bearer_token(request.headers.get("authorization"))
        if token is None:
            return _unauthorized(
                "missing or malformed Authorization header",
                "invalid_authorization_header",
            )
        matched = find_matching_key(token, self._settings.api_keys)
        if matched is None:
            return _unauthorized("invalid api key", "invalid_api_key")
        request.state.api_key = matched
        return await call_next(request)
