"""Canonical error taxonomy and OpenAI-shaped response mapping.

Every error the gateway returns ends up in the OpenAI ``{"error": {...}}``
shape, regardless of whether it originated here or was bubbled up from an
upstream backend. Endpoints raise ``GatewayError`` (or a subclass); the global
exception handlers translate them.
"""

from __future__ import annotations

from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


class GatewayError(Exception):
    """Base class for all gateway errors that map to OpenAI-shaped responses."""

    status_code: int = 500
    error_type: str = "server_error"
    code: str | None = None

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        param: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code or self.code
        self.param = param


class InvalidRequestError(GatewayError):
    status_code = 400
    error_type = "invalid_request_error"


class AuthenticationError(GatewayError):
    status_code = 401
    error_type = "authentication_error"


class PermissionDeniedError(GatewayError):
    status_code = 403
    error_type = "permission_error"


class NotFoundError(GatewayError):
    status_code = 404
    error_type = "not_found_error"


class PayloadTooLargeError(GatewayError):
    status_code = 413
    error_type = "invalid_request_error"
    code = "payload_too_large"


class RateLimitedError(GatewayError):
    status_code = 429
    error_type = "rate_limit_exceeded"

    def __init__(
        self,
        message: str,
        *,
        retry_after: int | None = None,
        code: str | None = None,
        param: str | None = None,
    ) -> None:
        super().__init__(message, code=code, param=param)
        self.retry_after = retry_after


class UpstreamError(GatewayError):
    status_code = 502
    error_type = "upstream_error"


class UpstreamTimeoutError(GatewayError):
    status_code = 504
    error_type = "timeout"
    code = "upstream_timeout"


def _shape_response(
    message: str,
    error_type: str,
    status_code: int,
    *,
    code: str | None = None,
    param: str | None = None,
    retry_after: int | None = None,
) -> JSONResponse:
    body: dict[str, Any] = {
        "error": {
            "message": message,
            "type": error_type,
            "code": code,
            "param": param,
        }
    }
    headers: dict[str, str] = {}
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    return JSONResponse(content=body, status_code=status_code, headers=headers)


def install_exception_handlers(app: FastAPI) -> None:
    """Register global handlers that turn known errors into OpenAI-shaped JSON."""

    from relay_gateway.routing.router import (
        BackendNotConfiguredError,
        ModelNotFoundError,
    )

    @app.exception_handler(GatewayError)
    async def _gateway(_request: Request, exc: GatewayError) -> JSONResponse:
        retry_after = getattr(exc, "retry_after", None)
        return _shape_response(
            exc.message,
            exc.error_type,
            exc.status_code,
            code=exc.code,
            param=exc.param,
            retry_after=retry_after,
        )

    @app.exception_handler(ModelNotFoundError)
    async def _model_404(_request: Request, exc: ModelNotFoundError) -> JSONResponse:
        return _shape_response(
            f"the model `{exc.model}` does not exist or is not available",
            "not_found_error",
            404,
            code="model_not_found",
            param="model",
        )

    @app.exception_handler(BackendNotConfiguredError)
    async def _backend_unconfigured(
        _request: Request, exc: BackendNotConfiguredError
    ) -> JSONResponse:
        return _shape_response(
            f"backend `{exc.backend_name}` is not available",
            "server_error",
            503,
            code="backend_not_configured",
        )

    @app.exception_handler(httpx.TimeoutException)
    async def _upstream_timeout(_request: Request, _exc: httpx.TimeoutException) -> JSONResponse:
        return _shape_response(
            "upstream timed out",
            "timeout",
            504,
            code="upstream_timeout",
        )

    @app.exception_handler(httpx.HTTPStatusError)
    async def _upstream_http(_request: Request, exc: httpx.HTTPStatusError) -> JSONResponse:
        status = exc.response.status_code
        if status in (502, 503, 504):
            # Preserve the upstream's own gateway/unavailable status so callers
            # can keep their own retry-with-backoff logic.
            return _shape_response(
                f"upstream returned HTTP {status}",
                "upstream_error",
                status,
                code="upstream_overloaded",
            )
        if 500 <= status < 600:
            return _shape_response(
                f"upstream returned HTTP {status}",
                "upstream_error",
                502,
                code="upstream_error",
            )
        # 4xx leaks through unchanged - the client's request was the problem.
        return _shape_response(
            f"upstream returned HTTP {status}",
            "invalid_request_error",
            status,
            code="upstream_invalid_request",
        )

    @app.exception_handler(httpx.HTTPError)
    async def _upstream_general(_request: Request, exc: httpx.HTTPError) -> JSONResponse:
        return _shape_response(
            f"upstream error: {exc}",
            "upstream_error",
            502,
            code="upstream_error",
        )
