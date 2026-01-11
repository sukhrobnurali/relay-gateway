"""Per-request structured logging.

One JSON line per request, emitted after the response is computed so we have
the final status, latency, and any model/backend info the route handler
stashed on ``request.state``.
"""

from __future__ import annotations

import logging
import time
import uuid

import structlog
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp

from relay_gateway.config import APIKey, Settings


def configure_logging(level: str = "INFO") -> None:
    """Set up structlog to emit JSON lines on stdout.

    Idempotent: re-configuring on an already-configured process is fine.
    """
    logging.basicConfig(
        format="%(message)s",
        level=level,
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper(), logging.INFO)
        ),
        cache_logger_on_first_use=True,
    )


_logger = structlog.get_logger("relay_gateway.access")


class RequestLogMiddleware(BaseHTTPMiddleware):
    """Emit one access-log line per request once it has been processed."""

    def __init__(self, app: ASGIApp, *, settings: Settings) -> None:
        super().__init__(app)
        self._request_id_header = settings.server.request_id_header

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        request_id = request.headers.get(self._request_id_header) or uuid.uuid4().hex
        request.state.request_id = request_id

        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers.setdefault(self._request_id_header, request_id)
            return response
        finally:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            api_key = getattr(request.state, "api_key", None)
            key_name = api_key.name if isinstance(api_key, APIKey) else None
            _logger.info(
                "request",
                request_id=request_id,
                method=request.method,
                path=request.url.path,
                status=status,
                latency_ms=latency_ms,
                key=key_name,
                model=getattr(request.state, "model", None),
                backend=getattr(request.state, "backend", None),
                tokens_in=getattr(request.state, "tokens_in", None),
                tokens_out=getattr(request.state, "tokens_out", None),
            )
