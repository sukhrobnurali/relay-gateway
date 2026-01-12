"""Prometheus metrics middleware and the ``/metrics`` exposition endpoint.

The middleware tracks the standard four golden signals at the path/method
granularity. Per-(model, backend) labels come from ``request.state`` when
the route handler populates them.
"""

from __future__ import annotations

import time

from fastapi import APIRouter, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response as StarletteResponse
from starlette.types import ASGIApp

# Latency buckets in seconds; tuned for LLM workloads where p99 is in the
# multi-second range, not the millisecond range.
_LATENCY_BUCKETS = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
)


class GatewayMetrics:
    """Bundle of prometheus collectors registered into a private registry."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests_total = Counter(
            "relay_gateway_requests_total",
            "Total HTTP requests handled by the gateway.",
            ["method", "path", "status", "model", "backend"],
            registry=self.registry,
        )
        self.request_duration = Histogram(
            "relay_gateway_request_duration_seconds",
            "End-to-end request latency in seconds.",
            ["method", "path", "model", "backend"],
            buckets=_LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.tokens_in = Counter(
            "relay_gateway_tokens_in_total",
            "Estimated input tokens charged to TPM buckets.",
            ["model", "backend"],
            registry=self.registry,
        )
        self.tokens_out = Counter(
            "relay_gateway_tokens_out_total",
            "Output tokens reported by the upstream backend.",
            ["model", "backend"],
            registry=self.registry,
        )


class MetricsMiddleware(BaseHTTPMiddleware):
    """Record a counter+histogram observation per request."""

    def __init__(self, app: ASGIApp, *, metrics: GatewayMetrics) -> None:
        super().__init__(app)
        self._m = metrics

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> StarletteResponse:
        if request.url.path == "/metrics":
            return await call_next(request)

        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            elapsed = time.perf_counter() - started
            model = getattr(request.state, "model", "") or ""
            backend = getattr(request.state, "backend", "") or ""
            path = request.url.path
            self._m.requests_total.labels(
                method=request.method,
                path=path,
                status=str(status),
                model=model,
                backend=backend,
            ).inc()
            self._m.request_duration.labels(
                method=request.method,
                path=path,
                model=model,
                backend=backend,
            ).observe(elapsed)
            t_in = getattr(request.state, "tokens_in", None)
            t_out = getattr(request.state, "tokens_out", None)
            if isinstance(t_in, int) and t_in > 0:
                self._m.tokens_in.labels(model=model, backend=backend).inc(t_in)
            if isinstance(t_out, int) and t_out > 0:
                self._m.tokens_out.labels(model=model, backend=backend).inc(t_out)


def make_metrics_router(metrics: GatewayMetrics) -> APIRouter:
    router = APIRouter(tags=["meta"])

    @router.get("/metrics", include_in_schema=False)
    async def _metrics() -> Response:
        return Response(
            content=generate_latest(metrics.registry),
            media_type=CONTENT_TYPE_LATEST,
        )

    return router
