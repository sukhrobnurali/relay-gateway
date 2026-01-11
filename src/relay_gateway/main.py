"""FastAPI app entry point and `relay-gateway` console script."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from relay_gateway import __version__
from relay_gateway.api.chat import router as chat_router
from relay_gateway.api.completions import router as completions_router
from relay_gateway.api.embeddings import router as embeddings_router
from relay_gateway.api.health import router as health_router
from relay_gateway.api.models import router as models_router
from relay_gateway.auth.middleware import AuthMiddleware
from relay_gateway.config import Settings, load_settings
from relay_gateway.errors import install_exception_handlers
from relay_gateway.observability.logging import RequestLogMiddleware, configure_logging
from relay_gateway.observability.metrics import (
    GatewayMetrics,
    MetricsMiddleware,
    make_metrics_router,
)
from relay_gateway.ratelimit.middleware import RateLimitMiddleware
from relay_gateway.ratelimit.redis_store import make_redis_client
from relay_gateway.ratelimit.sliding_window import SlidingWindowLimiter
from relay_gateway.routing.router import Router


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    configure_logging(settings.server.log_level)

    redis_client = None
    limiter: SlidingWindowLimiter | None = None
    if settings.rate_limit_enabled and settings.redis_url:
        redis_client = make_redis_client(settings.redis_url)
        limiter = SlidingWindowLimiter(redis_client)
    metrics = GatewayMetrics()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        rt = Router(settings)
        _app.state.router = rt
        try:
            yield
        finally:
            await rt.aclose()
            if redis_client is not None:
                await redis_client.aclose()

    app = FastAPI(
        title="relay-gateway",
        version=__version__,
        description="Self-hosted-first OpenAI-compatible gateway.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.metrics = metrics
    if limiter is not None:
        app.state.limiter = limiter
        app.add_middleware(RateLimitMiddleware, settings=settings, limiter=limiter)
    # Auth wraps the rate limiter so ``request.state.api_key`` is populated
    # before the limiter reads it.
    app.add_middleware(AuthMiddleware, settings=settings)
    # Metrics + logging sit outermost so they observe the whole request lifecycle,
    # including 401s from auth and 429s from the rate limiter. Logging is added
    # last (=> outermost) so the access line is the very last thing emitted.
    app.add_middleware(MetricsMiddleware, metrics=metrics)
    app.add_middleware(RequestLogMiddleware, settings=settings)
    install_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(models_router)
    app.include_router(chat_router)
    app.include_router(completions_router)
    app.include_router(embeddings_router)
    app.include_router(make_metrics_router(metrics))
    return app


# Module-level app instance for `uvicorn relay_gateway.main:app`.
app = create_app()


def run() -> None:
    """Console-script entry point declared in ``pyproject.toml``."""
    import uvicorn

    settings = load_settings()
    uvicorn.run(
        "relay_gateway.main:app",
        host=settings.server.host,
        port=settings.server.port,
        log_level=settings.server.log_level.lower(),
    )
