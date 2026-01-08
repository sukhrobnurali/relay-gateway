"""FastAPI app entry point and `relay-gateway` console script."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from relay_gateway import __version__
from relay_gateway.api.chat import router as chat_router
from relay_gateway.api.completions import router as completions_router
from relay_gateway.api.health import router as health_router
from relay_gateway.api.models import router as models_router
from relay_gateway.config import Settings, load_settings
from relay_gateway.errors import install_exception_handlers
from relay_gateway.routing.router import Router


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        rt = Router(settings)
        _app.state.router = rt
        try:
            yield
        finally:
            await rt.aclose()

    app = FastAPI(
        title="relay-gateway",
        version=__version__,
        description="Self-hosted-first OpenAI-compatible gateway.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    install_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(models_router)
    app.include_router(chat_router)
    app.include_router(completions_router)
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
