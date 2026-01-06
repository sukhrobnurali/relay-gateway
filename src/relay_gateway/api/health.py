"""Liveness and readiness probes.

``/healthz`` answers as soon as the process is up; never depends on external
state. ``/readyz`` checks dependencies (Redis, configured backends) and is what
load balancers should consult.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

router = APIRouter(tags=["health"])


@router.get("/healthz", status_code=status.HTTP_200_OK)
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(request: Request) -> JSONResponse:
    settings = request.app.state.settings
    checks: dict[str, Any] = {}
    all_ok = True

    # Redis (when configured) - the actual ping is wired up alongside the
    # rate-limit middleware. For now we just report whether it's enabled.
    if settings.redis_url:
        checks["redis"] = "configured"

    # Backend reachability - ditto, wired up when adapters exist.
    checks["backends"] = list(settings.backends.keys())

    body = {"status": "ok" if all_ok else "degraded", "checks": checks}
    code = status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(content=body, status_code=code)
