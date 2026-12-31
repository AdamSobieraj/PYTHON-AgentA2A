"""Liveness and readiness endpoints.

Both report the build identity (git SHA + app version) so every bug report maps
to an exact build.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from fastapi import APIRouter

from agent_a2a.domain.errors import DomainError
from agent_a2a.schemas.errors import HealthResponse, ReadinessResponse


@dataclass(frozen=True)
class BuildInfo:
    """Identity embedded at build time."""

    version: str
    commit: str | None = None
    environment: str | None = None


#: A readiness probe for one backing dependency. Returns True when reachable.
ReadinessCheck = Callable[[], Awaitable[bool]]


def create_health_router(
    build: BuildInfo, checks: dict[str, ReadinessCheck]
) -> APIRouter:
    """Router exposing ``/healthz`` (liveness) and ``/readyz`` (readiness)."""

    router = APIRouter(tags=['Operational'])

    @router.get('/healthz', response_model=HealthResponse, summary='Liveness probe')
    async def healthz() -> HealthResponse:
        # Liveness answers "is this process up", not "are dependencies up".
        return HealthResponse(status='alive', **build.__dict__)

    @router.get('/readyz', response_model=ReadinessResponse, summary='Readiness probe')
    async def readyz() -> ReadinessResponse:
        results: dict[str, bool] = {}
        failed = False
        for name, check in checks.items():
            try:
                results[name] = bool(await check())
            except DomainError:
                results[name] = False
            except Exception:
                results[name] = False
            failed = failed or not results[name]
        return ReadinessResponse(
            status='ready' if not failed else 'degraded', checks=results
        )

    return router
