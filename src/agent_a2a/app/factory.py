"""FastAPI application factory.

Thin delivery layer: mounts feature routers, middleware and exception handlers.
No business logic lives here — it mounts what ``bootstrap`` built.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agent_a2a.app.exception_handlers import register_exception_handlers
from agent_a2a.app.health import create_health_router
from agent_a2a.app.middleware import (
    CorrelationMiddleware,
    LocaleMiddleware,
    RateLimitMiddleware,
    RateLimitPolicy,
)
from agent_a2a.bootstrap import Dependencies
from agent_a2a.features.metrics import create_metrics_router


@asynccontextmanager
async def _lifespan(dependencies: Dependencies) -> AsyncIterator[None]:
    """Start and stop adapter resources owned by the composition root."""
    await dependencies.startup()
    try:
        yield
    finally:
        await dependencies.shutdown()


def create_app(dependencies: Dependencies) -> FastAPI:
    """Build the application from an already-resolved dependency container."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        async with _lifespan(dependencies):
            yield

    app = FastAPI(
        title=dependencies.settings.server.agent_name,
        description=(
            'A2A server exposing JSON-RPC, HTTP+JSON REST, and gRPC transports.'
        ),
        version=dependencies.build.version,
        lifespan=lifespan,
    )

    # Order matters: the outermost middleware added runs last on the way in.
    # Correlation first (innermost of the three) so every rejection it produces
    # still carries a request id.
    app.add_middleware(LocaleMiddleware)
    app.add_middleware(CorrelationMiddleware)
    app.add_middleware(
        RateLimitMiddleware,
        limiter=dependencies.rate_limiter,
        policy=RateLimitPolicy(
            limit=dependencies.settings.rate_limit.limit,
            window_seconds=dependencies.settings.rate_limit.window_seconds,
        ),
        enabled=dependencies.settings.rate_limit.enabled,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=dependencies.settings.cors.allowed_origins,
        allow_methods=dependencies.settings.cors.allowed_methods,
        allow_headers=dependencies.settings.cors.allowed_headers,
        # Never ``*`` together with credentials (CLAUDE.md): the browser gets a
        # credentialed response only for an origin this service named.
        allow_credentials=bool(dependencies.settings.cors.allowed_origins),
    )
    register_exception_handlers(app)

    # Operational endpoints (liveness / readiness) report the build identity.
    app.include_router(
        create_health_router(
            dependencies.build,
            dependencies.readiness_checks,
        ),
    )

    # Feature slices, mounted through their public surface.
    app.include_router(
        create_metrics_router(dependencies.metrics_service),
    )

    # The A2A protocol transport is chosen in the composition root; the factory
    # only mounts whatever route table it was handed (empty by default).
    app.routes.extend(dependencies.a2a_routes())

    # Convenience: expose the dependency container for tests via dependency_overrides.
    app.state.dependencies = dependencies

    return app


def get_dependencies(request: object) -> Dependencies:  # pragma: no cover - helper
    """Retrieve the container from a request (used by custom routes)."""
    state: Any = getattr(request, 'state', None)
    dependencies: Dependencies = state.dependencies
    return dependencies


_ = Depends  # re-exported for routers that bind providers from the container
