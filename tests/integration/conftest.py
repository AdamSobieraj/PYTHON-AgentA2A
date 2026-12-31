"""The everyday integration tier: the real composition, no network.

CLAUDE.md splits ``tests/integration/`` in two. This directory's default tier is
the mocked one — the real composition root, the real routers, the real exception
handlers, with outbound HTTP refused unless a test mocks it. Tests that need a
*genuine* dependency (the Postgres query planner, migration semantics) are the
Docker tier, marked ``docker`` and gated on ``AGENT_A2A_DOCKER_TESTS=1``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator

import httpx
import pytest
import respx
from fastapi import FastAPI

from agent_a2a.adapters.db.metrics_memory import InMemoryMetricsRepository
from agent_a2a.adapters.ratelimit.memory import InMemoryRateLimiter
from agent_a2a.app.factory import create_app
from agent_a2a.app.health import BuildInfo
from agent_a2a.bootstrap import CONFIG_DIR, Dependencies
from agent_a2a.config import ChatSettings, RateLimitSettings, Settings
from agent_a2a.config_loader import ConfigLoader
from agent_a2a.features.metrics import MetricsService
from tests.fakes import FixedClock, NoopTracer


def build_settings(**overrides: object) -> Settings:
    """Settings for a test process: no secrets, no live endpoints."""
    return Settings(
        chat=ChatSettings(base_url='http://llm.test:1234/v1', model='test-model'),
        **overrides,  # type: ignore[arg-type]  # kwargs are settings sections by name
    )


@pytest.fixture
def settings() -> Settings:
    return build_settings()


@pytest.fixture
def dependencies(
    settings: Settings,
) -> Iterator[Dependencies]:
    """A container built the way ``main.serve`` builds it, with fakes on the ports."""
    loader = ConfigLoader(
        config_dir=CONFIG_DIR, profile='test', env={}, runtime_config_path=None
    )
    loader.load()

    clock = FixedClock()
    deps = Dependencies(
        settings=settings,
        config=loader,
        # The repository reads its "now" from the clock, so a fixture timestamp
        # and a ``hours`` window are compared against the same instant.
        metrics_repository=InMemoryMetricsRepository(clock=clock),
        clock=clock,
        rate_limiter=InMemoryRateLimiter(FixedClock()),
        tracer=NoopTracer(),
        build=BuildInfo(version='0.0.0+test', environment='test'),
        readiness_checks={},
        agent=None,
    )
    yield deps
    deps.metrics_repository.close()


@pytest.fixture
def app(dependencies: Dependencies) -> FastAPI:
    return create_app(dependencies)


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    """HTTP client bound to the ASGI app — no socket, no server process."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url='http://test') as bound:
        yield bound


@pytest.fixture
def outbound() -> Iterator[respx.MockRouter]:
    """Refuse every unmocked outbound call.

    CLAUDE.md: *"an unmocked outbound call fails the test."* respx raises on an
    unmatched request, which is exactly that guarantee.
    """
    with respx.mock(assert_all_called=False) as router:
        yield router


@pytest.fixture
def service(dependencies: Dependencies) -> MetricsService:
    """The same service instance the mounted router calls."""
    return dependencies.metrics_service


@pytest.fixture
def rate_limited_dependencies(settings: Settings) -> Iterator[Dependencies]:
    """A container with the request budget switched on (default settings: off)."""
    loader = ConfigLoader(
        config_dir=CONFIG_DIR, profile='test', env={}, runtime_config_path=None
    )
    loader.load()
    limited = settings.model_copy(
        update={
            'rate_limit': RateLimitSettings(enabled=True, limit=2, window_seconds=60)
        }
    )
    yield Dependencies(
        settings=limited,
        config=loader,
        metrics_repository=InMemoryMetricsRepository(),
        clock=FixedClock(),
        rate_limiter=InMemoryRateLimiter(FixedClock()),
        tracer=NoopTracer(),
        build=BuildInfo(version='0.0.0+test', environment='test'),
        readiness_checks={},
        agent=None,
    )
