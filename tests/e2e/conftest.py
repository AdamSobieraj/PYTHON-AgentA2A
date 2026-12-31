"""The e2e tier: HTTP-level journeys against a running service.

CLAUDE.md places this tier against "the built app in Docker". Two ways to run
one set of tests:

* ``E2E_BASE_URL`` set — every request goes to that URL, i.e. the image CI
  built and started with the ``e2e`` profile. This is the ``e2e.yml`` shape.
* unset — the same journeys run in-process against the ASGI app, so the tier
  works on a laptop with no Docker daemon.

The journey assertions are identical either way; only the transport differs.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator

import httpx
import pytest

from agent_a2a.adapters.db.metrics_memory import InMemoryMetricsRepository
from agent_a2a.adapters.ratelimit.memory import InMemoryRateLimiter
from agent_a2a.app.factory import create_app
from agent_a2a.app.health import BuildInfo
from agent_a2a.bootstrap import CONFIG_DIR, Dependencies
from agent_a2a.config import RateLimitSettings
from agent_a2a.config_loader import ConfigLoader
from tests.fakes import FixedClock, NoopTracer
from tests.integration.conftest import build_settings


def _in_process_client() -> httpx.AsyncClient:
    """The real composition, wired the way ``main.serve`` wires it."""
    loader = ConfigLoader(
        config_dir=CONFIG_DIR, profile='test', env={}, runtime_config_path=None
    )
    loader.load()
    clock = FixedClock()
    dependencies = Dependencies(
        settings=build_settings(
            rate_limit=RateLimitSettings(enabled=True, limit=3, window_seconds=60),
        ),
        config=loader,
        metrics_repository=InMemoryMetricsRepository(clock=clock),
        clock=clock,
        rate_limiter=InMemoryRateLimiter(clock),
        tracer=NoopTracer(),
        build=BuildInfo(version='0.0.0+e2e', environment='e2e'),
        readiness_checks={},
        agent=None,
    )
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(dependencies)),
        base_url='http://e2e.test',
    )


@pytest.fixture
def deployed() -> bool:
    """Whether the journey is running against a *deployed* service.

    Only a deployed service has an unknown rate-limit budget, and only there can
    a test not promise that a rejection ever arrives. In-process the budget is
    pinned by this module, so the e2e tier can assert the exact behaviour.
    """
    return bool(os.environ.get('E2E_BASE_URL'))


@pytest.fixture
async def live() -> AsyncIterator[httpx.AsyncClient]:
    """A client bound to the service under test."""
    url = os.environ.get('E2E_BASE_URL') or None
    if url:
        async with httpx.AsyncClient(base_url=url, timeout=10.0) as deployed:
            yield deployed
    else:
        async with _in_process_client() as local:
            yield local
