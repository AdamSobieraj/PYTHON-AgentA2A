"""Which implementations of each port the contract tier runs against.

CLAUDE.md: *a shared contract-test suite parameterized over all implementations
(fake + real)*. The implementations are declared once here, so adding one is a
one-line change that every contract module in this directory immediately
exercises — a new adapter cannot be added to ``adapters/`` without being held to
the same expectations as the fake.

The Postgres implementation needs a real server, so it joins the list only when
the Docker tier is switched on (``AGENT_A2A_DOCKER_TESTS=1``, which
``make test-integration`` sets). Without it the tier stays fast and needs no
daemon, which is the everyday case.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import pytest

from agent_a2a.adapters.analytics.noop import NoopTracer
from agent_a2a.adapters.clock.system import SystemClock
from agent_a2a.adapters.db.metrics_memory import InMemoryMetricsRepository
from agent_a2a.adapters.mcp.connection import GoogleAdkConnectionParams
from agent_a2a.adapters.ratelimit.memory import InMemoryRateLimiter
from agent_a2a.adapters.storage.metrics_file import FileMetricsRepository
from agent_a2a.ports.clock import Clock
from agent_a2a.ports.mcp import McpConnectionParamsProvider
from agent_a2a.ports.metrics import MetricsRepository
from agent_a2a.ports.ratelimit import RateLimiter
from agent_a2a.ports.tracing import Tracer
from tests.containers import POSTGRES_IMAGE
from tests.fakes import CountingRateLimiter, FixedClock, RecordingTracer


def _docker_tier_enabled() -> bool:
    return os.environ.get('AGENT_A2A_DOCKER_TESTS') == '1'


DOCKER_TIER_ENABLED = _docker_tier_enabled()

#: Implementations that need no server. Sorted keys keep test ids stable.
LOCAL_IMPLEMENTATIONS: dict[str, Callable[..., MetricsRepository]] = {
    'memory': InMemoryMetricsRepository,
    'file': FileMetricsRepository,
}

#: Implementation names this tier runs against, in a fixed order.
IMPLEMENTATIONS: list[str] = (
    [*sorted(LOCAL_IMPLEMENTATIONS), 'postgres']
    if DOCKER_TIER_ENABLED
    else sorted(LOCAL_IMPLEMENTATIONS)
)


def _clocks() -> dict[str, Callable[[], Clock]]:
    """Every :class:`~agent_a2a.ports.clock.Clock` this tier holds to a suite."""
    return {'fixed': FixedClock, 'system': SystemClock}


def _rate_limiters() -> dict[str, Callable[[FixedClock], RateLimiter]]:
    """Every :class:`~agent_a2a.ports.ratelimit.RateLimiter` implementation.

    Each factory is handed the one fixed clock the suite runs on, so a test that
    advances the clock closes the window for whichever implementation it is
    looking at. A shared (Redis) adapter joins here by adding one line, and every
    suite in this directory that takes ``rate_limiter`` then runs against it too.
    """
    return {
        'counting': lambda clock: CountingRateLimiter(InMemoryRateLimiter(clock)),
        'in-memory': InMemoryRateLimiter,
    }


def _tracers() -> dict[str, Callable[[], Tracer]]:
    """Every :class:`~agent_a2a.ports.tracing.Tracer` implementation.

    ``langfuse`` is the vendor backend; it is exercised only under the ``live``
    marker, because it makes real third-party calls.
    """
    return {'noop': NoopTracer, 'recording': RecordingTracer}


def _mcp_params() -> dict[str, Callable[[], McpConnectionParamsProvider]]:
    """Every :class:`~agent_a2a.ports.mcp.McpConnectionParamsProvider`.

    Only the vendor adapter is listed. A test double that hands back an opaque
    object without validating the config would pass these expectations only by
    accident, and holding it to them would hide that it does no validation.
    """
    return {'google-adk': GoogleAdkConnectionParams}


CLOCK_NAMES: list[str] = sorted(_clocks())
RATE_LIMITER_NAMES: list[str] = sorted(_rate_limiters())
TRACER_NAMES: list[str] = sorted(_tracers())
MCP_CONNECTION_PARAM_NAMES: list[str] = sorted(_mcp_params())


def _parametrized(
    request: pytest.FixtureRequest, registry: dict[str, Callable[[], Any]]
) -> Any:
    """One instance of every implementation in ``registry``."""
    return registry[str(request.param)]()


@pytest.fixture(params=CLOCK_NAMES)
def clock(request: pytest.FixtureRequest) -> Clock:
    """One instance of every :class:`Clock` implementation."""
    return cast('Clock', _parametrized(request, _clocks()))


@pytest.fixture
def fixed_clock() -> FixedClock:
    """The one clock the suites that measure time are built around."""
    return FixedClock()


@pytest.fixture(params=RATE_LIMITER_NAMES)
def rate_limiter(
    request: pytest.FixtureRequest, fixed_clock: FixedClock
) -> RateLimiter:
    """One instance of every :class:`RateLimiter` implementation."""
    return _rate_limiters()[str(request.param)](fixed_clock)


@pytest.fixture(params=TRACER_NAMES)
def tracer(request: pytest.FixtureRequest) -> Tracer:
    """One instance of every :class:`Tracer` implementation."""
    return cast('Tracer', _parametrized(request, _tracers()))


@pytest.fixture(params=MCP_CONNECTION_PARAM_NAMES)
def mcp_connection_params(
    request: pytest.FixtureRequest,
) -> McpConnectionParamsProvider:
    """One instance of every :class:`McpConnectionParamsProvider`."""
    return cast('McpConnectionParamsProvider', _parametrized(request, _mcp_params()))


@pytest.fixture
def postgres_settings() -> Iterator[Any]:
    """Connection settings for a real Postgres, started once per session.

    Skipped (not failed) when the Docker tier is off, so the same suite file is
    usable in both tiers.
    """
    if not DOCKER_TIER_ENABLED:
        pytest.skip('the Docker tier is off (set AGENT_A2A_DOCKER_TESTS=1)')
    from testcontainers.postgres import PostgresContainer

    from agent_a2a.config import MetricsDbSettings

    with PostgresContainer(POSTGRES_IMAGE) as container:
        yield MetricsDbSettings(
            host=container.get_container_host_ip(),
            port=int(container.get_exposed_port(5432)),
            name=container.dbname,
            user=container.username,
            password=container.password,
        )


@pytest.fixture(params=IMPLEMENTATIONS)
def repository(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Any]:
    """One instance of every implementation, schema initialised."""
    name = str(request.param)
    instance = (
        _local_repository(name, tmp_path)
        if name in LOCAL_IMPLEMENTATIONS
        else _postgres_repository(postgres_settings)
    )
    instance.initialize_schema()
    yield instance
    instance.close()


def _local_repository(name: str, tmp_path: Path) -> Any:
    """A server-free implementation, sharing one clock with the suite.

    Every implementation is built with the same :class:`FixedClock`, so a test
    that asserts on the ``hours`` window means the same thing whichever store it
    runs against.
    """
    clock = FixedClock()
    if name == 'file':
        return FileMetricsRepository(tmp_path / 'metrics.jsonl', clock=clock)
    return InMemoryMetricsRepository(clock=clock)


def _postgres_repository(settings: Any) -> Any:
    from agent_a2a.adapters.db.alembic_migrator import AlembicSchemaMigrator
    from agent_a2a.adapters.db.metrics_postgres import PostgresMetricsRepository

    # The migrator is wired here for the same reason bootstrap wires it: without
    # it ``initialize_schema()`` raises, and the tier would be testing a
    # repository that was never given a schema.
    return PostgresMetricsRepository(
        settings,
        schema_migrator=AlembicSchemaMigrator(),
        clock=FixedClock(),
    )
