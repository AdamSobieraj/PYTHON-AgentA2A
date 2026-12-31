"""Composition root — the only place concrete implementations are chosen.

    config -> concrete adapters -> service instances -> FastAPI app factory

Nothing outside this module may import an adapter's concrete class. Swapping an
implementation (different DB, cache vendor, auth provider) means editing here
plus a config value, and nothing in ``features/`` or ``app/``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from agent_a2a.adapters.http import HttpxTransport
from agent_a2a.app.health import BuildInfo, ReadinessCheck
from agent_a2a.config import Settings, get_settings
from agent_a2a.config_loader import ConfigLoader
from agent_a2a.domain.errors import ConfigurationError
from agent_a2a.features.agent import AnalysisAgent
from agent_a2a.features.metrics import MetricsService, RagMetricsRecorder
from agent_a2a.i18n import translator_for
from agent_a2a.ports.clock import Clock
from agent_a2a.ports.mcp import McpConnectionParamsProvider
from agent_a2a.ports.metrics import MetricsRepository
from agent_a2a.ports.ratelimit import RateLimiter
from agent_a2a.ports.tracing import Tracer

# Vendor compatibility shims monkey-patch third-party internals. They have to be
# in place before any vendor SDK loads a model that the patch rewrites, so the
# composition root — not the feature that happens to trigger the vendor import —
# is where they are applied. Importing the module is the whole effect.
from agent_a2a.shared.patches import a2a_sdk as _patch_a2a_sdk  # noqa: F401
from agent_a2a.shared.patches import pydantic as _patch_pydantic  # noqa: F401
from agent_a2a.shared.paths import find_project_root

#: Repository root — found by marker, not by counting parent levels, so the
#: value is right in an editable checkout and in a non-editable install alike.
PROJECT_ROOT = find_project_root(Path(__file__))
CONFIG_DIR = PROJECT_ROOT / 'config'


def _no_protocol_routes() -> Sequence[Any]:
    """Default route provider: the A2A transports were not requested."""
    return []


@dataclass
class Dependencies:
    """The resolved container handed to the app factory."""

    settings: Settings
    config: ConfigLoader
    metrics_repository: MetricsRepository
    clock: Clock
    rate_limiter: RateLimiter
    tracer: Tracer
    build: BuildInfo
    readiness_checks: dict[str, ReadinessCheck]
    agent: AnalysisAgent | None = None
    #: Route-table provider chosen by the composition root (empty by default).
    a2a_routes: Callable[[], Sequence[Any]] = field(
        default_factory=lambda: _no_protocol_routes
    )
    _extra_shutdown: list[Callable[[], None]] = field(default_factory=list)

    @property
    def metrics_service(self) -> MetricsService:
        return MetricsService(
            self.metrics_repository,
            max_limit=self.config.as_int('pagination.max_limit', 1000),
            translator=translator_for(self.settings.locale.default),
        )

    @property
    def metrics_recorder(self) -> RagMetricsRecorder:
        """Best-effort RAG observability recorder, wired to the resolved repository."""
        return RagMetricsRecorder(
            self.metrics_service,
            clock=self.clock,
            input_price_per_mtoken=self.settings.cost.input_per_mtoken,
            output_price_per_mtoken=self.settings.cost.output_per_mtoken,
        )

    async def startup(self) -> None:
        """Start adapter resources (connection pools, agent prompt refresh loop)."""
        if self.agent is not None:
            await self.agent.start_auto_refresh()
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        """Make the store's schema exist before the first request is served.

        Which implementation decides *how* (a no-op for the in-memory fake, a
        file touch for JSONL, ``alembic upgrade head`` for Postgres); the
        composition root only decides *whether* — ``metrics.auto_migrate``.
        """
        if self.settings.metrics.auto_migrate:
            self.metrics_repository.initialize_schema()

    async def shutdown(self) -> None:
        """Stop adapter resources. Idempotent.

        ``AnalysisAgent.close`` is the agent's full teardown: it stops the
        refresh loop, closes the MCP toolsets (their transports are open
        connections), flushes tracing and closes the HTTP clients. Stopping only
        the refresh loop would leak all of it for the life of the process.
        """
        if self.agent is not None:
            await self.agent.close()
        for close in self._extra_shutdown:
            close()
        self._extra_shutdown.clear()
        self.metrics_repository.close()


def build_metrics_repository(
    settings: Settings, clock: Clock | None = None
) -> MetricsRepository:
    """Choose the metrics storage adapter from configuration."""
    from agent_a2a.adapters.storage.metrics_file import FileMetricsRepository

    storage = settings.metrics.storage_type
    if storage == 'file':
        raw_path = settings.metrics.file_path
        resolved: Path | str = raw_path
        if not Path(raw_path).is_absolute():
            resolved = PROJECT_ROOT / raw_path
        return FileMetricsRepository(resolved, clock=clock)
    if storage == 'postgres':
        from agent_a2a.adapters.db.alembic_migrator import AlembicSchemaMigrator
        from agent_a2a.adapters.db.metrics_postgres import PostgresMetricsRepository

        return PostgresMetricsRepository(
            settings.metrics.db,
            # The adapter holds no DDL; the migration runner is injected, so the
            # choice of how schema gets applied stays in the composition root.
            schema_migrator=AlembicSchemaMigrator(),
        )
    raise ConfigurationError(
        translator_for(settings.locale.default)(
            'error.unknown_storage_backend', backend=storage
        )
    )


def build_rate_limiter(settings: Settings, clock: Clock) -> RateLimiter:
    """Choose the rate-limiting adapter.

    ``in-memory`` is correct for one process; a fleet sets the shared backend
    here and nothing above this module changes.
    """
    from agent_a2a.adapters.ratelimit.memory import InMemoryRateLimiter

    del settings  # the backend choice is not configuration-dependent yet
    return InMemoryRateLimiter(clock)


def build_clock() -> Clock:
    from agent_a2a.adapters.clock.system import SystemClock

    return SystemClock()


def build_mcp_connection_params() -> McpConnectionParamsProvider:
    """Choose the adapter that turns a neutral MCP config into vendor params."""
    from agent_a2a.adapters.mcp.connection import GoogleAdkConnectionParams

    return GoogleAdkConnectionParams()


def build_tracer(settings: Settings) -> Tracer:
    """Choose the tracing adapter. Disabled tracing yields a no-op tracer."""
    from agent_a2a.adapters.analytics.noop import NoopTracer

    if not settings.langfuse.enabled:
        return NoopTracer()
    from agent_a2a.adapters.analytics.langfuse_tracer import LangfuseTracer

    return LangfuseTracer(
        public_key=settings.langfuse.public_key.get_secret_value()
        if settings.langfuse.public_key
        else '',
        secret_key=settings.langfuse.secret_key.get_secret_value()
        if settings.langfuse.secret_key
        else '',
        host=settings.langfuse.base_url,
    )


def load_config(
    profile: str | None = None, env: Mapping[str, str] | None = None
) -> ConfigLoader:
    """Load the profiled, non-secret configuration.

    ``env`` is the environment mapping owned by ``config.py``; the loader never
    reads ``os.environ`` itself.
    """
    settings = get_settings()
    resolved = profile or settings.app_profile
    loader = ConfigLoader(
        config_dir=CONFIG_DIR,
        profile=resolved,
        env=env if env is not None else settings.env_snapshot(),
    )
    loader.load()
    return loader


def create_dependencies(
    *,
    settings: Settings | None = None,
    overrides: dict[str, Any] | None = None,
) -> Dependencies:
    """Resolve every port to a concrete adapter. Tests pass ``overrides`` here."""
    from agent_a2a.adapters.checkpoint.bounded import BoundedMemoryCheckpointer

    resolved_settings = settings or get_settings()
    config = load_config(resolved_settings.app_profile)
    clock = build_clock()
    repository = build_metrics_repository(resolved_settings, clock)

    def _metrics_recorder() -> RagMetricsRecorder:
        return RagMetricsRecorder(
            MetricsService(
                repository,
                max_limit=config.as_int('pagination.max_limit', 1000),
                translator=translator_for(resolved_settings.locale.default),
            ),
            clock=clock,
            input_price_per_mtoken=resolved_settings.cost.input_per_mtoken,
            output_price_per_mtoken=resolved_settings.cost.output_per_mtoken,
        )

    dependencies = Dependencies(
        settings=resolved_settings,
        config=config,
        metrics_repository=repository,
        clock=clock,
        rate_limiter=build_rate_limiter(resolved_settings, clock),
        tracer=build_tracer(resolved_settings),
        build=BuildInfo(
            version=_app_version(),
            commit=resolved_settings.git_sha,
            environment=resolved_settings.app_env,
        ),
        readiness_checks={
            'metrics': _store_ready(repository),
        },
        agent=AnalysisAgent(
            resolved_settings,
            build_mcp_connection_params(),
            recorder=_metrics_recorder(),
            checkpointer=BoundedMemoryCheckpointer(
                max_threads=resolved_settings.agent_checkpoint_max_threads
            ),
            clock=clock,
            http_transport=HttpxTransport(verify=resolved_settings.tls.verify),
        ),
    )

    if overrides:
        _apply_overrides(dependencies, overrides)

    return dependencies


def _apply_overrides(dependencies: Dependencies, overrides: Mapping[str, Any]) -> None:
    """Bind test doubles onto a container, rejecting names that do not exist.

    ``setattr`` on an unknown name would be silently swallowed — a test that
    meant to replace ``rate_limiter`` and typed ``rate_limit`` would pass while
    exercising the real adapter.
    """
    known = {field_item.name for field_item in fields(Dependencies)}
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise ConfigurationError(
            f'Unknown dependency override(s): {", ".join(unknown)}. '
            f'Overridable slots are: {", ".join(sorted(known))}.'
        )
    for name, value in overrides.items():
        setattr(dependencies, name, value)


def _store_ready(repository: MetricsRepository) -> ReadinessCheck:
    """A readiness probe that actually asks the store.

    ``test_connection`` is blocking by nature, so it runs off the event loop
    rather than stalling every other request while Postgres answers.
    """

    async def check() -> bool:
        loop = asyncio.get_running_loop()
        try:
            return await loop.run_in_executor(None, repository.test_connection)
        except Exception:  # a store that raises is a store that is not ready
            return False

    return check


def _app_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version('python-agent-a2a')
    except PackageNotFoundError:  # running from source without an install
        return '0.0.0+dev'


__all__ = [
    'Dependencies',
    'build_clock',
    'build_mcp_connection_params',
    'build_metrics_repository',
    'build_rate_limiter',
    'build_tracer',
    'create_dependencies',
    'load_config',
]
