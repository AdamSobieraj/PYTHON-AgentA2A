"""Unit tests for the composition root (``bootstrap.py``).

The composition root is the one module allowed to name a concrete adapter, so
what it is worth testing is exactly that decision: the backend named in
configuration is the one that comes back, an unnameable backend fails at startup
rather than at the first request, and the container it hands out starts and stops
cleanly. These tests deliberately assert on *selection*, not on adapter
behaviour — the behaviour belongs to ``tests/contracts/``.
"""

from __future__ import annotations

import os
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import psycopg2
from pydantic import SecretStr

from agent_a2a.adapters.analytics.noop import NoopTracer
from agent_a2a.adapters.clock.system import SystemClock
from agent_a2a.adapters.mcp.connection import GoogleAdkConnectionParams
from agent_a2a.adapters.ratelimit.memory import InMemoryRateLimiter
from agent_a2a.adapters.storage.metrics_file import FileMetricsRepository
from agent_a2a.bootstrap import (
    PROJECT_ROOT,
    Dependencies,
    _apply_overrides,
    _store_ready,
    build_clock,
    build_mcp_connection_params,
    build_metrics_repository,
    build_rate_limiter,
    build_tracer,
    create_dependencies,
    load_config,
)
from agent_a2a.config import ChatSettings, Settings, get_settings
from agent_a2a.domain.errors import ConfigurationError, TransientError
from tests.fakes import FixedClock, InMemoryMetricsRepository

#: Environment variables ``Settings`` reads; they are cleared between tests so a
#: developer's ``.env`` or shell cannot change what these tests assert.
PROJECT_ENV_PREFIXES = ('CHAT_', 'A2A_', 'METRICS', 'LANGFUSE_', 'COST_')

BASE_ENV = {'CHAT_BASE_URL': 'http://llm.example/v1', 'CHAT_MODEL': 'test-model'}


@contextmanager
def project_env(**values: str) -> Iterator[None]:
    """Run a block with only the given project variables in the environment."""
    clean = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(PROJECT_ENV_PREFIXES)
    }
    clean.update(BASE_ENV)
    clean.update(values)
    with patch.dict(os.environ, clean, clear=True):
        get_settings.cache_clear()
        try:
            yield
        finally:
            get_settings.cache_clear()


def settings_with(**overrides: Any) -> Settings:
    """A settings object for a unit test: no I/O, no ambient environment."""
    return Settings(
        chat=ChatSettings(base_url='http://llm.example/v1', model='test-model'),
        **overrides,
    )


def recorded_paths(settings: Settings) -> list[str | Path]:
    """The path the composition root hands to the file adapter.

    The adapter's constructor is stubbed out here: this test is about *which*
    path the composition root resolves, not about the adapter reading it back.
    """
    seen: list[str | Path] = []

    def _stub(self: FileMetricsRepository, path: str | Path, **kwargs: Any) -> None:
        del self, kwargs
        seen.append(path)

    with patch.object(FileMetricsRepository, '__init__', _stub):
        build_metrics_repository(settings, clock=FixedClock())

    return seen


class AdapterSelectionTests(unittest.TestCase):
    """Which concrete implementation configuration asks for is the one we get."""

    def test_file_storage_yields_the_file_adapter(self) -> None:
        with project_env(METRICS_STORAGE_TYPE='file'):
            settings = get_settings()
            repository = build_metrics_repository(settings)

        self.assertIsInstance(repository, FileMetricsRepository)

    def test_relative_file_path_is_resolved_against_the_project_root(self) -> None:
        settings = settings_with()
        settings.metrics.file_path = 'rag_metrics.jsonl'

        self.assertEqual(recorded_paths(settings), [PROJECT_ROOT / 'rag_metrics.jsonl'])

    def test_absolute_file_path_is_left_alone(self) -> None:
        settings = settings_with()
        settings.metrics.file_path = '/tmp/somewhere-else.jsonl'

        self.assertEqual(recorded_paths(settings), ['/tmp/somewhere-else.jsonl'])

    def test_postgres_storage_yields_the_postgres_adapter(self) -> None:
        settings = settings_with()
        settings.metrics.storage_type = 'postgres'

        with patch(
            'agent_a2a.adapters.db.metrics_postgres.pool.SimpleConnectionPool'
        ) as pool:
            repository = build_metrics_repository(settings)

        self.assertEqual(repository.__class__.__name__, 'PostgresMetricsRepository')
        pool.assert_called_once()

    def test_a_vendor_connection_failure_arrives_as_a_domain_error(self) -> None:
        settings = settings_with()
        settings.metrics.storage_type = 'postgres'

        with (
            patch(
                'agent_a2a.adapters.db.metrics_postgres.pool.SimpleConnectionPool',
                side_effect=psycopg2.OperationalError('no route to host'),
            ),
            self.assertRaises(TransientError),
        ):
            build_metrics_repository(settings)

    def test_an_unnameable_backend_fails_at_startup(self) -> None:
        settings = settings_with()
        # The env validator already refuses an unknown backend; this pins the
        # composition root's own guard, which is what stops a settings object
        # built in-process (or a future backend string) from reaching a request.
        settings.metrics.storage_type = 'mongodb'

        with self.assertRaises(ConfigurationError) as ctx:
            build_metrics_repository(settings)

        self.assertIn('mongodb', str(ctx.exception))

    def test_the_clock_is_a_real_one(self) -> None:
        self.assertIsInstance(build_clock(), SystemClock)

    def test_the_rate_limiter_is_budgeted_by_the_clock_it_was_given(self) -> None:
        clock = FixedClock()
        limiter = build_rate_limiter(settings_with(), clock)

        self.assertIsInstance(limiter, InMemoryRateLimiter)
        self.assertTrue(limiter.hit('client', limit=1, window_seconds=60).allowed)
        self.assertFalse(limiter.hit('client', limit=1, window_seconds=60).allowed)

    def test_tracing_off_yields_a_no_op_tracer(self) -> None:
        settings = settings_with()
        settings.langfuse.enabled = False

        self.assertIsInstance(build_tracer(settings), NoopTracer)

    def test_tracing_on_yields_the_vendor_tracer_without_calling_out(self) -> None:
        settings = settings_with()
        settings.langfuse.enabled = True
        settings.langfuse.public_key = SecretStr('pk-test')
        settings.langfuse.secret_key = SecretStr('sk-test')

        tracer = build_tracer(settings)

        self.assertEqual(tracer.__class__.__name__, 'LangfuseTracer')

    def test_the_mcp_params_provider_is_the_vendor_one(self) -> None:
        self.assertIsInstance(build_mcp_connection_params(), GoogleAdkConnectionParams)


class ConfigLoadingTests(unittest.TestCase):
    """``load_config`` is the wiring: the loader rules are covered elsewhere."""

    def test_the_settings_profile_selects_the_profile_file(self) -> None:
        with project_env(APP_PROFILE='no-such-profile'):
            loader = load_config()

        # A profile that does not exist degrades to the base one — visibly.
        self.assertIn('no-such-profile', ' '.join(loader.warnings))

    def test_the_default_profile_holds_every_key(self) -> None:
        with project_env():
            loader = load_config('default', env={})

        self.assertEqual(loader.as_int('pagination.max_limit', 0), 1000)
        self.assertEqual(loader.warnings, [])

    def test_an_explicit_profile_overrides_the_settings_profile(self) -> None:
        with project_env(APP_PROFILE='no-such-profile'):
            loader = load_config('e2e', env={})

        self.assertEqual(loader.warnings, [])


def hand_built_container() -> Dependencies:
    """A container built the way the composition root would build one."""
    with project_env():
        return Dependencies(
            settings=settings_with(),
            config=load_config('default', env={}),
            metrics_repository=InMemoryMetricsRepository(),
            clock=FixedClock(),
            rate_limiter=InMemoryRateLimiter(FixedClock()),
            tracer=NoopTracer(),
            build=MagicMock(),
            readiness_checks={},
        )


class OverrideTests(unittest.TestCase):
    """``overrides`` is the documented way for tests to replace a port."""

    def test_an_unknown_override_name_is_rejected(self) -> None:
        with self.assertRaises(ConfigurationError) as ctx:
            _apply_overrides(hand_built_container(), {'rate_limit': object()})

        self.assertIn('rate_limit', str(ctx.exception))

    def test_a_known_override_replaces_the_slot(self) -> None:
        container = hand_built_container()
        replacement = InMemoryRateLimiter(FixedClock())

        _apply_overrides(container, {'rate_limiter': replacement})

        self.assertIs(container.rate_limiter, replacement)


class VendorShimTests(unittest.TestCase):
    """The composition root applies the vendor shims, not whichever feature trips.

    A shim that is never imported is a shim that silently does not exist, so the
    composition root importing it is the behaviour under test.
    """

    def test_importing_the_composition_root_patches_the_a2a_sdk(self) -> None:
        from a2a.utils import proto_utils

        from agent_a2a.shared.patches import a2a_sdk

        self.assertTrue(getattr(proto_utils, '_PY314_FIELD_DESCRIPTOR_PATCHED', False))
        self.assertIs(
            proto_utils._check_required_field_violation,
            a2a_sdk._check_required_field_violation,
        )


class ReadinessTests(unittest.IsolatedAsyncioTestCase):
    """A probe that raises is a probe that answers ``False``, never a 500."""

    async def test_a_healthy_store_is_ready(self) -> None:
        check = _store_ready(InMemoryMetricsRepository())

        self.assertTrue(await check())

    async def test_a_store_that_raises_is_not_ready(self) -> None:
        repository = MagicMock()
        repository.test_connection.side_effect = TransientError('down')
        check = _store_ready(repository)

        self.assertFalse(await check())


class ContainerTests(unittest.IsolatedAsyncioTestCase):
    """The container the app factory receives is coherent and stops cleanly."""

    async def test_every_port_is_resolved(self) -> None:
        with project_env(METRICS_STORAGE_TYPE='file'):
            container = create_dependencies()

        self.assertIsInstance(container.metrics_repository, FileMetricsRepository)
        self.assertIsInstance(container.rate_limiter, InMemoryRateLimiter)
        self.assertIsNotNone(container.agent)
        self.assertIn('metrics', container.readiness_checks)
        self.assertTrue(await container.readiness_checks['metrics']())

    async def test_startup_and_shutdown_are_idempotent(self) -> None:
        with project_env(METRICS_STORAGE_TYPE='file'):
            container = create_dependencies()

        await container.startup()
        await container.startup()
        await container.shutdown()
        await container.shutdown()

    def test_an_override_reaches_the_container(self) -> None:
        repository = InMemoryMetricsRepository()

        with project_env(METRICS_STORAGE_TYPE='file'):
            container = create_dependencies(
                overrides={'metrics_repository': repository}
            )

        self.assertIs(container.metrics_repository, repository)

    def test_create_dependencies_refuses_an_unknown_override(self) -> None:
        # The environment has to be in place for the container to build at all,
        # and the rejection of the misspelled slot is what the test is about.
        # The environment has to be in place for the container to build at all;
        # the rejection of the misspelled slot is what is asserted.
        with (
            project_env(METRICS_STORAGE_TYPE='file'),
            self.assertRaises(ConfigurationError),
        ):
            create_dependencies(overrides={'clock_': FixedClock()})


if __name__ == '__main__':
    unittest.main(verbosity=2)
