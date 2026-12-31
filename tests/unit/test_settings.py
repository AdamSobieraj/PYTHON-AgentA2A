"""Unit tests for validated environment configuration (``config.py``).

``config.py`` is the only place that reads ``os.environ``, so its validation
rules are the boundary every other layer trusts: misconfiguration has to fail
fast and readably, never degrade silently.
"""

import os
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import patch

from agent_a2a.config import (
    ChatSettings,
    LangfuseSettings,
    McpSettings,
    MetricsDbSettings,
    MetricsSettings,
    ServerSettings,
    Settings,
    get_settings,
)
from agent_a2a.domain.errors import ConfigurationError

PROJECT_ENV_PREFIXES = ('CHAT_', 'A2A_', 'METRICS', 'LANGFUSE_', 'COST_')


@contextmanager
def project_env(**values: str) -> Iterator[None]:
    """Run a block with only the given project variables in the environment."""
    clean = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(PROJECT_ENV_PREFIXES)
    }
    clean.update(values)
    with patch.dict(os.environ, clean, clear=True):
        yield


class ChatSettingsTests(unittest.TestCase):
    def test_endpoint_and_model_are_required(self) -> None:
        with self.assertRaises(ConfigurationError):
            ChatSettings(base_url='   ', model='m')
        with self.assertRaises(ConfigurationError):
            ChatSettings(base_url='http://x/v1', model='  ')

    def test_secret_is_never_rendered_in_plaintext(self) -> None:
        settings = ChatSettings(base_url='http://x/v1', model='m', api_key='s3cret')

        assert settings.api_key.get_secret_value() == 's3cret'
        assert 's3cret' not in repr(settings)


class ServerSettingsTests(unittest.TestCase):
    def test_ports_must_be_distinct(self) -> None:
        with self.assertRaises(ConfigurationError):
            ServerSettings(http_port=1, grpc_port=1, compat_grpc_port=2)

    def test_a_zero_port_is_rejected(self) -> None:
        # 0 is discarded before the distinctness check, so it can never satisfy
        # "three distinct ports" — it fails fast instead of binding nowhere.
        with self.assertRaises(ConfigurationError):
            ServerSettings(http_port=0, grpc_port=1, compat_grpc_port=2)

    def test_negative_ports_are_rejected(self) -> None:
        with self.assertRaises(ConfigurationError):
            ServerSettings(http_port=-1)

    def test_wildcard_bind_address_is_not_published(self) -> None:
        assert ServerSettings(host='0.0.0.0').public_host == '127.0.0.1'
        assert ServerSettings(host='::').public_host == '127.0.0.1'
        assert ServerSettings(host='agent.example').public_host == 'agent.example'


class McpSettingsTests(unittest.TestCase):
    def test_headers_accept_a_mapping_or_a_json_string(self) -> None:
        assert McpSettings(default_headers={'A': 'b'}).default_headers == {'A': 'b'}
        assert McpSettings(default_headers='{"A": "b"}').default_headers == {'A': 'b'}

    def test_missing_headers_are_empty_not_none(self) -> None:
        assert McpSettings(default_headers='').default_headers == {}

    def test_a_json_array_is_not_a_header_mapping(self) -> None:
        with self.assertRaises(ConfigurationError):
            McpSettings(default_headers='["A"]')


class LangfuseSettingsTests(unittest.TestCase):
    def test_enabling_requires_both_keys(self) -> None:
        with self.assertRaises(ConfigurationError):
            LangfuseSettings(enabled=True, public_key='pk')
        with self.assertRaises(ConfigurationError):
            LangfuseSettings(enabled=True, secret_key='sk')

    def test_disabled_needs_no_keys(self) -> None:
        assert LangfuseSettings().enabled is False


class MetricsSettingsTests(unittest.TestCase):
    def test_storage_type_is_normalized_and_validated(self) -> None:
        assert MetricsSettings(storage_type='  Postgres ').storage_type == 'postgres'
        with self.assertRaises(ConfigurationError):
            MetricsSettings(storage_type='mystery')

    def test_pool_bounds_must_be_sane(self) -> None:
        with self.assertRaises(ConfigurationError):
            MetricsDbSettings(pool_min=5, pool_max=1)
        with self.assertRaises(ConfigurationError):
            MetricsDbSettings(pool_max=0)
        assert MetricsDbSettings(pool_min=0, pool_max=1).pool_max == 1


class SettingsEnvironmentTests(unittest.TestCase):
    def test_env_drives_the_nested_sections(self) -> None:
        with project_env(
            CHAT_BASE_URL='http://llm.example/v1',
            CHAT_MODEL='chat-model',
            A2A_HTTP_PORT='11000',
            METRICS_STORAGE_TYPE='postgres',
            METRICS_DB_POOL_MAX='20',
        ):
            settings = Settings()

        assert settings.chat.base_url == 'http://llm.example/v1'
        assert settings.server.http_port == 11000
        assert settings.metrics.storage_type == 'postgres'
        assert settings.metrics.db.pool_max == 20

    def test_get_settings_reports_the_failed_field(self) -> None:
        with project_env(CHAT_BASE_URL=' '):
            get_settings.cache_clear()
            try:
                with self.assertRaises(ConfigurationError) as ctx:
                    get_settings()
            finally:
                get_settings.cache_clear()

        self.assertIn('chat', str(ctx.exception).lower())

    def test_env_snapshot_is_a_copy(self) -> None:
        with project_env(CHAT_BASE_URL='http://x/v1', CHAT_MODEL='m'):
            snapshot = Settings().env_snapshot()

        assert isinstance(snapshot, dict)
        assert snapshot is not os.environ


if __name__ == '__main__':
    unittest.main(verbosity=2)
