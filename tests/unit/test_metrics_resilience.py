"""Composition-root tests for metrics storage selection.

Which repository backs the metrics port is decided in ``bootstrap.py`` and
selected by configuration, never by a code branch in a feature. Misconfiguration
has to be visible at startup, so these assert the failure, not a silent fallback.
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_a2a.adapters.storage.metrics_file import FileMetricsRepository
from agent_a2a.bootstrap import build_metrics_repository
from agent_a2a.config import Settings
from agent_a2a.domain.errors import ConfigurationError


def _settings_with(storage_type: str) -> Settings:
    from agent_a2a.config import ChatSettings

    return Settings(
        chat=ChatSettings(base_url='http://localhost:1/v1', model='test-model'),
        metrics={'storage_type': storage_type},
    )


class MetricsRepositorySelectionTests(unittest.TestCase):
    def test_file_storage_is_rejected_when_unknown(self) -> None:
        # The port is chosen by configuration; an unknown value fails fast at the
        # settings boundary instead of quietly falling back to a default.
        with self.assertRaises(ConfigurationError):
            _settings_with('elasticsearch')

    def test_unknown_storage_type_never_reaches_the_composition_root(self) -> None:
        # Settings validation runs first, so bootstrap never sees an unknown value.
        with self.assertRaises(ConfigurationError):
            build_metrics_repository(_settings_with('mystery'))

    def test_file_storage_builds_the_file_adapter(self) -> None:
        with TemporaryDirectory() as tmp:
            settings = _settings_with('file')
            settings.metrics.file_path = str(Path(tmp) / 'metrics.jsonl')
            repository = build_metrics_repository(settings)

        self.assertIsInstance(repository, FileMetricsRepository)


if __name__ == '__main__':
    unittest.main(verbosity=2)
