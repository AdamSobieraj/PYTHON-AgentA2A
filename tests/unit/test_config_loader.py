"""Unit tests for the profiled configuration loader.

CLAUDE.md requires these five behaviours to be covered: profile resolution
order, deep merge, environment overrides, typed access, and fallbacks. Every
test builds its own config directory, so nothing depends on the shipped profiles.
"""

import json
import tempfile
import unittest
from pathlib import Path

from agent_a2a.config_loader import ConfigLoader, deep_merge
from agent_a2a.domain.errors import ConfigurationError


class _ConfigDir:
    """A temporary ``config/`` directory holding the profiles under test."""

    def __init__(self, files: dict[str, object]) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.path = Path(self._directory.name)
        for name, payload in files.items():
            (self.path / f'{name}.json').write_text(
                json.dumps(payload), encoding='utf-8'
            )

    def write_runtime(self, payload: object) -> Path:
        """Write the mounted runtime config the loader prefers last."""
        runtime = self.path.parent / 'runtime-config.json'
        runtime.write_text(json.dumps(payload), encoding='utf-8')
        return runtime

    def cleanup(self) -> None:
        self._directory.cleanup()


class DeepMergeTests(unittest.TestCase):
    def test_nested_mappings_are_merged_not_replaced(self) -> None:
        merged = deep_merge(
            {'pagination': {'default_limit': 100, 'max_limit': 1000}},
            {'pagination': {'max_limit': 50}},
        )

        self.assertEqual(
            merged,
            {'pagination': {'default_limit': 100, 'max_limit': 50}},
        )

    def test_scalars_replace_lists_rather_than_appending(self) -> None:
        merged = deep_merge({'tags': ['a', 'b']}, {'tags': ['c']})

        self.assertEqual(merged, {'tags': ['c']})

    def test_base_is_not_mutated(self) -> None:
        base = {'pagination': {'default_limit': 100}}
        deep_merge(base, {'pagination': {'default_limit': 1}})

        self.assertEqual(base, {'pagination': {'default_limit': 100}})


class ProfileResolutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = _ConfigDir(
            {
                'default': {'agent': {'name': 'Default', 'temperature': 0}},
                'production': {'agent': {'temperature': 1}},
            }
        )
        self.addCleanup(self.dir.cleanup)

    def test_profile_overlays_the_default_profile(self) -> None:
        loader = ConfigLoader(
            config_dir=self.dir.path,
            profile='production',
            env={},
            runtime_config_path=None,
        )

        merged = loader.load()

        self.assertEqual(merged['agent']['name'], 'Default')
        self.assertEqual(merged['agent']['temperature'], 1)

    def test_missing_profile_degrades_with_a_warning(self) -> None:
        loader = ConfigLoader(
            config_dir=self.dir.path,
            profile='staging',
            env={},
            runtime_config_path=None,
        )

        merged = loader.load()

        self.assertEqual(len(loader.warnings), 1)
        self.assertIn('staging', loader.warnings[0])
        self.assertEqual(merged['agent']['name'], 'Default')

    def test_env_overrides_beat_the_profile(self) -> None:
        loader = ConfigLoader(
            config_dir=self.dir.path,
            profile='production',
            env={'APP_CONFIG_AGENT_TEMPERATURE': '7'},
            runtime_config_path=None,
        )

        self.assertEqual(loader.load()['agent']['temperature'], 7)

    def test_mounted_runtime_config_wins_over_everything(self) -> None:
        runtime = self.dir.write_runtime({'agent': {'temperature': 42}})
        loader = ConfigLoader(
            config_dir=self.dir.path,
            profile='production',
            env={'APP_CONFIG_AGENT_TEMPERATURE': '7'},
            runtime_config_path=runtime,
        )

        self.assertEqual(loader.load()['agent']['temperature'], 42)


class EnvOverrideTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = _ConfigDir({'default': {'agent': {'name': 'Default'}}})
        self.addCleanup(self.dir.cleanup)

    def _load(self, env: dict[str, str]) -> ConfigLoader:
        loader = ConfigLoader(
            config_dir=self.dir.path,
            profile='default',
            env=env,
            runtime_config_path=None,
        )
        loader.load()
        return loader

    def test_variables_are_coerced_to_their_neutral_types(self) -> None:
        loader = self._load(
            {
                'APP_CONFIG_AGENT_TEMPERATURE': '3',
                'APP_CONFIG_FEATURES_LANGFUSE_TRACING': 'true',
                'APP_CONFIG_AGENT_NAME': 'Overridden',
                'PATH': '/usr/bin',
            }
        )

        self.assertEqual(loader.as_int('agent.temperature'), 3)
        self.assertTrue(loader.as_bool('features.langfuse_tracing'))
        self.assertEqual(loader.get('agent.name'), 'Overridden')

    def test_malformed_variables_are_ignored(self) -> None:
        loader = self._load({'APP_CONFIG_': 'x', 'APP_CONFIG_ONLYSECTION': 'x'})

        self.assertEqual(loader.get('onlysection'), None)


class TypedAccessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = _ConfigDir(
            {
                'default': {
                    'agent': {'name': 'Default', 'temperature': 0},
                    'flags': {'on': 'YES', 'off': 'off', 'zero': 0, 'list': [1]},
                }
            }
        )
        self.addCleanup(self.dir.cleanup)
        self.loader = ConfigLoader(
            config_dir=self.dir.path,
            profile='default',
            env={},
            runtime_config_path=None,
        )
        self.loader.load()

    def test_get_returns_the_default_for_unknown_keys(self) -> None:
        self.assertEqual(self.loader.get('nope.missing', 'fallback'), 'fallback')

    def test_get_walks_dotted_keys_and_stops_at_non_mappings(self) -> None:
        self.assertEqual(self.loader.get('agent.name'), 'Default')
        self.assertEqual(self.loader.get('agent.name.deeper', 'none'), 'none')

    def test_require_raises_for_a_missing_key(self) -> None:
        with self.assertRaises(ConfigurationError):
            self.loader.require('pagination.max_limit')

    def test_a_wrongly_typed_value_is_rejected_at_load(self) -> None:
        """Misconfiguration fails fast, at startup, not mid-request."""
        loader = ConfigLoader(
            config_dir=self.dir.path,
            profile='default',
            env={'APP_CONFIG_AGENT_TEMPERATURE': 'warm'},
            runtime_config_path=None,
        )

        with self.assertRaises(ConfigurationError) as caught:
            loader.load()

        self.assertIn('agent.temperature', str(caught.exception))

    def test_an_unknown_key_in_a_known_section_is_rejected(self) -> None:
        loader = ConfigLoader(
            config_dir=self.dir.path,
            profile='default',
            env={'APP_CONFIG_PAGINATION_MAX_LIMMIT': '5'},
            runtime_config_path=None,
        )

        with self.assertRaises(ConfigurationError):
            loader.load()

    def test_an_unknown_section_is_tolerated(self) -> None:
        """A profile may add a section ahead of the code that reads it."""
        loader = ConfigLoader(
            config_dir=self.dir.path,
            profile='default',
            env={'APP_CONFIG_EXPERIMENTS_SHADE': 'dark'},
            runtime_config_path=None,
        )
        loader.load()

        self.assertEqual(loader.get('experiments.shade'), 'dark')

    def test_profile_exposes_the_validated_contracts(self) -> None:
        self.assertEqual(self.loader.profile().agent.name, 'Default')

    def test_as_bool_reads_strings_and_scalars(self) -> None:
        self.assertTrue(self.loader.as_bool('flags.on'))
        self.assertFalse(self.loader.as_bool('flags.off'))
        self.assertFalse(self.loader.as_bool('flags.zero'))
        self.assertTrue(self.loader.as_bool('flags.list'))


class FallbackTests(unittest.TestCase):
    def test_a_missing_config_directory_yields_an_empty_config(self) -> None:
        loader = ConfigLoader(
            config_dir=Path('/nonexistent-config-dir'),
            profile='default',
            env={},
            runtime_config_path=None,
        )

        self.assertEqual(loader.load(), {})
        self.assertEqual(loader.warnings, [])

    def test_invalid_json_fails_fast_with_a_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'default.json').write_text('{not json', encoding='utf-8')
            loader = ConfigLoader(
                config_dir=Path(tmp),
                profile='default',
                env={},
                runtime_config_path=None,
            )

            with self.assertRaises(ConfigurationError):
                loader.load()

    def test_a_non_object_root_fails_fast(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'default.json').write_text('[1, 2]', encoding='utf-8')
            loader = ConfigLoader(
                config_dir=Path(tmp),
                profile='default',
                env={},
                runtime_config_path=None,
            )

            with self.assertRaises(ConfigurationError):
                loader.load()


if __name__ == '__main__':
    unittest.main(verbosity=2)
