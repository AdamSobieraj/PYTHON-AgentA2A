"""Profiled, non-secret application configuration.

Two complementary layers exist:

1. :mod:`agent_a2a.config` — secrets and DSNs, from the environment.
2. **this module** — non-secret, per-environment values as JSON profiles in
   ``config/``: ``default.json`` holds every key, ``<profile>.json`` holds only
   the differing keys and is deep-merged over it.

Precedence (low -> high)::

    config/default.json
      < config/<APP_PROFILE>.json
      < environment overrides
      < mounted runtime config (/app-config/config.json)

The loader is pure logic: no adapters, no FastAPI, no I/O beyond reading files.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError as PydanticValidationError

from agent_a2a.domain.errors import ConfigurationError
from agent_a2a.schemas.config_profile import ProfiledConfig

DEFAULT_PROFILE = 'default'
#: Mount point for Kubernetes ConfigMap updates without rebuilding the image.
RUNTIME_CONFIG_PATH = Path('/app-config/config.json')
#: Sentinel telling the loader that an env override was requested at all.
ENV_OVERRIDE_PREFIX = 'APP_CONFIG_'


def deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overlay`` into ``base``; overlays win on conflict."""
    merged: dict[str, Any] = dict(base)
    for key, value in overlay.items():
        if (
            key in merged
            and isinstance(merged[key], Mapping)
            and isinstance(value, Mapping)
        ):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_json(path: Path) -> dict[str, Any]:
    try:
        parsed = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError as exc:
        raise ConfigurationError(f'Invalid JSON in {path}: {exc}') from exc
    if not isinstance(parsed, dict):
        raise ConfigurationError(f'{path} must contain a JSON object at the root.')
    return parsed


class ConfigLoader:
    """Resolves the merged application configuration for one profile.

    Access values with :meth:`get` using a dotted key (``"rag.top_k"``).
    """

    def __init__(
        self,
        *,
        config_dir: Path,
        profile: str,
        env: Mapping[str, str],
        runtime_config_path: Path | None = RUNTIME_CONFIG_PATH,
    ) -> None:
        """``env`` is supplied by the caller, never read here.

        CLAUDE.md names ``config.py`` as the only reader of ``os.environ``; the
        loader is handed that mapping (``Settings.env_snapshot()``) so the rule
        holds and the merge stays testable without mutating the process env.
        """
        self._config_dir = config_dir
        self._profile = profile or DEFAULT_PROFILE
        self._env = env
        self._runtime_config_path = runtime_config_path
        self._merged: dict[str, Any] = {}
        self._validated: ProfiledConfig | None = None
        self._warnings: list[str] = []

    @property
    def warnings(self) -> list[str]:
        """Non-fatal resolution problems, surfaced at startup."""
        return list(self._warnings)

    def profile(self) -> ProfiledConfig:
        """The validated configuration as typed contracts.

        Callers that know which section they want read it from here instead of
        spelling a dotted key and casting the result.
        """
        if self._validated is None:
            raise ConfigurationError(
                'The profiled configuration has not been loaded yet.'
            )
        return self._validated

    def load(self) -> dict[str, Any]:
        """Resolve the merged configuration and validate it.

        Raises :class:`ConfigurationError` when a document is malformed JSON,
        when a known section holds a value of the wrong type, or when a section
        holds a key that does not exist — a misconfiguration must be visible at
        startup, not discovered mid-request.
        """
        # ``default.json`` always comes first: a profile file holds only the
        # keys that differ, so dropping the base would drop every inherited key.
        merged = _read_json(self._config_dir / f'{DEFAULT_PROFILE}.json')

        profile_path = self._config_dir / f'{self._profile}.json'
        if self._profile != DEFAULT_PROFILE:
            if profile_path.exists():
                merged = deep_merge(merged, _read_json(profile_path))
            else:
                # Missing profile degrades to base config with a warning (not silent).
                self._warnings.append(
                    f'Profile {self._profile!r} not found at {profile_path}; '
                    f'falling back to {DEFAULT_PROFILE!r}.'
                )
                self._profile = DEFAULT_PROFILE

        merged = deep_merge(merged, self._env_overrides())

        runtime = self._runtime_config_path
        if runtime is not None and runtime.exists():
            merged = deep_merge(merged, _read_json(runtime))

        self._merged = merged
        self._validate(merged)
        return merged

    def _validate(self, merged: dict[str, Any]) -> None:
        """Check the merged document against the published contract."""
        try:
            self._validated = ProfiledConfig.model_validate(merged)
        except PydanticValidationError as exc:
            raise ConfigurationError(
                f'Invalid profiled configuration for profile {self._profile!r}: {exc}'
            ) from exc

    def _env_overrides(self) -> dict[str, Any]:
        """Build an overlay from ``APP_CONFIG_<SECTION>_<KEY>`` variables."""
        overrides: dict[str, Any] = {}
        for name, raw in self._env.items():
            if not name.startswith(ENV_OVERRIDE_PREFIX):
                continue
            _, _, remainder = name.partition(ENV_OVERRIDE_PREFIX)
            section, _, key = remainder.partition('_')
            if not section or not key:
                continue
            bucket = overrides.setdefault(section.lower(), {})
            if isinstance(bucket, dict):
                bucket[key.lower()] = _coerce(raw)
        return overrides

    # --- typed access -----------------------------------------------------

    def get(self, dotted_key: str, default: Any = None) -> Any:
        """Return ``dotted_key`` from the merged config, or ``default``."""
        node: Any = self._merged
        for part in dotted_key.split('.'):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, dotted_key: str) -> Any:
        """Return ``dotted_key`` or raise for values the service needs to run."""
        sentinel = object()
        value = self.get(dotted_key, sentinel)
        if value is sentinel:
            raise ConfigurationError(f'Missing required config key {dotted_key!r}.')
        return value

    def as_int(self, dotted_key: str, default: int = 0) -> int:
        value = self.get(dotted_key, default)
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(
                f'Config key {dotted_key!r} must be an integer, got {value!r}.'
            ) from exc

    def as_bool(self, dotted_key: str, default: bool = False) -> bool:
        value = self.get(dotted_key, default)
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {'1', 'true', 'yes', 'on'}
        return bool(value)


def _coerce(raw: str) -> Any:
    """Best-effort typed coercion for env overrides."""
    lowered = raw.strip().lower()
    if lowered in {'true', 'false'}:
        return lowered == 'true'
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw
