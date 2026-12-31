"""Pure tool-filtering logic.

No infrastructure imports and no environment reads: the environment is passed in
as a mapping by the caller (``config.py`` owns the process environment).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

_ENV_VAR_PATTERN = re.compile(
    r'\$\{(?P<braced>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^}]*))?\}'
    r'|\$(?P<plain>[A-Za-z_][A-Za-z0-9_]*)'
)
# Only an *unterminated* reference (${VAR or ${VAR:-default) is malformed: the
# default may not contain the closing brace, so a well-formed ${VAR:-default}
# is handled by the ordinary substitution path below.
_MALFORMED_FULL_ENV_VAR_PATTERN = re.compile(
    r'^\$\{(?P<braced>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^}]*))?$'
)


def _lookup(env: Mapping[str, str], name: str) -> str | None:
    value = env.get(name)
    return value if value not in (None, '') else None


def expand_env_string(value: str, env: Mapping[str, str]) -> str:
    """Replace ``${VAR}``, ``${VAR:-default}`` and ``$VAR`` using ``env``."""
    malformed = _MALFORMED_FULL_ENV_VAR_PATTERN.match(value)
    if malformed is not None:
        resolved = _lookup(env, malformed.group('braced'))
        if resolved is not None:
            return resolved
        return malformed.group('default') or ''

    def replace(match: re.Match[str]) -> str:
        name = match.group('braced') or match.group('plain')
        resolved = _lookup(env, name)
        if resolved is not None:
            return resolved
        return match.group('default') or ''

    return _ENV_VAR_PATTERN.sub(replace, value)


def expand_env_vars(value: Any, env: Mapping[str, str]) -> Any:
    """Recursively expand env references through str/list/dict structures."""
    if isinstance(value, str):
        return expand_env_string(value, env)
    if isinstance(value, list):
        return [expand_env_vars(item, env) for item in value]
    if isinstance(value, dict):
        return {key: expand_env_vars(item, env) for key, item in value.items()}
    return value


def normalize_identifier(value: str) -> str:
    return value.strip().lower().replace('-', '_').replace(' ', '_')


def extract_tool_tags(tool_meta: Any) -> set[str]:
    """Collect tag aliases from an MCP tool's metadata."""
    if not isinstance(tool_meta, dict):
        return set()

    tags: set[str] = set()

    fastmcp_meta = tool_meta.get('_fastmcp')
    if isinstance(fastmcp_meta, dict):
        for tag in fastmcp_meta.get('tags', []) or []:
            if isinstance(tag, str) and tag.strip():
                tags.add(normalize_identifier(tag))

    for key in ('tags', 'plugin', 'toolset'):
        value = tool_meta.get(key)
        if isinstance(value, str) and value.strip():
            tags.add(normalize_identifier(value))
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, str) and item.strip():
                    tags.add(normalize_identifier(item))

    return tags


def extract_tool_plugin_aliases(tool_name: str, tool_meta: Any) -> set[str]:
    """Every alias a filter rule might reasonably refer to for one tool."""
    normalized_name = normalize_identifier(tool_name)
    aliases = set(extract_tool_tags(tool_meta))
    aliases.add(normalized_name)

    if '_' in normalized_name:
        aliases.add(normalized_name.split('_', 1)[0])

    for tag in list(aliases):
        if tag.startswith('toolset:'):
            aliases.add(tag.split(':', 1)[1])

    return aliases


def matches_tool_filters(
    tool_name: str,
    tool_meta: Any,
    *,
    allowed_tools: set[str],
    blocked_tools: set[str],
    allowed_plugins: set[str],
    blocked_plugins: set[str],
) -> bool:
    """Apply one server's allow/block lists to one tool."""
    normalized_tool_name = normalize_identifier(tool_name)
    plugin_aliases = extract_tool_plugin_aliases(tool_name, tool_meta)

    if allowed_tools and normalized_tool_name not in allowed_tools:
        return False
    if normalized_tool_name in blocked_tools:
        return False
    if allowed_plugins and not (plugin_aliases & allowed_plugins):
        return False
    return not (blocked_plugins and plugin_aliases & blocked_plugins)
