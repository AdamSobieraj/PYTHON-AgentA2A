"""Unit tests for the pure tool-filtering logic (``domain.tool_filters``).

No environment reads and no vendor imports: the environment is passed in as a
mapping, so these are plain function tests.
"""

import unittest
from typing import Any

from agent_a2a.domain.tool_filters import (
    expand_env_string,
    expand_env_vars,
    extract_tool_plugin_aliases,
    extract_tool_tags,
    matches_tool_filters,
    normalize_identifier,
)

PAGES_META = {'_fastmcp': {'tags': ['toolset:confluence_pages', 'Read']}}


class ExpandEnvStringTests(unittest.TestCase):
    def test_braced_and_plain_references_resolve(self) -> None:
        env = {'PRIMARY_MCP_URL': 'http://primary/mcp'}

        assert expand_env_string('${PRIMARY_MCP_URL}', env) == 'http://primary/mcp'
        assert expand_env_string('$PRIMARY_MCP_URL', env) == 'http://primary/mcp'
        assert (
            expand_env_string('two: $PRIMARY_MCP_URL $PRIMARY_MCP_URL', env)
            == 'two: http://primary/mcp http://primary/mcp'
        )

    def test_default_is_used_only_when_unset_or_blank(self) -> None:
        env = {'SET': 'value', 'BLANK': ''}

        assert expand_env_string('${UNSET:-fallback}', env) == 'fallback'
        assert expand_env_string('${BLANK:-fallback}', env) == 'fallback'
        assert expand_env_string('${SET:-fallback}', env) == 'value'

    def test_unterminated_reference_resolves_without_leaking_syntax(self) -> None:
        # ``${VAR:-http://x`` has no closing brace, so the ordinary
        # substitution pattern cannot match it; a dedicated path handles it.
        env = {'PRIMARY_MCP_URL': 'http://primary/mcp'}

        assert (
            expand_env_string('${PRIMARY_MCP_URL:-http://fallback/mcp', env)
            == 'http://primary/mcp'
        )
        assert (
            expand_env_string('${NOT_SET:-http://fallback/mcp', {})
            == 'http://fallback/mcp'
        )
        assert expand_env_string('${NOT_SET', {}) == ''

    def test_empty_default_stays_empty(self) -> None:
        assert expand_env_string('token=${NOT_SET:-}', {}) == 'token='


class ExpandEnvVarsTests(unittest.TestCase):
    def test_recurses_through_lists_and_dicts(self) -> None:
        expanded = expand_env_vars(
            {'headers': ['${TOKEN}', {'auth': '${TOKEN}'}]}, {'TOKEN': 'secret'}
        )

        assert expanded == {'headers': ['secret', {'auth': 'secret'}]}

    def test_non_strings_pass_through_unchanged(self) -> None:
        assert expand_env_vars(5, {}) == 5
        assert expand_env_vars(None, {}) is None
        assert expand_env_vars(True, {}) is True


class NormalizeIdentifierTests(unittest.TestCase):
    def test_normalizes_case_separators_and_padding(self) -> None:
        assert normalize_identifier('  Confluence-Pages ') == 'confluence_pages'
        assert normalize_identifier('confluence pages') == 'confluence_pages'


class ExtractToolTagsTests(unittest.TestCase):
    def test_reads_fastmcp_tags_and_top_level_shapes(self) -> None:
        # Tag spelling is normalized (case, separators) but the ``toolset:``
        # scheme is only stripped later, when aliases are matched.
        assert extract_tool_tags(PAGES_META) == {
            'toolset:confluence_pages',
            'read',
        }
        # A top-level ``tags`` string and a ``plugin`` name are both aliases;
        # only the ``toolset:`` scheme is stripped, and only when matching.
        assert extract_tool_tags({'tags': 'toolset:read', 'plugin': 'Pages'}) == {
            'toolset:read',
            'pages',
        }
        assert extract_tool_tags({'tags': ['a', '  ', 7], 'toolset': ['b']}) == {
            'a',
            'b',
        }

    def test_missing_or_non_dict_metadata_has_no_tags(self) -> None:
        assert extract_tool_tags(None) == set()
        assert extract_tool_tags(['tags']) == set()
        assert extract_tool_tags({'_fastmcp': None, 'tags': None}) == set()


class ExtractToolPluginAliasesTests(unittest.TestCase):
    def test_adds_name_prefix_and_strips_toolset_scheme(self) -> None:
        aliases = extract_tool_plugin_aliases('confluence_search', PAGES_META)

        assert 'confluence' in aliases
        assert 'confluence_search' in aliases
        # The tag keeps its ``toolset:`` spelling, and the bare plugin name is
        # added alongside it so a filter may use either form.
        assert 'toolset:confluence_pages' in aliases
        assert 'confluence_pages' in aliases

    def test_single_word_name_keeps_only_tags(self) -> None:
        assert extract_tool_plugin_aliases('search', {'tags': ['read']}) == {
            'search',
            'read',
        }


class MatchesToolFiltersTests(unittest.TestCase):
    @staticmethod
    def _filters(
        allowed_tools: list[str] | None = None,
        blocked_tools: list[str] | None = None,
        allowed_plugins: list[str] | None = None,
        blocked_plugins: list[str] | None = None,
    ) -> dict[str, Any]:
        return {
            'allowed_tools': set(allowed_tools or []),
            'blocked_tools': set(blocked_tools or []),
            'allowed_plugins': set(allowed_plugins or []),
            'blocked_plugins': set(blocked_plugins or []),
        }

    def test_no_filters_admits_everything(self) -> None:
        assert matches_tool_filters('anything', None, **self._filters())

    def test_allowed_tools_is_an_exact_name_gate(self) -> None:
        filters = self._filters(allowed_tools=['confluence_search'])

        assert matches_tool_filters('confluence_search', None, **filters)
        assert not matches_tool_filters('confluence_search_extra', None, **filters)

    def test_blocked_tools_wins_over_the_allow_list(self) -> None:
        filters = self._filters(
            allowed_tools=['confluence_search'], blocked_tools=['confluence_search']
        )

        assert not matches_tool_filters('confluence_search', None, **filters)

    def test_blocked_plugin_blocks_a_tool_allowed_by_name(self) -> None:
        filters = self._filters(blocked_plugins=['confluence_pages'])

        assert not matches_tool_filters('confluence_search', PAGES_META, **filters)

    def test_allowed_plugin_admits_only_that_plugin(self) -> None:
        filters = self._filters(allowed_plugins=['confluence_pages'])

        assert matches_tool_filters('confluence_search', PAGES_META, **filters)
        assert not matches_tool_filters(
            'confluence_search', {'tags': ['jira']}, **filters
        )


if __name__ == '__main__':
    unittest.main(verbosity=2)
