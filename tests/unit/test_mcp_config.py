"""Unit tests for the vendor-neutral MCP contracts and filters.

These exercise pure logic only: ``schemas.mcp`` (contracts), ``domain.
mcp_servers`` (server resolution) and ``domain.tool_filters`` (env expansion
and allow/deny filtering). No environment reads and no vendor imports.
"""

import unittest
from typing import Any

from agent_a2a.domain.errors import ValidationError
from agent_a2a.domain.mcp_servers import resolve_mcp_servers
from agent_a2a.domain.tool_filters import expand_env_vars, matches_tool_filters
from agent_a2a.schemas.mcp import AgentRuntimeConfig, McpServerConfig


def _filters(server_config: McpServerConfig) -> dict[str, Any]:
    """Keyword filters accepted by :func:`matches_tool_filters`."""
    return {
        'allowed_tools': server_config.normalized_allowed_tools,
        'blocked_tools': server_config.normalized_blocked_tools,
        'allowed_plugins': server_config.normalized_allowed_plugins,
        'blocked_plugins': server_config.normalized_blocked_plugins,
    }


class ExpandEnvVarTests(unittest.TestCase):
    def test_expand_env_vars_supports_defaults(self) -> None:
        expanded = expand_env_vars(
            {
                'url': '${PRIMARY_MCP_URL:-http://fallback/mcp}',
                'headers': {
                    'Authorization': 'Bearer ${MISSING_TOKEN:-demo-token}',
                },
            },
            {'PRIMARY_MCP_URL': 'http://primary/mcp'},
        )

        assert expanded['url'] == 'http://primary/mcp'
        assert expanded['headers']['Authorization'] == 'Bearer demo-token'

    def test_expand_env_vars_tolerates_missing_closing_brace(self) -> None:
        expanded = expand_env_vars(
            '${ATLASSIAN_MCP_URL:-http://localhost:9002/mcp/',
            {'ATLASSIAN_MCP_URL': 'http://atlassian.example/mcp/'},
        )

        assert expanded == 'http://atlassian.example/mcp/'

    def test_expand_env_vars_blanks_unset_variables(self) -> None:
        # An unset variable expands to nothing rather than leaking the syntax.
        assert expand_env_vars('token=${NOT_SET_ANYWHERE}', {}) == 'token='


class ResolveMcpServerTests(unittest.TestCase):
    def test_declared_server_list_wins(self) -> None:
        runtime_config = AgentRuntimeConfig(
            prompt='test',
            config={
                'mcpServers': [
                    {
                        'name': 'atlassian',
                        'url': 'http://localhost:9002/mcp/',
                        'blockedPlugins': ['confluence_comments'],
                    }
                ]
            },
        )

        servers = resolve_mcp_servers(runtime_config)

        assert len(servers) == 1
        assert servers[0].name == 'atlassian'
        assert servers[0].blocked_plugins == ['confluence_comments']

    def test_explicit_empty_list_means_connect_to_nothing(self) -> None:
        runtime_config = AgentRuntimeConfig(prompt='test', config={'mcp_servers': []})

        assert (
            resolve_mcp_servers(
                runtime_config,
                internal_mcp_url='http://internal.example/mcp',
            )
            == []
        )

    def test_fallback_urls_apply_only_when_the_key_is_absent(self) -> None:
        runtime_config = AgentRuntimeConfig(prompt='test', config={})

        servers = resolve_mcp_servers(
            runtime_config,
            internal_mcp_url='http://internal.example/mcp',
            atlassian_mcp_url='http://atlassian.example/mcp/',
        )

        assert [server.url for server in servers] == [
            'http://internal.example/mcp',
            'http://atlassian.example/mcp/',
        ]

    def test_disabled_declared_servers_are_dropped(self) -> None:
        runtime_config = AgentRuntimeConfig(
            prompt='test',
            config={
                'mcp_servers': [
                    {'name': 'on', 'url': 'http://on.example/mcp'},
                    {
                        'name': 'off',
                        'url': 'http://off.example/mcp',
                        'enabled': False,
                    },
                ]
            },
        )

        assert [server.name for server in resolve_mcp_servers(runtime_config)] == ['on']


class ServerConfigValidationTests(unittest.TestCase):
    def test_rejects_both_tool_filter_modes(self) -> None:
        with self.assertRaises(ValidationError):
            McpServerConfig(
                name='atlassian',
                allowed_tools=['confluence_search'],
                blocked_tools=['confluence_delete_page'],
            )

    def test_rejects_both_plugin_filter_modes(self) -> None:
        with self.assertRaises(ValidationError):
            McpServerConfig(
                name='atlassian',
                allowed_plugins=['confluence_pages'],
                blocked_plugins=['confluence_comments'],
            )


class ToolFilterTests(unittest.TestCase):
    def test_allowed_tools_whitelist(self) -> None:
        server_config = McpServerConfig(
            name='atlassian',
            allowed_tools=['confluence_search', 'confluence_get_page'],
        )
        pages_meta = {'_fastmcp': {'tags': ['toolset:confluence_pages', 'read']}}
        filters = _filters(server_config)

        assert matches_tool_filters('confluence_search', pages_meta, **filters)
        assert not matches_tool_filters(
            'confluence_get_comments', pages_meta, **filters
        )

    def test_plugin_aliases_and_blocked_tools(self) -> None:
        server_config = McpServerConfig(
            name='atlassian',
            allowed_plugins=['confluence_pages'],
            blocked_tools=['confluence_delete_page'],
        )
        pages_meta = {'_fastmcp': {'tags': ['toolset:confluence_pages', 'read']}}
        comments_meta = {'_fastmcp': {'tags': ['toolset:confluence_comments', 'read']}}
        filters = _filters(server_config)

        assert matches_tool_filters('confluence_search', pages_meta, **filters)
        assert not matches_tool_filters(
            'confluence_get_comments', comments_meta, **filters
        )
        assert not matches_tool_filters('confluence_delete_page', pages_meta, **filters)


if __name__ == '__main__':
    unittest.main(verbosity=2)
