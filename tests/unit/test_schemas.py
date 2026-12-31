"""Unit tests for the data contracts (``schemas/``).

Contracts are validated at the boundary: these assert what pydantic accepts,
rejects and normalizes — no HTTP, no vendor SDKs.
"""

import unittest
from typing import Any

from agent_a2a.domain.errors import ValidationError
from agent_a2a.schemas.agent import AgentSkillContract, AgentStreamItem
from agent_a2a.schemas.mcp import AgentModelConfig, AgentRuntimeConfig, McpServerConfig


class AgentSkillContractTests(unittest.TestCase):
    def test_defaults_are_per_skill_not_shared(self) -> None:
        first = AgentSkillContract(id='a', name='A', description='d')
        second = AgentSkillContract(id='b', name='B', description='d')

        assert first.input_modes == ['text']
        assert first.output_modes == ['text']
        assert first.tags == []
        assert first.examples == []
        # Mutable defaults must not be shared between instances.
        first.tags.append('mutated')
        assert second.tags == []

    def test_extra_fields_from_the_vendor_card_are_ignored(self) -> None:
        skill = AgentSkillContract(
            id='a', name='A', description='d', unknown_field={'x': 1}
        )

        assert skill.id == 'a'
        assert not hasattr(skill, 'unknown_field')

    def test_stream_item_shape(self) -> None:
        item: AgentStreamItem = {
            'content': 'hello',
            'task_state': 'working',
            'is_task_complete': False,
        }

        assert item['content'] == 'hello'
        assert item['task_state'] == 'working'
        assert not item['is_task_complete']


class McpServerConfigAliasTests(unittest.TestCase):
    def test_camel_case_aliases_map_onto_the_canonical_fields(self) -> None:
        server = McpServerConfig.model_validate(
            {
                'name': 'atlassian',
                'type': 'streamable_http',
                'toolNamePrefix': 'conf',
                'allowedTools': ['Confluence-Search'],
                'allowedToolsets': ['confluence_pages'],
            }
        )

        assert server.transport == 'streamable_http'
        assert server.tool_name_prefix == 'conf'
        assert server.allowed_tools == ['Confluence-Search']
        assert server.normalized_allowed_plugins == {'confluence_pages'}

    def test_unknown_keys_are_ignored_not_rejected(self) -> None:
        server = McpServerConfig(name='atlassian', url='http://x/mcp', junk='1')

        assert server.name == 'atlassian'

    def test_filter_lists_are_normalized_and_blanks_dropped(self) -> None:
        server = McpServerConfig(
            name='atlassian',
            allowed_tools=['Confluence-Search', '  ', 'confluence get page'],
        )

        assert server.normalized_allowed_tools == {
            'confluence_search',
            'confluence_get_page',
        }
        assert server.normalized_blocked_tools == set()
        assert server.normalized_allowed_plugins == set()
        assert server.normalized_blocked_plugins == set()

    def test_transport_is_normalized(self) -> None:
        assert (
            McpServerConfig(name='a', transport='Stdio').normalized_transport == 'stdio'
        )
        assert McpServerConfig(name='a').normalized_transport == 'streamable_http'

    def test_resolved_name_falls_back_url_then_command_then_placeholder(self) -> None:
        assert McpServerConfig().resolved_name == 'mcp_server'
        assert McpServerConfig(command='/usr/bin/mcp').resolved_name == '/usr/bin/mcp'
        assert McpServerConfig(url='http://x/mcp').resolved_name == 'http://x/mcp'
        assert (
            McpServerConfig(name='named', url='http://x/mcp').resolved_name == 'named'
        )

    def test_both_tool_filter_modes_are_rejected(self) -> None:
        with self.assertRaises(ValidationError) as ctx:
            McpServerConfig(
                name='atlassian',
                allowed_tools=['confluence_search'],
                blocked_tools=['confluence_delete_page'],
            )

        assert 'atlassian' in str(ctx.exception)


class AgentRuntimeConfigTests(unittest.TestCase):
    def test_nested_model_config_accepts_camel_case_servers(self) -> None:
        runtime_config = AgentRuntimeConfig(
            prompt='p',
            config={'mcpServers': [{'name': 'atlassian', 'url': 'http://x/mcp'}]},
        )

        assert [s.name for s in runtime_config.config.mcp_servers or []] == [
            'atlassian'
        ]

    def test_temperature_is_read_through_from_the_nested_model(self) -> None:
        assert AgentRuntimeConfig(prompt='p').temperature == 0
        assert (
            AgentRuntimeConfig(
                prompt='p', config=AgentModelConfig(temperature=0.7)
            ).temperature
            == 0.7
        )

    def test_extra_top_level_keys_are_ignored(self) -> None:
        assert AgentRuntimeConfig(prompt='p', unexpected=1).prompt == 'p'

    def test_config_defaults_to_an_empty_model_config(self) -> None:
        runtime_config: AgentRuntimeConfig = AgentRuntimeConfig(prompt='p')
        config: AgentModelConfig = runtime_config.config

        assert config.mcp_servers is None


def _as_dict(model: Any) -> dict[str, Any]:
    """Pydantic models used as contracts must round-trip through ``model_dump``."""
    dumped: dict[str, Any] = model.model_dump()
    return dumped


class McpServerConfigSerializationTests(unittest.TestCase):
    def test_defaults_round_trip(self) -> None:
        dumped = _as_dict(McpServerConfig(name='atlassian', url='http://x/mcp'))

        assert dumped['enabled'] is True
        assert dumped['timeout'] == 5.0
        assert dumped['args'] == []
        assert dumped['name'] == 'atlassian'


if __name__ == '__main__':
    unittest.main(verbosity=2)
