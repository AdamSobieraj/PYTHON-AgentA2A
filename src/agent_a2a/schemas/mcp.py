"""MCP server contract.

Vendor-neutral: this module imports only pydantic and stdlib. The translation
into ``google-adk`` / ``mcp`` connection parameters lives in
``adapters/mcp/connection.py``.
"""

from __future__ import annotations

from typing import Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

from agent_a2a.domain.errors import ValidationError
from agent_a2a.domain.tool_filters import normalize_identifier


class McpServerConfig(BaseModel):
    """How to reach one upstream MCP tool server."""

    model_config = ConfigDict(extra='ignore', populate_by_name=True)

    name: str | None = None
    enabled: bool = True
    transport: str = Field(
        default='streamable_http',
        validation_alias=AliasChoices(
            'transport', 'type', 'connection_type', 'connectionType'
        ),
    )
    url: str | None = None
    headers: dict[str, Any] | None = None
    timeout: float = 5.0
    sse_read_timeout: float = 60 * 5.0
    terminate_on_close: bool = True
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] | None = None
    cwd: str | None = None
    encoding: str = 'utf-8'
    encoding_error_handler: str = 'strict'
    tool_name_prefix: str | None = Field(
        default=None,
        validation_alias=AliasChoices('tool_name_prefix', 'toolNamePrefix'),
    )
    allowed_tools: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices(
            'allowed_tools',
            'allowedTools',
            'include_tools',
            'includeTools',
            'tool_filter',
            'toolFilter',
        ),
    )
    blocked_tools: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices(
            'blocked_tools',
            'blockedTools',
            'disallowed_tools',
            'disallowedTools',
            'exclude_tools',
            'excludeTools',
        ),
    )
    allowed_plugins: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices(
            'allowed_plugins',
            'allowedPlugins',
            'allowed_toolsets',
            'allowedToolsets',
            'plugins',
        ),
    )
    blocked_plugins: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices(
            'blocked_plugins',
            'blockedPlugins',
            'disallowed_plugins',
            'disallowedPlugins',
            'blocked_toolsets',
            'blockedToolsets',
            'disallowed_toolsets',
            'disallowedToolsets',
        ),
    )

    @model_validator(mode='after')
    def _validate_filter_modes(self) -> McpServerConfig:
        if self.allowed_tools and self.blocked_tools:
            raise ValidationError(
                f"MCP server '{self.resolved_name}' cannot define both "
                'allowed_tools and blocked_tools.'
            )
        if self.allowed_plugins and self.blocked_plugins:
            raise ValidationError(
                f"MCP server '{self.resolved_name}' cannot define both "
                'allowed_plugins and blocked_plugins.'
            )
        return self

    @property
    def normalized_transport(self) -> str:
        return normalize_identifier(self.transport or 'streamable_http')

    @property
    def resolved_name(self) -> str:
        if self.name:
            return self.name
        if self.url:
            return self.url
        if self.command:
            return self.command
        return 'mcp_server'

    @property
    def normalized_allowed_tools(self) -> set[str]:
        return {normalize_identifier(t) for t in self.allowed_tools if t.strip()}

    @property
    def normalized_blocked_tools(self) -> set[str]:
        return {normalize_identifier(t) for t in self.blocked_tools if t.strip()}

    @property
    def normalized_allowed_plugins(self) -> set[str]:
        return {normalize_identifier(p) for p in self.allowed_plugins if p.strip()}

    @property
    def normalized_blocked_plugins(self) -> set[str]:
        return {normalize_identifier(p) for p in self.blocked_plugins if p.strip()}


class AgentModelConfig(BaseModel):
    """Model settings nested inside the agent runtime config."""

    model_config = ConfigDict(extra='ignore', populate_by_name=True)

    temperature: float = 0
    mcp_servers: list[McpServerConfig] | None = Field(
        default=None,
        validation_alias=AliasChoices('mcp_servers', 'mcpServers'),
    )


class AgentRuntimeConfig(BaseModel):
    """Prompt + model settings for one agent build."""

    model_config = ConfigDict(extra='ignore')

    prompt: str
    config: AgentModelConfig = Field(default_factory=AgentModelConfig)

    @property
    def temperature(self) -> float:
        return self.config.temperature
