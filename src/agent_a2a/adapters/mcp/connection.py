"""Translate the neutral MCP contract into vendor connection parameters.

This is the only module that knows ``google-adk`` and ``mcp`` connection types.
Swapping the MCP client library means changing this file and nothing else.
"""

from __future__ import annotations

from typing import Any

from google.adk.tools.mcp_tool.mcp_session_manager import (
    SseConnectionParams,
    StdioConnectionParams,
    StreamableHTTPConnectionParams,
)
from mcp import StdioServerParameters

from agent_a2a.domain.errors import ValidationError
from agent_a2a.schemas.mcp import McpServerConfig

_TRANSPORTS_STREAMABLE = {'streamable_http', 'streamablehttp'}


def build_connection_params(
    config: McpServerConfig,
) -> StreamableHTTPConnectionParams | SseConnectionParams | StdioConnectionParams:
    """Build the vendor connection params for one server config."""
    transport = config.normalized_transport

    if transport in _TRANSPORTS_STREAMABLE:
        _require_url(config)
        return StreamableHTTPConnectionParams(
            url=config.url,
            headers=config.headers,
            timeout=config.timeout,
            sse_read_timeout=config.sse_read_timeout,
            terminate_on_close=config.terminate_on_close,
        )

    if transport == 'sse':
        _require_url(config)
        return SseConnectionParams(
            url=config.url,
            headers=config.headers,
            timeout=config.timeout,
            sse_read_timeout=config.sse_read_timeout,
        )

    if transport == 'stdio':
        if not config.command:
            raise ValidationError(
                f"MCP server '{config.resolved_name}' "
                'requires a command for stdio transport.'
            )
        return StdioConnectionParams(
            server_params=StdioServerParameters(
                command=config.command,
                args=config.args,
                env=config.env,
                cwd=config.cwd,
                encoding=config.encoding,
                encoding_error_handler=config.encoding_error_handler,
            ),
            timeout=config.timeout,
        )

    raise ValidationError(
        f"MCP server '{config.resolved_name}' uses unsupported transport "
        f"'{config.transport}'."
    )


def _require_url(config: McpServerConfig) -> None:
    if not config.url:
        raise ValidationError(
            f"MCP server '{config.resolved_name}' requires a url for its transport."
        )
    if '${' in config.url or '$' in config.url:
        raise ValidationError(
            f"MCP server '{config.resolved_name}' has an unresolved url value: "
            f'{config.url!r}'
        )


def build_toolset(config: McpServerConfig, connection_params: Any) -> Any:
    """Build the ADK toolset for one configured server."""
    from google.adk.tools.mcp_tool.mcp_toolset import McpToolset

    return McpToolset(connection_params=connection_params)


class GoogleAdkConnectionParams:
    """Callable adapter satisfying :class:`agent_a2a.ports.mcp`."""

    def __call__(self, config: McpServerConfig) -> Any:
        return build_connection_params(config)
