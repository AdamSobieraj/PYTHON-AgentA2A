"""Pure resolution of the upstream MCP server list.

No environment reads and no vendor imports happen here: the composition root
passes the configured fallback URLs in, and the caller receives plain
:class:`~agent_a2a.schemas.mcp.McpServerConfig` contracts.
"""

from __future__ import annotations

from collections.abc import Sequence

from agent_a2a.schemas.mcp import AgentRuntimeConfig, McpServerConfig


def _server_from_url(name: str, url: str | None) -> McpServerConfig | None:
    if not url or not url.strip():
        return None
    return McpServerConfig(name=name, url=url.strip())


def resolve_mcp_servers(
    runtime_config: AgentRuntimeConfig,
    *,
    internal_mcp_url: str | None = None,
    atlassian_mcp_url: str | None = None,
) -> list[McpServerConfig]:
    """Return the servers the agent should connect to.

    An explicit ``mcp_servers`` list in the runtime config wins — including an
    empty one, which means "connect to nothing". Only when the config omits the
    key at all do the configured fallback URLs apply.
    """
    declared = runtime_config.config.mcp_servers
    if declared is not None:
        return [server for server in declared if server.enabled]

    fallbacks: Sequence[tuple[str, str | None]] = (
        ('internal', internal_mcp_url),
        ('atlassian', atlassian_mcp_url),
    )
    servers = [
        server
        for server in (_server_from_url(name, url) for name, url in fallbacks)
        if server is not None
    ]
    return list(servers)


__all__ = ['resolve_mcp_servers']
