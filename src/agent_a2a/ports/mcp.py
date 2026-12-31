"""MCP connection port.

Features describe *which* MCP servers they need (``schemas.mcp``); turning that
into vendor connection parameters is the adapter's job. Keeping the translation
behind this Protocol means swapping the MCP client library touches one file.
"""

from __future__ import annotations

from typing import Any, Protocol

from agent_a2a.schemas.mcp import McpServerConfig


class McpConnectionParamsProvider(Protocol):
    """Builds the vendor-specific connection parameters for one server config."""

    def __call__(self, config: McpServerConfig) -> Any:
        """Return an opaque vendor connection-params object."""
