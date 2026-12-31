"""Contract suite for the ``McpConnectionParamsProvider`` port.

The port's contract is narrow on purpose: a neutral ``McpServerConfig`` goes in,
an opaque vendor connection-params object comes out, and a config that cannot be
reached raises the *domain* validation error rather than a vendor's.

Only implementations that honour that contract belong in
``tests/contracts/conftest.py::_mcp_params`` — a test double that returns an
opaque object for any input satisfies these expectations only vacuously, so it is
not listed there.
"""

from __future__ import annotations

from typing import Any

import pytest

from agent_a2a.domain.errors import ValidationError
from agent_a2a.ports.mcp import McpConnectionParamsProvider
from agent_a2a.schemas.mcp import McpServerConfig


def _config(**fields: Any) -> McpServerConfig:
    return McpServerConfig.model_validate({'name': 'docs', **fields})


def test_a_reachable_config_produces_connection_params(
    mcp_connection_params: McpConnectionParamsProvider,
) -> None:
    """The happy path returns something usable rather than ``None``."""
    params = mcp_connection_params(
        _config(transport='streamable_http', url='https://x')
    )
    assert params is not None


def test_an_unknown_transport_is_a_domain_error(
    mcp_connection_params: McpConnectionParamsProvider,
) -> None:
    """A typo in the config is reported as a domain error, not a vendor's."""
    with pytest.raises(ValidationError):
        mcp_connection_params(_config(transport='carrier-pigeon', url='https://x'))


def test_a_url_transport_without_a_url_is_a_domain_error(
    mcp_connection_params: McpConnectionParamsProvider,
) -> None:
    """``streamable_http`` and ``sse`` cannot be reached without a url."""
    for transport in ('streamable_http', 'sse'):
        with pytest.raises(ValidationError):
            mcp_connection_params(_config(transport=transport))


def test_an_unresolved_url_placeholder_is_a_domain_error(
    mcp_connection_params: McpConnectionParamsProvider,
) -> None:
    """An unsubstituted ``${VAR}`` is a misconfiguration, not a URL."""
    with pytest.raises(ValidationError):
        mcp_connection_params(
            _config(transport='streamable_http', url='http://${MCP_HOST}/mcp')
        )


def test_a_stdio_server_without_a_command_is_a_domain_error(
    mcp_connection_params: McpConnectionParamsProvider,
) -> None:
    """stdio needs a process to spawn; without one there is nothing to run."""
    with pytest.raises(ValidationError):
        mcp_connection_params(_config(transport='stdio'))
