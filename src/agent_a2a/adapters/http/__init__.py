"""Outbound HTTP adapters: the only place an HTTP client is constructed."""

from agent_a2a.adapters.http.clients import HttpxTransport

__all__ = ['HttpxTransport']
