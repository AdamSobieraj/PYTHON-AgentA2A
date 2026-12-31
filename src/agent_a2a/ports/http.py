"""Outbound HTTP port.

Some vendor SDKs ask for an HTTP client on construction (LangChain's
``ChatOpenAI`` takes ``http_client``/``http_async_client``). Which client that
is — TLS verification, proxy, timeout, connection pool — is a delivery
decision, so it is built in ``adapters/http/`` and handed over here rather than
constructed inside feature logic.

A vendor client object is typed ``Any`` on purpose. ``ports/`` may not import
infrastructure, so it cannot restate ``httpx.Client`` without breaking that
rule; the opaque alias below is where the trade-off is written down, once.
"""

from __future__ import annotations

from typing import Any, Protocol

#: An outbound HTTP client object belonging to a vendor SDK.
type VendorClient = Any


class HttpTransport(Protocol):
    """Supplies the HTTP clients a vendor SDK needs, and closes them."""

    def sync_client(self) -> VendorClient:
        """The synchronous client, for blocking vendor calls."""

    def async_client(self) -> VendorClient:
        """The asynchronous client, for coroutine vendor calls."""

    def close(self) -> None:
        """Release the synchronous client's connection pool."""

    async def aclose(self) -> None:
        """Release the asynchronous client's connection pool."""
