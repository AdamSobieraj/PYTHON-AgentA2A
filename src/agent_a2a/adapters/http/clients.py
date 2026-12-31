"""``httpx`` implementation of the outbound HTTP port.

This is the only module in the package tree that builds HTTP clients. Swapping
the HTTP stack means adding another implementation here and selecting it in
``bootstrap.py`` — no feature, router or schema changes.
"""

from __future__ import annotations

from typing import Any

import httpx


class HttpxTransport:
    """Builds and owns the two ``httpx`` clients a vendor SDK is given."""

    def __init__(self, *, verify: bool = True) -> None:
        self._sync = httpx.Client(verify=verify)
        self._async = httpx.AsyncClient(verify=verify)

    def sync_client(self) -> Any:
        return self._sync

    def async_client(self) -> Any:
        return self._async

    def close(self) -> None:
        self._sync.close()

    async def aclose(self) -> None:
        await self._async.aclose()
