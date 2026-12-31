"""Clock port.

Feature logic never calls ``datetime.now()`` — it asks the clock. Tests swap in
a fake clock instead of sleeping.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol


class Clock(Protocol):
    """Source of "now", monotonic elapsed time, and sleeping."""

    def utcnow(self) -> datetime:
        """Current time, always timezone-aware UTC."""

    def monotonic(self) -> float:
        """Monotonic seconds, for latency measurement (immune to clock skew)."""

    async def sleep(self, seconds: float) -> None:
        """Awaitable sleep."""
