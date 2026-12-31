"""System clock adapter."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime


class SystemClock:
    """Real wall clock. The only adapter allowed to call ``datetime.now()``."""

    def utcnow(self) -> datetime:
        return datetime.now(UTC)

    def monotonic(self) -> float:
        return (
            asyncio.get_event_loop().time()
            if _loop_running()
            else _fallback_monotonic()
        )

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


def _loop_running() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _fallback_monotonic() -> float:
    import time

    return time.monotonic()
