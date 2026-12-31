"""Rate-limiting port.

CLAUDE.md: *"Rate limiting on public endpoints (adapter-backed: Redis or
gateway)."* The budget lives behind this Protocol so the application never
imports Redis or a vendor SDK; an in-memory adapter backs a single process and
a Redis-backed adapter backs a fleet.

Zero infrastructure imports here.
"""

from __future__ import annotations

from typing import Protocol


class RateLimiter(Protocol):
    """Fixed-window counter keyed by client identity."""

    def hit(self, key: str, *, limit: int, window_seconds: int) -> Decision:
        """Record one request from ``key`` and report whether it is allowed.

        ``Decision`` is returned even when the caller is allowed, because the
        ``Retry-After`` and remaining-budget headers must be set either way.
        """


class Decision:
    """Outcome of one budget check, carrying the headers to send back."""

    __slots__ = ('allowed', 'remaining', 'retry_after')

    def __init__(self, allowed: bool, remaining: int, retry_after: int) -> None:
        self.allowed = allowed
        self.remaining = max(remaining, 0)
        self.retry_after = retry_after

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f'Decision(allowed={self.allowed}, remaining={self.remaining}, '
            f'retry_after={self.retry_after})'
        )
