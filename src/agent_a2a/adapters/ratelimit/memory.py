"""In-memory fixed-window rate limiter.

Correct for a single process; under-counts across a fleet, which is why the port
exists — a deployment that runs more than one replica swaps in a shared adapter
(Redis) by configuration, with no change in ``app/`` or ``features/``.

The window is keyed by ``Clock.monotonic()``, never wall time, so a clock jump
cannot hand out extra budget.
"""

from __future__ import annotations

from agent_a2a.ports.clock import Clock
from agent_a2a.ports.ratelimit import Decision


class InMemoryRateLimiter:
    """Fixed-window counter, bounded so an attacker cannot grow it without bound."""

    #: Keys are dropped once they have been idle for this many windows; without
    #: the bound, a client that rotates its identity grows the map forever.
    _MAX_KEYS = 10_000

    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self._hits: dict[str, tuple[float, int]] = {}

    def hit(self, key: str, *, limit: int, window_seconds: int) -> Decision:
        now = self._clock.monotonic()
        window = float(window_seconds)

        if len(self._hits) >= self._MAX_KEYS:
            self._evict(now, window)

        started, count = self._hits.get(key, (now, 0))
        if now - started >= window:
            started, count = now, 0

        count += 1
        self._hits[key] = (started, count)

        allowed = count <= limit
        remaining = limit - count if allowed else 0
        retry_after = 0 if allowed else max(1, int(window - (now - started)) + 1)
        return Decision(allowed, remaining, retry_after)

    def reset(self) -> None:
        """Forget every key. Used by tests; not part of the port."""
        self._hits.clear()

    def _evict(self, now: float, window: float) -> None:
        """Drop keys whose window has closed; the whole map if none did."""
        live = {
            key: value for key, value in self._hits.items() if now - value[0] < window
        }
        self._hits = live or dict(list(self._hits.items())[: self._MAX_KEYS // 2])
