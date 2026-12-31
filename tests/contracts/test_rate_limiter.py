"""Contract suite for the ``RateLimiter`` port.

CLAUDE.md: *"Rate limiting on public endpoints (adapter-backed: Redis or
gateway)"* — behind ``ports/ratelimit.py``, so the application never imports a
vendor. These are the port's expectations, and they run against every
implementation the tier knows about (``tests/contracts/conftest.py``): a shared
adapter added later joins the same suite by adding one line there.

What this catches is the failure mode the e2e tier cannot: a limiter that stops
counting, counts per process rather than per key, or forgets the window.
"""

from __future__ import annotations

from agent_a2a.ports.ratelimit import RateLimiter
from tests.fakes import FixedClock


def test_a_caller_within_its_budget_is_allowed(rate_limiter: RateLimiter) -> None:
    """The first ``limit`` calls in a window are all allowed."""
    decisions = [
        rate_limiter.hit('client-a', limit=3, window_seconds=60) for _ in range(3)
    ]
    assert all(decision.allowed for decision in decisions)


def test_the_caller_over_its_budget_is_refused(rate_limiter: RateLimiter) -> None:
    """The call past the budget is the one that is refused."""
    for _ in range(3):
        rate_limiter.hit('client-a', limit=3, window_seconds=60)
    assert rate_limiter.hit('client-a', limit=3, window_seconds=60).allowed is False


def test_remaining_counts_down_and_never_goes_negative(
    rate_limiter: RateLimiter,
) -> None:
    """``remaining`` is the budget left, floored at zero."""
    seen = [
        rate_limiter.hit('client-a', limit=3, window_seconds=60).remaining
        for _ in range(5)
    ]
    assert seen[:3] == [2, 1, 0]
    assert all(value >= 0 for value in seen)


def test_a_refusal_says_how_long_to_wait(rate_limiter: RateLimiter) -> None:
    """A 429 without ``Retry-After`` leaves the client guessing."""
    for _ in range(3):
        rate_limiter.hit('client-a', limit=3, window_seconds=60)
    refused = rate_limiter.hit('client-a', limit=3, window_seconds=60)
    assert refused.retry_after >= 1


def test_allowed_calls_do_not_carry_a_wait(rate_limiter: RateLimiter) -> None:
    """``Retry-After`` on an allowed call would make clients back off anyway."""
    decision = rate_limiter.hit('client-a', limit=3, window_seconds=60)
    assert decision.allowed is True
    assert decision.retry_after == 0


def test_one_client_is_throttled_without_throttling_another(
    rate_limiter: RateLimiter,
) -> None:
    """The budget is keyed by identity, not shared across callers."""
    for _ in range(3):
        rate_limiter.hit('client-a', limit=3, window_seconds=60)

    assert rate_limiter.hit('client-a', limit=3, window_seconds=60).allowed is False
    assert rate_limiter.hit('client-b', limit=3, window_seconds=60).allowed is True


def test_the_budget_refills_once_the_window_closes(
    rate_limiter: RateLimiter, fixed_clock: FixedClock
) -> None:
    """A fixed window refills; a limiter that never does is a permanent ban."""
    for _ in range(3):
        rate_limiter.hit('client-a', limit=3, window_seconds=60)
    assert rate_limiter.hit('client-a', limit=3, window_seconds=60).allowed is False

    # The window is closed by moving the clock the limiter reads, never by
    # waiting for it (CLAUDE.md bans sleep-based waiting).
    fixed_clock.advance(61)
    assert rate_limiter.hit('client-a', limit=3, window_seconds=60).allowed is True
