"""Contract suite for the ``Clock`` port.

CLAUDE.md: *every port has an in-memory/fake implementation **and** a shared
contract-test suite parameterized over all implementations*. Everything here is
the port's observable behaviour (``ports/clock.py``) — nothing about how a
particular implementation arrives at "now".

The point is drift: a clock that hands back a naive datetime, or one whose
``monotonic()`` can go backwards, breaks every window and latency figure in the
application while every unit test that uses the other clock still passes.
"""

from __future__ import annotations

from datetime import timedelta

from agent_a2a.ports.clock import Clock


async def test_utcnow_is_an_aware_utc_instant(clock: Clock) -> None:
    """A naive datetime would be read as local time by every consumer."""
    moment = clock.utcnow()
    assert moment.tzinfo is not None
    assert moment.utcoffset() == timedelta(0)


async def test_monotonic_never_goes_backwards(clock: Clock) -> None:
    """Latency is a difference of readings, so a backwards jump is a bug."""
    readings = [clock.monotonic() for _ in range(25)]
    assert readings == sorted(readings)


async def test_sleep_moves_the_clock_forward(clock: Clock) -> None:
    """Awaiting a sleep advances time by at least what was asked for."""
    before = clock.monotonic()
    await clock.sleep(0.01)
    after = clock.monotonic()
    assert after - before >= 0.005


async def test_reading_now_twice_never_rewinds(clock: Clock) -> None:
    """Both readings describe one clock, so neither may go backwards."""
    first_moment = clock.utcnow()
    first_ticks = clock.monotonic()
    second_ticks = clock.monotonic()
    second_moment = clock.utcnow()

    assert second_moment >= first_moment
    assert second_ticks >= first_ticks
