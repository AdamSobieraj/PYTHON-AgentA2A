"""Rate-limiting adapters. Selected by configuration in ``bootstrap.py``."""

from agent_a2a.adapters.ratelimit.memory import InMemoryRateLimiter

__all__ = ['InMemoryRateLimiter']
