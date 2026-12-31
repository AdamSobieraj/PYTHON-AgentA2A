"""Ports: interface definitions only.

Zero infrastructure imports here — ``typing.Protocol`` plus ``schemas/``,
``domain/`` and stdlib types. Implementations live in ``adapters/`` and are
bound to the FastAPI ``Depends`` graph in ``bootstrap.py``.
"""

from agent_a2a.ports.clock import Clock
from agent_a2a.ports.http import HttpTransport
from agent_a2a.ports.mcp import McpConnectionParamsProvider
from agent_a2a.ports.metrics import MetricsRepository
from agent_a2a.ports.ratelimit import Decision, RateLimiter
from agent_a2a.ports.tracing import Span, Tracer

__all__ = [
    'Clock',
    'Decision',
    'HttpTransport',
    'McpConnectionParamsProvider',
    'MetricsRepository',
    'RateLimiter',
    'Span',
    'Tracer',
]
