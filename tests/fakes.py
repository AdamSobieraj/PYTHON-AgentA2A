"""In-memory implementations of the ports, shared by every test tier.

Features are tested against these doubles; an adapter is only exercised by the
contract suite (``tests/contracts/``), which runs the same expectations against
the doubles and the real implementations.

The metrics fake is *not* redefined here: it is the adapter's in-memory
implementation (``adapters/db/metrics_memory.py``), re-exported so there is
exactly one thing that can drift.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, cast

from langgraph.graph.state import CompiledStateGraph

from agent_a2a.adapters.analytics.noop import NoopTracer
from agent_a2a.adapters.db.metrics_memory import InMemoryMetricsRepository
from agent_a2a.features.agent.service import AnalysisAgent
from agent_a2a.ports.ratelimit import Decision, RateLimiter
from agent_a2a.ports.tracing import Span
from agent_a2a.schemas.mcp import McpServerConfig

__all__ = [
    'CountingRateLimiter',
    'FixedClock',
    'InMemoryMetricsRepository',
    'NoopTracer',
    'RecordingTracer',
    'Span',
    'StaticMcpConnectionParams',
    'install_graph_double',
    'stub_trace_id',
]


#: The instant a default :class:`FixedClock` sits at. Tests that assert on a time
#: window anchor to this constant rather than to ``datetime.now()``, so a window
#: test is deterministic and identical in every tier.
FIXED_NOW: datetime = datetime(2024, 1, 1, tzinfo=UTC)


class FixedClock:
    """A clock that only moves when a test says so."""

    def __init__(self, now: datetime | None = None) -> None:
        self._now = now or FIXED_NOW
        self._elapsed = 0.0

    def advance(self, seconds: float) -> None:
        """Move the monotonic reading forward without waiting for it."""
        self._elapsed += seconds

    def utcnow(self) -> datetime:
        return self._now

    def monotonic(self) -> float:
        return self._elapsed

    async def sleep(self, seconds: float) -> None:
        self._elapsed += seconds
        await asyncio.sleep(0)


class CountingRateLimiter:
    """A spy around a real :class:`~agent_a2a.ports.ratelimit.RateLimiter`.

    It delegates every decision, so it honours the port's contract exactly — the
    contract tier runs the same suite against it and against the adapter — while
    recording what was asked of it, so a test can assert *who* was throttled and
    not only *that* something was.
    """

    def __init__(self, wrapped: RateLimiter) -> None:
        self._wrapped = wrapped
        self.calls: list[tuple[str, int, int]] = []

    def hit(self, key: str, *, limit: int, window_seconds: int) -> Decision:
        self.calls.append((key, limit, window_seconds))
        return self._wrapped.hit(key, limit=limit, window_seconds=window_seconds)

    @property
    def keys(self) -> list[str]:
        """Every client identity this limiter was asked about, in order."""
        return [call[0] for call in self.calls]


class _RecordingSpan:
    """A :class:`~agent_a2a.ports.tracing.Span` that keeps what it was given."""

    def __init__(self, name: str, trace_id: str | None) -> None:
        self.name = name
        self._trace_id = trace_id
        self.inputs: list[Any] = []
        self.outputs: list[Any] = []
        self.metadatas: list[dict[str, Any]] = []
        self.ended = False

    @property
    def trace_id(self) -> str | None:
        return self._trace_id

    def set_input(self, value: Any) -> None:
        self.inputs.append(value)

    def set_output(self, value: Any) -> None:
        self.outputs.append(value)

    def set_metadata(self, value: dict[str, Any]) -> None:
        self.metadatas.append(value)

    def end(self) -> None:
        self.ended = True


class RecordingTracer:
    """A :class:`~agent_a2a.ports.tracing.Tracer` that keeps every span.

    A fake, not a second vendor: it satisfies the port's contract so a feature
    can be tested for what it would emit without a tracing backend, and the
    contract tier holds it to the same expectations as the real adapters.
    """

    def __init__(self, *, enabled: bool = True) -> None:
        self._enabled = enabled
        self.spans: list[_RecordingSpan] = []
        self.trace_ids: list[str | None] = []

    def enabled(self) -> bool:
        return self._enabled

    def new_trace_id(self, seed: str | None = None) -> str | None:
        trace_id = f'trace-{seed}' if seed else f'trace-{len(self.trace_ids)}'
        self.trace_ids.append(trace_id)
        return trace_id

    def start_span(self, name: str, *, trace_id: str | None = None) -> Span:
        span = _RecordingSpan(name, trace_id)
        self.spans.append(span)
        return span


class StaticMcpConnectionParams:
    """Returns the same opaque object for every server config."""

    def __init__(self) -> None:
        self.calls: list[McpServerConfig] = []

    def __call__(self, config: McpServerConfig) -> Any:
        self.calls.append(config)
        return object()


def install_graph_double(agent: AnalysisAgent, graph: object) -> None:
    """Bind a stand-in for LangChain's compiled graph onto the agent.

    ``AnalysisAgent.graph`` is typed as LangChain's concrete
    ``CompiledStateGraph``, so every test that swaps in a double goes through
    this one typed seam instead of scattering ``type: ignore`` comments.
    """
    agent.graph = cast('CompiledStateGraph[Any, None, Any, Any]', graph)


def stub_trace_id(agent: AnalysisAgent, derive: Callable[[str], str | None]) -> None:
    """Pin how the agent derives its Langfuse trace id.

    ``create_langfuse_trace_id`` is a bound method and assigning over a method
    is what the type checker refuses, so the swap goes through ``setattr``.
    """
    setattr(agent, 'create_langfuse_trace_id', derive)  # noqa: B010 - method swap
