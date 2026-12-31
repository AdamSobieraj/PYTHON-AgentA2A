"""No-op tracer — used when tracing is disabled.

Every port has a null implementation so callers never branch on "is tracing on".
"""

from __future__ import annotations

from typing import Any

from agent_a2a.ports.tracing import Span


class _NullSpan:
    def __init__(self, trace_id: str | None = None) -> None:
        self._trace_id = trace_id

    @property
    def trace_id(self) -> str | None:
        return self._trace_id

    def set_input(self, value: Any) -> None:
        return None

    def set_output(self, value: Any) -> None:
        return None

    def set_metadata(self, value: dict[str, Any]) -> None:
        return None

    def end(self) -> None:
        return None


class NoopTracer:
    """Discards every span."""

    def enabled(self) -> bool:
        return False

    def new_trace_id(self, seed: str | None = None) -> str | None:
        return None

    def start_span(self, name: str, *, trace_id: str | None = None) -> Span:
        return _NullSpan(trace_id)
