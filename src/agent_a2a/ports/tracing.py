"""Tracing port.

Keeps the tracing vendor (Langfuse today) behind a boundary so features never
import an SDK.
"""

from __future__ import annotations

from typing import Any, Protocol


class Span(Protocol):
    """One unit of traced work."""

    @property
    def trace_id(self) -> str | None:
        """Correlation id shared by every span in one request."""

    def set_input(self, value: Any) -> None:
        """Record the request payload (masked by the observability layer)."""

    def set_output(self, value: Any) -> None:
        """Record the response payload (masked by the observability layer)."""

    def set_metadata(self, value: dict[str, Any]) -> None:
        """Attach structured metadata."""

    def end(self) -> None:
        """Finish the span."""


class Tracer(Protocol):
    """Boundary for trace emission."""

    def enabled(self) -> bool:
        """Whether tracing is configured and active."""

    def new_trace_id(self, seed: str | None = None) -> str | None:
        """Create a trace id, derived deterministically from ``seed`` when given."""

    def start_span(self, name: str, *, trace_id: str | None = None) -> Span:
        """Open a span under the given trace."""
