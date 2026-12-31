"""Langfuse tracing adapter.

The only module importing the Langfuse SDK. Vendor exceptions are translated to
domain errors here; features never see them.
"""

from __future__ import annotations

import hashlib
import uuid
from typing import Any

from agent_a2a.domain.errors import TransientError
from agent_a2a.ports.tracing import Span


class _LangfuseSpan:
    def __init__(self, span: Any, trace_id: str | None) -> None:
        self._span = span
        self._trace_id = trace_id

    @property
    def trace_id(self) -> str | None:
        return self._trace_id

    def set_input(self, value: Any) -> None:
        _safe(lambda: setattr(self._span, 'input', value), 'set input')

    def set_output(self, value: Any) -> None:
        _safe(lambda: setattr(self._span, 'output', value), 'set output')

    def set_metadata(self, value: dict[str, Any]) -> None:
        _safe(lambda: setattr(self._span, 'metadata', value), 'set metadata')

    def end(self) -> None:
        _safe(lambda: self._span.end(), 'end span')


def _safe(action: Any, what: str) -> None:
    """A tracing failure must never take down the request it observes."""
    try:
        action()
    except Exception:
        _safe.logger.warning('tracing.failed', what=what)  # type: ignore[attr-defined]


_safe.logger = None  # type: ignore[attr-defined]


class LangfuseTracer:
    """Emits spans to a Langfuse deployment."""

    def __init__(self, *, public_key: str, secret_key: str, host: str) -> None:
        self._public_key = public_key
        self._secret_key = secret_key
        self._host = host
        self._client: Any = None

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from langfuse import Langfuse

            self._client = Langfuse(
                public_key=self._public_key,
                secret_key=self._secret_key,
                host=self._host,
            )
        except Exception as exc:
            raise TransientError(f'Cannot initialise Langfuse client: {exc}') from exc
        return self._client

    def enabled(self) -> bool:
        return bool(self._public_key and self._secret_key)

    def new_trace_id(self, seed: str | None = None) -> str | None:
        if seed:
            digest = hashlib.sha256(seed.encode()).hexdigest()
            return str(uuid.UUID(digest[:32]))
        return uuid.uuid4().hex

    def start_span(self, name: str, *, trace_id: str | None = None) -> Span:
        client = self._ensure_client()
        span = client.start_span(
            name=name, trace_context={'trace_id': trace_id} if trace_id else None
        )
        return _LangfuseSpan(span, trace_id)
