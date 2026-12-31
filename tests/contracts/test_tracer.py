"""Contract suite for the ``Tracer`` port.

CLAUDE.md keeps the tracing vendor behind ``ports/tracing.py`` so features never
import an SDK. These are the port's expectations; they run against every
implementation the tier declares (``tests/contracts/conftest.py``), and against
the Langfuse backend under the ``live`` marker, where it makes real calls.

The failure this suite exists for: a feature that traces only when tracing is on,
or that reads ``trace_id`` off a span the null implementation never gave it.
"""

from __future__ import annotations

from agent_a2a.ports.tracing import Tracer


def test_enabled_reports_whether_tracing_is_configured(tracer: Tracer) -> None:
    """``enabled()`` is a bool, so callers never branch on a vendor's type."""
    assert isinstance(tracer.enabled(), bool)


def test_a_span_can_be_opened_and_closed(tracer: Tracer) -> None:
    """Opening and ending a span is the whole point of the port."""
    span = tracer.start_span('turn')
    span.end()


def test_a_span_carries_the_trace_it_was_given(tracer: Tracer) -> None:
    """A span opened under a trace reports that trace back."""
    span = tracer.start_span('turn', trace_id='trace-42')
    assert span.trace_id == 'trace-42'
    span.end()


def test_a_trace_id_can_be_derived_from_a_seed(tracer: Tracer) -> None:
    """The same seed yields the same id, so a retry joins the original trace."""
    first = tracer.new_trace_id(seed='session-1')
    second = tracer.new_trace_id(seed='session-1')
    assert first == second


def test_a_seedless_trace_id_is_still_usable(tracer: Tracer) -> None:
    """No seed means no correlation to honour, but the id must not blow up."""
    assert tracer.new_trace_id() is None or isinstance(tracer.new_trace_id(), str)


def test_every_span_field_accepts_an_arbitrary_payload(tracer: Tracer) -> None:
    """Input, output and metadata are recorded, whatever their shape."""
    span = tracer.start_span('turn', trace_id='trace-7')
    span.set_input({'query': 'what is a port'})
    span.set_output(['answer'])
    span.set_metadata({'tenant': 'tenant-a'})
    span.end()


def test_the_null_tracer_discards_rather_than_raises(tracer: Tracer) -> None:
    """A disabled tracer must be inert, never a second failure mode.

    Tracing is best-effort: a caller wraps it in ``try`` at best, and a port
    whose null implementation raises on the ordinary path is not inert.
    """
    if tracer.enabled():
        # A real backend is exercised under the ``live`` marker; this expectation
        # is about the implementation used when tracing is switched off.
        return
    span = tracer.start_span('turn', trace_id='trace-9')
    span.set_input('x')
    span.set_output('y')
    span.set_metadata({'a': 1})
    span.end()


def test_span_end_is_safe_to_call_more_than_once(tracer: Tracer) -> None:
    """Teardown paths double-end spans; that must not raise."""
    span = tracer.start_span('turn')
    span.end()
    span.end()
