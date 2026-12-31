"""Contract suite for the ``MetricsRepository`` port.

CLAUDE.md: *every port has an in-memory/fake implementation **and** a shared
contract-test suite parameterized over all implementations*. Everything asserted
here is the port's observable behaviour (``ports/metrics.py``) — nothing about
how a particular backend stores it. The same expectations run against the
in-memory implementation and against the file adapter, and against Postgres
behind the Testcontainers tier (``tests/containers.py``).

The point of the tier is drift: if an adapter starts filtering, ordering, paging
or aggregating differently from the rest, this suite goes red rather than a
user noticing a discrepancy in the dashboard.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pytest

from agent_a2a.schemas.metrics import (
    ChunkingRunMetrics,
    CostMetrics,
    FullRAGMetrics,
    GenerationMetrics,
    MetricsQuery,
    MetricsStats,
    RetrievalMetrics,
)
from tests.fakes import FIXED_NOW


def _retrieval(**overrides: Any) -> RetrievalMetrics:
    payload: dict[str, Any] = {
        'query': 'what is a port',
        'collection_name': 'docs',
        'num_results': 3,
        'top_scores': [0.9, 0.8],
        'avg_score': 0.85,
        'latency_ms': 120,
    }
    payload.update(overrides)
    return RetrievalMetrics(**payload)


def _at(hours_ago: int) -> datetime:
    """A timestamp relative to the clock every implementation is given."""
    return FIXED_NOW - timedelta(hours=hours_ago)


# --- lifecycle ------------------------------------------------------------------------


def test_test_connection_reports_a_usable_store(repository: Any) -> None:
    assert repository.test_connection() is True


def test_close_is_idempotent(repository: Any) -> None:
    repository.close()
    repository.close()


def test_initialize_schema_is_idempotent(repository: Any) -> None:
    repository.initialize_schema()
    repository.initialize_schema()


# --- writes ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('method', 'record'),
    [
        ('insert_retrieval_metrics', lambda: _retrieval()),
        (
            'insert_generation_metrics',
            lambda: GenerationMetrics(query='q', answer='a', latency_ms=5),
        ),
        ('insert_cost_metrics', lambda: CostMetrics(model='m', section='answer')),
        (
            'insert_chunking_metrics',
            lambda: ChunkingRunMetrics(
                experiment_id='E1', strategy='fixed', source='docs'
            ),
        ),
        (
            'insert_chunking_metrics_manual',
            lambda: ChunkingRunMetrics(
                experiment_id='E5', strategy='fixed', source='docs'
            ),
        ),
    ],
)
def test_write_returns_a_known_id_or_says_so(
    repository: Any, method: str, record: Any
) -> None:
    """The port returns ``int | None`` — an id when the backend has one, else None.

    What it may *not* do is invent an id (a negative sentinel, a bool, a string)
    or raise for a valid record.
    """
    stored = getattr(repository, method)(record())
    assert stored is None or (isinstance(stored, int) and not isinstance(stored, bool))


def test_full_record_is_readable_as_its_phases(repository: Any) -> None:
    """``insert_full_metrics`` is a derived view: queries read the phases."""
    repository.insert_full_metrics(
        FullRAGMetrics(
            retrieval=_retrieval(),
            generation=GenerationMetrics(
                query='what is a port', answer='a port', latency_ms=9
            ),
        )
    )
    assert len(repository.get_retrieval_metrics(MetricsQuery())) == 1
    assert len(repository.get_generation_metrics(MetricsQuery())) == 1


# --- reads ----------------------------------------------------------------------------


def test_read_of_an_empty_store_is_empty(repository: Any) -> None:
    """An empty window is a documented empty state, not an error."""
    for reader in (
        repository.get_retrieval_metrics,
        repository.get_generation_metrics,
        repository.get_chunking_metrics,
        repository.get_chunking_metrics_manual,
        repository.get_cost_metrics,
    ):
        assert reader(MetricsQuery()) == []


def test_read_types_do_not_cross_contaminate(repository: Any) -> None:
    repository.insert_retrieval_metrics(_retrieval())
    repository.insert_generation_metrics(GenerationMetrics(query='q', answer='a'))
    repository.insert_chunking_metrics(
        ChunkingRunMetrics(experiment_id='E1', strategy='fixed', source='docs')
    )
    repository.insert_chunking_metrics_manual(
        ChunkingRunMetrics(experiment_id='E1', strategy='fixed', source='docs')
    )
    repository.insert_cost_metrics(CostMetrics(model='m', section='answer'))

    assert len(repository.get_retrieval_metrics(MetricsQuery())) == 1
    assert len(repository.get_generation_metrics(MetricsQuery())) == 1
    assert len(repository.get_chunking_metrics(MetricsQuery())) == 1
    assert len(repository.get_chunking_metrics_manual(MetricsQuery())) == 1
    assert len(repository.get_cost_metrics(MetricsQuery())) == 1


def test_writes_are_durable_across_reads(repository: Any) -> None:
    for index in range(3):
        repository.insert_retrieval_metrics(_retrieval(num_results=index))

    rows = repository.get_retrieval_metrics(MetricsQuery(limit=10))
    assert len(rows) == 3
    assert {row.query for row in rows} == {'what is a port'}


# --- query semantics ------------------------------------------------------------------


def test_collection_name_filter(repository: Any) -> None:
    repository.insert_retrieval_metrics(_retrieval(collection_name='docs'))
    repository.insert_retrieval_metrics(_retrieval(collection_name='other'))

    rows = repository.get_retrieval_metrics(MetricsQuery(collection_name='docs'))
    assert [row.collection_name for row in rows] == ['docs']


def test_strategy_filter(repository: Any) -> None:
    repository.insert_retrieval_metrics(_retrieval(strategy='dense'))
    repository.insert_retrieval_metrics(_retrieval(strategy='hybrid'))

    rows = repository.get_retrieval_metrics(MetricsQuery(strategy='hybrid'))
    assert [row.strategy for row in rows] == ['hybrid']


def test_model_and_section_filters_apply_to_cost_rows(repository: Any) -> None:
    repository.insert_cost_metrics(CostMetrics(model='gpt-x', section='answer'))
    repository.insert_cost_metrics(CostMetrics(model='gpt-y', section='answer'))
    repository.insert_cost_metrics(CostMetrics(model='gpt-x', section='rerank'))

    assert len(repository.get_cost_metrics(MetricsQuery(model='gpt-y'))) == 1
    assert len(repository.get_cost_metrics(MetricsQuery(section='rerank'))) == 1
    assert len(repository.get_cost_metrics(MetricsQuery(model='gpt-x'))) == 2


def test_hours_window_excludes_older_records(repository: Any) -> None:
    """``hours`` is a window over the record timestamp, applied at the store."""
    repository.insert_retrieval_metrics(_retrieval(timestamp=_at(0)))
    repository.insert_retrieval_metrics(_retrieval(timestamp=_at(48)))

    assert len(repository.get_retrieval_metrics(MetricsQuery(hours=1))) == 1
    assert len(repository.get_retrieval_metrics(MetricsQuery(hours=47))) == 1
    assert len(repository.get_retrieval_metrics(MetricsQuery(hours=72))) == 2


def test_rows_are_ordered_newest_first(repository: Any) -> None:
    """Stable sort is part of the contract: pagination depends on it."""
    for hours_ago in (0, 6, 12, 18):
        repository.insert_retrieval_metrics(_retrieval(timestamp=_at(hours_ago)))

    stamps = [
        str(row.timestamp) for row in repository.get_retrieval_metrics(MetricsQuery())
    ]
    assert stamps == sorted(stamps, reverse=True)


def test_paging_is_applied_at_the_store(repository: Any) -> None:
    for index in range(5):
        repository.insert_retrieval_metrics(_retrieval(num_results=index))

    first = repository.get_retrieval_metrics(MetricsQuery(limit=2, offset=0))
    second = repository.get_retrieval_metrics(MetricsQuery(limit=2, offset=2))
    assert len(first) == 2
    assert len(second) == 2
    assert {row.num_results for row in first}.isdisjoint(
        {row.num_results for row in second}
    )


def test_paging_past_the_end_is_empty(repository: Any) -> None:
    repository.insert_retrieval_metrics(_retrieval())
    assert repository.get_retrieval_metrics(MetricsQuery(offset=50)) == []


def test_schema_rejects_an_unknown_retrieval_strategy(repository: Any) -> None:
    """The contract is validated at the boundary, before it can reach a store."""
    payload: dict[str, Any] = {
        'query': 'q',
        'collection_name': 'docs',
        'strategy': 'magic',
    }
    with pytest.raises(ValueError, match='Unknown retrieval strategy'):
        RetrievalMetrics.model_validate(payload)


# --- aggregation ----------------------------------------------------------------------


def test_aggregate_of_an_empty_window_is_zeroed(repository: Any) -> None:
    stats = repository.get_aggregated_stats(MetricsQuery())
    assert stats == MetricsStats()
    assert stats.total_queries == 0


def test_aggregate_counts_the_whole_window_not_one_page(repository: Any) -> None:
    for index in range(12):
        repository.insert_retrieval_metrics(_retrieval(latency_ms=100 + index))

    stats = repository.get_aggregated_stats(MetricsQuery(limit=1))
    assert stats.total_queries == 12
    assert stats.avg_latency_ms == pytest.approx(105.5)


def test_aggregate_counts_queries_with_no_results(repository: Any) -> None:
    repository.insert_retrieval_metrics(_retrieval(num_results=0))
    repository.insert_retrieval_metrics(_retrieval(num_results=4))

    stats = repository.get_aggregated_stats(MetricsQuery())
    assert stats.total_queries == 2
    assert stats.queries_no_results == 1
    assert stats.avg_results == pytest.approx(2.0)
    assert stats.p95_latency_ms >= stats.p50_latency_ms >= 0.0


def test_aggregate_respects_the_query_filters(repository: Any) -> None:
    repository.insert_retrieval_metrics(_retrieval(collection_name='docs'))
    repository.insert_retrieval_metrics(_retrieval(collection_name='other'))

    stats = repository.get_aggregated_stats(MetricsQuery(collection_name='docs'))
    assert stats.total_queries == 1


# --- point lookups --------------------------------------------------------------------


def test_a_record_can_be_looked_up_by_id(repository: Any) -> None:
    """A point lookup finds any record, not merely the newest one."""
    for index in range(3):
        repository.insert_retrieval_metrics(_retrieval(num_results=index))

    rows = repository.get_retrieval_metrics(MetricsQuery(limit=3))
    ids = [row.id for row in rows if row.id is not None]
    assert len(ids) == 3
    for row in rows:
        found = repository.get_retrieval_metrics_by_id(row.id or -1)
        assert found is not None
        assert found.num_results == row.num_results


def test_looking_up_an_unknown_id_finds_nothing(repository: Any) -> None:
    assert repository.get_retrieval_metrics_by_id(4242) is None


# --- ordering and paging stability-----------------------------------------------------


def test_paging_is_stable_when_timestamps_tie(repository: Any) -> None:
    """Rows sharing a timestamp are still ordered, so no page drops or repeats one.

    Ordering by the timestamp alone leaves ties in whatever order the store
    happens to return them, which shuffles records between pages as the table
    grows.
    """
    same_instant = FIXED_NOW
    for index in range(6):
        repository.insert_retrieval_metrics(
            _retrieval(num_results=index, timestamp=same_instant)
        )

    first_page = repository.get_retrieval_metrics(MetricsQuery(limit=2, offset=0))
    second_page = repository.get_retrieval_metrics(MetricsQuery(limit=2, offset=2))
    third_page = repository.get_retrieval_metrics(MetricsQuery(limit=2, offset=4))

    seen = [row.num_results for row in (*first_page, *second_page, *third_page)]
    assert sorted(seen) == list(range(6))


# --- window boundary-------------------------------------------------------------------


def test_the_window_boundary_is_inclusive(repository: Any) -> None:
    """A record exactly ``hours`` old is still inside the window.

    The bound is ``>=``, matching the domain rule every implementation applies;
    an exclusive bound would drop the oldest record of a window.
    """
    repository.insert_retrieval_metrics(_retrieval(timestamp=_at(1)))
    repository.insert_retrieval_metrics(_retrieval(timestamp=_at(25)))

    assert len(repository.get_retrieval_metrics(MetricsQuery(hours=1))) == 1
    assert len(repository.get_retrieval_metrics(MetricsQuery(hours=24))) == 1


# --- filter parity---------------------------------------------------------------------


def test_a_filter_the_record_kind_cannot_carry_is_ignored(repository: Any) -> None:
    """A generation record has no collection, so filtering by one keeps them all.

    The same query against a retrieval table narrows the rows; against a table
    that cannot carry the field it must not silently return nothing. Every
    implementation answers identically, or the swap is observable.
    """
    repository.insert_generation_metrics(GenerationMetrics(query='q', answer='a'))
    repository.insert_generation_metrics(GenerationMetrics(query='q', answer='b'))

    assert len(repository.get_generation_metrics(MetricsQuery())) == 2
    assert (
        len(repository.get_generation_metrics(MetricsQuery(collection_name='x'))) == 2
    )


def test_cost_metadata_survives_a_round_trip(repository: Any) -> None:
    """A mapping field is storable and readable, whatever the backend calls JSON."""
    repository.insert_cost_metrics(
        CostMetrics(model='m', section='answer', metadata={'env': 'test'})
    )
    rows = repository.get_cost_metrics(MetricsQuery())
    assert len(rows) == 1
    assert rows[0].metadata == {'env': 'test'}
