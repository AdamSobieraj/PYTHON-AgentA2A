"""Pure query/aggregation rules for RAG metrics records.

CLAUDE.md puts business logic in ``domain/``: filtering a metrics list, paging
it, and reducing rows to statistics are rules, not storage concerns. Every
repository adapter (in-memory fake, JSONL file, Postgres) applies *these*
functions, so ``tests/contracts/`` can hold them all to one expectation set and
a swap between implementations cannot change observable behaviour.

Nothing here imports infrastructure.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

from agent_a2a.schemas.metrics import MetricsQuery, MetricsStats

#: A stored record as it leaves the adapter: already JSON-serialisable.
Record = dict[str, Any]

#: Equality filters each record kind supports, keyed by the table name the
#: adapters use. A filter on a field the record does not carry is ignored by
#: every implementation alike, so swapping a backend cannot change what a
#: filtered list returns (CLAUDE.md: one observable behaviour per port).
RETRIEVAL_FILTERS: tuple[str, ...] = ('collection_name', 'strategy')
GENERATION_FILTERS: tuple[str, ...] = ()
CHUNKING_FILTERS: tuple[str, ...] = ('experiment_id', 'strategy')
COST_FILTERS: tuple[str, ...] = ('section', 'model')

#: Table name → its equality filters. Tables not listed accept no equality filter.
FILTERS: dict[str, tuple[str, ...]] = {
    'retrieval': RETRIEVAL_FILTERS,
    'generation': GENERATION_FILTERS,
    'chunking': CHUNKING_FILTERS,
    'chunking_manual': CHUNKING_FILTERS,
    'cost': COST_FILTERS,
    'full': (),
}

#: Largest page ``MetricsQuery`` accepts — also the scan bound for aggregates,
#: which describe a whole window and must not be truncated by a caller's page.
MAX_SCAN_LIMIT = 1000


def matches(
    record: Record, query: MetricsQuery, fields: tuple[str, ...], *, now: datetime
) -> bool:
    """Whether one stored record satisfies the query's equality filters.

    ``fields`` names the filters this record kind can carry; anything else the
    query asks for does not apply to it.

    ``hours`` is a window over the record timestamp, not an equality filter: a
    record with no usable timestamp never matches a time-bounded query.

    ``now`` is passed in rather than read here: "now" comes from the Clock port,
    so a fake clock makes the window deterministic instead of wall-clock-dependent.
    """
    for field_name in fields:
        wanted = getattr(query, field_name, None)
        if wanted is not None and record.get(field_name) != wanted:
            return False
    return query.hours is None or _within_hours(record, query.hours, now)


def _within_hours(record: Record, hours: int, now: datetime) -> bool:
    stamp = record.get('timestamp')
    if not isinstance(stamp, str) or not stamp:
        return False
    try:
        parsed = datetime.fromisoformat(stamp)
    except ValueError:
        return False
    if parsed.tzinfo is None:
        # Time is always stored UTC; a naive stamp is read as UTC, never local.
        parsed = parsed.replace(tzinfo=UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    cutoff = now.timestamp() - hours * 3600
    return parsed.timestamp() >= cutoff


def select(
    records: list[Record],
    query: MetricsQuery,
    fields: tuple[str, ...],
    *,
    now: datetime,
) -> list[Record]:
    """Filter, sort newest-first, then page.

    Ordering and paging are part of the port's contract, so they are decided
    here rather than differently by each adapter. Rows sharing a timestamp are
    ordered by their id as well, so paging through a window cannot show the same
    record twice or drop one between pages.
    """
    rows = [record for record in records if matches(record, query, fields, now=now)]
    rows.sort(key=_sort_key, reverse=True)
    start = query.offset
    return rows[start : start + query.limit]


def find_by_id(records: list[Record], record_id: int) -> Record | None:
    """The one record whose id is ``record_id``, or ``None``."""
    for record in records:
        if record.get('id') == record_id:
            return record
    return None


def _sort_key(record: Record) -> tuple[str, int]:
    stamp = record.get('timestamp')
    identifier = record.get('id')
    return (
        stamp if isinstance(stamp, str) else str(stamp or ''),
        identifier if isinstance(identifier, int) else 0,
    )


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile of an already-sorted-agnostic sample."""
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * p
    lower = int(k)
    upper = min(lower + 1, len(ordered) - 1)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - k) + ordered[upper] * (k - lower)


def aggregate_retrieval(rows: Sequence[BaseModel]) -> MetricsStats:
    """Reduce retrieval rows to the published statistics shape.

    An empty window is a valid answer (``MetricsStats()``), not an error: the
    endpoint documents an empty state rather than a 404.
    """
    if not rows:
        return MetricsStats()
    records = [row_of(row) for row in rows]
    latencies = [float(row['latency_ms']) for row in records]
    scores = [float(row['avg_score']) for row in records]
    results = [int(row['num_results']) for row in records]
    return MetricsStats(
        total_queries=len(records),
        avg_latency_ms=sum(latencies) / len(latencies),
        p50_latency_ms=percentile(latencies, 0.5),
        p95_latency_ms=percentile(latencies, 0.95),
        p99_latency_ms=percentile(latencies, 0.99),
        avg_score=sum(scores) / len(scores),
        avg_results=sum(results) / len(results),
        queries_no_results=sum(1 for result in results if result == 0),
    )


def row_of(metrics: BaseModel) -> Record:
    """JSON-serialisable view of a record, as storage holds it.

    Every stored record is a pydantic contract from ``schemas/``, so this is the
    one place a contract is turned into the mapping an adapter persists.
    """
    return metrics.model_dump(mode='json')


def rows_of[M: BaseModel](model: type[M], records: Sequence[Record]) -> list[M]:
    """Validate stored mappings back into their published read contract.

    CLAUDE.md: *no raw dicts crossing layer boundaries.* Storage keeps mappings;
    the port boundary is where they become typed rows, so a malformed or
    hand-edited record fails here — once — rather than deep inside a feature.
    """
    return [model.model_validate(record) for record in records]
