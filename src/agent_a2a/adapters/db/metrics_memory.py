"""In-memory metrics repository — the fake for tests and contract suites.

Every port has an in-memory implementation, and this is the one shared by the
unit, integration and contract tiers: filtering, ordering, paging and
aggregation all go through :mod:`agent_a2a.domain.metrics`, so the JSONL file
adapter and Postgres adapter are held to the same observable behaviour by
``tests/contracts/``. Deterministic, no I/O.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime

from agent_a2a.adapters.clock.system import SystemClock
from agent_a2a.domain import metrics as rules
from agent_a2a.ports.clock import Clock
from agent_a2a.schemas.metrics import (
    ChunkingMetricsRow,
    ChunkingRunMetrics,
    CostMetrics,
    CostMetricsRow,
    FullRAGMetrics,
    GenerationMetrics,
    GenerationMetricsRow,
    MetricsQuery,
    MetricsStats,
    RetrievalMetrics,
    RetrievalMetricsRow,
)

Record = rules.Record


class InMemoryMetricsRepository:
    """Stores records in dicts. Deterministic, no I/O."""

    def __init__(self, clock: Clock | None = None) -> None:
        # "Now" for the hours-window filter comes from the Clock port, never from
        # a wall-clock read inside the rules (CLAUDE.md).
        self._clock: Clock = clock or SystemClock()
        self._tables: dict[str, list[Record]] = defaultdict(list)
        self._next_id: dict[str, int] = defaultdict(int)
        self._closed = False

    # --- schema / connection ------------------------------------------------

    def initialize_schema(self) -> None:
        return None

    def test_connection(self) -> bool:
        return not self._closed

    # --- writes ----------------------------------------------------------------

    def _append(self, table: str, record: Record) -> int | None:
        self._next_id[table] += 1
        record['id'] = self._next_id[table]
        self._tables[table].append(record)
        assigned: int = record['id']
        return assigned

    def insert_retrieval_metrics(self, metrics: RetrievalMetrics) -> int | None:
        return self._append('retrieval', rules.row_of(metrics))

    def insert_generation_metrics(
        self,
        metrics: GenerationMetrics,
        *,
        retrieval_id: int | None = None,
    ) -> int | None:
        record = rules.row_of(metrics)
        record['retrieval_id'] = retrieval_id
        return self._append('generation', record)

    def insert_full_metrics(self, metrics: FullRAGMetrics) -> int | None:
        # A full record is a derived view: the rows a query reads are its
        # retrieval and generation phases, so the link columns are recorded too.
        retrieval_id = metrics.retrieval_id or self.insert_retrieval_metrics(
            metrics.retrieval
        )
        generation_id = metrics.generation_id
        if generation_id is None and metrics.generation is not None:
            generation_id = self.insert_generation_metrics(
                metrics.generation, retrieval_id=retrieval_id
            )
        record: Record = {
            'retrieval_id': retrieval_id,
            'generation_id': generation_id,
            'total_latency_ms': metrics.total_latency_ms,
            'timestamp': rules.row_of(metrics.retrieval)['timestamp'],
        }
        return self._append('full', record)

    def insert_chunking_metrics(self, metrics: ChunkingRunMetrics) -> int | None:
        record = rules.row_of(metrics)
        record.pop('manual', None)
        return self._append('chunking', record)

    def insert_chunking_metrics_manual(self, metrics: ChunkingRunMetrics) -> int | None:
        record = rules.row_of(metrics)
        record['manual'] = True
        return self._append('chunking_manual', record)

    def insert_cost_metrics(self, metrics: CostMetrics) -> int | None:
        return self._append('cost', rules.row_of(metrics))

    # --- reads -------------------------------------------------------------------

    def get_retrieval_metrics(self, query: MetricsQuery) -> list[RetrievalMetricsRow]:
        return rules.rows_of(RetrievalMetricsRow, self._select('retrieval', query))

    def get_retrieval_metrics_by_id(
        self, retrieval_id: int
    ) -> RetrievalMetricsRow | None:
        # A by-id lookup is not a page of a window: no filters, no paging.
        records = [dict(row) for row in self._tables['retrieval']]
        record = rules.find_by_id(records, retrieval_id)
        if record is None:
            return None
        return RetrievalMetricsRow.model_validate(record)

    def get_generation_metrics(self, query: MetricsQuery) -> list[GenerationMetricsRow]:
        return rules.rows_of(GenerationMetricsRow, self._select('generation', query))

    def get_chunking_metrics(self, query: MetricsQuery) -> list[ChunkingMetricsRow]:
        return rules.rows_of(ChunkingMetricsRow, self._select('chunking', query))

    def get_chunking_metrics_manual(
        self, query: MetricsQuery
    ) -> list[ChunkingMetricsRow]:
        return rules.rows_of(ChunkingMetricsRow, self._select('chunking_manual', query))

    def get_cost_metrics(self, query: MetricsQuery) -> list[CostMetricsRow]:
        return rules.rows_of(CostMetricsRow, self._select('cost', query))

    def _select(self, table: str, query: MetricsQuery) -> list[Record]:
        return rules.select(
            [dict(row) for row in self._tables[table]],
            query,
            rules.FILTERS[table],
            now=self._now(),
        )

    def get_aggregated_stats(self, query: MetricsQuery) -> MetricsStats:
        # Aggregation spans the whole filtered window, so the caller's page size
        # must not truncate it: scan the largest page the schema allows.
        rows = self.get_retrieval_metrics(
            query.model_copy(update={'limit': rules.MAX_SCAN_LIMIT})
        )
        return rules.aggregate_retrieval(rows)

    def _now(self) -> datetime:
        return self._clock.utcnow()

    def close(self) -> None:
        self._closed = True
