"""Metrics repository port.

Zero infrastructure imports: this module may import only ``schemas/``,
``domain/`` and stdlib types. Implementations live in ``adapters/``.
"""

from __future__ import annotations

from typing import Protocol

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


class MetricsRepository(Protocol):
    """Storage boundary for RAG observability records.

    Implementations: file (JSONL), Postgres, and an in-memory fake used by tests.
    Swapping one for another must require no change in ``features/``.
    """

    def initialize_schema(self) -> None:
        """Create the storage schema. Raises :class:`DomainError` on failure."""

    def test_connection(self) -> bool:
        """Report whether the backing store is reachable."""

    def insert_retrieval_metrics(self, metrics: RetrievalMetrics) -> int | None:
        """Persist retrieval-phase metrics; returns the stored id when known."""

    def insert_generation_metrics(
        self,
        metrics: GenerationMetrics,
        *,
        retrieval_id: int | None = None,
    ) -> int | None:
        """Persist generation-phase metrics."""

    def insert_full_metrics(self, metrics: FullRAGMetrics) -> int | None:
        """Persist a whole-pipeline record."""

    def insert_chunking_metrics(self, metrics: ChunkingRunMetrics) -> int | None:
        """Persist a chunking run (production rows)."""

    def insert_chunking_metrics_manual(self, metrics: ChunkingRunMetrics) -> int | None:
        """Persist a chunking run into the manual-experiment table."""

    def insert_cost_metrics(self, metrics: CostMetrics) -> int | None:
        """Persist token usage and cost for one model/section."""

    def get_retrieval_metrics(self, query: MetricsQuery) -> list[RetrievalMetricsRow]:
        """List retrieval metrics, paginated at the storage layer."""

    def get_retrieval_metrics_by_id(
        self, retrieval_id: int
    ) -> RetrievalMetricsRow | None:
        """One retrieval record by id, or ``None``.

        A point lookup is the storage layer's job: reading a whole window to find
        one row is both slow and wrong once the row has aged out of it.
        """

    def get_generation_metrics(self, query: MetricsQuery) -> list[GenerationMetricsRow]:
        """List generation metrics, paginated at the storage layer."""

    def get_chunking_metrics(self, query: MetricsQuery) -> list[ChunkingMetricsRow]:
        """List chunking metrics, paginated at the storage layer."""

    def get_chunking_metrics_manual(
        self, query: MetricsQuery
    ) -> list[ChunkingMetricsRow]:
        """List manual-experiment chunking metrics."""

    def get_cost_metrics(self, query: MetricsQuery) -> list[CostMetricsRow]:
        """List cost metrics, paginated at the storage layer."""

    def get_aggregated_stats(self, query: MetricsQuery) -> MetricsStats:
        """Aggregate statistics over the queried window."""

    def close(self) -> None:
        """Release connections. Idempotent."""
