"""Metrics use-cases.

Talks to storage only through the :class:`~agent_a2a.ports.metrics.MetricsRepository`
port. Knows nothing about Postgres, JSONL, or HTTP.
"""

from __future__ import annotations

from agent_a2a.domain.errors import NotFoundError, ValidationError
from agent_a2a.i18n import Translator
from agent_a2a.ports.metrics import MetricsRepository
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


class MetricsService:
    """Application service for RAG observability."""

    def __init__(
        self,
        repository: MetricsRepository,
        *,
        max_limit: int = 1000,
        translator: Translator | None = None,
    ) -> None:
        self._repository = repository
        self._max_limit = max_limit
        #: Every user-facing string this service raises goes through this, never a
        #: literal here (CLAUDE.md: no hardcoded copy in feature logic).
        self._t = translator or Translator()

    # --- writes

    def record_retrieval(self, metrics: RetrievalMetrics) -> int | None:
        self._clamp(metrics)
        return self._repository.insert_retrieval_metrics(metrics)

    def record_generation(
        self, metrics: GenerationMetrics, *, retrieval_id: int | None = None
    ) -> int | None:
        return self._repository.insert_generation_metrics(
            metrics, retrieval_id=retrieval_id
        )

    def record_full(self, metrics: FullRAGMetrics) -> int | None:
        return self._repository.insert_full_metrics(metrics)

    def record_chunking(
        self, metrics: ChunkingRunMetrics, *, manual: bool = False
    ) -> int | None:
        if manual:
            return self._repository.insert_chunking_metrics_manual(metrics)
        return self._repository.insert_chunking_metrics(metrics)

    def record_cost(self, metrics: CostMetrics) -> int | None:
        if metrics.total_tokens != metrics.input_tokens + metrics.output_tokens:
            raise ValidationError(self._t('error.validation.token_sum'))
        return self._repository.insert_cost_metrics(metrics)

    # --- reads

    def list_retrieval(self, query: MetricsQuery) -> list[RetrievalMetricsRow]:
        return list(self._repository.get_retrieval_metrics(self._clamp_query(query)))

    def list_generation(self, query: MetricsQuery) -> list[GenerationMetricsRow]:
        return list(self._repository.get_generation_metrics(self._clamp_query(query)))

    def list_chunking(self, query: MetricsQuery) -> list[ChunkingMetricsRow]:
        return list(self._repository.get_chunking_metrics(self._clamp_query(query)))

    def list_chunking_manual(self, query: MetricsQuery) -> list[ChunkingMetricsRow]:
        return list(
            self._repository.get_chunking_metrics_manual(self._clamp_query(query))
        )

    def list_cost(self, query: MetricsQuery) -> list[CostMetricsRow]:
        return list(self._repository.get_cost_metrics(self._clamp_query(query)))

    def aggregated_stats(self, query: MetricsQuery) -> MetricsStats:
        return self._repository.get_aggregated_stats(self._clamp_query(query))

    def retrieval_for(self, retrieval_id: int) -> RetrievalMetricsRow:
        """One retrieval record, or a 404-domain error.

        The lookup happens in storage, keyed by the record id — not by scanning a
        page of the window and comparing, which only ever found the newest row.
        """
        row = self._repository.get_retrieval_metrics_by_id(retrieval_id)
        if row is None:
            raise NotFoundError(
                self._t('error.not_found.retrieval', retrieval_id=retrieval_id)
            )
        return row

    # --- validation

    def _clamp_query(self, query: MetricsQuery) -> MetricsQuery:
        if query.limit > self._max_limit:
            return query.model_copy(update={'limit': self._max_limit})
        return query

    def _clamp(self, metrics: RetrievalMetrics) -> None:
        if metrics.num_results < 0:
            raise ValidationError(
                self._t('error.validation.negative', field='num_results')
            )
        if metrics.latency_ms < 0:
            raise ValidationError(
                self._t('error.validation.negative', field='latency_ms')
            )

    def close(self) -> None:
        self._repository.close()
