"""RAG observability recording.

A thin application-layer recorder on top of
:class:`~agent_a2a.features.metrics.service.MetricsService`.
It owns *no* storage knowledge and reads *no* environment variables: every
collaborator (repository, clock, prices) is injected by the composition root.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from agent_a2a.features.metrics.service import MetricsService
from agent_a2a.observability.logging import get_logger
from agent_a2a.ports.clock import Clock
from agent_a2a.schemas.metrics import (
    ChunkingRunMetrics,
    CostMetrics,
    FullRAGMetrics,
    GenerationMetrics,
    MetricsQuery,
    RetrievalMetrics,
    RetrievalMetricsRow,
)

logger = get_logger(__name__)

#: How long after a turn a retrieval row may still be matched by recency.
_RECALL_WINDOW_SECONDS = 300


class MetricsCalculator:
    """Pure helpers shared by the metric factories."""

    @staticmethod
    def calculate_avg_score(scores: Sequence[float]) -> float:
        if not scores:
            return 0.0
        return sum(scores) / len(scores)

    @staticmethod
    def extract_top_scores(points: Sequence[Any]) -> list[float]:
        return [float(point.score) for point in points]

    @staticmethod
    def extract_point_ids(points: Sequence[Any]) -> list[str]:
        """IDs of the retrieved points, for post-hoc Recall@k evaluation."""
        return [str(point.id) for point in points]

    @staticmethod
    def create_retrieval_metrics(
        query: str,
        collection_name: str,
        points: Sequence[Any],
        *,
        latency_ms: int,
        embedding_latency_ms: int | None = None,
        search_latency_ms: int | None = None,
        strategy: str = 'dense',
        now: datetime,
    ) -> RetrievalMetrics:
        top_scores = MetricsCalculator.extract_top_scores(points)
        return RetrievalMetrics(
            query=query,
            collection_name=collection_name,
            num_results=len(points),
            top_scores=top_scores,
            avg_score=MetricsCalculator.calculate_avg_score(top_scores),
            latency_ms=latency_ms,
            embedding_latency_ms=embedding_latency_ms,
            search_latency_ms=search_latency_ms,
            strategy=strategy,
            retrieved_ids=MetricsCalculator.extract_point_ids(points),
            timestamp=now,
        )

    @staticmethod
    def create_error_metrics(
        query: str,
        collection_name: str,
        *,
        latency_ms: int,
        strategy: str = 'dense',
        now: datetime,
    ) -> RetrievalMetrics:
        return RetrievalMetrics(
            query=query,
            collection_name=collection_name,
            num_results=0,
            top_scores=[],
            avg_score=0.0,
            latency_ms=latency_ms,
            strategy=strategy,
            timestamp=now,
        )


def estimate_tokens(text: str) -> int:
    """Rough token estimate (chars / 4) for when a provider reports no usage."""
    if not text:
        return 0
    return max(1, len(text) // 4)


class RagMetricsRecorder:
    """Best-effort metrics recorder.

    Never raises into the caller's business logic: a broken metrics backend must
    not take down an agent turn. Failures are logged once per method.
    """

    def __init__(
        self,
        service: MetricsService,
        *,
        clock: Clock,
        input_price_per_mtoken: float = 0.0,
        output_price_per_mtoken: float = 0.0,
    ) -> None:
        self._service = service
        self._clock = clock
        self._prices = {
            'input': input_price_per_mtoken,
            'output': output_price_per_mtoken,
        }

    # --- writes

    def log_retrieval(self, metrics: RetrievalMetrics) -> int | None:
        try:
            record_id = self._service.record_retrieval(metrics)
        except Exception as exc:
            logger.warning('metrics.record_retrieval_failed', error=str(exc))
            return None
        logger.debug(
            'metrics.retrieval_recorded',
            results=metrics.num_results,
            avg_score=round(metrics.avg_score, 3),
            latency_ms=metrics.latency_ms,
        )
        return record_id

    def log_generation(
        self, metrics: GenerationMetrics, *, retrieval_id: int | None = None
    ) -> int | None:
        try:
            return self._service.record_generation(metrics, retrieval_id=retrieval_id)
        except Exception as exc:
            logger.warning('metrics.generation_record_failed', error=str(exc))
            return None

    def log_chunking(
        self, metrics: ChunkingRunMetrics, *, manual: bool = False
    ) -> int | None:
        try:
            return self._service.record_chunking(metrics, manual=manual)
        except Exception as exc:
            logger.warning('metrics.chunking_record_failed', error=str(exc))
            return None

    def log_full_rag(self, metrics: FullRAGMetrics) -> int | None:
        try:
            return self._service.record_full(metrics)
        except Exception as exc:
            logger.warning('metrics.full_record_failed', error=str(exc))
            return None

    def log_cost_usage(
        self,
        model: str,
        section: str,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        provider: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        estimated: bool = False,
    ) -> None:
        """Record one model usage. Costs are always computed, even when estimated."""
        input_tokens = int(input_tokens or 0)
        output_tokens = int(output_tokens or 0)
        if input_tokens <= 0 and output_tokens <= 0:
            return

        extra = dict(metadata or {})
        if estimated:
            extra['estimated'] = True

        cost_in = round(input_tokens / 1_000_000.0 * self._prices['input'], 8)
        cost_out = round(output_tokens / 1_000_000.0 * self._prices['output'], 8)

        try:
            self._service.record_cost(
                CostMetrics(
                    model=model or 'unknown',
                    section=section,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=input_tokens + output_tokens,
                    cost_input=cost_in,
                    cost_output=cost_out,
                    cost_total=round(cost_in + cost_out, 8),
                    provider=provider,
                    metadata=extra,
                )
            )
        except Exception as exc:
            logger.warning(
                'metrics.cost_record_failed', section=section, error=str(exc)
            )
            return
        logger.debug(
            'metrics.cost_recorded',
            section=section,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated=estimated,
        )

    # --- full RAG turn

    def log_full_rag_for_turn(
        self,
        query: str,
        answer: str,
        *,
        context_chars: int | None,
        total_latency_ms: int | None,
    ) -> None:
        """Persist generation (+ the linked retrieval row when one can be matched).

        The retrieval row is matched by recency, because the agent rewrites the
        user's question before it reaches the tool, so exact text matching rarely
        hits. Best-effort: a missing retrieval row means generation only.
        """
        now = self._clock.utcnow()
        row = self._match_recent_retrieval(query, now)
        retrieval_id = row.id if row is not None else None

        generation = GenerationMetrics(
            query=query,
            answer=answer,
            context_length=context_chars,
            latency_ms=total_latency_ms,
            timestamp=now,
        )
        generation_id = self.log_generation(generation, retrieval_id=retrieval_id)

        if row is None:
            logger.debug('metrics.no_retrieval_row_for_turn')
            return

        # A stored row is the record contract plus the link column; dropping the
        # id yields the retrieval value the full-pipeline view needs.
        retrieval = row.model_copy(update={'id': None})

        self.log_full_rag(
            FullRAGMetrics(
                retrieval=retrieval,
                retrieval_id=retrieval_id,
                generation=generation,
                generation_id=generation_id,
                total_latency_ms=total_latency_ms,
            )
        )

    def _match_recent_retrieval(
        self, query: str, now: datetime
    ) -> RetrievalMetricsRow | None:
        try:
            rows = self._service.list_retrieval(MetricsQuery(limit=20))
        except Exception as exc:
            logger.debug('metrics.retrieval_lookup_failed', error=str(exc))
            return None
        # An exact query match wins over a merely recent one: returning the
        # first row inside the window would link a generation to somebody
        # else's retrieval whenever an interleaved caller queried a moment
        # earlier. The window is the fallback for turns whose retrieval row
        # was written with a reworded query.
        recent: RetrievalMetricsRow | None = None
        for row in rows:
            if row.query == query:
                return row
            if (
                recent is None
                and (now - row.timestamp).total_seconds() < _RECALL_WINDOW_SECONDS
            ):
                recent = row
        return recent

    # --- lifecycle

    def close(self) -> None:
        self._service.close()
