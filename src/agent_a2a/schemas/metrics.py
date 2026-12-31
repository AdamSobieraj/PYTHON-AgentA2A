"""Pydantic data contracts for RAG observability.

These are the single source of truth for metric payloads crossing the process
boundary (HTTP request body, queue message, storage row). Domain dataclasses and
raw dicts do not cross layer boundaries.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _utcnow() -> datetime:
    """Timestamp source for records created in-process.

    Time is always stored UTC. Feature logic must use the ``Clock`` port rather
    than calling this directly.
    """
    return datetime.now(UTC)


class _MetricsModel(BaseModel):
    model_config = ConfigDict(extra='forbid', populate_by_name=True)


class CostMetrics(_MetricsModel):
    """Token usage and cost for one model in one system section."""

    model: str
    section: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_input: float | None = None
    cost_output: float | None = None
    cost_total: float | None = None
    provider: str | None = None
    metadata: dict[str, Any] | None = None
    timestamp: datetime = Field(default_factory=_utcnow)


class RetrievalMetrics(_MetricsModel):
    """One retrieval phase: what was asked, what came back, how fast."""

    query: str
    collection_name: str
    num_results: int = 0
    top_scores: list[float] = Field(default_factory=list)
    avg_score: float = 0.0
    latency_ms: int = 0
    timestamp: datetime = Field(default_factory=_utcnow)
    embedding_latency_ms: int | None = None
    search_latency_ms: int | None = None
    strategy: str = 'dense'
    retrieved_ids: list[str] | None = None

    @field_validator('strategy')
    @classmethod
    def _known_strategy(cls, value: str) -> str:
        if value not in {'dense', 'hybrid'}:
            raise ValueError(f'Unknown retrieval strategy {value!r}.')
        return value


class GenerationMetrics(_MetricsModel):
    """One generation phase."""

    query: str
    answer: str
    context_length: int | None = None
    tokens_used: int | None = None
    latency_ms: int | None = None
    cost: float | None = None
    timestamp: datetime = Field(default_factory=_utcnow)


class FullRAGMetrics(_MetricsModel):
    """A whole RAG pipeline turn."""

    retrieval: RetrievalMetrics
    generation: GenerationMetrics | None = None
    total_latency_ms: int | None = None
    retrieval_id: int | None = None
    generation_id: int | None = None


class ChunkingRunMetrics(_MetricsModel):
    """One chunking run (experiments E1-E4): config, quality, cost, time."""

    experiment_id: str
    strategy: str
    source: str
    num_chunks: int = 0
    timestamp: datetime = Field(default_factory=_utcnow)
    category: str | None = None
    # Configuration (reproducibility)
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    batch_size: int | None = None
    force_refresh: bool | None = None
    embedding_model: str | None = None
    llm_model: str | None = None
    python_version: str | None = None
    # Chunking quality (E1)
    avg_chunk_len: float | None = None
    max_chunk_len: int | None = None
    std_chunk_len: float | None = None
    empty_chunks: int | None = None
    too_short_chunks: int | None = None
    over_limit_chunks: int | None = None
    over_limit_ratio: float | None = None
    coverage: float | None = None
    coherence: float | None = None
    # Cost (E2)
    embedding_http_requests: int | None = None
    texts_embedded: int | None = None
    llm_calls: int | None = None
    fallbacks: int | None = None
    # Time
    chunking_ms: float | None = None
    embedding_ms: float | None = None
    storage_ms: float | None = None
    total_ms: float | None = None


# --- read models -----------------------------------------------------------------
#
# What a repository *returns*. CLAUDE.md: no raw dicts cross layer boundaries, so
# the storage row is a contract like any other — the port, the service and the
# router all see these types rather than ``dict[str, Any]``.


class RetrievalMetricsRow(RetrievalMetrics):
    """One stored retrieval record, as read back."""

    id: int | None = None


class GenerationMetricsRow(GenerationMetrics):
    """One stored generation record, as read back."""

    id: int | None = None
    retrieval_id: int | None = None


class ChunkingMetricsRow(ChunkingRunMetrics):
    """One stored chunking run, as read back."""

    id: int | None = None
    manual: bool = False


class CostMetricsRow(CostMetrics):
    """One stored cost record, as read back."""

    id: int | None = None


class MetricsStats(_MetricsModel):
    """Aggregated statistics over a queried window."""

    total_queries: int = 0
    avg_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    avg_score: float = 0.0
    avg_results: float = 0.0
    queries_no_results: int = 0
    per_collection: dict[str, Any] | None = None


class MetricsQuery(BaseModel):
    """Filter/pagination input for metrics list endpoints.

    Lists are paginated at the storage layer (never fetch-all-then-slice).
    """

    limit: int = Field(default=100, ge=1, le=1000)
    offset: int = Field(default=0, ge=0)
    collection_name: str | None = None
    hours: int | None = Field(default=None, ge=1)
    strategy: str | None = None
    experiment_id: str | None = None
    section: str | None = None
    model: str | None = None
