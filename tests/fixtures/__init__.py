"""Small sample payloads shared by every test tier.

CLAUDE.md: *"fixtures are validated against the same pydantic schemas."* The
loaders here do not hand out raw dicts — they parse the committed JSON through
the published contracts, so a fixture that drifts from a schema fails the suite
rather than silently testing something the API no longer accepts.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from agent_a2a.schemas.metrics import (
    ChunkingRunMetrics,
    CostMetrics,
    FullRAGMetrics,
    GenerationMetrics,
    RetrievalMetrics,
)

FIXTURE_DIR: Path = Path(__file__).resolve().parent


def load[M: BaseModel](name: str, model: type[M]) -> M:
    """Parse ``fixtures/<name>.json`` through ``model``."""
    path = FIXTURE_DIR / f'{name}.json'
    with path.open(encoding='utf-8') as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f'{path} must contain a JSON object.')
    return model.model_validate(payload)


def retrieval_metrics() -> RetrievalMetrics:
    """One retrieval-phase record, as an upstream RAG pipeline would send it."""
    return load('retrieval', RetrievalMetrics)


def generation_metrics() -> GenerationMetrics:
    """The generation phase paired with :func:`retrieval_metrics`."""
    return load('generation', GenerationMetrics)


def full_rag_metrics() -> FullRAGMetrics:
    """A whole pipeline turn: retrieval + generation."""
    return load('full_rag', FullRAGMetrics)


def chunking_metrics() -> ChunkingRunMetrics:
    """One chunking experiment run."""
    return load('chunking', ChunkingRunMetrics)


def cost_metrics() -> CostMetrics:
    """One cost attribution row."""
    return load('cost', CostMetrics)


__all__ = [
    'FIXTURE_DIR',
    'chunking_metrics',
    'cost_metrics',
    'full_rag_metrics',
    'generation_metrics',
    'load',
    'retrieval_metrics',
]
