"""Metrics HTTP router.

Thin by rule: parse/validate the request, call one service function, map the
result to a response model. No business logic, no SQL, no outbound calls here.

Every response body is a pydantic model from ``schemas/`` — never a raw dict —
so the OpenAPI document published for the frontend templates is exact.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query

from agent_a2a.features.metrics.service import MetricsService
from agent_a2a.schemas.errors import ErrorEnvelope
from agent_a2a.schemas.metrics import (
    ChunkingMetricsRow,
    CostMetricsRow,
    GenerationMetricsRow,
    MetricsQuery,
    MetricsStats,
    RetrievalMetricsRow,
)


def create_metrics_router(service: MetricsService) -> APIRouter:
    """Build the metrics router bound to one service instance."""

    router = APIRouter(prefix='/metrics', tags=['Metrics'])

    @router.get(
        '/retrieval',
        response_model=list[RetrievalMetricsRow],
        summary='List retrieval metrics',
        description='Cursor-paginated, stable-sorted by timestamp descending. '
        'Empty result is a valid empty list.',
    )
    async def list_retrieval(
        query: Annotated[MetricsQuery, Query()],
    ) -> list[RetrievalMetricsRow]:
        return service.list_retrieval(query)

    @router.get(
        '/retrieval/{retrieval_id}',
        response_model=RetrievalMetricsRow,
        summary='Get one retrieval record',
        responses={404: {'model': ErrorEnvelope}},
    )
    async def get_retrieval(retrieval_id: int) -> RetrievalMetricsRow:
        return service.retrieval_for(retrieval_id)

    @router.get(
        '/generation',
        response_model=list[GenerationMetricsRow],
        summary='List generation metrics',
    )
    async def list_generation(
        query: Annotated[MetricsQuery, Query()],
    ) -> list[GenerationMetricsRow]:
        return service.list_generation(query)

    @router.get(
        '/chunking',
        response_model=list[ChunkingMetricsRow],
        summary='List chunking metrics',
    )
    async def list_chunking(
        query: Annotated[MetricsQuery, Query()],
    ) -> list[ChunkingMetricsRow]:
        return service.list_chunking(query)

    @router.get(
        '/chunking/manual',
        response_model=list[ChunkingMetricsRow],
        summary='List manual-experiment chunking metrics',
    )
    async def list_chunking_manual(
        query: Annotated[MetricsQuery, Query()],
    ) -> list[ChunkingMetricsRow]:
        return service.list_chunking_manual(query)

    @router.get(
        '/cost',
        response_model=list[CostMetricsRow],
        summary='List cost metrics',
    )
    async def list_cost(
        query: Annotated[MetricsQuery, Query()],
    ) -> list[CostMetricsRow]:
        return service.list_cost(query)

    @router.get(
        '/stats',
        response_model=MetricsStats,
        summary='Aggregated retrieval statistics',
    )
    async def stats(
        hours: Annotated[int, Query(ge=1, le=8760)] = 24,
        collection_name: str | None = None,
    ) -> MetricsStats:
        query = MetricsQuery(hours=hours, collection_name=collection_name)
        return service.aggregated_stats(query)

    return router
