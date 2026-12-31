"""Postgres metrics adapter.

This is the only module that imports ``psycopg2``. It holds no DDL: schema
changes live in ``migrations/`` (Alembic) and are applied by the migration
runner, never from application code.

Vendor exceptions are translated into domain errors at this boundary.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Any

import psycopg2
import structlog
from psycopg2 import pool
from psycopg2.extras import Json, RealDictCursor
from pydantic import BaseModel

from agent_a2a.adapters.clock.system import SystemClock
from agent_a2a.adapters.db.queries import (
    AGGREGATED_STATS_SQL,
    CHUNKING_METRICS_MANUAL_SQL,
    CHUNKING_METRICS_SQL,
    COST_INSERT_SQL,
    COST_METRICS_SQL,
    FULL_METRICS_INSERT_SQL,
    GENERATION_INSERT_SQL,
    GENERATION_METRICS_SQL,
    RETRIEVAL_INSERT_SQL,
    RETRIEVAL_METRICS_BY_ID_SQL,
    RETRIEVAL_METRICS_SQL,
    chunking_metrics_sql,
)
from agent_a2a.config import MetricsDbSettings
from agent_a2a.domain import metrics as rules
from agent_a2a.domain.errors import TransientError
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

logger = structlog.get_logger(__name__)

Record = dict[str, Any]

#: Applies ``migrations/`` (``alembic upgrade head``). Injected by bootstrap.
SchemaMigrator = Callable[[], None]


class PostgresMetricsRepository:
    """Connection-pooled Postgres implementation of the metrics port."""

    def __init__(
        self,
        settings: MetricsDbSettings,
        *,
        schema_migrator: SchemaMigrator | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._settings = settings
        self._schema_migrator = schema_migrator
        # The time window is bounded by the application clock, not by the
        # server's ``NOW()``: a fake clock makes the window deterministic and
        # every adapter answers the same query the same way (CLAUDE.md).
        self._clock: Clock = clock or SystemClock()
        self._pool: pool.SimpleConnectionPool | None = None
        self._initialize_pool()

    # --- lifecycle ---------------------------------------------------------------

    def _connection_params(self) -> dict[str, Any]:
        db = self._settings
        return {
            'host': db.host,
            'port': db.port,
            'dbname': db.name,
            'user': db.user,
            'password': db.password.get_secret_value(),
        }

    def _initialize_pool(self) -> None:
        if self._pool is not None:
            return
        db = self._settings
        try:
            self._pool = pool.SimpleConnectionPool(
                db.pool_min, db.pool_max, **self._connection_params()
            )
        except psycopg2.Error as exc:
            raise TransientError(f'Cannot open Postgres pool: {exc}') from exc
        logger.info(
            'metrics.postgres.pool_ready', host=db.host, port=db.port, db=db.name
        )

    def _take(self) -> Any:
        """One connection from the pool, translated into a domain error."""
        if self._pool is None:
            self._initialize_pool()
        assert self._pool is not None
        try:
            return self._pool.getconn()
        except psycopg2.Error as exc:
            raise TransientError(f'Cannot take a Postgres connection: {exc}') from exc

    @contextmanager
    def _transaction(self) -> Iterator[Any]:
        """One checked-out connection, committed on success and rolled back on
        *any* failure.

        Rollback covers non-``psycopg2`` exceptions too: a connection handed back
        to the pool with a failed transaction still open would poison the next
        caller of that connection.
        """
        connection = self._take()
        try:
            yield connection
            connection.commit()
        except BaseException:
            try:
                connection.rollback()
            except psycopg2.Error:  # pragma: no cover - pool already broken
                logger.exception('metrics.postgres.rollback_failed')
            raise
        finally:
            self._pool_putconn(connection)

    def _pool_putconn(self, connection: Any) -> None:
        if self._pool is not None:
            self._pool.putconn(connection)

    def initialize_schema(self) -> None:
        """Apply migrations. The adapter never issues DDL itself."""
        if self._schema_migrator is None:
            raise TransientError(
                'Schema migration runner is not configured; run `make migrate` '
                'or wire `schema_migrator` in bootstrap.'
            )
        self._schema_migrator()
        logger.info('metrics.postgres.schema_applied')

    def test_connection(self) -> bool:
        try:
            with (
                self._transaction() as connection,
                connection.cursor() as cursor,
            ):
                cursor.execute('SELECT 1')
                cursor.fetchone()
            return True
        except Exception:
            return False

    def close(self) -> None:
        if self._pool is not None:
            self._pool.closeall()
            self._pool = None

    # --- writes

    def _execute_returning_id(self, sql: str, params: Any) -> int | None:
        ids = self._fetch_all(sql, params, scalar=True)
        return ids[0] if ids else None

    def _fetch_all(self, sql: str, params: Any, *, scalar: bool = False) -> list[Any]:
        """Run one statement in one transaction, translating vendor errors.

        ``scalar=True`` takes the first column of the first row, for the
        ``RETURNING id`` writes; otherwise every row comes back as a mapping.
        """
        try:
            with self._transaction() as connection:
                factory = None if scalar else RealDictCursor
                with connection.cursor(cursor_factory=factory) as cursor:
                    cursor.execute(sql, params)
                    rows = cursor.fetchall()
            if scalar:
                return [int(row[0]) for row in rows]
            return [dict(row) for row in rows]
        except psycopg2.Error as exc:
            logger.error('metrics.postgres.error', error=str(exc))
            raise TransientError(f'Postgres error: {exc}') from exc
        except Exception:
            logger.exception('metrics.postgres.statement_failed')
            raise

    def insert_retrieval_metrics(self, metrics: RetrievalMetrics) -> int | None:
        return self._execute_returning_id(RETRIEVAL_INSERT_SQL, _as_params(metrics))

    def insert_generation_metrics(
        self,
        metrics: GenerationMetrics,
        *,
        retrieval_id: int | None = None,
    ) -> int | None:
        return self._execute_returning_id(
            GENERATION_INSERT_SQL, _as_params(metrics, retrieval_id=retrieval_id)
        )

    def insert_full_metrics(self, metrics: FullRAGMetrics) -> int | None:
        """One turn of the pipeline, written as **one transaction**.

        Three separate statements would leave a retrieval row committed with no
        generation row and no full row whenever the third insert failed; the
        caller could not tell a partial write from a complete one.
        """
        retrieval_sql = RETRIEVAL_INSERT_SQL
        generation_sql = GENERATION_INSERT_SQL
        full_sql = FULL_METRICS_INSERT_SQL
        try:
            with (
                self._transaction() as connection,
                connection.cursor() as cursor,
            ):
                retrieval_id = metrics.retrieval_id
                if retrieval_id is None:
                    cursor.execute(retrieval_sql, _as_params(metrics.retrieval))
                    row = cursor.fetchone()
                    retrieval_id = int(row[0]) if row else None
                generation_id = metrics.generation_id
                if generation_id is None and metrics.generation is not None:
                    cursor.execute(
                        generation_sql,
                        _as_params(metrics.generation, retrieval_id=retrieval_id),
                    )
                    row = cursor.fetchone()
                    generation_id = int(row[0]) if row else None
                if retrieval_id is None:
                    return None
                cursor.execute(
                    full_sql, (retrieval_id, generation_id, metrics.total_latency_ms)
                )
                row = cursor.fetchone()
                return int(row[0]) if row else None
        except psycopg2.Error as exc:
            logger.error('metrics.postgres.error', error=str(exc))
            raise TransientError(f'Postgres error: {exc}') from exc

    def insert_chunking_metrics(self, metrics: ChunkingRunMetrics) -> int | None:
        return self._execute_returning_id(CHUNKING_METRICS_SQL, _as_params(metrics))

    def insert_chunking_metrics_manual(self, metrics: ChunkingRunMetrics) -> int | None:
        return self._execute_returning_id(
            CHUNKING_METRICS_MANUAL_SQL, _as_params(metrics)
        )

    def insert_cost_metrics(self, metrics: CostMetrics) -> int | None:
        params = _as_params(metrics)
        # ``metadata`` is a mapping; psycopg2 cannot adapt a bare dict, and
        # building the JSON text by hand is exactly the string-built SQL this
        # file exists to avoid. ``Json`` is the driver's own encoder.
        if params.get('metadata') is not None:
            params['metadata'] = Json(params['metadata'])
        return self._execute_returning_id(COST_INSERT_SQL, params)

    # --- reads ------------------------------------------------------------------------

    def get_retrieval_metrics(self, query: MetricsQuery) -> list[RetrievalMetricsRow]:
        where, params = self._where(query, rules.RETRIEVAL_FILTERS)
        sql = RETRIEVAL_METRICS_SQL.format(where=where)
        return rules.rows_of(
            RetrievalMetricsRow,
            self._fetch_all(sql, (*params, query.limit, query.offset)),
        )

    def get_retrieval_metrics_by_id(
        self, retrieval_id: int
    ) -> RetrievalMetricsRow | None:
        rows = self._fetch_all(RETRIEVAL_METRICS_BY_ID_SQL, (retrieval_id,))
        if not rows:
            return None
        return RetrievalMetricsRow.model_validate(rows[0])

    def get_generation_metrics(self, query: MetricsQuery) -> list[GenerationMetricsRow]:
        where, params = self._where(query, rules.GENERATION_FILTERS)
        sql = GENERATION_METRICS_SQL.format(where=where)
        return rules.rows_of(
            GenerationMetricsRow,
            self._fetch_all(sql, (*params, query.limit, query.offset)),
        )

    def get_chunking_metrics(self, query: MetricsQuery) -> list[ChunkingMetricsRow]:
        where, params = self._where(query, rules.CHUNKING_FILTERS)
        sql = chunking_metrics_sql('rag_chunking_metrics', where)
        return rules.rows_of(
            ChunkingMetricsRow,
            self._fetch_all(sql, (*params, query.limit, query.offset)),
        )

    def get_chunking_metrics_manual(
        self, query: MetricsQuery
    ) -> list[ChunkingMetricsRow]:
        where, params = self._where(query, rules.CHUNKING_FILTERS)
        sql = chunking_metrics_sql('rag_chunking_metrics_manual', where)
        return rules.rows_of(
            ChunkingMetricsRow,
            self._fetch_all(sql, (*params, query.limit, query.offset)),
        )

    def get_cost_metrics(self, query: MetricsQuery) -> list[CostMetricsRow]:
        where, params = self._where(query, rules.COST_FILTERS)
        sql = COST_METRICS_SQL.format(where=where)
        return rules.rows_of(
            CostMetricsRow, self._fetch_all(sql, (*params, query.limit, query.offset))
        )

    def get_aggregated_stats(self, query: MetricsQuery) -> MetricsStats:
        # Same filters as the list endpoint it summarises: an aggregate that
        # silently ignored a filter the list honours is a bug, not a feature.
        where, params = self._where(query, rules.RETRIEVAL_FILTERS)
        sql = AGGREGATED_STATS_SQL.format(where=where)
        rows = self._fetch_all(sql, params)
        if not rows:
            return MetricsStats()
        row = rows[0]
        return MetricsStats(
            total_queries=int(row.get('total_queries') or 0),
            avg_latency_ms=float(row.get('avg_latency') or 0.0),
            p50_latency_ms=float(row.get('p50_latency') or 0.0),
            p95_latency_ms=float(row.get('p95_latency') or 0.0),
            p99_latency_ms=float(row.get('p99_latency') or 0.0),
            avg_score=float(row.get('avg_score') or 0.0),
            avg_results=float(row.get('avg_results') or 0.0),
            queries_no_results=int(row.get('queries_no_results') or 0),
        )

    def _where(
        self, query: MetricsQuery, equality_fields: tuple[str, ...]
    ) -> tuple[str, list[Any]]:
        """A parameterized WHERE clause for this query, values bound not inlined."""
        cutoff = self._window_start(query.hours)
        return _build_where(query, equality_fields, cutoff=cutoff)

    def _window_start(self, hours: int | None) -> datetime | None:
        """The lower edge of the ``hours`` window, from the Clock port."""
        if hours is None:
            return None
        now = self._clock.utcnow()
        if now.tzinfo is None:
            raise TransientError('The clock port returned a naive timestamp.')
        return now - timedelta(hours=hours)


def _as_params(model: BaseModel, **extra: Any) -> dict[str, Any]:
    """A pydantic contract as the driver's named parameters."""
    return model.model_dump(mode='json') | extra


def _build_where(
    query: MetricsQuery,
    equality_fields: tuple[str, ...],
    *,
    cutoff: datetime | None,
) -> tuple[str, list[Any]]:
    """Build a parameterized WHERE clause; values are bound, never interpolated.

    The window edge is a bound timestamp supplied by the Clock port, not the
    server's ``NOW()`` and not string-concatenated SQL.
    """
    clauses: list[str] = ['1 = 1']
    params: list[Any] = []
    for field_name in equality_fields:
        value = getattr(query, field_name, None)
        if value is not None:
            clauses.append(f'{field_name} = %s')
            params.append(value)
    if cutoff is not None:
        clauses.append('timestamp >= %s')
        params.append(cutoff)
    return ' AND '.join(clauses), params
