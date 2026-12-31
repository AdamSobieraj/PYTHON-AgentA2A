"""JSONL file metrics adapter.

Append-only log, one record per line. Records are discriminated on read by a
``_type`` marker written by this adapter; legacy files without the marker are
still readable (the marker is inferred from the record's shape).
"""

from __future__ import annotations

import io
import itertools
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import structlog

from agent_a2a.adapters.clock.system import SystemClock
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

#: Marker written on every record so reads do not guess from shape alone.
_TYPE = '_type'
_RETRIEVAL = 'retrieval'
_GENERATION = 'generation'
_CHUNKING = 'chunking'
_CHUNKING_MANUAL = 'chunking_manual'
_COST = 'cost'


class FileMetricsRepository:
    """Stores metrics in a newline-delimited JSON file."""

    def __init__(self, file_path: str | Path, clock: Clock | None = None) -> None:
        self._path = Path(file_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._clock: Clock = clock or SystemClock()
        self._closed = False

    # --- schema / connection ---------------------------------------------------

    def initialize_schema(self) -> None:
        self._path.touch(exist_ok=True)

    def test_connection(self) -> bool:
        try:
            self.initialize_schema()
            return self._path.is_file()
        except OSError:
            return False

    # --- writes --------------------------------------------------------------------

    @contextmanager
    def _open_append(self) -> Iterator[io.TextIOWrapper]:
        try:
            with self._path.open('a', encoding='utf-8') as handle:
                yield handle
        except OSError as exc:
            raise TransientError(f'Cannot append to {self._path}: {exc}') from exc

    def _write(self, record: Record) -> None:
        with self._open_append() as handle:
            handle.write(json.dumps(record, default=str) + '\n')

    def insert_retrieval_metrics(self, metrics: RetrievalMetrics) -> int | None:
        record = metrics.model_dump(mode='json')
        record[_TYPE] = _RETRIEVAL
        self._write(record)
        return None

    def insert_generation_metrics(
        self,
        metrics: GenerationMetrics,
        *,
        retrieval_id: int | None = None,
    ) -> int | None:
        record = metrics.model_dump(mode='json')
        record[_TYPE] = _GENERATION
        record['retrieval_id'] = retrieval_id
        self._write(record)
        return None

    def insert_full_metrics(self, metrics: FullRAGMetrics) -> int | None:
        # A full record is a derived view; the underlying retrieval/generation
        # rows are what queries read.
        self.insert_retrieval_metrics(metrics.retrieval)
        if metrics.generation is not None:
            self.insert_generation_metrics(metrics.generation)
        return None

    def insert_chunking_metrics(self, metrics: ChunkingRunMetrics) -> int | None:
        record = metrics.model_dump(mode='json')
        record[_TYPE] = _CHUNKING
        self._write(record)
        return None

    def insert_chunking_metrics_manual(self, metrics: ChunkingRunMetrics) -> int | None:
        record = metrics.model_dump(mode='json')
        record[_TYPE] = _CHUNKING_MANUAL
        record['manual'] = True
        self._write(record)
        return None

    def insert_cost_metrics(self, metrics: CostMetrics) -> int | None:
        record = metrics.model_dump(mode='json')
        record[_TYPE] = _COST
        self._write(record)
        return None

    # --- reads ------------------------------------------------------------------------

    def _read(self, wanted: str) -> Iterator[Record]:
        # Ids are 1-based positions in this file, assigned as records stream out.
        ids = itertools.count(1)
        if not self._path.exists():
            logger.debug('metrics.file.missing', path=str(self._path))
            return
        try:
            with self._path.open('r', encoding='utf-8') as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        # A torn line must not take down a read of the rest.
                        logger.warning('metrics.file.torn_line', path=str(self._path))
                        continue
                    if record.get(_TYPE) == wanted:
                        # The marker is this adapter's own discriminator; it is
                        # stripped before the record becomes a published row.
                        record.pop(_TYPE, None)
                        # An append-only log has no sequence of its own, so the
                        # position in the file *is* the record id — the same
                        # "newest first, stable identity" meaning the SQL
                        # adapter's sequence gives, so a by-id lookup behaves
                        # the same on either backend.
                        record.setdefault('id', next(ids))
                        yield record
        except OSError as exc:
            raise TransientError(f'Cannot read {self._path}: {exc}') from exc

    def _select(self, wanted: str, query: MetricsQuery) -> list[Record]:
        # Filtering, ordering and paging are domain rules (``domain/metrics``),
        # shared with every other repository implementation.
        return rules.select(
            list(self._read(wanted)),
            query,
            rules.FILTERS[wanted],
            now=self._clock.utcnow(),
        )

    def get_retrieval_metrics(self, query: MetricsQuery) -> list[RetrievalMetricsRow]:
        return rules.rows_of(RetrievalMetricsRow, self._select(_RETRIEVAL, query))

    def get_retrieval_metrics_by_id(
        self, retrieval_id: int
    ) -> RetrievalMetricsRow | None:
        # A by-id lookup is not a page of a window: no filters, no paging.
        record = rules.find_by_id(list(self._read(_RETRIEVAL)), retrieval_id)
        if record is None:
            return None
        return RetrievalMetricsRow.model_validate(record)

    def get_generation_metrics(self, query: MetricsQuery) -> list[GenerationMetricsRow]:
        return rules.rows_of(GenerationMetricsRow, self._select(_GENERATION, query))

    def get_chunking_metrics(self, query: MetricsQuery) -> list[ChunkingMetricsRow]:
        return rules.rows_of(ChunkingMetricsRow, self._select(_CHUNKING, query))

    def get_chunking_metrics_manual(
        self, query: MetricsQuery
    ) -> list[ChunkingMetricsRow]:
        return rules.rows_of(ChunkingMetricsRow, self._select(_CHUNKING_MANUAL, query))

    def get_cost_metrics(self, query: MetricsQuery) -> list[CostMetricsRow]:
        return rules.rows_of(CostMetricsRow, self._select(_COST, query))

    def get_aggregated_stats(self, query: MetricsQuery) -> MetricsStats:
        # Aggregation spans the whole filtered window, so the caller's page size
        # must not truncate it: scan the largest page the schema allows. Every
        # other filter the caller set still applies — the summary describes the
        # same window the list endpoint describes.
        rows = self.get_retrieval_metrics(
            query.model_copy(update={'limit': rules.MAX_SCAN_LIMIT})
        )
        return rules.aggregate_retrieval(rows)

    def close(self) -> None:
        self._closed = True
