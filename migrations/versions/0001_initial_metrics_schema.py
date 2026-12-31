"""initial metrics schema

The tables the metrics adapter reads and writes. Column names match the SQL in
``agent_a2a.adapters.db.queries`` and ``adapters/db/metrics_postgres.py``
exactly — this revision is hand-written against those statements, so it must be
verified against a real Postgres (Testcontainers tier, ``make test-integration``)
before it is trusted: CLAUDE.md requires migrations to be generated against the
real engine, and no Docker daemon was available when this was written.

Revision ID: 0001
Revises:
Create Date: 2026-12-30
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = '0001'
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


#: Every list-valued column is read back ordered by ``timestamp DESC`` with a
#: ``LIMIT``; every filter is an equality or a time window. The indexes below
#: exist because a query needs them, added in the same revision (CLAUDE.md).
def _time() -> sa.Column[datetime]:
    """A fresh column per table — one ``Column`` object cannot be shared."""
    return sa.Column(
        'timestamp',
        sa.TIMESTAMP(timezone=True),
        nullable=False,
        server_default=sa.text('now()'),
    )


def upgrade() -> None:
    op.create_table(
        'rag_retrieval_metrics',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('query', sa.Text(), nullable=False),
        sa.Column('collection_name', sa.Text(), nullable=False),
        sa.Column('num_results', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('top_scores', postgresql.ARRAY(sa.Double()), nullable=True),
        sa.Column('avg_score', sa.Double(), nullable=False, server_default='0'),
        sa.Column('latency_ms', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('embedding_latency_ms', sa.Integer(), nullable=True),
        sa.Column('search_latency_ms', sa.Integer(), nullable=True),
        sa.Column('strategy', sa.Text(), nullable=False, server_default='dense'),
        sa.Column('retrieved_ids', postgresql.ARRAY(sa.Text()), nullable=True),
        _time(),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(
        'ix_retrieval_metrics_timestamp',
        'rag_retrieval_metrics',
        [sa.text('timestamp DESC'), sa.text('id DESC')],
    )
    # The read path filters on an equality column *and* a time window, then pages
    # newest-first: one composite index per filter answers that shape, where two
    # single-column indexes would make the planner pick one and sort the rest.
    op.create_index(
        'ix_retrieval_metrics_collection_timestamp',
        'rag_retrieval_metrics',
        ['collection_name', sa.text('timestamp DESC')],
    )
    op.create_index(
        'ix_retrieval_metrics_strategy_timestamp',
        'rag_retrieval_metrics',
        ['strategy', sa.text('timestamp DESC')],
    )

    op.create_table(
        'rag_generation_metrics',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('retrieval_id', sa.Integer(), nullable=True),
        sa.Column('query', sa.Text(), nullable=False),
        sa.Column('answer', sa.Text(), nullable=False),
        sa.Column('context_length', sa.Integer(), nullable=True),
        sa.Column('tokens_used', sa.Integer(), nullable=True),
        sa.Column('latency_ms', sa.Integer(), nullable=True),
        sa.Column('cost', sa.Double(), nullable=True),
        _time(),
        sa.PrimaryKeyConstraint('id'),
        sa.ForeignKeyConstraint(
            ['retrieval_id'],
            ['rag_retrieval_metrics.id'],
            name='fk_generation_retrieval',
            ondelete='SET NULL',
        ),
    )
    op.create_index(
        'ix_generation_metrics_timestamp',
        'rag_generation_metrics',
        [sa.text('timestamp DESC'), sa.text('id DESC')],
    )
    # A foreign key with no index behind it turns every parent delete or lookup
    # into a full scan of the child table.
    op.create_index(
        'ix_generation_metrics_retrieval', 'rag_generation_metrics', ['retrieval_id']
    )

    op.create_table(
        'rag_full_metrics',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('retrieval_id', sa.Integer(), nullable=True),
        sa.Column('generation_id', sa.Integer(), nullable=True),
        sa.Column('total_latency_ms', sa.Integer(), nullable=True),
        _time(),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(
        'ix_full_metrics_timestamp', 'rag_full_metrics', [sa.text('timestamp DESC')]
    )
    op.create_index('ix_full_metrics_retrieval', 'rag_full_metrics', ['retrieval_id'])

    # The manual table mirrors the experiment table; it is written by hand-tuned
    # runs rather than by the pipeline, so it gets its own relation.
    for table in ('rag_chunking_metrics', 'rag_chunking_metrics_manual'):
        op.create_table(
            table,
            sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
            sa.Column('experiment_id', sa.Text(), nullable=False),
            sa.Column('strategy', sa.Text(), nullable=False),
            sa.Column('source', sa.Text(), nullable=False),
            sa.Column('num_chunks', sa.Integer(), nullable=False, server_default='0'),
            sa.Column('category', sa.Text(), nullable=True),
            sa.Column('chunk_size', sa.Integer(), nullable=True),
            sa.Column('chunk_overlap', sa.Integer(), nullable=True),
            sa.Column('batch_size', sa.Integer(), nullable=True),
            sa.Column('force_refresh', sa.Boolean(), nullable=True),
            sa.Column('embedding_model', sa.Text(), nullable=True),
            sa.Column('llm_model', sa.Text(), nullable=True),
            sa.Column('python_version', sa.Text(), nullable=True),
            sa.Column('avg_chunk_len', sa.Double(), nullable=True),
            sa.Column('max_chunk_len', sa.Integer(), nullable=True),
            sa.Column('std_chunk_len', sa.Double(), nullable=True),
            sa.Column('empty_chunks', sa.Integer(), nullable=True),
            sa.Column('too_short_chunks', sa.Integer(), nullable=True),
            sa.Column('over_limit_chunks', sa.Integer(), nullable=True),
            sa.Column('over_limit_ratio', sa.Double(), nullable=True),
            sa.Column('coverage', sa.Double(), nullable=True),
            sa.Column('coherence', sa.Double(), nullable=True),
            sa.Column('embedding_http_requests', sa.Integer(), nullable=True),
            sa.Column('texts_embedded', sa.Integer(), nullable=True),
            sa.Column('llm_calls', sa.Integer(), nullable=True),
            sa.Column('fallbacks', sa.Integer(), nullable=True),
            sa.Column('chunking_ms', sa.Double(), nullable=True),
            sa.Column('embedding_ms', sa.Double(), nullable=True),
            sa.Column('storage_ms', sa.Double(), nullable=True),
            sa.Column('total_ms', sa.Double(), nullable=True),
            _time(),
            sa.PrimaryKeyConstraint('id'),
        )
        op.create_index(
            f'ix_{table}_timestamp',
            table,
            [sa.text('timestamp DESC'), sa.text('id DESC')],
        )
        op.create_index(
            f'ix_{table}_experiment_timestamp',
            table,
            ['experiment_id', sa.text('timestamp DESC')],
        )
        op.create_index(f'ix_{table}_strategy', table, ['strategy'])

    op.create_table(
        'rag_cost_metrics',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('model', sa.Text(), nullable=False),
        sa.Column('section', sa.Text(), nullable=False),
        sa.Column('input_tokens', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('output_tokens', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('total_tokens', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('cost_input', sa.Double(), nullable=True),
        sa.Column('cost_output', sa.Double(), nullable=True),
        sa.Column('cost_total', sa.Double(), nullable=True),
        sa.Column('provider', sa.Text(), nullable=True),
        sa.Column('metadata', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        _time(),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(
        'ix_cost_metrics_timestamp', 'rag_cost_metrics', [sa.text('timestamp DESC')]
    )
    op.create_index('ix_cost_metrics_model', 'rag_cost_metrics', ['model'])
    op.create_index('ix_cost_metrics_section', 'rag_cost_metrics', ['section'])


def downgrade() -> None:
    for table in (
        'rag_cost_metrics',
        'rag_chunking_metrics_manual',
        'rag_chunking_metrics',
        'rag_full_metrics',
        'rag_generation_metrics',
        'rag_retrieval_metrics',
    ):
        op.drop_table(table)
