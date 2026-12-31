"""Alembic environment.

The URL comes from the application's own validated settings, never from a string
in this file or in ``alembic.ini`` — a migration must not be able to point at a
database the service would refuse to connect to.

Offline (``--sql``) mode is deliberately unavailable: this schema uses
Postgres-only constructs, and emitting a SQL file for a human to run by hand is
exactly the "manual DDL" CLAUDE.md rules out.
"""

from __future__ import annotations

from urllib.parse import quote

from alembic import context
from sqlalchemy import create_engine, pool

from agent_a2a.config import get_settings

config = context.config

if context.is_offline_mode():
    raise RuntimeError(
        'Offline (--sql) migrations are disabled: apply them against a real '
        'Postgres (`make migrate`, or the Testcontainers tier).'
    )


def _database_url() -> str:
    """Build the SQLAlchemy URL from the validated ``METRICS_DB_*`` settings."""
    db = get_settings().metrics.db
    user = quote(db.user, safe='')
    password = quote(db.password.get_secret_value(), safe='')
    return f'postgresql+psycopg2://{user}:{password}@{db.host}:{db.port}/{db.name}'


def run_migrations_online() -> None:
    """Apply pending migrations over a real connection."""
    connectable = create_engine(_database_url(), poolclass=pool.NullPool, future=True)
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=None,
            transaction_per_migration=True,
        )
        with context.begin_transaction():
            context.run_migrations()


run_migrations_online()
