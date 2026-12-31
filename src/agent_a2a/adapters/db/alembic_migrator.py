"""Alembic migration runner.

The application never issues DDL of its own. This adapter is the one path schema
changes take, and it calls the same Alembic API ``make migrate`` drives, so a
migration applied at startup and one applied from a shell are identical work.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import structlog
from alembic import command
from alembic.config import Config

from agent_a2a.domain.errors import TransientError
from agent_a2a.shared.paths import find_project_root

logger = structlog.get_logger(__name__)

#: Where ``alembic.ini`` lives. Found by marker, so a non-editable install
#: (the runtime image) resolves it the same way a source checkout does.
DEFAULT_PROJECT_ROOT: Final = find_project_root(Path(__file__))


class AlembicSchemaMigrator:
    """Applies ``migrations/`` to the database the settings name."""

    def __init__(self, project_root: Path | None = None) -> None:
        self._project_root = project_root or DEFAULT_PROJECT_ROOT

    def __call__(self, *, to_revision: str = 'head') -> None:
        ini = self._project_root / 'alembic.ini'
        if not ini.exists():
            raise TransientError(f'Alembic configuration not found at {ini}.')
        config = Config(str(ini))
        # Alembic's own logging is noisy at INFO; the structured line below is
        # the one that reaches the log pipeline.
        try:
            command.upgrade(config, to_revision)
        except Exception as exc:  # alembic raises its own hierarchy
            logger.error('migrations.failed', error=str(exc))
            raise TransientError(f'Migration to {to_revision!r} failed.') from exc
        logger.info('migrations.applied', to_revision=to_revision)
