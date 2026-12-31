"""Pinned container images used by the Testcontainers tier and by local dev.

CLAUDE.md: *"Image versions are pinned in one place per dependency … never as
ad-hoc strings scattered across tests; Renovate/Dependabot bumps them."* This
module is that place. ``docker-compose.yml`` and the CI workflows take their
tags from here so that "works in test" and "works locally" mean the same thing.

Nothing here talks to Docker on import — importing this module must stay cheap
and side-effect free, because every tier imports it.
"""

from __future__ import annotations

from typing import Final

#: Postgres — the persistence tier. Bump in step with ``migrations/``.
POSTGRES_IMAGE: Final = 'postgres:16.4-alpine'

#: Redis — cache/queue tier, once a feature uses it.
REDIS_IMAGE: Final = 'redis:7.4-alpine'

#: S3-compatible object storage tier, once a feature uses it.
MINIO_IMAGE: Final = 'minio/minio:RELEASE.2024-08-17T01-24-54Z'

#: Testcontainers waits for a healthy service before the first test runs. The
#: wait strategies live with the fixture that starts the container, not here.
DEFAULT_WAIT_TIMEOUT_SECONDS: Final = 60
