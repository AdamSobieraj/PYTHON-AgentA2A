"""Error envelope and health-response contracts."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class ErrorDetail(BaseModel):
    """One machine-readable problem."""

    code: str
    message: str


class ErrorEnvelope(BaseModel):
    """The single error shape every failing endpoint returns."""

    error: ErrorDetail
    request_id: str | None = None
    context: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    """``/healthz`` — liveness, plus the build identity this process is running."""

    status: str
    version: str
    commit: str | None = None
    environment: str | None = None


class ReadinessResponse(BaseModel):
    """``/readyz`` — readiness: every backing dependency reported reachable."""

    status: str
    checks: dict[str, bool]
