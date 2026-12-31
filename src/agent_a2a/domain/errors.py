"""Domain errors.

Services raise these; the exception handlers in ``app/`` map them to an HTTP
status and the standard error envelope. Adapters translate vendor/library
exceptions into these at the boundary.

Nothing in this module imports infrastructure.
"""

from __future__ import annotations


class DomainError(Exception):
    """Base class for every domain error. Carries a stable machine-readable code."""

    code: str = 'domain_error'
    status: int = 500

    def __init__(
        self, message: str, *, context: dict[str, object] | None = None
    ) -> None:
        super().__init__(message)
        self.message = message
        self.context: dict[str, object] = context or {}


class ConfigurationError(DomainError):
    """Misconfiguration. Always fatal at startup — never silently degraded."""

    code = 'configuration_error'
    status = 500


class NotFoundError(DomainError):
    code = 'not_found'
    status = 404


class UnauthorizedError(DomainError):
    code = 'unauthorized'
    status = 401


class ForbiddenError(DomainError):
    code = 'forbidden'
    status = 403


class ValidationError(DomainError):
    code = 'validation_error'
    status = 422


class ConflictError(DomainError):
    code = 'conflict'
    status = 409


class TransientError(DomainError):
    """Retryable failure. Retry logic keys off this, with backoff + jitter."""

    code = 'transient_error'
    status = 503


class RateLimitedError(DomainError):
    """The caller exhausted its budget. Carries the ``Retry-After`` header."""

    code = 'rate_limited'
    status = 429
