"""Request-scoped middleware: correlation id, security headers, rate limiting."""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import structlog
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from agent_a2a.domain.keys import (
    ACCEPT_LANGUAGE_HEADER,
    RATELIMIT_LIMIT_HEADER,
    RATELIMIT_REMAINING_HEADER,
    RATELIMIT_RETRY_AFTER_HEADER,
    REQUEST_ID_HEADER,
)
from agent_a2a.i18n import SUPPORTED_LOCALES
from agent_a2a.ports.ratelimit import Decision, RateLimiter

logger = structlog.get_logger(__name__)

#: Security headers shipped by the service. The edge/CDN may add more; these are
#: the minimum the application guarantees on its own.
SECURITY_HEADERS: dict[str, str] = {
    'X-Content-Type-Options': 'nosniff',
    'X-Frame-Options': 'DENY',
    'Referrer-Policy': 'no-referrer',
    'Permissions-Policy': 'geolocation=(), microphone=(), camera=()',
}


class CorrelationMiddleware(BaseHTTPMiddleware):
    """Assign a request id, bind it to the log context, and echo it back.

    An inbound ``Request-Id`` is honoured when present (tracing across services)
    and reused on the response so a client can correlate a failure.
    """

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        request.state.request_id = request_id

        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        try:
            response = await call_next(request)
        except Exception:
            structlog.contextvars.unbind_contextvars('request_id')
            raise

        response.headers[REQUEST_ID_HEADER] = request_id
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        return response


#: Paths that carry no public budget: the probes must stay answerable even when
#: a client is being throttled, or a load balancer would evict a healthy
#: replica that is merely rate-limited.
UNTHROTTLED_PATHS: frozenset[str] = frozenset({'/healthz', '/readyz'})


@dataclass(frozen=True)
class RateLimitPolicy:
    """The budget a :class:`RateLimitMiddleware` enforces."""

    limit: int
    window_seconds: int


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Budget the public HTTP surface, keyed by client identity.

    The limiter is a port, so the same middleware runs on an in-memory counter
    (single process) or a shared one (fleet) without changing here.
    """

    def __init__(
        self,
        app: object,
        *,
        limiter: RateLimiter,
        policy: RateLimitPolicy,
        enabled: bool = True,
    ) -> None:
        super().__init__(app)  # type: ignore[arg-type]  # Starlette types the app as Any
        self._limiter = limiter
        self._policy = policy
        self._enabled = enabled

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if not self._enabled or request.url.path in UNTHROTTLED_PATHS:
            return await call_next(request)

        decision = self._limiter.hit(
            client_identity(request),
            limit=self._policy.limit,
            window_seconds=self._policy.window_seconds,
        )

        if not decision.allowed:
            return _throttled(
                decision, negotiate_locale(request.headers.get(ACCEPT_LANGUAGE_HEADER))
            )

        response = await call_next(request)
        response.headers[RATELIMIT_LIMIT_HEADER] = str(self._policy.limit)
        response.headers[RATELIMIT_REMAINING_HEADER] = str(decision.remaining)
        return response


def client_identity(request: Request) -> str:
    """Key the budget by the caller: the forwarded client, else the socket.

    ``X-Forwarded-For`` is only honoured as the *first* hop; a client that
    appends its own value cannot forge a different key by rewriting later ones.
    """
    forwarded = request.headers.get('x-forwarded-for')
    if forwarded:
        first = forwarded.split(',')[0].strip()
        if first:
            return first
    client = request.client
    return client.host if client is not None else 'unknown'


def _throttled(decision: Decision, locale: str) -> JSONResponse:
    """429 in the standard error envelope, with the retry headers.

    The copy is the caller's language, not the deployment default: a Polish
    client is told in Polish that it must wait.
    """
    from agent_a2a.domain.errors import RateLimitedError
    from agent_a2a.i18n import translator_for
    from agent_a2a.schemas.errors import ErrorDetail, ErrorEnvelope

    error = RateLimitedError(translator_for(locale)('error.rate_limited'))
    headers = {
        RATELIMIT_RETRY_AFTER_HEADER: str(decision.retry_after),
        RATELIMIT_REMAINING_HEADER: '0',
    }
    envelope = ErrorEnvelope(error=ErrorDetail(code=error.code, message=error.message))
    return JSONResponse(
        status_code=error.status,
        content=envelope.model_dump(),
        headers=headers,
    )


class LocaleMiddleware(BaseHTTPMiddleware):
    """Pick the message locale for one request from ``Accept-Language``.

    The request locale is bound to ``request.state.locale`` and into the log
    context; feature code reads it through ``i18n.translator_for`` rather than
    parsing the header itself.
    """

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request.state.locale = negotiate_locale(
            request.headers.get(ACCEPT_LANGUAGE_HEADER)
        )
        structlog.contextvars.bind_contextvars(locale=request.state.locale)
        return await call_next(request)


def negotiate_locale(header: str | None) -> str:
    """First supported language tag in the client's preference order."""
    if not header:
        return SUPPORTED_LOCALES[0]
    for part in header.split(','):
        tag = part.split(';')[0].strip().split('-')[0].lower()
        if tag in SUPPORTED_LOCALES:
            return tag
    return SUPPORTED_LOCALES[0]
