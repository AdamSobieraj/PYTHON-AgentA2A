"""Map domain errors onto HTTP status + the standard error envelope.

This is the only place that knows how a domain error becomes a response.
"""

from __future__ import annotations

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from agent_a2a.domain.errors import DomainError
from agent_a2a.schemas.errors import ErrorDetail, ErrorEnvelope

logger = structlog.get_logger(__name__)


def _json_safe(error: dict[str, object]) -> dict[str, object]:
    """Keep only what a client can serialize: ``ctx`` may hold arbitrary objects."""
    ctx = error.get('ctx')
    safe: dict[str, object] = {
        key: value
        for key, value in error.items()
        if key != 'ctx'
        and isinstance(value, (str, int, float, bool, type(None), list, dict))
    }
    if isinstance(ctx, dict):
        safe['ctx'] = {str(key): str(value) for key, value in ctx.items()}
    return safe


def register_exception_handlers(app: FastAPI) -> None:
    """Attach the envelope handlers to ``app``."""

    @app.exception_handler(DomainError)
    async def _domain_error_handler(request: Request, exc: DomainError) -> JSONResponse:
        request_id = getattr(request.state, 'request_id', None)
        logger.warning(
            'domain.error',
            code=exc.code,
            status=exc.status,
            path=request.url.path,
            request_id=request_id,
            **exc.context,
        )
        envelope = ErrorEnvelope(
            error=ErrorDetail(code=exc.code, message=exc.message),
            request_id=request_id,
            context=exc.context or None,
        )
        return JSONResponse(status_code=exc.status, content=envelope.model_dump())

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Pydantic rejected the request body/query.

        FastAPI's own 422 body is a bare ``{"detail": [...]}``; the rest of the
        API speaks the error envelope, so a client only ever parses one shape.
        """
        request_id = getattr(request.state, 'request_id', None)
        logger.info('validation.error', path=request.url.path, request_id=request_id)
        envelope = ErrorEnvelope(
            error=ErrorDetail(
                code='validation_error', message='Request failed validation.'
            ),
            request_id=request_id,
            # ``ctx`` can hold arbitrary objects (an exception, a model); only
            # the JSON-safe parts cross the boundary.
            context={'errors': [_json_safe(e) for e in exc.errors()]},
        )
        return JSONResponse(status_code=422, content=envelope.model_dump())

    @app.exception_handler(Exception)
    async def _unhandled_error_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        # Never leak internals; the release + request id map the bug to a build.
        request_id = getattr(request.state, 'request_id', None)
        logger.exception(
            'unhandled.error', path=request.url.path, request_id=request_id
        )
        envelope = ErrorEnvelope(
            error=ErrorDetail(code='internal_error', message='Internal server error.'),
            request_id=request_id,
        )
        return JSONResponse(status_code=500, content=envelope.model_dump())
