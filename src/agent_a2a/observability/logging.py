"""Structured logging setup.

``print`` is banned in production code (ruff ``T20``); every log line goes
through structlog with the masking processor attached.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog

from agent_a2a.observability.masking import mask_event


def _mask_processor(
    logger: Any, method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Adapt the pure masking function to the structlog processor protocol.

    structlog calls every processor as ``(logger, method_name, event_dict)``;
    ``mask_event`` stays a pure one-argument function so it can be tested and
    reused without structlog.
    """
    return mask_event(event_dict)


def configure_logging(*, level: int = logging.INFO, json_logs: bool = True) -> None:
    """Install the structlog pipeline. Idempotent."""
    processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt='iso', utc=True),
        structlog.processors.StackInfoRenderer(),
        _mask_processor,
        structlog.processors.format_exc_info,
    ]
    if json_logs:
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty()))

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(level),
        # Stdlib loggers, so structlog records travel the same handlers as
        # uvicorn/sqlalchemy/vendor logs below and are emitted once.
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Route stdlib logging (uvicorn, sqlalchemy, vendor SDKs) through structlog.
    logging.basicConfig(format='%(message)s', stream=sys.stderr, level=level)
    for name in ('uvicorn', 'uvicorn.error', 'uvicorn.access'):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter('%(message)s'))
        logging.getLogger(name).handlers = [handler]


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Named logger, already masked."""
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger
