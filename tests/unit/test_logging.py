"""Unit tests for the structured logging pipeline (``observability/logging.py``).

These assert the privacy contract end to end: whatever a caller passes to a log
call must be masked *before* it reaches a log sink, in both render modes.
"""

import json
import logging
from collections.abc import Iterator

import pytest
import structlog

from agent_a2a.observability.logging import configure_logging, get_logger


@pytest.fixture
def restore_logging() -> Iterator[None]:
    """Undo the process-global logging changes ``configure_logging`` makes."""
    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    saved_level = root.level
    saved_uvicorn = {
        name: (list(logging.getLogger(name).handlers), logging.getLogger(name).level)
        for name in ('uvicorn', 'uvicorn.error', 'uvicorn.access')
    }
    yield
    root.handlers = saved_handlers
    root.setLevel(saved_level)
    for name, (handlers, level) in saved_uvicorn.items():
        logger = logging.getLogger(name)
        logger.handlers = handlers
        logger.setLevel(level)


def _last_record(caplog: pytest.LogCaptureFixture) -> logging.LogRecord:
    assert caplog.records, 'expected the pipeline to emit a record'
    return caplog.records[-1]


def test_json_logs_mask_pii_before_the_sink(
    caplog: pytest.LogCaptureFixture, restore_logging: None
) -> None:
    configure_logging(json_logs=True)
    caplog.set_level(logging.INFO)

    get_logger('test').info('user request', email='jan.kowalski@example.com')

    payload = json.loads(_last_record(caplog).getMessage())
    assert 'jan.kowalski@example.com' not in json.dumps(payload)
    assert payload['email'] == 'j***@***.***'
    assert payload['level'] == 'info'
    assert payload['logger'] == 'test'


def test_console_logs_mask_pii_before_the_sink(
    caplog: pytest.LogCaptureFixture, restore_logging: None
) -> None:
    configure_logging(json_logs=False)
    caplog.set_level(logging.INFO)

    get_logger('test').info('user request', token='super-secret-token')

    message = _last_record(caplog).getMessage()
    assert 'super-secret-token' not in message
    assert '***' in message


def test_level_filtering_and_contextvars(
    caplog: pytest.LogCaptureFixture, restore_logging: None
) -> None:
    configure_logging(level=logging.WARNING, json_logs=True)
    caplog.set_level(logging.DEBUG)

    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id='req-1')

    get_logger('test').info('dropped')
    assert caplog.records == []

    get_logger('test').warning('kept', token='secret')
    payload = json.loads(_last_record(caplog).getMessage())
    assert payload['event'] == 'kept'
    assert payload['token'] == '***'
    assert payload['request_id'] == 'req-1'


def test_stdlib_loggers_are_routed_once(restore_logging: None) -> None:
    configure_logging(json_logs=True)

    for name in ('uvicorn', 'uvicorn.error', 'uvicorn.access'):
        handlers = logging.getLogger(name).handlers
        assert len(handlers) == 1
        assert handlers[0].formatter is not None
        record = logging.LogRecord(name, logging.INFO, __file__, 1, 'msg', (), None)
        # Message-only formatting keeps vendor logs from being double-prefixed.
        assert handlers[0].formatter.format(record) == 'msg'


def test_get_logger_returns_a_usable_logger(restore_logging: None) -> None:
    configure_logging(json_logs=True)

    logger = get_logger('agent_a2a.test')
    assert callable(logger.info)
    assert callable(logger.bind)
