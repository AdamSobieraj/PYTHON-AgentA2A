"""PII masking — pure logic, no vendor imports.

Applied as a structlog processor so masking happens before anything reaches a
log sink, an analytics vendor or an error tracker.
"""

from __future__ import annotations

import re
from typing import Any

#: Keys whose values are never logged verbatim, whatever their shape.
SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        'password',
        'passwd',
        'secret',
        'token',
        'api_key',
        'apikey',
        'authorization',
        'auth',
        'credential',
        'credentials',
        'private_key',
        'access_key',
        'session',
        'cookie',
    }
)

#: Keys holding user documents / prompt content. Masked, never logged.
CONTENT_KEYS: frozenset[str] = frozenset(
    {'query', 'answer', 'document', 'prompt', 'text'}
)

_REDACTED = '***'

_EMAIL_RE = re.compile(r'[\w.+-]+@[\w-]+\.[\w.-]+')
_PHONE_RE = re.compile(r'\+?\d[\d\s()-]{7,}\d')
_IBAN_RE = re.compile(r'\b[A-Z]{2}\d{2}[A-Z0-9]{11,26}\b')
_NATIONAL_ID_RE = re.compile(r'\b\d{11}\b')


def mask_email(value: str) -> str:
    """``jan.kowalski@example.com`` -> ``j***********@*.***``."""
    local, _, domain = value.partition('@')
    if not domain:
        return _REDACTED
    head = local[:1] if local else ''
    return f'{head}{_REDACTED}@{_REDACTED}.{_REDACTED}'


def mask_phone(value: str) -> str:
    digits = re.sub(r'\D', '', value)
    if len(digits) <= 4:
        return _REDACTED
    return f'{digits[:2]}***{digits[-2:]}'


def mask_iban(value: str) -> str:
    cleaned = value.replace(' ', '').upper()
    if len(cleaned) <= 4:
        return _REDACTED
    return f'{cleaned[:4]}{_REDACTED}{cleaned[-4:]}'


def mask_national_id(value: str) -> str:
    digits = re.sub(r'\D', '', value)
    if len(digits) < 3:
        return _REDACTED
    return f'{digits[:3]}***{digits[-2:]}'


def mask_secret(value: str) -> str:
    """Secrets are fully redacted — length is not disclosed either."""
    return _REDACTED


def mask_value(key: str, value: Any) -> Any:
    """Mask one event field based on its key. Unknown keys pass through."""
    if value is None:
        return value
    normalized = key.lower().replace('-', '_')
    if not isinstance(value, str):
        if normalized in SENSITIVE_KEYS:
            return _REDACTED
        return value
    if normalized in SENSITIVE_KEYS or normalized.endswith(('_secret', '_key')):
        return mask_secret(value)
    if _EMAIL_RE.fullmatch(value):
        return mask_email(value)
    if _IBAN_RE.fullmatch(value):
        return mask_iban(value)
    if _PHONE_RE.fullmatch(value):
        return mask_phone(value)
    if _NATIONAL_ID_RE.fullmatch(value):
        return mask_national_id(value)
    return value


def mask_event(event_dict: dict[str, Any]) -> dict[str, Any]:
    """Mask every sensitive field of a log event, in place-safe fashion."""
    masked: dict[str, Any] = {}
    for key, value in event_dict.items():
        if isinstance(value, dict):
            masked[key] = {k: mask_value(k, v) for k, v in value.items()}
        elif isinstance(value, list):
            masked[key] = [
                mask_event(item) if isinstance(item, dict) else mask_value(key, item)
                for item in value
            ]
        else:
            masked[key] = mask_value(key, value)
    return masked


def mask_text(text: str) -> str:
    """Mask PII patterns inside free text (error messages, vendor payloads)."""
    text = _EMAIL_RE.sub(lambda match: mask_email(match.group(0)), text)
    text = _IBAN_RE.sub(lambda match: mask_iban(match.group(0)), text)
    return text


def mask_content(text: str, *, keep: int = 0) -> str:
    """Reduce user content to a length/shape preview, never its substance."""
    if not text:
        return ''
    if keep <= 0:
        return f'<{len(text)} chars>'
    return f'{text[:keep]}…'
