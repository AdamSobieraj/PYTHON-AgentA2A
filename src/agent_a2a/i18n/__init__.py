"""User-facing copy.

CLAUDE.md: *all user-facing strings emitted by the service go through i18n —
no hardcoded copy in feature logic; the default locale is ``en`` (also the
fallback).* Every message a client can read is a key here, translated per
request locale, never a literal in a service or a router.

Pure logic: no adapters, no I/O, no FastAPI.
"""

from __future__ import annotations

from agent_a2a.i18n.messages import (
    DEFAULT_LOCALE,
    SUPPORTED_LOCALES,
    Translator,
    translator_for,
)

__all__ = ['DEFAULT_LOCALE', 'SUPPORTED_LOCALES', 'Translator', 'translator_for']
