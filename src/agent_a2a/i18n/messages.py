"""Message catalogues.

A catalogue is a plain mapping from a stable key to its copy in one locale.
gettext would do the same job with ``.po`` files; until a second locale beyond
the ones below is actually shipped, an in-process catalogue keeps the build free
of a compilation step while preserving the rule that matters: **feature logic
never contains user-facing copy.**

Adding a locale is adding one entry to :data:`CATALOGUES` — the fallback is
always ``en``, so a missing key or an unknown locale degrades to English rather
than to a KeyError at request time.
"""

from __future__ import annotations

from typing import Final

DEFAULT_LOCALE: Final = 'en'
SUPPORTED_LOCALES: Final = ('en', 'pl')

#: key -> locale -> copy. ``{placeholder}`` fields are filled by the caller.
CATALOGUES: Final[dict[str, dict[str, str]]] = {
    'error.not_found.retrieval': {
        'en': 'Retrieval metrics {retrieval_id} not found.',
        'pl': 'Nie znaleziono metryk retrieval {retrieval_id}.',
    },
    'error.validation.negative': {
        'en': '{field} must not be negative.',
        'pl': '{field} nie może być ujemne.',
    },
    'error.validation.token_sum': {
        'en': 'total_tokens must equal input_tokens + output_tokens.',
        'pl': 'total_tokens musi równać się input_tokens + output_tokens.',
    },
    'error.rate_limited': {
        'en': 'Too many requests; retry later.',
        'pl': 'Zbyt wiele żądań; spróbuj później.',
    },
    'agent.runtime_ready': {
        'en': (
            'Agent runtime ready. Prompt source: {prompt_source}. '
            'Total tools available: {tool_count}.'
        ),
        'pl': (
            'Środowisko agenta gotowe. Źródło promptu: {prompt_source}. '
            'Liczba dostępnych narzędzi: {tool_count}.'
        ),
    },
    'error.agent.message_required': {
        'en': 'A user message is required.',
        'pl': 'Wiadomość użytkownika jest wymagana.',
    },
    'error.agent.text_input_required': {
        'en': 'A text input message is required.',
        'pl': 'Wymagana jest wiadomość tekstowa.',
    },
    'error.agent.task_ids_required': {
        'en': 'Both task_id and context_id are required.',
        'pl': 'Wymagane są task_id oraz context_id.',
    },
    'error.agent.provider_rejected': {
        'en': 'The language model rejected the request: {provider_message}',
        'pl': 'Model językowy odrzucił żądanie: {provider_message}',
    },
    'error.agent.upstream_timeout': {
        'en': (
            'A required upstream service timed out while processing this '
            'request. Please try again.'
        ),
        'pl': (
            'Wymagana usługa upstream przekroczyła limit czasu podczas '
            'przetwarzania tego żądania. Spróbuj ponownie.'
        ),
    },
    'error.agent.upstream_http_error': {
        'en': 'A required upstream service returned an HTTP error: {provider_message}',
        'pl': 'Wymagana usługa upstream zwróciła błąd HTTP: {provider_message}',
    },
    'error.agent.context_window': {
        'en': (
            'The conversation context is too large for the configured model. '
            'This request used {input_tokens} input tokens, but the model '
            'only supports {max_tokens}. Start a fresh context or trim '
            'earlier conversation history, then try again.'
        ),
        'pl': (
            'Kontekst rozmowy jest zbyt duży dla skonfigurowanego modelu. '
            'To żądanie użyło {input_tokens} tokenów wejściowych, a model '
            'obsługuje tylko {max_tokens}. Rozpocznij nowy kontekst lub skróć '
            'wcześniejszą historię rozmowy, a potem spróbuj ponownie.'
        ),
    },
    'error.unknown_storage_backend': {
        'en': 'Unknown metrics storage backend {backend!r}.',
        'pl': 'Nieznany backend metryk: {backend!r}.',
    },
}


class Translator:
    """Resolves message keys for one locale, falling back to ``en``."""

    def __init__(self, locale: str = DEFAULT_LOCALE) -> None:
        self.locale = locale if locale in SUPPORTED_LOCALES else DEFAULT_LOCALE

    def __call__(self, key: str, **placeholders: object) -> str:
        catalogue = CATALOGUES.get(key)
        if catalogue is None:
            # A missing key is a bug, but it must not take down a request: the
            # key itself is the least-bad user-facing string.
            return key
        template = catalogue.get(self.locale) or catalogue[DEFAULT_LOCALE]
        return template.format(**placeholders) if placeholders else template


def translator_for(locale: str | None) -> Translator:
    """Pick a translator, tolerating an unset or unknown locale."""
    return Translator(locale or DEFAULT_LOCALE)
