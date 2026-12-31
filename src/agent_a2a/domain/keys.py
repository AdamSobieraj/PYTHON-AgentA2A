"""One place per domain for API paths, cache keys and metric identifiers.

Rule: no route, table, queue or header name is a string literal scattered across
routers and adapters — it is named here.
"""

from __future__ import annotations

from typing import Final

# --- Known values (validated against configuration) --------------------------

KNOWN_METRICS_STORAGES: Final[frozenset[str]] = frozenset({'file', 'postgres'})

# --- A2A transport paths --------------------------------------------------

A2A_PREFIX: Final[str] = '/a2a'
JSONRPC_PATH: Final[str] = '/a2a/jsonrpc'
REST_PATH: Final[str] = '/a2a/rest'
REST_TASKS_PATH: Final[str] = '/a2a/rest/tasks'
AGENT_CARD_PATH: Final[str] = '/.well-known/agent-card.json'

# --- Operational endpoints -------------------------------------------------

HEALTHZ_PATH: Final[str] = '/healthz'
READYZ_PATH: Final[str] = '/readyz'

# --- Headers -----------------------------------------------------------------

REQUEST_ID_HEADER: Final[str] = 'X-Request-Id'
IDEMPOTENCY_KEY_HEADER: Final[str] = 'Idempotency-Key'
ACCEPT_LANGUAGE_HEADER: Final[str] = 'Accept-Language'

# Rate-limit budget, echoed on every response so a client can self-throttle.
RATELIMIT_LIMIT_HEADER: Final[str] = 'X-RateLimit-Limit'
RATELIMIT_REMAINING_HEADER: Final[str] = 'X-RateLimit-Remaining'
RATELIMIT_RETRY_AFTER_HEADER: Final[str] = 'Retry-After'

# --- Protocol bindings (A2A agent card) --------------------------------------

BINDING_JSONRPC: Final[str] = 'JSONRPC'
BINDING_HTTP_JSON: Final[str] = 'HTTP+JSON'
BINDING_GRPC: Final[str] = 'GRPC'

PROTOCOL_VERSION_1_0: Final[str] = '1.0'
PROTOCOL_VERSION_0_3: Final[str] = '0.3'

# --- Metrics storage -------------------------------------------------------

METRICS_TABLE_RETRIEVAL: Final[str] = 'rag_retrieval_metrics'
METRICS_TABLE_GENERATION: Final[str] = 'rag_generation_metrics'
METRICS_TABLE_FULL: Final[str] = 'rag_full_metrics'
METRICS_TABLE_CHUNKING: Final[str] = 'rag_chunking_metrics'
METRICS_TABLE_CHUNKING_MANUAL: Final[str] = 'rag_chunking_metrics_manual'
METRICS_TABLE_COST: Final[str] = 'rag_cost_metrics'

# --- Metrics sections (cost attribution) --------------------------------------

SECTION_EMBEDDING: Final[str] = 'embedding'
SECTION_CHUNKING_AGENTIC: Final[str] = 'chunking_agentic'
SECTION_AGENT_GENERATION: Final[str] = 'agent_generation'
