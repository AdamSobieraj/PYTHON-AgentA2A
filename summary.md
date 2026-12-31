# Summary — features of the PYTHON-AgentA2A project

## Main product — the A2A agent

- An A2A (agent-to-agent) protocol agent built on google-adk (ReAct) that pulls its tools from MCP servers.
- Served simultaneously over HTTP (JSON-RPC / REST) and gRPC — with 1.0 and 0.3 backward compatibility.
- `features/agent/`: the agent card (`card.py`), the executor (`executor.py`) and a service (`service.py`) built on the LangGraph graph.

## RAG observability (the second feature slice)

- Metrics collection: retrieval phases (hits, score, latency), generation (tokens, cost), chunking runs (E1–E4 experiments), token cost per model/section.
- 7 `/metrics/*` endpoints (retrieval, retrieval/{id}, generation, chunking, chunking/manual, cost, stats) + aggregates: avg, p50/p95/p99 latency, count of empty-result queries.
- `collector.py` computes metrics from the vector results; `service.py` / `router.py` expose them as an API.

## Infrastructure layer (hexagonal)

- Ports (`ports/`): `MetricsRepository`, `Clock`, `Tracer`, `RateLimiter`, `McpConnectionParamsProvider` — zero infrastructure imports.
- Adapters (`adapters/`): metrics as JSONL file / in-memory / Postgres (psycopg2 + connection pool), the system clock, Langfuse for tracing, auth, flags, analytics, errors, HTTP.
- `bootstrap.py` is the only composition root — adapter selection follows configuration, not branches inside features.

## Delivery and security

- FastAPI factory, middleware, exception handlers, `/healthz` and `/readyz` probes.
- Configuration: `config.py` (pydantic-settings, the only place reading `os.environ`) + JSON profiles with deep merge.
- structlog + PII masking, boundary validation (pydantic v2), SSRF guard, CORS allow-list.

## Tests

- `tests/unit` and `tests/contracts` are green: 292 tests in total; ruff and mypy `--strict` pass (113 files formatted, 111 source files type-checked).
- All five ports now have a shared, parameterized contract suite (`tests/contracts/`), run against every implementation.
- Outstanding relative to CLAUDE.md: the Testcontainers tier (Docker is not available to this user), `tests/e2e`, `migrations/` (Alembic), and the `security.yml` workflow — deferred on purpose (section B of `CODE_REVIEW.md`).

## Contract-layer state (closed out in this round)

- The filtering / sorting / pagination / aggregation rules live in one place: `src/agent_a2a/domain/metrics.py`.
- The three duplicating in-memory implementations were merged into one: `src/agent_a2a/adapters/db/metrics_memory.py`, re-exported from `tests/fakes.py`.
- The contract suite `tests/contracts/test_metrics_repository.py` is parameterized by `tests/contracts/conftest.py` — adding an adapter to the list immediately subjects it to the same expectations.
- `tests/containers.py` holds the pinned image tags in one place; the `docker` marker and the `testcontainers` dependency are declared in `pyproject.toml`.