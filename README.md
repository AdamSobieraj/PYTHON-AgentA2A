# PYTHON-AgentA2A

An **A2A (agent-to-agent)** service: a ReAct agent built on `google-adk` that
uses the RAG tools exposed by an MCP server and serves them to clients over the
**A2A** protocol — HTTP (JSON-RPC + REST) and gRPC (`1.0`, plus a compatible
`0.3` endpoint).

The service is **self-contained**: it imports no code from any other platform
service. It talks to the others (MCP, ingestion, client) purely over the network
(HTTP/gRPC) and shares data through the database (Qdrant / Postgres).

---

## Architecture

```
                 ┌──────────────────────────────────────────────┐
   HTTP JSON-RPC │                                              │   A2A client
   HTTP REST ───▶│   agent_a2a  (google-adk ReAct agent)        │◀─── gRPC 1.0
   gRPC 1.0  ───▶│                                              │    gRPC 0.3
   gRPC 0.3  ───▶│   ┌────────────┐        ┌──────────────────┐ │
                 │   │  agent.py  │        │  agent_executor  │ │
                 │   │ (ReAct LLM)│───────▶│  (A2A Executor)  │ │
                 │   └─────┬──────┘        └────────┬─────────┘ │
                 │         │  MCP tools              │ metrics    │
                 └─────────┼─────────────────────────┼──────────┘
                           ▼                          ▼
                     MCP server (PYTHON-RagMcpServer)   Postgres (Stack B)
```

The code follows ports-and-adapters (hexagonal); see [CLAUDE.md](CLAUDE.md) for
the rules that govern the layout:

- `src/agent_a2a/ports/` — `typing.Protocol` interfaces, zero infrastructure imports.
- `src/agent_a2a/adapters/` — every vendor binding (`a2a/`, `mcp/`, `db/`,
  `http/`, `storage/`, `analytics/`, `checkpoint/`, `ratelimit/`, `clock/`);
  the only place that imports a vendor SDK.
- `src/agent_a2a/features/` — vertical slices (`agent/`, `metrics/`, `prompts/`),
  each with its own router, service and key builders.
- `src/agent_a2a/bootstrap.py` — the composition root: config → adapters →
  `Depends` providers → app factory. The only place that picks implementations.
- `src/agent_a2a/app/` — thin delivery layer: app factory, middleware,
  exception handlers, lifespan.
- `src/agent_a2a/schemas/` — pydantic contracts (the single source of truth for
  request/response bodies); `domain/`, `shared/`, `observability/`, `i18n/`.

---

## Requirements

- Python **≥ 3.12**
- [`uv`](https://docs.astral.sh/uv/)
- A reachable LLM (LM Studio / OpenAI) — `CHAT_BASE_URL`, `CHAT_MODEL`
- (optional) an MCP server with RAG tools, Postgres (metrics), Langfuse (tracing)

## Setup

```bash
cp .env.example .env      # fill in CHAT_BASE_URL / CHAT_MODEL / MCP URL
uv sync                   # creates .venv and installs dependencies
```

## Running (locally)

```bash
python -m agent_a2a \
  --host localhost \
  --port 10000 \
  --grpc-port 10001 \
  --compat-grpc-port 10002
```

| Port | Transport |
|------|-----------|
| `10000` | HTTP — JSON-RPC + REST (default `--port`) |
| `10001` | gRPC — A2A `1.0` (`--grpc-port`) |
| `10002` | gRPC — A2A `0.3` compat (`--compat-grpc-port`) |

Agent card: `http://<host>:10000/.well-known/agent.json`.

Health: `/healthz` (liveness) and `/readyz` (readiness).

## Docker

```bash
docker build -t python-agenta2a .
docker run --rm -it \
  -p 10000:10000 -p 10001:10001 -p 10002:10002 \
  --env-file .env \
  python-agenta2a
```

## Quality gate and tests

```bash
make check             # ruff format --check, ruff check, mypy, import/coverage checks, pytest
uv run pytest          # unit + contract tests (no infrastructure)
make test-integration  # Testcontainers tier (needs a Docker daemon)
```

`tests/` holds `tests/unit/` (pure logic), `tests/contracts/` (a shared suite run
against every port implementation), `tests/integration/` (feature flows through
the real composition root with outbound HTTP mocked) and `tests/e2e/` (journeys
against the built image). Some tests require running infrastructure
(LLM / MCP / Postgres).

## Configuration (short)

Key environment variables — see [`.env.example`](.env.example):

- `CHAT_BASE_URL`, `CHAT_MODEL` — **required**
- `CHAT_API_KEY`, `CHAT_PROVIDER`
- `A2A_AGENT_HOST`, `A2A_AGENT_URL`
- `INTERNAL_MCP_URL` — address of the MCP server exposing the RAG tools
- `LANGFUSE_ENABLED`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`
- `METRICS_STORAGE_TYPE` (`postgres` | `file`) + `METRICS_DB_*`

Non-secret, per-environment values (timeouts, limits, feature toggles) live in
the profiled JSON files under `config/` (`default.json` + `<profile>.json`,
deep-merged; `APP_PROFILE` selects the profile).

---

## Provenance

Extracted from the parent project `PYTHON-Agent-MCP` (package `buissnes_agent`,
subpackage `a2a_agent`) — code copied, no shared wheel. Imports remapped
`buissnes_agent.*` → `agent_a2a.*`.

## License

Released under the [MIT License](LICENSE) — see [LICENSE](LICENSE) for the full text.
Third-party components keep their own licenses; the dependency set is audited in CI
(`uv pip audit` / GitHub dependency review).