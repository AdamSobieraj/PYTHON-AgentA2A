# PYTHON-AgentA2A — quality gate.
#
# CLAUDE.md: "A task is done only when the quality gate is green." The gate is
# `make check`; nothing else decides whether a change is finished.
#
#   make check              format -> lint -> mypy -> import smoke -> tests+coverage
#   make test-integration   Testcontainers tier (needs a working Docker daemon)
#   make e2e                HTTP-level journeys against the built image
#   make dev                uvicorn dev server with autoreload

.DEFAULT_GOAL := check

.PHONY: check lint format typecheck smoke compose test test-cov test-contracts test-integration e2e dev clean migrate

## The single quality gate (CLAUDE.md definition of done).
check: format lint typecheck smoke compose test-cov

lint:
	uv run ruff check .

format:
	uv run ruff format --check .

typecheck:
	uv run mypy .

## Structural smoke: every first-party module imports without touching the
## network or a database (same check CI runs before building the image).
smoke:
	uv run python scripts/check_imports.py

## Local-dev infrastructure must use the same image tags the tests pin.
compose:
	uv run python scripts/check_compose.py

test:
	uv run pytest

## Unit tier + the per-layer coverage rule (domain/, schemas/, observability/,
## config loading — the thresholds live in scripts/check_coverage.py).
test-cov:
	uv run python scripts/check_coverage.py

## Port contract tier: one suite run against every implementation of a port.
## Server-free by default; with a Docker daemon it also runs against the real
## Postgres (the same expectations, the real query planner).
test-contracts:
	uv run pytest tests/contracts -m "not live"

test-contracts-docker:
	AGENT_A2A_DOCKER_TESTS=1 uv run pytest tests/contracts -m "not live"

## Docker tier: real Postgres/Redis from Testcontainers, tags pinned in
## tests/containers.py. No object storage: this service has no storage port, so
## there is nothing for a MinIO container to serve (see docker-compose.yml).
test-integration: test-contracts-docker
	AGENT_A2A_DOCKER_TESTS=1 uv run pytest tests/integration -m "not live"

## HTTP-level journeys against the built image.
e2e:
	uv run pytest tests/e2e

## Apply the Alembic migrations against the configured database.
migrate:
	uv run alembic upgrade head

dev:
	uv run uvicorn "agent_a2a.app.factory:create_app" --factory --reload

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage coverage.json
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +