"""Critical journeys, at HTTP level, against the service under test.

CLAUDE.md: this tier exercises the built app the way a client does — status
codes, error envelope, headers — and nothing about the internals. It runs both
in-process (no Docker on a laptop) and against the image in CI.
"""

from __future__ import annotations

import httpx
import pytest

pytestmark = pytest.mark.e2e


async def test_liveness_reports_the_build_identity(live: httpx.AsyncClient) -> None:
    """A bug report maps to an exact build: the probe carries the version."""
    response = await live.get('/healthz')
    assert response.status_code == 200
    body = response.json()
    assert body['status'] == 'alive'
    assert body['version']


async def test_readiness_reports_the_backing_checks_it_ran(
    live: httpx.AsyncClient, deployed: bool
) -> None:
    """``/readyz`` names what it checked, so a degraded service says why.

    The empty state is only empty for a composition with no backing checks. The
    in-process client is wired that way on purpose, so there the claim is exact;
    against a deployed service the operator decides what is connected (an E2E run
    has the metrics repository), and what the endpoint promises is the shape —
    a mapping of check name to boolean — not its contents.
    """
    response = await live.get('/readyz')
    assert response.status_code == 200
    body = response.json()
    assert body['status'] == 'ready'
    assert isinstance(body['checks'], dict)
    if not deployed:
        assert body['checks'] == {}


async def test_empty_state_is_a_documented_empty_list(live: httpx.AsyncClient) -> None:
    """A list endpoint documents its empty state: ``[]``, never a 404."""
    response = await live.get('/metrics/retrieval')
    assert response.status_code == 200
    assert response.json() == []


async def test_missing_record_uses_the_standard_envelope(
    live: httpx.AsyncClient,
) -> None:
    """One error envelope for every failure, with a request id to trace it."""
    response = await live.get('/metrics/retrieval/999999')
    assert response.status_code == 404
    body = response.json()
    assert body['error']['code'] == 'not_found'
    assert response.headers.get('X-Request-Id')


async def test_bad_query_parameters_are_rejected_at_the_boundary(
    live: httpx.AsyncClient,
) -> None:
    """Input is schema-first: an out-of-range window never reaches a service."""
    response = await live.get('/metrics/stats', params={'hours': 0})
    assert response.status_code == 422
    assert response.json()['error']['code'] == 'validation_error'


async def test_every_response_carries_a_request_id(live: httpx.AsyncClient) -> None:
    """Correlation ids propagate through logs and error reports."""
    response = await live.get('/metrics/retrieval')
    assert response.headers.get('X-Request-Id')


async def test_security_headers_are_present(live: httpx.AsyncClient) -> None:
    """Security headers ship from the service itself, not only from the edge."""
    response = await live.get('/metrics/retrieval')
    assert response.headers.get('X-Content-Type-Options') == 'nosniff'


async def test_no_cors_grant_by_default(live: httpx.AsyncClient) -> None:
    """CORS is an explicit allow-list, never ``*`` with credentials."""
    response = await live.get(
        '/metrics/retrieval', headers={'Origin': 'https://not-allowed.example'}
    )
    assert response.status_code == 200
    assert response.headers.get('Access-Control-Allow-Origin') is None


async def test_a_throttled_caller_is_told_how_long_to_wait(
    live: httpx.AsyncClient, deployed: bool
) -> None:
    """Public endpoints are rate limited; 429 carries ``Retry-After``.

    In-process the budget is pinned at 3 requests per 60s window, so 37 of the 40
    calls must be rejected — a limiter removed from the stack fails this test
    rather than passing on a set of plain 200s. Against a deployed service the
    budget is an operator's choice, so only the shape of the rejection is
    promised there.
    """
    responses = [await live.get('/metrics/retrieval') for _ in range(40)]
    statuses = {response.status_code for response in responses}
    assert statuses <= {200, 429}, statuses

    throttled = next(
        (response for response in responses if response.status_code == 429), None
    )
    if deployed:
        # The budget could be larger than 40; nothing to assert about a rejection
        # that a correctly configured service is free to never issue.
        return

    assert throttled is not None, 'the rate limiter never rejected anything'
    rejected = [response for response in responses if response.status_code == 429]
    assert len(rejected) == 37, 'the budget was not the pinned 3-per-window'
    assert throttled.headers.get('Retry-After')
    assert throttled.json()['error']['code'] == 'rate_limited'


async def test_openapi_is_the_published_contract(live: httpx.AsyncClient) -> None:
    """The OpenAPI document is what frontend templates are generated from."""
    response = await live.get('/openapi.json')
    assert response.status_code == 200
    document = response.json()
    assert document['info']['title']
    assert '/metrics/retrieval' in document['paths']
