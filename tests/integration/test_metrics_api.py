"""Feature flows through the real composition: routers, service, handlers.

These exercise the delivery layer end to end — request validation, the metrics
service, the domain errors mapped to the standard envelope — with the fakes on
the ports. Nothing here reaches the network: the ``outbound`` fixture makes an
unmocked call fail the test.
"""

from __future__ import annotations

import httpx
import pytest
import respx

from agent_a2a.domain.errors import ValidationError
from agent_a2a.domain.keys import REQUEST_ID_HEADER
from agent_a2a.features.metrics import MetricsService
from agent_a2a.schemas.errors import ErrorEnvelope
from agent_a2a.schemas.metrics import (
    ChunkingRunMetrics,
    CostMetrics,
    RetrievalMetrics,
    RetrievalMetricsRow,
)
from tests import fixtures


async def test_the_empty_state_is_a_documented_empty_list(
    client: httpx.AsyncClient,
) -> None:
    """A list endpoint with nothing stored answers ``[]``, not a 404."""
    response = await client.get('/metrics/retrieval')
    assert response.status_code == 200
    assert response.json() == []


async def test_a_recorded_retrieval_is_readable_over_http(
    client: httpx.AsyncClient,
    service: MetricsService,
) -> None:
    record = fixtures.retrieval_metrics()
    service.record_retrieval(record)

    body = (await client.get('/metrics/retrieval')).json()
    assert len(body) == 1
    assert body[0]['query'] == record.query
    assert body[0]['strategy'] == 'hybrid'


async def test_a_missing_record_is_the_standard_error_envelope(
    client: httpx.AsyncClient,
) -> None:
    """404 carries the envelope, a request id, and the machine-readable code."""
    response = await client.get('/metrics/retrieval/999')
    assert response.status_code == 404

    envelope = ErrorEnvelope.model_validate(response.json())
    assert envelope.error.code == 'not_found'
    assert envelope.request_id == response.headers[REQUEST_ID_HEADER]


async def test_an_invalid_query_parameter_is_rejected_at_the_boundary(
    client: httpx.AsyncClient,
) -> None:
    """Validation happens on the way in; the service never sees a bad query."""
    too_small = await client.get('/metrics/retrieval', params={'limit': 0})
    assert too_small.status_code == 422
    assert (
        await client.get('/metrics/retrieval', params={'limit': 10_000})
    ).status_code == 422


async def test_pagination_and_filters_are_applied_before_the_response(
    client: httpx.AsyncClient,
    service: MetricsService,
) -> None:
    for index in range(5):
        service.record_retrieval(
            fixtures.retrieval_metrics().model_copy(
                update={
                    'num_results': index,
                    'strategy': 'dense' if index % 2 else 'hybrid',
                }
            )
        )

    page = (await client.get('/metrics/retrieval', params={'limit': 2})).json()
    assert len(page) == 2

    hybrid = await client.get('/metrics/retrieval', params={'strategy': 'hybrid'})
    hybrid = hybrid.json()
    assert {row['strategy'] for row in hybrid} == {'hybrid'}


async def test_stats_aggregate_the_window(
    client: httpx.AsyncClient,
    service: MetricsService,
) -> None:
    service.record_retrieval(fixtures.retrieval_metrics())

    stats = (await client.get('/metrics/stats', params={'hours': 24})).json()
    assert stats['total_queries'] == 1
    assert stats['avg_results'] == 4


async def test_writes_of_every_phase_are_isolated(
    client: httpx.AsyncClient,
    service: MetricsService,
) -> None:
    """One phase's rows never appear under another phase's endpoint."""
    service.record_retrieval(fixtures.retrieval_metrics())
    service.record_generation(fixtures.generation_metrics())
    service.record_chunking(fixtures.chunking_metrics())
    service.record_cost(fixtures.cost_metrics())

    assert len((await client.get('/metrics/retrieval')).json()) == 1
    assert len((await client.get('/metrics/generation')).json()) == 1
    assert len((await client.get('/metrics/chunking')).json()) == 1
    assert len((await client.get('/metrics/chunking/manual')).json()) == 0
    assert len((await client.get('/metrics/cost')).json()) == 1


async def test_liveness_reports_the_build_identity(client: httpx.AsyncClient) -> None:
    """Every bug maps to an exact build: /healthz carries the version."""
    body = (await client.get('/healthz')).json()
    assert body['version'] == '0.0.0+test'


async def test_security_headers_ship_on_every_response(
    client: httpx.AsyncClient,
) -> None:
    response = await client.get('/metrics/retrieval')
    assert response.headers['x-content-type-options'] == 'nosniff'
    assert response.headers['referrer-policy'] == 'no-referrer'


async def test_no_cross_origin_access_is_authorised_by_default(
    client: httpx.AsyncClient,
) -> None:
    """An empty allow-list means no origin is granted, never ``*``."""
    response = await client.get(
        '/metrics/retrieval', headers={'Origin': 'https://evil.example'}
    )
    assert response.headers.get('access-control-allow-origin') is None


async def test_an_unmocked_outbound_call_is_refused(outbound: respx.MockRouter) -> None:
    """The transport guard: a request nobody mocked fails the test."""
    del outbound  # the fixture's active mock is what refuses the call
    async with httpx.AsyncClient(base_url='http://nowhere.test') as bound:
        with pytest.raises(respx.models.AllMockedAssertionError):
            await bound.get('/nope')


async def test_the_cost_endpoint_filters_by_model_and_section(
    client: httpx.AsyncClient,
    service: MetricsService,
) -> None:
    service.record_cost(CostMetrics(model='gpt-x', section='answer'))
    service.record_cost(CostMetrics(model='gpt-y', section='answer'))

    by_model = (await client.get('/metrics/cost', params={'model': 'gpt-y'})).json()
    by_section = await client.get('/metrics/cost', params={'section': 'answer'})
    by_section = by_section.json()
    assert len(by_model) == 1
    assert len(by_section) == 2


async def test_a_cost_record_that_does_not_add_up_is_rejected(
    service: MetricsService,
) -> None:
    """The invariant is enforced in the service, in the configured locale."""
    with pytest.raises(ValidationError):
        service.record_cost(
            CostMetrics(
                model='m', section='s', input_tokens=1, output_tokens=1, total_tokens=99
            )
        )


async def test_chunking_rows_carry_their_experiment_identifier(
    client: httpx.AsyncClient,
    service: MetricsService,
) -> None:
    service.record_chunking(
        ChunkingRunMetrics(experiment_id='E4', strategy='agentic', source='web')
    )

    chunking = await client.get('/metrics/chunking', params={'experiment_id': 'E4'})
    rows = chunking.json()
    assert [row['experiment_id'] for row in rows] == ['E4']


async def test_retrieval_rows_are_read_back_as_typed_contracts(
    client: httpx.AsyncClient,
    service: MetricsService,
) -> None:
    """The response body is the published contract, not an adapter's dict."""
    service.record_retrieval(RetrievalMetrics(query='q', collection_name='c'))

    body = (await client.get('/metrics/retrieval')).json()[0]
    row = RetrievalMetricsRow.model_validate(body)
    assert row.id is not None


async def test_a_generation_record_can_be_linked_to_its_retrieval(
    client: httpx.AsyncClient,
    service: MetricsService,
) -> None:
    retrieval_id = service.record_retrieval(fixtures.retrieval_metrics())
    service.record_generation(fixtures.generation_metrics(), retrieval_id=retrieval_id)

    rows = (await client.get('/metrics/generation')).json()
    assert rows[0]['retrieval_id'] == retrieval_id
