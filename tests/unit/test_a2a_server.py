"""Transport-level tests for the A2A surface.

The composition is exercised the way ``main.serve`` composes it: settings ->
dependency container -> app factory -> protocol transport adapter. The agent
itself is a fake at the graph boundary, so nothing here reaches the network.
"""

import asyncio
import unittest
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, nullcontext
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import grpc
import httpx
import httpx2
import openai
from a2a.server.agent_execution import RequestContext
from a2a.types import (
    Message,
    Part,
    Role,
    SendMessageRequest,
    TaskState,
    a2a_pb2_grpc,
)
from google.protobuf.json_format import MessageToDict
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate

from agent_a2a.adapters.a2a.transport import (
    build_request_handler,
    mount_protocol_routes,
    start_grpc_server,
)
from agent_a2a.adapters.checkpoint.bounded import BoundedMemoryCheckpointer
from agent_a2a.adapters.http import HttpxTransport
from agent_a2a.adapters.ratelimit.memory import InMemoryRateLimiter
from agent_a2a.app.factory import create_app
from agent_a2a.app.health import BuildInfo
from agent_a2a.bootstrap import CONFIG_DIR, Dependencies
from agent_a2a.config import ChatSettings, Settings
from agent_a2a.config_loader import ConfigLoader
from agent_a2a.features.agent.card import PortLayout, build_agent_card
from agent_a2a.features.agent.executor import AnalysisAgentExecutor
from agent_a2a.features.agent.service import (
    AnalysisAgent,
    LangfuseRequest,
    ResponseFormat,
)
from agent_a2a.ports.http import HttpTransport
from tests.fakes import (
    FixedClock,
    InMemoryMetricsRepository,
    NoopTracer,
    StaticMcpConnectionParams,
    install_graph_double,
    stub_trace_id,
)

# The generated gRPC stubs are untyped, so the factory is bound to a typed alias
# rather than called raw (mypy --strict rejects calls to untyped functions).
_A2AServiceStub: Callable[[grpc.aio.Channel], Any] = a2a_pb2_grpc.A2AServiceStub


class _RecordingTransport:
    """An :class:`~agent_a2a.ports.http.HttpTransport` that counts teardown."""

    def __init__(self) -> None:
        self.closed = 0

    def sync_client(self) -> Any:
        return object()

    def async_client(self) -> Any:
        return object()

    def close(self) -> None:
        self.closed += 1

    async def aclose(self) -> None:
        self.closed += 1


class _InitializeCounter:
    """Counts ``initialize`` calls and signals once the wanted number landed.

    The refresh loop is waited on through this event, never through
    ``asyncio.sleep`` (CLAUDE.md bans sleep-based waiting).
    """

    def __init__(self, wanted: int) -> None:
        self.calls = 0
        self.wanted = wanted
        self.reached = asyncio.Event()

    async def __call__(self) -> list[Any]:
        self.calls += 1
        if self.calls >= self.wanted:
            self.reached.set()
        return []


def _settings(**overrides: Any) -> Settings:
    """Settings for a unit test: no I/O, no ambient environment required."""
    return Settings(
        chat=ChatSettings(base_url='http://localhost:1/v1', model='test-model'),
        langfuse={'enabled': False},
        **overrides,
    )


def _request_context(**fields: Any) -> RequestContext:
    """A stand-in for the A2A SDK's ``RequestContext``.

    The executor only reads ``metadata``, ``message``, ``call_context`` and
    ``tenant`` off it, so a namespace double is enough.
    """
    return cast('RequestContext', SimpleNamespace(**fields))


def _provider_bad_request() -> openai.BadRequestError:
    """An OpenAI-shaped 400, built with the HTTP client the SDK itself uses.

    ``openai`` 3.x types its errors against ``httpx2`` (its own transport
    dependency), so the request/response pair has to come from that module or
    the exception is not the type the SDK would raise.
    """
    request = httpx2.Request('POST', 'http://testserver/v1/chat/completions')
    response = httpx2.Response(
        400,
        request=request,
        json={
            'error': {
                'message': (
                    "This model's maximum context length is 16384 tokens. "
                    'However, your request has 23425 input tokens. '
                    'Please reduce the length of the input messages. None'
                ),
                'type': 'BadRequestError',
                'param': None,
                'code': 400,
            }
        },
    )
    return openai.BadRequestError(
        'Error code: 400', response=response, body=response.json()
    )


def _agent() -> AnalysisAgent:
    agent = AnalysisAgent(
        _settings(),
        StaticMcpConnectionParams(),
        checkpointer=BoundedMemoryCheckpointer(),
        clock=FixedClock(),
        http_transport=HttpxTransport(verify=False),
    )
    agent._langfuse_initialized = True
    agent.langfuse_enabled = False
    return agent


class A2AAgentServerTests(unittest.IsolatedAsyncioTestCase):
    @asynccontextmanager
    async def _test_client(
        self,
        stream_items: list[dict[str, Any]],
        *,
        stream_error: Exception | None = None,
    ) -> AsyncIterator[httpx.AsyncClient]:
        async def fake_stream(
            _self: AnalysisAgent,
            query: str,
            context_id: str,
            **_: Any,
        ) -> AsyncIterator[Any]:
            if stream_error is not None:
                raise stream_error
            for item in stream_items:
                yield item

        with (
            patch.object(AnalysisAgent, 'stream', new=fake_stream),
            patch.object(
                AnalysisAgent,
                'create_langfuse_trace_id',
                return_value=None,
            ),
            patch.object(AnalysisAgentExecutor, 'startup', new=AsyncMock()),
            patch.object(AnalysisAgentExecutor, 'shutdown', new=AsyncMock()),
        ):
            agent = _agent()
            agent_card = build_agent_card(
                _settings(),
                public_host='testserver',
                ports=PortLayout(10000, 10001, 10002),
                version='0.0.0+test',
            )
            agent_executor = AnalysisAgentExecutor(agent)
            request_handler = build_request_handler(agent_card, agent_executor)

            app = create_app(_dependencies(_settings()))
            mount_protocol_routes(app, request_handler, agent_card=agent_card)
            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(
                    transport=transport,
                    base_url='http://testserver',
                ) as client:
                    yield client

    @asynccontextmanager
    async def _grpc_stub(
        self, stream_items: list[dict[str, Any]]
    ) -> AsyncIterator[Any]:
        async def fake_stream(
            _self: AnalysisAgent,
            query: str,
            context_id: str,
            **_: Any,
        ) -> AsyncIterator[Any]:
            for item in stream_items:
                yield item

        with (
            patch.object(AnalysisAgent, 'stream', new=fake_stream),
            patch.object(
                AnalysisAgent,
                'create_langfuse_trace_id',
                return_value=None,
            ),
        ):
            agent = _agent()
            agent_card = build_agent_card(
                _settings(),
                public_host='127.0.0.1',
                ports=PortLayout(10000, 10001, 10002),
                version='0.0.0+test',
            )
            agent_executor = AnalysisAgentExecutor(agent)
            request_handler = build_request_handler(agent_card, agent_executor)
            grpc_server, port = await start_grpc_server(
                request_handler,
                bind_host='127.0.0.1',
                port=0,
                compat=False,
            )
            await grpc_server.start()
            async with grpc.aio.insecure_channel(f'127.0.0.1:{port}') as channel:
                await channel.channel_ready()
                stub = _A2AServiceStub(channel)
                yield stub
            await grpc_server.stop(0)

    def _send_message_payload(self, text: str) -> dict[str, Any]:
        request = SendMessageRequest(
            message=Message(
                role=Role.ROLE_USER,
                message_id=str(uuid4()),
                context_id=str(uuid4()),
                parts=[Part(text=text)],
            )
        )
        return cast('dict[str, Any]', MessageToDict(request))

    def _send_message_request(self, text: str) -> SendMessageRequest:
        return SendMessageRequest(
            message=Message(
                role=Role.ROLE_USER,
                message_id=str(uuid4()),
                context_id=str(uuid4()),
                parts=[Part(text=text)],
            )
        )

    async def test_agent_card_lists_explicit_transport_endpoints(self) -> None:
        async with self._test_client([]) as client:
            response = await client.get('/.well-known/agent-card.json')

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload['name'], 'Deep Research Agent')
        self.assertEqual(payload['defaultInputModes'], ['text'])
        self.assertEqual(payload['url'], 'http://testserver:10000/a2a/jsonrpc')
        self.assertEqual(payload['preferredTransport'], 'JSONRPC')
        self.assertEqual(payload['protocolVersion'], '0.3')
        self.assertIn('additionalInterfaces', payload)
        self.assertIn(
            {
                'url': 'http://testserver:10000/a2a/jsonrpc',
                'protocolBinding': 'JSONRPC',
                'protocolVersion': '1.0',
            },
            payload['supportedInterfaces'],
        )
        self.assertIn(
            {
                'url': 'http://testserver:10000/a2a/rest',
                'protocolBinding': 'HTTP+JSON',
                'protocolVersion': '1.0',
            },
            payload['supportedInterfaces'],
        )
        self.assertIn(
            {
                'url': 'testserver:10001',
                'protocolBinding': 'GRPC',
                'protocolVersion': '1.0',
            },
            payload['supportedInterfaces'],
        )

    async def test_swagger_docs_expose_rest_get_routes(self) -> None:
        async with self._test_client([]) as client:
            docs_response = await client.get('/docs')
            openapi_response = await client.get('/openapi.json')

        self.assertEqual(docs_response.status_code, 200)
        self.assertEqual(openapi_response.status_code, 200)
        payload = openapi_response.json()
        self.assertIn('/a2a/rest/tasks', payload['paths'])
        self.assertIn('/a2a/rest/tasks/{id}', payload['paths'])
        self.assertIn('get', payload['paths']['/a2a/rest/tasks'])
        self.assertIn('get', payload['paths']['/a2a/rest/tasks/{id}'])

    async def test_rest_send_message_returns_completed_task(self) -> None:
        stream_items = [
            {
                'is_task_complete': False,
                'require_user_input': False,
                'content': 'Processing your request...',
            },
            {
                'is_task_complete': True,
                'require_user_input': False,
                'content': 'Hello from the completed task.',
            },
        ]

        async with self._test_client(stream_items) as client:
            response = await client.post(
                '/a2a/rest/message:send',
                json=self._send_message_payload('say hello'),
                headers={'A2A-Version': '1.0'},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload['task']['status']['state'], 'TASK_STATE_COMPLETED')
        self.assertEqual(
            payload['task']['status']['message']['parts'][0]['text'],
            'Hello from the completed task.',
        )
        self.assertEqual(
            payload['task']['artifacts'][0]['parts'][0]['text'],
            'Hello from the completed task.',
        )

    async def test_rest_send_message_returns_failed_task_with_context_error(
        self,
    ) -> None:
        stream_error = _provider_bad_request()

        async with self._test_client([], stream_error=stream_error) as client:
            response = await client.post(
                '/a2a/rest/message:send',
                json=self._send_message_payload('say hello'),
                headers={'A2A-Version': '1.0'},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload['task']['status']['state'], 'TASK_STATE_FAILED')
        message = payload['task']['status']['message']['parts'][0]['text']
        self.assertIn('23425 input tokens', message)
        self.assertIn('16384', message)
        self.assertIn('fresh context', message)

    async def test_jsonrpc_send_message_returns_input_required_task(self) -> None:
        stream_items = [
            {
                'is_task_complete': False,
                'require_user_input': True,
                'content': 'Please provide the missing document number.',
            }
        ]

        async with self._test_client(stream_items) as client:
            response = await client.post(
                '/a2a/jsonrpc',
                json={
                    'jsonrpc': '2.0',
                    'id': 'test-request',
                    'method': 'SendMessage',
                    'params': self._send_message_payload('continue with missing input'),
                },
                headers={'A2A-Version': '1.0'},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        task = payload['result']['task']
        self.assertEqual(task['status']['state'], 'TASK_STATE_INPUT_REQUIRED')
        self.assertEqual(
            task['status']['message']['parts'][0]['text'],
            'Please provide the missing document number.',
        )

    async def test_grpc_send_message_returns_completed_task(self) -> None:
        stream_items = [
            {
                'is_task_complete': True,
                'require_user_input': False,
                'content': 'Hello from gRPC.',
            }
        ]

        async with self._grpc_stub(stream_items) as stub:
            response = await stub.SendMessage(
                self._send_message_request('hello over grpc')
            )

        self.assertEqual(
            TaskState.Name(response.task.status.state),
            'TASK_STATE_COMPLETED',
        )
        self.assertEqual(
            response.task.status.message.parts[0].text,
            'Hello from gRPC.',
        )
        self.assertEqual(
            response.task.artifacts[0].parts[0].text,
            'Hello from gRPC.',
        )

    async def test_rest_completed_task_can_publish_distinct_status_summary(
        self,
    ) -> None:
        stream_items = [
            {
                'task_state': 'completed',
                'content': 'Detailed answer artifact.',
                'status_message': 'Short completion summary.',
            }
        ]

        async with self._test_client(stream_items) as client:
            response = await client.post(
                '/a2a/rest/message:send',
                json=self._send_message_payload('summarize the result'),
                headers={'A2A-Version': '1.0'},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(
            payload['task']['status']['message']['parts'][0]['text'],
            'Short completion summary.',
        )
        self.assertEqual(
            payload['task']['artifacts'][0]['parts'][0]['text'],
            'Detailed answer artifact.',
        )

    async def test_app_lifecycle_runs_and_tears_down_the_agent(
        self,
    ) -> None:
        """The lifespan owns the agent's lifecycle — nothing else in the app does.

        Only ``initialize`` is doubled, because that is the one step that reaches
        out for a prompt and builds a model. The refresh loop, the stop and the
        full teardown are the real ones, so this asserts observable agent state
        (the loop ran, the clients are closed) rather than that a mock was
        awaited.
        """
        transport = _RecordingTransport()
        agent = AnalysisAgent(
            _settings(agent_settings_refresh_interval_seconds=0.01),
            StaticMcpConnectionParams(),
            checkpointer=BoundedMemoryCheckpointer(),
            clock=FixedClock(),
            http_transport=cast('HttpTransport', transport),
        )
        polls = _InitializeCounter(wanted=2)

        with patch.object(agent, 'initialize', polls):
            app = create_app(_dependencies(_settings(), agent=agent))
            async with app.router.lifespan_context(app):
                await asyncio.wait_for(polls.reached.wait(), timeout=10.0)
                self.assertIsNotNone(agent._refresh_task)

        self.assertIsNone(agent._refresh_task, 'the refresh loop outlived the app')
        self.assertIsNone(agent.graph, 'teardown left a compiled graph behind')
        self.assertEqual(agent.tools, [])
        self.assertEqual(
            transport.closed, 2, 'teardown did not close both HTTP clients'
        )

    async def test_analysis_agent_stream_emits_status_updates(self) -> None:
        class FakeGraph:
            async def astream(
                self,
                inputs: dict[str, Any],
                config: dict[str, Any],
                stream_mode: list[str],
                version: str,
            ) -> AsyncIterator[Any]:
                self.inputs = inputs
                self.config = config
                self.stream_mode = stream_mode
                self.version = version

                yield {
                    'type': 'custom',
                    'data': {
                        'event': 'tool_started',
                        'tool_name': 'search_docs',
                        'tool_args': {'query': 'context limit'},
                    },
                }
                yield {
                    'type': 'updates',
                    'data': {
                        'tools': {
                            'messages': [
                                ToolMessage(
                                    content='Found matching documents',
                                    tool_call_id='call-1',
                                )
                            ]
                        }
                    },
                }
                yield {
                    'type': 'updates',
                    'data': {
                        'agent': {'messages': [AIMessage(content='Final answer draft')]}
                    },
                }

            async def aget_state(self, config: dict[str, Any]) -> Any:
                return SimpleNamespace(
                    values={
                        'messages': [AIMessage(content='Final answer draft')],
                        'structured_response': ResponseFormat(
                            status='completed',
                            message='Final answer draft',
                        ),
                    }
                )

        agent = _agent()
        graph: Any = FakeGraph()
        install_graph_double(agent, graph)

        items = []
        async for item in agent.stream('How big is the context?', 'ctx-1'):
            items.append(item)

        self.assertIn('Running tool search_docs.', items[0]['content'])
        self.assertEqual(items[1]['content'], 'Reviewing tool results...')
        self.assertEqual(items[2]['content'], 'Drafting the final response...')
        self.assertEqual(items[-1]['task_state'], 'completed')
        self.assertEqual(items[-1]['content'], 'Final answer draft')
        self.assertEqual(items[-1]['status_message'], 'Final answer draft')
        self.assertIs(agent.graph, graph)
        self.assertEqual(graph.stream_mode, ['updates', 'custom'])
        self.assertEqual(graph.version, 'v2')

    async def test_get_agent_response_separates_artifact_from_status_message(
        self,
    ) -> None:
        agent = _agent()
        install_graph_double(
            agent,
            SimpleNamespace(aget_state=AsyncMock(return_value=_final_state())),
        )

        response = await agent.get_agent_response({'configurable': {}})

        self.assertEqual(response['task_state'], 'completed')
        self.assertEqual(
            response['content'],
            'Detailed final answer with supporting context.',
        )
        self.assertEqual(
            response['status_message'],
            'Short completion summary.',
        )

    def test_build_langfuse_request_uses_a2a_identifiers(self) -> None:
        agent = _agent()
        stub_trace_id(agent, lambda seed: '0123456789abcdef0123456789abcdef')
        executor = AnalysisAgentExecutor(agent)

        context = _request_context(
            metadata={
                'langfuse_tags': ['priority'],
                'langfuse_trace_name': 'Custom request trace',
            },
            message=SimpleNamespace(
                message_id='msg-1',
                metadata={
                    'customer_id': 'cust-7',
                    'langfuse_user_id': 'metadata-user',
                },
            ),
            call_context=SimpleNamespace(
                user=SimpleNamespace(
                    is_authenticated=True,
                    user_name='auth-user',
                )
            ),
            tenant='tenant-a',
        )

        request = executor._build_langfuse_request(
            context,
            'Inspect this account',
            task_id='task-1',
            context_id='ctx-1',
        )

        self.assertEqual(
            request.trace_id,
            '0123456789abcdef0123456789abcdef',
        )
        self.assertEqual(request.session_id, 'ctx-1')
        self.assertEqual(request.user_id, 'auth-user')
        self.assertEqual(request.trace_name, 'Custom request trace')
        self.assertIn('priority', request.tags)
        self.assertEqual(request.trace_metadata['a2a_task_id'], 'task-1')
        self.assertEqual(
            request.observation_metadata['message_metadata']['customer_id'],
            'cust-7',
        )
        self.assertEqual(
            request.langchain_metadata['a2a_message_id'],
            'msg-1',
        )

    def test_build_langfuse_request_prefers_explicit_session_id(self) -> None:
        agent = _agent()
        stub_trace_id(agent, lambda seed: None)
        executor = AnalysisAgentExecutor(agent)

        context = _request_context(
            metadata={'langfuse_session_id': 'session-42'},
            message=SimpleNamespace(message_id='msg-1', metadata={}),
            call_context=SimpleNamespace(user=None),
            tenant='tenant-a',
        )

        request = executor._build_langfuse_request(
            context,
            'Inspect this account',
            task_id='task-1',
            context_id='ctx-1',
        )

        self.assertEqual(request.session_id, 'session-42')

    def test_request_trace_ignores_invalid_explicit_trace_id(self) -> None:
        agent = _agent()
        agent._langfuse_initialized = True
        agent.langfuse_enabled = True
        agent.langfuse = _FakeLangfuseClient()
        agent._langfuse_propagate_attributes = _PropagationRecorder()

        root_span, handler = agent._request_trace(
            LangfuseRequest(
                input_text='hello',
                session_id='ctx-1',
                trace_id='not-a-valid-trace-id',
            )
        )

        self.assertIsNotNone(root_span)
        self.assertIsNone(handler)
        assert isinstance(agent.langfuse, _FakeLangfuseClient)
        self.assertIsNone(agent.langfuse.spans[0].start_kwargs['trace_context'])

    def test_build_agent_prompt_uses_langfuse_prompt_metadata(self) -> None:
        agent = _agent()
        langfuse_prompt = SimpleNamespace(
            name='Analyst agent',
            version=11,
            get_langchain_prompt=lambda: 'Use careful banking language.',
        )
        agent._langfuse_prompt = langfuse_prompt

        prompt = agent._build_agent_prompt('Fallback prompt')

        self.assertIsInstance(prompt, ChatPromptTemplate)
        self.assertEqual(prompt.metadata['langfuse_prompt'], langfuse_prompt)
        rendered_prompt = prompt.invoke({'messages': [('user', 'hello')]})
        self.assertEqual(
            rendered_prompt.messages[0].content,
            'Use careful banking language.',
        )
        self.assertEqual(rendered_prompt.messages[1].content, 'hello')

    def test_build_graph_config_sets_trace_attrs_without_prompt_object(self) -> None:
        agent = _agent()
        config = agent._build_graph_config(
            'ctx-1',
            langfuse_request=LangfuseRequest(
                input_text='hello',
                session_id='ctx-1',
                trace_name='Custom trace',
                user_id='user-1',
                tags=['a2a', 'priority'],
                langchain_metadata={'a2a_task_id': 'task-1'},
            ),
        )

        self.assertEqual(config['run_name'], 'Custom trace')
        self.assertEqual(config['metadata']['langfuse_session_id'], 'ctx-1')
        self.assertEqual(config['metadata']['langfuse_user_id'], 'user-1')
        self.assertEqual(config['metadata']['a2a_task_id'], 'task-1')
        self.assertNotIn('langfuse_prompt', config['metadata'])

    async def test_analysis_agent_stream_updates_langfuse_request_span(self) -> None:
        agent = _agent()
        agent.langfuse_enabled = True
        client = _FakeLangfuseClient()
        propagation = _PropagationRecorder()
        agent.langfuse = client
        agent._langfuse_callback_handler_cls = _FakeHandler
        agent._langfuse_propagate_attributes = propagation
        agent._langfuse_prompt = SimpleNamespace(name='Analyst agent', version=11)
        graph = _FakeGraph('Final answer draft')
        install_graph_double(agent, graph)

        request = LangfuseRequest(
            input_text='How big is the context?',
            session_id='ctx-1',
            trace_id='0123456789abcdef0123456789abcdef',
            user_id='user-123',
            tags=['a2a', 'langgraph', 'priority'],
            trace_metadata={'a2a_task_id': 'task-1'},
            observation_metadata={'a2a_task_id': 'task-1'},
            langchain_metadata={'a2a_task_id': 'task-1'},
        )

        items = []
        async for item in agent.stream(
            'How big is the context?',
            'ctx-1',
            langfuse_request=request,
        ):
            items.append(item)

        self.assertEqual(items[-1]['content'], 'Final answer draft')
        self.assertEqual(len(client.spans), 1)
        root_span = client.spans[0]
        self.assertEqual(root_span.start_kwargs['input'], 'How big is the context?')
        self.assertEqual(
            root_span.start_kwargs['trace_context'],
            {'trace_id': '0123456789abcdef0123456789abcdef'},
        )
        self.assertEqual(propagation.calls[0]['session_id'], 'ctx-1')
        self.assertEqual(propagation.calls[0]['user_id'], 'user-123')
        self.assertIn('priority', propagation.calls[0]['tags'])

        self.assertIs(agent.graph, graph)
        self.assertEqual(
            graph.config['metadata']['langfuse_session_id'],
            'ctx-1',
        )
        self.assertEqual(
            graph.config['metadata']['langfuse_user_id'],
            'user-123',
        )
        self.assertEqual(
            graph.config['metadata']['a2a_task_id'],
            'task-1',
        )
        self.assertEqual(graph.config['run_name'], 'Deep Research Agent request')
        handler = graph.config['callbacks'][0]
        self.assertIsInstance(handler, _FakeHandler)
        self.assertEqual(
            handler.trace_context,
            {
                'trace_id': '0123456789abcdef0123456789abcdef',
                'parent_span_id': '0123456789abcdef',
            },
        )
        self.assertEqual(
            root_span.trace_io_updates[0]['input'],
            'How big is the context?',
        )
        self.assertEqual(
            root_span.trace_io_updates[-1]['output'],
            'Final answer draft',
        )
        self.assertEqual(root_span.updates[-1]['output'], 'Final answer draft')
        self.assertEqual(
            root_span.updates[-1]['metadata']['task_state'],
            'completed',
        )
        self.assertEqual(root_span.end_calls, 1)


def _dependencies(
    settings: Settings, *, agent: AnalysisAgent | None = None
) -> Dependencies:
    """A dependency container with every port faked out."""
    loader = ConfigLoader(
        config_dir=CONFIG_DIR, profile='test', env={}, runtime_config_path=None
    )
    loader.load()

    return Dependencies(
        settings=settings,
        config=loader,
        metrics_repository=InMemoryMetricsRepository(),
        clock=FixedClock(),
        rate_limiter=InMemoryRateLimiter(FixedClock()),
        tracer=NoopTracer(),
        build=BuildInfo(version='0.0.0+test', environment='test'),
        readiness_checks={},
        agent=agent,
    )


def _final_state(
    *,
    content: str = 'Detailed final answer with supporting context.',
    status_message: str = 'Short completion summary.',
) -> Any:
    return SimpleNamespace(
        values={
            'messages': [AIMessage(content=content)],
            'structured_response': ResponseFormat(
                status='completed',
                message=status_message,
            ),
        }
    )


class _FakeHandler:
    def __init__(self, *, trace_context: dict[str, str] | None = None) -> None:
        self.trace_context = trace_context


class _FakeSpan:
    def __init__(self, **start_kwargs: Any) -> None:
        self.start_kwargs = start_kwargs
        trace_context = dict(start_kwargs.get('trace_context') or {})
        self.trace_id = trace_context.get(
            'trace_id',
            'fedcba9876543210fedcba9876543210',
        )
        self.id = '0123456789abcdef'
        self.updates: list[dict[str, Any]] = []
        self.trace_io_updates: list[dict[str, Any]] = []
        self.end_calls = 0

    def update(self, **kwargs: Any) -> None:
        self.updates.append(kwargs)

    def set_trace_io(self, **kwargs: Any) -> None:
        self.trace_io_updates.append(kwargs)

    def end(self) -> None:
        self.end_calls += 1


class _FakeLangfuseClient:
    def __init__(self) -> None:
        self.spans: list[_FakeSpan] = []

    def start_observation(self, **kwargs: Any) -> _FakeSpan:
        span = _FakeSpan(**kwargs)
        self.spans.append(span)
        return span


class _PropagationRecorder:
    """Stand-in for Langfuse's ``propagate_attributes`` context manager."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return nullcontext()


class _FakeGraph:
    """A graph that answers with one final message and then a state read."""

    def __init__(self, final_message: str) -> None:
        self._final_message = final_message
        self.config: dict[str, Any] = {}
        self.stream_mode: list[str] = []
        self.version: str = ''

    async def astream(
        self,
        inputs: dict[str, Any],
        config: dict[str, Any],
        stream_mode: list[str],
        version: str,
    ) -> AsyncIterator[Any]:
        self.config = config
        self.stream_mode = stream_mode
        self.version = version
        yield {
            'type': 'updates',
            'data': {'agent': {'messages': [AIMessage(content=self._final_message)]}},
        }

    async def aget_state(self, config: dict[str, Any]) -> Any:
        return _final_state(
            content=self._final_message,
            status_message=self._final_message,
        )


if __name__ == '__main__':
    unittest.main(verbosity=2)
