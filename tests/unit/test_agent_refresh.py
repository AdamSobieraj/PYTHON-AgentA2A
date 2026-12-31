"""Unit tests for the agent's refresh loop and final-response mapping.

The agent is built through its contract (settings + the MCP connection-params
port), never by importing an adapter.
"""

import asyncio
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

from agent_a2a.adapters.checkpoint.bounded import BoundedMemoryCheckpointer
from agent_a2a.adapters.http import HttpxTransport
from agent_a2a.config import ChatSettings, Settings
from agent_a2a.features.agent.service import AnalysisAgent, ResponseFormat
from agent_a2a.schemas.mcp import AgentRuntimeConfig, McpServerConfig
from tests.fakes import FixedClock, install_graph_double


class _RecordingConnectionParams:
    """Fake :class:`~agent_a2a.ports.mcp.McpConnectionParamsProvider`."""

    def __init__(self) -> None:
        self.calls: list[McpServerConfig] = []

    def __call__(self, config: McpServerConfig) -> Any:
        self.calls.append(config)
        return object()


class _InitializeCounter:
    """Stand-in for ``AnalysisAgent.initialize``, waited on through an event.

    CLAUDE.md bans sleep-based waiting. The refresh loop is a real task polling
    on a real interval, so the test waits for the *observable* thing it is
    checking — the Nth call having landed — instead of guessing a duration that
    is both slower and flakier than the assertion.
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
        chat=ChatSettings(
            provider='local',
            base_url='http://localhost:1/v1',
            model='test-model',
        ),
        langfuse={'enabled': False},
        **overrides,
    )


class _CountingAgent(AnalysisAgent):
    """An agent whose runtime-config load is counted, never performed."""

    def __init__(self, settings: Settings, clock: FixedClock) -> None:
        super().__init__(
            settings,
            _RecordingConnectionParams(),
            checkpointer=BoundedMemoryCheckpointer(),
            clock=clock,
            http_transport=HttpxTransport(verify=False),
        )
        self.loads = 0

    def _load_runtime_config(self) -> AgentRuntimeConfig:
        self.loads += 1
        return AgentRuntimeConfig(prompt='p', config={})


def _build_agent() -> AnalysisAgent:
    return AnalysisAgent(
        _settings(),
        _RecordingConnectionParams(),
        checkpointer=BoundedMemoryCheckpointer(),
        clock=FixedClock(),
        http_transport=HttpxTransport(verify=False),
    )


class RuntimeConfigCacheTests(unittest.IsolatedAsyncioTestCase):
    """The runtime configuration is resolved at most once per TTL.

    Without the cache every request pays for the prompt lookup — a file read, or
    a Langfuse round trip — and that work runs on the caller's thread.
    """

    async def test_the_config_is_reused_until_the_ttl_expires(self) -> None:
        clock = FixedClock()
        agent = _CountingAgent(_settings(), clock)

        try:
            for _ in range(5):
                await agent._resolve_runtime_config()
            self.assertEqual(agent.loads, 1)

            # The clock, not the wall, decides when the cache goes stale.
            clock.advance(agent.settings.agent_runtime_config_ttl_seconds + 1)
            await agent._resolve_runtime_config()
            self.assertEqual(agent.loads, 2)
        finally:
            await agent.close()

    async def test_a_non_positive_ttl_disables_the_cache(self) -> None:
        agent = _CountingAgent(
            _settings(agent_runtime_config_ttl_seconds=0), FixedClock()
        )

        try:
            for _ in range(3):
                await agent._resolve_runtime_config()
            self.assertEqual(agent.loads, 3)
        finally:
            await agent.close()


class AnalysisAgentRefreshTests(unittest.IsolatedAsyncioTestCase):
    async def test_start_auto_refresh_initializes_and_polls(self) -> None:
        """A positive interval means the loop keeps refreshing, forever."""
        agent = _build_agent()
        polls = _InitializeCounter(wanted=2)

        with patch.object(agent, 'initialize', polls):
            try:
                await agent.start_auto_refresh(interval_seconds=0.01)
                # Bounded so a loop that never starts fails loudly, not by
                # hanging the suite.
                await asyncio.wait_for(polls.reached.wait(), timeout=10.0)
                self.assertGreaterEqual(polls.calls, 2)
            finally:
                await agent.close()

        self.assertIsNone(agent._refresh_task, 'teardown left the loop running')

    async def test_start_auto_refresh_can_be_disabled(self) -> None:
        """A non-positive interval means one initialise and no background task."""
        agent = _build_agent()
        polls = _InitializeCounter(wanted=1)

        with patch.object(agent, 'initialize', polls):
            try:
                await agent.start_auto_refresh(interval_seconds=0)
                self.assertEqual(polls.calls, 1)
                self.assertIsNone(agent._refresh_task)
                # Let the loop schedule anything it was going to schedule.
                for _ in range(3):
                    await asyncio.sleep(0)
                self.assertEqual(polls.calls, 1, 'a disabled loop still polled')
            finally:
                await agent.close()

    async def test_get_agent_response_preserves_full_final_content(self) -> None:
        agent = _build_agent()
        repeated_detail = (
            '- To jest bardzo dluga odpowiedz testowa, ktora nie powinna '
            "zostac obcieta nawet wtedy, gdy przekracza limit status update'ow."
        )
        long_message = (
            'Tak, w przestrzeni SD znajduje sie strona o tytule "Coal".\n\n'
            'Szczegoly:\n' + '\n'.join([repeated_detail] * 3)
        )
        state = SimpleNamespace(
            values={
                'messages': [],
                'structured_response': ResponseFormat(
                    status='completed',
                    message=long_message,
                ),
            }
        )
        install_graph_double(
            agent, SimpleNamespace(aget_state=AsyncMock(return_value=state))
        )

        try:
            response = await agent.get_agent_response({'configurable': {}})
        finally:
            await agent.close()

        assert response['task_state'] == 'completed'
        assert response['content'] == long_message
        assert '\n\nSzczegoly:\n- ' in response['content']


if __name__ == '__main__':
    unittest.main(verbosity=2)
