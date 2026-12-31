"""A cancel request must stop the work, not just rename the task.

The A2A surface advertises cancellation, so a client that cancels expects the
model call behind it to stop. Registering the running task per conversation is
what makes that true; these tests pin the behaviour that registration buys.
"""

import asyncio
import unittest
from types import SimpleNamespace
from typing import Any, cast

from a2a.server.agent_execution import RequestContext
from a2a.server.events import EventQueue

from agent_a2a.features.agent.executor import AnalysisAgentExecutor
from tests.fakes import FixedClock


class _RecordingQueue(EventQueue):
    """An :class:`EventQueue` that keeps everything enqueued, for inspection."""

    def __init__(self) -> None:
        self.events: list[Any] = []

    async def enqueue_event(self, event: Any) -> None:
        self.events.append(event)


class _BlockingAgent:
    """The smallest agent double the executor talks to.

    ``stream`` never yields: it is the stand-in for a model call that is still
    in flight when the client cancels.
    """

    def __init__(self) -> None:
        self.recorder = None
        self.settings = SimpleNamespace(agent_settings='Analyst agent')
        self.stream_entered = asyncio.Event()
        # The executor measures turn latency through the agent's clock, so the
        # double carries one rather than reaching for the wall clock.
        self.clock = FixedClock()

    def create_langfuse_trace_id(self, seed: str) -> str:
        return 'trace-1'

    async def stream(self, query: str, context_id: str, **kwargs: Any) -> Any:
        self.stream_entered.set()
        await asyncio.sleep(3600)
        yield {'is_task_complete': True, 'content': 'never reached'}


def _request_context(context_id: str = 'ctx-1') -> RequestContext:
    return cast(
        'RequestContext',
        SimpleNamespace(
            task_id='task-1',
            context_id=context_id,
            message=SimpleNamespace(message_id='msg-1', metadata={}),
            metadata={},
            call_context=SimpleNamespace(user=None),
            tenant='tenant-a',
            get_user_input=lambda: 'analyse this',
        ),
    )


class ExecutorCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_stops_the_turn_that_is_running(self) -> None:
        executor = AnalysisAgentExecutor(cast(Any, _BlockingAgent()))
        queue = _RecordingQueue()

        turn = asyncio.create_task(executor.execute(_request_context(), queue))
        # The executor only knows about the turn once it has started, so wait
        # for the agent's stream rather than for a fixed sleep.
        await asyncio.wait_for(cast(Any, executor.agent).stream_entered.wait(), 1)

        await executor.cancel(_request_context(), queue)
        with self.assertRaises(asyncio.CancelledError):
            await turn

        self.assertEqual(executor._running, {})

    async def test_cancelling_an_idle_conversation_reports_no_stopped_work(
        self,
    ) -> None:
        executor = AnalysisAgentExecutor(cast(Any, _BlockingAgent()))

        await executor.cancel(_request_context(), _RecordingQueue())

        self.assertEqual(executor._running, {})


if __name__ == '__main__':
    unittest.main(verbosity=2)
