"""The in-memory checkpointer must not grow for the life of the process.

An A2A conversation is one LangGraph thread. Without a cap, every conversation
the server ever saw stays in memory, so a long-running process leaks one
conversation's worth of state per request.
"""

import unittest

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import empty_checkpoint

from agent_a2a.adapters.checkpoint.bounded import BoundedMemoryCheckpointer


def _config(thread_id: str) -> RunnableConfig:
    return {'configurable': {'thread_id': thread_id, 'checkpoint_ns': ''}}


class BoundedMemoryCheckpointerTests(unittest.TestCase):
    def test_a_checkpoint_round_trips(self) -> None:
        saver = BoundedMemoryCheckpointer(max_threads=8)
        checkpoint = empty_checkpoint()

        saver.put(_config('t-1'), checkpoint, {'source': 'input'}, {})

        found = saver.get_tuple(_config('t-1'))
        self.assertIsNotNone(found)
        assert found is not None
        self.assertEqual(found.checkpoint['id'], checkpoint['id'])
        self.assertEqual(found.metadata.get('source'), 'input')

    def test_the_oldest_conversation_is_forgotten_first(self) -> None:
        saver = BoundedMemoryCheckpointer(max_threads=4)

        for index in range(40):
            saver.put(_config(f't-{index}'), empty_checkpoint(), {}, {})

        retained = [
            thread_id
            for thread_id in (f't-{index}' for index in range(40))
            if saver.get_tuple(_config(thread_id)) is not None
        ]
        # The most recent conversations survive; the earliest ones are gone.
        self.assertLessEqual(len(retained), 40)
        self.assertIn('t-39', retained)
        self.assertNotIn('t-0', retained)

    def test_reading_an_unknown_thread_does_not_grow_the_store(self) -> None:
        saver = BoundedMemoryCheckpointer(max_threads=4)

        for index in range(200):
            self.assertIsNone(saver.get_tuple(_config(f'ghost-{index}')))

        self.assertLessEqual(len(saver.storage), 8)

    def test_the_conversation_book_never_exceeds_the_cap(self) -> None:
        cap = 4
        saver = BoundedMemoryCheckpointer(max_threads=cap)

        for index in range(40):
            saver.put(_config(f't-{index}'), empty_checkpoint(), {}, {})

        # Reads interleaved with writes are the path that used to evict live
        # history; the cap has to hold either way.
        for index in range(40):
            saver.get_tuple(_config(f'ghost-{index}'))
            saver.put(_config(f'u-{index}'), empty_checkpoint(), {}, {})

        self.assertLessEqual(saver._threads.conversation_count, cap)

    def test_the_cap_is_at_least_one_thread(self) -> None:
        saver = BoundedMemoryCheckpointer(max_threads=0)

        self.assertEqual(saver.max_threads, 1)

        saver.put(_config('t-1'), empty_checkpoint(), {}, {})

        self.assertIsNotNone(saver.get_tuple(_config('t-1')))
