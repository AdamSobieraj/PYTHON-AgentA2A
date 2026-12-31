"""An in-memory LangGraph checkpointer with a hard cap on conversations.

``langgraph``'s ``InMemorySaver`` keeps every thread it has ever seen for the
life of the process. Behind a long-running A2A server a *thread* is one
conversation (one A2A ``context_id``), so an unbounded saver is an unbounded
memory leak: every new conversation adds state that is never reclaimed.

Bounding it means forgetting conversations, which is a deliberate trade and not
a free win: with more live conversations than the cap, the oldest loses its
multi-turn history. The cap is configuration
(``AGENT_CHECKPOINT_MAX_THREADS``) and the composition root is what chooses it;
a deployment that needs durable history swaps this adapter for a real saver
without touching a feature.

The interception point is the ``storage`` mapping itself. ``InMemorySaver``
reaches it as ``self.storage[thread_id]``, and a ``defaultdict`` subclass sees
every such access, so one ``__missing__`` plus one ``put`` bound the saver
without reimplementing any of its methods.

Two kinds of key are told apart, because they are not equally cheap to forget:

* a *ghost* — a thread that was read but never written; it holds nothing, so
  forgetting it costs nothing;
* a *conversation* — a thread that was written; forgetting it drops history.

Ghosts are therefore evicted before conversations, and reading a thread that
does not exist can never cost a live conversation its history.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Callable
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
)
from langgraph.checkpoint.memory import InMemorySaver

from agent_a2a.observability.logging import get_logger

logger = get_logger(__name__)

DEFAULT_MAX_THREADS = 1024


class _ThreadMap(defaultdict[str, dict[str, Any]]):
    """The thread-keyed storage mapping, bounded to ``max_threads`` keys."""

    def __init__(
        self,
        *,
        max_threads: int,
        on_evict: Callable[[str], None],
        default_factory: Callable[[], dict[str, Any]],
    ) -> None:
        super().__init__(default_factory)
        self._max_threads = max(1, max_threads)
        self._on_evict = on_evict
        #: Threads seen but never written, oldest first.
        self._ghosts: OrderedDict[str, None] = OrderedDict()
        #: Threads with stored state, oldest first.
        self._conversations: OrderedDict[str, None] = OrderedDict()
        self._current: str | None = None

    @property
    def conversation_count(self) -> int:
        return len(self._conversations)

    def __missing__(self, key: str) -> dict[str, Any]:
        value = super().__missing__(key)
        self._record(key)
        return value

    def _record(self, key: str) -> None:
        """Count ``key`` against the cap and forget whatever that overflow costs."""
        self._current = key
        try:
            # ``__missing__`` only fires for a key the mapping does not hold, so
            # this is a first sighting: the thread starts as a ghost.
            self._ghosts[key] = None
            while len(self._ghosts) + len(self._conversations) > self._max_threads:
                if not self._forget_one():
                    break
        finally:
            self._current = None

    def _forget_one(self) -> bool:
        """Drop one thread, ghosts first. False when nothing may be dropped.

        The thread currently in hand is never forgotten: a caller that is
        mid-write must not have the state it is writing disappear underneath it.
        """
        for book, evict in (
            (self._ghosts, self._drop_empty),
            (self._conversations, self._on_evict),
        ):
            for candidate in book:
                if candidate == self._current:
                    continue
                del book[candidate]
                evict(candidate)
                return True
        return False

    def _drop_empty(self, thread_id: str) -> None:
        """Forget a ghost: nothing was stored, so only the empty slot goes."""
        try:
            super().__delitem__(thread_id)
        except KeyError:
            logger.debug('checkpoint.ghost_already_gone', thread_id=thread_id)

    def mark_written(self, thread_id: str) -> None:
        """Promote ``thread_id`` from ghost to conversation."""
        self._ghosts.pop(thread_id, None)
        self._conversations.pop(thread_id, None)
        self._conversations[thread_id] = None

    def forget(self, thread_id: str) -> None:
        """Drop a conversation the checkpointer was told about."""
        self._conversations.pop(thread_id, None)
        self._ghosts.pop(thread_id, None)


class BoundedMemoryCheckpointer(InMemorySaver):
    """``InMemorySaver`` that keeps at most ``max_threads`` conversations."""

    def __init__(self, *, max_threads: int = DEFAULT_MAX_THREADS) -> None:
        super().__init__()
        self._max_threads = max(1, max_threads)
        self._threads = _ThreadMap(
            max_threads=self._max_threads,
            on_evict=self._evict,
            # Same nesting the saver itself uses: thread -> namespace -> ids.
            default_factory=lambda: defaultdict(dict),
        )
        self.storage = self._threads

    @property
    def max_threads(self) -> int:
        return self._max_threads

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        result = super().put(config, checkpoint, metadata, new_versions)
        thread_id = config['configurable']['thread_id']
        self._threads.mark_written(str(thread_id))
        return result

    def delete_thread(self, thread_id: str) -> None:
        super().delete_thread(thread_id)
        self._threads.forget(thread_id)

    def _evict(self, thread_id: str) -> None:
        """Forget a conversation the cap pushed out.

        Losing one conversation's history is survivable; dying because the cap
        did its job is not.
        """
        try:
            self.delete_thread(thread_id)
        except Exception:
            logger.warning('checkpoint.evict_failed', thread_id=thread_id)
