import asyncio
import re
from typing import Any, Final, Literal, cast

import httpx
import openai
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import (
    InvalidParamsError,
    Message,
    Part,
    Task,
    TaskState,
    TaskStatus,
    UnsupportedOperationError,
)

from agent_a2a.features.agent.service import AnalysisAgent, LangfuseRequest
from agent_a2a.features.metrics import RagMetricsRecorder
from agent_a2a.i18n import Translator, translator_for
from agent_a2a.observability.logging import get_logger
from agent_a2a.ports.clock import Clock
from agent_a2a.schemas.agent import AgentStreamItem

logger = get_logger(__name__)

CONTEXT_WINDOW_PATTERN = re.compile(
    r'maximum context length is\s+(?P<max_tokens>\d+)\s+tokens.*?request has\s+'
    r'(?P<input_tokens>\d+)\s+input tokens',
    re.IGNORECASE | re.DOTALL,
)

TaskStateName = Literal['working', 'completed', 'input_required', 'failed']

#: The task states an A2A task can be in, as advertised by the agent stream.
TASK_STATES: Final[frozenset[str]] = frozenset(
    {'working', 'completed', 'input_required', 'failed'}
)


def _log_generation_metrics(
    recorder: RagMetricsRecorder | None,
    query: str,
    answer: str,
    started_at: float,
    clock: Clock,
) -> None:
    """Best-effort save of the turn's metrics. Never aborts an A2A task."""
    if recorder is None:
        return
    try:
        # Elapsed time comes from the ``Clock`` port, never from the wall: a
        # test with a fake clock measures the same latency as production does.
        latency_ms = int((clock.monotonic() - started_at) * 1000)
        recorder.log_full_rag_for_turn(
            query, answer, context_chars=None, total_latency_ms=latency_ms
        )
    except Exception as exc:
        logger.debug('metrics.turn_record_failed', error=str(exc))


class AnalysisAgentExecutor(AgentExecutor):
    """A2A executor for the business analysis agent."""

    def __init__(
        self,
        agent: AnalysisAgent,
        translator: Translator | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.agent = agent
        # Latency is measured against the agent's clock, so a fake clock in a
        # test yields a deterministic figure instead of a wall-clock reading.
        self._clock: Clock = clock if clock is not None else agent.clock
        # Every string a client can read comes from the catalogue, never from a
        # literal in this file (CLAUDE.md: no hardcoded copy in feature logic).
        self._t = translator if translator is not None else translator_for(None)
        #: Running turn per conversation, so a cancel request can stop the work
        #: instead of only reporting that it was cancelled.
        self._running: dict[str, asyncio.Task[None]] = {}

    async def startup(self) -> None:
        await self.agent.start_auto_refresh()

    async def shutdown(self) -> None:
        await self.agent.close()

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        error_message = self._validate_request(context)
        if error_message:
            raise InvalidParamsError(message=error_message)

        # A cancel request cancels the task that is running this turn, so
        # registering it is what makes cancellation real rather than a
        # status update nobody acts on.
        context_id = context.context_id
        running = asyncio.current_task()
        if running is not None and context_id:
            self._running[context_id] = running
        try:
            task_id = context.task_id
            if not task_id or not context_id:
                raise InvalidParamsError(
                    message=self._t('error.agent.task_ids_required')
                )

            updater = TaskUpdater(
                event_queue=event_queue,
                task_id=task_id,
                context_id=context_id,
            )

            # a2a-sdk >= 1.0.0 requires a Task to exist in the task store before
            # the first TaskStatusUpdateEvent is processed ("Agent should enqueue
            # Task before TaskStatusUpdateEvent event"). `start_work` below only
            # emits a status update, so create + enqueue the initial Task first.
            await event_queue.enqueue_event(
                Task(
                    id=task_id,
                    context_id=context_id,
                    status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),
                )
            )

            await updater.start_work(
                message=self._new_agent_message(
                    updater,
                    'Processing your request...',
                    metadata={
                        'phase': 'submitted',
                        'task_state': 'working',
                    },
                )
            )

            query = context.get_user_input()
            langfuse_request = self._build_langfuse_request(
                context,
                query,
                task_id=task_id,
                context_id=context_id,
            )
            last_status_signature: tuple[str, str] | None = None

            # Start of the turn measurement (generation metrics, Stack B)
            started_at = self._clock.monotonic()

            try:
                async for item in self.agent.stream(
                    query,
                    context_id,
                    langfuse_request=langfuse_request,
                ):
                    task_state = self._resolve_task_state(item)
                    content = self._resolve_content(item, task_state=task_state)
                    metadata = self._resolve_metadata(
                        item,
                        task_state=task_state,
                        task_id=task_id,
                        context_id=context_id,
                    )

                    signature = (task_state, content)
                    if task_state == 'working' and signature == last_status_signature:
                        continue
                    last_status_signature = signature

                    if task_state == 'completed':
                        await updater.add_artifact(
                            parts=[Part(text=content)],
                            name='analysis_result',
                            metadata=metadata,
                            last_chunk=True,
                        )
                        await updater.complete(
                            message=self._new_agent_message(
                                updater,
                                self._resolve_status_message(
                                    item,
                                    fallback_content=content,
                                ),
                                metadata=metadata,
                            )
                        )

                        # Generation metrics (Stack B): final task response
                        _log_generation_metrics(
                            self.agent.recorder, query, content, started_at, self._clock
                        )
                        return

                    if task_state == 'input_required':
                        await updater.requires_input(
                            message=self._new_agent_message(
                                updater,
                                content,
                                metadata=metadata,
                            )
                        )
                        return

                    if task_state == 'failed':
                        await updater.failed(
                            message=self._new_agent_message(
                                updater,
                                content,
                                metadata=metadata,
                            )
                        )
                        return

                    await updater.update_status(
                        TaskState.TASK_STATE_WORKING,
                        message=self._new_agent_message(
                            updater,
                            content,
                            metadata=metadata,
                        ),
                    )
            except Exception as exc:
                failure_content, failure_metadata = self._describe_exception(
                    exc,
                    context_id=context_id,
                )
                logger.error(
                    'Agent execution failed for task %s (context %s): %s',
                    task_id,
                    context_id,
                    failure_content,
                    exc_info=True,
                )
                await updater.failed(
                    message=self._new_agent_message(
                        updater,
                        failure_content,
                        metadata=failure_metadata,
                    )
                )
        finally:
            if running is not None and context_id:
                self._running.pop(context_id, None)

    def _validate_request(self, context: RequestContext) -> str | None:
        if not context.message:
            return self._t('error.agent.message_required')

        if not context.get_user_input().strip():
            return self._t('error.agent.text_input_required')

        return None

    def _new_agent_message(
        self,
        updater: TaskUpdater,
        content: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> Message:
        return updater.new_agent_message(
            parts=[Part(text=content)],
            metadata=self._json_safe(metadata or {}),
        )

    def _resolve_task_state(self, item: AgentStreamItem) -> TaskStateName:
        task_state: object = item.get('task_state')
        if isinstance(task_state, str) and task_state in TASK_STATES:
            return cast(TaskStateName, task_state)

        if item.get('is_task_complete'):
            return 'completed'
        if item.get('require_user_input'):
            return 'input_required'
        if item.get('is_error'):
            return 'failed'
        return 'working'

    def _resolve_content(
        self,
        item: AgentStreamItem,
        *,
        task_state: TaskStateName,
    ) -> str:
        content = str(item.get('content') or '').strip()
        if content:
            return content

        if task_state == 'completed':
            return 'The request completed successfully.'
        if task_state == 'input_required':
            return 'More information is required to continue.'
        if task_state == 'failed':
            return 'The request failed before a response could be produced.'
        return 'Processing your request...'

    def _resolve_metadata(
        self,
        item: AgentStreamItem,
        *,
        task_state: TaskStateName,
        task_id: str,
        context_id: str,
    ) -> dict[str, Any]:
        metadata = dict(item.get('metadata') or {})
        metadata.setdefault('task_state', task_state)
        metadata.setdefault('task_id', task_id)
        metadata.setdefault('context_id', context_id)
        safe: dict[str, Any] = self._json_safe(metadata)
        return safe

    def _resolve_status_message(
        self,
        item: AgentStreamItem,
        *,
        fallback_content: str,
    ) -> str:
        status_message = str(item.get('status_message') or '').strip()
        if status_message:
            return status_message
        return fallback_content

    def _json_safe(self, value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, dict):
            return {str(key): self._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._json_safe(item) for item in value]
        return str(value)

    def _coerce_langfuse_value(self, value: Any) -> str | None:
        if value is None:
            return None

        text = str(value).strip()
        if not text:
            return None
        return text[:200]

    def _coerce_langfuse_tags(self, value: Any) -> list[str]:
        if value is None:
            return []

        if isinstance(value, str):
            candidates = [item.strip() for item in value.split(',')]
        elif isinstance(value, (list, tuple, set)):
            candidates = [str(item).strip() for item in value]
        else:
            return []

        unique_tags: list[str] = []
        for candidate in candidates:
            if candidate and candidate not in unique_tags:
                unique_tags.append(candidate[:200])
        return unique_tags

    def _coerce_metadata_dict(self, value: Any) -> dict[str, Any]:
        if not value:
            return {}

        if isinstance(value, dict):
            coerced: dict[str, Any] = self._json_safe(value)
            return coerced

        try:
            mapped: dict[str, Any] = self._json_safe(dict(value))
            return mapped
        except Exception:
            return {}

    def _compact_trace_metadata(
        self,
        metadata: dict[str, Any],
    ) -> dict[str, str]:
        compact: dict[str, str] = {}
        for key, value in metadata.items():
            text = self._coerce_langfuse_value(value)
            if text is None:
                continue
            compact[str(key)] = text
        return compact

    def _resolve_langfuse_user_id(
        self,
        context: RequestContext,
        metadata: dict[str, Any],
    ) -> str | None:
        user = getattr(context.call_context, 'user', None)
        if (
            user is not None
            and getattr(user, 'is_authenticated', False)
            and getattr(user, 'user_name', '')
        ):
            return self._coerce_langfuse_value(user.user_name)

        for key in (
            'langfuse_user_id',
            'langfuseUserId',
            'user_id',
            'userId',
            'end_user_id',
            'endUserId',
        ):
            value = self._coerce_langfuse_value(metadata.get(key))
            if value is not None:
                return value

        return None

    def _build_langfuse_request(
        self,
        context: RequestContext,
        query: str,
        *,
        task_id: str,
        context_id: str,
    ) -> LangfuseRequest:
        request_metadata = self._coerce_metadata_dict(context.metadata)
        message_metadata = self._coerce_metadata_dict(
            getattr(context.message, 'metadata', None)
        )
        combined_metadata = {**request_metadata, **message_metadata}
        user_id = self._resolve_langfuse_user_id(context, combined_metadata)

        explicit_trace_id = self._coerce_langfuse_value(
            combined_metadata.get('langfuse_trace_id')
            or combined_metadata.get('langfuseTraceId')
            or combined_metadata.get('trace_id')
        )
        explicit_session_id = self._coerce_langfuse_value(
            combined_metadata.get('langfuse_session_id')
            or combined_metadata.get('langfuseSessionId')
            or combined_metadata.get('session_id')
            or combined_metadata.get('sessionId')
        )
        trace_name = (
            self._coerce_langfuse_value(
                combined_metadata.get('langfuse_trace_name')
                or combined_metadata.get('langfuseTraceName')
            )
            or 'Deep Research Agent request'
        )
        tags = ['a2a', 'langgraph']
        for tag in self._coerce_langfuse_tags(
            combined_metadata.get('langfuse_tags')
            or combined_metadata.get('langfuseTags')
        ):
            if tag not in tags:
                tags.append(tag)

        message_id = self._coerce_langfuse_value(
            getattr(context.message, 'message_id', None)
        )
        trace_id = explicit_trace_id or self.agent.create_langfuse_trace_id(
            task_id or message_id
        )
        core_metadata = {
            'a2a_task_id': task_id,
            'a2a_context_id': context_id,
            'a2a_message_id': message_id,
            'a2a_tenant': context.tenant,
            'agent_settings': self.agent.settings.agent_settings,
        }

        observation_metadata = {
            **core_metadata,
            'request_metadata': request_metadata or None,
            'message_metadata': message_metadata or None,
            'langfuse_user_id': user_id,
        }

        return LangfuseRequest(
            input_text=query,
            session_id=explicit_session_id or context_id,
            trace_name=trace_name,
            trace_id=trace_id,
            user_id=user_id,
            tags=tags,
            trace_metadata=self._compact_trace_metadata(core_metadata),
            observation_metadata=self._json_safe(observation_metadata),
            langchain_metadata=self._json_safe(core_metadata),
        )

    def _extract_openai_error_message(
        self,
        error: openai.BadRequestError,
    ) -> str:
        body = getattr(error, 'body', None)
        if isinstance(body, dict):
            nested_error = body.get('error')
            if isinstance(nested_error, dict):
                nested_message = nested_error.get('message')
                if isinstance(nested_message, str) and nested_message.strip():
                    return nested_message.strip()

            body_message = body.get('message')
            if isinstance(body_message, str) and body_message.strip():
                return body_message.strip()

        return str(error).strip()

    def _describe_exception(
        self,
        error: Exception,
        *,
        context_id: str,
    ) -> tuple[str, dict[str, Any]]:
        metadata: dict[str, Any] = {
            'phase': 'failed',
            'task_state': 'failed',
            'context_id': context_id,
            'error_type': type(error).__name__,
        }

        provider_message = str(error).strip()

        if isinstance(error, openai.BadRequestError):
            provider_message = self._extract_openai_error_message(error)
            metadata['provider'] = 'openai'
            if getattr(error, 'request_id', None):
                metadata['provider_request_id'] = error.request_id

            match = CONTEXT_WINDOW_PATTERN.search(provider_message)
            if match:
                max_tokens = int(match.group('max_tokens'))
                input_tokens = int(match.group('input_tokens'))
                metadata.update(
                    {
                        'error_code': 'context_length_exceeded',
                        'max_input_tokens': max_tokens,
                        'input_tokens': input_tokens,
                        'provider_message': provider_message,
                    }
                )
                return (
                    self._t(
                        'error.agent.context_window',
                        input_tokens=input_tokens,
                        max_tokens=max_tokens,
                    ),
                    metadata,
                )

            metadata.update(
                {
                    'error_code': 'bad_request',
                    'provider_message': provider_message,
                }
            )
            return (
                self._t(
                    'error.agent.provider_rejected',
                    provider_message=provider_message,
                ),
                metadata,
            )

        if isinstance(error, httpx.TimeoutException):
            metadata['error_code'] = 'upstream_timeout'
            return (self._t('error.agent.upstream_timeout'), metadata)

        if isinstance(error, httpx.HTTPError):
            metadata['error_code'] = 'upstream_http_error'
            metadata['provider_message'] = provider_message
            return (
                self._t(
                    'error.agent.upstream_http_error',
                    provider_message=provider_message,
                ),
                metadata,
            )

        match = CONTEXT_WINDOW_PATTERN.search(provider_message)
        if match:
            max_tokens = int(match.group('max_tokens'))
            input_tokens = int(match.group('input_tokens'))
            metadata.update(
                {
                    'error_code': 'context_length_exceeded',
                    'max_input_tokens': max_tokens,
                    'input_tokens': input_tokens,
                    'provider_message': provider_message,
                }
            )
            return (
                self._t(
                    'error.agent.context_window',
                    input_tokens=input_tokens,
                    max_tokens=max_tokens,
                ),
                metadata,
            )

        metadata['error_code'] = 'agent_execution_failed'
        metadata['provider_message'] = provider_message
        return (
            f'The agent failed while processing the task: {provider_message}',
            metadata,
        )

    async def cancel(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        task_id = context.task_id
        context_id = context.context_id
        if not task_id or not context_id:
            raise UnsupportedOperationError(
                message='Cannot cancel a task without task_id and context_id.'
            )

        stopped = self._stop_stream(context_id)

        updater = TaskUpdater(
            event_queue=event_queue,
            task_id=task_id,
            context_id=context_id,
        )
        await updater.cancel(
            message=updater.new_agent_message(
                parts=[Part(text='Task cancelled by request.')],
                metadata={'cancelled_running_work': stopped},
            )
        )

    def _stop_stream(self, context_id: str) -> bool:
        """Cancel the turn running for this conversation, if there is one.

        Cancelling the task is what actually stops the model call: the
        ``CancelledError`` unwinds the agent's stream generator, whose
        ``finally`` releases the toolsets and the tracing span.
        """
        running = self._running.get(context_id)
        if running is None or running.done():
            return False
        running.cancel()
        return True
