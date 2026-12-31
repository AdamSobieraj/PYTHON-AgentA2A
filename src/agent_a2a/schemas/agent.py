"""Agent-facing data contracts: runtime config, stream items, agent card bits."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from agent_a2a.schemas.mcp import AgentModelConfig, AgentRuntimeConfig, McpServerConfig


class AgentStreamItem(TypedDict, total=False):
    """One streamed item on its way to the A2A client.

    This is the single definition; the A2A executor and the agent service both
    build these dicts, so the shape lives here rather than in either of them.
    """

    content: str
    status_message: str
    task_state: Literal['working', 'completed', 'input_required', 'failed']
    is_task_complete: bool
    require_user_input: bool
    metadata: dict[str, Any]


class AgentSkillContract(BaseModel):
    """One advertised skill on the agent card."""

    model_config = ConfigDict(extra='ignore')

    id: str
    name: str
    description: str
    tags: list[str] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)
    input_modes: list[str] = Field(default_factory=lambda: ['text'])
    output_modes: list[str] = Field(default_factory=lambda: ['text'])


__all__ = [
    'AgentModelConfig',
    'AgentRuntimeConfig',
    'AgentSkillContract',
    'AgentStreamItem',
    'McpServerConfig',
]

_ = Any  # re-exported for feature modules that build dynamic models
