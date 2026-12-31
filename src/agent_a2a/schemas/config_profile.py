"""Shape of the profiled (non-secret) configuration in ``config/*.json``.

The merged document the loader resolves is validated against these models, so a
typo in a profile or a wrong-typed environment override fails at startup instead
of surfacing as a ``KeyError`` halfway through a request. Every field has the
same default as ``config/default.json``, which keeps "a profile holds only the
keys that differ" honest: a partial document still validates.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class _Section(BaseModel):
    """A config section: unknown keys are a typo, so they are rejected."""

    model_config = ConfigDict(extra='forbid', frozen=False)


class AgentProfile(_Section):
    name: str = 'Deep Research Agent'
    description: str = ''
    skill_id: str = ''
    skill_name: str = ''
    skill_tags: list[str] = Field(default_factory=list)
    temperature: float = 0.0
    refresh_interval_seconds: int = 30
    supported_input_modes: list[str] = Field(default_factory=lambda: ['text'])
    supported_output_modes: list[str] = Field(default_factory=lambda: ['text'])


class PaginationProfile(_Section):
    default_limit: int = Field(default=100, ge=1)
    max_limit: int = Field(default=1000, ge=1)


class McpProfile(_Section):
    request_timeout_seconds: int = Field(default=30, ge=0)
    reconnect_backoff_seconds: int = Field(default=5, ge=0)


class FeaturesProfile(_Section):
    langfuse_tracing: bool = False
    rag_metrics: bool = True


class ProfiledConfig(BaseModel):
    """The whole profiled document.

    ``extra='allow'`` at the top level only: a profile may add a new section
    without a code change, but a section it does know must be well formed.
    """

    model_config = ConfigDict(extra='allow')

    agent: AgentProfile = Field(default_factory=AgentProfile)
    pagination: PaginationProfile = Field(default_factory=PaginationProfile)
    mcp: McpProfile = Field(default_factory=McpProfile)
    features: FeaturesProfile = Field(default_factory=FeaturesProfile)


__all__ = [
    'AgentProfile',
    'FeaturesProfile',
    'McpProfile',
    'PaginationProfile',
    'ProfiledConfig',
]
