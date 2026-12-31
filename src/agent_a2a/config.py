"""Validated environment configuration.

This module is the **only** place in the codebase that reads ``os.environ``.
Every other module receives typed settings through dependency injection; nothing
else may call ``os.getenv`` / ``os.environ``.

Environment variable naming maps 1:1 onto the nested model paths:
``ChatSettings.base_url`` <- ``CHAT_BASE_URL``. See ``.env.example`` for the
full documented list.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Annotated, Any, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from agent_a2a.domain.errors import ConfigurationError


class _Section(BaseSettings):
    """Base for nested settings: fields come from ``<SECTION>_<FIELD>`` env vars.

    It must derive from ``BaseSettings``, not ``BaseModel``: pydantic-settings
    only reads the environment for settings sources, so a plain ``BaseModel``
    nested field would silently ignore ``CHAT_BASE_URL`` & friends.
    """

    model_config = SettingsConfigDict(
        env_ignore_empty=True,
        extra='ignore',
        frozen=False,
    )


class ChatSettings(_Section):
    """Outbound LLM (OpenAI-compatible endpoint, e.g. LM Studio)."""

    model_config = SettingsConfigDict(env_prefix='CHAT_', extra='ignore')

    provider: str = 'local'
    api_key: SecretStr = SecretStr('EMPTY')
    base_url: str
    model: str

    @model_validator(mode='after')
    def _require_endpoint(self) -> Self:
        if not self.base_url.strip():
            raise ConfigurationError('CHAT_BASE_URL must be set.')
        if not self.model.strip():
            raise ConfigurationError('CHAT_MODEL must be set.')
        return self


class ServerSettings(_Section):
    """Where the A2A server binds, and how it advertises itself to clients."""

    model_config = SettingsConfigDict(env_prefix='A2A_', extra='ignore')

    host: str = 'localhost'
    url: str | None = None
    http_port: int = 10000
    grpc_port: int = 10001
    compat_grpc_port: int = 10002
    agent_name: str = 'Deep Research Agent'
    agent_description: str = 'Helps with deep research and system analysis.'

    @model_validator(mode='after')
    def _ports_are_distinct(self) -> Self:
        ports = {self.http_port, self.grpc_port, self.compat_grpc_port}
        ports.discard(0)
        if len(ports) != 3:
            raise ConfigurationError(
                'HTTP, gRPC and compatibility gRPC ports must be distinct.'
            )
        if min(self.http_port, self.grpc_port, self.compat_grpc_port) < 0:
            raise ConfigurationError('Ports must be zero or positive integers.')
        return self

    @property
    def public_host(self) -> str:
        """Host published in the agent card (bind address is often 0.0.0.0)."""
        # Wildcards are recognised here, never bound to.
        return self.host if self.host not in {'0.0.0.0', '::'} else '127.0.0.1'  # noqa: S104


class McpSettings(_Section):
    """Upstream MCP tool servers the ReAct agent connects to."""

    model_config = SettingsConfigDict(env_prefix='', extra='ignore')

    internal_mcp_url: str = 'http://localhost:8011/mcp'
    atlassian_mcp_url: str = 'http://localhost:9002/mcp/'
    default_headers: dict[str, str] = Field(default_factory=dict)

    @field_validator('default_headers', mode='before')
    @classmethod
    def _parse_headers(cls, value: Any) -> dict[str, str]:
        import json

        if isinstance(value, dict):
            return {str(k): str(v) for k, v in value.items()}
        if value in (None, ''):
            return {}
        parsed = json.loads(str(value))
        if not isinstance(parsed, dict):
            raise ConfigurationError('DEFAULT_HEADERS must be a JSON object.')
        return {str(k): str(v) for k, v in parsed.items()}


class LangfuseSettings(_Section):
    """Tracing backend; disabled unless ``LANGFUSE_ENABLED`` is truthy."""

    model_config = SettingsConfigDict(env_prefix='LANGFUSE_', extra='ignore')

    enabled: bool = False
    public_key: SecretStr | None = None
    secret_key: SecretStr | None = None
    base_url: str = 'http://localhost:3000'

    @model_validator(mode='after')
    def _keys_present_when_enabled(self) -> Self:
        if self.enabled and (self.public_key is None or self.secret_key is None):
            raise ConfigurationError(
                'LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are required '
                'when LANGFUSE_ENABLED is set.'
            )
        return self


class MetricsDbSettings(_Section):
    """Postgres connection for the metrics store."""

    model_config = SettingsConfigDict(env_prefix='METRICS_DB_', extra='ignore')

    host: str = 'localhost'
    port: int = 5432
    user: str = 'postgres'
    password: SecretStr = SecretStr('')
    name: str = 'rag_metrics'
    pool_min: int = 1
    pool_max: int = 10
    pool_max_valid: int = Field(default=10, exclude=True)

    @model_validator(mode='after')
    def _pool_is_sane(self) -> Self:
        if self.pool_min < 0 or self.pool_max <= 0:
            raise ConfigurationError('METRICS_DB pool bounds must be positive.')
        if self.pool_min > self.pool_max:
            raise ConfigurationError(
                'METRICS_DB_POOL_MIN must not exceed METRICS_DB_POOL_MAX.'
            )
        return self


class MetricsSettings(_Section):
    """Metrics storage selection (``file`` | ``postgres``)."""

    model_config = SettingsConfigDict(env_prefix='METRICS_', extra='ignore')

    storage_type: str = 'file'
    file_path: str = 'rag_metrics.jsonl'
    db: MetricsDbSettings = Field(default_factory=MetricsDbSettings)
    #: Apply the migrations at startup (``METRICS_AUTO_MIGRATE``). Off by
    #: default: in a fleet the migration is a deploy step, not something every
    #: replica does on boot. Turn it on for a single-node or dev deployment so
    #: the schema exists without a separate step.
    auto_migrate: bool = False

    @field_validator('storage_type')
    @classmethod
    def _known_storage(cls, value: str) -> str:
        from agent_a2a.domain.keys import KNOWN_METRICS_STORAGES

        normalized = value.strip().lower()
        if normalized not in KNOWN_METRICS_STORAGES:
            raise ConfigurationError(
                f'METRICS_STORAGE_TYPE must be one of '
                f'{sorted(KNOWN_METRICS_STORAGES)}, got {value!r}.'
            )
        return normalized


class CorsSettings(_Section):
    """Cross-origin policy: an explicit allow-list, never ``*`` with credentials.

    CLAUDE.md: *"CORS is an explicit allow-list, never ``*`` with credentials."*
    An empty list means "no cross-origin access at all", which is the safe
    default — a deployment that needs it says so in the environment.
    """

    model_config = SettingsConfigDict(env_prefix='CORS_', extra='ignore')

    # ``NoDecode`` keeps the raw environment string for the validators below:
    # pydantic-settings would otherwise try to JSON-decode it and reject a
    # comma-separated list before the field ever saw it.
    allowed_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)
    allowed_methods: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ['GET', 'POST', 'DELETE', 'OPTIONS']
    )
    allowed_headers: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ['accept', 'content-type', 'x-request-id']
    )

    @field_validator(
        'allowed_origins', 'allowed_methods', 'allowed_headers', mode='before'
    )
    @classmethod
    def _parse_lists(cls, value: object) -> list[str]:
        return _parse_list(value, 'CORS')


class RateLimitSettings(_Section):
    """Token-bucket budget for the public HTTP surface."""

    model_config = SettingsConfigDict(env_prefix='RATE_LIMIT_', extra='ignore')

    enabled: bool = False
    #: Requests allowed per window, per client identity.
    limit: int = 120
    #: Window length in seconds.
    window_seconds: int = 60

    @model_validator(mode='after')
    def _budget_is_positive(self) -> Self:
        if self.limit <= 0 or self.window_seconds <= 0:
            raise ConfigurationError('Rate limit budget must be positive.')
        return self


class LocaleSettings(_Section):
    """Default message locale for user-facing copy (``en`` is the fallback)."""

    model_config = SettingsConfigDict(env_prefix='LOCALE_', extra='ignore')

    default: str = 'en'


def _parse_list(value: object, name: str) -> list[str]:
    """Accept a JSON array or a comma-separated string; return a clean list."""
    import json

    if value is None or value == '':
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        text = value.strip()
        if text.startswith('['):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ConfigurationError(f'{name} must be a JSON array.') from exc
            if not isinstance(parsed, list):
                raise ConfigurationError(f'{name} must be a JSON array.')
            return [str(item) for item in parsed]
        return [item.strip() for item in text.split(',') if item.strip()]
    raise ConfigurationError(f'{name} must be a list of strings.')


class CostSettings(_Section):
    """Per-megapixel-token LLM prices used for cost metrics (USD)."""

    model_config = SettingsConfigDict(env_prefix='COST_', extra='ignore')

    input_per_mtoken: float = 0.0
    output_per_mtoken: float = 0.0


class TlsSettings(_Section):
    """Custom CA bundle for the homelab (LLM / MCP / Postgres)."""

    model_config = SettingsConfigDict(env_prefix='', extra='ignore')

    ca_bundle: str | None = None
    verify: bool = False


class Settings(BaseSettings):
    """Root settings object. Instantiated once, in the composition root only."""

    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        env_nested_delimiter='_',
        extra='ignore',
        case_sensitive=False,
    )

    chat: ChatSettings
    server: ServerSettings = Field(default_factory=ServerSettings)
    mcp: McpSettings = Field(default_factory=McpSettings)
    langfuse: LangfuseSettings = Field(default_factory=LangfuseSettings)
    metrics: MetricsSettings = Field(default_factory=MetricsSettings)
    cost: CostSettings = Field(default_factory=CostSettings)
    tls: TlsSettings = Field(default_factory=TlsSettings)
    cors: CorsSettings = Field(default_factory=CorsSettings)
    rate_limit: RateLimitSettings = Field(default_factory=RateLimitSettings)
    locale: LocaleSettings = Field(default_factory=LocaleSettings)

    # Profiled application configuration (non-secret), see config_loader.py.
    app_profile: str = 'default'

    agent_settings: str = 'Analyst agent'
    #: How often the background loop re-reads the prompt/MCP configuration.
    #: ``<= 0`` disables the loop; a request then only picks up changes on restart.
    agent_settings_refresh_interval_seconds: float = 30.0
    #: How long a resolved runtime configuration is reused before it is re-read.
    #: Without this every request pays for the prompt lookup (a file read, or a
    #: Langfuse round trip). ``<= 0`` restores the reload-every-request behaviour.
    agent_runtime_config_ttl_seconds: float = 30.0
    #: Conversations whose LangGraph checkpoints stay in process memory. Bounding
    #: it is what keeps an in-memory checkpointer from growing for ever; the
    #: oldest conversation is forgotten first.
    agent_checkpoint_max_threads: int = 1024

    @model_validator(mode='after')
    def _intervals_are_meaningful(self) -> Self:
        if self.agent_settings_refresh_interval_seconds < 0:
            raise ConfigurationError(
                'AGENT_SETTINGS_REFRESH_INTERVAL_SECONDS must not be negative.'
            )
        if self.agent_runtime_config_ttl_seconds < 0:
            raise ConfigurationError(
                'AGENT_RUNTIME_CONFIG_TTL_SECONDS must not be negative.'
            )
        if self.agent_checkpoint_max_threads < 1:
            raise ConfigurationError('AGENT_CHECKPOINT_MAX_THREADS must be at least 1.')
        return self

    # Deployment identity, reported by /healthz so every bug maps to a build.
    app_env: str = 'development'
    git_sha: str | None = None
    log_level: str = 'INFO'

    def env_snapshot(self) -> dict[str, str]:
        """Read-only view of the environment this process was configured from.

        Prompt templates expand ``${VAR}`` references; the *only* legal reader of
        ``os.environ`` is this module, so it hands the mapping out from here
        rather than letting feature code reach for it.
        """
        return dict(os.environ)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Build and validate settings from the environment. Cached per process."""
    try:
        return Settings()
    except Exception as exc:
        raise ConfigurationError(_describe(exc)) from exc


def _describe(exc: Exception) -> str:
    """Render a pydantic validation failure as one readable message."""
    from pydantic import ValidationError

    if isinstance(exc, ValidationError):
        parts = [
            f'{".".join(str(loc) for loc in err["loc"]) or "settings"}: {err["msg"]}'
            for err in exc.errors()
        ]
        return '; '.join(parts)
    return str(exc)
