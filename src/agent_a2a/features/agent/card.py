"""Agent card construction.

The card is the published identity of this agent. It is derived from validated
settings and the resolved port layout — nothing here reads the environment or
opens a socket.
"""

from __future__ import annotations

from dataclasses import dataclass

from a2a.types import AgentInterface

from agent_a2a.config import Settings
from agent_a2a.domain.keys import (
    BINDING_GRPC,
    BINDING_HTTP_JSON,
    BINDING_JSONRPC,
    JSONRPC_PATH,
    PROTOCOL_VERSION_0_3,
    PROTOCOL_VERSION_1_0,
    REST_PATH,
)


@dataclass(frozen=True)
class PortLayout:
    """Where each transport actually listens (0 disables a transport)."""

    http: int
    grpc: int
    compat_grpc: int


@dataclass(frozen=True)
class AgentCardContract:
    """Everything the card advertises, derived from configuration."""

    name: str
    description: str
    organization: str
    version: str
    skill_id: str
    skill_name: str
    skill_description: str
    skill_tags: tuple[str, ...]
    input_modes: tuple[str, ...]
    output_modes: tuple[str, ...]


def card_contract(settings: Settings, version: str) -> AgentCardContract:
    """Pure mapping from settings to the published card fields."""
    agent = settings.server
    return AgentCardContract(
        name=agent.agent_name,
        description=agent.agent_description,
        organization=agent.agent_name,
        version=version,
        skill_id='system_analysis',
        skill_name='System Analysis Tool',
        skill_description='Helps with system analysis and research tasks.',
        skill_tags=('system-analysis', 'research'),
        input_modes=('text',),
        output_modes=('text', 'task-status'),
    )


def supported_interfaces(
    contract: AgentCardContract, public_host: str, ports: PortLayout
) -> list[dict[str, str]]:
    """Interface list for the card: both protocol versions on every binding."""
    http_base_url = f'http://{public_host}:{ports.http}'
    interfaces: list[dict[str, str]] = [
        {
            'protocolBinding': BINDING_JSONRPC,
            'protocolVersion': PROTOCOL_VERSION_1_0,
            'url': f'{http_base_url}{JSONRPC_PATH}',
        },
        {
            'protocolBinding': BINDING_HTTP_JSON,
            'protocolVersion': PROTOCOL_VERSION_1_0,
            'url': f'{http_base_url}{REST_PATH}',
        },
    ]
    if ports.grpc:
        interfaces.append(
            {
                'protocolBinding': BINDING_GRPC,
                'protocolVersion': PROTOCOL_VERSION_1_0,
                'url': f'{public_host}:{ports.grpc}',
            }
        )

    interfaces.extend(
        [
            {
                'protocolBinding': BINDING_JSONRPC,
                'protocolVersion': PROTOCOL_VERSION_0_3,
                'url': f'{http_base_url}{JSONRPC_PATH}',
            },
            {
                'protocolBinding': BINDING_HTTP_JSON,
                'protocolVersion': PROTOCOL_VERSION_0_3,
                'url': f'{http_base_url}{REST_PATH}',
            },
        ]
    )
    if ports.compat_grpc:
        interfaces.append(
            {
                'protocolBinding': BINDING_GRPC,
                'protocolVersion': PROTOCOL_VERSION_0_3,
                'url': f'{public_host}:{ports.compat_grpc}',
            }
        )
    return interfaces


def build_agent_card(
    settings: Settings, *, public_host: str, ports: PortLayout, version: str
) -> object:
    """Build the SDK ``AgentCard``.

    The SDK type is confined to this function's return value; callers treat it as
    an opaque object and the transport adapter serialises it.
    """
    from a2a.types import (
        AgentCapabilities,
        AgentCard,
        AgentProvider,
        AgentSkill,
    )

    contract = card_contract(settings, version)
    interfaces = supported_interfaces(contract, public_host, ports)

    skill = AgentSkill(
        id=contract.skill_id,
        name=contract.skill_name,
        description=contract.skill_description,
        tags=list(contract.skill_tags),
        examples=['What is system analysis?'],
        input_modes=list(contract.input_modes),
        output_modes=list(contract.output_modes),
    )

    return AgentCard(
        name=contract.name,
        description=contract.description,
        provider=AgentProvider(
            organization=contract.organization,
            url=f'http://{public_host}:{ports.http}',
        ),
        version=contract.version,
        default_input_modes=list(contract.input_modes),
        default_output_modes=list(contract.output_modes),
        capabilities=AgentCapabilities(streaming=True, push_notifications=False),
        skills=[skill],
        supported_interfaces=[_interface_from_mapping(item) for item in interfaces],
    )


def _interface_from_mapping(item: dict[str, str]) -> AgentInterface:
    return AgentInterface(
        protocol_binding=item['protocolBinding'],
        protocol_version=item['protocolVersion'],
        url=item['url'],
    )


__all__ = [
    'AgentCardContract',
    'PortLayout',
    'build_agent_card',
    'card_contract',
    'supported_interfaces',
]
