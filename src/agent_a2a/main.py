"""Entry point.

Deliberately small: resolve configuration, hand it to the composition root, and
serve. No adapter is imported or instantiated anywhere outside ``bootstrap``.
"""

from __future__ import annotations

import asyncio
import sys

import click
import uvicorn

from agent_a2a.adapters.a2a.transport import (
    GrpcServerGroup,
    build_request_handler,
    mount_protocol_routes,
)
from agent_a2a.app.factory import create_app
from agent_a2a.bootstrap import create_dependencies
from agent_a2a.config import Settings, get_settings
from agent_a2a.domain.errors import ConfigurationError
from agent_a2a.domain.keys import AGENT_CARD_PATH
from agent_a2a.features.agent import AnalysisAgentExecutor
from agent_a2a.features.agent.card import PortLayout, build_agent_card
from agent_a2a.i18n import translator_for
from agent_a2a.observability.logging import configure_logging, get_logger

logger = get_logger(__name__)


async def serve(
    settings: Settings, *, http_port: int, grpc_port: int, compat_grpc_port: int
) -> None:
    """Bind the HTTP and gRPC listeners and run until interrupted.

    Everything that can acquire a resource happens inside the ``try``, so a
    failure anywhere in startup — a port already in use, a transport that will
    not bind — still releases what was acquired before it.
    """
    dependencies = create_dependencies(settings=settings)
    grpc_servers = GrpcServerGroup()

    try:
        agent = dependencies.agent
        if agent is None:
            raise ConfigurationError(
                'The composition root must build an agent; got none.'
            )

        ports = PortLayout(http_port, grpc_port, compat_grpc_port)
        agent_card = build_agent_card(
            settings,
            public_host=settings.server.public_host,
            ports=ports,
            version=dependencies.build.version,
        )
        executor = AnalysisAgentExecutor(agent, translator_for(settings.locale.default))
        request_handler = build_request_handler(agent_card, executor)

        app = create_app(dependencies)
        mount_protocol_routes(app, request_handler, agent_card=agent_card)

        await grpc_servers.add(
            request_handler,
            bind_host=settings.server.host,
            port=grpc_port,
            compat=False,
        )
        await grpc_servers.add(
            request_handler,
            bind_host=settings.server.host,
            port=compat_grpc_port,
            compat=True,
        )

        logger.info(
            'server.listening',
            base_url=f'http://{settings.server.public_host}:{http_port}',
            agent_card=(
                f'http://{settings.server.public_host}:{http_port}{AGENT_CARD_PATH}'
            ),
        )

        config = uvicorn.Config(
            app, host=settings.server.host, port=http_port, log_config=None
        )
        await uvicorn.Server(config).serve()
    finally:
        await grpc_servers.stop()
        await dependencies.shutdown()


@click.command()
@click.option('--host', default=None, help='Bind address (default: A2A_HOST).')
@click.option('--port', 'http_port', default=None, type=int, help='HTTP port.')
@click.option('--grpc-port', default=None, type=int, help='A2A 1.0 gRPC port.')
@click.option('--compat-grpc-port', default=None, type=int, help='A2A 0.3 gRPC port.')
def main(
    host: str | None,
    http_port: int | None,
    grpc_port: int | None,
    compat_grpc_port: int | None,
) -> None:
    """Start the A2A agent server."""
    configure_logging()
    try:
        settings = get_settings()
        if host:
            settings.server.host = host
        asyncio.run(
            serve(
                settings,
                http_port=http_port or settings.server.http_port,
                grpc_port=(
                    grpc_port if grpc_port is not None else settings.server.grpc_port
                ),
                compat_grpc_port=(
                    compat_grpc_port
                    if compat_grpc_port is not None
                    else settings.server.compat_grpc_port
                ),
            )
        )
    except ConfigurationError as exc:
        logger.error('configuration.invalid', error=str(exc))
        sys.exit(2)
    except KeyboardInterrupt:  # pragma: no cover
        pass
    except Exception:
        logger.exception('server.startup_failed')
        sys.exit(1)


if __name__ == '__main__':
    main()
