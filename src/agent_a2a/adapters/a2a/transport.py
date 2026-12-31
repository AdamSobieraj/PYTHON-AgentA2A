"""A2A protocol transport (vendor adapter).

The only module that mounts the ``a2a-sdk`` route tables and serves the gRPC
servers. Everything above this layer sees plain FastAPI routes.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any

from a2a.types import GetTaskRequest, ListTasksRequest
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from google.protobuf.json_format import MessageToDict

from agent_a2a.domain.keys import (
    AGENT_CARD_PATH,
    JSONRPC_PATH,
    REST_PATH,
    REST_TASKS_PATH,
)

#: The generated ``*_pb2_grpc`` modules are untyped, so the servicer registrar is
#: given its shape here once instead of at every call site.
type ServicerRegistrar = Callable[[Any, Any], None]


def add_servicer(registrar: Any, servicer: Any, server: Any) -> None:
    """Bind a generated gRPC servicer to a server through a typed callable."""
    bind: ServicerRegistrar = registrar
    bind(servicer, server)


def _build_call_context(request: Request) -> Any:
    from a2a.server.routes.common import DefaultServerCallContextBuilder

    context = DefaultServerCallContextBuilder().build(request)
    if 'tenant' in request.path_params:
        context.tenant = request.path_params['tenant']
    return context


def mount_protocol_routes(
    app: FastAPI,
    request_handler: Any,
    *,
    agent_card: Any,
) -> None:
    """Attach discovery, the documented REST GETs and the SDK route tables."""
    from a2a.server.request_handlers.response_helpers import agent_card_to_dict
    from a2a.server.routes import create_jsonrpc_routes, create_rest_routes
    from a2a.utils.proto_utils import parse_params

    rest_tag = 'A2A REST'

    @app.get(AGENT_CARD_PATH, tags=['A2A Discovery'], summary='Get agent card')
    async def get_agent_card() -> JSONResponse:
        return JSONResponse(agent_card_to_dict(agent_card))

    @app.get(
        f'{REST_TASKS_PATH}',
        tags=[rest_tag],
        summary='List A2A tasks',
        description='REST GET endpoint for listing tasks.',
    )
    async def rest_list_tasks(request: Request) -> JSONResponse:
        context = _build_call_context(request)
        params = ListTasksRequest()
        parse_params(request.query_params, params)
        result = await request_handler.on_list_tasks(params, context)
        return JSONResponse(
            content=MessageToDict(
                result,
                preserving_proto_field_name=False,
                always_print_fields_with_no_presence=True,
            )
        )

    @app.get(
        f'{REST_TASKS_PATH}/{{id}}',
        tags=[rest_tag],
        summary='Get A2A task',
        description='REST GET endpoint for fetching a task by id.',
    )
    async def rest_get_task(id: str, request: Request) -> JSONResponse:
        context = _build_call_context(request)
        params = GetTaskRequest(id=id)
        parse_params(request.query_params, params)
        task = await request_handler.on_get_task(params, context)
        if not task:
            raise HTTPException(status_code=404, detail='Task not found')
        return JSONResponse(
            content=MessageToDict(task, preserving_proto_field_name=False)
        )

    app.routes.extend(
        create_jsonrpc_routes(
            request_handler=request_handler,
            rpc_url=JSONRPC_PATH,
            enable_v0_3_compat=True,
        )
    )
    app.routes.extend(
        create_rest_routes(
            request_handler=request_handler,
            path_prefix=REST_PATH,
            enable_v0_3_compat=True,
        )
    )


async def start_grpc_server(
    request_handler: Any, *, bind_host: str, port: int, compat: bool = False
) -> tuple[Any, int]:
    """Bind and start one gRPC server (A2A 1.0, or the 0.3 compatibility one)."""
    import grpc

    server = grpc.aio.server()
    try:
        bound_port = server.add_insecure_port(f'{bind_host}:{port}')
        if bound_port == 0:
            raise OSError(
                f'Unable to bind {"compatibility " if compat else ""}gRPC '
                f'server to {bind_host}:{port}.'
            )

        if compat:
            from a2a.compat.v0_3 import a2a_v0_3_pb2_grpc
            from a2a.compat.v0_3.grpc_handler import CompatGrpcHandler

            add_servicer(
                a2a_v0_3_pb2_grpc.add_A2AServiceServicer_to_server,
                CompatGrpcHandler(request_handler),
                server,
            )
        else:
            from a2a.server.request_handlers import GrpcHandler
            from a2a.types import a2a_pb2_grpc

            add_servicer(
                a2a_pb2_grpc.add_A2AServiceServicer_to_server,
                GrpcHandler(request_handler),
                server,
            )

        await server.start()
        return server, bound_port
    except Exception:
        with contextlib.suppress(Exception):
            await server.stop(0)
        raise


class GrpcServerGroup:
    """Lifecycle owner for the gRPC listeners."""

    def __init__(self) -> None:
        self._servers: list[Any] = []

    async def add(
        self, request_handler: Any, *, bind_host: str, port: int, compat: bool
    ) -> int:
        if not port:
            return 0
        server, bound_port = await start_grpc_server(
            request_handler, bind_host=bind_host, port=port, compat=compat
        )
        self._servers.append(server)
        return bound_port

    async def stop(self) -> None:
        servers, self._servers = self._servers, []
        for server in servers:
            with contextlib.suppress(Exception):
                await server.stop(0)


def build_request_handler(agent_card: Any, agent_executor: Any) -> Any:
    """Wire the SDK request handler around this service's executor."""
    from a2a.server.request_handlers import DefaultRequestHandler
    from a2a.server.tasks import InMemoryTaskStore

    return DefaultRequestHandler(
        agent_executor=agent_executor,
        task_store=InMemoryTaskStore(),
        agent_card=agent_card,
    )
