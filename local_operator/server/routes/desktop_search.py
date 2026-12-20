"""Sessionless desktop controls for built-in search, never arbitrary MCP servers."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    TypeAdapter,
    ValidationError,
)

from local_operator.mcp.desktop import MCPRefusal
from local_operator.providers.registry import (
    remove_provider_key,
    stored_provider_env_keys,
)
from local_operator.server.desktop import require_desktop
from local_operator.server.mcp_host import McpHost, mcp_host
from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.routes.desktop_mcp import (
    Result,
    _refuse_if_retiring,
    _refused,
)
from local_operator.server.routes.desktop_sessions import reply
from local_operator.web_search.oauth import OAUTH_ENDPOINTS, signed_in_endpoints

router = APIRouter(tags=["Desktop search"], dependencies=[Depends(require_desktop)])

# No model-provider credentials (including DeepSeek), arbitrary environment
# names, URLs or project configuration are addressable through this route.
SearchAccount = Literal["tavily", "exa", "parallel", "perplexity", "keenable", "brave", "serpapi"]


class Login(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["login"]
    provider: SearchAccount


class Remove(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["logout", "remove_key"]
    provider: SearchAccount
    confirmed: StrictBool


class Operation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["status", "cancel"]
    operation_id: str = Field(pattern="^[a-f0-9]{32}$")


_CONTROL = TypeAdapter(Annotated[Login | Remove | Operation, Field(discriminator="action")])


def _key_names(provider: SearchAccount) -> tuple[str, ...]:
    from local_operator.web_search.providers import PROVIDERS

    return PROVIDERS[provider].credential_keys


def _active_name(names: tuple[str, ...], stored: set[str]) -> str:
    # Same store-first precedence as the adapter, including SerpApi's alias.
    return next((name for name in names if name in stored), names[0])


def _rows(base: Path) -> list[dict[str, Any]]:
    stored = stored_provider_env_keys(base)
    signed_in = signed_in_endpoints(base)
    rows = []
    for provider in get_args(SearchAccount):
        names = _key_names(provider)
        name = _active_name(names, stored)
        rows.append(
            {
                "id": provider,
                "key_name": name,
                "key_stored": name in stored,
                "key_from_env": any(os.environ.get(key, "").strip() for key in names),
                "oauth_supported": provider in OAUTH_ENDPOINTS,
                "oauth_signed_in": provider in signed_in,
            }
        )
    return rows


def _remove_key(provider: SearchAccount, base: Path) -> None:
    try:
        stored = stored_provider_env_keys(base)
        name = _active_name(_key_names(provider), stored)
        if name in stored and remove_provider_key(name, base=base):
            return
    except Exception:
        # A damaged store can raise outside the store's own exception family.
        pass
    raise MCPRefusal("write_failed")


async def _document(host: McpHost, operation: dict[str, Any] | None = None):
    # Snapshot operation status first. If consent finishes during the local
    # credential read, report running once more, never complete with old rows:
    # a complete operation is the client's signal to stop polling.
    operations = host.search_operations()
    rows = await asyncio.to_thread(_rows, host.search_base)
    running = host.ops.running
    for op in operations:
        if op["id"] not in running:
            op["authorization_url"] = None
        if operation and operation["id"] == op["id"]:
            operation = op
    return reply(
        {
            "data": {
                "providers": rows,
                "operations": operations,
                "operation": operation,
            }
        }
    )


@router.get("/v1/desktop/search-providers", response_model=CRUDResponse[Result])
async def search_providers(request: Request):
    return await _document(mcp_host(request.app.state))


@router.post("/v1/desktop/search-providers", response_model=CRUDResponse[Result])
async def search_control(request: Request):
    # Do not let validation errors reflect arbitrary renderer inputs (e.g. an
    # API key mistakenly posted to this route instead of credentials.update).
    try:
        body = _CONTROL.validate_json(await request.body())
        if isinstance(body, Remove) and not body.confirmed:
            raise ValueError
    except (ValidationError, ValueError):
        raise HTTPException(422, {"code": "invalid_request"}) from None
    host = mcp_host(request.app.state)
    operation = None
    try:
        if isinstance(body, Operation):
            operation = await host.search_grant(body.action, operation_id=body.operation_id)
        else:
            _refuse_if_retiring(request)
            if body.action == "remove_key":
                await asyncio.to_thread(_remove_key, body.provider, host.search_base)
            else:
                operation = await host.search_grant(body.action, body.provider)
    except MCPRefusal as error:
        raise _refused(error) from None
    return await _document(host, operation)
