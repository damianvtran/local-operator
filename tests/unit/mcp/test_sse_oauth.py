"""Unit and real-HTTP SSE integration tests for SSE MCP OAuth wiring."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any

import httpx2
import pytest
import uvicorn
from mcp.shared.auth import (
    OAuthClientInformationFull,
    OAuthClientMetadata,
    OAuthMetadata,
    OAuthToken,
)
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from local_operator.mcp import auth as auth_mod
from local_operator.mcp.auth import (
    DiscoveredOAuthEndpoints,
    McpAuthChallengeError,
    McpTokenStorage,
    ensure_mcp_oauth_fresh,
)
from local_operator.mcp.config import (
    MCPAuthConfig,
    MCPSseServerConfig,
    MCPStdioServerConfig,
)
from local_operator.mcp.manager import McpManager, McpServerStderr, _AuthChallengeWatcher
from local_operator.providers.auth_store import AuthStore


class _BearerAuth(httpx2.Auth):
    """Lightweight httpx2.Auth test double attaching a Bearer token."""

    def __init__(self, token: str) -> None:
        self.token = token

    def auth_flow(self, request: httpx2.Request):
        request.headers["Authorization"] = f"Bearer {self.token}"
        yield request


@pytest.mark.asyncio
async def test_sse_transport_wires_oauth_provider_and_challenge_watcher_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _open_transport_and_session passes auth + challenge-watching factory to sse_client."""
    url = "https://mcp.paypal.com/sse"
    cfg = MCPSseServerConfig(
        url=url,
        headers={"X-Custom": "1"},
        auth=MCPAuthConfig(type="oauth"),
    )
    manager = McpManager(tmp_path)
    sentinel_auth = _BearerAuth("tok-123")
    build_calls: list[dict[str, Any]] = []

    def fake_build_oauth_auth(
        arg_url: str,
        arg_cfg: Any,
        *,
        interactive: bool = False,
        force_brokered: bool = False,
    ) -> Any:
        build_calls.append(
            {
                "url": arg_url,
                "cfg": arg_cfg,
                "interactive": interactive,
                "force_brokered": force_brokered,
            }
        )
        return sentinel_auth

    monkeypatch.setattr(manager, "_build_oauth_auth", fake_build_oauth_auth)

    captured: dict[str, Any] = {}

    @asynccontextmanager
    async def fake_sse_client(
        arg_url: str,
        *,
        headers: dict[str, str] | None = None,
        httpx_client_factory: Any = None,
        auth: Any = None,
        **kwargs: Any,
    ):
        captured["url"] = arg_url
        captured["headers"] = headers
        captured["auth"] = auth
        captured["factory"] = httpx_client_factory
        # Invoke the factory so we can assert the hooks are attached to the returned client.
        client = httpx_client_factory(headers=headers, auth=auth)
        captured["client"] = client
        try:
            yield (None, None)
        finally:
            await client.aclose()

    class _FakeSession:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> _FakeSession:
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

        async def initialize(self) -> None:
            pass

    import mcp.client.session as mcp_session_mod
    import mcp.client.sse as mcp_sse_mod

    monkeypatch.setattr(mcp_sse_mod, "sse_client", fake_sse_client)
    monkeypatch.setattr(mcp_session_mod, "ClientSession", _FakeSession)

    watcher = _AuthChallengeWatcher(url)
    async with AsyncExitStack() as stack:
        conn = await manager._open_transport_and_session(
            stack,
            "paypal",
            cfg,
            timeout_s=10.0,
            stderr_log=McpServerStderr("paypal"),
            interactive=True,
            challenge_watcher=watcher,
            force_brokered=True,
        )

    assert build_calls == [
        {"url": url, "cfg": cfg, "interactive": True, "force_brokered": True}
    ]
    assert captured["url"] == url
    assert captured["headers"] == {"X-Custom": "1"}
    assert captured["auth"] is sentinel_auth
    assert callable(captured["factory"])
    assert conn.auth_challenge is watcher
    http_client = captured["client"]
    assert watcher.begin in http_client.event_hooks["request"]
    assert watcher.observe in http_client.event_hooks["response"]


@pytest.mark.asyncio
async def test_ensure_mcp_oauth_fresh_refreshes_expired_sse_grant_and_skips_stdio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ensure_mcp_oauth_fresh supports MCPSseServerConfig and skips stdio configs."""
    store = AuthStore(db_path=tmp_path / "auth.db")
    try:
        # Stdio config short-circuits immediately without discovery.
        stdio_cfg = MCPStdioServerConfig(command="npx", args=["-y", "demo"])
        assert await ensure_mcp_oauth_fresh("", stdio_cfg, store=store) is None

        url = "https://mcp.paypal.com/sse"
        sse_cfg = MCPSseServerConfig(url=url, auth=MCPAuthConfig(type="oauth"))
        storage = McpTokenStorage(url, store)

        # Seed an already-expired token + client_info so proactive refresh runs.
        await storage.set_client_info(
            OAuthClientInformationFull(
                client_id="cid-sse",
                client_secret="csec-sse",
                redirect_uris=["http://127.0.0.1:42424/callback"],
                metadata=OAuthClientMetadata(
                    redirect_uris=["http://127.0.0.1:42424/callback"]
                ),
            )
        )
        await storage.set_tokens(
            OAuthToken(
                access_token="expired-access",
                token_type="Bearer",
                expires_in=1,
                refresh_token="refresh-sse-1",
            )
        )
        # Backdate stored token timestamp so _stored_token_is_fresh returns False.
        row = storage._read_row()
        assert row is not None
        payload = dict(row.data)
        payload["tokens_obtained_at"] = time.time() - 600
        assert storage._write(payload) is True

        endpoints = DiscoveredOAuthEndpoints(
            oauth_metadata=OAuthMetadata(
                issuer="https://auth.paypal.example",
                authorization_endpoint="https://auth.paypal.example/authorize",
                token_endpoint="https://auth.paypal.example/token",
            ),
        )

        async def fake_discover(
            server_url: str, *, force: bool = False
        ) -> DiscoveredOAuthEndpoints:
            assert server_url == url
            return endpoints

        refreshed_calls: list[str] = []

        async def fake_refresh_locked(
            server_url: str,
            st: McpTokenStorage,
            ep: DiscoveredOAuthEndpoints,
            *,
            lock: Any = None,
            peer_refresh_is_success: bool = False,
        ) -> str:
            refreshed_calls.append(server_url)
            await st.set_tokens(
                OAuthToken(
                    access_token="fresh-sse-token",
                    token_type="Bearer",
                    expires_in=3600,
                    refresh_token="refresh-sse-2",
                )
            )
            return "refreshed"

        monkeypatch.setattr(auth_mod, "discover_oauth_endpoints", fake_discover)
        monkeypatch.setattr(auth_mod, "_refresh_oauth_token_locked", fake_refresh_locked)

        result = await ensure_mcp_oauth_fresh(url, sse_cfg, store=store)
        assert result == endpoints
        assert refreshed_calls == [url]
        updated = await storage.get_tokens()
        assert updated is not None
        assert updated.access_token == "fresh-sse-token"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_real_sse_server_oauth_challenge_and_authenticated_tools_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real loopback HTTP/SSE MCP server proving both 401 challenge capture and Bearer auth."""
    expected_token = "live-sse-oauth-token-xyz"
    session_queues: dict[str, asyncio.Queue[str]] = {}
    seen_auth_headers: list[str | None] = []

    def _authorized(request: Request) -> bool:
        auth_header = request.headers.get("authorization")
        seen_auth_headers.append(auth_header)
        return auth_header == f"Bearer {expected_token}"

    async def handle_sse(request: Request) -> Response:
        if not _authorized(request):
            return Response(
                status_code=401,
                headers={"WWW-Authenticate": 'Bearer realm="mcp-sse-test"'},
                content="Unauthorized",
            )
        sid = "sess-1"
        queue: asyncio.Queue[str] = asyncio.Queue()
        session_queues[sid] = queue

        async def event_stream():
            yield f"event: endpoint\ndata: /messages?session_id={sid}\n\n"
            try:
                while True:
                    payload = await asyncio.wait_for(queue.get(), timeout=5.0)
                    yield f"event: message\ndata: {payload}\n\n"
            except (asyncio.CancelledError, asyncio.TimeoutError):
                return

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    async def handle_messages(request: Request) -> Response:
        if not _authorized(request):
            return Response(status_code=401, content="Unauthorized")
        sid = request.query_params.get("session_id", "sess-1")
        body = await request.json()
        method = body.get("method")
        req_id = body.get("id")
        queue = session_queues.get(sid)
        if queue is not None and req_id is not None:
            if method == "initialize":
                reply = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "sse-test-server", "version": "1.0"},
                    },
                }
                await queue.put(json.dumps(reply))
            elif method == "tools/list":
                reply = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [
                            {
                                "name": "ping_sse",
                                "description": "Ping over OAuth SSE",
                                "inputSchema": {"type": "object", "properties": {}},
                            }
                        ]
                    },
                }
                await queue.put(json.dumps(reply))
        return JSONResponse({"ok": True}, status_code=202)

    app = Starlette(
        routes=[
            Route("/sse", handle_sse, methods=["GET"]),
            Route("/messages", handle_messages, methods=["POST"]),
        ]
    )

    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
    server = uvicorn.Server(config)
    serve_task = asyncio.create_task(server.serve())
    try:
        for _ in range(100):
            if server.started and server.servers:
                break
            await asyncio.sleep(0.02)
        assert server.started and server.servers
        port = server.servers[0].sockets[0].getsockname()[1]
        sse_url = f"http://127.0.0.1:{port}/sse"

        # 1. Without auth: SSE transport must observe 401 via challenge_watcher
        #    and raise McpAuthChallengeError (not an opaque transport failure).
        unauth_cfg = MCPSseServerConfig(url=sse_url)
        manager_unauth = McpManager(tmp_path)
        manager_authed = McpManager(tmp_path)
        try:
            async def _no_discovery(*args: Any, **kwargs: Any) -> None:
                return None

            monkeypatch.setattr(auth_mod, "discover_oauth_endpoints", _no_discovery)
            with pytest.raises(McpAuthChallengeError) as challenge_exc:
                await manager_unauth._connect_server("sse-demo", unauth_cfg)
            assert challenge_exc.value.status_code == 401

            # 2. With OAuth auth provider wired into sse_client: connects cleanly,
            #    passes Bearer token on both GET /sse and POST /messages, and lists tools!
            seen_auth_headers.clear()
            authed_cfg = MCPSseServerConfig(url=sse_url, auth=MCPAuthConfig(type="oauth"))
            monkeypatch.setattr(
                manager_authed,
                "_build_oauth_auth",
                lambda *a, **kw: _BearerAuth(expected_token),
            )
            conn = await manager_authed._connect_server("sse-demo", authed_cfg)
            try:
                assert [t.name for t in conn.tools] == ["ping_sse"]
                assert seen_auth_headers
                assert all(h == f"Bearer {expected_token}" for h in seen_auth_headers)
            finally:
                if conn.stack is not None:
                    await conn.stack.aclose()
        finally:
            await manager_unauth.disconnect_all()
            await manager_authed.disconnect_all()
    finally:
        server.should_exit = True
        await asyncio.wait_for(serve_task, timeout=5.0)
