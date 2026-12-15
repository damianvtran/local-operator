"""Desktop MCP diagnostics across the SDK's transport and refresh boundaries."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from local_operator.mcp import auth
from local_operator.mcp.catalog import live_facts_from_snapshot
from local_operator.mcp.config import (
    MCPHttpServerConfig,
    MCPStdioServerConfig,
    add_server,
)
from local_operator.mcp.connection_failure import (
    CONNECT_OBSERVATION,
    ConnectionFailure,
    ConnectObservation,
    failure_fields,
)
from local_operator.mcp.desktop import MCPControl, MCPDesktop
from local_operator.mcp.manager import (
    McpManager,
    ServerConnection,
    _AuthChallengeWatcher,
    _connection_failure,
)
from local_operator.server.mcp_host import McpHost
from tests.unit.mcp import test_oauth_refresh_durability as rotation
from tests.unit.mcp.rotating_oauth_server import FakeTokenEndpoint
from tests.unit.mcp.test_auth import FakeAuthStore


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(auth, "_UNCONFIRMED_FAILURES", {})


class ManagedFakeStore(FakeAuthStore):
    def close(self) -> None:
        # The manager also accepts stores backed by a database; ours is in memory.
        pass


def desktop(manager: McpManager) -> MCPDesktop:
    return MCPDesktop(SimpleNamespace(mcp_manager=manager), set(), str(manager.cwd))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "code", "expected"),
    [
        (502, "private provider detail", {"kind": "provider", "http_status": 502}),
        (400, "temporarily_unavailable", {"kind": "provider"}),
        (400, "invalid_client", None),
    ],
)
async def test_proactive_refresh_then_refused_reconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int, code: str, expected: object
) -> None:
    # Only metadata discovery is stubbed. A real OAuth POST, SDK request and
    # login refusal are needed to prove a 502 survives the anyio cancellation.
    async with FakeTokenEndpoint(refuse_before_rotation=(status, code)) as ep:
        url = ep.token_endpoint.replace("/token", "/mcp")
        monkeypatch.setattr(rotation, "SERVER_URL", url)
        rotation._stub_discovery(monkeypatch, ep.token_endpoint)
        store = ManagedFakeStore()
        storage = await rotation._seed_expired_grant(store)
        add_server("remote", url=url, oauth=True, scope="project", cwd=tmp_path)
        manager = McpManager(tmp_path, auth_store=store)
        ui = desktop(manager)
        try:
            await manager.discover_and_connect()
            assert await manager.wait_settled(10)
            guidance = ui.snapshot()["servers"][0]["startup_failure"]
            assert guidance
            for action in ("list", "connect"):
                data = await ui.execute(MCPControl(action=action, name="remote"))
                row = data["servers"][0]
                assert row.get("connection_failure") == expected
                assert "private provider detail" not in json.dumps(data)
                assert storage.send_unconfirmed("refresh-0")
                assert len(ep.requests) == 1 and ep.reuse_attempts == 0
            # Another process can see the protective marker but not a reason.
            # It must neither claim an outage nor replay the POST to find out.
            auth._UNCONFIRMED_FAILURES.clear()
            data = await ui.execute(MCPControl(action="connect", name="remote"))
            assert "connection_failure" not in data["servers"][0]
            # The ordinary credential-store hint can take precedence over the
            # refusal's own text. Neither is a source of provider evidence.
            assert data["servers"][0]["startup_failure"] == guidance
            assert storage.send_unconfirmed() and len(ep.requests) == 1
        finally:
            await manager.disconnect_all()


class FailingEndpoint(FakeTokenEndpoint):
    """Reuse the loopback HTTP server, answering the SDK's actual initialize."""

    status = 502

    def _decide(self, form: dict[str, str]) -> tuple[int, dict[str, Any]]:
        return self.status, {"error": "untrusted response body 503"}


@pytest.mark.asyncio
async def test_remote_status_on_session_catalog_and_test(tmp_path: Path) -> None:
    cwd = str(tmp_path)
    host = McpHost()
    manager = McpManager(cwd)
    ui = desktop(manager)
    try:
        ep = FailingEndpoint()
        async with ep:
            add_server("remote", url=ep.token_endpoint, scope="project", cwd=cwd)
            await manager.discover_and_connect()
            assert await manager.wait_settled(10)
            assert ui.snapshot()["servers"][0]["connection_failure"] == {
                "kind": "provider",
                "http_status": 502,
            }
            for status in (503, 429, 408, 404, 401, 403):
                ep.status = status
                result = await ui.execute(MCPControl(action="connect", name="remote"))
                live = live_facts_from_snapshot(result["servers"])
                catalog = await host.catalog(cwd, session_id="synthetic", live=live)
                for row in (result["servers"][0], catalog["servers"][0]):
                    if status in (503, 429, 408):
                        assert row["connection_failure"] == {
                            "kind": "provider",
                            "http_status": status,
                        }
                    else:
                        assert "connection_failure" not in row
            ep.status = 503
            started = await host.execute(MCPControl(action="test", name="remote"), cwd)
            assert started
            await host.ops.running[started["id"]]
            result = await host.catalog(cwd)
            assert result["operations"][0]["status"] == "failed"
            assert result["servers"][0]["status_basis"] == "probe"
            for row in (result["operations"][0], result["servers"][0]):
                assert row["connection_failure"] == {"kind": "provider", "http_status": 503}
                assert "untrusted response body" not in json.dumps(row)
        # Same URL, now with no listener: no inherited HTTP status.
        result = await ui.execute(MCPControl(action="connect", name="remote"))
        assert result["servers"][0]["connection_failure"] == {"kind": "network"}
        result = await ui.execute(MCPControl(action="disconnect", name="remote", confirmed=True))
        assert "connection_failure" not in result["servers"][0]
    finally:
        await host.close()
        await manager.disconnect_all()


@pytest.mark.asyncio
async def test_optional_stream_and_teardown_cannot_erase_tools_list_failure() -> None:
    url = "https://remote.test/mcp"
    watcher = _AuthChallengeWatcher(url)
    observation = ConnectObservation()
    token = CONNECT_OBSERVATION.set(observation)
    try:
        for method, status in (("POST", 502), ("GET", 405), ("DELETE", 200)):
            request = httpx.Request(method, url)
            await watcher.begin(request)
            await watcher.observe(httpx.Response(status, request=request))
        assert _connection_failure(RuntimeError(), observation, url) == ConnectionFailure(
            "provider", 502
        )
        await watcher.begin(httpx.Request("POST", url))
        assert _connection_failure(httpx.ConnectError(""), observation, url) == ConnectionFailure(
            "network"
        )
    finally:
        CONNECT_OBSERVATION.reset(token)


@pytest.mark.asyncio
async def test_deferred_failure_cancel_and_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = McpManager(tmp_path)
    url = "https://remote.test/mcp"
    remote = MCPHttpServerConfig(url=url)
    started, release = asyncio.Event(), asyncio.Event()

    async def fail(*args: Any, **kwargs: Any) -> ServerConnection:
        started.set()
        await release.wait()
        raise httpx.ConnectTimeout("HTTP 502 is not a status")

    monkeypatch.setattr(manager, "_connect_server", fail)
    monkeypatch.setattr("local_operator.mcp.manager.STARTUP_GATE_MS", 0)
    try:
        await manager._connect_round(
            {"remote": remote, "local": MCPStdioServerConfig(command="local")}, {}
        )
        await started.wait()
        release.set()
        assert await manager.wait_settled(10)
        assert manager.connection_failure("remote") == ConnectionFailure("network")
        assert manager.connection_failure("local") is None
        for cancel in (True, False):
            started.clear()
            release.clear()
            pending = asyncio.create_task(manager.reconnect_server("remote"))
            await started.wait()
            if cancel:
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
            else:
                # Another route healed this server while Reconnect was waiting.
                manager._register_connection(ServerConnection(name="remote", config=remote))
                release.set()
                await pending
            assert manager.connection_failure("remote") is None
        # A failed reconnect of a previously live server already has a retry
        # timer when the control snapshot is read. Its failure is still current.
        assert manager.get_connection_status("remote") == "connected"
        await manager.reconnect_server("remote")
        assert manager.get_connection_status("remote") == "connecting"
        assert manager.connection_failure("remote") == ConnectionFailure("network")
        await manager._reconnect("remote", 0, manager._epoch)
        assert manager.connection_failure("remote") == ConnectionFailure("network")
        manager._register_connection(ServerConnection(name="remote", config=remote))
        assert manager.connection_failure("remote") is None
    finally:
        await manager.disconnect_all()


@pytest.mark.parametrize("status", [True, 401, 404, 600, 502.0, "502", {"url": "private"}])
def test_overlay_rebuilds_only_trusted_fields(status: object) -> None:
    failure = {"kind": "provider", "http_status": status, "message": "private"}
    row = {"name": "remote", "status": "disconnected", "connection_failure": failure}
    assert live_facts_from_snapshot([row])["remote"].connection_failure is None
    failure["http_status"] = 502
    assert failure_fields(live_facts_from_snapshot([row])["remote"].connection_failure) == {
        "connection_failure": {"kind": "provider", "http_status": 502}
    }


def test_no_provider_blame_for_auth_local_or_unrelated_errors() -> None:
    url = "https://remote.test/mcp"
    observed = ConnectObservation(refresh=ConnectionFailure("provider", 502))
    for exc in (
        ValueError("HTTP 503"),
        httpx.PoolTimeout("local"),
        auth.McpRefreshContendedError(url, reason_code=auth.REFRESH_REFUSAL_LOCK),
        auth.McpRefreshContendedError(url, reason_code=auth.REFRESH_REFUSAL_UNSENT),
        auth.McpAuthRequiredError(url),
    ):
        assert _connection_failure(exc, observed, url) is None
