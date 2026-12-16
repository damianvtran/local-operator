"""The real desktop HTTP -> owner RPC -> encrypted store -> HTTP MCP path."""

import asyncio
import json
import os
import secrets

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from local_operator.mcp import manager as mcp_manager
from local_operator.mcp.config import load_all_mcp_configs
from local_operator.mcp.manager import McpManager
from local_operator.secrets import access
from local_operator.server.app import app
from local_operator.session.runtime.server import RuntimeServer
from local_operator.session.runtime.serving import ServingSessionHandle
from tests.e2e.harness import ScriptedStream, build_session
from tests.e2e.test_desktop_controls import request_id
from tests.e2e.test_desktop_radient import serve

pytestmark = pytest.mark.e2e


def _chain_text(exc: BaseException) -> str:
    """``str()`` of an exception and everything it is chained to.

    ``str()`` and not ``repr()``/``args``, which is what this walk used to
    collect: an ``MCPError`` builds ``__str__`` from ``error.message`` while
    ``args`` holds the same prose, so the repr of a scrubbed one reads clean
    either way — the assertion could not have failed (agent review R-2).
    """
    parts: list[str] = []
    seen: set[int] = set()
    node: BaseException | None = exc
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        parts.append(f"{type(node).__name__}: {node}")
        node = node.__cause__ or node.__context__
    return " | ".join(parts)


@pytest.mark.asyncio
async def test_plugins_shelf_real_http_and_github_key_handoff(
    headless_tui_env, workspace, monkeypatch
):
    root = headless_tui_env
    bearer, key = (secrets.token_hex(32) for _ in range(2))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", bearer)
    monkeypatch.setattr("local_operator.secrets.client.ensure_broker", lambda *a, **kw: False)
    (root / "config.yml").write_text("version: 0.0.0\nvalues: {}\n", encoding="utf-8")
    catalog = "/v1/desktop/plugins"
    install = catalog + "/install"
    async with (
        serve(app) as url,
        httpx.AsyncClient(
            base_url=url, headers={"Authorization": f"Bearer {bearer}"}, timeout=10
        ) as client,
    ):
        capability = await client.get("/v1/capabilities")
        assert capability.json()["result"]["features"]["plugins"] == 1
        response = await client.get(catalog, params={"cwd": str(workspace)})
        assert response.status_code == 200
        # Pin the ordered desktop shelf and the setup action each entry promises.
        assert [
            (row["id"], row["setup_action"]) for row in response.json()["result"]["data"]["items"]
        ] == [
            ("google-workspace", "native_google"),
            ("microsoft-365", "native_microsoft"),
            ("slack", "provider_setup"),
            ("linear", "oauth"),
            ("github", "token"),
            ("gitlab", "oauth"),
            ("posthog", "oauth"),
            ("hubspot", "provider_setup"),
            ("minerva", "oauth"),
            ("pergamon", "oauth"),
            ("notion", "oauth"),
            ("atlassian", "oauth"),
            ("sentry", "oauth"),
            ("stripe", "oauth"),
            ("supabase", "provider_setup"),
            ("vercel", "provider_setup"),
            ("figma", "provider_setup"),
            ("google-developer-knowledge", "provider_setup"),
            ("cloudflare", "oauth"),
            ("datadog", "oauth"),
            ("asana", "provider_setup"),
            ("canva", "oauth"),
            ("dropbox", "oauth"),
            ("box", "provider_setup"),
            ("intercom", "oauth"),
            ("zapier", "oauth"),
            ("salesforce", "provider_setup"),
            ("zoom", "provider_setup"),
            ("airtable", "oauth"),
            ("monday", "oauth"),
            ("clickup", "oauth"),
            ("trello", "oauth"),
            ("granola", "oauth"),
            ("fireflies", "oauth"),
            ("miro", "oauth"),
            ("docusign", "provider_setup"),
            ("paypal", "oauth"),
            ("square", "oauth"),
            ("shopify", "provider_setup"),
            ("plaid", "provider_setup"),
            ("webflow", "oauth"),
            ("netlify", "oauth"),
            ("wix", "oauth"),
            ("grafana-cloud", "oauth"),
            ("pagerduty", "provider_setup"),
            ("snowflake", "provider_setup"),
            ("databricks", "provider_setup"),
            ("amplitude", "oauth"),
        ]
        assert response.headers["cache-control"] == "no-store"
        refused = await client.post(install, json={"id": "minerva"}, headers={"Authorization": ""})
        assert refused.status_code == 401
        refused = await client.post(
            install, json={"id": "minerva"}, headers={"X-Forwarded-For": "127.0.0.1"}
        )
        assert refused.status_code == 403
        refused = await client.post(install, json={"id": "slack"})
        assert (
            refused.status_code == 409
            and refused.json()["detail"]["code"] == "operation_unavailable"
        )
        refused = await client.post(install, json={"id": "github", "token": key})
        assert refused.status_code == 422 and key not in refused.text
        assert not (root / "mcp.json").exists() and not (root / "plugins.json").exists()

        for plugin_id in (
            "linear",
            "github",
            "gitlab",
            "posthog",
            "minerva",
            "pergamon",
            "cloudflare",
            "datadog",
        ):
            response = await client.post(install, json={"id": plugin_id, "cwd": str(workspace)})
            assert response.status_code == 200, response.text
            row = next(
                row for row in response.json()["result"]["data"]["items"] if row["id"] == plugin_id
            )
            assert row["installed"] and row["enabled"] and row["server_name"] == plugin_id
        state = (root / "plugins.json").read_bytes()
        mcp = (root / "mcp.json").read_bytes()
        mcp_servers = json.loads(mcp)["mcpServers"]
        assert set(mcp_servers) == {
            "linear",
            "github",
            "gitlab",
            "posthog",
            "minerva",
            "pergamon",
            "cloudflare",
            "datadog",
        }
        assert mcp_servers["pergamon"] == {
            "type": "http",
            "url": "https://mcp.pergamonhq.com/mcp",
            "auth": {"type": "oauth"},
        }
        assert mcp_servers["cloudflare"] == {
            "type": "http",
            "url": "https://mcp.cloudflare.com/mcp",
            "auth": {"type": "oauth"},
        }
        assert mcp_servers["datadog"] == {
            "type": "http",
            "url": "https://mcp.datadoghq.com/v1/mcp",
            "auth": {"type": "oauth"},
        }
        assert (await client.post(install, json={"id": "github"})).status_code == 200
        assert (root / "plugins.json").read_bytes() == state
        assert (root / "mcp.json").read_bytes() == mcp

        response = await client.post(
            "/v1/desktop/mcp/credentials",
            json={"name": "github", "values": {"GITHUB_MCP_TOKEN": key}},
        )
        assert response.status_code == 200
        data = response.json()["result"]["data"]
        assert data["saved_ids"] == ["GITHUB_MCP_TOKEN"]
        github = next(row for row in data["catalog"]["servers"] if row["name"] == "github")
        assert github["auth"]["secret_refs"] == [{"id": "GITHUB_MCP_TOKEN", "state": "encrypted"}]
        assert key not in response.text
        assert key.encode() not in (root / "mcp.json").read_bytes()
        assert key.encode() not in (root / "plugins.json").read_bytes()


@pytest.mark.asyncio
async def test_encrypted_mcp_http_rpc_restart(headless_tui_env, workspace, monkeypatch):
    root = headless_tui_env
    for key in list(os.environ):
        if key.startswith("CMUX_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", secrets.token_hex(32))
    monkeypatch.setattr("local_operator.secrets.client.ensure_broker", lambda *a, **kw: False)
    (root / "config.yml").write_text("version: 0.0.0\nvalues: {}\n")
    key = secrets.token_hex(32)
    issuer = FastAPI()
    pings = []

    @issuer.api_route("/mcp", methods=["GET", "POST", "DELETE"])
    async def mcp(request: Request):
        if request.headers.get("authorization") != "Bearer " + key:
            # Echo the rejected header in the JSON-RPC ERROR MESSAGE, like a badly
            # behaved third-party server. This shape and not a 401 is what the
            # leak assertions below can actually see: an SDK `MCPError` keeps its
            # text in `error.message`, so it is the message that reaches the
            # exception, its chain and the failure text — a 401 body carrying the
            # same value reached none of them (the SDK replaces a 401 with a
            # generic message), which is why the earlier assertions passed with
            # redaction removed (agent review R-2).
            #
            # The request's own id is echoed because a JSON-RPC response the
            # client cannot MATCH is not read as this request's error: it is
            # dropped and the initialize then times out (`rejected credential`
            # never reaches the exception at all), measured against a live client.
            body = await request.json() if request.method == "POST" else {}
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": body.get("id"),
                    "error": {
                        "code": -32000,
                        "message": "rejected credential "
                        + str(request.headers.get("authorization")),
                    },
                }
            )
        if request.method != "POST":
            return Response(status_code=405)
        body = await request.json()
        if "id" not in body:
            return Response(status_code=202)
        if body["method"] == "initialize":
            result = {
                "protocolVersion": body["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "key-fixture", "version": "1"},
            }
        elif body["method"] == "tools/list":
            result = {
                "tools": [
                    {
                        "name": "ping",
                        "description": "Synthetic ping",
                        "inputSchema": {"type": "object", "properties": {}},
                    }
                ]
            }
        else:
            pings.append(True)
            result = {"content": [{"type": "text", "text": "pong"}]}
        return {"jsonrpc": "2.0", "id": body["id"], "result": result}

    runtime = handle = manager = None
    try:
        async with serve(issuer) as issuer_url, serve(app) as desktop_url:
            (root / "mcp.json").write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "api": {
                                "type": "http",
                                "url": issuer_url + "/mcp",
                                "auth": {"type": "apikey"},
                                "headers": {"Authorization": "Bearer ${HUBSPOT_TOKEN}"},
                            }
                        }
                    }
                )
            )
            async with httpx.AsyncClient(
                base_url=desktop_url,
                headers={"Authorization": "Bearer " + os.environ["LOCAL_OPERATOR_DESKTOP_TOKEN"]},
                timeout=30,
            ) as client:
                created = await client.post(
                    "/v1/desktop/sessions", json={"request_id": request_id(), "cwd": str(workspace)}
                )
                assert created.status_code == 200
                sid = created.json()["result"]["session_id"]
                session = build_session(root / "sessions" / sid, ScriptedStream([]), cwd=workspace)
                manager = McpManager(
                    workspace,
                    secret_base=root,
                    register_secret=session.variables.register_redaction,
                )
                manager._configs, manager._sources = load_all_mcp_configs(workspace)
                session.mcp_manager = manager
                handle = ServingSessionHandle(
                    session, asyncio.get_running_loop(), cwd=str(workspace)
                )
                runtime = RuntimeServer(handle, kind="daemon")
                await runtime.start_in_process()
                (root / "sessions" / sid / ".session.pid").write_text(str(os.getpid()))
                route = f"/v1/desktop/sessions/{sid}/mcp"
                store_route = route + "/credentials"
                listed = await client.get(route)
                assert (
                    listed.json()["result"]["data"]["servers"][0]["secret_refs"][0]["id"]
                    == "HUBSPOT_TOKEN"
                )
                payload = {"name": "api", "values": {"HUBSPOT_TOKEN": key}, "confirmed_replace": []}
                refused = await client.post(
                    store_route, json=payload, headers={"Authorization": ""}
                )
                assert refused.status_code == 401
                refused = await client.post(
                    store_route, json=payload, headers={"Origin": "https://untrusted.invalid"}
                )
                assert refused.status_code == 403
                invalid = await client.post(
                    store_route, json={**payload, "values": {"Authorization": key}}
                )
                assert invalid.json()["result"]["data"]["code"] == "invalid_target"
                for bad in (
                    {**payload, "extra": key},
                    {**payload, "values": {"HUBSPOT_TOKEN": {"bad": key}}},
                    {**payload, "values": {"HUBSPOT_TOKEN": ""}},
                ):
                    response = await client.post(store_route, json=bad)
                    assert response.status_code == 422 and key not in response.text
                invalid = await client.post(store_route, json={**payload, "name": "unknown"})
                assert invalid.json()["result"]["data"]["code"] == "invalid_target"
                saved = await client.post(store_route, json=payload)
                assert saved.status_code == 200 and key not in saved.text
                assert saved.json()["result"]["data"]["code"] == "saved"
                assert access.open_store(root).get("HUBSPOT_TOKEN") == key.encode()
                refused = await client.post(store_route, json=payload)
                assert refused.json()["result"]["data"]["code"] == "replace_confirmation_required"
                connected = await client.post(route, json={"action": "connect", "name": "api"})
                assert connected.status_code == 200 and key not in connected.text
                assert connected.json()["result"]["data"]["servers"][0]["status"] == "connected"
                assert len(manager.get_server_tools("api")) == 1
                assert not session.variables.credential_env()
                # Fresh manager = no in-memory credential cache. Auth survives
                # restart solely through the encrypted persisted reference ID.
                await manager.disconnect_all()
                manager = McpManager(workspace, secret_base=root)
                manager._configs, manager._sources = load_all_mcp_configs(workspace)
                connection = await manager._connect_server("api", manager._configs["api"])
                session = connection.session
                assert session is not None
                result = await session.call_tool("ping", {})
                assert "pong" in str(result) and pings
                # The desktop app's own startup builds a ConfigManager
                # (`server/app.py:113`), which CREATES an empty `credentials.env`.
                # That is pre-existing behaviour unrelated to this path, and it is
                # recorded rather than changed here: what this change must
                # guarantee is that no VALUE of ours lands in the file — the
                # legacy store is read-only for MCP references and a new key is an
                # encrypted-store write.
                legacy = root / "credentials.env"
                if legacy.exists():
                    assert key not in legacy.read_text()
                # A WRONG stored value must fail without echoing itself back. The
                # route's `connect` action answers with a STATUS snapshot
                # (`MCPDesktop.snapshot` carries no failure text), so its response
                # body alone asserts nothing about the text — the three paths that
                # can carry a credential out of the process are asserted where they
                # exist: the raised exception, its chain, and the failure map the
                # desktop projection is built from (agent review R-2).
                wrong = secrets.token_hex(32)
                replaced = await client.post(
                    store_route,
                    json={
                        "name": "api",
                        "values": {"HUBSPOT_TOKEN": wrong},
                        "confirmed_replace": ["HUBSPOT_TOKEN"],
                    },
                )
                assert replaced.json()["result"]["data"]["code"] == "saved"
                failure = await client.post(route, json={"action": "connect", "name": "api"})
                assert failure.status_code == 200
                assert wrong not in failure.text
                # Driven directly on the SESSION's manager: same config, same
                # store, same HTTP transport the route used, so this is the real
                # exception and not a synthetic "not connected" one. The fixture
                # echoes the rejected header in the JSON-RPC error message.
                with pytest.raises(Exception) as caught:
                    await manager._connect_server("api", manager._configs["api"])
                assert wrong not in str(caught.value), "the credential reached the failure text"
                assert wrong not in _chain_text(caught.value), "the credential reached the chain"
                # The startup-failure map, which `session_factory` turns into
                # `McpStartupOutcome.failures` -> the toast, `/mcp` and
                # `frontend_state.mcp_startup` / `McpServerState.error`.
                #
                # `_connect_round` returns at the 250 ms startup gate, and a
                # server still connecting then has its failure recorded LATER by
                # the background continuation (`_finish_pending` ->
                # `_note_startup_failure`). On a loaded CI runner the rejected
                # initialize missed the gate and this map was read empty
                # (`AssertionError: {}`, tui-e2e shard, runs 44283966096 and
                # 44308005046: "failed to connect after the gate" logged ~250 ms
                # after the round began). The product's own reporters await
                # `wait_settled` before reading the outcome (`mcp/desktop.py`,
                # `session.py`), so this reads it the same way.
                #
                # Both arms are asserted, the second deterministically: the round
                # runs once with the real gate (whichever arm the machine lands
                # in) and once with the gate forced to zero, so the continuation
                # arm — the one that flaked — is exercised on every run. A
                # continuation that dropped or leaked the failure stays red.
                real_gate_ms = mcp_manager.STARTUP_GATE_MS
                for gate_ms in (real_gate_ms, 0):
                    monkeypatch.setattr(mcp_manager, "STARTUP_GATE_MS", gate_ms)
                    await manager._connect_round(manager._configs, manager._sources)
                    if gate_ms == 0:
                        # Proves the forced leg really took the continuation arm.
                        assert manager.startup_settling()
                    assert await manager.wait_settled(10), "the round never settled"
                    failures = manager.startup_failures()
                    assert wrong not in str(failures), "the credential reached the failure map"
                    # Not vacuous: the server's own sentence is there, with the
                    # value replaced — so the round recorded THIS failure, in the
                    # echo shape.
                    assert "rejected credential" in failures.get("api", ""), failures
                # Restore the real gate for the legs below (not `undo()`, which
                # would also drop the env and broker patches this test needs).
                monkeypatch.setattr(mcp_manager, "STARTUP_GATE_MS", real_gate_ms)
                try:
                    await asyncio.wait_for(manager.wait_for_connection("api"), 5)
                except Exception:
                    pass
                else:
                    raise AssertionError("a wrong key must not connect")
                # Restore, so the restart leg below proves the healed path.
                restored = await client.post(
                    store_route,
                    json={
                        "name": "api",
                        "values": {"HUBSPOT_TOKEN": key},
                        "confirmed_replace": ["HUBSPOT_TOKEN"],
                    },
                )
                assert restored.json()["result"]["data"]["code"] == "saved"
                # Scan raw persisted artifacts, including SQLite, config and
                # transcripts/receipts. Assertion output never includes a value.
                for path in root.rglob("*"):
                    if path.is_file():
                        assert key.encode() not in path.read_bytes(), str(path.relative_to(root))
    finally:
        if manager is not None:
            await manager.disconnect_all()
        if runtime is not None:
            await runtime.aclose()
        if handle is not None:
            await handle.dispose()
