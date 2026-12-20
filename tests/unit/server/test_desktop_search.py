"""Sessionless desktop search: authority, grant visibility and key ownership."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI

from local_operator.mcp import auth
from local_operator.providers.registry import provider_secret_value, store_provider_key
from local_operator.server.features import static_feature_flags
from local_operator.server.mcp_host import mcp_host
from local_operator.server.routes import desktop_mcp, desktop_search
from local_operator.web_search import oauth
from tests.unit.web_search.test_oauth import Issuer

pytestmark = pytest.mark.asyncio
URL = "/v1/desktop/search-providers"
MCP = "/v1/desktop/mcp"


@pytest_asyncio.fixture
async def desktop(tmp_path, monkeypatch):
    bearer = "synthetic-desktop"
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", bearer)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    app = FastAPI()
    app.include_router(desktop_search.router)
    app.include_router(desktop_mcp.router)
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {bearer}"},
    ) as client:
        host = mcp_host(app.state)
        try:
            yield client, host
        finally:
            await host.close()


def data(response):
    assert response.status_code == 200, response.status_code
    return response.json()["result"]["data"]


async def test_read_and_removal_are_closed_to_search_keys(desktop, tmp_path, monkeypatch):
    from local_operator.secrets.access import open_store

    client, _ = desktop
    assert static_feature_flags()["search_providers"] == 1
    for method in ("GET", "POST"):
        response = await client.request(method, URL, headers={"Authorization": ""})
        assert response.status_code == 401
    rows = data(await client.get(URL))["providers"]
    assert [row["id"] for row in rows] == [*oauth.OAUTH_ENDPOINTS, "brave", "serpapi"]
    assert all(row["oauth_supported"] == (row["id"] in oauth.OAUTH_ENDPOINTS) for row in rows)
    assert not any(row["oauth_signed_in"] or row["key_stored"] for row in rows)
    assert not (tmp_path / "auth.db").exists()
    store_provider_key("SERP_API_KEY", "private-alias", base=tmp_path)
    store_provider_key("DEEPSEEK_API_KEY", "private-model", base=tmp_path)
    store = open_store(tmp_path)
    store.set("SERP_API_KEY", b"private-agent", session_id="test")
    monkeypatch.setenv("SERPAPI_API_KEY", "private-export")
    before = await client.get(URL)
    assert "private-" not in before.text
    row = data(before)["providers"][-1]
    assert row["key_stored"] and row["key_from_env"] and row["key_name"] == "SERP_API_KEY"
    remove = {"action": "remove_key", "provider": "serpapi", "confirmed": True}
    for invalid in (
        {**remove, "confirmed": 1},
        {**remove, "confirmed": False},
        {**remove, "provider": "deepseek"},
        {**remove, "key_name": "private-other"},
        {"action": "logout", "provider": "tavily"},
        {"action": "login", "provider": "exa", "url": "private-url"},
        {"action": "cancel", "operation_id": "A" * 32},
        {"action": "status", "operation_id": "a" * 32, "provider": "exa"},
    ):
        response = await client.post(URL, json=invalid)
        assert response.status_code == 422 and "private-" not in response.text
    for provider in ("brave", "serpapi"):
        response = await client.post(URL, json={"action": "login", "provider": provider})
        assert response.status_code == 409
    assert provider_secret_value("SERP_API_KEY", base=tmp_path) == "private-alias"
    after = data(await client.post(URL, json=remove))["providers"][-1]
    assert (
        after["key_from_env"] and not after["key_stored"] and after["key_name"] == "SERPAPI_API_KEY"
    )
    assert provider_secret_value("SERP_API_KEY", base=tmp_path) is None
    assert provider_secret_value("DEEPSEEK_API_KEY", base=tmp_path) == "private-model"
    assert "SERP_API_KEY" in {row.name for row in store.list()}
    assert (await client.post(URL, json=remove)).status_code == 409


@pytest.mark.parametrize("provider", list(oauth.OAUTH_ENDPOINTS))
async def test_desktop_login_logout_no_session(
    desktop, tmp_path, monkeypatch, unused_tcp_port, provider
):
    client, host = desktop
    issuer = Issuer(provider)
    issuer.install(monkeypatch, unused_tcp_port, tmp_path)
    for action in ("login", "logout"):
        body = {"provider": provider, "action": action}
        if action == "logout":
            body["confirmed"] = True
        op = data(await client.post(URL, json=body))["operation"]
        assert op["name"] == provider
        await asyncio.gather(*host.ops.tasks)
        result = await client.post(URL, json={"action": "status", "operation_id": op["id"]})
        assert "rotation-" not in result.text and "access-" not in result.text
        document = data(result)
        assert document["operation"]["status"] == "complete", issuer.requests
        assert document["operation"]["credential_removed"] == (action == "logout")
        assert document["operation"]["authorization_url"] is None
        row = next(r for r in document["providers"] if r["id"] == provider)
        assert row["oauth_signed_in"] == (action == "login")
    assert issuer.browsers == 1
    assert not (tmp_path / "mcp.json").exists()


async def test_confirmed_logout_clears_both_tavily_grants_only(desktop, tmp_path):
    client, host = desktop
    store = oauth._store(tmp_path)
    url = oauth.OAUTH_ENDPOINTS["tavily"].url
    grants = [auth.McpTokenStorage(u, store) for u in (url, url.rstrip("/"))]
    other = auth.McpTokenStorage(url + "other", store)
    for storage in [*grants, other]:
        assert storage._write({"tokens": {"access_token": "synthetic"}})
    store_provider_key("TAVILY_API_KEY", "synthetic-key", base=tmp_path)
    body = {"provider": "tavily", "action": "logout"}
    assert (await client.post(URL, json=body)).status_code == 422
    assert all(storage.has_stored_row() for storage in grants)
    assert oauth.signed_in_endpoints(tmp_path)["tavily"].url == url
    op = data(await client.post(URL, json={**body, "confirmed": True}))["operation"]
    await asyncio.gather(*host.ops.tasks)
    result = data(await client.post(URL, json={"action": "status", "operation_id": op["id"]}))
    assert result["operation"]["status"] == "complete"
    assert result["operation"]["credential_removed"]
    assert not any(storage.has_stored_row() for storage in grants)
    assert not oauth.signed_in_endpoints(tmp_path)
    with pytest.raises(RuntimeError, match="search_oauth_required"):
        await oauth.search("tavily", tmp_path, "query", 2)
    assert other.has_stored_row()
    assert provider_secret_value("TAVILY_API_KEY", base=tmp_path) == "synthetic-key"


@pytest.mark.parametrize("refusal", ["callback", "token"])
async def test_refusal_does_not_echo_or_start_ordinary_consent(
    desktop, tmp_path, monkeypatch, unused_tcp_port, capsys, caplog, refusal
):
    client, host = desktop
    issuer = Issuer("exa")
    issuer.install(monkeypatch, unused_tcp_port, tmp_path)
    issuer.refuse = refusal == "callback"
    issuer.refuse_token = refusal == "token"
    data(await client.post(URL, json={"provider": "exa", "action": "login"}))
    await asyncio.gather(*host.ops.tasks)
    result = await client.get(URL)
    streams = capsys.readouterr()
    observed = result.text + streams.out + streams.err + caplog.text
    assert "code_challenge=" not in observed
    assert "private-" not in observed and "Traceback" not in observed
    assert bool(issuer.resources) == issuer.refuse_token
    (op,) = data(result)["operations"]
    assert op["status"] == "failed" and op["authorization_url"] is None
    assert not oauth.signed_in_endpoints(tmp_path)
    assert issuer.browsers == 1


async def test_cancel_while_browser_launches_tears_down_listener(
    desktop, monkeypatch, tmp_path, unused_tcp_port, caplog
):
    from mcp.client.auth import oauth2

    client, host = desktop
    issuer = Issuer("parallel")
    issuer.install(monkeypatch, unused_tcp_port, tmp_path)
    ready = asyncio.Event()

    async def launching(url):
        ready.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(auth, "open_authorization_url_quietly", launching)
    start = {"action": "login", "provider": "parallel"}
    op = data(await client.post(URL, json=start))["operation"]
    await ready.wait()
    # The same SDK logger must still report exceptions from a concurrent
    # non-search task while the login is in progress, not just after it exits.
    oauth2.logger.error("unrelated flow", exc_info=RuntimeError("unrelated diagnostic"))
    assert "unrelated diagnostic" in caplog.text
    final = data(await client.post(URL, json={"action": "cancel", "operation_id": op["id"]}))
    assert final["operation"]["status"] == "cancelled"
    assert not host.ops.running
    assert not oauth.signed_in_endpoints(tmp_path)
    # The next attempt must be able to bind this exact callback port.
    async with await asyncio.start_server(lambda *_: None, "127.0.0.1", unused_tcp_port):
        pass


async def test_cancel_remount_and_cross_catalog_isolation(desktop, monkeypatch):
    client, host = desktop
    opened = asyncio.Event()

    async def pending(*_args, **_kwargs):
        auth.AUTHORIZATION_OBSERVER.get()("https://issuer.example/consent", False)
        opened.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(oauth, "login", pending)
    start = {"action": "login", "provider": "tavily"}
    op = data(await client.post(URL, json=start))["operation"]
    await opened.wait()
    assert (
        data(await client.get(URL))["operations"][0]["authorization_url"]
        == "https://issuer.example/consent"
    )
    assert (await client.post(URL, json=start)).status_code == 409
    assert not data(await client.get(MCP))["operations"]
    cancel = {"action": "cancel", "operation_id": op["id"]}
    assert (await client.post(MCP, json=cancel)).status_code == 409
    final = data(await client.post(URL, json=cancel))["operation"]
    assert final["status"] == "cancelled" and final["authorization_url"] is None
    catalog = host.ops.start("tavily", "test", lambda op: asyncio.Event().wait())
    assert (
        await client.post(URL, json={**cancel, "operation_id": catalog["id"]})
    ).status_code == 409
    assert len(data(await client.get(URL))["operations"]) == 1
