"""``/v1/desktop/mcp`` — MCP management with no session and no model.

The bug this surface exists for: every MCP read and write used to go through
``/v1/desktop/sessions/{id}/mcp``, which needs a conversation, which needs a
configured model. On a fresh install the Settings > Integrations page could not
list anything, and on a configured one, editing a JSON file started a whole
runtime and spawned every server in it.

So the state under test here is the one the old route could not serve at all: an
EMPTY config dir, NO model configured, NO session, and every listed action still
working. The owner-related behaviours are driven through a fake pool shaped like
``DesktopSessions`` (``host(request).session(...)`` → ``bridge.remote``), because
the two claims that matter about the overlay are properties of that seam: a read
must never BIND a runtime, and only an already-warm session in the SAME folder
may overlay live statuses.

The ``test`` action spawns a real child process (the repo's canonical stdio MCP
peer, ``tests/e2e/desktop_mcp_fixture.py``), wrapped so the child records its own
pid: "the operation tore its manager down" is only evidence if the thing that was
spawned is actually gone, and a fake transport cannot show that.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.server.retire import RETIRING_STATE_ATTR
from local_operator.server.routes import desktop_mcp

TOKEN = "desktop-mcp-route-test-token"
#: The repo's one real stdio MCP peer (one tool, ``fixture_echo``), shared with
#: the e2e suite rather than copied: a second fixture server would drift.
FIXTURE_SERVER = Path(__file__).resolve().parents[2] / "e2e" / "desktop_mcp_fixture.py"
#: Writes the child's pid, then ``execv``-s the real server — so the pid the test
#: watches is the server's own, and stdout/stdin stay the MCP pipes.
PID_WRAPPER = (
    "import os,sys;open(sys.argv[2],'w').write(str(os.getpid()));"
    "os.execv(sys.executable,[sys.executable,sys.argv[1]])"
)

pytestmark = pytest.mark.asyncio


class FakeRemote:
    """A viewer facade with the facts ``_live_overlay`` reads and nothing else."""

    def __init__(self, cwd: str, *, cold: bool = False, rows: list[dict[str, Any]] | None = None):
        self.frontend_state = SimpleNamespace(cwd=cwd)
        self._cold = cold
        self._rows = rows if rows is not None else []
        self.binds = 0
        self.slashes: list[tuple[str, str]] = []

    @property
    def is_cold(self) -> bool:
        return self._cold

    async def bind_runtime(self) -> None:
        self.binds += 1

    async def route_shared_slash(self, command: str, args: str) -> dict[str, Any]:
        self.slashes.append((command, args))
        return {"kind": "block", "data": {"servers": self._rows, "operations": []}}


class FakePool:
    """``DesktopSessions``-shaped: the route's only door to a session."""

    def __init__(self, remotes: dict[str, FakeRemote]) -> None:
        self.remotes = remotes

    @contextlib.asynccontextmanager
    async def session(self, session_id: str, *, read: bool = False):
        del read
        remote = self.remotes.get(session_id)
        if remote is None:
            raise KeyError("Unknown session")
        yield SimpleNamespace(remote=remote)


@pytest_asyncio.fixture
async def app_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A daemon with an EMPTY config dir, no model, and a fake session pool.

    ``HOME`` and the config dir both move, because a "fresh install" is a claim
    about both: the loader reads the user-scope MCP files under ``HOME``, and the
    global ``mcp.json`` and the secret store live under the config dir.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    # The real install's shape: ``~/.local-operator``. That is what makes the
    # DEFAULT folder the colliding one, which is the scope bug this route has to
    # answer for; a config dir somewhere else would quietly test the easy case.
    config = home / ".local-operator"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    app = FastAPI()
    app.include_router(desktop_mcp.router)
    app.state.config_manager = SimpleNamespace(config_dir=config)
    app.state.desktop_sessions = FakePool({})
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {TOKEN}"},
    ) as client:
        yield SimpleNamespace(client=client, app=app, home=home, config=config, tmp=tmp_path)


def _data(response) -> dict[str, Any]:
    body = response.json()
    assert "result" in body, body
    return body["result"]["data"]


def _row(document: dict[str, Any], name: str) -> dict[str, Any]:
    for row in document["servers"]:
        if row["name"] == name:
            return row
    raise AssertionError(f"no row for {name}: {[r['name'] for r in document['servers']]}")


def _add_body(
    folder: str, *, name: str = "echoer", scope: str = "global", **extra: Any
) -> dict[str, Any]:
    body = {
        "action": "add",
        "name": name,
        "scope": scope,
        "command": sys.executable,
        "args": ["-c", "import sys; sys.stdin.read()"],
        "cwd": folder,
    }
    body.update(extra)
    return body


# ---------------------------------------------------------------------------
# the Plugins shelf (same owner and sessionless operation host)
# ---------------------------------------------------------------------------


PLUGINS = "/v1/desktop/plugins"
INSTALL_PLUGIN = PLUGINS + "/install"


def _plugin(response, plugin_id: str) -> dict[str, Any]:
    assert response.status_code == 200, response.text
    return next(row for row in _data(response)["items"] if row["id"] == plugin_id)


async def test_plugins_shelf_is_fixed_read_only_metadata(app_env) -> None:
    response = await app_env.client.get(PLUGINS)
    assert response.status_code == 200, response.text
    items = _data(response)["items"]
    assert [(row["id"], row["setup_action"], row["category"]) for row in items] == [
        ("google-workspace", "native_google", "productivity"),
        ("microsoft-365", "native_microsoft", "productivity"),
        ("slack", "provider_setup", "communication"),
        ("linear", "oauth", "productivity"),
        ("github", "token", "developer"),
        ("gitlab", "oauth", "developer"),
        ("posthog", "oauth", "data_analytics"),
        ("hubspot", "provider_setup", "crm_commerce"),
        ("minerva", "oauth", "research_legal"),
        ("pergamon", "oauth", "data_analytics"),
        ("notion", "oauth", "productivity"),
        ("atlassian", "oauth", "productivity"),
        ("sentry", "oauth", "developer"),
        ("stripe", "oauth", "crm_commerce"),
        ("supabase", "provider_setup", "developer"),
        ("vercel", "provider_setup", "cloud_hosting"),
        ("figma", "provider_setup", "design_media"),
        ("google-developer-knowledge", "provider_setup", "developer"),
        ("cloudflare", "oauth", "cloud_hosting"),
        ("datadog", "oauth", "developer"),
        ("asana", "provider_setup", "productivity"),
        ("canva", "oauth", "design_media"),
        ("dropbox", "oauth", "productivity"),
        ("box", "provider_setup", "productivity"),
        ("intercom", "oauth", "communication"),
        ("zapier", "oauth", "automation"),
        ("salesforce", "provider_setup", "crm_commerce"),
        ("zoom", "provider_setup", "communication"),
        ("airtable", "oauth", "productivity"),
        ("monday", "oauth", "productivity"),
        ("clickup", "oauth", "productivity"),
        ("trello", "oauth", "productivity"),
        ("granola", "oauth", "productivity"),
        ("fireflies", "oauth", "productivity"),
        ("miro", "oauth", "design_media"),
        ("docusign", "provider_setup", "productivity"),
        ("paypal", "oauth", "crm_commerce"),
        ("square", "oauth", "crm_commerce"),
        ("shopify", "provider_setup", "crm_commerce"),
        ("plaid", "provider_setup", "crm_commerce"),
        ("webflow", "oauth", "cloud_hosting"),
        ("netlify", "oauth", "cloud_hosting"),
        ("wix", "oauth", "cloud_hosting"),
        ("grafana-cloud", "oauth", "developer"),
        ("pagerduty", "provider_setup", "developer"),
        ("snowflake", "provider_setup", "data_analytics"),
        ("databricks", "provider_setup", "data_analytics"),
        ("amplitude", "oauth", "data_analytics"),
    ]
    for row in items:
        assert set(row) == {
            "id",
            "name",
            "kind",
            "description",
            "category",
            "installed",
            "enabled",
            "server_name",
            "setup_action",
            "docs_url",
        }
        assert row["kind"] == ("builtin" if row["setup_action"].startswith("native_") else "mcp")
        assert row["description"] and row["description"] == row["description"].strip()
        assert len(row["description"]) <= 90 and row["description"].endswith(".")
        assert "\n" not in row["description"] and "\r" not in row["description"]
        assert not row["installed"] and not row["enabled"]
        assert row["server_name"] is None
        if row["kind"] == "mcp":
            assert row["docs_url"].startswith("https://")
    assert _plugin(response, "minerva")["description"] == (
        "Compliance operating system for AML and fraud risk detection and prevention."
    )
    pergamon_row = _plugin(response, "pergamon")
    assert pergamon_row["setup_action"] == "oauth"
    assert pergamon_row["docs_url"] == "https://docs.pergamonhq.com/mcp"
    assert pergamon_row["description"] == (
        "Query Pergamon datasets, releases, webhooks, applications, and API keys via MCP."
    )
    assert _data(await app_env.client.get(PLUGINS, params={"cwd": "~"})) == _data(response)
    assert not app_env.config.exists()
    assert (await app_env.client.get(PLUGINS, headers={"Authorization": ""})).status_code == 401


async def test_plugin_installs_are_global_idempotent_and_share_mcp_controls(app_env) -> None:
    project = app_env.tmp / "project"
    project.mkdir()
    body = {"id": "linear", "cwd": str(project)}
    first = await app_env.client.post(INSTALL_PLUGIN, json=body)
    assert first.status_code == 200
    assert not (app_env.config / "auth.db").exists()  # ordinary MCP list may open this DB
    responses = await asyncio.gather(
        app_env.client.post(INSTALL_PLUGIN, json=body),
        app_env.client.post(INSTALL_PLUGIN, json=body),
        app_env.client.post(INSTALL_PLUGIN, json={"id": "minerva"}),
        app_env.client.post("/v1/desktop/mcp", json=_add_body(str(project))),
    )
    assert [response.status_code for response in responses] == [200] * 4
    row = _plugin(responses[0], "linear")
    assert row == _plugin(responses[1], "linear")
    assert (row["installed"], row["enabled"], row["server_name"]) == (True, True, "linear")
    assert not (project / ".local-operator").exists()
    mcp_path = app_env.config / "mcp.json"
    state_path = app_env.config / "plugins.json"
    before = (mcp_path.read_bytes(), state_path.read_bytes())
    assert set(json.loads(before[0])["mcpServers"]) == {"linear", "minerva", "echoer"}
    assert set(json.loads(before[1])["mcp_provenance"]) == {"linear", "minerva"}
    assert _plugin(await app_env.client.post(INSTALL_PLUGIN, json=body), "linear") == row
    assert (mcp_path.read_bytes(), state_path.read_bytes()) == before


@pytest.mark.parametrize(
    "plugin_id, url",
    [
        ("pergamon", "https://mcp.pergamonhq.com/mcp"),
        ("notion", "https://mcp.notion.com/mcp"),
        ("atlassian", "https://mcp.atlassian.com/v2/mcp"),
        ("sentry", "https://mcp.sentry.dev/mcp"),
        ("stripe", "https://mcp.stripe.com"),
        ("cloudflare", "https://mcp.cloudflare.com/mcp"),
        ("datadog", "https://mcp.datadoghq.com/v1/mcp"),
        ("canva", "https://mcp.canva.com/mcp"),
        ("dropbox", "https://mcp.dropbox.com/mcp"),
        ("intercom", "https://mcp.intercom.com/mcp"),
        ("zapier", "https://mcp.zapier.com/api/v1/connect"),
        ("airtable", "https://mcp.airtable.com/mcp"),
        ("monday", "https://mcp.monday.com/mcp"),
        ("clickup", "https://mcp.clickup.com/mcp"),
        ("trello", "https://mcp.trello.com/v1"),
        ("granola", "https://mcp.granola.ai/mcp"),
        ("fireflies", "https://api.fireflies.ai/mcp"),
        ("miro", "https://mcp.miro.com/"),
        ("paypal", "https://mcp.paypal.com/mcp"),
        ("square", "https://mcp.squareup.com/mcp"),
        ("webflow", "https://mcp.webflow.com/mcp"),
        ("netlify", "https://mcp.netlify.com/mcp"),
        ("wix", "https://mcp.wix.com/mcp"),
        ("grafana-cloud", "https://mcp.grafana.com/mcp"),
        ("amplitude", "https://mcp.amplitude.com/mcp"),
    ],
)
async def test_shelf_installs_only_the_packaged_oauth_endpoint(app_env, plugin_id, url) -> None:
    # Even on a listed ID, the caller may not supply a transport or URL.
    rejected = await app_env.client.post(
        INSTALL_PLUGIN, json={"id": plugin_id, "url": "https://elsewhere.invalid/mcp"}
    )
    assert rejected.status_code == 422
    assert not app_env.config.exists()

    before = _plugin(await app_env.client.get(PLUGINS), plugin_id)
    installed = await app_env.client.post(INSTALL_PLUGIN, json={"id": plugin_id})
    assert _plugin(installed, plugin_id) == dict(
        before, installed=True, enabled=True, server_name=plugin_id
    )
    assert _data(installed) == _data(await app_env.client.get(PLUGINS))
    assert json.loads((app_env.config / "mcp.json").read_bytes())["mcpServers"] == {
        plugin_id: {"type": "http", "url": url, "auth": {"type": "oauth"}}
    }
    assert not (app_env.config / "auth.db").exists()


@pytest.mark.parametrize("legacy_grant", [False, True])
async def test_github_installs_reference_only_and_uses_existing_key_write(
    app_env, legacy_grant: bool
) -> None:
    from mcp.shared.auth import OAuthToken

    from local_operator.mcp.auth import McpTokenStorage, server_has_stored_grant
    from local_operator.mcp.config import load_all_mcp_configs
    from local_operator.mcp.secret_refs import resolve_config_secrets
    from local_operator.providers.auth_store import AuthStore

    url = "https://api.githubcopilot.com/mcp/"
    auth_path = app_env.config / "auth.db"
    grant_bytes = None
    if legacy_grant:
        store = AuthStore(auth_path)
        try:
            await McpTokenStorage(url, store).set_tokens(
                OAuthToken(access_token="synthetic-legacy-grant", token_type="Bearer")
            )
        finally:
            store.close()
        assert server_has_stored_grant(url)
        grant_bytes = auth_path.read_bytes()

    key = "synthetic-shelf-key"
    install = await app_env.client.post(INSTALL_PLUGIN, json={"id": "github"})
    assert _plugin(install, "github")["server_name"] == "github"
    assert "GITHUB_MCP_TOKEN" not in install.text
    mcp_path = app_env.config / "mcp.json"
    assert json.loads(mcp_path.read_bytes())["mcpServers"]["github"] == {
        "type": "http",
        "url": "https://api.githubcopilot.com/mcp/",
        "headers": {"Authorization": "Bearer ${GITHUB_MCP_TOKEN}"},
        "auth": {"type": "apikey"},
    }
    mcp = _row(_data(await app_env.client.get("/v1/desktop/mcp")), "github")
    assert mcp["auth"] == {
        "kind": "api_key",
        "signed_in": False,
        "secret_refs": [{"id": "GITHUB_MCP_TOKEN", "state": "missing"}],
    }
    assert mcp["status"] == "needs_sign_in"
    assert mcp["actions"] == ["test", "set_key", "remove"]
    refused = await app_env.client.post(
        "/v1/desktop/mcp", json={"action": "login", "name": "github"}
    )
    assert refused.status_code == 409 and refused.json()["detail"]["code"] == "oauth_unsupported"
    saved = await app_env.client.post(
        "/v1/desktop/mcp/credentials", json={"name": "github", "values": {"GITHUB_MCP_TOKEN": key}}
    )
    assert saved.status_code == 200, saved.text
    assert _row(_data(saved)["catalog"], "github")["auth"] == {
        "kind": "api_key",
        "signed_in": True,
        "secret_refs": [{"id": "GITHUB_MCP_TOKEN", "state": "encrypted"}],
    }
    cfg = load_all_mcp_configs(app_env.home)[0]["github"]
    resolved = resolve_config_secrets("github", cfg, base=app_env.config)
    assert getattr(resolved, "headers", {}) == {"Authorization": f"Bearer {key}"}
    assert key not in saved.text
    assert key.encode() not in mcp_path.read_bytes()
    assert key.encode() not in (app_env.config / "plugins.json").read_bytes()
    if grant_bytes is not None:
        assert auth_path.read_bytes() == grant_bytes
        assert server_has_stored_grant(url)


@pytest.mark.parametrize("with_existing_mcp", [False, True])
async def test_plugin_install_compensates_a_refused_provenance_write(
    app_env, monkeypatch: pytest.MonkeyPatch, with_existing_mcp: bool
) -> None:
    app_env.config.mkdir()
    state_path = app_env.config / "plugins.json"
    original_state = b'{"schema_version":1,"builtins":{"google-workspace":{"enabled":false}}}\n'
    state_path.write_bytes(original_state)
    mcp_path = app_env.config / "mcp.json"
    original_mcp = b'{ "mcpServers": {"sentinel": {"command":"echo"}}, "disabledServers": [] }\n'
    if with_existing_mcp:
        mcp_path.write_bytes(original_mcp)
    replace = os.replace
    writes = []

    def refuse_state(src, dst) -> None:
        if dst == mcp_path or dst == state_path:
            writes.append(dst)
        if dst == state_path:
            raise PermissionError("synthetic provenance rename refusal")
        replace(src, dst)

    with monkeypatch.context() as fault:
        fault.setattr(os, "replace", refuse_state)
        response = await app_env.client.post(INSTALL_PLUGIN, json={"id": "minerva"})
    assert response.status_code == 409 and response.json()["detail"]["code"] == "write_failed"
    assert writes == [mcp_path, state_path] + ([mcp_path] if with_existing_mcp else [])
    if with_existing_mcp:
        assert mcp_path.read_bytes() == original_mcp
    else:
        assert not mcp_path.exists()
    assert state_path.read_bytes() == original_state
    assert not _plugin(await app_env.client.get(PLUGINS), "minerva")["installed"]
    mcp = _data(await app_env.client.get("/v1/desktop/mcp"))
    assert {row["name"] for row in mcp["servers"]} == ({"sentinel"} if with_existing_mcp else set())
    assert _plugin(await app_env.client.post(INSTALL_PLUGIN, json={"id": "minerva"}), "minerva")[
        "installed"
    ]
    assert not json.loads(state_path.read_bytes())["builtins"]["google-workspace"]["enabled"]


@pytest.mark.parametrize("external_edit", [False, True])
async def test_plugin_install_does_not_hide_failed_compensation(
    app_env, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, external_edit: bool
) -> None:
    app_env.config.mkdir()
    state_path = app_env.config / "plugins.json"
    state_path.write_bytes(b"{}\n")
    mcp_path = app_env.config / "mcp.json"
    mcp_path.write_bytes(b"{}\n")
    manual = b'{"mcpServers":{"manual":{"command":"echo"}}}\n'
    replace = os.replace
    mcp_writes = 0

    def refuse_compensation(src, dst) -> None:
        nonlocal mcp_writes
        if dst == state_path:
            if external_edit:
                mcp_path.write_bytes(manual)  # An editor that does not honor the profile lock.
            raise PermissionError("synthetic provenance refusal")
        if dst == mcp_path:
            mcp_writes += 1
            if mcp_writes == 2:
                raise PermissionError("synthetic rollback refusal")
        replace(src, dst)

    with monkeypatch.context() as fault:
        fault.setattr(os, "replace", refuse_compensation)
        response = await app_env.client.post(INSTALL_PLUGIN, json={"id": "minerva"})
    assert response.status_code == 409 and response.json()["detail"]["code"] == "write_failed"
    assert str(mcp_path) not in response.text
    assert "MCP config rollback failed" in caplog.text
    assert state_path.read_bytes() == b"{}\n"
    if external_edit:
        assert mcp_writes == 1
        assert mcp_path.read_bytes() == manual
    else:
        assert mcp_writes == 2
        assert "minerva" in json.loads(mcp_path.read_bytes())["mcpServers"]


async def test_datadog_shelf_recognizes_official_regional_urls_and_rejects_untrusted(
    app_env,
) -> None:
    from local_operator.plugins.store import PluginStore

    installed = await app_env.client.post(INSTALL_PLUGIN, json={"id": "datadog"})
    row = _plugin(installed, "datadog")
    assert (row["installed"], row["enabled"], row["server_name"]) == (True, True, "datadog")

    mcp_path = app_env.config / "mcp.json"
    mcp_doc = json.loads(mcp_path.read_bytes())
    assert mcp_doc["mcpServers"]["datadog"] == {
        "type": "http",
        "url": "https://mcp.datadoghq.com/v1/mcp",
        "auth": {"type": "oauth"},
    }

    # Editing mcp.json to any official Datadog regional host keeps installed
    # recognition intact, and re-installing stays an idempotent no-op.
    for host in (
        "mcp.datadoghq.eu",
        "mcp.us3.datadoghq.com",
        "mcp.us5.datadoghq.com",
        "mcp.ap1.datadoghq.com",
        "mcp.ddog-gov.com",
    ):
        regional_url = f"https://{host}/v1/mcp"
        mcp_doc["mcpServers"]["datadog"]["url"] = regional_url
        mcp_path.write_text(json.dumps(mcp_doc), encoding="utf-8")
        before = mcp_path.read_bytes()
        row = _plugin(await app_env.client.get(PLUGINS), "datadog")
        assert (row["installed"], row["enabled"], row["server_name"]) == (True, True, "datadog")
        reinstalled = await app_env.client.post(INSTALL_PLUGIN, json={"id": "datadog"})
        assert _plugin(reinstalled, "datadog") == row
        assert mcp_path.read_bytes() == before

    # Arbitrary/untrusted hosts or wrong paths must never match as installed.
    for bad_url in (
        "https://evil.example/v1/mcp",
        "https://mcp.datadoghq.com.evil.example/v1/mcp",
        "https://mcp.datadoghq.eu/v2/mcp",
        ["not-a-string"],
    ):
        mcp_doc["mcpServers"]["datadog"]["url"] = bad_url
        mcp_path.write_text(json.dumps(mcp_doc), encoding="utf-8")
        before = mcp_path.read_bytes()
        row = _plugin(await app_env.client.get(PLUGINS), "datadog")
        assert (row["installed"], row["enabled"], row["server_name"]) == (False, False, None)
        refused = await app_env.client.post(INSTALL_PLUGIN, json={"id": "datadog"})
        assert refused.status_code == 409 and refused.json()["detail"]["code"] == "exists"
        assert mcp_path.read_bytes() == before

    # A store install targeting a non-default Datadog region is also recognized.
    store = PluginStore(app_env.config)
    store.uninstall_plugin("datadog", cwd=app_env.home)
    store.install_catalog_plugin(
        "datadog", config_values={"DATADOG_MCP_HOST": "mcp.datadoghq.eu"}, cwd=app_env.home
    )
    row = _plugin(await app_env.client.get(PLUGINS), "datadog")
    assert (row["installed"], row["enabled"], row["server_name"]) == (True, True, "datadog")


async def test_shelf_does_not_adopt_legacy_paypal_sse_install(app_env) -> None:
    from local_operator.plugins.store import PluginStore

    store = PluginStore(app_env.config)
    store.install_catalog_plugin("paypal", cwd=app_env.home)
    paths = (app_env.config / "mcp.json", store.state_path)
    before = [path.read_bytes() for path in paths]
    row = _plugin(await app_env.client.get(PLUGINS), "paypal")
    assert (row["installed"], row["enabled"], row["server_name"]) == (False, False, None)
    refused = await app_env.client.post(INSTALL_PLUGIN, json={"id": "paypal"})
    assert refused.status_code == 409 and refused.json()["detail"]["code"] == "exists"
    assert [path.read_bytes() for path in paths] == before


@pytest.mark.parametrize(
    "plugin_id",
    [
        "google-workspace",
        "microsoft-365",
        "slack",
        "hubspot",
        "asana",
        "box",
        "salesforce",
        "zoom",
        "docusign",
        "shopify",
        "plaid",
        "pagerduty",
        "snowflake",
        "databricks",
    ],
)
async def test_plugins_reject_install_for_native_and_provider_setup(app_env, plugin_id) -> None:
    response = await app_env.client.post(INSTALL_PLUGIN, json={"id": plugin_id})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "operation_unavailable"
    assert not app_env.config.exists()


@pytest.mark.parametrize(
    "plugin_id",
    [
        "supabase",
        "vercel",
        "figma",
        "google-developer-knowledge",
        "asana",
        "box",
        "zoom",
        "shopify",
    ],
)
async def test_docs_only_plugin_does_not_adopt_a_legacy_install(app_env, plugin_id) -> None:
    from local_operator.plugins.store import PluginStore

    row = _plugin(await app_env.client.get(PLUGINS), plugin_id)
    assert row["setup_action"] == "provider_setup" and row["docs_url"]
    assert (row["installed"], row["enabled"], row["server_name"]) == (False, False, None)
    response = await app_env.client.post(INSTALL_PLUGIN, json={"id": plugin_id})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "operation_unavailable"
    assert not app_env.config.exists()

    # A real legacy catalogue install has not just the name but also matching
    # provenance. It still belongs in Integrations, not this docs-only entry.
    store = PluginStore(app_env.config)
    store.install_catalog_plugin(plugin_id, cwd=app_env.home)
    paths = (app_env.config / "mcp.json", store.state_path)
    before = [path.read_bytes() for path in paths]
    assert _plugin(await app_env.client.get(PLUGINS), plugin_id) == row
    response = await app_env.client.post(INSTALL_PLUGIN, json={"id": plugin_id})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "operation_unavailable"
    assert [path.read_bytes() for path in paths] == before


@pytest.mark.parametrize("location", [".mcp.json", ".local-operator/mcp.json", "home-import"])
async def test_plugin_install_refuses_same_name_even_if_suppressed(app_env, location) -> None:
    project = app_env.tmp / "project"
    project.mkdir()
    path = app_env.home / ".claude.json" if location == "home-import" else project / location
    path.parent.mkdir(parents=True, exist_ok=True)
    original = b'{"mcpServers":{"linear":{"url":"https://elsewhere.invalid/mcp","enabled":false}}}'
    path.write_bytes(original)
    body = {"id": "linear", "cwd": str(project)}
    response = await app_env.client.post(INSTALL_PLUGIN, json=body)
    assert response.status_code == 409, response.text
    assert response.json() == {
        "detail": {"code": "exists", "message": "An MCP server with that name already exists."}
    }
    assert path.read_bytes() == original
    assert not (app_env.config / "mcp.json").exists()
    assert not (app_env.config / "plugins.json").exists()


async def test_shelf_does_not_migrate_a_legacy_atlassian_endpoint(app_env) -> None:
    from local_operator.plugins.catalog import get_curated_plugin
    from local_operator.plugins.store import PluginStore

    current = get_curated_plugin("atlassian")
    assert current is not None and current.mcp is not None
    old_spec = current.mcp.model_copy(update={"url": "https://mcp.atlassian.com/v1/mcp/authv2"})
    old = current.model_copy(update={"mcp": old_spec})
    store = PluginStore(app_env.config)
    store.install_catalog_plugin("atlassian", manifest=old, cwd=app_env.home)
    paths = (app_env.config / "mcp.json", store.state_path)
    before = [path.read_bytes() for path in paths]
    row = _plugin(await app_env.client.get(PLUGINS), "atlassian")
    assert (row["installed"], row["enabled"], row["server_name"]) == (False, False, None)
    response = await app_env.client.post(INSTALL_PLUGIN, json={"id": "atlassian"})
    assert response.status_code == 409 and response.json()["detail"]["code"] == "exists"
    assert [path.read_bytes() for path in paths] == before


@pytest.mark.parametrize("disabled", [False, True])
async def test_shelf_does_not_route_an_installed_name_to_a_project_shadow(
    app_env, disabled: bool
) -> None:
    from local_operator.mcp.config import set_server_enabled

    project = app_env.tmp / "project"
    project.mkdir()
    response = await app_env.client.post(INSTALL_PLUGIN, json={"id": "linear"})
    assert _plugin(response, "linear")["enabled"]
    set_server_enabled("linear", False, cwd=app_env.home)
    row = _plugin(await app_env.client.post(INSTALL_PLUGIN, json={"id": "linear"}), "linear")
    assert (row["installed"], row["enabled"], row["server_name"]) == (True, False, None)
    set_server_enabled("linear", True, cwd=app_env.home)
    shadow = project / ".mcp.json"
    shadow.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "linear": {"url": "https://elsewhere.invalid/mcp", "enabled": not disabled}
                }
            }
        ),
        encoding="utf-8",
    )
    paths = (shadow, app_env.config / "mcp.json", app_env.config / "plugins.json")
    before = [path.read_bytes() for path in paths]
    row = _plugin(await app_env.client.get(PLUGINS, params={"cwd": str(project)}), "linear")
    assert (row["installed"], row["enabled"], row["server_name"]) == (True, False, None)
    response = await app_env.client.post(INSTALL_PLUGIN, json={"id": "linear", "cwd": str(project)})
    assert response.status_code == 409 and response.json()["detail"]["code"] == "exists"
    assert _plugin(await app_env.client.get(PLUGINS), "linear")["server_name"] == "linear"
    assert [path.read_bytes() for path in paths] == before


@pytest.mark.parametrize("equivalent", [False, True])
async def test_shelf_does_not_shadow_its_global_file_by_an_alias(app_env, equivalent: bool) -> None:
    response = await app_env.client.post(INSTALL_PLUGIN, json={"id": "linear"})
    assert _plugin(response, "linear")["enabled"]
    mcp_path = app_env.config / "mcp.json"
    state_path = app_env.config / "plugins.json"
    before = (mcp_path.read_bytes(), state_path.read_bytes())
    project = app_env.tmp / "project"
    alias = project / ".local-operator" / "mcp.json"
    alias.parent.mkdir(parents=True)
    foreign = app_env.tmp / "separate.json"
    foreign.write_bytes(before[0])  # Same contents are not the same file or ownership.
    target = mcp_path if equivalent else foreign
    alias.symlink_to(target)
    row = _plugin(await app_env.client.get(PLUGINS, params={"cwd": str(project)}), "linear")
    assert (row["installed"], row["enabled"], row["server_name"]) == (
        True,
        equivalent,
        "linear" if equivalent else None,
    )
    repeated = await app_env.client.post(INSTALL_PLUGIN, json={"id": "linear", "cwd": str(project)})
    if equivalent:
        assert _plugin(repeated, "linear") == row
    else:
        assert repeated.status_code == 409 and repeated.json()["detail"]["code"] == "exists"
    assert alias.is_symlink() and alias.resolve() == target.resolve()
    assert (mcp_path.read_bytes(), state_path.read_bytes()) == before
    assert foreign.read_bytes() == before[0]


async def test_plugin_install_requires_authorized_local_transport(app_env) -> None:
    body = {"id": "posthog"}
    assert (
        await app_env.client.post(INSTALL_PLUGIN, json=body, headers={"Authorization": ""})
    ).status_code == 401
    for advertised in ({"X-Forwarded-For": "127.0.0.1"}, {"Forwarded": "for=127.0.0.1"}):
        assert (
            await app_env.client.post(INSTALL_PLUGIN, json=body, headers=advertised)
        ).status_code == 403
    async with AsyncClient(
        transport=ASGITransport(app=app_env.app, client=("192.0.2.1", 1024)),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {TOKEN}"},
    ) as remote:
        assert (await remote.post(INSTALL_PLUGIN, json=body)).status_code == 403
    assert not app_env.config.exists()


async def test_plugin_install_refuses_bad_input_and_retirement(app_env) -> None:
    invalid_folder = await app_env.client.post(
        INSTALL_PLUGIN, json={"id": "linear", "cwd": "relative"}
    )
    assert invalid_folder.status_code == 422
    assert invalid_folder.json()["detail"]["code"] == "invalid_cwd"
    # A packaged but unlisted manifest and a caller-invented ID are equally refused.
    for plugin_id in ("pandadoc", "untrusted-server"):
        unlisted = await app_env.client.post(INSTALL_PLUGIN, json={"id": plugin_id})
        assert unlisted.status_code == 404 and unlisted.json()["detail"]["code"] == "unknown_plugin"
    unsupported_field = await app_env.client.post(
        INSTALL_PLUGIN, json={"id": "linear", "scope": "project"}
    )
    assert unsupported_field.status_code == 422
    setattr(app_env.app.state, RETIRING_STATE_ATTR, True)
    refuses = await app_env.client.post(INSTALL_PLUGIN, json={"id": "linear"})
    assert refuses.status_code == 503 and refuses.json()["detail"]["code"] == "daemon-retiring"
    assert not app_env.config.exists()


# ---------------------------------------------------------------------------
# the fresh install
# ---------------------------------------------------------------------------


async def test_a_fresh_install_lists_nothing_and_needs_no_session(app_env) -> None:
    """No model configured, no conversation, and the page still answers."""
    response = await app_env.client.get("/v1/desktop/mcp")

    assert response.status_code == 200
    document = _data(response)
    assert document["cwd"] == str(Path.home())
    assert document["servers"] == []
    assert document["operations"] == []
    assert document["status_source"] == "config"
    assert document["session_id"] is None
    assert document["global_path"] == str(app_env.config / "mcp.json")
    # The default folder IS the config dir's parent here, so its "project" file
    # would be the global one — the scope the UI must not offer.
    assert document["project_scope_available"] is False
    assert document["project_path"] is None


async def test_the_catalog_publishes_the_mcp_verb_table(app_env) -> None:
    """The ``/mcp`` verb vocabulary, with and without a session.

    ``verbs`` is the composer's argument list: the verb rows, and the
    ``offers`` class each server slot filters by. It is a property of the
    DOCUMENT rather than of a session or an overlay, so both answers carry it
    identically — and the sessionless read is the one a draft pane (no
    conversation, no model) has to build its rows from.
    """
    from local_operator.mcp.catalog import MCP_VERB_ROWS
    from local_operator.session.frontend_state import MCP_SUBCOMMANDS

    expected = [
        {
            "verb": row.verb,
            "description": row.description,
            "destructive": row.destructive,
            "offers": row.offers,
        }
        for row in MCP_VERB_ROWS
    ]
    sessionless = _data(await app_env.client.get("/v1/desktop/mcp"))
    assert sessionless["verbs"] == expected
    assert [verb["verb"] for verb in sessionless["verbs"]] == list(MCP_SUBCOMMANDS)
    assert [v["verb"] for v in sessionless["verbs"] if v["destructive"]] == [
        "remove",
        "logout",
        "reauth",
    ], "the verbs that delete something, in table order"
    assert {v["verb"]: v["offers"] for v in sessionless["verbs"]} == {
        "list": None,
        "add": None,
        "remove": "all",
        "login": "oauth",
        "logout": "signed_in",
        "reauth": "oauth",
    }

    # A session id changes nothing about the verbs: this pool holds no such
    # session, so the overlay degrades (silently, by contract) to the durable
    # answer, which is exactly the case a composer may be in mid-draft.
    with_session = _data(
        await app_env.client.get(
            "/v1/desktop/mcp",
            params={"session_id": "sess-verbs", "cwd": str(Path.home())},
        )
    )
    assert with_session["verbs"] == expected
    assert with_session["status_source"] == "config"


async def test_a_folder_with_its_own_file_gets_a_project_scope(app_env) -> None:
    project = app_env.tmp / "project"
    project.mkdir()

    document = _data(await app_env.client.get("/v1/desktop/mcp", params={"cwd": str(project)}))

    assert document["project_scope_available"] is True
    assert document["project_path"] == str(project / ".local-operator" / "mcp.json")
    assert document["cwd"] == str(project)


@pytest.mark.parametrize("bad", ["relative/path", "/nonexistent/folder/for/tests"])
async def test_a_cwd_that_is_not_an_absolute_existing_directory_is_422(app_env, bad: str) -> None:
    response = await app_env.client.get("/v1/desktop/mcp", params={"cwd": bad})

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_cwd"


async def test_a_post_cwd_is_validated_the_same_way(app_env) -> None:
    response = await app_env.client.post(
        "/v1/desktop/mcp", json=_add_body("/nonexistent/folder/for/tests")
    )

    assert response.status_code == 422


# ---------------------------------------------------------------------------
# add / remove
# ---------------------------------------------------------------------------


async def test_add_writes_the_config_and_answers_the_whole_catalog(app_env) -> None:
    response = await app_env.client.post("/v1/desktop/mcp", json=_add_body(str(Path.home())))

    assert response.status_code == 200
    document = _data(response)
    assert document["operation"] is None
    row = _row(document, "echoer")
    assert row["scope"] == "global"
    assert row["transport"] == "local_command"
    assert row["status"] == "not_started"
    assert row["source"]["editable"] is True
    assert row["actions"] == ["test", "remove"]
    written = json.loads((app_env.config / "mcp.json").read_text())
    assert written["mcpServers"]["echoer"]["command"] == sys.executable


async def test_add_into_a_project_scope_writes_the_project_file(app_env) -> None:
    project = app_env.tmp / "project"
    project.mkdir()

    response = await app_env.client.post(
        "/v1/desktop/mcp", json=_add_body(str(project), scope="project")
    )

    assert response.status_code == 200
    row = _row(_data(response), "echoer")
    assert row["scope"] == "project"
    assert row["project_cwd"] == str(project)
    assert (project / ".local-operator" / "mcp.json").exists()
    assert not (app_env.config / "mcp.json").exists()


async def test_a_project_add_where_the_files_collide_is_refused(app_env) -> None:
    """The default folder: "only this folder" means the global file, so refuse."""
    response = await app_env.client.post(
        "/v1/desktop/mcp", json=_add_body(str(Path.home()), scope="project")
    )

    assert response.status_code == 409
    assert response.json()["detail"] == {
        "code": "project_scope_unavailable",
        "message": (
            "This folder has no separate project scope; its project file is the global one."
        ),
    }
    assert not (app_env.config / "mcp.json").exists(), "a refused write touched the file"


async def test_add_twice_is_refused_with_exists(app_env) -> None:
    first = await app_env.client.post("/v1/desktop/mcp", json=_add_body(str(Path.home())))
    assert first.status_code == 200

    second = await app_env.client.post("/v1/desktop/mcp", json=_add_body(str(Path.home())))

    assert second.status_code == 409
    assert second.json()["detail"]["code"] == "exists"


async def test_remove_needs_the_owning_scope_and_is_then_unknown(app_env) -> None:
    await app_env.client.post("/v1/desktop/mcp", json=_add_body(str(Path.home())))

    removed = await app_env.client.post(
        "/v1/desktop/mcp",
        json={"action": "remove", "name": "echoer", "scope": "global", "confirmed": True},
    )

    assert removed.status_code == 200
    assert _data(removed)["servers"] == []
    again = await app_env.client.post(
        "/v1/desktop/mcp",
        json={"action": "remove", "name": "echoer", "scope": "global", "confirmed": True},
    )
    assert again.status_code == 409
    assert again.json()["detail"]["code"] == "unknown_server"


async def test_removing_an_imported_server_is_not_owned(app_env) -> None:
    """``<cwd>/.mcp.json`` is read, never written: the remove must say so."""
    project = app_env.tmp / "project"
    project.mkdir()
    (project / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"borrowed": {"command": sys.executable}}})
    )

    response = await app_env.client.post(
        "/v1/desktop/mcp",
        json={
            "action": "remove",
            "name": "borrowed",
            "scope": "project",
            "confirmed": True,
            "cwd": str(project),
        },
    )

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "not_owned"
    assert (project / ".mcp.json").exists(), "a refusal rewrote a foreign file"


async def test_an_unconfirmed_remove_is_rejected_by_the_schema(app_env) -> None:
    """``MCPControl``'s closed schema still guards the sessionless route."""
    response = await app_env.client.post(
        "/v1/desktop/mcp", json={"action": "remove", "name": "echoer", "scope": "global"}
    )

    assert response.status_code == 422


# ---------------------------------------------------------------------------
# operations
# ---------------------------------------------------------------------------


async def _until_settled(
    client: AsyncClient, folder: str, *, timeout: float = 60.0
) -> dict[str, Any]:
    """Poll the catalog until no operation is running AND no row is connecting.

    Both halves matter, and they settle a moment apart on purpose: an operation
    records its outcome (``complete``) and only THEN tears its manager down, so
    during that teardown the row still reads ``connecting``. Waiting only on the
    operation status would sample the row in that window; waiting on the row is
    what a user is actually waiting for, and it is what the UI's poll condition
    (a connecting row OR a running operation) converges on.
    """
    deadline = time.monotonic() + timeout
    document: dict[str, Any] = {}
    while time.monotonic() < deadline:
        document = _data(await client.get("/v1/desktop/mcp", params={"cwd": folder}))
        busy = any(op["status"] == "running" for op in document["operations"])
        connecting = any(row["status"] == "connecting" for row in document["servers"])
        if not busy and not connecting:
            return document
        await asyncio.sleep(0.2)
    raise AssertionError(f"an operation never settled: {document}")


def _wait_for_pid_file(path: Path, *, timeout: float = 30.0) -> int:
    """Blocking on purpose: this polls for a file a LONG-LIVED child writes, from a
    synchronous helper used after an async settle — see the awaited sibling in
    ``test_mcp_host_probe.py``, where the child is still being spawned and
    blocking the loop would stop it from ever starting.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            text = path.read_text().strip()
            if text:
                return int(text)
        time.sleep(0.05)
    raise AssertionError("the child never recorded its pid")


def _wait_dead(pid: int, *, timeout: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)
    return False


async def test_test_connects_a_real_child_and_leaves_nothing_behind(app_env) -> None:
    """The whole op, end to end: start, settle connected, child gone."""
    pid_file = app_env.tmp / "child.pid"
    body = _add_body(str(Path.home()), name="fixture")
    body["args"] = ["-c", PID_WRAPPER, str(FIXTURE_SERVER), str(pid_file)]
    assert (await app_env.client.post("/v1/desktop/mcp", json=body)).status_code == 200

    started = await app_env.client.post(
        "/v1/desktop/mcp", json={"action": "test", "name": "fixture", "cwd": str(Path.home())}
    )

    assert started.status_code == 200
    document = _data(started)
    operation = document["operation"]
    assert operation["action"] == "test"
    assert operation["status"] == "running"
    assert operation["browser_opened"] is None, "a test must never open a browser"
    # While it runs, the row is connecting with the OPERATION basis (the
    # contract): no probe has answered yet, and the pair is what lets a client
    # tell "a Test is running" from "a Test ended like this".
    row = _row(document, "fixture")
    assert (row["status"], row["status_basis"]) == ("connecting", "operation")
    assert row["status_observed_at"] is None

    settled = await _until_settled(app_env.client, str(Path.home()))
    row = _row(settled, "fixture")
    assert row["status"] == "connected", row
    assert row["tool_count"] == 1, "the fixture exposes exactly one tool"
    # ``probe``, not ``live``: this answer came from an explicit Test on the
    # sessionless host, and a probe is never allowed to masquerade as a runtime.
    assert row["tool_count_basis"] == "probe"
    assert row["status_basis"] == "probe"
    assert row["status_observed_at"] is not None
    assert settled["operations"][0]["status"] == "complete"

    pid = _wait_for_pid_file(pid_file)
    assert _wait_dead(pid), f"the MCP server child (pid {pid}) outlived its operation"


async def test_a_failed_test_is_a_failed_operation_with_a_reason(app_env) -> None:
    body = _add_body(str(Path.home()), name="doomed", args=["-c", "raise SystemExit(3)"])
    assert (await app_env.client.post("/v1/desktop/mcp", json=body)).status_code == 200

    await app_env.client.post(
        "/v1/desktop/mcp", json={"action": "test", "name": "doomed", "cwd": str(Path.home())}
    )
    settled = await _until_settled(app_env.client, str(Path.home()))

    row = _row(settled, "doomed")
    assert row["status"] == "error"
    assert row["status_reason"], "an error row must say why"
    assert settled["operations"][0]["status"] == "failed"
    assert settled["operations"][0]["message"] == row["status_reason"]


async def test_a_second_operation_while_one_runs_is_refused(app_env) -> None:
    """One operation at a time: a second loopback listener would fight for the port.

    The first operation is a server that WILL NOT finish (a child that never
    speaks MCP) rather than the fixture: with a real, fast connect the second
    press could land after the first op had already settled, which is a race the
    assertion is not about.
    """
    body = _add_body(str(Path.home()), name="slow", args=["-c", "import time; time.sleep(60)"])
    await app_env.client.post("/v1/desktop/mcp", json=body)

    first = await app_env.client.post(
        "/v1/desktop/mcp", json={"action": "test", "name": "slow", "cwd": str(Path.home())}
    )
    assert first.status_code == 200
    try:
        second = await app_env.client.post(
            "/v1/desktop/mcp",
            json={"action": "test", "name": "slow", "cwd": str(Path.home())},
        )
        assert second.status_code == 409
        assert second.json()["detail"]["code"] == "grant_running"
        # A second attempt to START is refused, but reading the running one works.
        listing = await app_env.client.get("/v1/desktop/mcp", params={"cwd": str(Path.home())})
        assert _row(_data(listing), "slow")["status"] == "connecting"
    finally:
        operation_id = _data(first)["operation"]["id"]
        await app_env.client.post(
            "/v1/desktop/mcp",
            json={
                "action": "cancel",
                "operation_id": operation_id,
                "cwd": str(Path.home()),
            },
        )
        await _until_settled(app_env.client, str(Path.home()))


async def test_status_and_cancel_name_one_operation(app_env) -> None:
    body = _add_body(str(Path.home()), name="slow", args=["-c", "import time; time.sleep(60)"])
    await app_env.client.post("/v1/desktop/mcp", json=body)
    started = await app_env.client.post(
        "/v1/desktop/mcp", json={"action": "test", "name": "slow", "cwd": str(Path.home())}
    )
    operation_id = _data(started)["operation"]["id"]

    status = await app_env.client.post(
        "/v1/desktop/mcp",
        json={"action": "status", "operation_id": operation_id, "cwd": str(Path.home())},
    )
    assert status.status_code == 200
    assert _data(status)["operation"]["id"] == operation_id

    cancelled = await app_env.client.post(
        "/v1/desktop/mcp",
        json={"action": "cancel", "operation_id": operation_id, "cwd": str(Path.home())},
    )
    assert cancelled.status_code == 200
    settled = await _until_settled(app_env.client, str(Path.home()))
    assert settled["operations"][0]["status"] == "cancelled"
    assert _row(settled, "slow")["status"] == "not_started", "a cancelled probe claims nothing"


async def test_an_unknown_operation_id_is_refused_with_a_code(app_env) -> None:
    response = await app_env.client.post(
        "/v1/desktop/mcp",
        json={
            "action": "status",
            "operation_id": "0" * 32,
            "cwd": str(Path.home()),
        },
    )

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "operation_unavailable"


@pytest.mark.parametrize("action", ["connect", "disconnect", "reload"])
async def test_live_connection_controls_stay_on_the_session_route(app_env, action: str) -> None:
    response = await app_env.client.post(
        "/v1/desktop/mcp",
        json={"action": action, "name": "echoer", "confirmed": True, "cwd": str(Path.home())},
    )

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "operation_unavailable"


async def test_a_login_on_a_local_command_is_refused_as_oauth_unsupported(app_env) -> None:
    await app_env.client.post("/v1/desktop/mcp", json=_add_body(str(Path.home())))

    response = await app_env.client.post(
        "/v1/desktop/mcp", json={"action": "login", "name": "echoer", "cwd": str(Path.home())}
    )

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "oauth_unsupported"


# ---------------------------------------------------------------------------
# credentials
# ---------------------------------------------------------------------------


async def test_a_key_is_stored_without_a_session(app_env) -> None:
    body = _add_body(str(Path.home()), name="keyed", env={"API_TOKEN": "${API_TOKEN}"})
    await app_env.client.post("/v1/desktop/mcp", json=body)

    response = await app_env.client.post(
        "/v1/desktop/mcp/credentials",
        json={
            "name": "keyed",
            "values": {"API_TOKEN": "placeholder-value"},
            "cwd": str(Path.home()),
        },
    )

    assert response.status_code == 200
    data = _data(response)
    assert data["name"] == "keyed"
    assert data["saved_ids"] == ["API_TOKEN"]
    assert data["failed_ids"] == []
    assert data["code"] == "saved"
    assert _row(data["catalog"], "keyed")["auth"]["secret_refs"] == [
        {"id": "API_TOKEN", "state": "encrypted"}
    ]
    assert _row(data["catalog"], "keyed")["status"] == "not_started"


@pytest.fixture
def ledger(monkeypatch: pytest.MonkeyPatch) -> dict[str, bool]:
    """The per-process 401 ledger, isolated: it is what makes a row ``add_key``."""
    from local_operator.mcp import auth

    fresh: dict[str, bool] = {}
    monkeypatch.setattr(auth, "OAUTH_CHALLENGES", fresh)
    return fresh


async def test_an_add_key_through_the_route_binds_the_header_it_was_sent(
    app_env, ledger: dict[str, bool]
) -> None:
    """R3-m3: the HTTP wiring of ``header``, not just the host's handling of it.

    The route's model has to hand the field through to ``store_credentials``, or
    the whole ``add_key`` action is unreachable from a page — a failure the host
    tests cannot see, because they call the host method directly.
    """
    url = "https://mcp.example.com/sse"
    add = await app_env.client.post(
        "/v1/desktop/mcp",
        json={
            "action": "add",
            "name": "acme",
            "url": url,
            "scope": "global",
            "cwd": str(Path.home()),
        },
    )
    assert add.status_code == 200, add.text
    ledger[url] = False

    response = await app_env.client.post(
        "/v1/desktop/mcp/credentials",
        json={
            "name": "acme",
            "header": "X-Api-Key",
            "values": {"ACME_KEY": "padlock"},
            "cwd": str(Path.home()),
        },
    )

    assert response.status_code == 200, response.text
    data = _data(response)
    assert (data["code"], data["saved_ids"]) == ("saved", ["ACME_KEY"]), data
    written = json.loads((app_env.config / "mcp.json").read_text(encoding="utf-8"))
    assert written["mcpServers"]["acme"]["headers"] == {"X-Api-Key": "${ACME_KEY}"}
    row = _row(data["catalog"], "acme")
    assert row["auth"]["secret_refs"] == [{"id": "ACME_KEY", "state": "encrypted"}]
    assert "set_key" in row["actions"] and "add_key" not in row["actions"]


async def test_a_header_write_for_a_row_with_no_add_key_is_refused(app_env, ledger) -> None:
    """The route answers the refusal as a RESULT, with the rows to repaint.

    A ``409`` here would be wrong: the page renders ``code`` beside an unchanged
    row rather than as a transport failure.
    """
    url = "https://mcp.example.com/sse"
    await app_env.client.post(
        "/v1/desktop/mcp",
        json={
            "action": "add",
            "name": "oauth",
            "url": url,
            "oauth": True,
            "scope": "global",
            "cwd": str(Path.home()),
        },
    )
    before = (app_env.config / "mcp.json").read_bytes()

    response = await app_env.client.post(
        "/v1/desktop/mcp/credentials",
        json={
            "name": "oauth",
            "header": "Authorization",
            "values": {"ACME_KEY": "padlock"},
            "cwd": str(Path.home()),
        },
    )

    assert response.status_code == 200, response.text
    data = _data(response)
    assert (data["code"], data["saved_ids"]) == ("invalid_target", []), data
    assert (app_env.config / "mcp.json").read_bytes() == before


async def test_a_key_for_an_unknown_server_stores_nothing(app_env) -> None:
    response = await app_env.client.post(
        "/v1/desktop/mcp/credentials",
        json={"name": "absent", "values": {"API_TOKEN": "placeholder-value"}},
    )

    assert response.status_code == 200
    data = _data(response)
    assert data["saved_ids"] == []
    assert data["code"] == "invalid_target"
    assert data["catalog"]["servers"] == []


# ---------------------------------------------------------------------------
# the live overlay
# ---------------------------------------------------------------------------


async def test_a_cold_session_is_not_read_and_binds_nothing(app_env) -> None:
    """The overlay is an enrichment: no runtime is started to enrich a list."""
    project = app_env.tmp / "project"
    project.mkdir()
    remote = FakeRemote(str(project), cold=True)
    app_env.app.state.desktop_sessions = FakePool({"8fd6c6a40934": remote})

    document = _data(
        await app_env.client.get(
            "/v1/desktop/mcp",
            params={"cwd": str(project), "session_id": "8fd6c6a40934"},
        )
    )

    assert document["status_source"] == "config"
    assert document["session_id"] is None
    assert remote.binds == 0, "a list bound a runtime"
    assert remote.slashes == [], "a cold session has no runtime to ask"


async def test_a_warm_session_in_the_same_folder_overlays_its_statuses(app_env) -> None:
    project = app_env.tmp / "project"
    project.mkdir()
    await app_env.client.post(
        "/v1/desktop/mcp",
        json={
            "action": "add",
            "name": "echoer",
            "scope": "project",
            "cwd": str(project),
            "command": sys.executable,
            "args": [],
        },
    )
    remote = FakeRemote(
        str(project),
        rows=[
            {
                "name": "echoer",
                "status": "connected",
                "tool_count": 4,
                "loaded": True,
                "startup_failure": None,
            }
        ],
    )
    app_env.app.state.desktop_sessions = FakePool({"8fd6c6a40934": remote})

    document = _data(
        await app_env.client.get(
            "/v1/desktop/mcp", params={"cwd": str(project), "session_id": "8fd6c6a40934"}
        )
    )

    assert document["status_source"] == "live"
    assert document["session_id"] == "8fd6c6a40934"
    row = _row(document, "echoer")
    assert (row["status"], row["status_basis"]) == ("connected", "live")
    assert (row["tool_count"], row["tool_count_basis"]) == (4, "live")
    assert row["actions"] == ["test", "remove", "disconnect"]
    assert remote.binds == 0, "the overlay must not bind either"


async def test_a_warm_session_with_no_loaded_rows_is_not_a_live_document(app_env) -> None:
    """An overlay that reached no row must not stamp the document ``live``.

    A warm runtime that has loaded none of this folder's servers (they were
    added after the conversation started) contributes nothing a row can report,
    so every status in the answer comes from config. Reporting ``live`` there —
    and echoing the id — would tell a client its statuses are a runtime's, and
    set ``session_id`` on a document with no live fact in it.
    """
    project = app_env.tmp / "project"
    project.mkdir()
    await app_env.client.post(
        "/v1/desktop/mcp",
        json={
            "action": "add",
            "name": "echoer",
            "scope": "project",
            "cwd": str(project),
            "command": sys.executable,
            "args": [],
        },
    )
    # The runtime knows the folder but has loaded no server (`loaded: false` is
    # what the legacy snapshot says for one added after the conversation began).
    remote = FakeRemote(
        str(project),
        rows=[{"name": "echoer", "status": "cold", "tool_count": 0, "loaded": False}],
    )
    app_env.app.state.desktop_sessions = FakePool({"8fd6c6a40934": remote})

    document = _data(
        await app_env.client.get(
            "/v1/desktop/mcp", params={"cwd": str(project), "session_id": "8fd6c6a40934"}
        )
    )

    assert document["status_source"] == "config"
    assert document["session_id"] is None
    row = _row(document, "echoer")
    assert (row["status"], row["status_basis"]) == ("not_started", "stored")


async def test_a_warm_session_in_another_folder_is_not_an_overlay(app_env) -> None:
    """Its "connected" is about a different config set, so it must not be shown."""
    project = app_env.tmp / "project"
    project.mkdir()
    elsewhere = app_env.tmp / "elsewhere"
    elsewhere.mkdir()
    remote = FakeRemote(str(elsewhere), rows=[{"name": "x", "status": "connected"}])
    app_env.app.state.desktop_sessions = FakePool({"8fd6c6a40934": remote})

    document = _data(
        await app_env.client.get(
            "/v1/desktop/mcp", params={"cwd": str(project), "session_id": "8fd6c6a40934"}
        )
    )

    assert document["status_source"] == "config"
    assert document["session_id"] is None


async def test_an_unknown_session_degrades_to_the_config_answer(app_env) -> None:
    response = await app_env.client.get("/v1/desktop/mcp", params={"session_id": "8fd6c6a40934"})

    assert response.status_code == 200
    assert _data(response)["status_source"] == "config"


# ---------------------------------------------------------------------------
# the retiring daemon
# ---------------------------------------------------------------------------


async def test_a_latched_daemon_refuses_new_work_but_keeps_answering_the_list(
    app_env,
) -> None:
    setattr(app_env.app.state, RETIRING_STATE_ATTR, True)

    refused = await app_env.client.post("/v1/desktop/mcp", json=_add_body(str(Path.home())))
    assert refused.status_code == 503
    assert refused.json()["detail"]["code"] == "daemon-retiring"

    listed = await app_env.client.get("/v1/desktop/mcp")
    assert listed.status_code == 200
    assert _data(listed)["servers"] == []
