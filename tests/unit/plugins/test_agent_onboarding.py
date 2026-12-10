"""Drive an owner prompt through the real session, callback, account and MCP paths."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import time
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import pytest

from local_operator import session_factory as factory
from local_operator.guides.discovery import discover_guides, make_guide_resolver
from local_operator.harness.types import (
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    ToolContext,
    ToolExecutionEndEvent,
    ToolExecutionUpdateEvent,
)
from local_operator.plugins import oauth, onboarding
from local_operator.plugins.accounts import (
    MICROSOFT_PERSONAL_TENANT_ID,
    get_account_row,
    list_accounts,
)
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.tools import plugins_tool
from local_operator.tools.registry import create_tools
from tests.unit.plugins.test_oauth_and_accounts import (
    _generate_rsa_jwk_pair,
    _sign_id_token,
)

GOOGLE = "google-workspace"
MICROSOFT = "microsoft-365"
_BROKER = "https://broker.example.invalid"
_GOOGLE_ID = "synthetic-google-desktop-id"
_CODE = "synthetic-private-oauth-code"
_ACCESS = "synthetic-private-oauth-access"
_REFRESH = "synthetic-private-oauth-refresh"


@pytest.fixture(autouse=True)
def isolated_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv(oauth.OAUTH_BROKER_URL_ENV, _BROKER)
    for name in (
        oauth.GOOGLE_OAUTH_CLIENT_ID_ENV,
        oauth.GOOGLE_OAUTH_CLIENT_SECRET_ENV,
        oauth.MS_OAUTH_CLIENT_ID_ENV,
        oauth.MS_OAUTH_TENANT_ID_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(plugins_tool, "_browser_on_this_host", lambda: True)
    oauth.clear_oauth_caches()
    yield
    oauth.clear_oauth_caches()


class Script:
    def __init__(self) -> None:
        self.calls: deque[tuple[str, dict[str, Any]]] = deque()
        self.requests: list[Any] = []
        self.events: list[Any] = []
        self.browser_pending = asyncio.Event()
        self.counter = 0

    def event(self, event: Any) -> None:
        self.events.append(event)
        if isinstance(event, ToolExecutionUpdateEvent) and event.tool_name == "plugins":
            if (event.partial_result.details or {}).get("state") == "awaiting_oauth":
                self.browser_pending.set()

    async def stream(self, request: Any, _signal: Any) -> AsyncIterator[Any]:
        self.requests.append(request)
        if self.calls:
            self.counter += 1
            name, args = self.calls.popleft()
            yield StreamToolCallDelta(
                index=0, id=f"call_{self.counter}", name=name, argument_delta=json.dumps(args)
            )
            yield StreamEndEvent(stop_reason="toolUse")
        else:
            yield StreamTextDelta(delta="Finished checking setup.")
            yield StreamEndEvent(stop_reason="stop")

    def result(self, name: str = "plugins"):
        return next(
            event.result
            for event in reversed(self.events)
            if isinstance(event, ToolExecutionEndEvent) and event.tool_name == name
        )


@asynccontextmanager
async def owner_session(
    tmp_path: Path, *, parent: str = "", enabled: list[str] | None = None, approval=None
):
    root = tmp_path / "config"
    sid = "f00d01cab1"
    directory = root / "sessions" / sid
    directory.mkdir(parents=True)
    cwd = tmp_path / "project"
    cwd.mkdir(exist_ok=True)
    script = Script()
    guides = {g.name: g for g in discover_guides()}
    hooks = factory._KnowledgeHooks(guides_by_name=guides)

    def resolve(url: str) -> str | None:
        if url.startswith("mcp://") and hooks.mcp_resolver is not None:
            return hooks.mcp_resolver(url)
        return make_guide_resolver(guides)(url)

    tools = create_tools(ToolContext(), enabled=["read"])
    session = Session(
        model=ModelSpec(provider="test", model_id="m", context_window=50_000),
        stream_fn=script.stream,
        tools=tools,
        transcript=Transcript(directory),
        system_blocks_provider=lambda: ["Test operator session"],
        owner_prompt_consent=True,
        parent_session_id=parent,
        cwd=str(cwd),
        construction_tools=frozenset(enabled) if enabled is not None else None,
        skill_resolver=resolve,
        request_approval=approval,
    )
    session.subscribe(script.event)
    manager = await factory.wire_mcp_into_session(session, tools, str(cwd), hooks, has_ui=True)
    assert manager is not None
    factory.attach_mcp_dispose(session, manager)
    try:
        yield session, script, manager, hooks
    finally:
        await session.dispose()


async def loopback_get(url: str) -> bytes:
    """A browser stand-in uses the actual listener; no httpx log of OAuth data."""
    parsed = urlsplit(url)
    assert parsed.hostname in {"localhost", "127.0.0.1"} and parsed.port
    reader, writer = await asyncio.open_connection("127.0.0.1", parsed.port)
    try:
        path = parsed.path + ("?" + parsed.query if parsed.query else "")
        writer.write(
            f"GET {path} HTTP/1.1\r\nHost: {parsed.netloc}\r\nConnection: close\r\n\r\n".encode()
        )
        await writer.drain()
        return await reader.read()
    finally:
        writer.close()
        await writer.wait_closed()


class Provider:
    def __init__(self, provider: str, *, enabled: bool = True, mode: str = "ok") -> None:
        self.provider = provider
        self.enabled = enabled
        self.mode = mode
        self.subject = "fixture-primary"
        self.params: dict[str, str] = {}
        self.calls: list[str] = []
        self.browser_urls: list[str] = []
        self.callback = ""
        self.private_key, self.jwk = _generate_rsa_jwk_pair()

    def transport(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.calls.append(url)
        if url == _BROKER + oauth.BROKER_CONFIG_PATH:
            return httpx.Response(
                200,
                json={"providers": {GOOGLE: {"enabled": self.enabled, "client_id": _GOOGLE_ID}}},
            )
        if url in {oauth.GOOGLE_JWKS_URL, oauth.MICROSOFT_JWKS_URL}:
            return httpx.Response(200, json={"keys": [self.jwk]})
        google = self.provider == GOOGLE
        assert url == (
            _BROKER + oauth.BROKER_TOKEN_PATH
            if google
            else oauth.MICROSOFT_LOGIN_ORIGIN + "/common/oauth2/v2.0/token"
        )
        if google:
            form = json.loads(request.content)
        else:
            form = {key: value[0] for key, value in parse_qs(request.content.decode()).items()}
            assert form["client_id"] == self.params["client_id"]
            assert "client_secret" not in form
        assert form["redirect_uri"] == self.params["redirect_uri"]
        assert form["code"] == _CODE
        challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(form["code_verifier"].encode()).digest())
            .decode()
            .rstrip("=")
        )
        assert challenge == self.params["code_challenge"]
        if self.mode == "exchange_error":
            return httpx.Response(
                400,
                json={"error": "invalid_grant", "error_description": f"reject {_CODE} {_ACCESS}"},
            )
        now = int(time.time())
        claims = {
            "iss": (
                "https://accounts.google.com"
                if google
                else f"https://login.microsoftonline.com/{MICROSOFT_PERSONAL_TENANT_ID}/v2.0"
            ),
            "aud": self.params["client_id"],
            "sub": self.subject,
            "nonce": self.params["nonce"],
            "email": f"{self.subject}@example.invalid",
            "email_verified": True,
            "iat": now - 1,
            "exp": now + 3600,
        }
        if not google:
            claims.update(
                tid=MICROSOFT_PERSONAL_TENANT_ID,
                oid=self.subject,
                preferred_username=claims["email"],
            )
        return httpx.Response(
            200,
            json={
                "access_token": f"{_ACCESS}-{self.subject}",
                "refresh_token": f"{_REFRESH}-{self.subject}",
                "expires_in": 3600,
                "scope": "openid email profile" if self.mode == "no_mail" else self.params["scope"],
                "id_token": _sign_id_token(self.private_key, claims),
            },
        )

    async def browser(self, url: str) -> bool:
        assert urlsplit(url).path == "/launch" and not urlsplit(url).query
        self.browser_urls.append(url)
        if self.mode == "unreachable":
            return False
        response = await loopback_get(url)
        location = next(
            line.split(b": ", 1)[1]
            for line in response.split(b"\r\n")
            if line.lower().startswith(b"location: ")
        )
        self.params = {
            key: values[0] for key, values in parse_qs(urlsplit(location.decode()).query).items()
        }
        self.callback = self.params["redirect_uri"]
        if self.mode == "wait":
            return True
        state = self.params["state"] if self.mode != "wrong_state" else "wrong"
        params = (
            {"state": state, "error": "access_denied", "error_description": _CODE}
            if self.mode in {"denied", "wrong_state"}
            else {"state": state, "code": _CODE}
        )
        await loopback_get(self.callback + "?" + urlencode(params))
        return True

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def connect(provider: str, **kwargs: Any):
            async with httpx.AsyncClient(transport=httpx.MockTransport(self.transport)) as http:
                return await oauth.connect_plugin_account(provider, http_client=http, **kwargs)

        monkeypatch.setattr(onboarding, "connect_plugin_account", connect)
        monkeypatch.setattr(plugins_tool, "_open_browser", self.browser)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider, surface, prompt, path, tool",
    [
        (GOOGLE, "desktop", "Connect my Gmail", "/oauth2callback", "gmail_search"),
        (MICROSOFT, "tui", "Sign in to my Outlook account", "/", "mail_search"),
    ],
)
async def test_real_turn_connects_and_discovers_tools(
    tmp_path, monkeypatch, provider, surface, prompt, path, tool
):
    fake = Provider(provider)
    fake.install(monkeypatch)
    async with owner_session(tmp_path) as (session, script, manager, hooks):
        assert provider not in manager.get_all_server_names()
        script.calls.extend(
            [
                ("read", {"path": "tool://plugins"}),
                ("plugins", {"op": "list"}),
                ("plugins", {"op": "connect", "plugin": provider}),
                ("read", {"path": f"mcp://{provider}/{tool}"}),
            ]
        )
        await session.prompt(prompt, input_surface=surface)
        assert "plugins" not in {tool.name for tool in script.requests[0].tools}
        assert script.result().details["state"] == "connected", script.result().text
        assert script.result().details["mcp_resource"] == f"mcp://{provider}"
        assert script.browser_pending.is_set()
        assert urlsplit(fake.callback).path == path
        client_id = _GOOGLE_ID if provider == GOOGLE else oauth.DEFAULT_MICROSOFT_365_CLIENT_ID
        assert fake.params["client_id"] == client_id
        bundle = onboarding.DEFAULT_MAIL_BUNDLES[provider]
        scopes = oauth.GOOGLE_SCOPE_BUNDLES if provider == GOOGLE else oauth.MICROSOFT_SCOPE_BUNDLES
        base = oauth.GOOGLE_BASE_SCOPES if provider == GOOGLE else oauth.MICROSOFT_BASE_SCOPES
        assert set(fake.params["scope"].split()) == set(base) | set(scopes[bundle])
        assert fake.params["code_challenge_method"] == "S256"
        info = script.result("read").text
        assert "mcp__" in info and tool in info
        mcp_tool = next(
            item.name
            for item in manager.get_server_tools(provider)
            if (manager.get_tool_meta(item.name) or {}).get("mcp_tool_name") == tool
        )
        assert mcp_tool in info
        assert session._fallback_tool_resolver(mcp_tool) is not None
        assert provider in hooks.deferred_mcp_server_names
        assert len(list_accounts(provider, config_root=tmp_path / "config")) == 1
        assert not any(
            secret in script.result().model_dump_json()
            for secret in (_CODE, _ACCESS, _REFRESH, fake.params["state"], fake.callback)
        )
        assert not (tmp_path / "project" / ".local-operator").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode, state",
    [
        ("denied", "declined"),
        ("wrong_state", "failed"),
        ("unreachable", "unavailable_browser"),
        ("exchange_error", "failed"),
        ("no_mail", "needs_oauth"),
        ("broker_disabled", "unavailable_config"),
    ],
)
async def test_failed_or_partial_oauth_is_not_ready(tmp_path, monkeypatch, caplog, mode, state):
    fake = Provider(GOOGLE, enabled=mode != "broker_disabled", mode=mode)
    fake.install(monkeypatch)
    async with owner_session(tmp_path) as (session, script, _, _):
        script.calls.append(("plugins", {"op": "connect", "plugin": GOOGLE}))
        await session.prompt("Connect my Gmail", input_surface="tui")
        receipt = script.result()
        assert receipt.details["state"] == state, receipt.text
        if mode == "broker_disabled":
            assert receipt.details["reason"] == "broker_disabled" and not fake.browser_urls
        if mode == "no_mail":
            assert receipt.details["missing_bundles"] == ["gmail_read_draft"]
        else:
            assert not list_accounts(GOOGLE, config_root=tmp_path / "config")
        assert not any(
            secret in receipt.model_dump_json() + caplog.text
            for secret in (_CODE, _ACCESS, _REFRESH)
        )


@pytest.mark.asyncio
async def test_installs_idempotently_and_selects_another_account_without_replacement(
    tmp_path, monkeypatch
):
    fake = Provider(MICROSOFT)
    fake.install(monkeypatch)
    root = tmp_path / "config"
    root.mkdir()
    settings = root / "plugins.json"
    untouched = {"extra_key": {"future": True}, "builtins": {GOOGLE: {"enabled": False}}}
    settings.write_text(json.dumps(untouched))
    async with owner_session(tmp_path) as (session, script, manager, _):

        async def call(prompt, op="connect", **args):
            script.calls.append(("plugins", {"op": op, "plugin": MICROSOFT, **args}))
            await session.prompt(prompt, input_surface="tui")
            return script.result().details

        first = await call("Enable my Outlook plugin", "install")
        assert first["state"] == "installed" and first["account_state"] == "needs_oauth"
        assert not fake.calls and not fake.browser_urls
        assert json.loads(settings.read_text()) == {
            **untouched,
            "builtins": {GOOGLE: {"enabled": False}, MICROSOFT: {"enabled": True}},
        }
        stamp = settings.stat().st_mtime_ns
        assert not (await call("Enable Outlook", "install"))["installed_now"]
        assert settings.stat().st_mtime_ns == stamp
        initial = await call("Connect my Outlook including calendar", optional_bundles=["calendar"])
        assert initial["state"] == "connected"
        first_account = list_accounts(MICROSOFT, config_root=root)[0]
        assert first_account.is_default and "calendar" in first_account.bundles
        previous_row = get_account_row(MICROSOFT, first_account.account_id, config_root=root)
        assert previous_row is not None
        assert (await call("Connect Outlook"))["state"] == "connected" and len(
            fake.browser_urls
        ) == 1
        same = await call("Add a second Outlook account", add_account=True)
        assert same["existing_account"]
        assert (
            get_account_row(MICROSOFT, first_account.account_id, config_root=root) == previous_row
        )
        fake.subject = "fixture-secondary"
        other = await call("Connect another Outlook account", add_account=True)
        accounts = list_accounts(MICROSOFT, config_root=root)
        assert other["state"] == "connected" and not other["existing_account"]
        assert len(accounts) == 2 and accounts[0].account_id == first_account.account_id
        assert accounts[0].is_default and not accounts[1].is_default
        assert manager.get_connection_status(MICROSOFT) == "connected"


@pytest.mark.asyncio
async def test_callback_wait_visible_cancellable_and_single_flight(tmp_path, monkeypatch):
    fake = Provider(MICROSOFT, mode="wait")
    fake.install(monkeypatch)
    async with owner_session(tmp_path) as (session, script, manager, _):
        script.calls.append(("plugins", {"op": "connect", "plugin": MICROSOFT}))
        task = asyncio.create_task(session.prompt("Connect my Outlook", input_surface="tui"))
        try:
            await asyncio.wait_for(script.browser_pending.wait(), 5)
            assert not task.done()
            assert (
                "browser"
                in next(
                    e.partial_result.content[0].text
                    for e in script.events
                    if isinstance(e, ToolExecutionUpdateEvent) and e.tool_name == "plugins"
                ).lower()
            )
            other = await onboarding.setup_native_plugin(
                GOOGLE,
                operation="install",
                config_root=tmp_path / "config",
                inspect_mcp=manager.native_plugin_mount,
            )
            assert other["state"] == "in_progress"
            await loopback_get(fake.browser_urls[0].removesuffix("launch") + "cancel")
            await asyncio.wait_for(task, 5)
            assert script.result().details["state"] == "cancelled"
            with pytest.raises(OSError):
                await loopback_get(fake.browser_urls[0])
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt, surface, args, expected",
    [
        ("Search my Gmail inbox", "tui", {}, "not_authorized"),
        ("Connect my Gmail", "mobile", {}, "unavailable_browser"),
        ("Install Gmail", "tui", {}, "not_authorized"),
        ("Connect Outlook", "tui", {}, "not_authorized"),
        ("Connect my Gmail", "tui", {"add_account": True}, "not_authorized"),
        (
            "Connect Gmail. Later remind me to send an email.",
            "tui",
            {"optional_bundles": ["gmail_send"]},
            "not_authorized",
        ),
        (
            "Connect Gmail including calendar",
            "tui",
            {"optional_bundles": ["drive"]},
            "not_authorized",
        ),
    ],
)
async def test_untrusted_or_unrequested_writes_leave_no_config(
    tmp_path, monkeypatch, prompt, surface, args, expected
):
    fake = Provider(GOOGLE)
    fake.install(monkeypatch)
    async with owner_session(tmp_path) as (session, script, _, _):
        script.calls.append(("plugins", {"op": "connect", "plugin": GOOGLE, **args}))
        await session.prompt(prompt, input_surface=surface)
        assert script.result().details["state"] == expected, script.result().text
        assert not fake.calls and not fake.browser_urls
        assert not (tmp_path / "config" / "plugins.json").exists()
        assert not (tmp_path / "config" / ".plugin-onboarding.lock").exists()


@pytest.mark.asyncio
async def test_same_name_declaration_is_not_overridden(tmp_path, monkeypatch):
    fake = Provider(GOOGLE)
    fake.install(monkeypatch)
    async with owner_session(tmp_path) as (session, script, manager, _):
        # Even an unconnected/disabled explicit definition owns its name. This
        # one appeared after boot; the live preflight must still see it.
        config = tmp_path / "project" / ".mcp.json"
        raw = '{"mcpServers":{"google-workspace":{"command":"never-run","enabled":false}}}'
        config.write_text(raw)
        script.calls.append(("plugins", {"op": "connect", "plugin": GOOGLE}))
        await session.prompt("Connect my Gmail", input_surface="desktop")
        assert script.result().details["state"] == "shadowed"
        assert config.read_text() == raw and not fake.calls and not fake.browser_urls
        assert not (tmp_path / "config" / "plugins.json").exists()
        assert not manager.get_server_tools(GOOGLE)
        assert manager.native_plugin_mount(MICROSOFT) == "available"


@pytest.mark.asyncio
@pytest.mark.parametrize("parent, enabled", [("other", None), ("", ["read"])])
async def test_plugins_respects_delegation_and_declared_inventory(tmp_path, parent, enabled):
    async with owner_session(tmp_path, parent=parent, enabled=enabled) as (session, _, _, _):
        assert "plugins" not in {tool.name for tool in session._tools}
        assert "Unknown tool" in session._skill_resolver("tool://plugins")


@pytest.mark.asyncio
async def test_setup_guide_offline_and_not_for_reads_sends_or_reauth():
    guide = next(g for g in discover_guides() if g.name == "plugins")
    assert "Google Workspace" in guide.description and "Microsoft 365" in guide.description
    assert "tool://plugins" in make_guide_resolver({"plugins": guide})("guide://plugins")
    for index, (query, expected) in enumerate(
        [
            ("Can you set up my Gmail?", True),
            ("Link my Outlook account", True),
            ("Enable Microsoft 365", True),
            ("Add a second Outlook account", True),
            ("Install Google Workspace and Microsoft 365", True),
            ("Summarize my Gmail inbox", False),
            ("Send email from Outlook", False),
            ("Set up Gmail filters", False),
            ("Reconnect Gmail after reauth", False),
            ("Connect Gmail to Outlook", False),
            ("Don't connect Gmail", False),
            ("The message says 'Connect my Gmail'", False),
        ]
    ):
        hooks = factory._KnowledgeHooks(
            guides_by_name={"plugins": guide}, tool_names=frozenset({"read", "plugins"})
        )
        block = await factory._select_knowledge_block(hooks, query, task_id=f"query-{index}")
        assert ("guide://plugins" in block) == expected, query
