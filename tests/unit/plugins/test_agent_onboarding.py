"""Drive an owner prompt through the real session, callback, account and MCP paths."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import html
import json
import re
import sqlite3
import threading
import time
from collections import deque
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import pytest
from fastapi import FastAPI

from local_operator import session_factory as factory
from local_operator.agents import AgentRegistry
from local_operator.config import ConfigManager
from local_operator.config_writer import ConfigWriteLockTimeout, config_write_lock
from local_operator.guides.discovery import discover_guides, make_guide_resolver
from local_operator.harness.intent import DelegatedInput
from local_operator.harness.types import (
    ChatRequest,
    ModelSpec,
    NoticeEvent,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    ToolContext,
    ToolExecutionEndEvent,
    ToolResult,
)
from local_operator.i18n.text import active_locale, set_active_locale
from local_operator.mcp.tool_bridge import create_mcp_tool_name
from local_operator.plugins import oauth, onboarding
from local_operator.plugins.accounts import (
    MICROSOFT_365_AUTH_PROVIDER,
    MICROSOFT_PERSONAL_TENANT_ID,
    get_account_row,
    list_accounts,
    open_plugin_auth_store,
)
from local_operator.plugins.store import McpServerProvenance, PluginStore
from local_operator.providers.auth_store import AuthStore
from local_operator.server.features import DESKTOP_ONLY_FEATURES
from local_operator.server.routes import capabilities
from local_operator.session.frontend_state import sync_wire_payload
from local_operator.session.runtime.publication import PublicationGate
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.skills.discovery import Skill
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
        if isinstance(event, NoticeEvent) and (event.code or "").startswith(
            "tui.notices.plugin_oauth_waiting"
        ):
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

    def result(self, name: str = "plugins") -> ToolResult:
        return next(
            event.result
            for event in reversed(self.events)
            if isinstance(event, ToolExecutionEndEvent) and event.tool_name == name
        )

    def details(self) -> dict[str, Any]:
        receipt = self.result()
        assert receipt.details is not None, receipt.text
        return receipt.details


_DEFAULT_APPROVAL = object()


async def _approve_all_prompts(_tool_name: str, _description: str) -> bool:
    return True


@asynccontextmanager
async def owner_session(
    tmp_path: Path,
    *,
    parent: str = "",
    enabled: list[str] | None = None,
    approval: Any = _DEFAULT_APPROVAL,
):
    root = tmp_path / "config"
    sid = "f00d01cab1"
    directory = root / "sessions" / sid
    directory.mkdir(parents=True)
    cwd = tmp_path / "project"
    cwd.mkdir(exist_ok=True)
    script = Script()
    guides = {g.name: g for g in discover_guides()}
    hooks = factory._KnowledgeHooks(guides_by_name=dict[str, Skill](guides))

    def resolve(url: str) -> str | None:
        if url.startswith("mcp://") and hooks.mcp_resolver is not None:
            return hooks.mcp_resolver(url)
        return make_guide_resolver(guides)(url)

    tools = create_tools(ToolContext(), enabled=["read"])
    resolved_approval = _approve_all_prompts if approval is _DEFAULT_APPROVAL else approval
    session = Session(
        model=ModelSpec(provider="test", model_id="m", context_window=50_000),
        stream_fn=script.stream,
        tools=tools,
        transcript=Transcript(directory),
        system_blocks_provider=lambda: ["Test operator session"],
        owner_prompt_consent=True,
        local_plugin_setup_host=True,
        parent_session_id=parent,
        cwd=str(cwd),
        construction_tools=frozenset(enabled) if enabled is not None else None,
        skill_resolver=resolve,
        request_approval=resolved_approval,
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


async def loopback_post_form(url: str, form: dict[str, str]) -> bytes:
    """Submit an application/x-www-form-urlencoded POST to the loopback listener."""
    parsed = urlsplit(url)
    assert parsed.hostname in {"localhost", "127.0.0.1"} and parsed.port
    body = urlencode(form).encode("utf-8")
    reader, writer = await asyncio.open_connection("127.0.0.1", parsed.port)
    try:
        path = parsed.path + ("?" + parsed.query if parsed.query else "")
        request = (
            f"POST {path} HTTP/1.1\r\n"
            f"Host: {parsed.netloc}\r\n"
            "Content-Type: application/x-www-form-urlencoded\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("latin-1") + body
        writer.write(request)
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
                "scope": {
                    "no_mail": "openid email profile",
                    "empty_scope": "",
                }.get(self.mode, self.params["scope"]),
                "id_token": _sign_id_token(self.private_key, claims),
            },
        )

    async def browser(self, url: str) -> bool:
        assert urlsplit(url).path == "/launch" and not urlsplit(url).query
        self.browser_urls.append(url)
        if self.mode == "unreachable":
            return False
        response = await loopback_get(url)
        if self.provider == GOOGLE:
            # Google Workspace serves a prominent pre-consent HTML disclosure at
            # GET /launch and redirects (303) only after CSRF-protected POST /launch/confirm.
            assert response.startswith(b"HTTP/1.1 200 OK\r\n"), response[:200]
            body = response.split(b"\r\n\r\n", 1)[1].decode("utf-8")
            assert "Review Google Workspace data access" in body
            match = re.search(
                r'action="/launch/confirm"[^>]*>.*?name="csrf_token"\s+value="([^"]+)"',
                body,
                re.DOTALL,
            )
            assert match is not None, "disclosure page missing CSRF confirm form"
            csrf_token = html.unescape(match.group(1))
            confirm_url = url.removesuffix("/launch") + "/launch/confirm"
            response = await loopback_post_form(confirm_url, {"csrf_token": csrf_token})
            assert response.startswith(b"HTTP/1.1 303 See Other\r\n"), response[:200]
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
        self.callback_reply = await loopback_get(self.callback + "?" + urlencode(params))
        return True

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def connect(provider: str, **kwargs: Any):
            async with httpx.AsyncClient(transport=httpx.MockTransport(self.transport)) as http:
                return await oauth.connect_new_plugin_account(provider, http_client=http, **kwargs)

        monkeypatch.setattr(onboarding, "connect_new_plugin_account", connect)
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
        listed = next(
            event.result
            for event in script.events
            if isinstance(event, ToolExecutionEndEvent) and event.tool_name == "plugins"
        )
        assert not listed.is_error and listed.details and listed.details["state"] == "listed"
        assert listed.text.splitlines()[0] == listed.details["message"]
        assert {row["plugin"] for row in listed.details["plugins"]} == {GOOGLE, MICROSOFT}
        assert all(row["connected_accounts"] == 0 for row in listed.details["plugins"])
        assert not any(marker in listed.text for marker in ("@", _CODE, _ACCESS, _REFRESH))
        details = script.details()
        assert details["state"] == "connected", script.result().text
        assert details["mcp_resource"] == f"mcp://{provider}"
        assert script.result().text.splitlines()[0] == details["message"]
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
        fallback = session._fallback_tool_resolver
        assert fallback is not None and fallback(mcp_tool) is not None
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
        ("empty_scope", "needs_oauth"),
        ("broker_disabled", "unavailable_config"),
    ],
)
async def test_failed_or_partial_oauth_is_not_ready(tmp_path, monkeypatch, caplog, mode, state):
    fake = Provider(GOOGLE, enabled=mode != "broker_disabled", mode=mode)
    fake.install(monkeypatch)
    if mode == "denied":
        set_active_locale("ur")
    async with owner_session(tmp_path) as (session, script, _, _):
        script.calls.append(("plugins", {"op": "connect", "plugin": GOOGLE}))
        await session.prompt("Connect my Gmail", input_surface="tui")
        receipt = script.result()
        details = script.details()
        assert details["state"] == state, receipt.text
        if mode == "broker_disabled":
            assert details["reason"] == "broker_disabled" and not fake.browser_urls
        if mode == "denied":
            assert b'<p class=\'detail\' lang="ur" dir="auto">' in fake.callback_reply
            assert _CODE.encode() not in fake.callback_reply
        if mode in {"no_mail", "empty_scope"}:
            assert details["missing_bundles"] == ["gmail_read_draft"]
        root = tmp_path / "config"
        assert not list_accounts(GOOGLE, config_root=root)
        assert not (root / "plugins.json").exists()
        assert not details["enabled"] and details["mount"] == "available"
        if mode == "no_mail":
            fake.mode = "success"
            script.calls.append(("plugins", {"op": "connect", "plugin": GOOGLE}))
            await session.prompt("Connect my Gmail", input_surface="tui")
            assert script.details()["state"] == "connected"
            assert len(list_accounts(GOOGLE, config_root=root)) == 1
        assert not any(
            secret in receipt.model_dump_json() + caplog.text
            for secret in (_CODE, _ACCESS, _REFRESH)
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("provider, label", [(GOOGLE, "Gmail"), (MICROSOFT, "Outlook")])
async def test_only_explicit_additional_account_authorizes_another_grant(
    tmp_path, monkeypatch, provider, label
):
    fake = Provider(provider)
    fake.install(monkeypatch)
    async with owner_session(tmp_path) as (session, script, _, _):

        async def call(prompt, **args):
            script.calls.append(("plugins", {"op": "connect", "plugin": provider, **args}))
            await session.prompt(prompt, input_surface="tui")
            return script.details()

        assert (await call(f"Connect my {label}"))["state"] == "connected"
        fake.subject = "fixture-secondary"
        same = tuple(fake.calls)
        for prompt in (
            f"Add my {label} plugin",
            f"Add my {label} account",
            f"Add another {label} plugin",
            f"Add another {label} account. Actually, only connect my existing one",
            f"Add my {label} plugin and a second {label} account",
        ):
            receipt = await call(prompt, add_account=True)
            assert receipt["state"] == "not_authorized", prompt
            assert tuple(fake.calls) == same and len(fake.browser_urls) == 1
            assert len(list_accounts(provider, config_root=tmp_path / "config")) == 1
        assert (await call(f"Add my {label} plugin"))["state"] == "connected"
        assert tuple(fake.calls) == same and len(fake.browser_urls) == 1
        second = await call(f"Connect a second {label} account", add_account=True)
        assert second["state"] == "connected"
        assert len(fake.browser_urls) == 2
        assert len(list_accounts(provider, config_root=tmp_path / "config")) == 2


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
            return script.details()

        first = await call("Enable my Outlook plugin", "install")
        assert first["state"] == "installed" and first["account_state"] == "needs_oauth"
        assert not fake.calls and not fake.browser_urls
        written = json.loads(settings.read_text())
        assert written["extra_key"] == untouched["extra_key"]
        assert written["builtins"][GOOGLE] == untouched["builtins"][GOOGLE]
        assert written["builtins"][MICROSOFT]["enabled"] is True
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
        missing = await call("Connect Outlook including OneDrive", optional_bundles=["onedrive"])
        assert missing["state"] == "connected" and missing["missing_bundles"] == ["onedrive"]
        assert "This tool cannot upgrade a grant" in missing["message"]
        assert len(fake.browser_urls) == 1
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
async def test_capabilities_advertises_native_plugins_for_desktop_not_the_phone_relay():
    app = FastAPI()
    app.include_router(capabilities.router)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        response = await http.get("/v1/capabilities")
    assert response.status_code == 200
    assert response.json()["result"]["features"]["native_plugins"] == 1
    assert "native_plugins" in DESKTOP_ONLY_FEATURES


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["tui", "desktop"])
@pytest.mark.parametrize("stop", ["browser_cancel", "session_abort"])
async def test_callback_wait_visible_cancellable_and_single_flight(
    tmp_path, monkeypatch, surface, stop
):
    fake = Provider(MICROSOFT, mode="wait")
    fake.install(monkeypatch)
    async with owner_session(tmp_path) as (session, script, manager, _):
        script.calls.append(("plugins", {"op": "connect", "plugin": MICROSOFT}))
        handle = object.__new__(ServingSessionHandle)
        handle._session = session
        frames = []
        at_tool_end = []

        def snapshots():
            subscription = session.subscribe_frontend(lambda _: None, display_window=True)
            try:
                return sync_wire_payload(subscription.sync)["snapshot"]["live_events"]
            finally:
                subscription.unsubscribe()

        def capture(frame):
            frames.append(frame)
            if frame["type"] == "tool_execution_end" and frame["tool_name"] == "plugins":
                at_tool_end.extend(handle.frontend_state_seed.live_events)

        unsub = handle.subscribe_events(capture)
        prior_locale = active_locale()
        set_active_locale("fr")
        task = asyncio.create_task(session.prompt("Connect my Outlook", input_surface=surface))
        try:
            await asyncio.wait_for(script.browser_pending.wait(), 5)
            assert not task.done()
            code = f"tui.notices.plugin_oauth_waiting_{surface}"
            notice = next(e for e in script.events if isinstance(e, NoticeEvent) and e.code == code)
            frame = next(f for f in frames if f.get("code") == code)
            assert frame["type"] == "notice" and frame["kind"] == "info"
            assert notice.attention == frame["attention"] == "user_action"
            call_id = frame["tool_call_id"]
            assert call_id == notice.tool_call_id == "call_1"
            seeded = snapshots()
            start = next(event for event in seeded if event["type"] == "tool_execution_start")
            assert start["tool_call_id"] == call_id
            assert [event for event in seeded if event["type"] == "notice"] == [frame]
            assert "Outlook" in frame["text"] and "navigateur" in frame["text"]
            assert ("Ctrl+C" in frame["text"]) == (surface == "tui")
            assert "Finish sign-in in your browser" in notice.text
            assert frame["params"] == notice.params == {"provider": "Outlook"}
            assert not any(secret in str(frame) for secret in (_CODE, fake.callback))
            assert not (tmp_path / "config" / "plugins.json").exists()
            assert manager.native_plugin_mount(MICROSOFT) == "available"
            other = await onboarding.setup_native_plugin(
                GOOGLE,
                operation="install",
                config_root=tmp_path / "config",
                inspect_mcp=manager.native_plugin_mount,
            )
            assert other["state"] == "in_progress"
            if stop == "browser_cancel":
                await loopback_get(fake.browser_urls[0].removesuffix("launch") + "cancel")
            else:
                session.abort()
            await asyncio.wait_for(task, 5)
            if stop == "browser_cancel":
                assert script.details()["state"] == "cancelled"
                assert not script.details()["enabled"]
                assert script.result().tool_call_id == call_id
                assert any(
                    event["type"] == "tool_execution_end" and event["tool_call_id"] == call_id
                    for event in at_tool_end
                )
                assert not any(event.get("attention") == "user_action" for event in at_tool_end)
            else:
                assert any(frame["type"] == "agent_end" and frame["aborted"] for frame in frames)
            assert not any(event.get("attention") == "user_action" for event in snapshots())
            assert not (tmp_path / "config" / "plugins.json").exists()
            with pytest.raises(OSError):
                await loopback_get(fake.browser_urls[0])
        finally:
            unsub()
            set_active_locale(prior_locale)
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt, surface, args, expected",
    [
        ("Search my Gmail inbox", "tui", {}, "not_authorized"),
        ("Connect my Gmail", "mobile", {}, "unavailable_browser"),
        ("Install Gmail", "remote", {"op": "install"}, "unavailable_browser"),
        (
            "Connect Gmail? Do not start sign-in yet; just explain the steps",
            "tui",
            {},
            "not_authorized",
        ),
        ("Connect Gmail. I only want instructions", "tui", {"op": "install"}, "not_authorized"),
        ("Connect Gmail", "tui", {"op": "install"}, "not_authorized"),
        (
            "Connect Gmail including calendar. Actually, only grant mail access",
            "tui",
            {"optional_bundles": ["calendar"]},
            "not_authorized",
        ),
        (
            "Connect Gmail including calendar. Actually, only grant mail access",
            "tui",
            {},
            "not_authorized",
        ),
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
        assert script.details()["state"] == expected, script.result().text
        if expected == "not_authorized":
            assert "Connect my Gmail" in script.details()["message"]
        assert not fake.calls and not fake.browser_urls
        assert not (tmp_path / "config" / "plugins.json").exists()
        assert not (tmp_path / "config" / ".plugin-onboarding.lock").exists()


def _script_factory(monkeypatch, script: Script, **session_kwargs: Any) -> argparse.Namespace:
    original = factory._prepare

    async def prepare(*args, **kwargs):
        plan = await original(*args, **kwargs)
        real_stream = plan.session_kwargs["stream_fn"]

        class Stream:
            __call__ = staticmethod(script.stream)
            close = staticmethod(real_stream.close)

        plan.session_kwargs.update(session_kwargs, stream_fn=Stream())
        return plan

    monkeypatch.setattr(factory, "_prepare", prepare)
    return argparse.Namespace(
        hosting="test", model="mock", agent_name=None, agent_id=None, yolo=True, train=False
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("wiring", ["ready", "unavailable", "starting"])
async def test_first_setup_joins_real_deferred_factory_wiring(tmp_path, monkeypatch, wiring):
    from local_operator.session import declared_mcp_ready

    root = tmp_path / "config"
    project = tmp_path / "project"
    project.mkdir()
    fake = Provider(MICROSOFT)
    fake.install(monkeypatch)
    gate = PublicationGate()
    script = Script()
    args = _script_factory(monkeypatch, script)
    if wiring == "unavailable":

        async def unavailable(*_args, **_kwargs):
            return None

        monkeypatch.setattr(factory, "wire_mcp_into_session", unavailable)
    if wiring == "starting":
        monkeypatch.setattr(declared_mcp_ready, "DECLARED_MCP_READY_TIMEOUT_S", 0)
    session = await factory.create_session(
        args,
        ConfigManager(root),
        AgentRegistry(root),
        cwd=str(project),
        defer_mcp_wiring=True,
        mcp_publication_gate=gate,
        owner_prompt_consent=True,
        local_plugin_setup_host=True,
    )
    assert isinstance(session, Session)
    session.subscribe(script.event)
    entered = asyncio.Event()
    original = session._await_native_plugin_mcp

    async def wait_mcp(signal):
        entered.set()
        await original(signal)

    monkeypatch.setattr(session, "_await_native_plugin_mcp", wait_mcp)
    task = None
    try:
        assert session.mcp_manager is None
        assert session._native_plugin_mount(MICROSOFT, False) == "starting"
        script.calls.append(("plugins", {"op": "connect", "plugin": MICROSOFT}))
        task = asyncio.create_task(session.prompt("Connect to my Outlook", input_surface="desktop"))
        await asyncio.wait_for(entered.wait(), 5)
        assert not fake.browser_urls and not (root / "plugins.json").exists()
        if wiring != "starting":
            assert not task.done()
            gate.set()
        await asyncio.wait_for(task, 5)
        if wiring == "ready":
            assert script.details()["state"] == "connected"
            assert script.details()["mcp_resource"] == f"mcp://{MICROSOFT}"
        else:
            assert script.details()["state"] == wiring
            assert not fake.browser_urls and not (root / "plugins.json").exists()
        if wiring == "starting":
            assert session.native_plugin_mcp_wiring is not None
            assert not session.native_plugin_mcp_wiring.done()
            gate.set()
            await asyncio.wait_for(session.native_plugin_mcp_wiring, 5)
            assert session._native_plugin_mount(MICROSOFT, False) == "available"
    finally:
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await factory.await_store_maintenance_for_tests()
        await session.dispose()


@pytest.mark.asyncio
async def test_real_no_tui_repl_refuses_install_and_connect(tmp_path, monkeypatch):
    from local_operator import cli

    root = tmp_path / "config"
    monkeypatch.chdir(tmp_path)
    script = Script()
    args = _script_factory(monkeypatch, script)
    fake = Provider(MICROSOFT)
    fake.install(monkeypatch)
    script.calls.extend(
        ("plugins", {"op": op, "plugin": MICROSOFT}) for op in ("install", "connect")
    )
    pending = iter(("Install Outlook", "Connect my Outlook"))

    def read_line(_prompt):
        line = next(pending, None)
        if line is None:
            raise EOFError
        return line

    real_create = cli.create_session

    async def attach_script(*args, **kwargs):
        session = await real_create(*args, **kwargs)
        session.subscribe(script.event)
        return session

    monkeypatch.setattr("builtins.input", read_line)
    monkeypatch.setattr(cli, "create_session", attach_script)
    assert await cli._run_headless_repl(args, ConfigManager(root), AgentRegistry(root)) == 0
    outcomes = [
        (event.result.details or {}).get("state")
        for event in script.events
        if isinstance(event, ToolExecutionEndEvent) and event.tool_name == "plugins"
    ]
    assert outcomes == ["unavailable_browser", "unavailable_browser"]
    assert not fake.calls and not fake.browser_urls
    assert not (root / "plugins.json").exists() and not (root / ".plugin-onboarding.lock").exists()


async def _complete_pending_oauth(fake: Provider) -> None:
    await loopback_get(
        fake.callback + "?" + urlencode({"state": fake.params["state"], "code": _CODE})
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("provider, label", [(GOOGLE, "Gmail"), (MICROSOFT, "Outlook")])
@pytest.mark.parametrize("change", ["preference_only", "disable", "repeat_disable"])
async def test_pending_oauth_distinguishes_preferences_from_a_later_disable(
    tmp_path, monkeypatch, provider, label, change
):
    root = tmp_path / "config"
    store = PluginStore(root)
    if change == "repeat_disable":
        store.set_enabled(provider, False)
    fake = Provider(provider, mode="wait")
    fake.install(monkeypatch)
    async with owner_session(tmp_path) as (session, script, manager, _):
        script.calls.append(("plugins", {"op": "connect", "plugin": provider}))
        task = asyncio.create_task(session.prompt(f"Connect my {label}", input_surface="desktop"))
        try:
            await asyncio.wait_for(script.browser_pending.wait(), 5)
            # The browser is pending outside the settings lock. An explicit
            # disable and unrelated settings/provenance must all survive it.
            if change != "preference_only":
                store.set_enabled(provider, False)
            store.update_settings(provider, confirm_before_send=True)
            provenance = McpServerProvenance(plugin_id="other")
            store.record_mcp_provenance("other", provenance)
            before = store.state_path.read_bytes()
            await _complete_pending_oauth(fake)
            await asyncio.wait_for(task, 5)
            receipt = script.details()
            assert receipt["account_state"] == "connected"
            assert len(list_accounts(provider, config_root=root)) == 1
            if change == "preference_only":
                assert receipt["state"] == "connected" and receipt["mount"] == "mounted"
                assert receipt["enabled"] and receipt["installed_now"]
                assert manager.get_server_tools(provider)
                state = store.load_state(strict=True)
                assert state.builtins[provider].confirm_before_send
                assert state.mcp_provenance["other"] == provenance
            else:
                assert receipt["state"] == receipt["mount"] == "disabled"
                assert not receipt["enabled"] and not receipt["installed_now"]
                assert "mcp_resource" not in receipt
                assert store.state_path.read_bytes() == before
                assert not manager.get_server_tools(provider)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


@pytest.fixture
def native_requests(monkeypatch):
    requests: list[str] = []
    original = httpx.AsyncClient._transport_for_url

    def mail(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET" and request.url.path.endswith("/messages")
        assert request.headers["Authorization"].startswith(f"Bearer {_ACCESS}-")
        requests.append(request.url.host)
        return httpx.Response(200, json={"messages": [], "value": []})

    transport = httpx.MockTransport(mail)

    def select(client, url):
        if url.host in {"gmail.googleapis.com", "graph.microsoft.com"}:
            return transport
        return original(client, url)

    monkeypatch.setattr(httpx.AsyncClient, "_transport_for_url", select)
    return requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider, label, raw_tool",
    [(GOOGLE, "Gmail", "gmail_search"), (MICROSOFT, "Outlook", "mail_search")],
)
@pytest.mark.parametrize("at", ["register", "notify", "receipt"])
async def test_disable_during_native_publication_drops_inventory_and_never_dispatches(
    tmp_path, monkeypatch, provider, label, raw_tool, at, native_requests
):
    store = PluginStore(tmp_path / "config")
    fake = Provider(provider, mode="wait")
    fake.install(monkeypatch)
    disabled = False
    async with owner_session(tmp_path) as (session, script, manager, _):
        writer = ThreadPoolExecutor(max_workers=1)
        if at == "register":
            register = manager._register_virtual_server

            def interleave(server, *args, **kwargs):
                nonlocal disabled
                if server.name == provider and not disabled:
                    assert store.load_state(strict=True).builtins[provider].enabled
                    # Model a Settings writer after the old enablement check.
                    writer.submit(store.set_enabled, provider, False).result(timeout=5)
                    disabled = True
                return register(server, *args, **kwargs)

            monkeypatch.setattr(manager, "_register_virtual_server", interleave)
        elif at == "notify":
            fire = manager._fire_tools_changed

            def notify() -> None:
                nonlocal disabled
                if manager.get_server_tools(provider) and not disabled:
                    # A current-thread observer can change Settings while publishing.
                    store.set_enabled(provider, False)
                    disabled = True
                fire()

            monkeypatch.setattr(manager, "_fire_tools_changed", notify)
        else:
            mount = manager.native_plugin_mount

            def settle(name: str, activate: bool = False) -> str:
                nonlocal disabled
                result = mount(name, activate)
                if name == provider and activate:
                    assert result == "mounted"
                    store.set_enabled(provider, False)
                    disabled = True
                return result

            monkeypatch.setattr(manager, "native_plugin_mount", settle)

        script.calls.append(("plugins", {"op": "connect", "plugin": provider}))
        task = asyncio.create_task(session.prompt(f"Connect my {label}", input_surface="desktop"))
        try:
            await asyncio.wait_for(script.browser_pending.wait(), 5)
            await _complete_pending_oauth(fake)
            await asyncio.wait_for(task, 5)
            receipt = script.details()
            name = create_mcp_tool_name(provider, raw_tool)
            script.calls.extend(
                [("read", {"path": f"mcp://{provider}/{raw_tool}"}), (name, {"query": "fixture"})]
            )
            await session.prompt(f"Search my {label} for fixture", input_surface="tui")
            assert disabled and not store.load_state(strict=True).builtins[provider].enabled
            assert (receipt["state"], receipt["mount"], len(native_requests)) == (
                "disabled",
                "disabled",
                0,
            )
            assert not receipt["enabled"] and not receipt["installed_now"]
            assert "mcp_resource" not in receipt
            assert provider not in manager.get_all_server_names()
            assert not manager.get_server_tools(provider) and manager.get_tool_meta(name) is None
            assert any(
                isinstance(event, NoticeEvent) and event.text == f"Tool not found: {name}"
                for event in script.events
            )
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            writer.shutdown(wait=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider, label, raw_tool",
    [(GOOGLE, "Gmail", "gmail_search"), (MICROSOFT, "Outlook", "mail_search")],
)
@pytest.mark.parametrize("reload", [False, True])
async def test_published_native_callable_refuses_after_settings_disable(
    tmp_path, monkeypatch, provider, label, raw_tool, native_requests, reload
):
    store = PluginStore(tmp_path / "config")
    fake = Provider(provider)
    fake.install(monkeypatch)
    async with owner_session(tmp_path) as (session, script, manager, _):
        script.calls.append(("plugins", {"op": "connect", "plugin": provider}))
        await session.prompt(f"Connect my {label}", input_surface="tui")
        assert script.details()["mount"] == "mounted"
        if reload:
            assert provider in (await manager.reload()).connected_servers
        name = create_mcp_tool_name(provider, raw_tool)
        captured = next(tool for tool in manager.get_server_tools(provider) if tool.name == name)
        script.calls.extend(
            [("read", {"path": f"mcp://{provider}/{raw_tool}"}), (name, {"query": "fixture"})]
        )
        await session.prompt(f"Search my {label} for fixture", input_surface="tui")
        assert not script.result(name).is_error and len(native_requests) == 1
        store.set_enabled(provider, False)

        async def assert_refused():
            script.calls.append((name, {"query": "fixture"}))
            await session.prompt(f"Search my {label} for fixture", input_surface="tui")
            refused = script.result(name)
            assert (refused.is_error, len(native_requests)) == (True, 1)
            assert "disabled" in refused.text and "settings" in refused.text.casefold()

        await assert_refused()  # inventory has not been refreshed yet
        assert manager.native_plugin_mount(provider) == "disabled"
        assert not manager.get_server_tools(provider)
        # A caller can hold a tool acquired before the inventory was updated.
        session.set_fallback_tool_resolver(lambda called: captured if called == name else None)
        await assert_refused()


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_state", ["disabled", "revoked", "connected"])
async def test_oauth_race_preserves_the_matching_row_bytes(tmp_path, monkeypatch, stored_state):
    from local_operator.plugins.accounts import upsert_plugin_account

    root = tmp_path / "config"
    fake = Provider(MICROSOFT, mode="wait")
    fake.install(monkeypatch)

    def original_record():
        with sqlite3.connect(root / "auth.db") as db:
            return db.execute(
                "SELECT * FROM auth_credentials WHERE provider = ?",
                (MICROSOFT_365_AUTH_PROVIDER,),
            ).fetchall()

    async with owner_session(tmp_path) as (session, script, _, _):
        script.calls.append(("plugins", {"op": "connect", "plugin": MICROSOFT}))
        task = asyncio.create_task(session.prompt("Connect my Outlook", input_surface="tui"))
        try:
            await asyncio.wait_for(script.browser_pending.wait(), 5)
            auth = open_plugin_auth_store(config_root=root)
            assert auth is not None
            summary = upsert_plugin_account(
                MICROSOFT,
                {
                    "account_id": f"{MICROSOFT_PERSONAL_TENANT_ID}:{fake.subject}",
                    "access": "older-synthetic-bearer",
                    "refresh": "older-synthetic-refresh",
                    "bundles": ["mail_read_draft"],
                },
                auth_store=auth,
            )
            if stored_state == "disabled":
                auth.disable_credential(summary.credential_id, "logged-out")
            elif stored_state == "revoked":
                assert auth._mark_grant_dead(
                    summary.credential_id, rejected_refresh_token="older-synthetic-refresh"
                )
            before = original_record()
            assert len(before) == 1
            await _complete_pending_oauth(fake)
            await asyncio.wait_for(task, 5)
            assert original_record() == before
            assert script.details()["existing_account"] is True
            assert script.details()["account_state"] == (
                "needs_reauth" if stored_state == "revoked" else stored_state
            )
            if stored_state != "connected":
                assert script.details()["state"] == "needs_oauth"
                assert not (root / "plugins.json").exists()
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


def test_plugin_writers_merge_against_the_committed_document(tmp_path, monkeypatch):
    root = tmp_path / "config"
    migration_store = PluginStore(root)
    settings_store = PluginStore(root)
    at_replace = threading.Event()
    contending = threading.Event()
    release = threading.Event()
    save = migration_store._save_document

    def pause_replace(document):
        at_replace.set()
        assert release.wait(5)
        return save(document)

    def write_settings():
        try:
            # The actual provenance write holds the same cross-process lock
            # that settings and onboarding use, even before atomic replace.
            with pytest.raises(ConfigWriteLockTimeout), config_write_lock(root, wait=0):
                pass
        finally:
            contending.set()
        return settings_store.set_enabled(MICROSOFT, False)

    monkeypatch.setattr(migration_store, "_save_document", pause_replace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        provenance = McpServerProvenance(plugin_id="catalog-entry")
        first = pool.submit(migration_store.record_mcp_provenance, "server", provenance)
        try:
            assert at_replace.wait(5)
            second = pool.submit(write_settings)
            assert contending.wait(5)
        finally:
            release.set()
        first.result(timeout=5)
        assert second.result(timeout=5).enabled is False
    state = migration_store.load_state(strict=True)
    assert not state.builtins[MICROSOFT].enabled
    assert state.mcp_provenance == {"server": provenance}

    # Changing an independent safety setting is not an explicit disable.
    baseline = state.builtins[MICROSOFT]
    settings_store.update_settings(MICROSOFT, confirm_before_send=True)
    assert settings_store.enable_builtin_for_setup(MICROSOFT, baseline=baseline) == (True, True)
    committed = settings_store.load_state(strict=True)
    assert committed.builtins[MICROSOFT].confirm_before_send
    assert committed.mcp_provenance == {"server": provenance}


def test_add_only_identity_decision_serializes_two_sqlite_connections(tmp_path):
    path = tmp_path / "auth.db"
    first, second = AuthStore(path), AuthStore(path)
    validating = threading.Event()
    second_started = threading.Event()
    release = threading.Event()
    credential = {"type": "oauth", "account_id": "verified-subject", "access": "test-first"}

    def validate_first():
        validating.set()
        assert release.wait(5)

    def insert_second():
        second_started.set()
        return second.add_plugin_oauth_credential(
            MICROSOFT_365_AUTH_PROVIDER,
            {**credential, "access": "test-second"},
            validate_new=lambda: pytest.fail("a losing identity must not validate a replacement"),
        )

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(
                first.add_plugin_oauth_credential,
                MICROSOFT_365_AUTH_PROVIDER,
                credential,
                validate_new=validate_first,
            )
            try:
                assert validating.wait(5)
                b = pool.submit(insert_second)
                assert second_started.wait(5)
            finally:
                release.set()
            row, added = a.result(timeout=5)
            same_row, matched_new = b.result(timeout=5)
            assert added and not matched_new
            from local_operator.plugins.token_seal import unseal_plugin_tokens

            assert row == same_row
            assert "access" not in row.data
            assert unseal_plugin_tokens(row.data, tmp_path)["access"] == "test-first"
            assert first.list_credentials(MICROSOFT_365_AUTH_PROVIDER) == [row]
    finally:
        first.close()
        second.close()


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
        assert script.details()["state"] == "shadowed"
        assert config.read_text() == raw and not fake.calls and not fake.browser_urls
        assert not (tmp_path / "config" / "plugins.json").exists()
        assert not manager.get_server_tools(GOOGLE)
        assert manager.native_plugin_mount(MICROSOFT) == "available"


@pytest.mark.asyncio
@pytest.mark.parametrize("parent, enabled", [("other", None), ("", ["read"])])
async def test_plugins_respects_delegation_and_declared_inventory(tmp_path, parent, enabled):
    async with owner_session(tmp_path, parent=parent, enabled=enabled) as (session, _, _, _):
        assert "plugins" not in {tool.name for tool in session._tools}
        assert "Unknown tool" in (session._skill_resolver("tool://plugins") or "")


@pytest.mark.asyncio
async def test_setup_guide_offline_and_not_for_reads_sends_or_reauth():
    guide = next(g for g in discover_guides() if g.name == "plugins")
    assert "Google Workspace" in guide.description and "Microsoft 365" in guide.description
    assert "tool://plugins" in (make_guide_resolver({"plugins": guide})("guide://plugins") or "")
    for index, (query, expected) in enumerate(
        [
            ("Can you set up my Gmail?", True),
            ("Hey, can you connect my Gmail?", True),
            ("Connect to my Gmail inbox", True),
            ("setup my gmail", True),
            ("Connect my Outlook email", True),
            ("Connect my Outlook mail integration", True),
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


_GCLOUD_DRAFT = "Set up Google Cloud CLI for me"
_GCLOUD_GUIDE = "guide://gcloud-setup"
_GCLOUD_HINT = "- gcloud-setup: "


@pytest.mark.parametrize(
    "text, expected",
    [
        (_GCLOUD_DRAFT, True),
        ("Could you please set up the Google Cloud CLI?", True),
        ("Set up gcloud CLI locally", True),
        ("Install gcloud and sign me in", True),
        ("Sign me into gcloud", True),
        ("Install gcloud", False),
        ("How do I set up gcloud?", False),
        ("'Set up Google Cloud CLI for me'", False),
        ("Don't set up gcloud", False),
        ("Set up gcloud, but do not sign in yet", False),
        ("Set up gcloud and update ADC", False),
        ("Set up Gmail for me", False),
        ("Set up my Google Workspace account", False),
    ],
)
def test_gcloud_setup_recognizes_only_affirmative_cloud_cli_requests(text, expected):
    from local_operator.classification.gcloud_setup import requested_gcloud_setup
    from local_operator.classification.plugin_setup import requested_plugin_setup

    assert requested_gcloud_setup(text) is expected
    if expected:
        assert requested_plugin_setup(text) == {}  # not native mail consent


@asynccontextmanager
async def _gcloud_session(tmp_path, monkeypatch, *, resume=None, **session_kwargs):
    from local_operator.skills import api as skills_api

    # A harness scratch tree can sit below the operator's real home. Restrict
    # skill discovery's ancestor walk without making the Session a confined run.
    skill_roots = skills_api.default_skill_roots
    root = tmp_path / "config"
    project = tmp_path / "project"
    project.mkdir(exist_ok=True)
    script = Script()
    with monkeypatch.context() as patch:
        patch.setattr(
            skills_api,
            "default_skill_roots",
            lambda cwd, *, boundary=None: skill_roots(cwd, boundary=boundary or tmp_path),
        )
        args = _script_factory(patch, script, **session_kwargs)
        args.resume = resume
        session = await factory.create_session(
            args,
            ConfigManager(root),
            AgentRegistry(root),
            cwd=str(project),
            owner_prompt_consent=True,
            local_plugin_setup_host=True,
        )
        assert isinstance(session, Session)
        try:
            assert session._config_dir == root
            assert session._transcript.directory.parent == root / "sessions"
            session.subscribe(script.event)
            yield session, script
        finally:
            await session.dispose()


def _turn_requests(script: Script, after: int = 0) -> list[ChatRequest]:
    requests = [request for request in script.requests[after:] if request.purpose == "turn"]
    assert requests, "the real loop must dispatch a model turn"
    return requests


def _assert_gcloud_hint(request: ChatRequest, *, expected: bool) -> None:
    # A fresh snapshot can retract a pin while the provider still replays it
    # in a frozen prefix or historical session-state delta. Inspect both wires.
    assert all(_GCLOUD_HINT not in block for block in request.system_blocks)
    hints = [row for row in request.messages if _GCLOUD_HINT in row.text]
    if expected:
        assert hints == [request.messages[-1]] and hints[0]._ephemeral
    else:
        assert not hints


def _assert_no_gcloud_hint_in_journal(session: Session) -> None:
    path = session._transcript.directory / "transcript.jsonl"
    assert _GCLOUD_HINT not in path.read_text(encoding="utf-8")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "origin",
    [
        "desktop",
        "tui",
        "mobile",
        "remote",
        "relayed",
        "injected",
        "delegated",
        "child",
        "job",
        "ssh",
        "workstream",
        "registry-only",
        "unrelated-lineage",
        "damaged-lineage",
        "invalid-lineage-row",
        "unreadable-lineage",
        "empty-origin",
    ],
)
async def test_gcloud_guide_pin_requires_current_local_operator(tmp_path, monkeypatch, origin):
    from local_operator.guardrails.provenance import lineage_path, record_lineage
    from local_operator.resume import ORIGIN_AGENT_WORKSTREAM, mark_session_origin

    root = tmp_path / "config"
    registry = lineage_path(root)
    shape = {"child": {"parent_session_id": "f01d"}, "job": {"job_id": "scheduled-fixture"}}
    async with _gcloud_session(tmp_path, monkeypatch, **shape.get(origin, {})) as (session, script):
        if origin == "ssh":
            monkeypatch.setenv("SSH_TTY", "/dev/pts/99")
        if origin == "workstream":
            mark_session_origin(
                session._transcript.directory,
                ORIGIN_AGENT_WORKSTREAM,
                opened_by={"session": "f01d"},
            )
        if origin in {"registry-only", "unrelated-lineage", "damaged-lineage"}:
            # No origin sidecar: the registry alone must veto an agent opener,
            # even when a torn write means its row cannot be parsed anymore.
            child = "f02d" if origin == "unrelated-lineage" else session._session_id
            record_lineage(child, origin=ORIGIN_AGENT_WORKSTREAM, opener="f01d", state_root=root)
            if origin == "damaged-lineage":
                registry.write_bytes(registry.read_bytes()[:-2])
        if origin == "invalid-lineage-row":
            registry.parent.mkdir(parents=True, exist_ok=True)
            registry.write_text('{"child":"f01d"}\n', encoding="utf-8")
        if origin == "unreadable-lineage":
            registry.mkdir(parents=True)  # A path exists but cannot be read as a registry file.
        if origin == "empty-origin":
            (session._transcript.directory / "origin.json").write_text("{}", encoding="utf-8")
        if origin == "desktop":
            assert not registry.exists()  # A genuine owner does not need a registry file.
            script.calls.append(("read", {"path": _GCLOUD_GUIDE}))
        message_id = "test-gcloud-input"
        if origin == "delegated":
            session.expect_delegated_prompt(message_id, DelegatedInput())
        surface = origin if origin in {"desktop", "tui", "mobile", "remote"} else "desktop"
        await session.prompt(
            _GCLOUD_DRAFT,
            message_id=message_id,
            input_surface=surface,
            owner_typed=origin != "relayed",
            harness_injected=origin == "injected",
        )
        for request in _turn_requests(script):
            _assert_gcloud_hint(request, expected=origin in {"desktop", "tui", "unrelated-lineage"})
            knowledge = [
                row.text for row in request.messages if row.text.startswith("[session-state]")
            ]
            assert "guide://plugins" not in "\n".join(request.system_blocks[3:] + knowledge)
        _assert_no_gcloud_hint_in_journal(session)
        assert not (root / "plugins.json").exists()
        if origin == "desktop":
            guide = script.result("read").text
            assert "brew install --cask gcloud-cli" in guide
            assert "Python virtual environment under `~/.config/gcloud`" in guide
            assert "gcloud auth login --brief --no-activate" in guide
            assert "secret_ref" in guide and "guide://mcp" in guide


@pytest.mark.asyncio
async def test_dictated_gcloud_setup_keeps_the_voice_note(tmp_path, monkeypatch):
    from local_operator.voice import slot as voice_slot
    from local_operator.voice.summary_note import VOICE_SUMMARY_NOTE

    async with _gcloud_session(tmp_path, monkeypatch) as (session, script):
        voice_slot.enable(session._config_dir, session._session_id)
        # Exercise the composed context both before and after a tool call,
        # without running gcloud or opening a consent flow.
        script.calls.append(("read", {"path": _GCLOUD_GUIDE}))
        await session.prompt(
            _GCLOUD_DRAFT, input_surface="desktop", input_mode="dictated", input_path="qwen_s2s"
        )
        initial, after_read = _turn_requests(script)
        for request in (initial, after_read):
            cloud, spoken = request.messages[-2:]
            assert spoken.text == VOICE_SUMMARY_NOTE
            assert _GCLOUD_HINT in cloud.text
            assert all(row.role == "user" and row._ephemeral for row in (cloud, spoken))
            system = "\n".join(request.system_blocks)
            assert _GCLOUD_HINT not in system
            assert VOICE_SUMMARY_NOTE not in system
        journal = (session._transcript.directory / "transcript.jsonl").read_text(encoding="utf-8")
        assert _GCLOUD_DRAFT in journal
        assert _GCLOUD_HINT not in journal
        assert VOICE_SUMMARY_NOTE not in journal


@pytest.mark.asyncio
@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
async def test_gcloud_hint_never_replays_after_the_owner_turn(tmp_path, monkeypatch, warm):
    async with _gcloud_session(tmp_path, monkeypatch) as (session, script):
        if warm:
            await session.prompt("Say hello.", input_surface="tui")
            for request in _turn_requests(script):
                _assert_gcloud_hint(request, expected=False)
            assert session._transcript.latest_custom("system_prefix") is not None
        sent = len(script.requests)
        await session.prompt(_GCLOUD_DRAFT, input_surface="tui")
        for request in _turn_requests(script, sent):
            _assert_gcloud_hint(request, expected=True)
        _assert_no_gcloud_hint_in_journal(session)

        for text, surface, owner_typed in (
            ("Stop. Do not sign in.", "desktop", True),
            ("Tell me about a different topic.", "desktop", True),
            (_GCLOUD_DRAFT, "mobile", False),
            (_GCLOUD_DRAFT, "remote", False),
        ):
            sent = len(script.requests)
            await session.prompt(text, input_surface=surface, owner_typed=owner_typed)
            for request in _turn_requests(script, sent):
                _assert_gcloud_hint(request, expected=False)
        _assert_no_gcloud_hint_in_journal(session)
        session_id = session._session_id

    async with _gcloud_session(tmp_path, monkeypatch, resume=session_id) as (session, script):
        await session.prompt("What was the last task?", input_surface="remote", owner_typed=False)
        for request in _turn_requests(script):
            # This is a replay of the eligible input, not a new empty session.
            assert any(row.text == _GCLOUD_DRAFT for row in request.messages)
            _assert_gcloud_hint(request, expected=False)
        _assert_no_gcloud_hint_in_journal(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("steer_kind", ["cancel", "local-setup", "mobile-setup"])
async def test_gcloud_hint_follows_current_owner_steer(tmp_path, monkeypatch, steer_kind):
    async with _gcloud_session(tmp_path, monkeypatch) as (session, script):
        other = "Do not sign in. Tell me about the plugin directory."
        start = other if steer_kind == "local-setup" else _GCLOUD_DRAFT
        steer = other if steer_kind == "cancel" else _GCLOUD_DRAFT
        surface = "mobile" if steer_kind == "mobile-setup" else "desktop"
        steer_id = "cloud-setup-steer"
        script.calls.append(("read", {"path": "guide://plugins"}))

        def steer_after_read(event):
            if isinstance(event, ToolExecutionEndEvent) and event.tool_name == "read":
                session.steer(
                    steer,
                    message_id=steer_id,
                    input_surface=surface,
                    owner_typed=surface == "desktop",
                )

        session.subscribe(steer_after_read)
        await session.prompt(start, input_surface="desktop")
        initial, redirected = _turn_requests(script)
        # The mobile steer repeats the same words; prove its new row arrived.
        assert any(row.id == steer_id and row.text == steer for row in redirected.messages)
        _assert_gcloud_hint(initial, expected=start == _GCLOUD_DRAFT)
        _assert_gcloud_hint(redirected, expected=steer_kind == "local-setup")
        _assert_no_gcloud_hint_in_journal(session)
