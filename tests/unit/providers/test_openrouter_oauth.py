"""OpenRouter OAuth PKCE flow, multi-login storage, resolution, and key checks.

All HTTP to OpenRouter runs over ``httpx.MockTransport`` with synthetic keys;
loopback integration tests bind real ephemeral TCP listeners on ``127.0.0.1``
and speak HTTP over real sockets to exercise ``OAuthCallbackFlow`` end-to-end.
Never touches the operator's HOME/config or spawns a real browser.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import socket
import urllib.parse
from pathlib import Path
from typing import Any, Iterator

import httpx
import pytest

import local_operator
from local_operator.harness.types import AbortSignal
from local_operator.model.configure import validate_model
from local_operator.providers import key_check
from local_operator.providers.auth_cli import format_logins
from local_operator.providers.auth_store import AuthStore, credential_identity
from local_operator.providers.controller import ProviderController
from local_operator.providers.oauth.callback_server import (
    LoginCallbacks,
    LoginCancelledError,
    LoginDeniedError,
    LoginError,
)
from local_operator.providers.oauth.openrouter import (
    AUTHORIZE_URL,
    PUBLIC_CALLBACK_URL,
    TOKEN_URL,
    OpenRouterOAuthFlow,
    login_openrouter,
)
from local_operator.providers.oauth.pkce import create_pkce_challenge
from local_operator.providers.openrouter_attribution import OPENROUTER_APP_TITLE
from local_operator.providers.registry import (
    API_ONLY_PROVIDER_IDS,
    credential_provider_id,
    get_provider_definition,
    provider_env_key,
    resolve_env_key,
)
from local_operator.providers.usage import usage_kinds

WORKTREE_ROOT = str(Path(__file__).resolve().parents[3])

KEY_A = "sk-" + "or-v1-" + "aaaa1111222233334444555566667777888899990000aaaabbbbcccc"
KEY_A2 = "sk-" + "or-v1-" + "aaaa222233334444555566667777888899990000aaaabbbbccccdddd"
KEY_B = "sk-" + "or-v1-" + "bbbb1111222233334444555566667777888899990000aaaabbbbcccc"
KEY_PASTED = "sk-" + "or-v1-" + "cccc1111222233334444555566667777888899990000aaaabbbbcccc"
VERIFIER_PLACEHOLDER = "test-verifier"  # noqa: S105 — synthetic non-secret fixture token


@pytest.fixture(autouse=True)
def _assert_worktree_import() -> None:
    assert str(Path(local_operator.__file__).resolve()).startswith(WORKTREE_ROOT)


@pytest.fixture()
def env_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "cfg"
    root.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    for var in ("OPENROUTER_API_KEY", "OPENROUTER_API_BASE", "OPENROUTER_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    return root


@pytest.fixture()
def store(env_root: Path) -> Iterator[AuthStore]:
    s = AuthStore(db_path=env_root / "auth.db", config_dir=env_root)
    yield s
    s.close()


def _oauth_creds(key: str, user_id: str | None = "user_1") -> dict[str, Any]:
    return {
        "type": "oauth",
        "access": key,
        "expires": None,
        "account_id": user_id,
        "authorized_at": 1_700_000_000_000,
    }


def _query(url: str) -> dict[str, list[str]]:
    return urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)


def _assert_port_rebindable(port: int) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
    finally:
        sock.close()


async def _tcp_get(port: int, path_and_query: str) -> tuple[int, str]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(
            f"GET {path_and_query} HTTP/1.1\r\n"
            f"Host: localhost:{port}\r\n"
            "Connection: close\r\n\r\n".encode("latin-1")
        )
        await writer.drain()
        raw = await asyncio.wait_for(reader.read(), timeout=5.0)
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass
    head, _, body = raw.partition(b"\r\n\r\n")
    status = int(head.split(b" ")[1])
    return status, body.decode("utf-8", "replace")


# ---------------------------------------------------------------------------
# 1. Authorization URL contract (loopback vs headless manual-only)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_loopback_authorize_url_bridge_port_pkce_and_no_limit() -> None:
    flow = OpenRouterOAuthFlow(LoginCallbacks(), manual_input_only=False)
    assert flow.options.timeout_seconds == 570.0
    assert flow.options.callback_hostname == "localhost"
    url = await flow.generate_auth_url("state-xyz", "http://localhost:54321/callback")
    assert url.startswith(AUTHORIZE_URL + "?")
    q = _query(url)
    assert q["callback_url"] == [f"{PUBLIC_CALLBACK_URL}?port=54321"]
    # Inner callback query preserves port as a real query param after decoding.
    cb_parts = urllib.parse.urlsplit(q["callback_url"][0])
    assert cb_parts.scheme == "https" and cb_parts.hostname == "local-operator.com"
    assert cb_parts.path == "/oauth/openrouter"
    assert urllib.parse.parse_qs(cb_parts.query) == {"port": ["54321"]}
    assert q["state"] == ["state-xyz"]
    assert q["code_challenge_method"] == ["S256"]
    assert q["key_label"] == [OPENROUTER_APP_TITLE] == ["Local Operator"]
    assert flow._code_verifier is not None
    assert q["code_challenge"] == [create_pkce_challenge(flow._code_verifier)]
    assert "limit" not in q and "expiration" not in q
    assert "redirect_uri" not in q
    assert "code_verifier" not in q and flow._code_verifier not in url


@pytest.mark.asyncio
async def test_manual_authorize_url_never_omits_callback_and_has_no_port() -> None:
    flow = OpenRouterOAuthFlow(LoginCallbacks(), manual_input_only=True)
    assert flow.options.manual_input_only is True
    assert flow.options.timeout_seconds == 570.0
    assert flow.options.preferred_port == 0
    assert flow.options.allow_port_fallback is True
    assert flow.options.callback_hostname == "localhost"
    assert flow.options.callback_path == "/callback"

    url = await flow.generate_auth_url("state-headless", "http://localhost:0/callback")
    q = _query(url)
    assert q["callback_url"] == [PUBLIC_CALLBACK_URL]
    # NEVER the default `?port=` param in headless mode — bridge renders code.
    assert "port" not in urllib.parse.parse_qs(urllib.parse.urlsplit(q["callback_url"][0]).query)
    assert q["state"] == ["state-headless"]
    assert q["code_challenge_method"] == ["S256"]
    assert q["key_label"] == ["Local Operator"]
    verifier = flow._code_verifier
    assert verifier is not None
    assert q["code_challenge"] == [create_pkce_challenge(verifier)]
    assert "limit" not in q and "expiration" not in q
    assert verifier not in url


@pytest.mark.asyncio
async def test_loopback_authorize_url_rejects_unbound_port() -> None:
    flow = OpenRouterOAuthFlow(LoginCallbacks(), manual_input_only=False)
    with pytest.raises(LoginError):
        await flow.generate_auth_url("s", "http://localhost:0/callback")


# ---------------------------------------------------------------------------
# 2. Exchange POST shape, credentials mapping, failures, secret hygiene
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_exchange_token_post_body_headers_and_success_shape() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"key": KEY_A, "user_id": "user_2abc"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with client:
        flow = OpenRouterOAuthFlow(LoginCallbacks(), http_client=client)
        auth_url = await flow.generate_auth_url("s1", "http://localhost:1234/callback")
        verifier = flow._code_verifier
        assert verifier
        creds = await flow.exchange_token("code-abc", "s1", "http://localhost:1234/callback")

    assert len(seen) == 1  # user_id present -> no extra /key round-trip
    req = seen[0]
    assert req.method == "POST" and str(req.url) == TOKEN_URL
    assert req.headers.get("content-type") == "application/json"
    assert "authorization" not in req.headers
    body = json.loads(req.content)
    assert body == {
        "code": "code-abc",
        "code_verifier": verifier,
        "code_challenge_method": "S256",
    }
    # Verifier on the wire matches the S256 challenge we advertised.
    assert create_pkce_challenge(body["code_verifier"]) == _query(auth_url)["code_challenge"][0]

    assert creds["type"] == "oauth"
    assert creds["access"] == KEY_A
    assert creds["expires"] is None
    assert creds["account_id"] == "user_2abc"
    assert isinstance(creds["authorized_at"], int)
    assert "refresh" not in creds and "org_id" not in creds and "email" not in creds


@pytest.mark.asyncio
async def test_exchange_missing_user_id_enriches_from_key_endpoint_creator_user_id() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == TOKEN_URL:
            return httpx.Response(200, json={"key": KEY_A, "user_id": None})
        assert str(request.url) == "https://openrouter.ai/api/v1/key"
        assert request.headers.get("authorization") == f"Bearer {KEY_A}"
        return httpx.Response(
            200,
            json={"data": {"creator_user_id": "user_from_key_meta", "organization_id": "org_x"}},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with client:
        flow = OpenRouterOAuthFlow(http_client=client)
        await flow.generate_auth_url("s", "http://localhost:1111/callback")
        creds = await flow.exchange_token("c", "s", "http://localhost:1111/callback")
    assert creds["account_id"] == "user_from_key_meta"
    assert "org_id" not in creds


@pytest.mark.asyncio
async def test_exchange_missing_user_id_fallback_hash_never_fails_login_or_leaks_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == TOKEN_URL:
            return httpx.Response(200, json={"key": KEY_A, "user_id": None})
        raise httpx.ConnectError("metadata endpoint unreachable")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with client:
        flow = OpenRouterOAuthFlow(http_client=client)
        await flow.generate_auth_url("s", "http://localhost:1111/callback")
        creds = await flow.exchange_token("c", "s", "http://localhost:1111/callback")
    expected = hashlib.sha256(KEY_A.encode("utf-8")).hexdigest()[:24]
    assert creds["account_id"] == expected
    assert KEY_A not in creds["account_id"] and "sk-or" not in creds["account_id"]
    assert creds["access"] == KEY_A and creds["type"] == "oauth" and creds["expires"] is None


@pytest.mark.parametrize(
    "response_factory",
    [
        lambda: httpx.Response(400, json={"error": {"message": "Invalid code", "code": 400}}),
        lambda: httpx.Response(403, json={"error": {"message": "Invalid code or code_verifier"}}),
        lambda: httpx.Response(405, json={"error": {"message": "Method Not Allowed"}}),
        lambda: httpx.Response(500, json={"error": {"message": "upstream key leak KEY_A"}}),
        lambda: httpx.Response(200, content=b"<html>not json</html>"),
        lambda: httpx.Response(200, json={"key": KEY_A, "user_id": "u"}).__class__(
            200, json={"user_id": "u"}
        ),
        lambda: httpx.Response(200, json={"key": "   "}),
        lambda: (_ for _ in ()).throw(httpx.ConnectError("connection refused")),
        lambda: (_ for _ in ()).throw(httpx.ReadTimeout("timed out")),
    ],
    ids=[
        "400",
        "403",
        "405",
        "500",
        "non-json",
        "missing-key",
        "blank-key",
        "connect-error",
        "timeout",
    ],
)
@pytest.mark.asyncio
async def test_exchange_failures_raise_login_error_never_denied_or_secret_leak(
    response_factory: Any, caplog: pytest.LogCaptureFixture
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        result = response_factory()
        assert isinstance(result, httpx.Response)
        return result

    # Some factories throw instead of returning Response.
    def safe_handler(request: httpx.Request) -> httpx.Response:
        try:
            return handler(request)
        except httpx.HTTPError as exc:
            raise exc

    client = httpx.AsyncClient(transport=httpx.MockTransport(safe_handler))
    async with client:
        flow = OpenRouterOAuthFlow(http_client=client)
        await flow.generate_auth_url("s", "http://localhost:1111/callback")
        verifier = flow._code_verifier or ""
        with caplog.at_level(logging.DEBUG), pytest.raises(LoginError) as exc_info:
            await flow.exchange_token("secret-code-value", "s", "http://localhost:1111/callback")

    exc = exc_info.value
    # Must NOT render as user cancellation / denial or look like Ctrl+C.
    assert type(exc) is LoginError
    assert not isinstance(exc, (LoginDeniedError, LoginCancelledError))
    for secret in (verifier, "secret-code-value", KEY_A):
        assert secret not in str(exc)
        assert secret not in caplog.text


# ---------------------------------------------------------------------------
# 3. Real loopback integration over TCP + CSRF + cancellation + port release
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_real_loopback_login_stores_in_auth_store_and_releases_port(
    store: AuthStore,
) -> None:
    opened_urls: list[str] = []
    exchange_bodies: list[dict[str, Any]] = []
    callback_tasks: list[asyncio.Task[Any]] = []

    def exchange_handler(request: httpx.Request) -> httpx.Response:
        exchange_bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"key": KEY_A, "user_id": "user_loop_1"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(exchange_handler))

    def fake_browser(url: str) -> None:
        opened_urls.append(url)
        q = _query(url)
        port = int(
            urllib.parse.parse_qs(urllib.parse.urlsplit(q["callback_url"][0]).query)["port"][0]
        )
        state = q["state"][0]
        cb_path = f"/callback?code=browser-code-1&state={urllib.parse.quote(state)}"
        callback_tasks.append(asyncio.create_task(_tcp_get(port, cb_path)))

    async with client:
        creds = await login_openrouter(
            LoginCallbacks(),
            open_browser=fake_browser,
            http_client=client,
            manual_input_only=False,
        )
        if callback_tasks:
            status, html = await callback_tasks[0]
            assert status == 200
            assert "Authorization complete" in html

    # Port was real (not 0), closed in finally, and immediately rebindable.
    assert len(opened_urls) == 1
    callback_url = _query(opened_urls[0])["callback_url"][0]
    bound_port = int(urllib.parse.parse_qs(urllib.parse.urlsplit(callback_url).query)["port"][0])
    assert 1 <= bound_port <= 65535
    _assert_port_rebindable(bound_port)

    assert exchange_bodies[0]["code"] == "browser-code-1"
    assert (
        create_pkce_challenge(exchange_bodies[0]["code_verifier"])
        == _query(opened_urls[0])["code_challenge"][0]
    )

    row = store.upsert_credential("openrouter", creds)
    assert row.credential_type == "oauth"
    assert row.identity_key == "user_loop_1"
    assert await store.get_api_key("openrouter") == KEY_A


@pytest.mark.asyncio
async def test_loopback_flow_does_not_race_manual_prompt() -> None:
    manual_calls: list[int] = []
    statuses: list[int] = []

    def exchange_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"key": KEY_B, "user_id": "user_loop_2"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(exchange_handler))

    def on_manual() -> str:
        manual_calls.append(1)
        return "wrong-prompt-code"

    def fake_browser(url: str) -> None:
        q = _query(url)
        port = int(
            urllib.parse.parse_qs(urllib.parse.urlsplit(q["callback_url"][0]).query)["port"][0]
        )
        state = q["state"][0]

        async def deliver() -> None:
            st, _ = await _tcp_get(port, f"/callback?code=cb-only&state={state}")
            statuses.append(st)

        asyncio.create_task(deliver())

    callbacks = LoginCallbacks(on_manual_code_input=on_manual)
    async with client:
        creds = await login_openrouter(
            callbacks,
            open_browser=fake_browser,
            http_client=client,
            manual_input_only=False,
        )
        for _ in range(50):
            if statuses:
                break
            await asyncio.sleep(0.02)
    assert creds["access"] == KEY_B
    assert manual_calls == [], "loopback login must not race a paste prompt"
    assert statuses == [200]


@pytest.mark.asyncio
async def test_loopback_rejects_forged_state_and_releases_port() -> None:
    flow_ref: list[OpenRouterOAuthFlow] = []
    forged_tasks: list[asyncio.Task[Any]] = []
    bound_ports: list[int] = []

    def exchange_handler(_request: httpx.Request) -> httpx.Response:
        pytest.fail("forged state must never reach token exchange")

    client = httpx.AsyncClient(transport=httpx.MockTransport(exchange_handler))

    def fake_browser(_url: str) -> None:
        flow = flow_ref[0]
        port = flow.bound_port
        assert port is not None
        bound_ports.append(port)
        forged_tasks.append(asyncio.create_task(_tcp_get(port, "/callback?code=x&state=forged")))

    flow = OpenRouterOAuthFlow(LoginCallbacks(), open_browser=fake_browser, http_client=client)
    flow_ref.append(flow)
    async with client:
        with pytest.raises(LoginError) as exc_info:
            await flow.run()
    assert "state mismatch" in str(exc_info.value).lower()
    if forged_tasks:
        st, _ = await forged_tasks[0]
        assert st == 200
    assert flow._server is None
    assert bound_ports
    _assert_port_rebindable(bound_ports[0])


@pytest.mark.asyncio
async def test_abort_signal_cancels_loopback_mid_wait_and_releases_port() -> None:
    flow_ref: list[OpenRouterOAuthFlow] = []
    signal = AbortSignal()

    flow = OpenRouterOAuthFlow(LoginCallbacks(), open_browser=lambda _u: None, signal=signal)
    flow_ref.append(flow)
    task = asyncio.create_task(flow.run())
    for _ in range(100):
        if flow.bound_port is not None and flow._captured is not None:
            break
        await asyncio.sleep(0.01)
    port = flow.bound_port
    assert port is not None and port > 0

    signal.abort("user pressed escape")
    with pytest.raises(LoginCancelledError):
        await asyncio.wait_for(task, timeout=3.0)
    assert flow._server is None
    _assert_port_rebindable(port)


# ---------------------------------------------------------------------------
# 4. Headless / manual_input_only real OAuthCallbackFlow runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("paste_kind", ["bare_code", "full_bridge_url"])
@pytest.mark.asyncio
async def test_headless_manual_input_only_paste_shapes_succeed_without_browser(
    paste_kind: str,
) -> None:
    seen_urls: list[str] = []
    opened: list[str] = []
    bodies: list[dict[str, Any]] = []

    def exchange_handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"key": KEY_A, "user_id": "user_headless"})

    def on_auth_url(url: str, instructions: str | None = None) -> None:
        seen_urls.append(url)

    def on_manual() -> str:
        auth_url = seen_urls[-1]
        st = _query(auth_url)["state"][0]
        if paste_kind == "bare_code":
            return "manual-code-77"
        return f"{PUBLIC_CALLBACK_URL}?code=manual-code-77&state={urllib.parse.quote(st)}"

    client = httpx.AsyncClient(transport=httpx.MockTransport(exchange_handler))
    callbacks = LoginCallbacks(on_auth_url=on_auth_url, on_manual_code_input=on_manual)
    async with client:
        creds = await login_openrouter(
            callbacks,
            open_browser=opened.append,
            http_client=client,
            manual_input_only=True,
        )

    assert opened == [], "manual_input_only must never open a browser"
    assert creds["type"] == "oauth" and creds["access"] == KEY_A
    assert creds["account_id"] == "user_headless" and creds["expires"] is None
    assert len(bodies) == 1
    assert bodies[0]["code"] == "manual-code-77"
    assert bodies[0]["code_challenge_method"] == "S256"
    q = _query(seen_urls[0])
    assert q["callback_url"] == [PUBLIC_CALLBACK_URL]
    assert create_pkce_challenge(bodies[0]["code_verifier"]) == q["code_challenge"][0]


@pytest.mark.asyncio
async def test_login_openrouter_auto_selects_headless_on_ssh_and_cancels_on_empty_paste(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.providers import login_catalog

    monkeypatch.setattr(login_catalog, "headless_display", lambda: True)
    seen_urls: list[str] = []
    opened: list[str] = []

    def on_auth_url(url: str, instructions: str | None = None) -> None:
        seen_urls.append(url)

    # Non-interactive empty Enter (or EOF) must cancel immediately, never hang.
    async def on_manual_empty() -> str | None:
        return None

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: pytest.fail("no exchange on cancel"))
    )
    async with client:
        with pytest.raises(LoginCancelledError):
            await asyncio.wait_for(
                login_openrouter(
                    LoginCallbacks(on_auth_url=on_auth_url, on_manual_code_input=on_manual_empty),
                    open_browser=opened.append,
                    http_client=client,
                ),
                timeout=3.0,
            )
    assert opened == []
    q = _query(seen_urls[0])
    assert q["callback_url"] == [PUBLIC_CALLBACK_URL]
    assert "port" not in urllib.parse.parse_qs(urllib.parse.urlsplit(q["callback_url"][0]).query)


@pytest.mark.asyncio
async def test_login_openrouter_headless_without_prompt_fails_fast_with_remedy() -> None:
    with pytest.raises(LoginError, match="openrouter-key"):
        await login_openrouter(
            LoginCallbacks(),
            manual_input_only=True,
        )


# ---------------------------------------------------------------------------
# 5. Registry flavours, multi-account storage, cascade & env precedence
# ---------------------------------------------------------------------------


def test_registry_flavours_and_catalogue_alias_mapping() -> None:
    base = get_provider_definition("openrouter")
    assert base is not None
    assert base.name == "OpenRouter"
    assert base.env_keys == "OPENROUTER_API_KEY"
    assert base.base_url == "https://openrouter.ai/api/v1"
    assert base.login is not None and base.login_kind == "browser"
    assert base.callback_port == 0
    assert base.paste_code_flow is False
    assert base.paste_prompt_required is False
    assert base.accepts_paste_prompt is True  # headless manual prompt supported
    assert base.paste_is_api_key is False  # OAuth code is never key-checked
    assert base.refresh_token is None and base.revoke_token is None
    assert base.get_api_key is not None and base.get_api_key({"access": "k"}) == "k"
    assert "openrouter" in API_ONLY_PROVIDER_IDS

    flavour = get_provider_definition("openrouter-key")
    assert flavour is not None
    assert flavour.name == "OpenRouter (API key)"
    assert flavour.login_kind == "api_key"
    assert flavour.store_credentials_as == "openrouter"
    assert flavour.paste_is_api_key is True
    assert flavour.paste_prompt_required is True
    assert credential_provider_id("openrouter-key") == "openrouter"
    assert credential_provider_id("openrouter") == "openrouter"
    assert "openrouter-key" in API_ONLY_PROVIDER_IDS


def test_flavour_hidden_from_model_catalogue_and_usable_when_oauth(
    store: AuthStore, env_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.providers.registry import PROVIDER_REGISTRY

    # Base `openrouter` stays in the registry for models; flavour is a login alias.
    assert "openrouter" in [p.id for p in PROVIDER_REGISTRY]

    store.upsert_credential("openrouter", _oauth_creds(KEY_A, "user_oauth_only"))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert resolve_env_key("openrouter") is None
    ctrl = ProviderController(store, env_root)
    assert ctrl.has_any_credential("openrouter") is True
    usable = ctrl.usable_providers()
    persisted = ctrl.persisted_providers()
    assert usable is not None and "openrouter" in usable
    assert persisted is not None and "openrouter" in persisted
    # Once an openrouter OAuth row exists, `openrouter-key` is not a separate login.
    assert "openrouter-key" not in persisted
    assert ctrl.can_report_usage("openrouter") is True
    assert usage_kinds("openrouter") == (True, True)
    # requiredCredentials names the env var for store-name lookup, never blocks
    # store-backed model availability (same shape as `openai`).
    from local_operator.model.registry import SupportedHostingProviders
    from local_operator.providers.registry import credential_file_names

    assert "OPENROUTER_API_KEY" in credential_file_names("openrouter")
    detail = next(d for d in SupportedHostingProviders if d.id == "openrouter")
    assert detail.requiredCredentials == ["OPENROUTER_API_KEY"]
    assert "openrouter" in usable

    # Verify via initial_catalogue ids: no `openrouter-key` model namespace rows.
    entries = ctrl.initial_catalogue()
    cat_names: set[str] = set()
    for entry in entries:
        if isinstance(entry, dict):
            cat_names.update(str(entry.get(k) or "") for k in ("provider", "id"))
        else:
            cat_names.add(str(getattr(entry, "provider", "") or ""))
            cat_names.add(str(getattr(entry, "id", "") or ""))
    assert not any(name.startswith("openrouter-key") for name in cat_names)


def test_multi_account_coexistence_dedupe_login_status_and_pinning(
    store: AuthStore,
) -> None:
    r1 = store.upsert_credential("openrouter", _oauth_creds(KEY_A, "user_A"))
    r2 = store.upsert_credential("openrouter", _oauth_creds(KEY_B, "user_B"))
    # Exact row shape `ProviderController.login` writes for a `openrouter-key` paste.
    r3 = store.upsert_credential(
        "openrouter",
        {"type": "api_key", "key": KEY_PASTED, "source": "login"},
    )
    assert len({r1.id, r2.id, r3.id}) == 3
    assert len(store.list_credentials("openrouter")) == 3
    # Flavour id reads the same storage rows.
    assert len(store.list_credentials("openrouter-key")) == 3

    # Re-login of the SAME OpenRouter user updates its row in place (no 4th row).
    r1_again = store.upsert_credential("openrouter", _oauth_creds(KEY_A2, "user_A"))
    assert r1_again.id == r1.id
    assert len(store.list_credentials("openrouter")) == 3
    assert credential_identity(r1_again) == "user_A"
    assert credential_identity(r2) == "user_B"

    lines = format_logins(store)
    text = "\n".join(lines)
    assert "user_A" in text and "user_B" in text and "openrouter" in text
    for secret in (KEY_A, KEY_A2, KEY_B, KEY_PASTED):
        assert secret not in text, "login status must never print API keys"

    # `expires=None` never triggers refresh; refresh_token is None on definition.
    assert store._needs_refresh(r1_again.data) is False
    assert store._needs_refresh(r2.data) is False

    # Sticky pin API is shared across flavour/base spellings.
    store.pin_session_credential("openrouter", "sess-pin", r2.id)
    assert store.session_credential_id("openrouter", "sess-pin") == r2.id
    assert store.session_credential_id("openrouter-key", "sess-pin") == r2.id
    store.release_session_credential("openrouter", "sess-pin")
    assert store.session_credential_id("openrouter", "sess-pin") is None


@pytest.mark.asyncio
async def test_cascade_resolution_per_selected_account_and_env_precedence(
    store: AuthStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    r1 = store.upsert_credential("openrouter", _oauth_creds(KEY_A, "user_A"))
    r2 = store.upsert_credential("openrouter", _oauth_creds(KEY_B, "user_B"))

    # OAuth tier resolves one of the two OAuth keys (never crashes, never refresh).
    k0 = await store.get_api_key("openrouter")
    assert k0 in (KEY_A, KEY_B)

    # Exclude one row (the exact sibling-selection mechanism rotation uses)
    # and the other account's key is returned deterministically.
    assert await store.get_api_key("openrouter", exclude_credential_ids={r1.id}) == KEY_B
    assert await store.get_api_key("openrouter", exclude_credential_ids={r2.id}) == KEY_A

    # Account selection per session is sticky once resolved.
    s_first = await store.get_api_key("openrouter", session_id="session-sticky")
    assert s_first in (KEY_A, KEY_B)
    for _ in range(3):
        assert await store.get_api_key("openrouter", session_id="session-sticky") == s_first

    # Pasted `openrouter-key` row coexists; tier 3 OAuth outranks tier 4 login key.
    store.upsert_credential("openrouter", {"type": "api_key", "key": KEY_PASTED, "source": "login"})
    assert (
        await store.get_api_key("openrouter", exclude_credential_ids={r1.id, r2.id}) == KEY_PASTED
    )
    # Flavour id resolves through the SAME storage cascade (`openrouter-key` -> `openrouter`).
    assert (
        await store.get_api_key("openrouter-key", exclude_credential_ids={r1.id, r2.id})
        == KEY_PASTED
    )

    # Env precedence parity with Radient/OpenAI: stored OAuth (tier 3) and login
    # keys (tier 4) outrank env OPENROUTER_API_KEY (tier 5); env wins when no
    # stored rows exist. Env exports never write duplicate `api_key` rows.
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-env-key")
    assert resolve_env_key("openrouter") == "sk-or-env-key"
    assert provider_env_key("openrouter", base=store._config_dir) == "sk-or-env-key"
    assert await store.get_api_key("openrouter") in (KEY_A, KEY_B)
    assert (
        await store.get_api_key("openrouter", exclude_credential_ids={r1.id, r2.id}) == KEY_PASTED
    )

    # With stored rows excluded/removed, env key answers and never creates rows.
    before_rows = len(store.list_credentials("openrouter"))
    store_only_env = await store.get_api_key(
        "openrouter", exclude_credential_ids={r.id for r in store.list_credentials("openrouter")}
    )
    assert store_only_env == "sk-or-env-key"
    assert len(store.list_credentials("openrouter")) == before_rows

    # ensure_oauth_fresh returns the static key with zero refresh call.
    fresh = await store.ensure_oauth_fresh(r1.id)
    assert fresh is not None
    assert fresh["access"] == KEY_A and fresh["expires"] is None


# ---------------------------------------------------------------------------
# 6. Key-check validation (`/api/v1/key`, never public `/models`), model
#    validation, native web search, and imagegen resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("provider_id", ["openrouter", "openrouter-key"])
@pytest.mark.asyncio
async def test_key_check_uses_authenticated_key_endpoint_not_public_models(
    provider_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        assert request.url.path.endswith("/api/v1/key"), f"unexpected probe URL {request.url}"
        auth = request.headers.get("authorization", "")
        if auth == f"Bearer {KEY_A}":
            return httpx.Response(200, json={"data": {"limit": None, "usage": 1.0}})
        return httpx.Response(401, json={"error": {"message": "User not found.", "code": 401}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with client:
        good = await key_check.check_api_key(provider_id, KEY_A, client=client)
        bad = await key_check.check_api_key(
            provider_id, "sk-" + "or-v1-" + "totally-invalid", client=client
        )
    assert good.valid is True and good.reason is None
    assert bad.valid is False and bad.reason
    assert all(u.endswith("/api/v1/key") for u in urls)
    assert not any("/models" in u for u in urls)


@pytest.mark.asyncio
async def test_key_check_network_failure_is_unverified_and_custom_base_respected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    def boom(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        raise httpx.ConnectError("no route")

    client = httpx.AsyncClient(transport=httpx.MockTransport(boom))
    async with client:
        verdict = await key_check.check_api_key("openrouter", KEY_A, client=client)
    assert verdict.valid is None and verdict.reason

    # Custom OPENROUTER_API_BASE is respected by key_check's existing convention.
    monkeypatch.setenv("OPENROUTER_API_BASE", "https://gateway.internal.example/v1/")
    async with httpx.AsyncClient(transport=httpx.MockTransport(boom)) as c2:
        await key_check.check_api_key("openrouter", KEY_A, client=c2)
    assert seen[0] == "https://openrouter.ai/api/v1/key"
    assert seen[-1] == "https://gateway.internal.example/v1/key"


def test_validate_model_accepts_oauth_key_and_respects_base_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, str]]] = []

    class FakeResp:
        status_code = 200

        def json(self) -> dict[str, Any]:
            return {"data": [{"id": "anthropic/claude-opus-5.5"}]}

    def fake_get(url: str, **kwargs: Any) -> FakeResp:
        calls.append((url, dict(kwargs.get("headers") or {})))
        return FakeResp()

    import requests

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
    assert validate_model("openrouter", "anthropic/claude-opus-5.5", KEY_A) is True
    assert calls[0][0] == "https://openrouter.ai/api/v1/models"
    assert calls[0][1]["Authorization"] == f"Bearer {KEY_A}"
    assert calls[0][1].get("HTTP-Referer")  # existing leaderboard attribution preserved

    monkeypatch.setenv("OPENROUTER_API_BASE", "https://custom-proxy.example/api/v1")
    assert validate_model("openrouter", "anthropic/claude-opus-5.5", KEY_A) is True
    assert calls[1][0] == "https://custom-proxy.example/api/v1/models"


@pytest.mark.asyncio
async def test_native_web_search_and_imagegen_use_stored_oauth_key(
    store: AuthStore, env_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import local_operator.providers.auth_store as auth_store_mod
    from local_operator.imagegen import availability
    from local_operator.web_search.models import WebSearchSettings
    from local_operator.web_search.native import openrouter as or_vendor
    from tests.unit.web_search.test_native_vendors import _fixture

    store.upsert_credential("openrouter", _oauth_creds(KEY_A, "user_search"))
    monkeypatch.setattr(auth_store_mod, "shared_auth_store", lambda: store)

    # Imagegen sync + async twins both resolve the OAuth row's OpenRouter key.
    assert availability.openrouter_key(env_root) == KEY_A
    assert await availability.openrouter_call_key(store) == KEY_A
    assert await store.get_persisted_api_key("openrouter", kinds={"oauth"}) == KEY_A

    # Native OpenRouter web search reports an available key mode from OAuth row.
    assert or_vendor._modes(env_root, WebSearchSettings()) == [("api-key", "key")]

    seen_auth: list[str] = []
    fixture = _fixture("openrouter_responses_live.json")

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == or_vendor.RESPONSES_URL
        assert request.url.host == "openrouter.ai"
        seen_auth.append(request.headers.get("authorization", ""))
        return httpx.Response(200, json=fixture)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        resp = await or_vendor.search(client, env_root, WebSearchSettings(), "latest news", 3)
    assert seen_auth == [f"Bearer {KEY_A}"]
    assert resp.provider == "openrouter"


@pytest.mark.asyncio
async def test_provider_controller_login_runs_real_openrouter_loopback_flow(
    store: AuthStore, env_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full host path: ProviderController.login -> lazy login -> real TCP redirect.

    Only the token-exchange HTTP POST is stubbed at `exchange_token`; server
    bind, public bridge `callback_url` port plumbing, CSRF `state` check, and
    loopback release all run for real over 127.0.0.1 sockets.
    """
    from local_operator.providers import login_catalog
    from local_operator.providers.oauth.openrouter import OpenRouterOAuthFlow

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    # Reproduce the CI / service-runner shape on every OS: stdin is NOT a TTY,
    # `headless_display()` is True (Linux without DISPLAY, or SSH), and the host
    # supplies no `on_manual_code_input` prompt. Auto mode must still run loopback.
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    monkeypatch.setattr(login_catalog, "headless_display", lambda: True)
    seen_callbacks: list[str] = []
    controller = ProviderController(
        store,
        env_root,
        login_callbacks=lambda _def: LoginCallbacks(),
    )

    async def fake_exchange(
        self: OpenRouterOAuthFlow, code: str, state: str, redirect_uri: str
    ) -> dict[str, Any]:
        seen_callbacks.append(f"{code}|{redirect_uri}")
        assert redirect_uri.startswith("http://localhost:") and redirect_uri.endswith("/callback")
        return _oauth_creds(KEY_A, "user_ctrl_login")

    monkeypatch.setattr(OpenRouterOAuthFlow, "exchange_token", fake_exchange)

    def drive_browser(url: str) -> None:
        q = _query(url)
        cb = urllib.parse.urlsplit(q["callback_url"][0])
        # Bridge bounces to localhost:<port>/callback?code=...&state=...
        port = int(urllib.parse.parse_qs(cb.query)["port"][0])
        state_val = q["state"][0]
        asyncio.get_running_loop().create_task(
            _tcp_get(port, f"/callback?code=ctrl-code&state={state_val}")
        )

    summary = await controller.login("openrouter", open_browser=drive_browser)
    assert "openrouter" in summary.lower() or "OpenRouter" in summary
    assert seen_callbacks and seen_callbacks[0].startswith("ctrl-code|")
    rows = store.list_credentials("openrouter")
    assert len(rows) == 1 and rows[0].credential_type == "oauth"
    assert rows[0].data["access"] == KEY_A and rows[0].data.get("expires") is None
    assert await store.get_api_key("openrouter") == KEY_A
    controller.close()


@pytest.mark.asyncio
async def test_provider_controller_login_non_tty_webbrowser_loopback_without_prompt(
    store: AuthStore, env_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-TTY desktop/service path with no `open_browser` override: `webbrowser.open`.

    Simulates non-TTY stdin and a headless display probe (`headless_display=True`)
    with `prompt_for_code=None` and `open_browser=None` on `ProviderController.login`,
    proving the flow opens the bridge URL with `?port=<bound_port>` via
    `webbrowser.open` and completes on `http://localhost:<port>/callback`.
    """
    from local_operator.providers import login_catalog

    monkeypatch.setenv("SSH_CONNECTION", "127.0.0.1 12345 127.0.0.1 22")
    monkeypatch.setattr(login_catalog, "headless_display", lambda: True)
    monkeypatch.setattr("sys.stdin", io.StringIO(""))

    opened_urls: list[str] = []
    http_tasks: list[asyncio.Task[Any]] = []

    async def fake_exchange(
        self: OpenRouterOAuthFlow, code: str, state: str, redirect_uri: str
    ) -> dict[str, Any]:
        assert code == "webbrowser-code" and redirect_uri.endswith("/callback")
        return _oauth_creds(KEY_B, "user_webbrowser_login")

    monkeypatch.setattr(OpenRouterOAuthFlow, "exchange_token", fake_exchange)

    def fake_webbrowser_open(url: str) -> bool:
        opened_urls.append(url)
        q = _query(url)
        cb = urllib.parse.urlsplit(q["callback_url"][0])
        assert cb.scheme == "https" and cb.path == "/oauth/openrouter"
        port = int(urllib.parse.parse_qs(cb.query)["port"][0])
        state_val = urllib.parse.quote(q["state"][0])
        http_tasks.append(
            asyncio.get_running_loop().create_task(
                _tcp_get(port, f"/callback?code=webbrowser-code&state={state_val}")
            )
        )
        return True

    monkeypatch.setattr("webbrowser.open", fake_webbrowser_open)

    controller = ProviderController(
        store,
        env_root,
        login_callbacks=lambda _def: LoginCallbacks(),  # prompt_for_code=None
    )
    try:
        summary = await controller.login("openrouter")  # open_browser=None
        assert "openrouter" in summary.lower()
        assert len(opened_urls) == 1
        bound_port = int(
            urllib.parse.parse_qs(
                urllib.parse.urlsplit(_query(opened_urls[0])["callback_url"][0]).query
            )["port"][0]
        )
        if http_tasks:
            status, _body = await asyncio.wait_for(http_tasks[0], timeout=5.0)
            assert status == 200
        _assert_port_rebindable(bound_port)
        assert await store.get_api_key("openrouter") == KEY_B
        rows = store.list_credentials("openrouter")
        assert len(rows) == 1 and rows[0].credential_type == "oauth"
    finally:
        controller.close()


@pytest.mark.asyncio
async def test_login_openrouter_auto_headless_without_prompt_uses_loopback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct `login_openrouter` auto mode (`manual_input_only=None`) with no prompt:

    `headless_display()` being True must not force paste-only mode when
    `on_manual_code_input` is None — loopback binds and catches the code instead.
    """
    from local_operator.providers import login_catalog

    monkeypatch.setattr(login_catalog, "headless_display", lambda: True)
    opened_urls: list[str] = []
    exchange_bodies: list[dict[str, Any]] = []

    def exchange_handler(request: httpx.Request) -> httpx.Response:
        exchange_bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"key": KEY_A, "user_id": "user_auto_loop"})

    def fake_browser(url: str) -> None:
        opened_urls.append(url)
        cb = urllib.parse.urlsplit(_query(url)["callback_url"][0])
        port = int(urllib.parse.parse_qs(cb.query)["port"][0])
        state = _query(url)["state"][0]
        asyncio.get_running_loop().create_task(
            _tcp_get(port, f"/callback?code=auto-code&state={urllib.parse.quote(state)}")
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(exchange_handler))
    async with client:
        creds = await asyncio.wait_for(
            login_openrouter(
                LoginCallbacks(),  # prompt_for_code=None, manual_input_only=None (auto)
                open_browser=fake_browser,
                http_client=client,
            ),
            timeout=10.0,
        )

    assert creds["access"] == KEY_A and creds["account_id"] == "user_auto_loop"
    assert len(opened_urls) == 1 and len(exchange_bodies) == 1
    assert exchange_bodies[0]["code"] == "auto-code"
    cb_query = urllib.parse.parse_qs(
        urllib.parse.urlsplit(_query(opened_urls[0])["callback_url"][0]).query
    )
    assert cb_query["port"][0].isdigit() and int(cb_query["port"][0]) > 0
