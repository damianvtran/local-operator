"""Loopback RFC 8252 + PKCE S256 enrolment, headless refusal, Microsoft tenant, & local stop."""

from __future__ import annotations

import argparse
import http.client
import http.server
import io
import json
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import requests

from local_operator.agent_shell import AGENT_SHELL_ENV
from local_operator.clients._http import APIError
from local_operator.providers.oauth.pkce import create_pkce_challenge
from local_operator.tools.builtin import NON_INTERACTIVE_ENV
from local_operator.vault_agent import (
    cli,
    crypto,
    eligibility,
    enroll,
    keys,
    resolve,
    share,
    trust,
    wire,
)
from local_operator.vault_agent.client import VaultClient

from ._v21_harness import EID_V2, NOW, TENANT_V2, VEI_V2, FixtureAuthority
from .conftest import FakeResponse

GOOGLE_SECRET = "fixture-google-value"


def _enrol_config(*, client_id: str = enroll.DEFAULT_GOOGLE_CLIENT_ID, **google: Any) -> Any:
    return {
        "version": 1,
        "google": {"client_id": client_id, "client_secret": GOOGLE_SECRET, **google},
    }


def _make_fake_jws(claims: dict[str, Any]) -> str:
    header = crypto.b64url_encode(json.dumps({"alg": "RS256", "typ": "JWT"}).encode("utf-8"))
    payload = crypto.b64url_encode(json.dumps(claims).encode("utf-8"))
    sig = crypto.b64url_encode(b"fixture-oidc-signature-bytes")
    return f"{header}.{payload}.{sig}"


class _MockOIDCServer:
    """Real local loopback HTTP server simulating an OIDC authorize + PKCE token endpoint."""

    def __init__(self, *, issuer: str, tid: str | None = None) -> None:
        self.issuer = issuer
        self.tid = tid
        self.auth_requests: list[dict[str, str]] = []
        self.token_requests: list[dict[str, str]] = []
        self.issued_id_token: str = ""
        self._codes: dict[str, dict[str, str]] = {}
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url: str = ""

    def start(self) -> None:
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path.endswith("/authorize"):
                    qs = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}
                    parent.auth_requests.append(qs)
                    code = "mock-auth-code-xyz"
                    parent._codes[code] = qs
                    # Follow redirect to lop's loopback callback on 127.0.0.1:<ephemeral>!
                    cb_qs = urllib.parse.urlencode({"code": code, "state": qs["state"]})
                    cb = f"{qs['redirect_uri']}?{cb_qs}"
                    self.send_response(302)
                    self.send_header("Location", cb)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    return
                self.send_response(404)
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

            def do_POST(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path.endswith("/token"):
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length).decode("utf-8")
                    form = {k: v[0] for k, v in urllib.parse.parse_qs(raw).items()}
                    parent.token_requests.append(form)
                    # Google refuses a Desktop client without its secret, even with PKCE.
                    if "accounts.google.com" in parent.issuer and not form.get("client_secret"):
                        refusal = json.dumps(
                            {
                                "error": "invalid_request",
                                "error_description": "client_secret is missing.",
                            }
                        ).encode("utf-8")
                        self.send_response(400)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Connection", "close")
                        self.send_header("Content-Length", str(len(refusal)))
                        self.end_headers()
                        self.wfile.write(refusal)
                        self.close_connection = True
                        return
                    saved = parent._codes.get(form.get("code", ""))
                    if not saved:
                        self.send_response(400)
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.close_connection = True
                        return
                    # Verify RFC 7636 PKCE S256 verifier against code_challenge!
                    expected_challenge = create_pkce_challenge(form["code_verifier"])
                    if expected_challenge != saved["code_challenge"]:
                        self.send_response(400)
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.close_connection = True
                        return
                    claims: dict[str, Any] = {
                        "iss": parent.issuer,
                        "sub": "user-subject-123",
                        "aud": form["client_id"],
                        "nonce": saved["nonce"],
                        "exp": NOW + 3600,
                    }
                    if parent.tid is not None:
                        claims["tid"] = parent.tid
                    id_token = _make_fake_jws(claims)
                    parent.issued_id_token = id_token
                    body = json.dumps({"id_token": id_token, "token_type": "Bearer"}).encode(
                        "utf-8"
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Connection", "close")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    self.wfile.flush()
                    self.close_connection = True
                    return
                self.send_response(404)
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

            def log_message(self, format: str, *args: Any) -> None:
                return

        self._server = enroll._LoopbackHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.block_on_close = True
        self._server.daemon_threads = False
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


class _BrowserSimulator:
    """Hits the mock OIDC authorize URL in a tracked thread and joins cleanly in ``close()``."""

    def __init__(self) -> None:
        self._threads: list[threading.Thread] = []

    def __call__(self, auth_url: str) -> bool:
        if urllib.parse.urlsplit(auth_url).hostname != "127.0.0.1":
            return True  # Console pages are the person's part, never a test request.

        def _visit() -> None:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(auth_url, timeout=5.0) as resp:
                resp.read()

        t = threading.Thread(target=_visit, daemon=True)
        self._threads.append(t)
        t.start()
        return True

    def join(self) -> None:
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads.clear()


@pytest.mark.parametrize("schema", [1, 2])
def test_loopback_pkce_enroll_end_to_end_google_and_authority_verification(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch, schema: int
) -> None:
    """Real local loopback OIDC + PKCE S256 + HPKE enrol_submit + device-signed enrol_status."""

    directory = config_dir / "vault"
    hwm_path = directory / trust.HWM_NAME
    sidecar = directory / eligibility.ENROLLMENT_NAME
    if schema == 2:
        # Test-only installation of a committed, forgotten Gen 2 device.
        trust.check_and_advance_hwm(config_dir, generation=2, krl_epoch=1, floor_serial=1)
        state = json.loads(hwm_path.read_text(encoding="utf-8"))
        hwm_path.write_text(json.dumps(dict(state, schema=2, enrollment=None)), encoding="utf-8")

    auth = FixtureAuthority()
    bootstrap = auth.make_bootstrap()
    # The access hand-off that follows is covered by test_enroll_setup.py.
    monkeypatch.setattr(cli, "connect", lambda *_args, **_kwargs: cli.EXIT_OK)
    oidc = _MockOIDCServer(issuer="https://accounts.google.com")
    oidc.start()

    # Demote Team Bridge bep_ to unverified claimed_bridge_hint.
    monkeypatch.setattr(eligibility, "read_claimed_bridge_hint", lambda _root: "bep_Hint_99")

    observed_http: list[tuple[str, str, dict[str, Any] | None]] = []
    poll_count = {"n": 0}
    opened_inners: list[wire.EnrolInner] = []

    def relay_request(method: str, url: str, **kwargs: Any) -> FakeResponse:
        body = kwargs.get("json")
        observed_http.append((method, url, body))
        if url.endswith("/vaults/agent/bootstrap"):
            return FakeResponse(200, bootstrap)
        if url.endswith("/vaults/agent/enrol/config"):
            assert method == "GET"
            return FakeResponse(200, _enrol_config(client_id="test-google-client"))
        if url.endswith("/vaults/agent/enrol"):
            assert isinstance(body, dict)
            # Zero cleartext id_token in HTTP body!
            serialized = json.dumps(body)
            assert oidc.issued_id_token not in serialized
            assert "user-subject-123" not in serialized

            ch_id = crypto.b64url_decode_strict(body["ch"])
            pk32 = crypto.b64url_decode_strict(body["pk"])
            sealed = crypto.b64url_decode_strict(body["sealed"])
            sig = crypto.b64url_decode_strict(body["sig"])

            # Verify outer Ed25519 signature & HPKE open using Authority enrol_priv!
            verified_bs = auth.anchor().verify_bootstrap(
                bootstrap, now=NOW, require_beacon=True, persist_hwm=False
            )
            assert verified_bs.beacon is not None
            ctx = wire.ctx_enrol(
                beacon_digest=verified_bs.beacon.beacon_digest,
                ch_id=ch_id,
                pk32=pk32,
                recipient_kid=body["kid"],
                krl_epoch=body["krl_epoch"],
                floor_serial=body["floor_serial"],
                generation=2,
                beacon_not_after=verified_bs.beacon.valid_until,
            )
            assert crypto.verify_ed25519_strict(
                pk32, wire.enrol_submit_sig_message(ctx=ctx, sealed=sealed, ts_unix=body["ts"]), sig
            )
            pt = crypto.hpke_open(sealed, auth.enrol_priv, info=wire.info_enrol(ctx))
            inner = wire.decode_enrol_inner(pt)
            opened_inners.append(inner)
            assert inner.id_token == oidc.issued_id_token
            assert inner.hint == "bep_Hint_99"
            assert inner.label == "Damian MacBook"
            assert inner.profile_id == "google-enrol-v1"
            return FakeResponse(
                200,
                auth.sign_intake_receipt(intake_id=VEI_V2, ch_id=ch_id, pk32=pk32),
            )
        if url.endswith("/vaults/agent/enrol/status"):
            assert isinstance(body, dict)
            pk32 = crypto.b64url_decode_strict(body["pk"])
            sig = crypto.b64url_decode_strict(body["sig"])
            assert crypto.verify_ed25519_strict(
                pk32,
                wire.enrol_status_req_sig_message(
                    intake_id=body["intake_id"], pk32=pk32, ts_unix=body["ts"]
                ),
                sig,
            )
            poll_count["n"] += 1
            if poll_count["n"] == 1:
                return FakeResponse(200, {"status": "pending"})
            return FakeResponse(
                200,
                {
                    "status": "active",
                    "receipt": auth.sign_endpoint_receipt(
                        tenant=TENANT_V2, eid=EID_V2, state="active", ae=1, row_rev=1, pk32=pk32
                    ),
                },
            )
        raise AssertionError(f"unexpected relay call {method} {url}")

    browser = _BrowserSimulator()
    try:
        profile = enroll.ProviderProfile(
            profile_id="google-enrol-v1",
            provider="google",
            client_id="test-google-client",
            authorize_url=f"{oidc.base_url}/authorize",
            token_url=f"{oidc.base_url}/token",
            expected_issuers=("https://accounts.google.com",),
        )
        client = VaultClient(
            base_url="https://api.example.test/v1",
            bearer_headers={"Authorization": "Bearer person-tok"},
            request=relay_request,
        )
        # Plant a pre-enrolment closed eligibility.json to prove enroll clears it (MAJOR-3).
        pre_elig = config_dir / "vault" / eligibility.ELIGIBILITY_NAME
        pre_elig.parent.mkdir(parents=True, exist_ok=True)
        pre_elig.write_text(
            json.dumps(
                {
                    "base_url": "https://api.example.test/v1",
                    "checked_at": time.time(),
                    "delegations_available": False,
                    "eligible": False,
                }
            ),
            encoding="utf-8",
        )

        def _no_proxy_http_request(method: str, url: str, **kwargs: Any) -> requests.Response:
            with requests.Session() as session:
                session.trust_env = False
                return session.request(method, url, **kwargs)

        out = io.StringIO()
        err = io.StringIO()
        rc = cli.enroll(
            config_dir,
            label="Damian MacBook",
            out=out,
            err=err,
            client_factory=lambda _root: client,
            trust_anchor=auth.anchor(),
            provider_profile=profile,
            browser_opener=browser,
            oidc_http_request=_no_proxy_http_request,
            headless_check=lambda: False,
            clock=lambda: float(NOW),
            sleep=lambda _s: None,
        )
        assert rc == cli.EXIT_OK, err.getvalue()
        assert len(opened_inners) == 1
        assert poll_count["n"] == 2

        # Verify OAuth authorize request: 127.0.0.1 ephemeral port, PKCE S256, scope=openid ONLY.
        assert len(oidc.auth_requests) == 1
        req_qs = oidc.auth_requests[0]
        assert req_qs["scope"] == "openid"
        assert req_qs["code_challenge_method"] == "S256"
        parsed_redir = urllib.parse.urlsplit(req_qs["redirect_uri"])
        assert parsed_redir.hostname == "127.0.0.1"
        assert parsed_redir.port is not None and parsed_redir.port > 0
        assert parsed_redir.path == "/callback"

        # Radient's secret goes to Google alone; the code and verifier never reach Radient.
        (exchange,) = oidc.token_requests
        assert exchange["client_secret"] == GOOGLE_SECRET
        relayed = json.dumps(observed_http)
        assert exchange["code"] not in relayed and exchange["code_verifier"] not in relayed
        assert sum(url.endswith("/enrol/config") for _m, url, _b in observed_http) == 1
        assert GOOGLE_SECRET not in relayed + out.getvalue() + err.getvalue()
        for path in config_dir.rglob("*"):
            assert not path.is_file() or GOOGLE_SECRET.encode() not in path.read_bytes(), path

        # Persisted state is keyed strictly by Authority eid (vep_...), never Team Bridge bep_!
        enr = eligibility.read_enrollment(config_dir)
        assert enr is not None
        assert enr.eid == EID_V2
        assert enr.ae == 1
        assert enr.row_rev == 1
        assert enr.claimed_bridge_hint == "bep_Hint_99"
        hwm = json.loads(hwm_path.read_bytes())
        assert hwm["schema"] == schema
        assert hwm["endpoint_row_revs"] == {EID_V2: 1}
        assert hwm["endpoint_ae"] == {EID_V2: 1}
        if schema == 1:
            assert "enrollment" not in hwm
            # This is the old writer's wire format, including its serialization.
            expected = json.dumps(dict(asdict(enr), schema=1), indent=1, sort_keys=True)
            assert sidecar.read_bytes() == expected.encode("utf-8")
        else:
            assert hwm["enrollment"] == asdict(enr)
            assert not sidecar.exists()
        assert keys.load_seed(EID_V2, config_dir) is not None
        # Pending vei_ seed was cleaned up after activation and stale eligibility.json cleared.
        assert keys.load_seed(VEI_V2, config_dir) is None
        assert not pre_elig.exists()
        assert "Reported bridge hint (not verified): bep_Hint_99" in out.getvalue()
        assert f"Enrolled Vault device {EID_V2}" in out.getvalue()
    finally:
        browser.join()
        oidc.close()


def test_microsoft_tenant_pinning_forbids_common_organizations_consumers() -> None:
    for forbidden in ("common", "COMMON", "organizations", "consumers", "not-a-guid", ""):
        with pytest.raises(enroll.EnrolError) as exc:
            enroll.build_microsoft_profile(tenant_id=forbidden)
        assert exc.value.code == "invalid_microsoft_tenant"

    good_guid = "22222222-3333-4444-8555-666666666666"
    prof = enroll.build_microsoft_profile(tenant_id=good_guid)
    enroll.validate_provider_profile(prof)
    assert good_guid in prof.authorize_url
    assert good_guid in prof.token_url
    assert prof.expected_issuers == (f"https://login.microsoftonline.com/{good_guid}/v2.0",)

    # Also verify tampered multi-tenant issuer is rejected even on a manually constructed profile.
    bad_prof = enroll.ProviderProfile(
        profile_id="microsoft-enrol-v1",
        provider="microsoft",
        client_id="c",
        authorize_url="https://login.microsoftonline.com/common/oauth2/v2.0/authorize",
        token_url="https://login.microsoftonline.com/common/oauth2/v2.0/token",
        expected_issuers=("https://login.microsoftonline.com/common/v2.0",),
        microsoft_tenant=good_guid,
    )
    with pytest.raises(enroll.EnrolError) as exc2:
        enroll.validate_provider_profile(bad_prof)
    assert exc2.value.code == "invalid_microsoft_tenant"


def test_headless_refusal_negative_control(config_dir: Path) -> None:
    """Headless environments MUST be refused before any network or socket call."""

    assert enroll.is_headless_environment(env={"CI": "true"}, platform_name="darwin") is True
    assert enroll.is_headless_environment(env={}, platform_name="linux") is True
    assert enroll.is_headless_environment(env={"DISPLAY": ":0"}, platform_name="linux") is False
    assert (
        enroll.is_headless_environment(env={"SSH_CONNECTION": "1 2 3 4"}, platform_name="darwin")
        is True
    )
    assert enroll.is_headless_environment(env={"BROWSER": "false"}, platform_name="darwin") is True

    # An agent's shell sets CI itself, so CI alone does not refuse there; every other sign does.
    agent = {name: NON_INTERACTIVE_ENV[name] for name in ("CI", AGENT_SHELL_ENV)}
    assert agent["CI"] == "1"
    for extra, plat, refused in (
        ({}, "darwin", False),
        ({"DISPLAY": ":0"}, "linux", False),
        ({}, "linux", True),
        ({"SSH_CONNECTION": "1 2 3 4"}, "darwin", True),
        ({"BROWSER": "false"}, "darwin", True),
        ({AGENT_SHELL_ENV: "0"}, "darwin", True),
    ):
        env = {**agent, **extra}
        assert enroll.is_headless_environment(env=env, platform_name=plat) is refused, (extra, plat)

    auth = FixtureAuthority()
    calls: list[str] = []

    def fail_if_called(method: str, url: str, **kwargs: Any) -> FakeResponse:
        calls.append(url)
        raise AssertionError("network must not be touched when headless")

    client = VaultClient(
        base_url="https://api.example.test/v1",
        bearer_headers={"Authorization": "Bearer tok"},
        request=fail_if_called,
    )
    with pytest.raises(enroll.EnrolError) as exc:
        enroll.enroll_device(
            config_dir,
            client=client,
            provider_profile=enroll.build_google_profile(),
            trust_anchor=auth.anchor(),
            headless_check=lambda: True,
        )
    assert exc.value.code == "headless_unsupported"
    assert calls == []


def _raw(content: str) -> FakeResponse:
    response = FakeResponse(200, None)
    response.content = content.encode("utf-8")
    return response


_UNUSABLE = "Radient returned Google sign-in settings that lop cannot use."
_UNREACHABLE = "Could not get the Google sign-in settings from Radient."
_SIGNED_OUT = "Radient did not accept your sign-in."


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        (
            FakeResponse(404, {"error": GOOGLE_SECRET}),
            "Radient does not offer Google sign-in for Vault devices yet.",
        ),
        (FakeResponse(401, {"code": "identity_required"}), _SIGNED_OUT),
        (FakeResponse(429, {"code": "rate_limited"}), _UNREACHABLE),
        (FakeResponse(503, {"code": "vault_unavailable"}), _UNREACHABLE),
        (FakeResponse(503, {"error": GOOGLE_SECRET}), _UNREACHABLE),
        (FakeResponse(302, _enrol_config()), _UNREACHABLE),
        (requests.ConnectionError(GOOGLE_SECRET), _UNREACHABLE),
        # The server must not be able to move the sign-in to another client.
        (FakeResponse(200, _enrol_config(client_id="other.apps.googleusercontent.com")), _UNUSABLE),
        (FakeResponse(200, {**_enrol_config(), "version": 2}), _UNUSABLE),
        (FakeResponse(200, {**_enrol_config(), "version": True}), _UNUSABLE),
        (FakeResponse(200, {**_enrol_config(), "extra": 1}), _UNUSABLE),
        (FakeResponse(200, _enrol_config(token_url="https://example.test")), _UNUSABLE),
        (FakeResponse(200, {"version": 1}), _UNUSABLE),
        (FakeResponse(200, [GOOGLE_SECRET]), _UNUSABLE),
        (FakeResponse(200, _enrol_config(client_secret="")), _UNUSABLE),
        (FakeResponse(200, _enrol_config(client_secret=None)), _UNUSABLE),
        (FakeResponse(200, _enrol_config(client_secret=GOOGLE_SECRET + "\n")), _UNUSABLE),
        (FakeResponse(200, _enrol_config(client_secret="x" * 257)), _UNUSABLE),
        (_raw(json.dumps(_enrol_config()) + " " * 4_096), _UNUSABLE),
        (_raw('{"version": 1, ' + json.dumps(_enrol_config())[1:]), _UNUSABLE),
        (_raw(GOOGLE_SECRET), _UNUSABLE),
    ],
)
def test_google_enroll_stops_before_the_browser_without_usable_settings(
    config_dir: Path, answer: Any, reason: str
) -> None:
    """One request, one short message, no doomed sign-in, and no upstream text."""

    auth = FixtureAuthority()
    calls: list[str] = []

    def request(_method: str, url: str, **_kwargs: Any) -> FakeResponse:
        calls.append(url.removeprefix("https://api.example.test/v1"))
        if url.endswith("/bootstrap"):
            return FakeResponse(200, auth.make_bootstrap())
        if isinstance(answer, Exception):
            raise answer
        return answer

    def open_browser(url: str) -> bool:
        calls.append(url)
        return False

    err = io.StringIO()
    rc = cli.enroll(
        config_dir,
        out=io.StringIO(),
        err=err,
        client_factory=lambda _root: VaultClient(
            base_url="https://api.example.test/v1", bearer_headers={}, request=request
        ),
        trust_anchor=auth.anchor(),
        browser_opener=open_browser,
        headless_check=lambda: False,
        clock=lambda: float(NOW),
    )
    assert rc == cli.EXIT_NOT_CONNECTED
    remedy = (
        "Run `lop login radient`, then try again." if reason == _SIGNED_OUT else "Try again later."
    )
    assert err.getvalue() == f"{reason} No browser was opened. {remedy}\n"
    assert calls == ["/vaults/agent/bootstrap", "/vaults/agent/enrol/config"]


def test_microsoft_enroll_never_asks_for_the_google_settings(config_dir: Path) -> None:
    auth = FixtureAuthority()
    calls: list[str] = []

    def request(_method: str, url: str, **_kwargs: Any) -> FakeResponse:
        calls.append(url)
        return FakeResponse(200, auth.make_bootstrap())

    def open_browser(url: str) -> bool:
        calls.append(urllib.parse.urlsplit(url).netloc)
        return False

    with pytest.raises(enroll.EnrolError, match="could not open a local browser"):
        enroll.enroll_device(
            config_dir,
            client=VaultClient(
                base_url="https://api.example.test/v1", bearer_headers={}, request=request
            ),
            provider_profile=enroll.build_microsoft_profile(
                tenant_id="22222222-3333-4444-8555-666666666666"
            ),
            trust_anchor=auth.anchor(),
            browser_opener=open_browser,
            headless_check=lambda: False,
            clock=lambda: float(NOW),
        )
    assert calls == [
        "https://api.example.test/v1/vaults/agent/bootstrap",
        "login.microsoftonline.com",
    ]


def _exchange(profile: enroll.ProviderProfile, response: FakeResponse) -> dict[str, str]:
    """Run one code exchange against ``response`` and return the form that was sent."""

    sent: dict[str, str] = {}

    def request(_method: str, _url: str, **kwargs: Any) -> FakeResponse:
        sent.update(kwargs["data"])
        return response

    enroll._exchange_code_for_id_token(
        profile=profile,
        code="fixture-code",
        redirect_uri="http://127.0.0.1:1/callback",
        code_verifier="fixture-verifier",
        client_secret=GOOGLE_SECRET,
        http_request=request,
    )
    return sent


def test_client_secret_is_sent_to_google_and_never_to_microsoft() -> None:
    ok = FakeResponse(200, {"id_token": "a.b.c"})
    assert _exchange(enroll.build_google_profile(), ok)["client_secret"] == GOOGLE_SECRET
    microsoft = enroll.build_microsoft_profile(tenant_id="22222222-3333-4444-8555-666666666666")
    assert "client_secret" not in _exchange(microsoft, ok)


@pytest.mark.parametrize(
    ("body", "shown"),
    [
        ({"error": "invalid_request"}, "HTTP 400, invalid_request"),
        ({"error": "invalid_grant"}, "HTTP 400, invalid_grant"),
        ({"error": "fixture-code"}, "HTTP 400"),
        ({"error": ["invalid_grant"]}, "HTTP 400"),
        ({}, "HTTP 400"),
        (["invalid_grant"], "HTTP 400"),
    ],
)
def test_failed_exchange_reports_only_rfc6749_codes(body: Any, shown: str) -> None:
    if isinstance(body, dict):
        body = {
            **body,
            "error_description": f"fixture-code fixture-verifier {GOOGLE_SECRET}",
            "id_token": "fixture-token",
        }
    with pytest.raises(enroll.EnrolError) as exc:
        _exchange(enroll.build_google_profile(), FakeResponse(400, body))
    assert exc.value.code == "token_exchange_failed"
    assert str(exc.value) == f"google OIDC token exchange failed ({shown})."


def test_enroll_hints_let_an_agent_start_but_leave_sign_in_and_approval_to_the_user(
    tmp_path: Path,
) -> None:
    for text in (
        resolve.NATIVE_KEY_UNREADABLE,
        resolve.NATIVE_EPOCH_GUIDANCE,
        str(
            resolve.refusal_for(
                tmp_path, APIError("x", status_code=409, code="endpoint_revoked"), native=True
            )
        ),
    ):
        assert "`timeout=1800`" in text
        assert "If the user asked you" in text and "run `lop vault enroll` yourself" in text
        assert "Only the user completes the sign-in" in text
        assert "activates the device in Console" in text


def test_cli_enroll_has_zero_bypass_flags_and_ignores_bypass_env_vars(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Production ``lop vault enroll`` rejects --yes/--code/--id-token/--no-open/--root-pk."""

    root_parser = argparse.ArgumentParser(prog="lop")
    parent = argparse.ArgumentParser(add_help=False)
    subs = root_parser.add_subparsers(dest="cmd")
    cli.add_parser(subs, parent_parser=parent)

    for forbidden_flag in (
        ["vault", "enroll", "--yes"],
        ["vault", "enroll", "--code", "abc"],
        ["vault", "enroll", "--id-token", "a.b.c"],
        ["vault", "enroll", "--no-open"],
        ["vault", "enroll", "--root-pk", "00" * 32],
    ):
        with pytest.raises(SystemExit) as exc:
            root_parser.parse_args(forbidden_flag)
        assert exc.value.code != 0

    # Setting env vars has ZERO effect on production TrustAnchor.default() (stays pinned).
    auth = FixtureAuthority()
    assert auth.root_pk != trust.RELEASE_ROOT_PK
    for var in (
        "LOP_VAULT_ROOT_PK",
        "VAULT_ROOT_PK",
        "LOP_VAULT_ID_TOKEN",
        "LOP_VAULT_ENROL_CODE",
        "LOP_VAULT_YES",
    ):
        monkeypatch.setenv(var, auth.root_pk.hex())
    default_anchor = trust.TrustAnchor.default()
    assert default_anchor.root_pk == trust.RELEASE_ROOT_PK
    assert default_anchor.root_pk != auth.root_pk

    # Production native OAuth 2.0 public client IDs match the B-2 registrations.
    assert (
        enroll.build_google_profile().client_id
        == "778402241192-b3hj7611pah7icu2q94grn8hu8k8si2n.apps.googleusercontent.com"
    )
    ms_prof = enroll.build_microsoft_profile(tenant_id="22222222-3333-4444-8555-666666666666")
    assert ms_prof.client_id == "3e145baf-714f-40bd-af80-1b537331d7e0"
    assert ms_prof.client_id != "ce6f7818-fa68-4063-ae88-5c4888bc4f9f"


def test_local_stop_and_pause_local_exact_v21_copy_and_blocks_ops(config_dir: Path) -> None:
    """``lop vault stop`` / ``pause --local`` show §A6.1 copy and write nothing to Authority."""

    out = io.StringIO()
    err = io.StringIO()
    rc = cli.stop_local(config_dir, out=out, err=err)
    assert rc == cli.EXIT_OK
    text = out.getvalue()
    assert "This device has stopped sending Vault requests." in text
    assert "does not pause or revoke" in text
    assert "https://console.radienthq.com/dashboard/vaults/devices" in text
    assert eligibility.is_locally_stopped(config_dir) is True
    assert eligibility.gate(config_dir) is None

    # Resolve & Share immediately refuse locally with ZERO network calls.
    with pytest.raises(resolve.VaultAgentRefusal) as exc_res:
        resolve.resolve_item(
            config_dir,
            vault_id="vlt_" + "a" * 24,
            item_id="vit_" + "1" * 24,
            client_factory=lambda _r: (_ for _ in ()).throw(AssertionError("no network!")),
        )
    assert exc_res.value.code == "locally_stopped"

    with pytest.raises(resolve.VaultAgentRefusal) as exc_sh:
        share.prepare_share(
            config_dir,
            source_secret="API_KEY",
            vault_id="vlt_" + "a" * 24,
            name="My Key",
            client_factory=lambda _r: (_ for _ in ()).throw(AssertionError("no network!")),
        )
    assert exc_sh.value.code == "locally_stopped"

    # ``lop vault pause`` WITHOUT --local refuses rather than claiming Authority pause.
    out_p = io.StringIO()
    err_p = io.StringIO()
    assert cli.pause(config_dir, local=False, out=out_p, err=err_p) == cli.EXIT_NOT_CONNECTED
    assert "Durable Authority pause cannot be triggered from this device" in err_p.getvalue()

    # ``lop vault pause --local`` matches ``lop vault stop``.
    out_pl = io.StringIO()
    assert cli.pause(config_dir, local=True, out=out_pl) == cli.EXIT_OK
    assert "This device has stopped sending Vault requests." in out_pl.getvalue()


def test_disconnect_clears_enrollment_and_seeds_but_preserves_hwm(config_dir: Path) -> None:
    auth = FixtureAuthority()
    keys.store_seed(EID_V2, auth.dev_seed, config_dir)
    trust.check_and_advance_hwm(
        config_dir, krl_epoch=3, floor_serial=4, generation=2, eid=EID_V2, row_rev=2, ae=1
    )
    eligibility.write_enrollment(
        config_dir,
        eligibility.Enrollment(
            eid=EID_V2,
            tenant_id=TENANT_V2,
            ae=1,
            row_rev=2,
            tm_inc=1,
            generation=2,
            key_fingerprint=keys.fingerprint_for_seed(auth.dev_seed),
        ),
    )

    out = io.StringIO()
    assert cli.disconnect(config_dir, out=out) == cli.EXIT_OK
    assert keys.load_seed(EID_V2, config_dir) is None
    assert eligibility.read_enrollment(config_dir) is None
    # Monotone HWM MUST survive disconnect so re-enrolling cannot roll back krl_epoch/floor_serial!
    hwm = trust.read_hwm(config_dir)
    assert hwm.krl_epoch == 3
    assert hwm.floor_serial == 4
    assert hwm.endpoint_row_revs[EID_V2] == 2


def test_loopback_oauth_server_hardens_host_params_and_ignores_state_probes() -> None:
    """S-6: wrong Host, duplicate params, and mismatched state probes cannot poison capture."""

    server = enroll._LoopbackOAuthServer(expected_state="good-state-123")
    server.start()
    try:
        port = server.port

        def _raw_get(path: str, host_header: str) -> int:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3.0)
            try:
                conn.putrequest("GET", path, skip_host=True)
                conn.putheader("Host", host_header)
                conn.endheaders()
                resp = conn.getresponse()
                resp.read()
                return resp.status
            finally:
                conn.close()

        # 1. Wrong Host header (DNS rebinding probe) -> 400, waiter NOT triggered.
        assert _raw_get("/callback?code=evil&state=good-state-123", "evil.example:80") == 400
        assert server.code is None and server.error is None

        # 2. Duplicate query params -> 400, waiter NOT triggered.
        assert (
            _raw_get(
                "/callback?code=a&code=b&state=good-state-123",
                f"127.0.0.1:{port}",
            )
            == 400
        )
        assert server.code is None and server.error is None

        # 3. Mismatched state probe -> 400, MUST NOT set server.error or wake waiter!
        assert (
            _raw_get(
                "/callback?code=probe&state=wrong-state",
                f"127.0.0.1:{port}",
            )
            == 400
        )
        assert server.code is None and server.error is None

        # 4. Real matching callback still succeeds after all probes!
        assert (
            _raw_get(
                "/callback?code=real-code-xyz&state=good-state-123",
                f"127.0.0.1:{port}",
            )
            == 200
        )
        assert server.wait_for_code(timeout=1.0) == "real-code-xyz"

        # 5. Late duplicate callback returns 409 and does NOT clobber captured code.
        assert (
            _raw_get(
                "/callback?code=late-code&state=good-state-123",
                f"127.0.0.1:{port}",
            )
            == 409
        )
        assert server.code == "real-code-xyz"
    finally:
        server.close()


def test_inspect_id_token_claims_enforces_microsoft_tid_aud_and_sub() -> None:
    """S-7 / MINOR-4: validate sub, aud == client_id, and Microsoft tid == pinned GUID."""

    ms_tid = "22222222-3333-4444-8555-666666666666"
    prof = enroll.build_microsoft_profile(tenant_id=ms_tid, client_id="ms-client-id")
    base_claims = {
        "iss": f"https://login.microsoftonline.com/{ms_tid}/v2.0",
        "sub": "user-sub-1",
        "aud": "ms-client-id",
        "nonce": "expected-nonce",
        "tid": ms_tid,
    }

    # Valid string aud and list aud both pass.
    enroll._inspect_id_token_claims(
        _make_fake_jws(base_claims), profile=prof, expected_nonce="expected-nonce"
    )
    enroll._inspect_id_token_claims(
        _make_fake_jws({**base_claims, "aud": ["other-aud", "ms-client-id"]}),
        profile=prof,
        expected_nonce="expected-nonce",
    )

    # Missing tid, non-string tid, wrong tid, wrong aud, missing sub all fail closed!
    bad_variants: list[tuple[dict[str, Any], str]] = [
        ({k: v for k, v in base_claims.items() if k != "tid"}, "issuer_mismatch"),
        ({**base_claims, "tid": 12345}, "issuer_mismatch"),
        ({**base_claims, "tid": "99999999-3333-4444-8555-666666666666"}, "issuer_mismatch"),
        ({**base_claims, "aud": "wrong-client-id"}, "audience_mismatch"),
        ({**base_claims, "aud": ["wrong-a", "wrong-b"]}, "audience_mismatch"),
        ({k: v for k, v in base_claims.items() if k != "sub"}, "invalid_id_token"),
        ({**base_claims, "sub": "   "}, "invalid_id_token"),
    ]
    for bad, expected_code in bad_variants:
        with pytest.raises(enroll.EnrolError) as exc:
            enroll._inspect_id_token_claims(
                _make_fake_jws(bad), profile=prof, expected_nonce="expected-nonce"
            )
        assert exc.value.code == expected_code


def test_pre_enrollment_closed_eligibility_and_corrupt_eligibility_fail_closed(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-3 & S-9: pre-enroll closed cache refreshes on eid mismatch; corrupt fails closed."""

    from local_operator.hub_org import eligibility as hub

    auth = FixtureAuthority()
    monkeypatch.setattr(
        hub,
        "eligible_orgs",
        lambda _root: [hub.OrgRef(tenant_id=TENANT_V2, tenant_name="Acme", role="member")],
    )

    # Write a fresh pre-enrolment closed eligibility.json (for legacy/no endpoint).
    elig_path = config_dir / "vault" / eligibility.ELIGIBILITY_NAME
    elig_path.parent.mkdir(parents=True, exist_ok=True)
    elig_path.write_text(
        json.dumps(
            {
                "base_url": "https://api.radienthq.com/v1",
                "checked_at": time.time(),
                "delegations_available": False,
                "eligible": False,
                "endpoint_id": "bep_old_legacy",
                "tenant_id": TENANT_V2,
            }
        ),
        encoding="utf-8",
    )

    # Now enroll a Gen 2 endpoint at EID_V2.
    trust.check_and_advance_hwm(
        config_dir, krl_epoch=1, floor_serial=1, generation=2, eid=EID_V2, row_rev=1, ae=1
    )
    eligibility.write_enrollment(
        config_dir,
        eligibility.Enrollment(
            eid=EID_V2,
            tenant_id=TENANT_V2,
            ae=1,
            row_rev=1,
            tm_inc=1,
            generation=2,
            key_fingerprint=keys.fingerprint_for_seed(auth.dev_seed),
        ),
    )

    # 1. MAJOR-3: refresh(force=False) MUST NOT short-circuit on fresh checked_at because
    #    enr.eid != data["endpoint_id"]; it invokes person_client rather than returning "cached".
    person_calls = {"n": 0}

    def _spy_person_client(_root: Path, _base: str) -> None:
        person_calls["n"] += 1
        return None

    monkeypatch.setattr(hub, "person_client", _spy_person_client)
    obs = eligibility.refresh(config_dir, boundary="test", force=False)
    assert person_calls["n"] == 1
    assert obs.state == "signed_out"

    # 2. Clearing the stale cache on enrolment is not a person-authenticated
    # native status read. The newly enrolled device still needs a refresh.
    eligibility.clear_eligibility(config_dir)
    assert eligibility.gate(config_dir) is None

    # 3. S-9: corrupt eligibility.json alongside valid enrollment.json MUST fail closed!
    elig_path.write_text("{corrupt-json", encoding="utf-8")
    assert eligibility.gate(config_dir) is None


def test_local_stop_prevents_refresh_in_cli_status_and_connect(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR-2: while locally stopped, status and connect perform zero network refreshes."""

    eligibility.set_local_stop(config_dir, stopped=True)
    refresh_calls = {"n": 0}

    def _forbidden_refresh(*args: Any, **kwargs: Any) -> Any:
        refresh_calls["n"] += 1
        raise AssertionError("refresh must not be called while locally stopped")

    monkeypatch.setattr(eligibility, "refresh", _forbidden_refresh)

    out_s = io.StringIO()
    rc_s = cli.status(config_dir, out=out_s)
    assert rc_s == cli.EXIT_OK
    assert "This device has stopped sending Vault requests." in out_s.getvalue()
    assert refresh_calls["n"] == 0

    out_c = io.StringIO()
    err_c = io.StringIO()
    rc_c = cli.connect(config_dir, out=out_c, err=err_c)
    assert rc_c == cli.EXIT_NOT_CONNECTED
    assert "This device has stopped sending Vault requests." in err_c.getvalue()
    assert "lop vault enroll" in err_c.getvalue()
    assert refresh_calls["n"] == 0
