"""Loopback RFC 8252 + PKCE S256 enrolment, headless refusal, Microsoft tenant, & local stop."""

from __future__ import annotations

import argparse
import http.client
import http.server
import io
import json
import os
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any

import pytest
import requests

from local_operator.providers.oauth.pkce import create_pkce_challenge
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
from .conftest import ENDPOINT, TENANT, FakeResponse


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


def test_loopback_pkce_enroll_end_to_end_google_and_authority_verification(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real local loopback OIDC + PKCE S256 + HPKE enrol_submit + device-signed enrol_status."""

    auth = FixtureAuthority()
    bootstrap = auth.make_bootstrap()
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

        # Persisted state is keyed strictly by Authority eid (vep_...), never Team Bridge bep_!
        enr = eligibility.read_enrollment(config_dir)
        assert enr is not None
        assert enr.eid == EID_V2
        assert enr.ae == 1
        assert enr.row_rev == 1
        assert enr.claimed_bridge_hint == "bep_Hint_99"
        assert keys.load_seed(EID_V2, config_dir) is not None
        # Pending vei_ seed was cleaned up after activation and stale eligibility.json cleared.
        assert keys.load_seed(VEI_V2, config_dir) is None
        assert not pre_elig.exists()
        assert "Reported bridge hint (not verified): bep_Hint_99" in out.getvalue()
        assert f"Enrolled Vault device {EID_V2}" in out.getvalue()
    finally:
        browser.join()
        oidc.close()


# Deliberately distinct from FixtureAuthority's repeated-byte device vector.
_OTHER_DEVICE_SEED = bytes(range(32))


@dataclass(frozen=True)
class _GuidedFixture:
    authority: FixtureAuthority = field(repr=False)
    attempt: enroll.GuidedEnrollmentAttempt
    install: partial[eligibility.Enrollment] = field(repr=False)


def _stored_fingerprint(config_dir: Path, eid: str = EID_V2) -> str | None:
    seed = keys.load_seed(eid, config_dir)
    return keys.fingerprint_for_seed(seed) if seed is not None else None


@pytest.fixture
def guided(config_dir: Path) -> _GuidedFixture:
    authority = FixtureAuthority()
    anchor = authority.anchor()
    bootstrap = anchor.verify_bootstrap(authority.make_bootstrap(), now=NOW)
    attempt = enroll.GuidedEnrollmentAttempt(
        selected_tenant=TENANT_V2,
        access_revision=eligibility.grant_cache_revision(config_dir),
        pk32=keys.public_key_from_seed(authority.dev_seed),
        issued_at=NOW,
        expires_at=NOW + 60,
    )
    install = partial(
        enroll.install_guided_enrollment,
        config_dir,
        attempt=attempt,
        seed=authority.dev_seed,
        raw_receipt=authority.sign_endpoint_receipt(pk32=attempt.pk32),
        anchor=anchor,
        bootstrap=bootstrap,
        clock=lambda: NOW + 1,
    )
    return _GuidedFixture(authority, attempt, install)


def test_guided_installs_device_without_grants_or_replaying_attempt(
    config_dir: Path, guided: _GuidedFixture
) -> None:
    attempt, install = guided.attempt, guided.install
    vault = eligibility.vault_dir(config_dir)
    eligibility._write_json(vault / eligibility.ELIGIBILITY_NAME, {"eligible": False})

    installed = install(label="Synthetic guided device")

    assert installed == eligibility.read_enrollment(config_dir)
    assert (installed.eid, installed.tenant_id, installed.state) == (EID_V2, TENANT_V2, "active")
    assert installed.key_fingerprint == wire.key_fingerprint(attempt.pk32)
    assert _stored_fingerprint(config_dir) == installed.key_fingerprint
    assert trust.read_hwm(config_dir).endpoint_row_revs[EID_V2] == installed.row_rev
    assert eligibility.grant_cache_revision(config_dir) == attempt.access_revision + 1
    assert eligibility.gate(config_dir) is None
    assert not (vault / eligibility.GRANT_NAME).exists()
    assert not (vault / eligibility.ELIGIBILITY_NAME).exists()

    with pytest.raises(enroll.EnrolError) as exc:
        install(label="Duplicate")
    assert exc.value.code == "guided_local_state_changed"
    assert installed == eligibility.read_enrollment(config_dir)
    assert eligibility.grant_cache_revision(config_dir) == attempt.access_revision + 1


@pytest.mark.parametrize("forget", [False, True], ids=["stop-clear", "stop-forget"])
def test_guided_refuses_access_revision_aba(
    config_dir: Path, guided: _GuidedFixture, forget: bool
) -> None:
    attempt, install = guided.attempt, guided.install
    eligibility.set_local_stop(config_dir, True)
    if forget:
        assert cli.disconnect(config_dir, out=io.StringIO(), err=io.StringIO()) == cli.EXIT_OK
    else:
        eligibility.set_local_stop(config_dir, False)
    assert not eligibility.is_locally_stopped(config_dir)
    revision = eligibility.grant_cache_revision(config_dir)
    assert revision == attempt.access_revision + 2

    with pytest.raises(enroll.EnrolError) as exc:
        install()
    assert exc.value.code == "guided_local_state_changed"
    assert eligibility.grant_cache_revision(config_dir) == revision
    assert eligibility.read_enrollment(config_dir) is None
    assert _stored_fingerprint(config_dir) is None


@pytest.mark.parametrize(
    ("receipt_change", "code"),
    [
        ({"tenant": TENANT_V2[:-1] + "6"}, "trust_invalid_object"),
        ({"authority_time": NOW - 1}, "guided_receipt_stale"),
        ({"authority_time": NOW + 60}, "guided_receipt_stale"),
        ({"state": "paused"}, "guided_endpoint_inactive"),
        ({"state": "revoked"}, "guided_endpoint_inactive"),
        ({"floor_serial": 0}, "trust_hwm_rollback"),
    ],
    ids=["wrong-team", "old", "outside-attempt", "paused", "revoked", "old-floor"],
)
def test_guided_refuses_wrong_receipt(
    config_dir: Path, guided: _GuidedFixture, receipt_change: dict[str, Any], code: str
) -> None:
    authority, attempt, install = guided.authority, guided.attempt, guided.install
    with pytest.raises(enroll.EnrolError) as exc:
        install(raw_receipt=authority.sign_endpoint_receipt(pk32=attempt.pk32, **receipt_change))
    assert exc.value.code == code
    assert eligibility.grant_cache_revision(config_dir) == attempt.access_revision
    assert eligibility.read_enrollment(config_dir) is None
    assert _stored_fingerprint(config_dir) is None
    assert trust.read_hwm(config_dir) == trust.TrustHWM()


def test_guided_requires_signature_and_original_device_key(
    config_dir: Path, guided: _GuidedFixture
) -> None:
    authority, attempt, install = guided.authority, guided.attempt, guided.install
    with pytest.raises(enroll.EnrolError) as exc:
        install(
            seed=_OTHER_DEVICE_SEED,
            raw_receipt=authority.sign_endpoint_receipt(
                pk32=keys.public_key_from_seed(_OTHER_DEVICE_SEED)
            ),
        )
    assert exc.value.code == "guided_seed_mismatch"

    changed = authority.sign_endpoint_receipt(pk32=attempt.pk32)
    changed["row_rev"] += 1  # The object shape and device still match; the signature doesn't.
    with pytest.raises(enroll.EnrolError) as exc:
        install(raw_receipt=changed)
    assert exc.value.code == "trust_invalid_signature"
    assert eligibility.grant_cache_revision(config_dir) == attempt.access_revision
    assert _stored_fingerprint(config_dir) is None


def test_guided_refuses_receipt_older_than_observed_pause(
    config_dir: Path, guided: _GuidedFixture
) -> None:
    authority, attempt, install = guided.authority, guided.attempt, guided.install
    anchor = authority.anchor()
    bootstrap = anchor.verify_bootstrap(authority.make_bootstrap(), now=NOW)
    anchor.verify_endpoint_receipt(
        authority.sign_endpoint_receipt(pk32=attempt.pk32, state="paused", row_rev=2),
        bootstrap=bootstrap,
        expected_pk32=attempt.pk32,
        config_dir=config_dir,
        now=NOW + 1,
    )

    with pytest.raises(enroll.EnrolError) as exc:
        install()
    assert exc.value.code == "trust_hwm_rollback"
    assert trust.read_hwm(config_dir).endpoint_row_revs[EID_V2] == 2
    assert eligibility.grant_cache_revision(config_dir) == attempt.access_revision
    assert eligibility.read_enrollment(config_dir) is None
    assert _stored_fingerprint(config_dir) is None


@pytest.mark.parametrize("expires_during_write", [False, True], ids=["expired", "expired-staged"])
def test_guided_attempt_must_still_be_fresh_at_publish(
    config_dir: Path, guided: _GuidedFixture, expires_during_write: bool
) -> None:
    attempt, install = guided.attempt, guided.install
    ticks = iter((NOW + 1, attempt.expires_at) if expires_during_write else (attempt.expires_at,))
    with pytest.raises(enroll.EnrolError) as exc:
        install(clock=lambda: next(ticks))
    assert exc.value.code == "guided_attempt_stale"
    consumed = int(expires_during_write)
    assert eligibility.grant_cache_revision(config_dir) == attempt.access_revision + consumed
    assert eligibility.read_enrollment(config_dir) is None
    assert _stored_fingerprint(config_dir) is None


@pytest.mark.parametrize(
    "marker",
    [
        "enrolled",
        "invalid-enrollment",
        "dangling-enrollment",
        "stop",
        "invalid-stop",
        "legacy-grant",
        "invalid-grant",
    ],
)
def test_guided_never_replaces_prior_device_stop_or_grant(
    config_dir: Path, guided: _GuidedFixture, marker: str
) -> None:
    attempt, install = guided.attempt, guided.install
    directory = eligibility.vault_dir(config_dir)
    fp = wire.key_fingerprint(attempt.pk32)
    if marker == "enrolled":
        path = directory / eligibility.ENROLLMENT_NAME
        eligibility.write_enrollment(
            config_dir, eligibility.Enrollment(EID_V2, TENANT_V2, 1, 1, 1, 2, fp, state="paused")
        )
    elif marker == "stop":
        path = directory / eligibility.LOCAL_STOP_NAME
        eligibility.set_local_stop(config_dir, True)
    elif marker == "legacy-grant":
        path = directory / eligibility.GRANT_NAME
        eligibility.write_grant(
            config_dir,
            eligibility.Grant("vdl_legacy", "2999-01-01T00:00:00Z", TENANT, ENDPOINT, fp),
        )
    elif marker == "dangling-enrollment":
        path = directory / eligibility.ENROLLMENT_NAME
        path.symlink_to(directory / "missing")
    else:
        filename = {
            "invalid-enrollment": eligibility.ENROLLMENT_NAME,
            "invalid-stop": eligibility.LOCAL_STOP_NAME,
            "invalid-grant": eligibility.GRANT_NAME,
        }[marker]
        path = directory / filename
        malformed = '{"schema":1,"stopped":0}' if marker == "invalid-stop" else "{"
        path.write_text(malformed, encoding="utf-8")
    snapshot = path.readlink() if path.is_symlink() else path.read_bytes()
    # Already present before this attempt took its revision, not a CAS race.
    revision = eligibility.grant_cache_revision(config_dir)

    with pytest.raises(enroll.EnrolError) as exc:
        install(attempt=replace(attempt, access_revision=revision))
    assert exc.value.code == "guided_local_state_exists"
    assert (path.readlink() if path.is_symlink() else path.read_bytes()) == snapshot
    assert eligibility.grant_cache_revision(config_dir) == revision
    assert _stored_fingerprint(config_dir) is None


@pytest.mark.parametrize("same_key", [False, True], ids=["different-key", "same-key"])
def test_guided_creation_collision_keeps_existing_key(
    config_dir: Path, guided: _GuidedFixture, same_key: bool
) -> None:
    attempt, install = guided.attempt, guided.install
    old_seed = guided.authority.dev_seed if same_key else _OTHER_DEVICE_SEED
    keys.store_seed(EID_V2, old_seed, config_dir)

    with pytest.raises(enroll.EnrolError) as exc:
        install()
    assert exc.value.code == "guided_seed_exists"
    assert _stored_fingerprint(config_dir) == keys.fingerprint_for_seed(old_seed)
    assert eligibility.read_enrollment(config_dir) is None
    assert eligibility.grant_cache_revision(config_dir) == attempt.access_revision + 1


@pytest.mark.parametrize("replacement", [False, True], ids=["remove-owned", "preserve-new-owner"])
def test_guided_failed_publish_rolls_back_only_owned_seed(
    config_dir: Path, guided: _GuidedFixture, monkeypatch: pytest.MonkeyPatch, replacement: bool
) -> None:
    attempt, install = guided.attempt, guided.install
    path = eligibility.vault_dir(config_dir) / eligibility.ENROLLMENT_NAME
    replace_file = os.replace
    keys.store_seed(ENDPOINT, _OTHER_DEVICE_SEED, config_dir)

    def fail_enrollment(src, dst):
        if dst == path:
            # Use the real store to prove rollback follows the insert's record
            # identity, not whatever currently owns the endpoint name.
            if replacement:
                assert keys.delete_seed(EID_V2, config_dir)
                keys.store_seed(EID_V2, _OTHER_DEVICE_SEED, config_dir)
            raise OSError("synthetic enrollment publish failure")
        return replace_file(src, dst)

    monkeypatch.setattr(os, "replace", fail_enrollment)
    with pytest.raises(OSError, match="synthetic enrollment publish failure"):
        install()
    assert eligibility.grant_cache_revision(config_dir) == attempt.access_revision + 1
    assert not path.exists()
    assert not list(path.parent.glob(f".{path.name}.*.tmp"))
    other_fp = keys.fingerprint_for_seed(_OTHER_DEVICE_SEED)
    assert _stored_fingerprint(config_dir, ENDPOINT) == other_fp
    assert _stored_fingerprint(config_dir) == (other_fp if replacement else None)
    with pytest.raises(enroll.EnrolError) as exc:
        install()
    assert exc.value.code == "guided_local_state_changed"


def test_guided_promotion_and_forget_share_the_access_lock(
    config_dir: Path, guided: _GuidedFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempt, install = guided.attempt, guided.install
    ready_to_create = threading.Event()
    forget_entered_lock = threading.Event()
    staged_seed = keys.staged_seed
    grant_lock = eligibility._grant_lock

    @contextmanager
    def wait_for_forget(*args, **kwargs) -> Iterator[None]:
        assert eligibility._read_grant_revision(config_dir) == attempt.access_revision + 1
        ready_to_create.set()
        assert forget_entered_lock.wait(5)
        with staged_seed(*args, **kwargs):
            yield

    @contextmanager
    def observe_lock(root: Path) -> Iterator[None]:
        if threading.current_thread() is threading.main_thread():
            forget_entered_lock.set()
        with grant_lock(root):
            yield

    monkeypatch.setattr(keys, "staged_seed", wait_for_forget)
    monkeypatch.setattr(eligibility, "_grant_lock", observe_lock)
    with ThreadPoolExecutor(max_workers=1) as worker:
        installed = worker.submit(install)
        assert ready_to_create.wait(5)
        assert cli.disconnect(config_dir, out=io.StringIO(), err=io.StringIO()) == cli.EXIT_OK
        assert installed.result(timeout=5).eid == EID_V2

    assert eligibility.grant_cache_revision(config_dir) == attempt.access_revision + 2
    assert eligibility.read_enrollment(config_dir) is None
    assert _stored_fingerprint(config_dir) is None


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
