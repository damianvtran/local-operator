"""Radient Guard member consent on the host (Guard RFC v0.9 §5, slice L2a).

Every test drives the REAL code paths against a local fixture HTTP server that
stands in for agent-server's (not yet built, A2) ``/v1/guard/*`` routes and
``/v1/me/memberships``, with the real ``RadientClient`` as the transport. The
install key always goes to a counting or 0600-file store: no test reaches the
macOS Keychain (a Keychain prompt on the operator's screen is the failure the
host rules forbid).
"""

from __future__ import annotations

import base64
import json
import threading
from collections.abc import Iterator, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
from pydantic import SecretStr

from local_operator.clients.radient import RadientClient
from local_operator.guard import consent as C
from local_operator.guard import install_key
from local_operator.hub_org import eligibility as el
from local_operator.hub_org import enrol
from tests.unit.guard._prompt_login import synthetic_guard_login  # noqa: F401 - autouse

TERMS = "sha256:" + "ab" * 32
TERMS_2 = "sha256:" + "cd" * 32
TENANT = "ten_acme"


# ---------------------------------------------------------------------------
# Fixture server (the A2 contract this slice codes against)
# ---------------------------------------------------------------------------


class _Fixture:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.memberships: list[dict[str, Any]] = []
        self.status: dict[str, Any] = {"status": "sharing"}
        self.grant_reply: tuple[int, dict[str, Any]] = (201, {"result": {"consent": {}}})
        self.revoke_reply: tuple[int, dict[str, Any] | bytes] = (200, {"result": {"revoked": True}})
        self.lock = threading.Lock()
        # Set by ``fixture_server`` once the server is bound to its ephemeral port.
        self.base = ""

    def guard_requests(self) -> list[dict[str, Any]]:
        with self.lock:
            return [r for r in self.requests if r["path"].startswith("/v1/guard/")]


def _handler(fx: _Fixture) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # quiet
            return

        def _reply(self, status: int, body: dict[str, Any] | bytes) -> None:
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _record(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            parsed = urlparse(self.path)
            entry = {
                "method": self.command,
                "path": parsed.path,
                "query": parse_qs(parsed.query),
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "epoch_headers": [
                    k for k in self.headers.keys() if k.lower() == "radient-guard-epoch"
                ],
                "body": json.loads(body) if body else None,
            }
            with fx.lock:
                fx.requests.append(entry)
            return entry

        def do_GET(self) -> None:
            entry = self._record()
            if entry["path"] == "/v1/me/memberships":
                self._reply(200, {"msg": "ok", "result": {"memberships": fx.memberships}})
            elif entry["path"] == "/v1/guard/status":
                self._reply(200, {"msg": "ok", "result": fx.status})
            else:
                self._reply(404, {"error": "refused", "code": "not_found"})

        def do_POST(self) -> None:
            entry = self._record()
            if entry["path"] == "/v1/guard/consents":
                self._reply(*fx.grant_reply)
            elif entry["path"] == "/v1/guard/consents/revoke":
                if entry["headers"].get("authorization") != "Bearer jwt-person":
                    self._reply(401, {"code": "unauthorized"})
                else:
                    self._reply(*fx.revoke_reply)
            else:
                self._reply(404, {"error": "refused", "code": "not_found"})

    return Handler


@pytest.fixture
def fixture_server():
    fx = _Fixture()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(fx))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    fx.base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    try:
        yield fx
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class CountingKeyStore:
    """An in-memory credential store that counts writes (stands in for Keychain)."""

    name = "counting"

    def __init__(self) -> None:
        self.items: dict[str, str] = {}
        self.writes = 0
        self.reads = 0

    def load(self, install_id: str) -> str | None:
        self.reads += 1
        return self.items.get(install_id)

    def store(self, install_id: str, secret_hex: str) -> None:
        self.writes += 1
        self.items[install_id] = secret_hex

    def delete(self, install_id: str) -> None:
        self.items.pop(install_id, None)


@pytest.fixture
def config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    from local_operator.operator import trust

    root = tmp_path / "config"
    root.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    # Belt and braces: even a code path that ignores the injected store must
    # never reach the real Keychain from a test.
    monkeypatch.setenv(install_key.BACKEND_ENV, "file")

    def absent(uid: int | str | None = None) -> Any:
        return trust.AnchorLoad(
            anchor=None,
            path=trust.anchor_path(uid),
            root_owned=False,
            reason="pinned absent by the test",
            exists=False,
        )

    monkeypatch.setattr(trust, "load_anchor", absent)
    el.reset_memo()
    yield root
    el.reset_memo()


def _offer(**over: Any) -> dict[str, Any]:
    body = {
        "tenant": TENANT,
        "org_display_name": "Acme",
        "collection_rev": 1,
        "revocation_gen": 0,
        "scopes": ["decisions", "task_time"],
        "added_scopes": [],
        "rendered_terms_digest": TERMS,
        "reason": "new_org",
    }
    body.update(over)
    return body


def _state(host: C.GuardConsentHost, tenant: str = TENANT) -> str:
    """The stored consent's state; fails the test when no row exists at all."""

    row = host.consent(tenant)
    assert row is not None, f"no consent row for {tenant}"
    return row["state"]


def _client(fx: _Fixture) -> RadientClient:
    return RadientClient(api_key=SecretStr("jwt-person"), base_url=fx.base)


def _host(root: Path, fx: _Fixture, store: Any) -> C.GuardConsentHost:
    return C.GuardConsentHost(root, transport=_client(fx), key_store=store)


def _membership(plan_status: str, tenant: str = TENANT) -> dict[str, Any]:
    return {
        "tenant_id": tenant,
        "tenant_name": "Acme",
        "role": "member",
        "status": "active",
        "is_home": False,
        "plan": {"status": plan_status, "seats": 5},
    }


@pytest.fixture
def boundary_rig(config_dir: Path, fixture_server: _Fixture, monkeypatch: pytest.MonkeyPatch):
    """``hub_org.enrol.run_boundary`` -- the real sign-in / start / 6 h tick body --
    against the fixture server, as the signed-in person."""

    monkeypatch.setattr(el, "_configured_base_url", lambda _c: fixture_server.base)
    monkeypatch.setattr(
        el, "person_client", lambda _c, base_url=None: (_client(fixture_server), "acct_1")
    )
    monkeypatch.setattr(enrol, "_refresh_vault_gate", lambda *a, **k: None)
    monkeypatch.setattr(enrol, "auto_enrol_enabled", lambda _c: False)
    return config_dir, fixture_server


# ---------------------------------------------------------------------------
# Non-Team: zero /v1/guard/* calls and zero credential-store writes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("plan_status", ["none", "canceled"])
def test_non_team_sign_in_restart_and_idle_make_zero_guard_calls(
    boundary_rig: Any, monkeypatch: pytest.MonkeyPatch, plan_status: str
) -> None:
    root, fx = boundary_rig
    fx.memberships = [_membership(plan_status)]
    fx.status = {"status": "consent_required", "prompt": _offer()}  # would queue if asked
    store = CountingKeyStore()
    monkeypatch.setattr(install_key, "default_store", lambda _c: store)
    # Sign-in, daemon start ("restart"), then four 6 h ticks ("idle"), each the
    # real boundary body with a fresh process memo, as a restart has.
    for boundary in ["sign-in", "daemon-start", "tick", "tick", "tick", "tick"]:
        el.reset_memo()
        enrol.run_boundary(root, boundary, force=True)
    memberships = [r for r in fx.requests if r["path"] == "/v1/me/memberships"]
    assert len(memberships) == 6  # the boundaries really ran against the server
    assert fx.guard_requests() == []
    assert store.writes == 0 and store.reads == 0
    assert not (root / "guard").exists()  # no Guard file of any kind


def test_team_member_status_read_queues_one_prompt_without_any_key_write(
    boundary_rig: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, fx = boundary_rig
    fx.memberships = [_membership("active")]
    fx.status = {"status": "consent_required", "prompt": _offer()}
    store = CountingKeyStore()
    monkeypatch.setattr(install_key, "default_store", lambda _c: store)
    enrol.run_boundary(root, "sign-in", force=True)
    guard = fx.guard_requests()
    assert [(r["method"], r["path"]) for r in guard] == [("GET", "/v1/guard/status")]
    assert guard[0]["query"] == {"tenant": [TENANT]}
    assert guard[0]["headers"]["authorization"] == "Bearer jwt-person"
    assert "origin" not in guard[0]["headers"]
    pending = C.GuardConsentHost(root).pending()
    assert [(p.tenant, p.collection_rev, p.state) for p in pending] == [(TENANT, 1, "pending")]
    # A status read is never enrolment: no key exists before a person answers.
    assert store.writes == 0
    assert not install_key.key_file(root).exists()


def test_pending_offer_does_not_follow_a_second_member_of_the_same_team(
    boundary_rig: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, fx = boundary_rig
    fx.memberships = [_membership("active")]
    fx.status = {"status": "consent_required", "prompt": _offer()}
    enrol.run_boundary(root, "sign-in", force=True)
    host = C.GuardConsentHost(root)
    (original,) = host.pending()
    monkeypatch.setattr(el, "person_client", lambda _c, base_url=None: (_client(fx), "acct_2"))
    fx.status = {"status": "org_off"}
    enrol.run_boundary(root, "sign-in", force=True)
    assert host.pending() == []
    assert host.prompt(TENANT, original.collection_rev) is None
    with pytest.raises(C.GuardConsentRefused):
        host.decline(TENANT, original.collection_rev, surface="cli")
    assert host.sticky(TENANT) is None


def test_team_status_404_before_a2_is_a_quiet_no_op(boundary_rig: Any) -> None:
    """Until A2 ships, production answers 404 for /v1/guard/status: nothing is queued."""
    root, fx = boundary_rig
    fx.memberships = [_membership("active")]
    el.reset_memo()
    enrol.run_boundary(root, "sign-in", force=True)  # writes the Team gate record
    outcomes = C.check_point(
        root,
        boundary="tick",
        # ``/missing/guard/status`` is an unknown path on the fixture: a 404.
        transport_factory=lambda: RadientClient(
            api_key=SecretStr("jwt"), base_url=fx.base + "/missing"
        ),
    )
    assert outcomes == []
    assert any(r["path"] == "/v1/missing/guard/status" for r in fx.requests)
    assert C.GuardConsentHost(root).pending() == []


# ---------------------------------------------------------------------------
# Admission: nothing but an admitted answer sends anything
# ---------------------------------------------------------------------------


#: Each non-admitted source maps to the two facts ``admit_increasing`` reads:
#: none of them holds the spawn capability or a verified signature.
NOT_ADMITTED = {
    "yolo": (False, None),
    "approvals-auto": (False, None),
    "bridge_decide": (False, None),
    "peer-send": (False, None),
    "mesh-unsigned": (False, None),
    "mesh-bad-signature": (False, False),
    "pane-without-capability": (False, None),
}


@pytest.mark.parametrize("source", sorted(NOT_ADMITTED))
def test_unadmitted_answers_leave_the_card_pending_and_send_nothing(
    config_dir: Path, fixture_server: _Fixture, source: str
) -> None:
    store = CountingKeyStore()
    host = _host(config_dir, fixture_server, store)
    assert host.offer(C.ConsentOffer.from_wire(_offer())).status == "queued"
    capability, signature = NOT_ADMITTED[source]
    outcome = host.accept(TENANT, 1, capability=capability, signature=signature, source=source)
    assert outcome.status == "refused" and outcome.code == "guard_answer_not_admitted"
    assert fixture_server.guard_requests() == []
    assert store.writes == 0 and store.reads == 0
    assert [p.state for p in host.pending()] == ["pending"]
    assert [(r["source"], r["code"]) for r in host.refusals()] == [
        (source, "guard_answer_not_admitted")
    ]


def test_admitted_accept_sends_exactly_one_signed_request_and_enrols_lazily(
    config_dir: Path, fixture_server: _Fixture
) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    store = CountingKeyStore()
    host = _host(config_dir, fixture_server, store)
    host.offer(C.ConsentOffer.from_wire(_offer()))
    assert store.writes == 0
    outcome = host.accept(TENANT, 1, capability=True, signature=None, source="tui")
    assert outcome.status == "granted"
    grants = fixture_server.guard_requests()
    assert [(r["method"], r["path"]) for r in grants] == [("POST", "/v1/guard/consents")]
    envelope = grants[0]["body"]
    payload = envelope["payload"]
    assert payload["scopes"] == ["decisions", "task_time"]
    assert payload["tenant"] == TENANT and payload["terms_digest"] == TERMS
    assert "origin" not in grants[0]["headers"]
    raw_pub = base64.urlsafe_b64decode(payload["enroll"]["public_key"] + "==")
    sig = base64.urlsafe_b64decode(envelope["signature"] + "==")
    Ed25519PublicKey.from_public_bytes(raw_pub).verify(
        sig, C.SIGNING_DOMAIN + C.canonical_json(payload)
    )
    assert store.writes == 1  # created inside the admitted accept, once
    # A second answer to the same card sends nothing more.
    again = host.accept(TENANT, 1, capability=True, signature=None, source="tui")
    assert again.status == "refused" and len(fixture_server.guard_requests()) == 1
    assert host.consent(TENANT) == {
        "tenant": TENANT,
        "collection_rev": 1,
        "scopes": ["decisions", "task_time"],
        "state": "live",
    }
    assert [n["kind"] for n in host.notices()] == ["grant"]


def test_signature_true_is_admitted_without_capability(
    config_dir: Path, fixture_server: _Fixture
) -> None:
    host = _host(config_dir, fixture_server, CountingKeyStore())
    host.offer(C.ConsentOffer.from_wire(_offer()))
    outcome = host.accept(TENANT, 1, capability=False, signature=True, source="phone")
    assert outcome.status == "granted"
    assert len(fixture_server.guard_requests()) == 1


def test_queue_survives_restart_and_second_grant_does_not_re_enrol(
    config_dir: Path, fixture_server: _Fixture
) -> None:
    store = CountingKeyStore()
    _host(config_dir, fixture_server, store).offer(C.ConsentOffer.from_wire(_offer()))
    # "Restart": a brand-new host over the same config root.
    restarted = _host(config_dir, fixture_server, store)
    assert [(p.tenant, p.state) for p in restarted.pending()] == [(TENANT, "pending")]
    assert restarted.accept(TENANT, 1, capability=True, signature=None, source="tui").status == (
        "granted"
    )
    # A later widening, after another restart, reuses the key and omits enroll.
    later = _host(config_dir, fixture_server, store)
    later.offer(
        C.ConsentOffer.from_wire(
            _offer(
                collection_rev=2,
                scopes=["decisions", "review_cycles", "task_time"],
                added_scopes=["review_cycles"],
                reason="widened",
                rendered_terms_digest=TERMS_2,
            )
        )
    )
    assert later.accept(TENANT, 2, capability=True, signature=None, source="tui").status == (
        "granted"
    )
    bodies = [r["body"]["payload"] for r in fixture_server.guard_requests()]
    assert "enroll" in bodies[0] and "enroll" not in bodies[1]
    assert bodies[1]["scopes"] == ["decisions", "review_cycles", "task_time"]
    assert store.writes == 1
    assert [n["kind"] for n in later.notices()] == ["grant", "widen"]


def test_server_refusal_keeps_the_card_pending(config_dir: Path, fixture_server: _Fixture) -> None:
    fixture_server.grant_reply = (403, {"error": "refused", "code": "guard_not_entitled"})
    host = _host(config_dir, fixture_server, CountingKeyStore())
    host.offer(C.ConsentOffer.from_wire(_offer()))
    outcome = host.accept(TENANT, 1, capability=True, signature=None, source="tui")
    assert outcome.status == "failed"
    assert [p.state for p in host.pending()] == ["pending"]
    assert host.consent(TENANT) is None


# ---------------------------------------------------------------------------
# Sticky decline, per-scope widening decline (U10), revoke
# ---------------------------------------------------------------------------


def test_decline_is_sticky_until_share_again(config_dir: Path, fixture_server: _Fixture) -> None:
    host = _host(config_dir, fixture_server, CountingKeyStore())
    host.offer(C.ConsentOffer.from_wire(_offer()))
    host.decline(TENANT, 1, surface="tui")
    for rev in (1, 2, 3):
        assert host.offer(C.ConsentOffer.from_wire(_offer(collection_rev=rev))).status == (
            "suppressed_sticky"
        )
    assert host.pending() == [] and fixture_server.guard_requests() == []
    host.share_again(TENANT)
    assert host.offer(C.ConsentOffer.from_wire(_offer(collection_rev=4))).status == "queued"


def test_widening_keep_current_suppresses_same_scopes_and_prompts_only_the_difference(
    config_dir: Path, fixture_server: _Fixture
) -> None:
    host = _host(config_dir, fixture_server, CountingKeyStore())
    host.offer(C.ConsentOffer.from_wire(_offer()))
    host.accept(TENANT, 1, capability=True, signature=None, source="tui")
    widened = _offer(
        collection_rev=2,
        scopes=["decisions", "posture", "task_time"],
        added_scopes=["posture"],
        reason="widened",
    )
    assert host.offer(C.ConsentOffer.from_wire(widened)).status == "queued"
    host.decline(TENANT, 2, surface="tui")  # "Keep current"
    assert host.declined_scopes(TENANT) == {"posture"}
    assert host.sticky(TENANT) is None  # sharing the old scopes continues
    # The same widening on the next three status calls: no row, no notice.
    for _ in range(3):
        assert host.offer(C.ConsentOffer.from_wire(widened)).status in {
            "duplicate",
            "suppressed_declined_scopes",
        }
    for rev in (3, 4, 5):
        same = dict(widened, collection_rev=rev)
        assert host.offer(C.ConsentOffer.from_wire(same)).status == "suppressed_declined_scopes"
    assert host.pending() == []
    # A later widening adding one more scope asks for that scope only.
    more = _offer(
        collection_rev=6,
        scopes=["decisions", "posture", "review_cycles", "task_time"],
        added_scopes=["posture", "review_cycles"],
        reason="widened",
    )
    queued = host.offer(C.ConsentOffer.from_wire(more))
    assert queued.status == "queued"
    assert queued.row is not None and queued.row.asked_scopes == ("review_cycles",)
    assert queued.row.grant_scopes == ("decisions", "review_cycles", "task_time")
    assert _state(host) == "live"
    assert [n["kind"] for n in host.notices()] == ["grant"]


def test_revoke_is_jwt_only_sticky_and_noticed(config_dir: Path, fixture_server: _Fixture) -> None:
    host = _host(config_dir, fixture_server, CountingKeyStore())
    host.offer(C.ConsentOffer.from_wire(_offer()))
    host.accept(TENANT, 1, capability=True, signature=None, source="tui")
    assert host.revoke(TENANT).status == "revoked"
    revoke = fixture_server.guard_requests()[-1]
    assert (revoke["method"], revoke["path"], revoke["body"]) == (
        "POST",
        "/v1/guard/consents/revoke",
        {"tenant": TENANT},
    )
    assert "signature" not in json.dumps(revoke["body"])
    assert "radient-guard-epoch" not in revoke["headers"]
    assert _state(host) == "revoked"
    assert host.sticky(TENANT) == "revoked"
    assert host.offer(C.ConsentOffer.from_wire(_offer(collection_rev=2))).status == (
        "suppressed_sticky"
    )
    assert [n["kind"] for n in host.notices()] == ["grant", "revoke"]


def test_revoke_that_cannot_reach_radient_stays_pending_and_retries(
    config_dir: Path, fixture_server: _Fixture
) -> None:
    host = _host(config_dir, fixture_server, CountingKeyStore())
    host.offer(C.ConsentOffer.from_wire(_offer()))
    host.accept(TENANT, 1, capability=True, signature=None, source="tui")
    fixture_server.revoke_reply = (503, {"error": "refused", "code": "unavailable"})
    assert host.revoke(TENANT).status == "failed"
    assert _state(host) == "revoke_pending"
    fixture_server.revoke_reply = (200, {"result": {}})
    host.retry_pending_revokes()
    assert _state(host) == "revoked"


@pytest.mark.parametrize(
    ("status", "body", "confirmed"),
    [
        pytest.param(
            200,
            {"result": {"namespace_epoch": 2, "revocation_gen": 1, "revoked_consents": 0}},
            True,
            id="committed",
        ),
        pytest.param(200, {"result": {"namespace_epoch": 1}}, False, id="lower"),
        pytest.param(200, {"result": {"namespace_epoch": 3}}, False, id="higher"),
        pytest.param(200, {"result": {"tenant_id": TENANT}}, False, id="scoped-no-op"),
        pytest.param(200, {"result": {"revoked": True}}, False, id="older-server"),
        pytest.param(200, {"namespace_epoch": 2}, False, id="not-nested"),
        pytest.param(200, {"result": {"namespace_epoch": "2"}}, False, id="string"),
        pytest.param(200, {"result": {"namespace_epoch": 2.0}}, False, id="float"),
        pytest.param(200, {"result": {"namespace_epoch": True}}, False, id="bool"),
        pytest.param(200, {"result": {"namespace_epoch": 0}}, False, id="zero"),
        pytest.param(200, {"result": [2]}, False, id="malformed-result"),
        pytest.param(200, b'{"result":', False, id="malformed-json"),
        pytest.param(
            200, b'{"result":{"namespace_epoch":1,"namespace_epoch":2}}', False, id="ambiguous"
        ),
        pytest.param(
            200, b'{"result":{"namespace_epoch":2,"extra":NaN}}', False, id="non-json-constant"
        ),
        pytest.param(202, {"result": {"namespace_epoch": 2}}, False, id="not-committed-status"),
        pytest.param(404, {"code": "guard_not_available"}, False, id="refused"),
    ],
)
def test_epoch_stop_requires_committed_echo_over_http(
    config_dir: Path,
    fixture_server: _Fixture,
    status: int,
    body: dict[str, Any] | bytes,
    confirmed: bool,
) -> None:
    host = _host(config_dir, fixture_server, CountingKeyStore())
    host.offer(C.ConsentOffer.from_wire(_offer()))
    host.accept(TENANT, 1, capability=True, signature=None, source="tui")
    assert host._observe_namespace(C._AuthenticatedNamespaceStatus(2)) is not None
    fixture_server.revoke_reply = (status, body)

    assert host.revoke(TENANT).status == ("revoked" if confirmed else "failed")
    calls = [r for r in fixture_server.guard_requests() if r["path"].endswith("/revoke")]
    assert len(calls) == 1
    assert (calls[0]["method"], calls[0]["path"], calls[0]["body"]) == (
        "POST",
        "/v1/guard/consents/revoke",
        {"tenant": TENANT},
    )
    assert calls[0]["headers"]["authorization"] == "Bearer jwt-person"
    assert calls[0]["epoch_headers"] == ["Radient-Guard-Epoch"]
    assert calls[0]["headers"]["radient-guard-epoch"] == "2"
    assert "origin" not in calls[0]["headers"]
    assert host.sticky(TENANT) == "revoked"
    assert _state(host) == ("revoked" if confirmed else "revoke_pending")
    assert [n["kind"] for n in host.notices()] == (["grant", "revoke"] if confirmed else ["grant"])


@pytest.mark.parametrize(
    ("epoch", "echo", "status"),
    [(1, True, "failed"), (2**63 - 1, 2**63 - 1, "revoked")],
)
def test_epoch_stop_does_not_coerce_epoch_values(
    config_dir: Path, fixture_server: _Fixture, epoch: int, echo: object, status: str
) -> None:
    host = C.GuardConsentHost(config_dir, transport=_client(fixture_server), mirror=False)
    assert host._observe_namespace(C._AuthenticatedNamespaceStatus(epoch)) is not None
    fixture_server.revoke_reply = (200, {"result": {"namespace_epoch": echo}})

    assert host.revoke(TENANT).status == status
    assert fixture_server.guard_requests()[0]["headers"]["radient-guard-epoch"] == str(epoch)
    assert host.sticky(TENANT) == "revoked"
    assert [n["kind"] for n in host.notices()] == (["revoke"] if status == "revoked" else [])


def test_epoch_stop_cannot_bypass_auth(config_dir: Path, fixture_server: _Fixture) -> None:
    client = RadientClient(
        api_key=SecretStr("jwt-wrong-fixture-person"), base_url=fixture_server.base
    )
    host = C.GuardConsentHost(config_dir, transport=client, mirror=False)
    assert host._observe_namespace(C._AuthenticatedNamespaceStatus(2)) is not None
    fixture_server.revoke_reply = (200, {"result": {"namespace_epoch": 2}})

    assert host.revoke(TENANT).code == "unauthorized"
    assert host.sticky(TENANT) == "revoked" and host.notices() == []
    assert fixture_server.guard_requests()[0]["headers"]["radient-guard-epoch"] == "2"


def test_console_revoke_observed_on_accept_is_sticky(
    config_dir: Path, fixture_server: _Fixture
) -> None:
    fixture_server.grant_reply = (409, {"error": "refused", "code": "guard_revocation_stale"})
    host = _host(config_dir, fixture_server, CountingKeyStore())
    host.offer(C.ConsentOffer.from_wire(_offer()))
    outcome = host.accept(TENANT, 1, capability=True, signature=None, source="tui")
    assert outcome.status == "revoked_first"
    assert host.sticky(TENANT) == "revoked" and host.pending() == []
    assert [n["kind"] for n in host.notices()] == ["console_revoke"]


@pytest.mark.parametrize(
    "bad",
    [
        {"scopes": ["decisions", "keystrokes"]},
        {"collection_rev": True},
        {"reason": "because"},
        {"rendered_terms_digest": "md5:x"},
        # Review NIT-3: right length, not lowercase hex.
        {"rendered_terms_digest": "sha256:" + "AB" * 32},
        {"rendered_terms_digest": "sha256:" + "zz" * 32},
        {"reason": "widened", "added_scopes": []},
        {"added_scopes": ["posture"]},
    ],
)
def test_malformed_offers_are_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(C.GuardConsentRefused):
        C.ConsentOffer.from_wire(_offer(**bad))


def test_damaged_store_is_refused_not_recreated(config_dir: Path) -> None:
    path = C.guard_consent_path(config_dir)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"this is not sqlite" * 100)
    with pytest.raises(C.GuardConsentRefused) as refused:
        C.GuardConsentHost(config_dir).offer(C.ConsentOffer.from_wire(_offer()))
    assert refused.value.code == "consent_store_damaged"
    assert path.read_bytes().startswith(b"this is not sqlite")


def test_store_permissions_are_owner_only(config_dir: Path, fixture_server: _Fixture) -> None:
    host = _host(config_dir, fixture_server, CountingKeyStore())
    host.offer(C.ConsentOffer.from_wire(_offer()))
    assert (C.guard_consent_path(config_dir).stat().st_mode & 0o777) == 0o600
    assert (C.guard_consent_path(config_dir).parent.stat().st_mode & 0o777) == 0o700


def test_file_key_store_is_0600_and_never_created_by_load(config_dir: Path) -> None:
    store = install_key.FileKeyStore(config_dir)
    assert install_key.load(store, "inst") is None
    assert not install_key.key_file(config_dir).exists()
    key, created = install_key.get_or_create(store, "inst")
    assert created and (install_key.key_file(config_dir).stat().st_mode & 0o777) == 0o600
    again, created_again = install_key.get_or_create(store, "inst")
    assert not created_again
    assert install_key.public_raw(again) == install_key.public_raw(key)


# ---------------------------------------------------------------------------
# Round 1 remediation: same-rev re-offers, the row claim, revoke-wins, retries
# ---------------------------------------------------------------------------


class _Hooked:
    """A transport double whose grant runs a hook mid-flight (the race window)."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.during_grant: Any = None
        self.grant_error: Exception | None = None

    def guard_status(
        self,
        tenant_id: str,
        *,
        install_id: str | None = None,
        offers: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        del offers
        self.calls.append("status")
        return {"status": "sharing"}

    def guard_grant(self, envelope: Any) -> dict[str, Any]:
        self.calls.append("grant")
        if self.during_grant is not None:
            hook, self.during_grant = self.during_grant, None
            hook()
        if self.grant_error is not None:
            raise self.grant_error
        return {"consent": {}}

    def guard_revoke(self, tenant_id: str, *, namespace_epoch: int | None = None) -> dict[str, Any]:
        assert namespace_epoch is None  # These grant races use the legacy writer.
        self.calls.append("revoke")
        return {"revoked": True}


def test_share_again_after_decline_re_raises_the_prompt_at_the_same_rev(
    config_dir: Path, fixture_server: _Fixture
) -> None:
    """Review MAJOR-1: §5.2.6 Share again re-raises the CURRENT rev."""

    host = _host(config_dir, fixture_server, CountingKeyStore())
    host.offer(C.ConsentOffer.from_wire(_offer()))
    host.decline(TENANT, 1, surface="tui")
    assert host.offer(C.ConsentOffer.from_wire(_offer())).status == "suppressed_sticky"
    host.share_again(TENANT)
    again = host.offer(C.ConsentOffer.from_wire(_offer()))
    assert again.status == "queued" and again.row is not None
    assert again.row.mirror_seq == 1  # a NEW desktop request, not the denied one
    assert [(p.collection_rev, p.state) for p in host.pending()] == [(1, "pending")]
    assert host.accept(TENANT, 1, capability=True, signature=None, source="tui").status == (
        "granted"
    )


def test_share_again_after_revoke_re_grants_at_the_same_rev(
    config_dir: Path, fixture_server: _Fixture
) -> None:
    """Review MAJOR-1 / RFC §5.9: re-grant after a revoke at the same rev succeeds."""

    host = _host(config_dir, fixture_server, CountingKeyStore())
    host.offer(C.ConsentOffer.from_wire(_offer()))
    host.accept(TENANT, 1, capability=True, signature=None, source="tui")
    assert host.revoke(TENANT).status == "revoked"
    host.share_again(TENANT)
    again = host.offer(C.ConsentOffer.from_wire(_offer(revocation_gen=1)))
    assert again.status == "queued"
    assert host.accept(TENANT, 1, capability=True, signature=None, source="tui").status == (
        "granted"
    )
    grants = [r for r in fixture_server.guard_requests() if r["path"] == "/v1/guard/consents"]
    assert [g["body"]["payload"]["revocation_gen"] for g in grants] == [0, 1]
    assert _state(host) == "live"


def test_pending_row_is_refreshed_when_the_server_offer_changes_at_the_same_rev(
    config_dir: Path, fixture_server: _Fixture
) -> None:
    host = _host(config_dir, fixture_server, CountingKeyStore())
    host.offer(C.ConsentOffer.from_wire(_offer()))
    # Identical: a duplicate, nothing re-filed.
    assert host.offer(C.ConsentOffer.from_wire(_offer())).status == "duplicate"
    for over, seq in (({"rendered_terms_digest": TERMS_2}, 1), ({"revocation_gen": 3}, 2)):
        merged = {"rendered_terms_digest": TERMS_2, **over}
        outcome = host.offer(C.ConsentOffer.from_wire(_offer(**merged)))
        assert outcome.status == "queued" and outcome.row is not None
        assert outcome.row.mirror_seq == seq
    (row,) = host.pending()
    assert (row.terms_digest, row.revocation_gen) == (TERMS_2, 3)
    host.accept(TENANT, 1, capability=True, signature=None, source="tui")
    (grant,) = fixture_server.guard_requests()
    assert grant["body"]["payload"]["terms_digest"] == TERMS_2
    assert grant["body"]["payload"]["revocation_gen"] == 3


def test_revoke_during_an_in_flight_grant_wins_locally(config_dir: Path) -> None:
    """Security S-1: revoke-wins (§5.4, §5.7d) holds on the client too."""

    transport = _Hooked()
    host = C.GuardConsentHost(config_dir, transport=transport, key_store=CountingKeyStore())
    host.offer(C.ConsentOffer.from_wire(_offer()))
    seen: dict[str, Any] = {}

    def revoke_now() -> None:
        seen["outcome"] = host.revoke(TENANT)
        seen["sticky"] = host.sticky(TENANT)

    transport.during_grant = revoke_now
    outcome = host.accept(TENANT, 1, capability=True, signature=None, source="tui")
    assert outcome.status == "revoked_first" and outcome.code == "guard_revoked_locally"
    assert seen["sticky"] == "revoked"
    # The grant landed, so the revoke is sent AGAIN after it: the first one may
    # have reached the server before the grant did.
    assert transport.calls == ["grant", "revoke", "revoke"]
    assert _state(host) == "revoked"
    assert host.sticky(TENANT) == "revoked"
    assert host.prompt(TENANT, 1).state == "superseded"  # type: ignore[union-attr]
    assert "grant" not in [n["kind"] for n in host.notices()]
    # Prompting stays suppressed.
    assert host.offer(C.ConsentOffer.from_wire(_offer(collection_rev=2))).status == (
        "suppressed_sticky"
    )


def test_revoke_during_a_grant_the_server_then_refuses_keeps_the_local_origin(
    config_dir: Path,
) -> None:
    from local_operator.clients.radient import APIError

    transport = _Hooked()
    transport.grant_error = APIError("stale", code="guard_revocation_stale")
    host = C.GuardConsentHost(config_dir, transport=transport, key_store=CountingKeyStore())
    host.offer(C.ConsentOffer.from_wire(_offer()))
    transport.during_grant = lambda: host.revoke(TENANT)
    outcome = host.accept(TENANT, 1, capability=True, signature=None, source="tui")
    assert outcome.status == "revoked_first"
    assert host.sticky(TENANT) == "revoked"
    assert "console_revoke" not in [n["kind"] for n in host.notices()]
    assert host.pending() == []


def test_a_racing_second_accept_finds_the_row_claimed_and_sends_nothing(
    config_dir: Path,
) -> None:
    """Review MINOR-3 / security S-3: one answer resolves the one row (§5.2.3)."""

    transport = _Hooked()
    host = C.GuardConsentHost(config_dir, transport=transport, key_store=CountingKeyStore())
    host.offer(C.ConsentOffer.from_wire(_offer()))
    seen: dict[str, Any] = {}

    def second_answer() -> None:
        other = C.GuardConsentHost(config_dir, transport=transport, key_store=CountingKeyStore())
        seen["second"] = other.accept(TENANT, 1, capability=False, signature=True, source="desktop")

    transport.during_grant = second_answer
    assert host.accept(TENANT, 1, capability=True, signature=None, source="tui").status == (
        "granted"
    )
    assert seen["second"].status == "refused"
    assert seen["second"].code == "guard_prompt_not_pending"
    assert transport.calls == ["grant"]


def test_a_failed_grant_releases_the_claim_and_a_crashed_claim_expires(
    config_dir: Path,
) -> None:
    from local_operator.clients.radient import APIError

    now = [1_000_000.0]
    transport = _Hooked()
    transport.grant_error = APIError("down", code="unavailable")
    host = C.GuardConsentHost(
        config_dir, transport=transport, key_store=CountingKeyStore(), clock=lambda: now[0]
    )
    host.offer(C.ConsentOffer.from_wire(_offer()))
    assert host.accept(TENANT, 1, capability=True, signature=None, source="tui").status == (
        "failed"
    )
    assert [p.state for p in host.pending()] == ["pending"]
    # A process that died mid-commit leaves the claim; the lease hands it back.
    assert host._claim(TENANT, 1) is not None
    assert host.pending() == []
    now[0] += C.CLAIM_LEASE_S - 1
    host.fold_desktop_answers()
    assert host.pending() == []
    now[0] += 2
    host.fold_desktop_answers()
    assert [p.state for p in host.pending()] == ["pending"]


def test_failed_revoke_is_retried_after_the_team_membership_lapses(boundary_rig: Any) -> None:
    """Review MINOR-4: revoke has no membership precondition (§5.4)."""

    root, fx = boundary_rig
    host = _host(root, fx, CountingKeyStore())
    host.offer(C.ConsentOffer.from_wire(_offer()))
    host.accept(TENANT, 1, capability=True, signature=None, source="tui")
    fx.revoke_reply = (503, {"error": "refused", "code": "unavailable"})
    assert host.revoke(TENANT).status == "failed"
    fx.revoke_reply = (200, {"result": {}})
    fx.memberships = [_membership("none")]
    el.reset_memo()
    before = len(fx.guard_requests())
    # L2a QA Q4: driven through the REAL boundary, not ``check_point`` directly
    # -- the retry used to sit behind ``if orgs:`` and never ran for a lapsed
    # member at sign-in / daemon start / the 6 h tick.
    enrol.run_boundary(root, "sign-in", force=True)
    assert C.team_tenants(root) == []
    sent = fx.guard_requests()[before:]
    assert [(r["method"], r["path"]) for r in sent] == [("POST", "/v1/guard/consents/revoke")]
    assert _state(host) == "revoked"
    # Settled: the next boundary sends nothing more.
    after = len(fx.guard_requests())
    enrol.run_boundary(root, "tick", force=True)
    assert fx.guard_requests()[after:] == []


# ---------------------------------------------------------------------------
# Round 1 remediation: the install key store never mistakes a failure for "absent"
# ---------------------------------------------------------------------------


class _Proc:
    def __init__(self, returncode: int, stdout: str = "", stderr: str = "") -> None:
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


INSTALL_ID = "0123456789abcdef0123456789abcdef"


@pytest.mark.parametrize(
    ("rc", "expect"), [(44, None), (51, "error"), (36, "error"), (0, "ab" * 32)]
)
def test_keychain_only_item_not_found_reads_as_absent(
    monkeypatch: pytest.MonkeyPatch, rc: int, expect: str | None
) -> None:
    """Security S-4 / review MINOR-2. ``subprocess.run`` is faked: no Keychain is touched."""

    argv: list[list[str]] = []

    def fake_run(cmd: list[str], **kw: Any) -> _Proc:
        argv.append(cmd)
        return _Proc(rc, stdout=("ab" * 32 + "\n") if rc == 0 else "")

    monkeypatch.setattr(install_key.subprocess, "run", fake_run)
    store = install_key.KeychainKeyStore()
    if expect == "error":
        with pytest.raises(install_key.GuardKeyStoreError):
            store.load(INSTALL_ID)
    else:
        assert store.load(INSTALL_ID) == expect
    # Security N-1: the absolute binary, never a PATH lookup.
    assert argv[0][0] == "/usr/bin/security"


def test_keychain_refuses_a_malformed_install_id_before_any_subprocess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("no subprocess for a malformed install id")

    monkeypatch.setattr(install_key.subprocess, "run", boom)
    store = install_key.KeychainKeyStore()
    for bad in ('x" -w "evil', "A" * 32, ""):
        with pytest.raises(install_key.GuardKeyStoreError):
            store.store(bad, "ab" * 32)


@pytest.mark.parametrize(
    ("rc", "stderr", "expect"),
    [(1, "", None), (1, "Cannot autolaunch D-Bus without X11", "error"), (2, "", "error")],
)
def test_secret_tool_only_a_silent_exit_1_reads_as_absent(
    monkeypatch: pytest.MonkeyPatch, rc: int, stderr: str, expect: str | None
) -> None:
    monkeypatch.setattr(install_key.subprocess, "run", lambda cmd, **kw: _Proc(rc, stderr=stderr))
    store = install_key.SecretToolKeyStore("/usr/bin/secret-tool")
    if expect == "error":
        with pytest.raises(install_key.GuardKeyStoreError):
            store.load(INSTALL_ID)
    else:
        assert store.load(INSTALL_ID) is None


class _FailingReadStore(CountingKeyStore):
    def load(self, install_id: str) -> str | None:
        raise install_key.GuardKeyStoreError("locked")


def test_a_failed_key_read_never_mints_a_replacement(config_dir: Path) -> None:
    store = _FailingReadStore()
    with pytest.raises(install_key.GuardKeyStoreError):
        install_key.get_or_create(store, INSTALL_ID)
    assert store.writes == 0


class _LosesTheRace(CountingKeyStore):
    """``store`` finds a racing creator's item already there (Keychain without -U)."""

    def __init__(self, winner_hex: str) -> None:
        super().__init__()
        self._winner = winner_hex

    def store(self, install_id: str, secret_hex: str) -> None:
        self.writes += 1
        self.items[install_id] = self._winner
        raise install_key.GuardKeyStoreError("duplicate item")


def test_a_creator_that_loses_the_race_signs_with_the_winners_key(config_dir: Path) -> None:
    winner_hex = "11" * 32
    key, created = install_key.get_or_create(
        _LosesTheRace(winner_hex), INSTALL_ID, lock_path=install_key.lock_file(config_dir)
    )
    assert not created
    assert install_key.public_raw(key) == install_key.public_raw(
        install_key._private_from_hex(winner_hex)
    )


def test_file_key_store_create_never_overwrites_this_installs_key(config_dir: Path) -> None:
    store = install_key.FileKeyStore(config_dir)
    first, _ = install_key.get_or_create(store, INSTALL_ID)
    store.store(INSTALL_ID, "22" * 32)  # a racing second creator
    assert store.load(INSTALL_ID) == first.private_bytes_raw().hex()
    # A key left by a PREVIOUS install id is replaced, not kept.
    store.store("f" * 32, "33" * 32)
    assert store.load("f" * 32) == "33" * 32
    assert not list(install_key.key_file(config_dir).parent.glob("*.tmp"))


# ---------------------------------------------------------------------------
# L2b round 1 remediation: the L2a deferrals and copy C1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scope", sorted(C.UNMEASURED_SCOPES))
def test_an_offer_naming_an_unmeasured_scope_is_refused_whole(config_dir: Path, scope: str) -> None:
    """Copy round 1, C1: no consent can hold a scope whose revoke copy needs X."""

    with pytest.raises(C.GuardConsentRefused) as refused:
        C.ConsentOffer.from_wire(_offer(scopes=["decisions", scope]))
    assert refused.value.code == "guard_scope_unavailable"
    assert not C.GuardConsentStore(config_dir).exists()


def test_an_in_flight_grant_never_erases_a_newer_sticky_decline(config_dir: Path) -> None:
    """L2a review round 2, MINOR-R2-1 (the reviewer's probe): any sticky state wins."""

    transport = _Hooked()
    host = C.GuardConsentHost(config_dir, transport=transport, key_store=CountingKeyStore())
    host.offer(C.ConsentOffer.from_wire(_offer()))

    def newer_row_declined() -> None:
        assert host.offer(C.ConsentOffer.from_wire(_offer(collection_rev=2))).status == "queued"
        host.decline(TENANT, 2, surface="tui")

    transport.during_grant = newer_row_declined
    outcome = host.accept(TENANT, 1, capability=True, signature=None, source="tui")
    assert outcome.status == "revoked_first"
    assert host.sticky(TENANT) == "declined"  # the later answer is kept
    assert _state(host) != "live"
    assert transport.calls == ["grant", "revoke"]  # the landed grant is undone
    assert "grant" not in [n["kind"] for n in host.notices()]
    # And the member is not asked again at the next admission point.
    assert host.offer(C.ConsentOffer.from_wire(_offer(collection_rev=2))).status == (
        "suppressed_sticky"
    )


def test_the_claim_binds_the_digest_the_person_was_shown(config_dir: Path) -> None:
    """L2a review round 2, MINOR-R2-2: a same-rev replace between render and claim."""

    transport = _Hooked()
    host = C.GuardConsentHost(config_dir, transport=transport, key_store=CountingKeyStore())
    shown = host.offer(C.ConsentOffer.from_wire(_offer())).row
    assert shown is not None
    # The server's immutables change at the same rev after the card rendered.
    assert host.offer(C.ConsentOffer.from_wire(_offer(revocation_gen=4))).status == "queued"
    with pytest.raises(C.GuardConsentRefused) as refused:
        host.accept(
            TENANT, 1, capability=True, signature=None, source="tui", expected_digest=shown.digest
        )
    assert refused.value.code == "guard_prompt_changed"
    assert transport.calls == []
    assert [p.state for p in host.pending()] == ["pending"]
    current = host.prompt(TENANT, 1)
    assert current is not None
    assert host.accept(
        TENANT, 1, capability=True, signature=None, source="tui", expected_digest=current.digest
    ).status == ("granted")


def test_a_lease_expired_grant_is_settled_not_revoked(config_dir: Path) -> None:
    """L2a security round 2, S-6 (the reviewer's interleaving, injected clock)."""

    now = [1_000_000.0]
    transport = _Hooked()
    host = C.GuardConsentHost(
        config_dir, transport=transport, key_store=CountingKeyStore(), clock=lambda: now[0]
    )
    host.offer(C.ConsentOffer.from_wire(_offer()))
    seen: dict[str, Any] = {}

    def laptop_sleeps_then_member_answers_again() -> None:
        now[0] += C.CLAIM_LEASE_S + 1
        host.fold_desktop_answers()  # the next admission point releases the lease
        assert [p.state for p in host.pending()] == ["pending"]
        seen["second"] = host.accept(TENANT, 1, capability=True, signature=None, source="tui")

    transport.during_grant = laptop_sleeps_then_member_answers_again
    first = host.accept(TENANT, 1, capability=True, signature=None, source="tui")
    assert seen["second"].status == "granted"
    assert first.status == "granted"  # settled by the other answer, not a revoke
    assert transport.calls == ["grant", "grant"]
    assert _state(host) == "live"
    assert host.sticky(TENANT) is None
    assert [n["kind"] for n in host.notices()] == ["grant"]


def test_a_lease_released_grant_that_nobody_re_answered_is_recorded(config_dir: Path) -> None:
    """S-6, the other arm: the row is pending again and this grant is the answer."""

    now = [1_000_000.0]
    transport = _Hooked()
    host = C.GuardConsentHost(
        config_dir, transport=transport, key_store=CountingKeyStore(), clock=lambda: now[0]
    )
    host.offer(C.ConsentOffer.from_wire(_offer()))

    def laptop_sleeps() -> None:
        now[0] += C.CLAIM_LEASE_S + 1
        host.fold_desktop_answers()

    transport.during_grant = laptop_sleeps
    assert host.accept(TENANT, 1, capability=True, signature=None, source="tui").status == (
        "granted"
    )
    assert transport.calls == ["grant"]
    assert _state(host) == "live"
    assert host.prompt(TENANT, 1).state == "accepted"  # type: ignore[union-attr]


def test_a_keep_current_answer_during_an_in_flight_widening_wins(config_dir: Path) -> None:
    """L2b security round 2, S-9 (the reviewer's probe): a later "Keep current"
    on the widening this grant carries is never answered with a silent ``granted``."""

    now = [1_000_000.0]
    transport = _Hooked()
    host = C.GuardConsentHost(
        config_dir, transport=transport, key_store=CountingKeyStore(), clock=lambda: now[0]
    )
    host.offer(C.ConsentOffer.from_wire(_offer()))
    assert host.accept(TENANT, 1, capability=True, signature=None, source="tui").status == (
        "granted"
    )
    widened = _offer(
        collection_rev=2,
        scopes=["decisions", "posture", "task_time"],
        added_scopes=["posture"],
        reason="widened",
    )
    assert host.offer(C.ConsentOffer.from_wire(widened)).status == "queued"

    def lease_expires_then_member_keeps_current() -> None:
        now[0] += C.CLAIM_LEASE_S + 1
        host.fold_desktop_answers()
        host.decline(TENANT, 2, surface="desktop")  # "Keep current": no sticky row

    transport.during_grant = lease_expires_then_member_keeps_current
    outcome = host.accept(TENANT, 2, capability=True, signature=None, source="tui")
    assert outcome.status == "revoked_first"
    # The widened grant reached the server, so it is undone, never left standing.
    assert transport.calls == ["grant", "grant", "revoke"]
    assert _state(host) != "live"
    assert [n["kind"] for n in host.notices()] == ["grant", "revoke"]


def test_two_openers_of_a_generation_1_store_never_race_the_migration(
    config_dir: Path,
) -> None:
    """L2b review round 2, R2-1: the opener that waited on the lock re-reads the
    version and skips the ``ALTER`` the other opener already ran."""

    import sqlite3

    host = C.GuardConsentHost(config_dir, transport=_Hooked(), key_store=CountingKeyStore())
    host.offer(C.ConsentOffer.from_wire(_offer()))
    path = C.guard_consent_path(config_dir)
    conn = sqlite3.connect(path, isolation_level=None)
    conn.execute("ALTER TABLE prompts DROP COLUMN claim")
    conn.execute("PRAGMA user_version = 1")
    # The other opener: holds the write lock across this opener's version read.
    conn.execute("BEGIN IMMEDIATE")
    result: dict[str, Any] = {}

    def second_opener() -> None:
        try:
            C.GuardConsentStore(config_dir).connect().close()
            result["ok"] = True
        except BaseException as exc:  # noqa: BLE001 - surfaced by the assert below
            result["error"] = exc

    thread = threading.Thread(target=second_opener)
    thread.start()
    thread.join(0.5)  # it has read version 1 and now waits on BEGIN IMMEDIATE
    assert thread.is_alive()
    conn.execute("ALTER TABLE prompts ADD COLUMN claim TEXT")
    conn.execute(f"PRAGMA user_version = {C.GUARD_CONSENT_SCHEMA_VERSION}")
    conn.execute("COMMIT")
    conn.close()
    thread.join(10)
    assert result == {"ok": True}
    assert [p.claim for p in host.pending()] == [""]


def test_a_revoke_during_a_grant_writes_one_revoke_receipt(config_dir: Path) -> None:
    """L2a QA Q5: one stop, one receipt (the re-send after the grant writes none)."""

    transport = _Hooked()
    host = C.GuardConsentHost(config_dir, transport=transport, key_store=CountingKeyStore())
    host.offer(C.ConsentOffer.from_wire(_offer()))
    transport.during_grant = lambda: host.revoke(TENANT)
    host.accept(TENANT, 1, capability=True, signature=None, source="tui")
    assert transport.calls == ["grant", "revoke", "revoke"]
    assert [n["kind"] for n in host.notices()].count("revoke") == 1


def test_a_generation_1_store_is_migrated_in_place(config_dir: Path) -> None:
    """Schema 1 (L2a) -> 2 adds ``prompts.claim``; existing rows read as unclaimed."""

    import sqlite3

    host = C.GuardConsentHost(config_dir, transport=_Hooked(), key_store=CountingKeyStore())
    host.offer(C.ConsentOffer.from_wire(_offer()))
    path = C.guard_consent_path(config_dir)
    conn = sqlite3.connect(path, isolation_level=None)
    conn.execute("ALTER TABLE prompts DROP COLUMN claim")
    conn.execute("PRAGMA user_version = 1")
    conn.close()
    rows = host.pending()
    assert [(p.collection_rev, p.claim) for p in rows] == [(1, "")]
    conn = sqlite3.connect(path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == C.GUARD_CONSENT_SCHEMA_VERSION
    conn.close()
    assert host.accept(TENANT, 1, capability=True, signature=None, source="tui").status == (
        "granted"
    )
