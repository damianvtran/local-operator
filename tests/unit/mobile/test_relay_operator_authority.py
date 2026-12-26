"""The relay's half of stage D: pairing, challenges, and the narrowed body scrub.

WHAT THE RELAY IS ALLOWED TO DO, and why each cell exists. The measured threat
(#1310) is a same-uid process — the model's own ``bash`` tool — that reads the
session record and drives the loopback control socket. The relay's HTTP surface is
reachable by the same class of process with the portal password, so the question
this file answers is not "can an attacker reach it" (they can) but "can reaching
it produce authority" (it cannot):

* ``/api/pair`` is a COURIER's endpoint: it checks a code the operator minted and
  records a public key. It holds no operator key, so it cannot make anything a
  signer — the cell asserts the PENDING state it leaves behind is inert;
* ``/api/sessions/<id>/operator/challenge`` mints nothing itself: it forwards one
  ordinary frame on the connection it already has. A challenge is worth exactly one
  signature, which only the paired phone can make;
* the body scrub DROPS ``operator_cap`` (machine-held proof material, mintable here,
  therefore forgeable from outside) and ADMITS ``operator_sig``/``operator_key_id``/
  ``operator_cert`` (unforgeable, single-use, worthless to replay), which is the
  narrowing stage D was written to make.

The runtime's judgement of a signature is not re-tested here — the seam file owns
that — so ``daemon.request`` is spied on where the claim is about what the relay
FORWARDS. Isolated config dir; never a real keychain.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from starlette.testclient import TestClient

from local_operator.mobile.daemon import MobileDaemon, SessionEntry, build_app
from local_operator.mobile.types import SessionRecord
from local_operator.operator import devices


def _record(*, pid: int = 4242, session_id: str = "relay-session") -> SessionRecord:
    return SessionRecord(
        pid=pid,
        kind="tui",
        session_id=session_id,
        conversation_name="relay fixture",
        cwd="/tmp",
        model_label="fixture",
        control_port=1,
        control_key="fixture-key",
    )


def _logged_in(daemon: MobileDaemon, password: str = "pw123") -> TestClient:
    client = TestClient(build_app(daemon), follow_redirects=False)
    client.post("/login", data={"password": password})
    return client


def _point() -> bytes:
    key = ec.generate_private_key(ec.SECP256R1())
    return key.public_key().public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)


# ---------------------------------------------------------------------------
# Pairing: the relay is a courier and the cell says what that buys it
# ---------------------------------------------------------------------------


def test_pairing_requires_the_cookie_and_a_live_code(tmp_path: Path, monkeypatch) -> None:
    """Three refusals, and the third is the one that matters.

    An unauthenticated caller gets 401. A wrong code and NO LIVE CODE are answered
    identically, deliberately: distinguishing them would tell a guesser whether a
    pairing window is open on this machine, which is the one fact they need to time
    an attempt.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password="pw123")
    anonymous = TestClient(build_app(daemon), follow_redirects=False)

    spki = base64.urlsafe_b64encode(_point()).decode().rstrip("=")
    unauthenticated = anonymous.post("/api/pair", json={"code": "x", "spki": spki, "name": "p"})
    assert unauthenticated.status_code == 401, unauthenticated.text

    client = _logged_in(daemon)
    # No code has been minted on this machine yet.
    assert (
        client.post("/api/pair", json={"code": "00" * 16, "spki": spki, "name": "p"}).status_code
        == 403
    )

    code = devices.begin_pairing(tmp_path)
    wrong = client.post("/api/pair", json={"code": "ff" * 16, "spki": spki, "name": "p"})
    assert wrong.status_code == 403, wrong.text
    assert wrong.json() == {"error": "that pairing code is not valid"}
    assert devices.list_pending(tmp_path) == [], "a refused claim left a request behind"

    accepted = client.post("/api/pair", json={"code": code, "spki": spki, "name": "my phone"})
    assert accepted.status_code == 200, accepted.text
    device_id = accepted.json()["device_id"]
    pending = devices.list_pending(tmp_path)
    assert [row["device_id"] for row in pending] == [device_id]
    # WHAT THE RELAY BOUGHT ITSELF: nothing. A pending request is not a device and
    # carries no signature, so nothing on this machine may sign for that phone yet.
    assert devices.list_devices(tmp_path) == []
    assert devices.paired_certificate(tmp_path) is None


def test_pairing_refuses_a_public_point_that_is_not_a_p256_point(
    tmp_path: Path, monkeypatch
) -> None:
    """The phone's key is the first wire value this endpoint sees, and it is bounded.

    A caller that sends a private key, a blob or an empty string is refused before
    anything is written — a pending request the operator might later sign is the
    wrong place to discover that parsing failed.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password="pw123")
    client = _logged_in(daemon)
    code = devices.begin_pairing(tmp_path)
    for bad in ("", "Zm9vYmFy", base64.urlsafe_b64encode(b"\x04" + b"\x00" * 4).decode()):
        reply = client.post("/api/pair", json={"code": code, "spki": bad, "name": "p"})
        assert reply.status_code == 422, (bad, reply.text)
    assert devices.list_pending(tmp_path) == []


def test_a_revoked_device_cannot_re_pair(tmp_path: Path, monkeypatch) -> None:
    """Un-revocation by re-pairing is closed by the DERIVED id.

    A revoked phone that claims a fresh code would otherwise get a brand new
    certificate and quietly become a signer again. The id is derived from the key,
    so the relay asks the revocation list about the same string the revocation
    named, and refuses.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password="pw123")
    client = _logged_in(daemon)
    point = _point()
    device_id = devices.new_device_id(point)
    devices.record_revocation(tmp_path, device_id)

    code = devices.begin_pairing(tmp_path)
    reply = client.post(
        "/api/pair",
        json={
            "code": code,
            "spki": base64.urlsafe_b64encode(point).decode().rstrip("="),
            "name": "p",
        },
    )
    assert reply.status_code == 403, reply.text
    assert reply.json() == {"error": "this device has been revoked", "code": "pair_device_revoked"}
    assert devices.list_pending(tmp_path) == []


def _install_operator_key(config_root: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A real ``file-only`` operator key and the anchor naming it.

    The ``file-only`` backend is the only one a test may create — the Secure
    Enclave cannot be created in a throwaway keychain, and writing the operator's
    login keychain is forbidden — and the anchor root is patched in-process so no
    privileged path is written. Nothing here can raise a keychain prompt.
    """
    from local_operator.operator.keychain import FILE_ONLY
    from local_operator.operator.sign import anchor_for_handle, create_key

    anchor_root = config_root / "anchor-root"
    anchor_root.mkdir(exist_ok=True)
    monkeypatch.setattr(
        "local_operator.operator.trust._ANCHOR_ROOT_OVERRIDE", anchor_root, raising=False
    )
    handle = create_key(config_root=config_root, preference=FILE_ONLY)
    return anchor_for_handle(handle, label="relay-test")


def test_pair_status_reports_pending_then_the_certificate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one way the phone ever learns the string it must present.

    The certificate is minted on the MACHINE by the operator's gesture, so the
    phone reads it back from here. It is public data — a signed statement over a
    public key — and the cell asserts the response holds no private material and no
    field the phone could use to mint anything.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    anchor = _install_operator_key(tmp_path, monkeypatch)
    daemon = MobileDaemon(port=0, password="pw123")
    client = _logged_in(daemon)

    point = _point()
    device_id = devices.new_device_id(point)
    before = client.get(f"/api/pair/{device_id}")
    assert before.status_code == 200
    assert before.json() == {"paired": False, "device_id": device_id}

    from local_operator.operator.sign import issue_device_cert, load_signer
    from local_operator.operator.verify import read_device_cert

    signer = load_signer(config_root=tmp_path, backend_name="file-only")
    assert signer is not None, "the fixture's operator key did not load"
    try:
        certificate = issue_device_cert(
            device_spki=point, device_id=device_id, label="my phone", signer=signer
        )
    finally:
        signer.close()
    parsed = read_device_cert(certificate)
    assert parsed is not None
    devices.write_device_cert(
        tmp_path, certificate=certificate, parsed=parsed, operator_key_id=anchor.key_id
    )

    after = client.get(f"/api/pair/{device_id}")
    assert after.status_code == 200, after.text
    body = after.json()
    assert body["paired"] is True
    assert body["device_id"] == device_id
    assert body["certificate"] == certificate
    assert body["operator_key_id"] == anchor.key_id
    assert body["scope"] == ["loosen", "approve"]
    # No private half, and nothing that could sign: the response is a statement, an
    # id and a scope.
    assert "private" not in after.text.lower()
    assert set(body) == {
        "paired",
        "device_id",
        "certificate",
        "operator_key_id",
        # The installed anchor's PUBLIC point (B2), so the phone can verify its own
        # certificate; "" here because this cell installs no root-owned anchor.
        "operator_spki",
        "scope",
        "exp",
        "name",
        # WHETHER THE MACHINE CAN HONOUR A SIGNATURE AT ALL (UX round 6, U2). This
        # is the one fact the phone cannot read for itself, and the one its success
        # box used to assert without knowing: between `lop operator init` (which only
        # stages the anchor) and `lop operator install` (the privileged step) a
        # correctly paired device signs and the runtime refuses every one of them.
        # Asserted against the SHARED predicate, so the three surfaces that answer
        # this question cannot drift into three answers.
        "authority_ready",
    }
    from local_operator.operator import operator_authority_unusable

    assert body["authority_ready"] is (not operator_authority_unusable()), body


def test_pair_status_refuses_a_device_id_that_is_not_an_id(tmp_path: Path, monkeypatch) -> None:
    """The path parameter becomes a filename, so a traversal is a 422 not a read."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password="pw123")
    client = _logged_in(daemon)
    reply = client.get("/api/pair/..%2F..%2Fetc")
    assert reply.status_code in (404, 422), reply.text


# ---------------------------------------------------------------------------
# The challenge: pass-through, and none of it minted here
# ---------------------------------------------------------------------------


def test_the_challenge_endpoint_forwards_one_ordinary_frame(tmp_path: Path, monkeypatch) -> None:
    """THE PASS-THROUGH, and the two fields it refuses to carry.

    The challenge rides the relay's EXISTING session connection — the runtime binds
    it to that connection, so a challenge minted anywhere else would be refused —
    and the endpoint's own body is stripped of every authority field, because its
    only output is a challenge. A body carrying a signature here is a caller
    confusing two endpoints, and relaying it would push a half-finished frame
    through the ordinary path.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password="pw123")
    record = _record(session_id="challenge-session")
    daemon.table.entries[record.pid] = SessionEntry(record)
    seen: list[tuple[Any, ...]] = []

    async def fake_request(pid: int, op: str, **fields: Any) -> dict[str, Any]:
        seen.append((pid, op, fields))
        return {"op": "ack", "req": 1, "challenge": "ab" * 32, "expires_s": 30}

    monkeypatch.setattr(daemon, "request", fake_request)
    client = _logged_in(daemon)

    reply = client.post(
        "/api/sessions/challenge-session/operator/challenge",
        json={
            "action": "loosen",
            "request_id": "",
            "operator_cap": "cd" * 32,
            "operator_sig": "ee" * 8,
            "operator_key_id": "ff" * 16,
            "operator_cert": "cert",
        },
    )
    assert reply.status_code == 200, reply.text
    body = reply.json()
    assert body["challenge"] == "ab" * 32
    assert body["expires_s"] == 30
    assert body["session_id"] == "challenge-session"
    assert body["action"] == "loosen"

    assert len(seen) == 1
    pid, op, fields = seen[0]
    assert (pid, op) == (record.pid, "operator_challenge")
    assert fields == {
        "action": "loosen",
        "request_id": "",
    }, "the relay forwarded an authority field on the challenge endpoint"


def test_the_challenge_endpoint_refuses_an_unknown_action_or_session(
    tmp_path: Path, monkeypatch
) -> None:
    """A named action and a live session, or nothing is minted.

    ``action`` chooses what the signature will be accepted FOR, so an unrecognised
    one is a 422 rather than a guess; an unknown session is a 409 — the same answer
    every other command route gives, because it is the same fact.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password="pw123")
    record = _record(session_id="live-session")
    daemon.table.entries[record.pid] = SessionEntry(record)
    client = _logged_in(daemon)

    bad_action = client.post(
        "/api/sessions/live-session/operator/challenge",
        json={"action": "everything", "request_id": ""},
    )
    assert bad_action.status_code == 422, bad_action.text

    missing_session = client.post(
        "/api/sessions/nowhere/operator/challenge", json={"action": "loosen", "request_id": ""}
    )
    assert missing_session.status_code == 409, missing_session.text


def test_the_challenge_endpoint_requires_the_cookie(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password="pw123")
    anonymous = TestClient(build_app(daemon), follow_redirects=False)
    reply = anonymous.post(
        "/api/sessions/anything/operator/challenge", json={"action": "loosen", "request_id": ""}
    )
    assert reply.status_code == 401, reply.text


# ---------------------------------------------------------------------------
# The scrub, narrowed: what the relay drops and what it now carries
# ---------------------------------------------------------------------------


def test_the_command_route_drops_the_capability_and_admits_the_signature(
    tmp_path: Path, monkeypatch
) -> None:
    """THE NARROWING, in one cell, on the one route that carries a command.

    Two directions, and they are not symmetrical:

    * ``operator_cap`` is DROPPED, permanently. It is machine-held proof material —
      the relay mints its own when it is the spawner — so a value arriving in an
      HTTP body can only be a forgery, and the relay holds none for a runtime it
      did not spawn anyway;
    * the three signature fields are ADMITTED, because the phone cannot be a signer
      while the relay refuses to carry its signature. They are unforgeable (the
      private half never leaves the device) and single-use (the challenge is popped
      by the runtime before verification), so replaying them from a local process
      gains nothing that reading the record did not already give it.

    ``operator_handshake`` is deliberately not in either list: the relay COMPUTES
    its own in ``request`` and overwrites whatever a body carried, so a forged one is
    replaced rather than refused.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password="pw123")
    record = _record(session_id="scrub-session")
    daemon.table.entries[record.pid] = SessionEntry(record)
    seen: list[dict[str, Any]] = []

    async def fake_request(pid: int, op: str, **fields: Any) -> dict[str, Any]:
        seen.append(dict(fields))
        return {"op": "ack", "detail": "ok"}

    monkeypatch.setattr(daemon, "request", fake_request)
    client = _logged_in(daemon)

    reply = client.post(
        "/api/sessions/scrub-session/command",
        json={
            "op": "slash_result",
            "command": "approvals",
            "args": "auto",
            "images": [],
            "operator_cap": "aa" * 32,
            "operator_sig": "bb" * 8,
            "operator_key_id": "cc" * 16,
            "operator_cert": "operator-signed-statement",
        },
    )
    assert reply.status_code == 200, reply.text
    assert len(seen) == 1
    forwarded = seen[0]
    assert "operator_cap" not in forwarded, "the relay forwarded a capability from a body"
    assert forwarded["operator_sig"] == "bb" * 8
    assert forwarded["operator_key_id"] == "cc" * 16
    assert forwarded["operator_cert"] == "operator-signed-statement"


def test_the_command_route_still_refuses_a_malformed_signature_field(
    tmp_path: Path, monkeypatch
) -> None:
    """Admitted is not unvalidated: the wire shape is checked before dispatch.

    A credential that reaches the seam untyped is a credential the seam has to
    defend against, so a non-hex signature or an over-long certificate is a 422 at
    the boundary rather than a runtime refusal later — the two cases read very
    differently to whoever is debugging a phone that cannot approve.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password="pw123")
    record = _record(session_id="scrub-session")
    daemon.table.entries[record.pid] = SessionEntry(record)
    client = _logged_in(daemon)

    base = {"op": "slash_result", "command": "approvals", "args": "auto", "images": []}
    for bad in (
        {"operator_sig": "not-hex"},
        {"operator_key_id": "short"},
        {"operator_cert": "x" * 5000},
    ):
        reply = client.post("/api/sessions/scrub-session/command", json={**base, **bad})
        assert reply.status_code == 422, (bad, reply.text)


def test_the_route_table_names_the_paths_this_build_actually_serves(
    tmp_path: Path, monkeypatch
) -> None:
    """A pin on the URLs, so the design document cannot drift from the code.

    The design writes ``POST /v1/mobile/operator/challenge``; THIS repository has
    no ``/v1/mobile`` namespace at all — every route it serves is under ``/api``
    (``mobile/daemon.py``'s route list, and the portal's ``api.ts``) — so the path
    implemented is ``/api/sessions/<id>/operator/challenge`` and the doc records the
    deviation. Pinned rather than left to a reader, because a second namespace
    invented to match a document is exactly the kind of duplication this project's
    conventions forbid.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password="pw123")
    app = build_app(daemon)
    paths = {getattr(route, "path", "") for route in app.routes}
    assert "/api/sessions/{session_id:str}/operator/challenge" in paths
    # The badge read (push/ack-sync S1): pinned here with the rest, because a
    # second namespace invented to match the ADR's example would be exactly the
    # drift this test exists to catch.
    assert "/api/attention/unread" in paths
    # The handle resolver (push/ack-sync S2): the ADR spells
    # ``GET /api/push/conversation/{handle}``; a drifted spelling here would
    # strand every cold tap on a push deep link.
    assert "/api/push/conversation/{handle:str}" in paths
    assert "/api/pair" in paths
    assert "/api/pair/{device_id:str}" in paths
    # The push device registry (push/ack-sync S4, ADR 0006 §3.1): the paths the
    # app's Settings and registration flows build against, pinned like the rest.
    assert "/api/push/register" in paths
    assert "/api/push/devices" in paths
    assert "/api/push/devices/{device_id:str}" in paths
    # …and the way BACK, which is a different kind of route: the only push path
    # that is not reachable from a device session (ADR 0006 §4 round 4 B1).
    assert "/api/push/devices/{device_id:str}/unrevoke" in paths
    # THE ONE NAMED EXCEPTION to "this relay has no /v1 namespace": an agent's
    # picture. It is deliberately the SAME path as the core server's
    # ``GET /v1/agents/{agent_id}/avatar`` (the frozen picture contract: a client
    # builds ``/v1/agents/{agent_id}/avatar?v=<sha>`` on every surface), and the
    # phone reaches only this relay, so the relay must answer there. It is a
    # READ: the phone has no picture editor, so no write verb may ever appear on
    # it. The rule still fails on any OTHER /v1 path -- the exception names one
    # route and one verb, it does not open the namespace.
    avatar_path = "/v1/agents/{agent_id:str}/avatar"
    assert avatar_path in paths
    avatar_methods = {
        method
        for route in app.routes
        if getattr(route, "path", "") == avatar_path
        for method in (getattr(route, "methods", None) or set())
    }
    assert avatar_methods <= {"GET", "HEAD"}, avatar_methods
    assert not [path for path in paths if path.startswith("/v1/") and path != avatar_path], paths


def test_the_portal_and_the_relay_agree_about_the_namespace() -> None:
    """The client that would have to use a ``/v1/mobile`` path does not have one.

    Read from ``api.ts``, which is the single place the portal builds URLs, so the
    deviation recorded in the design document is checkable against the code that
    would break if a second namespace were ever introduced.
    """
    api = (
        Path(__file__).resolve().parents[3] / "local_operator" / "mobile" / "web" / "src" / "api.ts"
    )
    source = api.read_text(encoding="utf-8")
    assert "/v1/mobile" not in source, "the portal and the relay disagree about the namespace"
    assert "/api/sessions/" in source, "the portal no longer targets the relay's routes"


def _anchor_with_revocation(monkeypatch, device_id: str) -> None:
    """Make `trust.load_anchor` report an anchor whose revocation list names a device.

    The ANCHOR is the authoritative list (the runtime consults it), and the local
    ``revoked.json`` under the config root is the relay's own copy. A test cannot
    create the root-owned file, so the root-owned FACT is supplied at the one read
    the guard performs — which is what makes this cell about the guard's CHOICE of
    list rather than about file permissions.
    """
    from local_operator.operator import trust

    def load(uid: Any = None) -> Any:
        return trust.AnchorLoad(
            anchor=trust.OperatorAnchor(
                key_id="00" * 16,
                spki=b"\x04" + b"\xab" * 64,
                backend="file-only",
                presence=False,
                label="test",
                created_at=0,
                devices=({"device_id": device_id, "revoked": True},),
            ),
            path=trust.anchor_path(uid),
            root_owned=True,
            reason="ok",
            exists=True,
        )

    monkeypatch.setattr(trust, "load_anchor", load)


def test_a_revocation_recorded_only_in_the_ANCHOR_still_stops_a_re_pair(
    tmp_path: Path, monkeypatch
) -> None:
    """UX round 6, U5: the two revocation lists disagreed, and the relay read the wrong one.

    Measured before this fix: with the revocation recorded in the ANCHOR but not in
    the local record — which is what an operator who edits the root-owned anchor
    produces, and the documented way to revoke a device whose certificate this
    machine still holds — ``POST /api/pair`` accepted a fresh code from that device
    with HTTP 200. The guard asked ``is_revoked_here``, the config-root copy, while
    the authoritative list lives in the anchor.
    """
    from local_operator.operator import devices as device_module

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password="pw123")
    client = _logged_in(daemon)
    point = _point()
    device_id = devices.new_device_id(point)
    _anchor_with_revocation(monkeypatch, device_id)

    # THE STATE THAT MATTERED: the anchor says revoked, the local record says nothing.
    assert device_module.is_revoked_here(tmp_path, device_id) is False
    assert device_module.is_revoked(tmp_path, device_id) is True

    code = devices.begin_pairing(tmp_path)
    reply = client.post(
        "/api/pair",
        json={
            "code": code,
            "spki": base64.urlsafe_b64encode(point).decode().rstrip("="),
            "name": "p",
        },
    )
    assert reply.status_code == 403, reply.text
    assert reply.json() == {
        "error": "this device has been revoked",
        "code": "pair_device_revoked",
    }, reply.text
    assert devices.list_pending(tmp_path) == []


def test_a_refused_command_carries_the_TYPED_code_to_the_phone(tmp_path: Path, monkeypatch) -> None:
    """UX round 6, U6: the phone needs the category, not English to pattern-match.

    The portal decided whether to re-sign by matching substrings of the runtime's
    sentence (``"only the operator can allow it"``), and that sentence has been
    rewritten twice between revisions. The runtime already sends a typed code, and
    the relay already decodes it into the exception — it simply rendered only the
    prose onto the wire.

    THE REAL ``daemon.request`` IS DRIVEN, not replaced: the cell stands a fake
    WRITER in for the session socket, reads the frame the relay really built, and
    answers it with the error frame a runtime sends. That keeps the decode, the
    raise and the route's rendering in one production path, which is the whole
    point of asserting the field rather than the sentence.
    """
    from local_operator.harness.approval import (
        OPERATOR_AUTHORITY_REQUIRED_UNCONFIGURED_NOTICE,
    )

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password="pw123")
    record = _record(session_id="typed-code-session")
    entry = SessionEntry(record)
    daemon.table.entries[record.pid] = entry

    class FakeWriter:
        """The session socket, in the one place this cell needs it: the write."""

        def __init__(self) -> None:
            self.written: list[dict[str, Any]] = []

        def write(self, payload: bytes) -> None:
            frame = json.loads(payload.decode())
            self.written.append(frame)
            # ANSWER AS THE RUNTIME WOULD, on the future the relay just parked:
            # a typed refusal with its copy, exactly the shape
            # `server._on_request` produces for an authority-increasing op.
            daemon._pending_reqs[(record.pid, frame["req"])].set_result(
                {
                    "op": "error",
                    "req": frame["req"],
                    "message": OPERATOR_AUTHORITY_REQUIRED_UNCONFIGURED_NOTICE,
                    "error_code": "operator_authority_unconfigured",
                    "error_trigger": "slash_result",
                }
            )

        async def drain(self) -> None:
            return None

    writer = FakeWriter()
    entry.writer = writer  # type: ignore[assignment]
    client = _logged_in(daemon)
    reply = client.post(
        "/api/sessions/typed-code-session/command",
        json={"op": "slash_result", "command": "approvals", "args": "auto", "images": []},
    )
    assert len(writer.written) == 1, writer.written
    assert reply.status_code == 422, reply.text
    body = reply.json()
    # The COPY is still carried verbatim, so every client that exists today is
    # unaffected: `error` keeps its shape and the new field is additive.
    assert "one approval and one admin password prompt" in body["error"], body
    # ...and the CATEGORY rides beside it, for a client that has to decide what to
    # offer next rather than reword a sentence it does not own.
    assert body["code"] == "operator_authority_unconfigured", body


def test_a_new_anchor_lifts_a_revocation_recorded_on_this_machine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q9-1's exact dead end, through the relay's own HTTP surface.

    The round-8 copy told a revoked phone's operator to create and install a new
    anchor. Measured on this head before the fix: the phone was STILL refused, because
    the relay's local record was honoured unconditionally and `lop operator init`
    does not touch it. A revocation is a statement by the operator key that signed the
    certificate, so a record stamped with a key that is no longer installed no longer
    names this device — which is the property this cell pins, at the guard a phone
    actually meets.
    """
    from local_operator.operator import trust
    from local_operator.operator.keychain import FILE_ONLY
    from local_operator.operator.sign import anchor_for_handle, create_key

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    anchor = _install_operator_key(tmp_path, monkeypatch)

    def load(which: Any) -> Any:
        return lambda uid=None: trust.AnchorLoad(
            anchor=which, path=trust.anchor_path(uid), root_owned=True, reason="ok", exists=True
        )

    monkeypatch.setattr(trust, "load_anchor", load(anchor))
    daemon = MobileDaemon(port=0, password="pw123")
    client = _logged_in(daemon)
    point = _point()
    device_id = devices.new_device_id(point)

    def claim() -> Any:
        code = devices.begin_pairing(tmp_path)
        return client.post(
            "/api/pair",
            json={
                "code": code,
                "spki": base64.urlsafe_b64encode(point).decode().rstrip("="),
                "name": "my phone",
            },
        )

    assert claim().status_code == 200, "the fixture's own pairing did not work"
    devices.record_revocation(tmp_path, device_id)
    assert claim().status_code == 403
    assert json.loads(devices.revoked_path(tmp_path).read_text())["operator_key_id"] == (
        anchor.key_id
    ), "the record was not stamped with the anchor it belongs to"

    # A GENUINELY NEW ANCHOR, and nothing runs `lop operator init` for it here: the
    # key is real and so is the statement, and only the root-owned INSTALL fact is
    # supplied, which is the one thing a test may not create.
    fresh = anchor_for_handle(
        create_key(config_root=tmp_path / "fresh", preference=FILE_ONLY), label="second"
    )
    assert fresh.key_id != anchor.key_id
    monkeypatch.setattr(trust, "load_anchor", load(fresh))
    assert claim().status_code == 200, "a superseded anchor's record still bricked the phone"


# ---------------------------------------------------------------------------
# The command path refuses a revoked device's certificate (C1)
# ---------------------------------------------------------------------------


def _paired_certificate(config_root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str, Any]:
    """A REAL operator-signed device certificate, the device id it names, and the anchor.

    Real rather than synthetic because the guard parses it with the same reader
    the runtime uses; a hand-rolled string would test a parser nobody ships.
    """
    from local_operator.operator.sign import issue_device_cert, load_signer

    anchor = _install_operator_key(config_root, monkeypatch)
    point = _point()
    device_id = devices.new_device_id(point)
    signer = load_signer(config_root=config_root, backend_name="file-only")
    assert signer is not None, "the fixture's operator key did not load"
    try:
        certificate = issue_device_cert(
            device_spki=point, device_id=device_id, label="my phone", signer=signer
        )
    finally:
        signer.close()
    return certificate, device_id, anchor


class _RecordingWriter:
    """The session socket: records every frame the relay really writes, and acks it."""

    def __init__(self, daemon: MobileDaemon, pid: int) -> None:
        self.written: list[dict[str, Any]] = []
        self._daemon = daemon
        self._pid = pid

    def write(self, payload: bytes) -> None:
        frame = json.loads(payload.decode())
        self.written.append(frame)
        self._daemon._pending_reqs[(self._pid, frame["req"])].set_result(
            {"op": "ack", "req": frame["req"], "detail": "ok"}
        )

    async def drain(self) -> None:
        return None


def _command_rig(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[MobileDaemon, _RecordingWriter, TestClient]:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password="pw123")
    record = _record(session_id="revoked-cert-session")
    entry = SessionEntry(record)
    writer = _RecordingWriter(daemon, record.pid)
    entry.writer = writer  # type: ignore[assignment]
    daemon.table.entries[record.pid] = entry
    return daemon, writer, _logged_in(daemon)


def _signed_command(certificate: str) -> dict[str, Any]:
    return {
        "op": "slash_result",
        "command": "approvals",
        "args": "auto",
        "images": [],
        "operator_sig": "bb" * 8,
        "operator_key_id": "cc" * 16,
        "operator_cert": certificate,
    }


@pytest.mark.parametrize("where", ["local-record", "anchor"])
def test_the_command_route_refuses_a_revoked_devices_certificate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    """C1: the phone kept approval authority after a LOCAL revocation.

    `lop operator devices --revoke` records the device in the relay's own
    ``revoked.json`` and deletes the stored certificate — but the phone keeps its
    copy, and the runtime re-checks only the root-owned anchor. Measured on
    origin/main: with the revocation in the local record only (``--print-only``, or
    before the privileged anchor write), the relay FORWARDED the certificate. Both
    lists must refuse it, before any frame is written or future parked.
    """
    daemon, writer, client = _command_rig(tmp_path, monkeypatch)
    certificate, device_id, _anchor = _paired_certificate(tmp_path, monkeypatch)
    if where == "local-record":
        devices.record_revocation(tmp_path, device_id)
    else:
        _anchor_with_revocation(monkeypatch, device_id)
        assert devices.is_revoked_here(tmp_path, device_id) is False
    assert devices.is_revoked(tmp_path, device_id) is True

    reply = client.post(
        "/api/sessions/revoked-cert-session/command", json=_signed_command(certificate)
    )
    assert reply.status_code == 403, reply.text
    assert reply.json() == {
        "error": (
            "This phone was removed on the computer it is connected to, and only that "
            "computer can bring it back — pairing again is refused until then. Bring it "
            "back there, then pair this phone again. Removing it on one computer does not "
            "remove it on your other computers."
        ),
        "code": "operator_device_revoked",
    }
    assert writer.written == [], "a revoked device's signature reached the session"
    assert daemon._pending_reqs == {}, "a refusal left a future parked"


def test_a_new_anchor_lifts_a_local_revocation_on_the_command_route_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R9-2 on the command path: a SUPERSEDED anchor's local record does not refuse.

    The command-route twin of
    ``test_a_new_anchor_lifts_a_revocation_recorded_on_this_machine``. The guard asks
    ``devices.is_revoked``, which ignores a ``revoked.json`` stamped with a key id
    that is no longer installed; a refactor to an unscoped local-only check would
    brick every re-anchored phone on this route while the ``/api/pair`` cell stayed
    green. So the same record that refuses under its own anchor must FORWARD once a
    genuinely new anchor is installed.
    """
    from local_operator.operator import trust
    from local_operator.operator.keychain import FILE_ONLY
    from local_operator.operator.sign import anchor_for_handle, create_key

    _daemon, writer, client = _command_rig(tmp_path, monkeypatch)
    certificate, device_id, anchor = _paired_certificate(tmp_path, monkeypatch)

    def load(which: Any) -> Any:
        return lambda uid=None: trust.AnchorLoad(
            anchor=which, path=trust.anchor_path(uid), root_owned=True, reason="ok", exists=True
        )

    def send() -> Any:
        return client.post(
            "/api/sessions/revoked-cert-session/command", json=_signed_command(certificate)
        )

    monkeypatch.setattr(trust, "load_anchor", load(anchor))
    devices.record_revocation(tmp_path, device_id)
    assert json.loads(devices.revoked_path(tmp_path).read_text())["operator_key_id"] == (
        anchor.key_id
    ), "the record was not stamped with the anchor it belongs to"
    refused = send()
    assert refused.status_code == 403, refused.text
    assert writer.written == []

    # Only the root-owned INSTALL fact is supplied; the key and anchor are real.
    fresh = anchor_for_handle(
        create_key(config_root=tmp_path / "fresh", preference=FILE_ONLY), label="second"
    )
    assert fresh.key_id != anchor.key_id
    monkeypatch.setattr(trust, "load_anchor", load(fresh))
    forwarded = send()
    assert forwarded.status_code == 200, "a superseded anchor's record still refused the command"
    assert writer.written[-1]["operator_cert"] == certificate


def test_the_command_route_still_forwards_a_live_devices_certificate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The control: a paired, un-revoked device's certificate is carried as before,
    and so is one the relay cannot parse — the runtime, not the courier, refuses that."""
    _daemon, writer, client = _command_rig(tmp_path, monkeypatch)
    certificate, device_id, _anchor = _paired_certificate(tmp_path, monkeypatch)
    assert devices.is_revoked(tmp_path, device_id) is False

    for presented in (certificate, "operator-signed-statement"):
        reply = client.post(
            "/api/sessions/revoked-cert-session/command", json=_signed_command(presented)
        )
        assert reply.status_code == 200, (presented, reply.text)
        assert writer.written[-1]["operator_cert"] == presented
    assert len(writer.written) == 2


def test_pair_status_carries_the_operator_public_key_the_certificate_verifies_against(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B2: the phone could not verify its own certificate — the key was never sent.

    The paired answer now carries the installed anchor's public point, which the
    cell proves by VERIFYING the returned certificate against it, the way a phone
    would. Only when the installed anchor is the certificate's signer: a superseded
    anchor's point would verify nothing. The unpaired answer is unchanged.
    """
    from local_operator.operator import trust
    from local_operator.operator.keychain import FILE_ONLY
    from local_operator.operator.sign import anchor_for_handle, create_key
    from local_operator.operator.verify import read_device_cert, verify_device_cert

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    certificate, device_id, anchor = _paired_certificate(tmp_path, monkeypatch)
    parsed = read_device_cert(certificate)
    assert parsed is not None
    devices.write_device_cert(
        tmp_path, certificate=certificate, parsed=parsed, operator_key_id=anchor.key_id
    )

    def installed(which: Any) -> Any:
        return lambda uid=None: trust.AnchorLoad(
            anchor=which, path=trust.anchor_path(uid), root_owned=True, reason="ok", exists=True
        )

    monkeypatch.setattr(trust, "load_anchor", installed(anchor))
    client = _logged_in(MobileDaemon(port=0, password="pw123"))

    unpaired = client.get(f"/api/pair/{devices.new_device_id(_point())}")
    assert set(unpaired.json()) == {"paired", "device_id"}, unpaired.text

    body = client.get(f"/api/pair/{device_id}").json()
    assert body["operator_spki"] == devices.encode_spki(anchor.spki)
    point = base64.urlsafe_b64decode(
        body["operator_spki"] + "=" * (-len(body["operator_spki"]) % 4)
    )
    assert (
        verify_device_cert(certificate, operator_spki=point, now=parsed.issued_at) is not None
    ), "the returned key does not verify the returned certificate"

    fresh = anchor_for_handle(
        create_key(config_root=tmp_path / "fresh", preference=FILE_ONLY), label="second"
    )
    monkeypatch.setattr(trust, "load_anchor", installed(fresh))
    assert (
        client.get(f"/api/pair/{device_id}").json()["operator_spki"] == ""
    ), "a superseded anchor's key was offered for a certificate it did not sign"


def test_an_unreadable_anchor_forwards_the_command_rather_than_failing_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2-1: a root-owned DIRECTORY at the anchor path must not 500 the command route.

    ``load_anchor`` opens a directory, its owner and mode checks pass, and the read
    raises ``IsADirectoryError`` — which ``is_revoked`` does not catch. Measured on
    c661224c0f1 (the arm removed): the route raised. The revocation belt fails OPEN
    here, as round 1 did (R3-1): only root can create this state, and root can
    already rewrite the anchor; a deleted or mode-0666 anchor already forwards a
    stamped revocation (R9-2), so this keeps the three unusable-anchor states
    consistent; and the revoked refusal would be false for this phone, while
    ``/api/pair`` 500s in the same state. Residual: the runtime's cached anchor can
    admit a locally stamped revocation for up to ~30 s; the follow-up is
    ``load_anchor`` rejecting non-regular files.

    Only root ownership is faked — creating a root-owned directory needs root — and
    only for the anchor path; the directory and the real ``load_anchor`` are real.
    """
    import os

    from local_operator.operator import trust

    _daemon, writer, client = _command_rig(tmp_path, monkeypatch)
    certificate, _device_id, _anchor = _paired_certificate(tmp_path, monkeypatch)
    anchor = trust.anchor_path()
    anchor.mkdir()
    real_open = trust._open_no_follow

    def as_root(path: Path) -> Any:
        opened = real_open(path)
        if opened is None or path != anchor:
            return opened
        descriptor, info = opened
        fields = list(info)
        fields[0], fields[4] = 0o040755, 0  # st_mode, st_uid
        return descriptor, os.stat_result(fields)

    monkeypatch.setattr(trust, "_open_no_follow", as_root)
    with pytest.raises(IsADirectoryError):
        trust.load_anchor()  # the premise: the anchor read really raises

    reply = client.post(
        "/api/sessions/revoked-cert-session/command", json=_signed_command(certificate)
    )
    assert reply.status_code == 200, reply.text
    assert writer.written[-1]["operator_cert"] == certificate


# ---------------------------------------------------------------------------
# Touch ID presence window pass-through (`operator_window_cert`)
# ---------------------------------------------------------------------------


def test_the_command_route_forwards_operator_window_cert_verbatim(
    tmp_path: Path, monkeypatch
) -> None:
    """A non-`prompt` command carrying `operator_window_cert` (and NO `operator_cert`)
    reaches `daemon.request` with the token and signature unchanged.

    `_weigh_signature` for non-ask ops only checks `_device_refusal(operator_cert)`
    which is `None` when `operator_cert` is absent — the relay stays a courier and
    never drops the local window grant on the way to the runtime.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password="pw123")
    record = _record(session_id="window-relay-session")
    daemon.table.entries[record.pid] = SessionEntry(record)
    seen: list[tuple[str, dict[str, Any]]] = []

    async def fake_request(pid: int, op: str, **fields: Any) -> dict[str, Any]:
        seen.append((op, dict(fields)))
        return {"op": "ack", "detail": "ok"}

    monkeypatch.setattr(daemon, "request", fake_request)
    client = _logged_in(daemon)

    token = "bG9wLW9wZXJhdG9yLXdpbmRvdy12MQ.xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
    cases = [
        {
            "op": "approval_answer",
            "request_id": "card-9",
            "approved": True,
            "operator_sig": "ab" * 70,
            "operator_key_id": "cd" * 16,
            "operator_window_cert": token,
        },
        {
            "op": "slash_result",
            "command": "approvals",
            "args": "auto",
            "images": [],
            "operator_sig": "ab" * 70,
            "operator_key_id": "cd" * 16,
            "operator_window_cert": token,
        },
    ]
    for body in cases:
        reply = client.post("/api/sessions/window-relay-session/command", json=body)
        assert reply.status_code == 200, reply.text

    assert len(seen) == len(cases)
    for (_, forwarded), sent in zip(seen, cases):
        assert forwarded["operator_window_cert"] == token
        assert forwarded["operator_sig"] == sent["operator_sig"]
        assert forwarded["operator_key_id"] == sent["operator_key_id"]
        assert "operator_cert" not in forwarded, "window frame must not carry device cert"


def test_the_command_route_refuses_a_malformed_operator_window_cert(
    tmp_path: Path, monkeypatch
) -> None:
    """Malformed `operator_window_cert` is a 422 before reaching the runtime."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    daemon = MobileDaemon(port=0, password="pw123")
    record = _record(session_id="window-relay-bad")
    daemon.table.entries[record.pid] = SessionEntry(record)
    seen: list[dict[str, Any]] = []

    async def fake_request(pid: int, op: str, **fields: Any) -> dict[str, Any]:
        seen.append(dict(fields))
        return {"op": "ack", "detail": "ok"}

    monkeypatch.setattr(daemon, "request", fake_request)
    client = _logged_in(daemon)
    base = {
        "op": "approval_answer",
        "request_id": "card-9",
        "approved": True,
        "operator_sig": "ab" * 70,
        "operator_key_id": "cd" * 16,
    }
    for bad in ("", "x" * 5000, 123, None, True, ["tok"]):
        reply = client.post(
            "/api/sessions/window-relay-bad/command",
            json={**base, "operator_window_cert": bad},
        )
        assert reply.status_code == 422, (bad, reply.status_code, reply.text)
    assert seen == []
