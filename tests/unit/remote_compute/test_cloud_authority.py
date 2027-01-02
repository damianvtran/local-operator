"""Synthetic issuer, protected host and user are three different principals."""

from __future__ import annotations

import base64
import concurrent.futures
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519

from local_operator.operator import trust, verify
from local_operator.remote_compute import cloud_authority as auth
from local_operator.remote_compute import runner_request_wire as wire
from local_operator.remote_compute.cloud_authority import (
    AuthorityRefused,
    CloudAuthority,
    CloudPolicy,
    CloudRequestScope,
    restore_verdict,
)
from local_operator.remote_compute.cloud_authority_codec import (
    canonical,
    context_for,
    decision_message,
    digest,
)
from local_operator.remote_compute.cloud_authority_roster import ROUTE, verify_roster

FIXTURES = Path(__file__).with_name("fixtures")
VECTORS = json.loads((FIXTURES / "cloud-decision-v1.json").read_bytes())
GO = json.loads((FIXTURES / "cloud-roster-v1.json").read_bytes())
NOW = VECTORS["minted_at_ms"]


def b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode().rstrip("=")


def point(key: ec.EllipticCurvePrivateKey) -> bytes:
    return key.public_key().public_bytes(
        serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint
    )


def sign(key: ec.EllipticCurvePrivateKey, data: bytes) -> bytes:
    return key.sign(data, ec.ECDSA(hashes.SHA256()))


def envelope(key: ed25519.Ed25519PrivateKey, domain: bytes, value: dict[str, Any]) -> bytes:
    payload = canonical(value)
    return canonical({"payload": b64(payload), "signature": b64(key.sign(domain + payload))})


def test_independent_go_roster() -> None:
    raw = canonical(GO["envelope"])
    args: dict[str, Any] = dict(
        issuer=base64.urlsafe_b64decode(GO["issuer_public_key"] + "="),
        scope=GO["roster"]["scope"],
        nonce=GO["roster"]["nonce"],
        now_ms=GO["now_ms"],
    )
    result = verify_roster(raw, **args)
    assert result.trust_revision == "9"
    assert [s.role for s in result.signers] == ["root", "phone"]
    assert result.signers[1].scopes == {"approve_once"}
    for bad in (
        raw + b"{}",
        raw.replace(b"{", b'{"signature":"x",', 1),
        b" " * 65537,
        canonical({**GO["envelope"], "signature": GO["envelope"]["signature"] + "="}),
    ):
        with pytest.raises(AuthorityRefused):
            verify_roster(bad, **args)
    for bad_args in (
        {"nonce": "0" * 64},
        {"now_ms": GO["roster"]["expires_at_ms"]},
        {"issuer": bytes(32)},
        {"scope": {**args["scope"], "generation": True}},
    ):
        with pytest.raises(AuthorityRefused):
            verify_roster(raw, **{**args, **bad_args})


def accepts(row: dict[str, Any]) -> bool:
    scope = CloudRequestScope(**row["scope"])
    reply, request = row["challenge_response"], row["answer_request"]
    proof = request["proof"]
    policy = CloudPolicy.from_live(
        original=row["original"], disclosure=row["disclosure"], statement=row["statement"]
    )
    ctx = context_for(
        scope,
        policy=policy,
        request=request,
        purpose=reply["purpose"],
        operator_key_id=proof["operator_key_id"],
        challenge=reply["challenge"],
        expires_at_ms=NOW + 30000,
    )
    if ctx != reply["context"] or ctx != proof["context"]:
        return False
    data = decision_message(
        scope, policy=policy, request=request, challenge=reply["challenge"], context=ctx
    )
    assert data.hex() == row["message_hex"]
    assert policy.commitments() | {"input_digest": wire.commitment(request["input"])} == (
        row["commitments"]
    )
    key = bytes.fromhex(VECTORS["operator_point"])
    if "operator_cert" in proof:
        device = verify.verify_device_cert(
            proof["operator_cert"], operator_spki=key, now=NOW // 1000
        )
        assert device is not None and device.hex() == VECTORS["device_point"]
        key = device
    return verify.verify_signature(
        spki=key, message=data, signature=bytes.fromhex(proof["operator_sig"])
    )


def test_frozen_decision_vectors() -> None:
    assert all(map(accepts, VECTORS["positive"]))
    for negative in VECTORS["negative"]:
        row = deepcopy(VECTORS["positive"][negative["base"]])
        target = row
        *keys, end = negative["replace"].split(".")
        for key in keys:
            target = target[int(key) if key.isdigit() else key]
        target[int(end) if end.isdigit() else end] = negative["value"]
        assert not accepts(row), negative["replace"]
    # UTF-16 ordering differs from code-point order. Never sign numeric booleans
    # or stringify values to paper over a different reader's interpretation.
    assert canonical({"\ue000": 1, "\U00010000": 2}) == '{"𐀀":2,"\ue000":1}'.encode()
    for invalid in (2**53, 1.5, "\ud800", {1: "number"}):
        with pytest.raises(ValueError):
            canonical(invalid)


class Protected:
    """No network. Current host state is independent of the operation under test."""

    def __init__(self, patch: pytest.MonkeyPatch, *, phone: bool = False) -> None:
        self.now = NOW
        self.issuer = ed25519.Ed25519PrivateKey.generate()
        self.host = ed25519.Ed25519PrivateKey.generate()
        patch.setattr(auth, "_ROSTER_PIN", self.issuer.public_key().public_bytes_raw())
        patch.setattr(auth, "_RUNTIME_PIN", self.host.public_key().public_bytes_raw())
        patch.setattr(wire, "now_ms", lambda: self.now)
        self.root, self.device = (ec.generate_private_key(ec.SECP256R1()) for _ in range(2))
        self.user = self.device if phone else self.root
        self.kid = verify.key_id_for(point(self.user))
        device = verify.DeviceCert(
            verify.key_id_for(point(self.device)),
            point(self.device),
            "test",
            NOW // 1000 - 1,
            NOW // 1000 + 3600,
        )
        self.cert = device.encode(signature=sign(self.root, device.payload()))
        self.anchor = trust.OperatorAnchor(
            verify.key_id_for(point(self.root)), point(self.root), trust.SECURE_ENCLAVE, True
        ).to_json()
        self.signers = [
            {
                "role": "root",
                "assurance": "presence",
                "scopes": ["approve_once"],
                "spki": b64(point(self.root)),
                "key_id": self.anchor["key_id"],
                "not_after_ms": NOW + 600_000,
            },
            {
                "role": "phone",
                "assurance": "app_bound",
                "scopes": ["attest_answer"],
                "spki": b64(point(self.device)),
                "key_id": device.device_id,
                "not_after_ms": NOW + 600_000,
                "operator_cert": self.cert,
            },
        ]
        vector = deepcopy(VECTORS["positive"][int(phone)])
        self.scope = CloudRequestScope(
            **vector["scope"], lease_id="1" * 32, lease_expires_at_ms=NOW + 15000
        )
        self.route = {k: getattr(self.scope, k) for k in ROUTE}
        self.request = dict(vector["challenge_request"], binding=self.scope.internal_binding)
        self.disclosure, self.original = vector["disclosure"], vector["original"]
        self.statement = vector["statement"]
        self.policy = CloudPolicy.from_live(
            original=self.original, disclosure=self.disclosure, statement=self.statement
        )
        self.auth = CloudAuthority(route=self.route, read=self.read)
        self.revision = "9"
        self.committed = False
        self.connection = "daemon-connection"
        self.facts: dict[str, Any] = {}
        self.roster: dict[str, Any] = {}
        self.current: dict[str, Any] = {}
        self.ledger: dict[str, Any] = {}
        self.calls: list[str] = []

    def read(
        self, *, nonce: str, phase: str, item_id: str, attempt_id: str, login_binding: str
    ) -> tuple[bytes, bytes]:
        self.calls.append(phase)
        if item_id and login_binding != self.scope.login_binding:
            raise PermissionError("not a current viewer")
        if phase == "commit" and not self.committed:
            raise OSError("offline")
        header = dict(
            v=1,
            aud="lop-cloud-requests-v1",
            nonce=nonce,
            issued_at_ms=self.now,
            expires_at_ms=self.now + 30_000,
            trust_revision=self.revision,
            policy_digest=digest(self.statement),
        )
        roster = dict(header, signers=self.signers, scope=self.route) | self.roster
        if phase == "restore":
            observation = self.ledger
        else:
            admission = dict(
                lease_id=self.scope.lease_id,
                login_binding=self.scope.login_binding,
                public_binding=self.scope.public_binding,
                trust_revision=self.revision,
                scope=self.route,
                expires_at_ms=self.scope.lease_expires_at_ms,
            )
            body = {"request": self.request, "admission": admission}
            commitment = digest(wire.callback(self.scope.id, body)) if attempt_id else ""
            observation = (
                dict(
                    scope_digest=digest(self.scope.bindings()),
                    commitments=self.policy.commitments(),
                    admission_digest=commitment,
                    operator_key_id=self.kid,
                    anchor=self.anchor,
                    host_scopes=["approve_once", "attest_answer"],
                    actions=self.statement["actions"],
                    ordinary=True,
                    detail_complete=True,
                )
                | self.current
            )
        facts = (
            dict(
                header,
                current=observation,
                route=self.route,
                isolated=True,
                phase=phase,
                root_key_id=self.anchor["key_id"],
            )
            | self.facts
        )
        return (
            envelope(self.issuer, b"lop-cloud-roster-v1\x00", roster),
            envelope(self.host, b"lop-cloud-runtime-facts-v1\x00", facts),
        )

    def args(self) -> dict[str, Any]:
        return dict(
            scope=self.scope,
            policy=self.policy,
            request=deepcopy(self.request),
            disclosure=deepcopy(self.disclosure),
            connection_id=self.connection,
        )

    def offer(self) -> dict[str, str]:
        return self.auth.offers(self.scope, policy=self.policy, disclosure=self.disclosure)

    def prepare(self) -> dict[str, Any]:
        reply = self.auth.challenge(**self.args())
        assert reply["binding"] == self.scope.public_binding and reply["expires_s"] == 30
        assert self.scope.login_binding not in reply["context"]
        expected = context_for(
            self.scope,
            policy=self.policy,
            request=self.request,
            purpose=reply["purpose"],
            operator_key_id=self.kid,
            challenge=reply["challenge"],
            expires_at_ms=self.now + 30000,
        )
        assert reply["context"] == expected
        msg = decision_message(
            self.scope,
            policy=self.policy,
            request=self.request,
            challenge=reply["challenge"],
            context=expected,
        )
        proof = dict(
            context=expected,
            operator_key_id=self.kid,
            challenge=reply["challenge"],
            operator_sig=sign(self.user, msg).hex(),
        )
        if self.user is self.device:
            proof["operator_cert"] = self.cert
        self.scope = replace(self.scope, lease_id=uuid4().hex)
        return self.args() | {"request": self.request | {"proof": proof}}


def test_no_ambient_trust(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    frame = VECTORS["positive"][0]
    scope = CloudRequestScope(**frame["scope"])
    monkeypatch.setenv("LOP_CLOUD_ROSTER_PIN", GO["issuer_public_key"])
    monkeypatch.chdir(tmp_path)
    (tmp_path / "approvals.json").write_text('{"mode":"auto"}')
    (tmp_path / "asks.jsonl").write_text('{"surface":"phone","status":"open"}\n')
    calls = []

    def untrusted(**kwargs: Any) -> tuple[bytes, bytes]:
        calls.append(kwargs)
        return b"", b""

    agent = CloudAuthority(route=GO["roster"]["scope"], read=untrusted)
    assert agent.current_revision(scope) is None
    policy = CloudPolicy.from_live(
        original=frame["original"], disclosure=frame["disclosure"], statement=frame["statement"]
    )
    assert agent.offers(scope, policy=policy, disclosure=frame["disclosure"]) == {}
    verdict = restore_verdict(authority=agent, checkpoint_digest="f" * 64, prior_generation=2)
    assert verdict == restore_verdict() and verdict.mode == "ask" and verdict.history_read_only
    assert not verdict.open_asks and not verdict.grants and not calls


@pytest.mark.parametrize("phone", [False, True])
def test_verified_decision_is_not_a_grant(monkeypatch: pytest.MonkeyPatch, phone: bool) -> None:
    p = Protected(monkeypatch, phone=phone)
    assert p.auth.current_revision(p.scope) == "9"
    assert p.offer() == (
        {"ask_respond": "answer", "ask_decline": "answer"} if phone else {"approve_once": "approve"}
    )
    args = p.prepare()
    decision = p.auth.verify_once(**args)
    assert decision.signer_role == ("phone" if phone else "root")
    with pytest.raises(AuthorityRefused):
        p.auth.verify_once(**args)
    with pytest.raises(AuthorityRefused):
        p.auth.consume_once(replace(decision), **args)
    p.committed = True
    p.auth.consume_once(decision, **args)
    with pytest.raises(AuthorityRefused):
        p.auth.consume_once(decision, **args)
    assert p.calls == ["revision", "owner_detail", "challenge", "verify", "commit"]


def test_offers_require_authenticated_detail_not_shared_sse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = Protected(monkeypatch)
    detail = replace(p.scope, lease_id="", lease_expires_at_ms=0)
    shared = replace(detail, login_binding="", public_binding="", trust_revision=None)
    kwargs = {"disclosure": p.disclosure, "policy": p.policy}
    assert p.auth.current_revision(shared) == "9"
    for missing in (
        shared,
        replace(detail, login_binding=""),
        replace(detail, public_binding=""),
        replace(detail, trust_revision=None),
    ):
        assert not p.auth.offers(missing, **kwargs)
    assert p.calls == ["revision"]
    assert p.auth.offers(detail, **kwargs) == {"approve_once": "approve"}
    assert not p.auth.offers(replace(detail, login_binding="another"), **kwargs)
    assert not p.auth.offers(replace(detail, public_binding="another"), **kwargs)
    p.facts["phase"] = "projection"
    assert not p.auth.offers(detail, **kwargs)
    with pytest.raises(AuthorityRefused):
        p.auth.challenge(**{**p.args(), "scope": detail})


@pytest.mark.parametrize(
    "field",
    [
        "owner_binding",
        "session_id",
        "segment_run_id",
        "daemon_session_id",
        "generation",
        "tunnel_version",
        "interrupt_epoch",
        "incarnation",
        "origin",
        "id",
        "request_id",
        "turn_id",
        "kind",
        "revision",
        "internal_binding",
        "login_binding",
        "public_binding",
        "trust_revision",
    ],
)
def test_viewer_and_runtime_fencing(monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    p = Protected(monkeypatch)
    args = p.prepare()
    old = getattr(p.scope, field)
    args["scope"] = replace(p.scope, **{field: old + 1 if type(old) is int else old + "x"})
    with pytest.raises(AuthorityRefused):
        p.auth.verify_once(**args)


@pytest.mark.parametrize(
    "change",
    [
        "bad_signature",
        "window",
        "context",
        "expired",
        "lease",
        "attempt",
        "operation",
        "binding",
        "disclosure",
        "isolation",
        "detail",
        "scope",
        "taint",
        "logout",
        "roster",
        "settled",
        "disconnect",
        "file_only",
        "wrong_device",
        "revoked",
        "credential",
        "answer",
        "admission",
    ],
)
def test_consume_before_verification(monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    p = Protected(monkeypatch, phone=change in {"revoked", "credential", "answer", "wrong_device"})
    args = p.prepare()
    clean = deepcopy(args)
    request = deepcopy(args["request"])
    args["request"] = request
    proof = request["proof"]
    if change == "bad_signature":
        proof["operator_sig"] = "00"
    elif change == "window":
        proof["operator_window_cert"] = "untrusted"
    elif change == "context":
        proof["context"] += "!"
    elif change == "expired":
        p.now += 30000
    elif change == "lease":
        args["scope"] = replace(p.scope, lease_id="1" * 32)
    elif change == "attempt":
        request["attempt_id"] = str(uuid4())
    elif change == "operation":
        request["action"] = "deny"
    elif change == "binding":
        request["binding"] = p.scope.public_binding
    elif change == "disclosure":
        args["disclosure"]["command"] = "changed"
    elif change == "isolation":
        p.facts["isolated"] = False
    elif change == "detail":
        p.current["detail_complete"] = False
    elif change == "scope":
        p.current["host_scopes"] = ["loosen_session"]
    elif change == "taint":
        p.statement["taint_revision"] = "changed"
    elif change == "logout":
        p.current["scope_digest"] = "0" * 64
    elif change == "roster":
        p.revision = "10"
    elif change == "settled":
        p.auth.settled(p.scope)
    elif change == "disconnect":
        p.auth.disconnect(p.connection)
    elif change == "file_only":
        p.anchor["backend"] = "file-only"
    elif change == "wrong_device":
        proof["operator_key_id"] = p.anchor["key_id"]
    elif change == "revoked":
        p.anchor["devices"] = [{"device_id": p.kid, "revoked": True}]
    elif change == "credential":
        proof.pop("operator_cert")
    elif change == "answer":
        request["input"]["answers"]["format"] = ["List"]
    elif change == "admission":
        p.current["admission_digest"] = "0" * 64
    with pytest.raises(AuthorityRefused, match="^request_proof_invalid$"):
        p.auth.verify_once(**args)
    calls = len(p.calls)
    with pytest.raises(AuthorityRefused):
        p.auth.verify_once(**clean)
    assert len(p.calls) == calls


@pytest.mark.parametrize("change", ["revoked", "offline", "policy", "lease", "approval", "logout"])
def test_commit_requires_current_state(monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    p = Protected(monkeypatch)
    args = p.prepare()
    decision = p.auth.verify_once(**args)
    p.committed = change != "offline"
    if change == "revoked":
        p.revision = "10"
    elif change == "policy":
        p.current["actions"] = []
    elif change == "lease":
        p.now += 15000
    elif change == "approval":
        args["request"]["input"]["remember"] = True
    elif change == "logout":
        p.current["scope_digest"] = "a" * 64
    with pytest.raises(AuthorityRefused):
        p.auth.consume_once(decision, **args)
    with pytest.raises(AuthorityRefused):
        p.auth.consume_once(decision, **args)


def test_competing_viewers_and_bounded_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    p = Protected(monkeypatch)
    first = p.prepare()
    with pytest.raises(AuthorityRefused):
        p.auth.verify_once(**{**first, "connection_id": "unrelated"})
    for _ in range(7):
        p.request = p.request | {"attempt_id": str(uuid4())}
        p.prepare()
    p.request = p.request | {"attempt_id": str(uuid4())}
    with pytest.raises(AuthorityRefused):
        p.auth.challenge(**p.args())
    p.request = {k: v for k, v in first["request"].items() if k != "proof"}
    p.scope = first["scope"]

    def submit(_: int) -> bool:
        try:
            p.auth.verify_once(**first)
            return True
        except AuthorityRefused:
            return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(submit, range(2))) == 1


@pytest.mark.parametrize(
    "change",
    [
        "foreign_pin",
        "expired",
        "future",
        "nonce",
        "unbound",
        "expired_device",
        "file_only",
        "bad_certificate",
        "duplicate",
        "new_field",
        "wrong_aud",
        "numeric_bool",
        "root_answer",
        "stale_sync",
        "phase",
        "self_attested",
        "disabled",
        "foreign_generation",
        "null_revision",
    ],
)
def test_roster_alone_never_authorizes(monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    p = Protected(monkeypatch)
    if change == "foreign_pin":
        monkeypatch.setattr(auth, "_ROSTER_PIN", bytes(32))
    elif change == "expired":
        p.roster["expires_at_ms"] = NOW
    elif change == "future":
        p.roster["issued_at_ms"] = NOW + 1
    elif change == "nonce":
        p.roster["nonce"] = "0" * 64
    elif change == "unbound":
        p.signers[1]["assurance"] = "presence"
    elif change == "expired_device":
        p.signers[1]["not_after_ms"] = NOW + 1
    elif change == "file_only":
        p.signers[0]["assurance"] = "file-only"
    elif change == "bad_certificate":
        p.signers[1]["operator_cert"] += "="
    elif change == "duplicate":
        p.signers.append(p.signers[1])
    elif change == "new_field":
        p.roster["allow"] = True
    elif change == "wrong_aud":
        p.roster["aud"] = "lop"
    elif change == "numeric_bool":
        p.roster["v"] = True
    elif change == "root_answer":
        p.signers[0]["scopes"] = ["approve_once", "attest_answer"]
    elif change == "stale_sync":
        p.facts["issued_at_ms"] = NOW - 30001
    elif change == "phase":
        p.facts["phase"] = "revision"
    elif change == "self_attested":
        p.host = p.issuer
    elif change == "disabled":
        monkeypatch.setattr(auth, "_RUNTIME_PIN", None)
    elif change == "foreign_generation":
        p.facts["route"] = p.route | {"generation": 4}
    elif change == "null_revision":
        p.roster["trust_revision"] = None
    assert p.offer() == {}
    with pytest.raises(AuthorityRefused):
        p.auth.challenge(**p.args())


def test_rotation_requires_rebound_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    p = Protected(monkeypatch)
    assert p.offer()
    p.signers[1]["scopes"] = ["approve_once"]
    assert not p.offer()  # Same revision, different public statement.
    p.scope = replace(p.scope, trust_revision="10")
    p.revision = "10"
    assert p.offer()
    p.revision = "9"
    assert p.auth.current_revision(p.scope) is None
    other = Protected(monkeypatch)
    # Keep both pinned issuers; let the trusted provider attest a new root.
    monkeypatch.setattr(auth, "_ROSTER_PIN", p.issuer.public_key().public_bytes_raw())
    monkeypatch.setattr(auth, "_RUNTIME_PIN", p.host.public_key().public_bytes_raw())
    p.signers, p.anchor, p.kid = other.signers, other.anchor, other.kid
    p.revision = "11"
    p.scope = replace(p.scope, trust_revision=p.revision)
    assert not p.offer()
    p.route["generation"] += 1
    p.scope = replace(p.scope, generation=p.route["generation"])
    p.auth = CloudAuthority(route=p.route, read=p.read)
    assert p.offer()


@pytest.mark.parametrize(
    "unsupported",
    [
        "secret",
        "persist",
        "question_id",
        "site",
        "bridge",
        "human_required",
        "consent",
        "draft_question_ids",
        "attachments",
        "relay",
        "browser_handoff",
        "console_handoff",
        "expired",
        "delivered",
        "person_only",
        "bridge_notice",
        "incomplete",
        "profile_proposal_ids",
        "typed",
    ],
)
def test_protected_classes_do_not_fall_back(
    monkeypatch: pytest.MonkeyPatch, unsupported: str
) -> None:
    phone = unsupported not in {
        "person_only",
        "bridge_notice",
        "incomplete",
        "profile_proposal_ids",
        "typed",
    }
    p = Protected(monkeypatch, phone=phone)
    if unsupported in {"secret", "persist", "question_id", "site", "bridge", "human_required"}:
        p.original["questions"][0][unsupported] = True
        p.disclosure["questions"] = p.original["questions"]
    elif unsupported == "expired":
        p.original["expires_at"] = NOW
    elif unsupported == "bridge_notice":
        p.original["bridge_latched"] = True
    elif unsupported == "incomplete":
        del p.disclosure["target"]
    elif unsupported == "typed":
        p.scope = replace(p.scope, kind="typed")
    else:
        p.original[unsupported] = True
    p.policy = CloudPolicy.from_live(
        original=p.original, disclosure=p.disclosure, statement=p.statement
    )
    assert not p.offer()


def restore(p: Protected) -> auth.RestoreVerdict:
    return restore_verdict(authority=p.auth, checkpoint_digest="b" * 64, prior_generation=2)


def ledger(p: Protected) -> dict[str, Any]:
    base = dict(
        owner_binding=p.scope.owner_binding,
        session_id=p.scope.session_id,
        generation=2,
        grant_id="g1",
        purpose="limited_session_access",
        target_digest="c" * 64,
        scopes=["read", "view"],
        expires_at_ms=NOW + 60000,
        resumable=True,
        one_shot=False,
        active=True,
        policy_digest=digest(p.statement),
        trust_revision="9",
        taint_revision="t1",
    )
    records = {
        name: dict(base, kind=name, record_id=f"record-{name}")
        for name in ("grant", "consent", "rebound")
    }
    records["rebound"].update(scopes=["read"], expires_at_ms=NOW + 20000, generation=3)
    return dict(
        prior_generation=2,
        checkpoint_digest="b" * 64,
        ledger_revision=71,
        asks=[
            dict(request_id="a1", request_digest="a" * 64, state="open", consumed=False),
            dict(request_id="a2", request_digest="c" * 64, state="settled", consumed=False),
            dict(request_id="a3", request_digest="e" * 64, state="settled", consumed=True),
        ],
        grants=[records],
    )


def test_protected_restore_history_not_delivery(monkeypatch: pytest.MonkeyPatch) -> None:
    p = Protected(monkeypatch)
    p.ledger = ledger(p)
    verdict = restore(p)
    assert verdict.mode == "ask"
    assert [ask.request_id for ask in verdict.open_asks] == ["a1"]
    assert verdict.grants[0].scopes == {"read"} and verdict.grants[0].generation == 3
    p.ledger["asks"][0]["state"] = "settled"
    p.ledger["ledger_revision"] += 1
    assert restore(p).history_read_only
    p.ledger = ledger(p)
    assert restore(p) == restore_verdict()  # Even freshly signed, revision decreased.
    p.ledger["ledger_revision"] = 73
    assert restore(p) == restore_verdict()  # New revision cannot reopen settled history.


@pytest.mark.parametrize(
    "change",
    [
        "no_consent",
        "replacement",
        "one_shot",
        "scope",
        "target",
        "purpose",
        "session",
        "tenant",
        "expired",
        "longer",
        "revoked",
        "policy",
        "taint",
        "old_generation",
        "archive",
        "duplicate",
        "consumed",
        "inconsistent",
        "identity",
        "isolation",
    ],
)
def test_restore_can_only_narrow_live_consent(monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    p = Protected(monkeypatch)
    p.ledger = ledger(p)
    row = p.ledger["grants"][0]
    if change == "no_consent":
        del row["consent"]
    elif change == "replacement":
        row["consent"] = row["grant"]
    elif change == "one_shot":
        row["grant"]["one_shot"] = True
    elif change == "scope":
        row["consent"]["scopes"] = ["view"]
    elif change == "target":
        row["rebound"]["target_digest"] = "d" * 64
    elif change == "purpose":
        row["rebound"]["purpose"] = "other"
    elif change == "tenant":
        row["grant"]["owner_binding"] = "foreign"
    elif change == "session":
        row["consent"]["session_id"] = "foreign"
    elif change == "expired":
        p.now += 20000
    elif change == "longer":
        row["consent"]["expires_at_ms"] = NOW + 19999
    elif change == "revoked":
        row["grant"]["active"] = False
    elif change == "policy":
        p.statement["revision"] = "p4"
    elif change == "taint":
        row["rebound"]["taint_revision"] = "t2"
    elif change == "old_generation":
        row["rebound"]["generation"] = 2
    elif change == "archive":
        p.ledger["checkpoint_digest"] = "a" * 64
    elif change == "duplicate":
        p.ledger["asks"].append(p.ledger["asks"][0])
    elif change == "consumed":
        p.ledger["asks"][0]["consumed"] = True
    elif change == "inconsistent":
        assert restore(p).open_asks
        p.ledger["asks"].pop()  # same monotonic sequence, different evidence
    elif change == "identity":
        p.revision = "10"
    elif change == "isolation":
        p.facts["isolated"] = False
    assert restore(p) == restore_verdict()
