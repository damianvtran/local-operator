"""One isolated Cloud verifier per bound generation, never a transport grant.

No issuer is provisioned in this distribution. Merely injecting a reader,
logging in, copying a local anchor or editing a checkpoint cannot enable it.
The reader must be outside the workload: it returns nonce-bound signed public
roster and independently attested runtime facts, never keys or user decisions.
The latter pin requires isolated enforcement, trusted confirmation and tested
signer interoperability. Neither pin is a runtime/configuration setting.
"""

from __future__ import annotations

import json
import re
import secrets
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Protocol

from local_operator.harness.approval import GATE_SPECS
from local_operator.operator import trust, verify
from local_operator.remote_compute import runner_request_wire as wire
from local_operator.remote_compute.cloud_authority_codec import (
    TTL_MS,
    AuthorityRefused,
    CloudPolicy,
    CloudRequestScope,
    canonical,
    context_for,
    decision_message,
    digest,
    require,
    unsigned,
)
from local_operator.remote_compute.cloud_authority_restore import (
    RestoreVerdict,
    restore_verdict,
)
from local_operator.remote_compute.cloud_authority_roster import (
    ROUTE,
    Roster,
    Signer,
    check_route,
    signed_payload,
    verify_roster,
)

__all__ = [
    "AuthorityRefused",
    "CloudAuthority",
    "CloudPolicy",
    "CloudRequestScope",
    "ProtectedReader",
    "RestoreVerdict",
    "VerifiedDecision",
    "restore_verdict",
]

_ROSTER_PIN: bytes | None = None
_RUNTIME_PIN: bytes | None = None
_RUNTIME_DOMAIN = b"lop-cloud-runtime-facts-v1\x00"
# Match the local daemon's per-connection and runtime-wide challenge ceilings.
_PER_CONNECTION, _TOTAL = 8, 64


class ProtectedReader(Protocol):
    def __call__(
        self, *, nonce: str, phase: str, item_id: str, attempt_id: str, login_binding: str
    ) -> tuple[bytes, bytes]:
        """Return fresh roster + runtime observations, not echoes of caller claims.

        All identifiers are lookup hints only. Resolve original effect and
        active non-delegated owner independently. `owner_detail` requires an
        authenticated detail request, never a shared projection or snapshot.
        In particular `commit` requires the consumed exact admission
        and an active lifecycle fence; `restore` requires the external ledger.
        Each call must be bounded by the enclosing RPC deadline.
        """
        ...


@contextmanager
def _refusal() -> Iterator[None]:
    try:
        yield
    except Exception:  # No provider diagnostics, malformed values or signatures on the wire.
        raise AuthorityRefused() from None


@dataclass(frozen=True, eq=False, slots=True, repr=False)
class VerifiedDecision:
    """An object-identity reservation, not permission to execute or a surface label."""

    action: str
    request_id: str
    attempt_id: str
    signer_role: str


@dataclass(frozen=True, slots=True, repr=False)
class _Pending:
    connection: str
    item_id: str
    attempt_id: str
    lease_id: str
    context: str
    expires_at_ms: int
    deadline: float
    submission: str = ""
    lease_expiry: int = 0

    def live(self) -> bool:
        return wire.now_ms() < self.expires_at_ms and time.monotonic() < self.deadline


def _allowed(
    scope: CloudRequestScope,
    policy: CloudPolicy,
    signer: Signer,
    current: dict[str, Any],
    disclosure: dict[str, Any],
) -> dict[str, str]:
    """An intersection only. The local handler still owns Guard, taint and CAS."""
    original = json.loads(policy.original)
    statement = json.loads(policy.statement)
    require(type(policy.original) is bytes and type(policy.statement) is bytes)
    require(type(policy.disclosure) is bytes)
    require(canonical(original) == policy.original and canonical(statement) == policy.statement)
    require(canonical(disclosure) == policy.disclosure and scope.origin == "self")
    require(current["ordinary"] is True and current["detail_complete"] is True)
    require(current["commitments"] == policy.commitments())
    require(type(current["actions"]) is list and type(statement["actions"]) is list)
    for field in ("revision", "taint_revision"):
        require(type(statement[field]) is str and statement[field])
    allowed = set(current["actions"]).intersection(statement["actions"])
    require(type(current["host_scopes"]) is list)
    scopes = signer.scopes.intersection(current["host_scopes"])
    if scope.kind == "approval":
        require("approve_once" in allowed and "approve_once" in scopes)
        require(original["kind"] == "approval" and original["request_id"] == scope.request_id)
        require(original["title"] not in GATE_SPECS and not scope.request_id.startswith("prv_"))
        require(
            not original.get("profile_proposal_ids") and original.get("person_only", False) is False
        )
        require(type(original["bridge_latched"]) is bool and type(original["taint_raised"]) is bool)
        require(original["secret"] is False and original["persist"] is False)
        require(disclosure["scope"] == "once" and disclosure["operation"] == original["title"])
        for field in ("command", "cwd", "target", "operation"):
            require(type(disclosure[field]) is str and disclosure[field].strip())
        if original["bridge_latched"] or original["taint_raised"]:
            require(
                original.get("bridge_notice")
                and original["bridge_notice"] == disclosure.get("bridge_notice")
            )
        return {"approve_once": "approve"}

    require(scope.kind == "ask" and signer.role in ("phone", "desktop"))
    require("attest_answer" in scopes and original["ask_id"] == scope.request_id)
    require(original["delivered"] is False and unsigned(original["expires_at"]))
    require(not original["expires_at"] or wire.now_ms() < original["expires_at"])
    require(
        not any(
            original.get(k)
            for k in (
                "relay",
                "consent",
                "browser_handoff",
                "console_handoff",
                "draft_question_ids",
                "attachments",
            )
        )
    )
    questions: list[dict[str, Any]] = original["questions"]
    require(type(questions) is list and questions and disclosure["scope"] == "answer")
    require(all(type(question) is dict for question in questions))
    require(canonical(disclosure["questions"]) == canonical(questions))
    require(len({q["id"] for q in questions}) == len(questions))
    for q in questions:
        require(type(q["id"]) is str and q["id"] and type(q["multi"]) is bool)
        require(type(q["question"]) is str and q["question"].strip())
        require(q["secret"] is False and q["persist"] is False)
        require(not any(q.get(k) for k in ("question_id", "human_required", "bridge", "site")))
    valid = {"open": ("ask_respond", "ask_decline"), "answered": ("ask_revise",)}
    return {action: "answer" for action in valid[original["status"]] if action in allowed}


class CloudAuthority:
    """Synchronous checks inside the owning loop's reservation and effect fences."""

    def __init__(self, *, route: dict[str, Any], read: ProtectedReader) -> None:
        check_route(route)
        self._route = canonical(route)
        self._read = read
        self._lock = threading.RLock()
        self._last: Roster | None = None
        self._pending: dict[str | VerifiedDecision, _Pending] = {}
        self._ledger_revision = 0
        self._ledger_digest = ""
        self._closed_asks: set[str] = set()

    def _observe(
        self, phase: str, item_id: str = "", attempt_id: str = "", login_binding: str = ""
    ) -> tuple[Roster, dict[str, Any]]:
        """One online observation. No stale-cache fallback on an outage."""
        if not _ROSTER_PIN or not _RUNTIME_PIN or _ROSTER_PIN == _RUNTIME_PIN:
            raise AuthorityRefused()
        nonce = secrets.token_hex(32)
        roster_raw, facts_raw = self._read(
            nonce=nonce,
            phase=phase,
            item_id=item_id,
            attempt_id=attempt_id,
            login_binding=login_binding,
        )
        now = wire.now_ms()
        roster = verify_roster(
            roster_raw, issuer=_ROSTER_PIN, scope=json.loads(self._route), nonce=nonce, now_ms=now
        )
        previous = self._last
        if previous is not None:
            if previous.trust_revision == roster.trust_revision:
                if (previous.policy_digest, previous.signers) != (
                    roster.policy_digest,
                    roster.signers,
                ):
                    self._pending.clear()
                    raise AuthorityRefused()
            else:
                self._pending.clear()
                require(int(roster.trust_revision) > int(previous.trust_revision))
                require(roster.signers[0].point == previous.signers[0].point)
        self._last = roster
        facts = signed_payload(
            facts_raw, issuer=_RUNTIME_PIN, domain=_RUNTIME_DOMAIN, nonce=nonce, now=now
        )
        require(
            facts.keys()
            == {
                "v",
                "aud",
                "nonce",
                "issued_at_ms",
                "expires_at_ms",
                "phase",
                "route",
                "isolated",
                "root_key_id",
                "trust_revision",
                "policy_digest",
                "current",
            }
        )
        require(facts["phase"] == phase and facts["isolated"] is True)
        require(canonical(facts["route"]) == self._route)
        require(facts["root_key_id"] == roster.signers[0].key_id)
        require(facts["trust_revision"] == roster.trust_revision)
        require(facts["policy_digest"] == roster.policy_digest)
        require(wire.now_ms() < min(facts["expires_at_ms"], roster.expires_at_ms))
        return roster, facts["current"]

    def _route_matches(self, scope: CloudRequestScope) -> None:
        require(canonical({k: getattr(scope, k) for k in ROUTE}) == self._route)

    def current_revision(self, scope: CloudRequestScope) -> str | None:
        try:
            with self._lock, _refusal():
                self._route_matches(scope)
                return self._observe("revision")[0].trust_revision
        except AuthorityRefused:
            return None

    def _check(
        self,
        phase: str,
        scope: CloudRequestScope,
        policy: CloudPolicy,
        disclosure: dict[str, Any],
        request: dict[str, Any] | None = None,
    ) -> tuple[Signer, dict[str, str]]:
        scope.validate_viewer()
        self._route_matches(scope)
        admission: dict[str, Any] = {}
        if request is not None:
            fields = {"binding", "revision", "attempt_id", "action", "input"}
            if phase != "challenge":
                fields.add("proof")
            require(type(request) is dict and request.keys() == fields)
            require(request["binding"] == scope.internal_binding)
            require(request["revision"] == scope.revision)
            require(len(wire.encode(request)) <= wire.MAX_INPUT)
            wire.attempt(request["attempt_id"])
            wire.validate_input(request["action"], request["input"])
            require(re.fullmatch("[a-f0-9]{32}", scope.lease_id))
            require(unsigned(scope.lease_expires_at_ms))
            admission = {
                "lease_id": scope.lease_id,
                "login_binding": scope.login_binding,
                "trust_revision": scope.trust_revision,
                "public_binding": scope.public_binding,
                "scope": json.loads(self._route),
                "expires_at_ms": scope.lease_expires_at_ms,
            }
            wire.check_expiry(admission)
        roster, current = self._observe(
            phase, scope.id, request["attempt_id"] if request else "", scope.login_binding
        )
        require(
            current.keys()
            == {
                "scope_digest",
                "commitments",
                "admission_digest",
                "operator_key_id",
                "anchor",
                "host_scopes",
                "actions",
                "ordinary",
                "detail_complete",
            }
        )
        require(current["scope_digest"] == digest(scope.bindings()))
        require(roster.trust_revision == scope.trust_revision)
        require(roster.policy_digest == policy.commitments()["policy_digest"])
        # The roster does not replace the host's admission/revocation list.
        # The protected attestor must have a current signed sync from that host.
        anchor = trust.OperatorAnchor.from_json(current["anchor"])
        if anchor is None:
            raise AuthorityRefused()
        require(canonical(anchor.to_json()) == canonical(current["anchor"]))
        require(anchor.presence and trust.is_presence_backend(anchor.backend))
        require(anchor.spki == roster.signers[0].point)
        signer = next(s for s in roster.signers if s.key_id == current["operator_key_id"])
        if signer.certificate is not None:
            require(trust.device_is_admitted(anchor, signer.key_id, signer.point))
        offered = _allowed(scope, policy, signer, current, disclosure)
        if request is None:
            require(current["admission_digest"] == "")
        else:
            require(request["action"] in offered)
            # Only commit to input after independently confirming that this is
            # an ordinary, non-secret card. Never hash a rejected secret answer.
            body = {"admission": admission, "request": request}
            require(current["admission_digest"] == digest(wire.callback(scope.id, body)))
            wire.check_expiry(admission)
            if request["action"] in ("ask_respond", "ask_revise"):
                questions = json.loads(policy.original)["questions"]
                answers = request["input"]["answers"]
                require(len(questions) == len(answers))
                for q in questions:
                    require(q["id"] in answers and (q["multi"] or len(answers[q["id"]]) <= 1))
        return signer, offered

    def offers(
        self, scope: CloudRequestScope, *, disclosure: dict[str, Any], policy: CloudPolicy
    ) -> dict[str, str]:
        """Authenticated owner detail/GET only. Never merge these actions into shared SSE."""
        try:
            with self._lock, _refusal():
                return self._check("owner_detail", scope, policy, disclosure)[1]
        except AuthorityRefused:
            return {}

    def challenge(
        self,
        scope: CloudRequestScope,
        *,
        request: dict[str, Any],
        connection_id: str,
        disclosure: dict[str, Any],
        policy: CloudPolicy,
    ) -> dict[str, Any]:
        with self._lock, _refusal():
            require(type(connection_id) is str and connection_id)
            self._pending = {k: p for k, p in self._pending.items() if p.live()}
            require(len(self._pending) < _TOTAL)
            require(
                sum(p.connection == connection_id for p in self._pending.values()) < _PER_CONNECTION
            )
            signer, offers = self._check("challenge", scope, policy, disclosure, request)
            attempt = request["attempt_id"]
            require(not any(p.attempt_id == attempt for p in self._pending.values()))
            purpose = offers[request["action"]]
            nonce = secrets.token_hex(32)
            expires = wire.now_ms() + TTL_MS
            context = context_for(
                scope,
                policy=policy,
                request=request,
                purpose=purpose,
                operator_key_id=signer.key_id,
                challenge=nonce,
                expires_at_ms=expires,
            )
            self._pending[nonce] = _Pending(
                connection_id,
                scope.id,
                attempt,
                scope.lease_id,
                context,
                expires,
                time.monotonic() + TTL_MS / 1000,
            )
            return {
                "id": scope.id,
                "binding": scope.public_binding,
                "revision": scope.revision,
                "action": request["action"],
                "attempt_id": attempt,
                "purpose": purpose,
                "trust_revision": scope.trust_revision,
                "challenge": nonce,
                "context": context,
                "expires_s": TTL_MS // 1000,
            }

    def verify_once(
        self,
        scope: CloudRequestScope,
        *,
        request: dict[str, Any],
        connection_id: str,
        disclosure: dict[str, Any],
        policy: CloudPolicy,
    ) -> VerifiedDecision:
        with self._lock, _refusal():
            proof = request["proof"]
            nonce = proof["challenge"]
            require(type(nonce) is str and re.fullmatch("[a-f0-9]{64}", nonce))
            pending = self._pending[nonce]
            require(pending.connection == connection_id)
            del self._pending[nonce]  # Consume before ANY signature check, even on failure.
            require(pending.live() and pending.lease_id != scope.lease_id)
            signer, offers = self._check("verify", scope, policy, disclosure, request)
            fields = {"operator_key_id", "operator_sig", "challenge", "context"}
            if signer.certificate is not None:
                fields.add("operator_cert")
                require(proof["operator_cert"] == signer.certificate)
            require(proof.keys() == fields and proof["operator_key_id"] == signer.key_id)
            context = context_for(
                scope,
                policy=policy,
                request=request,
                purpose=offers[request["action"]],
                operator_key_id=signer.key_id,
                challenge=nonce,
                expires_at_ms=pending.expires_at_ms,
            )
            require(context == pending.context == proof["context"])
            require(0 < len(proof["operator_sig"]) <= 2 * verify.MAX_SIGNATURE_BYTES)
            require(re.fullmatch(r"[a-f0-9]+", proof["operator_sig"]))
            message = decision_message(
                scope, policy=policy, request=request, challenge=nonce, context=context
            )
            require(
                verify.verify_signature(
                    spki=signer.point,
                    message=message,
                    signature=bytes.fromhex(proof["operator_sig"]),
                )
            )
            require(pending.live())
            result = VerifiedDecision(
                request["action"], scope.request_id, pending.attempt_id, signer.role
            )
            self._pending[result] = _Pending(
                connection_id,
                scope.id,
                pending.attempt_id,
                scope.lease_id,
                context,
                pending.expires_at_ms,
                pending.deadline,
                digest(request),
                scope.lease_expires_at_ms,
            )
            return result

    def consume_once(
        self,
        decision: VerifiedDecision,
        *,
        scope: CloudRequestScope,
        request: dict[str, Any],
        connection_id: str,
        disclosure: dict[str, Any],
        policy: CloudPolicy,
    ) -> None:
        """Call only after the admission callback, inside the handler's atomic CAS."""
        with self._lock, _refusal():
            require(type(decision) is VerifiedDecision)
            pending = self._pending.pop(decision)
            require(pending.connection == connection_id and pending.live())
            require(pending.lease_id == scope.lease_id and pending.submission == digest(request))
            require(pending.lease_expiry == scope.lease_expires_at_ms)
            signer, offers = self._check("commit", scope, policy, disclosure, request)
            context = context_for(
                scope,
                policy=policy,
                request=request,
                purpose=offers[request["action"]],
                operator_key_id=signer.key_id,
                challenge=request["proof"]["challenge"],
                expires_at_ms=pending.expires_at_ms,
            )
            require(context == pending.context and pending.live())
            self.settled(scope)

    def disconnect(self, connection_id: str) -> None:
        with self._lock:
            self._pending = {
                k: p for k, p in self._pending.items() if p.connection != connection_id
            }

    def settled(self, scope: CloudRequestScope) -> None:
        """Also invalidate every sibling challenge on an ordinary denial or withdrawal."""
        with self._lock:
            self._pending = {k: p for k, p in self._pending.items() if p.item_id != scope.id}
            if scope.kind == "ask":
                self._closed_asks.add(scope.request_id)
