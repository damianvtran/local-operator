"""Cloud-only commitments. No signing API or trust source lives here.

A confirmation surface needs the original request, full effect, live policy and
viewer independently of the relay. Only a commitment (not those routing facts)
travels in the public challenge. Keep the local messages intact *inside* the
Cloud domain so an old local signature can never become a Cloud decision.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Any

from local_operator.asks import answer_proof
from local_operator.operator import verify

_DOMAIN = "lop-cloud-decision-v1"
AUDIENCE = "lop-cloud-requests-v1"
TTL_MS = 30_000


class AuthorityRefused(ValueError):
    """Never include a viewer handle, submitted value or proof in a refusal."""

    def __init__(self) -> None:
        super().__init__("request_proof_invalid")


def require(condition: object) -> None:
    if not condition:
        raise AuthorityRefused()


def unsigned(value: object, *, minimum: int = 0) -> bool:
    return type(value) is int and minimum <= value < 2**53


def _ordered(value: Any) -> Any:
    # RFC 8785 on the contract's integer-safe JSON subset: string keys are
    # ordered by UTF-16 units, NOT Python's Unicode scalar ordering.
    if type(value) is dict:
        require(all(type(key) is str for key in value))
        return {k: _ordered(value[k]) for k in sorted(value, key=lambda k: k.encode("utf-16be"))}
    if type(value) is list:
        return [_ordered(v) for v in value]
    require(
        value is None or type(value) in (str, bool) or type(value) is int and abs(value) < 2**53
    )
    return value


def canonical(value: Any) -> bytes:
    return json.dumps(_ordered(value), separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class CloudRequestScope:
    """From the supervisor, owning runtime and verified admission, NOT the proof."""

    owner_binding: str
    session_id: str
    segment_run_id: str
    daemon_session_id: str
    generation: int
    tunnel_version: int
    interrupt_epoch: int
    incarnation: str
    origin: str
    id: str
    request_id: str
    kind: str
    revision: str
    internal_binding: str
    turn_id: str
    login_binding: str = ""
    public_binding: str = ""
    trust_revision: str | None = None
    # Per-POST admissions rotate between challenge and answer. They fence
    # those individual RPCs; they are deliberately not gesture commitments.
    lease_id: str = ""
    lease_expires_at_ms: int = 0

    def bindings(self) -> dict[str, Any]:
        fields = asdict(self)
        del fields["lease_id"], fields["lease_expires_at_ms"]
        return fields

    def validate_viewer(self) -> None:
        """Projection defaults may query a revision but can never authorize an offer."""
        require(unsigned(self.generation, minimum=1) and unsigned(self.tunnel_version, minimum=1))
        require(unsigned(self.interrupt_epoch))
        for name, value in self.bindings().items():
            if name in ("generation", "tunnel_version", "interrupt_epoch"):
                continue
            require(type(value) is str and value and value.isprintable() and not value.isspace())
        require(re.fullmatch(r"[0-9a-f]{12}", self.daemon_session_id))
        require(re.fullmatch(r"[A-Za-z0-9_-]+", self.id))
        require(self.internal_binding != self.public_binding)


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class CloudPolicy:
    """Immutable original review inputs, *not* self-attested authorizations.

    The isolated verifier matches all three digests to the protected current
    card before even offering an action. Re-evaluate with a new live snapshot
    at the effect fence. Do not build this from a projection or submitted JSON.
    """

    original: bytes
    disclosure: bytes
    statement: bytes

    @classmethod
    def from_live(
        cls, *, original: dict[str, Any], disclosure: dict[str, Any], statement: dict[str, Any]
    ) -> CloudPolicy:
        return cls(
            original=canonical(original),
            disclosure=canonical(disclosure),
            statement=canonical(statement),
        )

    def commitments(self) -> dict[str, str]:
        return {
            "request_digest": hashlib.sha256(self.original).hexdigest(),
            "disclosure_digest": hashlib.sha256(self.disclosure).hexdigest(),
            "policy_digest": hashlib.sha256(self.statement).hexdigest(),
        }


def context_for(
    scope: CloudRequestScope,
    *,
    policy: CloudPolicy,
    request: dict[str, Any],
    purpose: str,
    operator_key_id: str,
    challenge: str,
    expires_at_ms: int,
) -> str:
    """No internal handle, preimage or bearer is readable from this value."""
    facts = {
        "aud": AUDIENCE,
        **scope.bindings(),
        **policy.commitments(),
        "action": request["action"],
        "attempt_id": request["attempt_id"],
        "purpose": purpose,
        "challenge": challenge,
        "expires_at_ms": expires_at_ms,
        "operator_key_id": operator_key_id,
        "input_digest": digest(request["input"]),
    }
    return f"{_DOMAIN}:{expires_at_ms}:{digest(facts)}"


def decision_message(
    scope: CloudRequestScope,
    *,
    policy: CloudPolicy,
    request: dict[str, Any],
    challenge: str,
    context: str,
) -> bytes:
    """Only for comparison to a verified context, never for blind signing."""
    action = request["action"]
    if action == "approve_once":
        local = verify.signed_message(
            action="approve",
            session_id=scope.daemon_session_id,
            request_id=scope.request_id,
            challenge=challenge,
        )
    else:
        require(action in answer_proof.OP_TO_ACT)
        local = answer_proof.message_for(
            session_id=scope.daemon_session_id,
            ask_id=scope.request_id,
            act=answer_proof.OP_TO_ACT[action],
            questions=json.loads(policy.original)["questions"],
            answers=request["input"].get("answers"),
            images=request["input"].get("images"),
            challenge=challenge,
        )
    return _DOMAIN.encode("ascii") + b"\0" + verify._lp(context) + local
