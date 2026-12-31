"""Verify the protected issuer's public roster, never an operator decision.

The issuer key comes from the immutable distribution. The nonce comes from
this verifier, not the message. A valid roster is still insufficient without
current protected routing, enrollment, viewer, device and handler evidence.
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from typing import Any

from local_operator.operator import trust, verify
from local_operator.remote_compute.cloud_authority_codec import (
    AUDIENCE,
    AuthorityRefused,
    canonical,
    require,
    unsigned,
)

ROSTER_DOMAIN = b"lop-cloud-roster-v1\x00"
ROUTE = (
    "owner_binding",
    "session_id",
    "segment_run_id",
    "daemon_session_id",
    "generation",
    "tunnel_version",
    "interrupt_epoch",
)
MAX_EVIDENCE = 64 * 1024
_SCOPES = frozenset({"approve_once", "attest_answer", "loosen_session"})


@dataclass(frozen=True, slots=True, repr=False)
class Signer:
    key_id: str
    point: bytes
    role: str
    scopes: frozenset[str]
    not_after_ms: int
    certificate: str | None


@dataclass(frozen=True, slots=True, repr=False)
class Roster:
    trust_revision: str
    policy_digest: str
    signers: tuple[Signer, ...]
    expires_at_ms: int


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    require(len(obj) == len(pairs))
    return obj


def _binary(encoded: str) -> bytes:
    require(type(encoded) is str and re.fullmatch(r"[\w-]+", encoded, re.ASCII))
    raw = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
    require(base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii") == encoded)
    return raw


def signed_payload(
    raw: bytes, *, issuer: bytes, domain: bytes, nonce: str, now: int
) -> dict[str, Any]:
    """Verify before interpreting. Re-encoding also rejects ambiguous JSON."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    require(type(raw) is bytes and 0 < len(raw) <= MAX_EVIDENCE)
    envelope: dict[str, Any] = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    require(type(envelope) is dict and envelope.keys() == {"payload", "signature"})
    payload = _binary(envelope["payload"])
    Ed25519PublicKey.from_public_bytes(issuer).verify(
        _binary(envelope["signature"]),
        domain + payload,
    )
    value: dict[str, Any] = json.loads(payload.decode("utf-8"))
    require(type(value) is dict and payload == canonical(value))
    require(type(value["v"]) is int and value["v"] == 1 and value["aud"] == AUDIENCE)
    require(re.fullmatch("[0-9a-f]{64}", nonce) and value["nonce"] == nonce)
    issued, expiry = value["issued_at_ms"], value["expires_at_ms"]
    require(unsigned(issued) and unsigned(expiry) and unsigned(now))
    require(issued <= now < expiry <= issued + int(trust.ANCHOR_REFRESH_S * 1000))
    return value


def _signer(entry: dict[str, Any], *, root: bytes | None, now: int, expiry: int) -> Signer:
    fields = {"assurance", "key_id", "not_after_ms", "role", "scopes", "spki"}
    if root is not None:
        fields.add("operator_cert")
    require(type(entry) is dict and entry.keys() == fields)
    point = _binary(entry["spki"])
    require(verify.decode_point(point) is not None and verify.key_id_for(point) == entry["key_id"])
    require(unsigned(entry["not_after_ms"]) and entry["not_after_ms"] >= expiry)
    scopes = entry["scopes"]
    require(type(scopes) is list and scopes and sorted(set(scopes)) == scopes)
    require(set(scopes) <= _SCOPES)
    cert = entry.get("operator_cert")
    if root is None:
        require(entry["role"] == "root" and entry["assurance"] == "presence")
        require("attest_answer" not in scopes)
    else:
        require(entry["role"] in ("phone", "desktop") and entry["assurance"] == "app_bound")
        if not isinstance(cert, str):
            raise AuthorityRefused()
        parsed = verify.read_device_cert(cert)
        if parsed is None or parsed.device_id != entry["key_id"]:
            raise AuthorityRefused()
        require(parsed.encode(signature=_binary(cert.split(".")[1])) == cert)
        require(verify.verify_device_cert(cert, operator_spki=root, now=now // 1000) == point)
        require(parsed.not_after * 1000 >= entry["not_after_ms"])
    return Signer(
        entry["key_id"], point, entry["role"], frozenset(scopes), entry["not_after_ms"], cert
    )


def check_route(route: dict[str, Any]) -> None:
    require(type(route) is dict and route.keys() == set(ROUTE))
    for field in ROUTE[:4]:
        require(re.fullmatch(r"[A-Za-z0-9_-]+", route[field]))
    require(re.fullmatch("[a-f0-9]{12}", route["daemon_session_id"]))
    require(unsigned(route["generation"], minimum=1))
    require(unsigned(route["tunnel_version"], minimum=1))
    require(unsigned(route["interrupt_epoch"]))


def verify_roster(
    raw: bytes,
    *,
    issuer: bytes,
    scope: dict[str, Any],
    nonce: str,
    now_ms: int,
) -> Roster:
    """No TOFU, fallback key, ambient lookup or loosening of local certificate rules."""
    try:
        data = signed_payload(raw, issuer=issuer, domain=ROSTER_DOMAIN, nonce=nonce, now=now_ms)
        require(
            data.keys()
            == {
                "aud",
                "expires_at_ms",
                "issued_at_ms",
                "nonce",
                "policy_digest",
                "scope",
                "signers",
                "trust_revision",
                "v",
            }
        )
        check_route(data["scope"])
        require(canonical(data["scope"]) == canonical(scope))
        require(re.fullmatch("[0-9a-f]{64}", data["policy_digest"]))
        revision = data["trust_revision"]
        require(re.fullmatch("[1-9][0-9]{0,15}", revision) and unsigned(int(revision)))
        entries: list[dict[str, Any]] = data["signers"]
        require(type(entries) is list and 1 <= len(entries) <= 17)
        signers: list[Signer] = []
        for entry in entries:
            signers.append(
                _signer(
                    entry,
                    root=signers[0].point if signers else None,
                    now=now_ms,
                    expiry=data["expires_at_ms"],
                )
            )
        ids = [signer.key_id for signer in signers]
        require(len(set(ids)) == len(ids) and ids[1:] == sorted(ids[1:]))
        return Roster(revision, data["policy_digest"], tuple(signers), data["expires_at_ms"])
    except Exception:  # InvalidSignature and malformed data are the same public refusal.
        raise AuthorityRefused() from None
