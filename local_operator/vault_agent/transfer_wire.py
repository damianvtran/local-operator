"""Transfer Inbox v1: signed records, not ordinary Vault grants or Bridge hints.

The Authority's TRANSFER-INBOX-V1.md fixes the order and type of *every* field.
Use Gen2 scalars and crypto throughout. Never use wire strings as diagnostics.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

from . import crypto, trust, wire


# Separate release pins: a runtime-provided key, even in an authenticated Bridge
# response, would allow a delivery service to invent evidence for its own posts.
# Reviewed production pin for radient-prod (bridge-delivery-verifier-2026-12-v1).
@dataclass(frozen=True, repr=False)
class BridgePin:
    deployment: str
    api_base: str
    kid: str
    pk: bytes
    not_before: int
    valid_until: int


BRIDGE_PIN: Final[BridgePin | None] = BridgePin(
    deployment="radient-prod",
    api_base="https://api.radienthq.com/v1",
    kid="bridge-delivery-verifier-2026-12-v1",
    pk=crypto.b64url_decode_strict("UOOKkl0fuKlxk5iwIQCO9_ZxOSs3Mf4ywobelLhRiRQ"),
    not_before=1797696000,
    valid_until=1804291200,
)


class TransferError(Exception):
    """Closed local outcomes only. Never interpolate server or store errors."""

    #: Closed local facts, never upstream text: the HTTP status of a refused
    #: Authority call, and the verb whose signed proof the Authority denied (403).
    http_status: int | None = None
    refused_at: str | None = None


def require(condition: bool) -> None:
    if not condition:
        raise TransferError("invalid_transfer")


def digest(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def domain(kind: str) -> bytes:
    return wire.s("radient-vault-inbox-v1/" + kind)


def signing_message(kind: str, body: bytes) -> bytes:
    return domain("sign/" + kind) + wire.y(digest(body))


@dataclass(frozen=True, repr=False)
class Party:
    team: str
    principal: str
    member_inc: int
    device_id: str
    key_thumbprint: bytes
    device_epoch: int
    route_epoch: int
    tenant_revoke: int
    global_revoke: int
    account: str
    bep: str


@dataclass(frozen=True, repr=False)
class Route:
    source_team: str
    source_account: str
    source_bep: str
    target_team: str
    target_account: str
    target_bep: str
    channel: str
    conversation_id: str
    message_id: str
    client_ref: str


@dataclass(frozen=True, repr=False)
class Delivery:
    ticket: bytes
    pending: bytes
    commit: bytes
    published: bytes
    admit: bytes


@dataclass(frozen=True, repr=False)
class VerifiedRelease:
    deployment: str
    transfer_id: str
    operation_id: str
    source: Party
    target: Party
    mode: str
    expires_at: int
    claim_id: str
    release_id: str
    ticket_digest: bytes
    receipt_digest: bytes
    commit_digest: bytes
    admit_digest: bytes
    rk_digest: bytes
    sealed_digest: bytes
    released: bytes
    rk: bytes
    sealed: bytes
    info: bytes

    @property
    def team(self) -> str:
        return self.target.team

    @property
    def principal(self) -> str:
        return self.target.principal


_TRUST = "deployment #generation #floor_serial #krl_epoch #issued_at kid"
_PARTY = (
    "team principal #member_inc device_id @key_thumbprint #device_epoch #route_epoch "
    "#tenant_revoke #global_revoke account bep"
)
_ROUTE = (
    "source_team source_account source_bep target_team target_account target_bep "
    "channel conversation_id message_id client_ref"
)
_IDS = "id operation_id"
_RELEASE = f"{_IDS} claim_id release_id"
_RECORDS = {
    "challenge": f"{_TRUST} verb team device_id operation_id @request_digest nonce #expires_at",
    "prepared": f"{_TRUST} pending_id @login_digest #expires_at",
    "activated": f"{_TRUST} @login_digest pending_id +party",
    "ticket": (
        f"{_TRUST} {_IDS} +source +target channel conversation_id message_id client_ref "
        "#out_policy_epoch #in_policy_epoch #expires_at mode recipient_kid"
    ),
    "pending": f"{_TRUST} @ticket_digest @seal_digest {_IDS} #expires_at",
    "commit": (
        f"deployment kid @ticket_digest @receipt_digest {_IDS} {_ROUTE} "
        "#revision #issued_at #expires_at"
    ),
    "admit": (
        f"deployment kid @commit_digest @receipt_digest {_IDS} {_ROUTE} "
        "#revision decision #issued_at #expires_at"
    ),
    "published": (
        f"{_TRUST} @ticket_digest @receipt_digest @commit_digest {_IDS} " "#revision #expires_at"
    ),
    "released": (
        f"{_TRUST} @ticket_digest @receipt_digest @commit_digest @admit_digest "
        f"{_RELEASE} @rk_digest @sealed_digest #expires_at"
    ),
    "saved": f"{_TRUST} @release_digest {_RELEASE}",
    # For use_only the same position binds the release instead; never relabel it.
    "used": f"{_TRUST} @predecessor_digest {_RELEASE}",
}
REQUESTS = {
    "prepare": f"operation_id {_ROUTE} #expires_at mode",
    "seal": "@ticket @sealed",
    "publish": "@ticket @pending @commit",
    "claim": "@ticket @pending @commit @published @admit claim_id @rk",
    "saved": "@released",
    "used": "@saved",
    "status": _IDS,
}
ROLES = {
    "share": {"prepare", "seal", "publish", "status"},
    "resolve": {"claim", "saved", "used", "status"},
}
_BRIDGE_REF = r"[A-Za-z0-9_.:-]{1,128}"
_KID = r"[A-Za-z0-9_.-]{1,64}"
_TEXT = {
    "team": r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}",
    "principal": r"[0-9a-f]{64}",
    "bep": r"bep_[A-Za-z0-9_.:-]{1,124}",
    "kid": _KID,
    "deployment": _KID,
    "recipient_kid": _KID,
    "verb": "|".join(REQUESTS),
    "decision": "allow",
    "mode": "independent_copy|use_only",
    **{
        k: v + r"_[0-9a-f]{32}"
        for k, v in {
            "id": "vix",
            "operation_id": "vio",
            "device_id": "vid",
            "claim_id": "vic",
            "release_id": "vir",
            "pending_id": "vip",
            "nonce": "vin",
        }.items()
    },
}


def scalar(field: str, value: Any) -> bytes:
    if field.startswith("#"):
        require(type(value) is int and 0 <= value < 2**53)
        return wire.n(value)
    if field.startswith("@"):
        require(type(value) is bytes and len(value) > 0)
        if field.endswith("_digest") or field == "@key_thumbprint":
            require(len(value) == 32)
        elif field == "@rk":
            crypto.validate_p256_public_key_bytes(value)
        elif field == "@sealed":
            require(0 < len(value) - crypto.HPKE_OVERHEAD_BYTES <= wire.MAX_SECRET_VALUE_BYTES)
            crypto.validate_p256_public_key_bytes(value[: crypto.HPKE_ENC_BYTES])
        return wire.y(value)
    name = field.removeprefix("source_").removeprefix("target_")
    require(type(value) is str and re.fullmatch(_TEXT.get(name, _BRIDGE_REF), value) is not None)
    return wire.s(value)


def encode(schema: str, values: Mapping[str, Any]) -> bytes:
    fields = schema.split()
    require(list(values) == [f.lstrip("@#") for f in fields])
    return b"".join(scalar(f, v) for f, v in zip(fields, values.values(), strict=True))


class _Reader:
    """Consume exactly one canonical body and a final B(signature64)."""

    def __init__(self, raw: bytes, kind: str):
        require(type(raw) is bytes and raw.startswith(domain(kind)))
        self.raw = raw
        self.pos = len(domain(kind))

    def take(self, size: int) -> bytes:
        start = self.pos
        self.pos += size
        require(self.pos <= len(self.raw))
        return self.raw[start : self.pos]

    def fields(self, schema: str) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for field in schema.split():
            name = field.lstrip("+#@")
            if field.startswith("+"):
                result[name] = Party(**self.fields(_PARTY))
                continue
            start = self.pos
            self.take(1)
            value: str | int | bytes
            if field.startswith("#"):
                value = int.from_bytes(self.take(8), "big")
            else:
                raw = self.take(int.from_bytes(self.take(4), "big"))
                require(field.startswith("@") or raw.isascii())
                value = raw if field.startswith("@") else raw.decode("ascii")
            # Re-encode to reject a different tag, not merely a different value.
            require(self.raw[start : self.pos] == scalar(field, value))
            result[name] = value
        return result


def _matches(record: Mapping[str, Any], **expected: Any) -> None:
    require(all(record[k] == v for k, v in expected.items()))


def _route(ticket: Mapping[str, Any]) -> Route:
    src, dst = ticket["source"], ticket["target"]
    return Route(
        src.team,
        src.account,
        src.bep,
        dst.team,
        dst.account,
        dst.bep,
        ticket["channel"],
        ticket["conversation_id"],
        ticket["message_id"],
        ticket["client_ref"],
    )


class Verifier:
    """Verify each link afresh; a previously parsed ticket is never authority."""

    def __init__(self, bundle: Mapping[str, Any], config_dir: Path):
        if BRIDGE_PIN is None:
            raise TransferError("transfer_unavailable")
        self.pin = BRIDGE_PIN
        self.deployment = self.pin.deployment
        pk = crypto.validate_ed25519_public_key(self.pin.pk)
        require(self.pin.not_before <= time.time() < self.pin.valid_until)
        require(pk not in trust.RELEASE_ROOT_PKS)
        self._config_dir = config_dir
        self._bootstrap = trust.TrustAnchor.default().verify_bootstrap(
            bundle, config_dir=config_dir
        )
        certs = list(self._bootstrap.certs.values())
        require(all(c.pk_bytes != pk and c.kid != self.pin.kid for c in certs))
        require(len({c.pk_bytes for c in certs}) == len(certs))
        require(len({c.kid for c in certs}) == len(certs))

    def transport_expiry(self) -> int:
        # Do not request more than the Authority's g2TTLMax or outlive any
        # verified trust input. Copy lifetime is unrelated to transport expiry.
        bs = self._bootstrap
        return min(
            int(time.time()) + 2_592_000,
            self.pin.valid_until,
            bs.krl.valid_until,
            bs.floor.valid_until,
            *(bs.cert_for(p).valid_until for p in ("share-recipient", "share-op", "resolve-op")),
        )

    def _cert(self, purpose: str, kid: str, issued: int) -> trust.PurposeCert:
        bs = self._bootstrap
        cert = bs.cert_for(purpose, kid)
        bs.check_valid_at(cert=cert)
        bs.check_valid_at(issued, cert=cert)
        require(cert.generation == bs.floor.global_generation and kid not in bs.krl.revoked_kids)
        trust.check_and_advance_hwm(
            self._config_dir,
            krl_epoch=bs.krl.krl_epoch,
            floor_serial=bs.floor.serial,
            generation=bs.floor.global_generation,
            persist=False,
        )
        return cert

    def _verify(self, kind: str, raw: bytes, *, challenge_purpose: str = "") -> dict[str, Any]:
        reader = _Reader(raw, kind)
        row = reader.fields(_RECORDS[kind])
        body = raw[: reader.pos]
        sig = reader.fields("@sig")["sig"]
        require(reader.pos == len(raw) and len(sig) == 64)
        now = int(time.time())
        issued = row["issued_at"]
        require(row["deployment"] == self.deployment and 0 < issued <= now)
        if "expires_at" in row:
            require(now < row["expires_at"])
        if kind in ("commit", "admit"):
            require(row["kid"] == self.pin.kid and row["revision"] > 0)
            require(self.pin.not_before <= issued and row["expires_at"] <= self.pin.valid_until)
            pk = self.pin.pk
        else:
            bs = self._bootstrap
            _matches(
                row,
                generation=bs.floor.global_generation,
                floor_serial=bs.floor.serial,
                krl_epoch=bs.krl.krl_epoch,
            )
            if kind == "challenge":
                require(challenge_purpose in ("share-op", "resolve-op"))
                require(row["expires_at"] <= issued + 60)
                purpose = challenge_purpose
            elif kind in ("prepared", "activated"):
                purpose = "endpoint-receipt"
            elif kind in ("released", "saved", "used"):
                purpose = "resolve-op"
            else:
                purpose = "share-op"
            pk = self._cert(purpose, row["kid"], issued).pk_bytes
        require(crypto.verify_ed25519_strict(pk, signing_message(kind, body), sig))
        return row

    def verify_challenge(
        self,
        raw: bytes,
        *,
        purpose: str,
        verb: str,
        actor: Party,
        operation_id: str,
        request_digest: bytes,
        ts: int,
    ) -> None:
        require(
            purpose in ("share-op", "resolve-op") and verb in ROLES[purpose.removesuffix("-op")]
        )
        row = self._verify("challenge", raw, challenge_purpose=purpose)
        _matches(
            row,
            verb=verb,
            team=actor.team,
            device_id=actor.device_id,
            operation_id=operation_id,
            request_digest=request_digest,
        )
        require(row["issued_at"] >= ts)

    def check_login_trust(self) -> None:
        # Consuming the native exchange is irreversible. Don't ask for prepare
        # if we couldn't verify a receipt even with a correct response.
        endpoint = self._bootstrap.cert_for("endpoint-receipt")
        self._cert(endpoint.purpose, endpoint.kid, int(time.time()))

    def verify_prepared(self, raw: bytes, *, login_digest: bytes, expires_at: int) -> str:
        row = self._verify("prepared", raw)
        _matches(row, login_digest=login_digest)
        require(row["expires_at"] <= expires_at)
        return row["pending_id"]

    def verify_activated(
        self,
        raw: bytes,
        *,
        login_digest: bytes,
        pending_id: str,
        team: str,
        account: str,
        bep: str,
        pk: bytes,
    ) -> Party:
        row = self._verify("activated", raw)
        _matches(row, login_digest=login_digest, pending_id=pending_id)
        party: Party = row["party"]
        require(min(party.member_inc, party.route_epoch, party.device_epoch) > 0)
        require(
            (party.team, party.account, party.bep, party.key_thumbprint)
            == (team, account, bep, digest(crypto.validate_ed25519_public_key(pk)))
        )
        return party

    def _ticket(self, raw: bytes, route: Route) -> dict[str, Any]:
        row = self._verify("ticket", raw)
        require(_route(row) == route)
        src, dst = row["source"], row["target"]
        # This path implements same-Team DM only. Neither bilateral policy nor
        # a signed use_only record is permission to persist an external copy.
        require(
            src.team == dst.team and route.channel == "dm" and row["mode"] == "independent_copy"
        )
        require(
            src.principal != dst.principal and src.account != dst.account and src.bep != dst.bep
        )
        require(src.device_id != dst.device_id and src.key_thumbprint != dst.key_thumbprint)
        require(row["in_policy_epoch"] == row["out_policy_epoch"] > 0)
        require(all(min(p.member_inc, p.route_epoch, p.device_epoch) > 0 for p in (src, dst)))
        require(src.tenant_revoke == dst.tenant_revoke and src.global_revoke == dst.global_revoke)
        cert = self._cert("share-recipient", row["recipient_kid"], row["issued_at"])
        require(row["expires_at"] <= min(cert.valid_until, self.pin.valid_until))
        row["upload_pk"] = cert.pk_bytes
        return row

    def upload_key(
        self, ticket: bytes, *, actor: Party, intent: Mapping[str, Any]
    ) -> tuple[str, bytes]:
        row = self._ticket(ticket, Route(**{k: intent[k] for k in _ROUTE.split()}))
        _matches(
            row,
            source=actor,
            operation_id=intent["operation_id"],
            expires_at=intent["expires_at"],
            mode=intent["mode"],
        )
        return row["id"], row["upload_pk"]

    def verify_post(
        self,
        route: Route,
        ticket: bytes,
        pending: bytes,
        *,
        seal_digest: bytes | None,
        commit: bytes | None = None,
        published: bytes | None = None,
    ) -> dict[str, Any]:
        row = self._ticket(ticket, route)
        ids = {k: row[k] for k in ("id", "operation_id", "expires_at")}
        receipt = self._verify("pending", pending)
        _matches(receipt, **ids, ticket_digest=digest(ticket))
        if seal_digest is not None:
            _matches(receipt, seal_digest=seal_digest)
        require(receipt["issued_at"] >= row["issued_at"])
        if commit is not None:
            post = self._verify("commit", commit)
            _matches(
                post,
                id=row["id"],
                operation_id=row["operation_id"],
                **asdict(route),
                ticket_digest=digest(ticket),
                receipt_digest=digest(pending),
            )
            require(
                post["issued_at"] >= receipt["issued_at"]
                and post["expires_at"] <= row["expires_at"]
            )
            row["revision"] = post["revision"]
            row["commit_expires"] = post["expires_at"]
            row["commit_issued"] = post["issued_at"]
            if published is not None:
                pub = self._verify("published", published)
                _matches(
                    pub,
                    **ids,
                    ticket_digest=digest(ticket),
                    receipt_digest=digest(pending),
                    commit_digest=digest(commit),
                    revision=post["revision"],
                )
                require(pub["issued_at"] >= post["issued_at"])
                row["published_issued"] = pub["issued_at"]
        else:
            require(published is None)
        return row

    def verify_delivery(
        self,
        delivery: Delivery,
        *,
        actor: Party,
        route: Route,
        transfer_id: str,
        receipt_digest: bytes,
        revision: int,
    ) -> Party:
        """Check live message pins independently of the five untrusted records."""
        d = delivery
        require(type(revision) is int and revision > 0 and digest(d.pending) == receipt_digest)
        row = self.verify_post(
            route, d.ticket, d.pending, seal_digest=None, commit=d.commit, published=d.published
        )
        _matches(row, id=transfer_id, target=actor, revision=revision)
        admit = self._verify("admit", d.admit)
        _matches(
            admit,
            **asdict(route),
            id=transfer_id,
            operation_id=row["operation_id"],
            receipt_digest=receipt_digest,
            commit_digest=digest(d.commit),
            revision=revision,
        )
        require(
            admit["issued_at"] >= row["commit_issued"]
            and admit["expires_at"] <= row["commit_expires"]
        )
        return row["source"]

    def verify_release(
        self,
        delivery: Delivery,
        *,
        actor: Party,
        route: Route,
        transfer_id: str,
        receipt_digest: bytes,
        revision: int,
        claim_id: str,
        rk: bytes,
        released: bytes,
        sealed: bytes,
    ) -> VerifiedRelease:
        source = self.verify_delivery(
            delivery,
            actor=actor,
            route=route,
            transfer_id=transfer_id,
            receipt_digest=receipt_digest,
            revision=revision,
        )
        ticket = self._ticket(delivery.ticket, route)
        scalar("@rk", rk)
        scalar("@sealed", sealed)
        row = self._verify("released", released)
        hashes = [
            digest(raw)
            for raw in (delivery.ticket, delivery.pending, delivery.commit, delivery.admit)
        ]
        # Only the validated runtime public return key and ciphertext can
        # supply these digests. Use the very same bytes in the HPKE context
        # and the storage receipt, not a fresh read from the transport.
        return_key_hash, payload_hash = digest(rk), digest(sealed)
        require(row["rk_digest"] == return_key_hash and row["sealed_digest"] == payload_hash)
        _matches(
            row,
            id=transfer_id,
            operation_id=ticket["operation_id"],
            claim_id=claim_id,
            expires_at=ticket["expires_at"],
            ticket_digest=hashes[0],
            receipt_digest=hashes[1],
            commit_digest=hashes[2],
            admit_digest=hashes[3],
        )
        require(row["issued_at"] >= self._verify("admit", delivery.admit)["issued_at"])
        info = (
            domain("hpke/return")
            + b"".join(map(wire.y, hashes))
            + wire.s(claim_id)
            + wire.s(row["release_id"])
            + wire.y(return_key_hash)
        )
        return VerifiedRelease(
            self.deployment,
            transfer_id,
            row["operation_id"],
            source,
            actor,
            ticket["mode"],
            row["expires_at"],
            claim_id,
            row["release_id"],
            hashes[0],
            hashes[1],
            hashes[2],
            hashes[3],
            return_key_hash,
            payload_hash,
            released,
            rk,
            sealed,
            info,
        )

    def verify_saved(self, released: bytes, saved: bytes) -> None:
        row = self._verify("released", released)
        ack = self._verify("saved", saved)
        _matches(ack, release_digest=digest(released), **{k: row[k] for k in _RELEASE.split()})
        require(ack["issued_at"] >= row["issued_at"])

    def verify_used(self, released: bytes, saved: bytes, used: bytes) -> None:
        # In the internal independent-copy flow only, usage follows a durable
        # save. A use-only receipt binds the release instead and must not pass.
        self.verify_saved(released, saved)
        previous = self._verify("saved", saved)
        ack = self._verify("used", used)
        _matches(
            ack, predecessor_digest=digest(saved), **{k: previous[k] for k in _RELEASE.split()}
        )
        require(ack["issued_at"] >= previous["issued_at"])
