"""Shared fixture Authority helpers for Agent Delegate v2.1 unit & loopback tests.

ALL keys here are PUBLIC SYNTHETIC TEST FIXTURES (Spec §6) — never production.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from local_operator.vault_agent import crypto, keys, trust, wire

NOW = 1_796_515_200
TENANT_V2 = "11111111-2222-4333-8444-555555555555"
VAULT_V2 = "vlt_00112233445566778899aabb"
ITEM_V2 = "vit_aabbccddeeff001122334455"
EID_V2 = "vep_0123456789abcdef0123456789abcdef"
DLG_V2 = "vdl_a1b2c3d4e5f60718293a4b5c6d7e8f90"
VCH_V2 = "vch_fedcba9876543210fedcba9876543210"
VOP_V2 = "vop_11223344556677889900aabbccddeeff"
VRV_V2 = "vrv_00112233445566778899aabbccddeeff"
VEI_V2 = "vei_abcdef0123456789abcdef0123456789"


@dataclass
class FixtureAuthority:
    """In-memory synthetic v2.1 Authority for signing trust objects, receipts, and HPKE."""

    root_seed: bytes = bytes([0x01]) * 32
    dev_seed: bytes = bytes([0x02]) * 32
    beacon_seed: bytes = bytes([0x04]) * 32
    intake_seed: bytes = bytes([0x05]) * 32
    endpoint_seed: bytes = bytes([0x06]) * 32
    share_op_seed: bytes = bytes([0x07]) * 32
    resolve_op_seed: bytes = bytes([0x03]) * 32
    enrol_sk: bytes = bytes([0x33]) * 32
    share_sk: bytes = bytes([0x11]) * 32

    @property
    def root_pk(self) -> bytes:
        return keys.public_key_from_seed(self.root_seed)

    @property
    def root_pks(self) -> tuple[bytes, ...]:
        """The root keys a client trusts. The trust tests also run with two (see there)."""

        return (self.root_pk,)

    @property
    def dev_pk(self) -> bytes:
        return keys.public_key_from_seed(self.dev_seed)

    @property
    def enrol_priv(self) -> Any:
        return crypto.p256_private_key_from_bytes(self.enrol_sk)

    @property
    def enrol_pk_sec1(self) -> bytes:
        return crypto.p256_public_key_bytes(self.enrol_priv.public_key())

    @property
    def share_priv(self) -> Any:
        return crypto.p256_private_key_from_bytes(self.share_sk)

    @property
    def share_pk_sec1(self) -> bytes:
        return crypto.p256_public_key_bytes(self.share_priv.public_key())

    def anchor(
        self, *, min_krl_epoch: int = 1, min_floor_serial: int = 1, min_generation: int = 2
    ) -> trust.TrustAnchor:
        return trust.TrustAnchor(
            root_pks=self.root_pks,
            min_krl_epoch=min_krl_epoch,
            min_floor_serial=min_floor_serial,
            min_generation=min_generation,
        )

    def make_krl(
        self,
        *,
        krl_epoch: int = 1,
        serial: int = 1,
        issued_at: int = NOW - 60,
        valid_until: int = NOW + 3600,
        revoked_kids: Sequence[str] = (),
    ) -> dict[str, Any]:
        bh = wire.krl_body_hash(
            krl_epoch=krl_epoch,
            serial=serial,
            issued_at=issued_at,
            valid_until=valid_until,
            revoked_kids=revoked_kids,
        )
        return {
            "krl_epoch": krl_epoch,
            "serial": serial,
            "issued_at": issued_at,
            "valid_until": valid_until,
            "revoked_kids": list(revoked_kids),
            "sig": keys.sign_proof(self.root_seed, wire.krl_sig_message(bh)),
        }

    def make_floor(
        self,
        *,
        serial: int = 1,
        global_generation: int = 2,
        ledger_epoch: int = 1,
        issued_at: int = NOW - 60,
        valid_until: int = NOW + 3600,
        legacy_allowlist: Sequence[str] = (),
    ) -> dict[str, Any]:
        bh = wire.floor_body_hash(
            serial=serial,
            global_generation=global_generation,
            ledger_epoch=ledger_epoch,
            issued_at=issued_at,
            valid_until=valid_until,
            legacy_allowlist=legacy_allowlist,
        )
        return {
            "serial": serial,
            "global_generation": global_generation,
            "ledger_epoch": ledger_epoch,
            "issued_at": issued_at,
            "valid_until": valid_until,
            "legacy_allowlist": list(legacy_allowlist),
            "sig": keys.sign_proof(self.root_seed, wire.floor_sig_message(bh)),
        }

    def make_cert(
        self,
        *,
        purpose: str,
        kid: str,
        alg: str,
        pk_bytes: bytes,
        not_before: int = NOW - 60,
        valid_until: int = NOW + 3600,
        generation: int = 2,
        serial: int = 1,
    ) -> dict[str, Any]:
        bh = wire.cert_body_hash(
            purpose=purpose,
            kid=kid,
            alg=alg,
            pk_bytes=pk_bytes,
            not_before=not_before,
            valid_until=valid_until,
            generation=generation,
            serial=serial,
        )
        return {
            "purpose": purpose,
            "kid": kid,
            "alg": alg,
            "pk": crypto.b64url_encode(pk_bytes),
            "not_before": not_before,
            "valid_until": valid_until,
            "generation": generation,
            "serial": serial,
            "sig": keys.sign_proof(self.root_seed, wire.cert_sig_message(bh)),
        }

    def make_beacon(
        self,
        *,
        beacon_seq: int = 7,
        not_before: int = NOW - 60,
        valid_until: int = NOW + 600,
        random32: bytes = bytes([0x99]) * 32,
        provider_profiles: Sequence[str] = ("google-enrol-v1", "microsoft-enrol-v1"),
        krl_epoch: int = 1,
        floor_serial: int = 1,
        generation: int = 2,
        kid: str = "kid_beacon_01",
    ) -> dict[str, Any]:
        bh = wire.beacon_body_hash(
            beacon_seq=beacon_seq,
            not_before=not_before,
            valid_until=valid_until,
            random32=random32,
            provider_profiles=provider_profiles,
            krl_epoch=krl_epoch,
            floor_serial=floor_serial,
            generation=generation,
            kid=kid,
        )
        return {
            "beacon_seq": beacon_seq,
            "not_before": not_before,
            "valid_until": valid_until,
            "random32": crypto.b64url_encode(random32),
            "provider_profiles": list(provider_profiles),
            "krl_epoch": krl_epoch,
            "floor_serial": floor_serial,
            "generation": generation,
            "kid": kid,
            "sig": keys.sign_proof(self.beacon_seed, wire.beacon_sig_message(bh)),
        }

    def make_bootstrap(
        self,
        *,
        krl_epoch: int = 1,
        floor_serial: int = 1,
        generation: int = 2,
        revoked_kids: Sequence[str] = (),
        include_beacon: bool = True,
        valid_until: int = NOW + 3600,
        beacon_valid_until: int = NOW + 600,
        provider_profiles: Sequence[str] = ("google-enrol-v1", "microsoft-enrol-v1"),
    ) -> dict[str, Any]:
        certs = [
            self.make_cert(
                purpose="enrol-beacon",
                kid="kid_beacon_01",
                alg="ed25519",
                pk_bytes=keys.public_key_from_seed(self.beacon_seed),
                valid_until=valid_until,
                generation=generation,
            ),
            self.make_cert(
                purpose="enrol-recipient",
                kid="kid_enrol_01",
                alg="p256-hpke",
                pk_bytes=self.enrol_pk_sec1,
                valid_until=valid_until,
                generation=generation,
            ),
            self.make_cert(
                purpose="share-recipient",
                kid="kid_share_01",
                alg="p256-hpke",
                pk_bytes=self.share_pk_sec1,
                valid_until=valid_until,
                generation=generation,
            ),
            self.make_cert(
                purpose="intake-receipt",
                kid="kid_intake_01",
                alg="ed25519",
                pk_bytes=keys.public_key_from_seed(self.intake_seed),
                valid_until=valid_until,
                generation=generation,
            ),
            self.make_cert(
                purpose="endpoint-receipt",
                kid="kid_endpoint_01",
                alg="ed25519",
                pk_bytes=keys.public_key_from_seed(self.endpoint_seed),
                valid_until=valid_until,
                generation=generation,
            ),
            self.make_cert(
                purpose="share-op",
                kid="kid_share_op_01",
                alg="ed25519",
                pk_bytes=keys.public_key_from_seed(self.share_op_seed),
                valid_until=valid_until,
                generation=generation,
            ),
            self.make_cert(
                purpose="resolve-op",
                kid="kid_resolve_01",
                alg="ed25519",
                pk_bytes=keys.public_key_from_seed(self.resolve_op_seed),
                valid_until=valid_until,
                generation=generation,
            ),
        ]
        bundle: dict[str, Any] = {
            "krl": self.make_krl(
                krl_epoch=krl_epoch,
                serial=krl_epoch,
                valid_until=valid_until,
                revoked_kids=revoked_kids,
            ),
            "floor": self.make_floor(
                serial=floor_serial,
                global_generation=generation,
                valid_until=valid_until,
            ),
            "certs": certs,
        }
        if include_beacon:
            bundle["beacon"] = self.make_beacon(
                krl_epoch=krl_epoch,
                floor_serial=floor_serial,
                generation=generation,
                valid_until=beacon_valid_until,
                provider_profiles=provider_profiles,
            )
        return bundle

    def sign_intake_receipt(
        self,
        *,
        intake_id: str,
        ch_id: bytes,
        pk32: bytes,
        state: str = "pending",
        exp_unix: int = NOW + 600,
        generation: int = 2,
        floor_serial: int = 1,
        krl_epoch: int = 1,
        authority_time: int = NOW,
        kid: str = "kid_intake_01",
    ) -> dict[str, Any]:
        msg = wire.intake_receipt_sig_message(
            intake_id=intake_id,
            ch_id=ch_id,
            pk32=pk32,
            state=state,
            exp_unix=exp_unix,
            generation=generation,
            floor_serial=floor_serial,
            krl_epoch=krl_epoch,
            authority_time=authority_time,
            kid=kid,
        )
        return {
            "intake_id": intake_id,
            "state": state,
            "exp": exp_unix,
            "generation": generation,
            "floor_serial": floor_serial,
            "krl_epoch": krl_epoch,
            "authority_time": authority_time,
            "kid": kid,
            "sig": keys.sign_proof(self.intake_seed, msg),
        }

    def sign_endpoint_receipt(
        self,
        *,
        tenant: str = TENANT_V2,
        eid: str = EID_V2,
        state: str = "active",
        ae: int = 1,
        row_rev: int = 1,
        tm_inc: int = 1,
        pk32: bytes,
        generation: int = 2,
        floor_serial: int = 1,
        krl_epoch: int = 1,
        authority_time: int = NOW + 1,
        kid: str = "kid_endpoint_01",
    ) -> dict[str, Any]:
        msg = wire.endpoint_receipt_sig_message(
            tenant=tenant,
            eid=eid,
            state=state,
            ae=ae,
            row_rev=row_rev,
            tm_inc=tm_inc,
            pk32=pk32,
            generation=generation,
            floor_serial=floor_serial,
            krl_epoch=krl_epoch,
            authority_time=authority_time,
            kid=kid,
        )
        return {
            "tenant": tenant,
            "eid": eid,
            "state": state,
            "ae": ae,
            "row_rev": row_rev,
            "tm_inc": tm_inc,
            "pk": crypto.b64url_encode(pk32),
            "generation": generation,
            "floor_serial": floor_serial,
            "krl_epoch": krl_epoch,
            "authority_time": authority_time,
            "kid": kid,
            "sig": keys.sign_proof(self.endpoint_seed, msg),
        }

    def sign_challenge(
        self,
        *,
        challenge_id: str = VCH_V2,
        op_kind: str,
        tenant: str = TENANT_V2,
        vault: str = VAULT_V2,
        ledger: int = (1 << 53) + 1,
        eid: str = EID_V2,
        ae: int = 1,
        de_epoch: int = 0,
        dg_epoch: int = 0,
        krl_epoch: int = 1,
        floor_serial: int = 1,
        generation: int = 2,
        exp_unix: int = NOW + 60,
    ) -> dict[str, Any]:
        seed = self.share_op_seed if op_kind == "share" else self.resolve_op_seed
        kid = "kid_share_op_01" if op_kind == "share" else "kid_resolve_01"
        msg = wire.challenge_resp_sig_message(
            challenge_id=challenge_id,
            op_kind=op_kind,
            tenant=tenant,
            vault=vault,
            ledger=ledger,
            eid=eid,
            ae=ae,
            de_epoch=de_epoch,
            dg_epoch=dg_epoch,
            krl_epoch=krl_epoch,
            floor_serial=floor_serial,
            generation=generation,
            exp_unix=exp_unix,
            kid=kid,
        )
        return {
            "challenge": challenge_id,
            "op_kind": op_kind,
            "tenant": tenant,
            "vault": vault,
            "ledger": str(ledger),
            "eid": eid,
            "ae": ae,
            "de": de_epoch,
            "dg": dg_epoch,
            "krl_epoch": krl_epoch,
            "floor_serial": floor_serial,
            "generation": generation,
            "exp": exp_unix,
            "kid": kid,
            "sig": keys.sign_proof(seed, msg),
        }

    def sign_share_receipt(
        self,
        *,
        ctx: bytes,
        op_id: str,
        item_id: str,
        value_mac_bytes: bytes,
        state: str = "live",
        row_rev: int = 1,
        expires_at: str = "",
        generation: int = 2,
        floor_serial: int = 1,
        krl_epoch: int = 1,
        authority_time: int = NOW + 1,
        kid: str = "kid_share_op_01",
    ) -> dict[str, Any]:
        vmd = hashlib.sha256(value_mac_bytes).digest()
        msg = wire.share_receipt_sig_message(
            ctx=ctx,
            op_id=op_id,
            item_id=item_id,
            state=state,
            row_rev=row_rev,
            value_mac_digest=vmd,
            kid=kid,
            authority_time=authority_time,
        )
        return {
            "op": op_id,
            "item": item_id,
            "state": state,
            "row_rev": row_rev,
            "value_mac_digest": crypto.b64url_encode(vmd),
            "expires_at": expires_at,
            "generation": generation,
            "floor_serial": floor_serial,
            "krl_epoch": krl_epoch,
            "authority_time": authority_time,
            "kid": kid,
            "sig": keys.sign_proof(self.share_op_seed, msg),
        }

    def sign_resolve_response(
        self,
        *,
        ctx: bytes,
        op_id: str,
        item_id: str,
        kind: str,
        rk_sec1: bytes,
        name: str,
        value: str,
        username: str = "",
        expires_at_unix: int = 0,
        expires_at: str = "",
        krl_epoch: int = 1,
        floor_serial: int = 1,
        generation: int = 2,
        authority_time: int = NOW + 1,
        kid: str = "kid_resolve_01",
    ) -> dict[str, Any]:
        inner = wire.encode_resolve_inner(
            kind=kind,
            name=name,
            value=value.encode("utf-8"),
            username=username.encode("utf-8"),
            expires_at_unix=expires_at_unix,
        )
        sealed = crypto.hpke_seal(inner, rk_sec1, info=wire.info_resolve(ctx))
        result_digest = hashlib.sha256(sealed).digest()
        msg = wire.resolve_resp_sig_message(
            ctx=ctx, result_digest=result_digest, kid=kid, authority_time=authority_time
        )
        return {
            "op": op_id,
            "item": item_id,
            "kind": kind,
            "expires_at": expires_at,
            "sealed": crypto.b64url_encode(sealed),
            "kid": kid,
            "krl_epoch": krl_epoch,
            "floor_serial": floor_serial,
            "generation": generation,
            "authority_time": authority_time,
            "sig": keys.sign_proof(self.resolve_op_seed, msg),
        }

    def sign_op_status(
        self,
        *,
        op_id: str,
        state: str,
        row_rev: int = 1,
        krl_epoch: int = 1,
        floor_serial: int = 1,
        generation: int = 2,
        authority_time: int = NOW + 2,
    ) -> dict[str, Any]:
        is_share = wire.OP_SHARE_ID_RE.fullmatch(op_id) is not None
        seed = self.share_op_seed if is_share else self.resolve_op_seed
        kid = "kid_share_op_01" if is_share else "kid_resolve_01"
        msg = wire.op_status_resp_sig_message(
            op_id=op_id,
            state=state,
            row_rev=row_rev,
            krl_epoch=krl_epoch,
            floor_serial=floor_serial,
            generation=generation,
            authority_time=authority_time,
            kid=kid,
        )
        return {
            "op": op_id,
            "state": state,
            "row_rev": row_rev,
            "krl_epoch": krl_epoch,
            "floor_serial": floor_serial,
            "generation": generation,
            "authority_time": authority_time,
            "kid": kid,
            "sig": keys.sign_proof(seed, msg),
        }
