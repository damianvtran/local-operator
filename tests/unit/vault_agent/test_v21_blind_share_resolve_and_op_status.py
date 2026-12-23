"""Blind Share v2.1, Blind Resolve v2.1, op_status ambiguity, & Gen 2 eligibility tests."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
import requests

from local_operator.clients._http import APIError
from local_operator.hub_org import eligibility as hub
from local_operator.vault_agent import (
    crypto,
    eligibility,
    keys,
    resolve,
    share,
    trust,
    wire,
)
from local_operator.vault_agent.client import VaultClient

from ._v21_harness import (
    DLG_V2,
    EID_V2,
    ITEM_V2,
    NOW,
    TENANT_V2,
    VAULT_V2,
    VOP_V2,
    VRV_V2,
    FixtureAuthority,
)
from .conftest import FakeResponse


def _setup_gen2_device(
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    auth: FixtureAuthority,
    *,
    ae: int = 1,
    row_rev: int = 1,
    write: bool = True,
    vault_ids: tuple[str, ...] = (VAULT_V2,),
    grant_ae: int | None = None,
) -> eligibility.Gate:
    """Seed an active Gen 2 enrolled device, key, and grant."""

    fp = keys.fingerprint_for_seed(auth.dev_seed)
    keys.store_seed(EID_V2, auth.dev_seed, config_dir)
    trust.check_and_advance_hwm(
        config_dir,
        krl_epoch=1,
        floor_serial=1,
        generation=2,
        eid=EID_V2,
        row_rev=row_rev,
        ae=ae,
    )
    eligibility.write_enrollment(
        config_dir,
        eligibility.Enrollment(
            eid=EID_V2,
            tenant_id=TENANT_V2,
            ae=ae,
            row_rev=row_rev,
            tm_inc=1,
            generation=2,
            key_fingerprint=fp,
            state="active",
            label="Test Mac",
            claimed_bridge_hint="bep_unverified_hint",
        ),
    )
    monkeypatch.setattr(
        hub,
        "eligible_orgs",
        lambda _root: [hub.OrgRef(tenant_id=TENANT_V2, tenant_name="Acme", role="member")],
    )
    # These crypto-only tests start after a successful person-authenticated
    # status read. Native wire-to-cache refresh is exercised in test_eligibility.
    eligibility._write_json(
        eligibility.vault_dir(config_dir) / eligibility.ELIGIBILITY_NAME,
        {
            "base_url": eligibility._configured_base_url(config_dir),
            "checked_at": time.time(),
            "tenant_id": TENANT_V2,
            "endpoint_id": EID_V2,
            "enrollment_generation": 2,
            "enrollment_ae": ae,
            "enrollment_tm_inc": 1,
            "enrollment_row_rev": row_rev,
            "enrollment_fingerprint": fp,
            "native_custody": True,
            "eligible": True,
            "tenant_state": "enabled",
        },
    )
    eligibility.write_grant(
        config_dir,
        eligibility.Grant(
            delegation_id=DLG_V2,
            expires_at="2999-01-01T00:00:00Z",
            tenant_id=TENANT_V2,
            endpoint_id=EID_V2,
            key_fingerprint=fp,
            vault_ids=vault_ids,
            tenant_wide=False,
            write=write,
            max_share_ttl_seconds=86_400,
            ae=ae if grant_ae is None else grant_ae,
            tm_inc=1,
            generation=2,
        ),
    )
    g = eligibility.gate(config_dir)
    assert g is not None and g.is_gen2
    return g


def test_blind_share_v21_hpke_roundtrip_and_zero_cleartext_on_wire(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Blind Share seals name/value/username/mac_key under HPKE; zero cleartext hits HTTP."""

    auth = FixtureAuthority()
    _setup_gen2_device(config_dir, monkeypatch, auth)
    bootstrap = auth.make_bootstrap()

    secret_name = "Production Stripe Secret Key"
    secret_val = "sk_live_canary_value_99887766"
    secret_user = "billing-bot-user"
    opened_inners: list[wire.ShareInner] = []
    raw_share_requests: list[str] = []

    def relay(method: str, url: str, **kwargs: Any) -> FakeResponse:
        body = kwargs.get("json")
        if url.endswith("/vaults/agent/bootstrap"):
            return FakeResponse(200, bootstrap)
        if url.endswith("/vaults/agent/challenge"):
            assert isinstance(body, dict)
            # Verify device-signed challenge request.
            sig = crypto.b64url_decode_strict(body["sig"])
            msg = wire.challenge_req_sig_message(
                op_kind=body["op_kind"],
                vault=body["vault"],
                delegation_id=body["delegation"],
                eid=body["eid"],
                ts_unix=body["ts"],
            )
            assert crypto.verify_ed25519_strict(auth.dev_pk, msg, sig)
            return FakeResponse(200, auth.sign_challenge(op_kind="share"))
        if url.endswith("/vaults/agent/share"):
            assert isinstance(body, dict)
            wire_json = json.dumps(body)
            raw_share_requests.append(wire_json)
            # ZERO cleartext name, value, or username anywhere on the wire!
            assert secret_name not in wire_json
            assert secret_val not in wire_json
            assert secret_user not in wire_json
            assert "name" not in body
            assert "value" not in body
            assert "username" not in body
            assert "value_mac_key" not in body

            sealed = crypto.b64url_decode_strict(body["sealed"])
            sig = crypto.b64url_decode_strict(body["sig"])
            ctx = wire.ctx_share(
                tenant=TENANT_V2,
                vault=body["vault"],
                eid=body["eid"],
                ae=body["ae"],
                delegation_id=body["delegation"],
                challenge_id=body["challenge"],
                ledger=int(body["ledger"]),
                recipient_pk_sec1=auth.share_pk_sec1,
                de_epoch=0,
                dg_epoch=0,
                generation=2,
                floor_serial=body["floor_serial"],
                krl_epoch=body["krl_epoch"],
                challenge_exp=NOW + 60,
                kind=body["kind"],
                ttl=body["ttl"],
                op_id=body["op"],
            )
            # Outer Ed25519 uses v2 proof domain (cannot verify under v1).
            proof_v2 = wire.share_proof_message_v2(ctx=ctx, sealed=sealed, ts_unix=body["ts"])
            assert crypto.verify_ed25519_strict(auth.dev_pk, proof_v2, sig)
            proof_v1_like = (
                wire.s(wire.AGENT_PROOF_DOMAIN)
                + proof_v2[len(wire.s(wire.AGENT_PROOF_DOMAIN_V2)) :]
            )
            assert not crypto.verify_ed25519_strict(auth.dev_pk, proof_v1_like, sig)

            pt = crypto.hpke_open(sealed, auth.share_priv, info=wire.info_share(ctx))
            inner = wire.decode_share_inner(pt)
            opened_inners.append(inner)
            assert inner.name == secret_name
            assert inner.value == secret_val.encode("utf-8")
            assert inner.username == secret_user.encode("utf-8")
            assert inner.value_mac_bytes == wire.value_mac(
                inner.mac_key, inner.value, inner.username
            )
            return FakeResponse(
                201,
                auth.sign_share_receipt(
                    ctx=ctx,
                    op_id=body["op"],
                    item_id=ITEM_V2,
                    value_mac_bytes=inner.value_mac_bytes,
                    row_rev=2,
                    expires_at="2026-12-07T00:00:00Z",
                ),
            )
        raise AssertionError(f"unexpected {method} {url}")

    client = VaultClient(
        base_url="https://api.example.test/v1",
        bearer_headers={"Authorization": "Bearer tok"},
        request=relay,
    )
    shared = share.share_item(
        config_dir,
        source_secret="STRIPE_KEY",
        vault_id=VAULT_V2,
        name=secret_name,
        kind="api_key",
        ttl_seconds=3600,
        username=secret_user,
        session_credentials={"STRIPE_KEY": secret_val},
        client_factory=lambda _r: client,
        clock=lambda: float(NOW),
        trust_anchor=auth.anchor(),
        op_id_override=VOP_V2,
    )
    assert shared == share.SharedItem(
        vault_id=VAULT_V2, item_id=ITEM_V2, expires_at="2026-12-07T00:00:00Z"
    )
    assert len(opened_inners) == 1
    assert len(raw_share_requests) == 1
    # BLOCKER-1 / S-3: item/op row_rev=2 MUST NOT overwrite endpoint_row_revs[eid]=1!
    assert trust.read_hwm(config_dir).endpoint_row_revs[EID_V2] == 1
    assert eligibility.read_enrollment(config_dir, check_hwm=True) is not None
    assert eligibility.gate(config_dir) is not None


def test_blind_share_rejects_name_over_256_bytes_and_receipt_with_name(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth = FixtureAuthority()
    _setup_gen2_device(config_dir, monkeypatch, auth)

    # 100 runes <= 120 runes, but 300 UTF-8 bytes > 256 B -> refused before any network call.
    with pytest.raises(resolve.VaultAgentRefusal) as exc_len:
        share.prepare_share(
            config_dir,
            source_secret="KEY",
            vault_id=VAULT_V2,
            name="\u2603" * 100,
        )
    assert exc_len.value.code == "invalid_request"

    # Receipt containing unexpected plaintext 'name' is refused!
    bootstrap = auth.make_bootstrap()

    def bad_receipt_relay(method: str, url: str, **kwargs: Any) -> FakeResponse:
        body = kwargs.get("json")
        if url.endswith("/vaults/agent/bootstrap"):
            return FakeResponse(200, bootstrap)
        if url.endswith("/vaults/agent/challenge"):
            return FakeResponse(200, auth.sign_challenge(op_kind="share"))
        if url.endswith("/vaults/agent/share"):
            assert isinstance(body, dict)
            sealed = crypto.b64url_decode_strict(body["sealed"])
            ctx = wire.ctx_share(
                tenant=TENANT_V2,
                vault=body["vault"],
                eid=body["eid"],
                ae=body["ae"],
                delegation_id=body["delegation"],
                challenge_id=body["challenge"],
                ledger=int(body["ledger"]),
                recipient_pk_sec1=auth.share_pk_sec1,
                de_epoch=0,
                dg_epoch=0,
                generation=2,
                floor_serial=body["floor_serial"],
                krl_epoch=body["krl_epoch"],
                challenge_exp=NOW + 60,
                kind=body["kind"],
                ttl=body["ttl"],
                op_id=body["op"],
            )
            inner = wire.decode_share_inner(
                crypto.hpke_open(sealed, auth.share_priv, info=wire.info_share(ctx))
            )
            rec = auth.sign_share_receipt(
                ctx=ctx, op_id=body["op"], item_id=ITEM_V2, value_mac_bytes=inner.value_mac_bytes
            )
            rec["name"] = "LEAKED-NAME"
            return FakeResponse(201, rec)
        raise AssertionError(url)

    client = VaultClient(
        base_url="https://api.example.test/v1",
        bearer_headers={"Authorization": "Bearer tok"},
        request=bad_receipt_relay,
    )
    with pytest.raises(resolve.VaultAgentRefusal) as exc_rec:
        share.share_item(
            config_dir,
            source_secret="KEY",
            vault_id=VAULT_V2,
            name="Clean Name",
            session_credentials={"KEY": "val"},
            client_factory=lambda _r: client,
            clock=lambda: float(NOW),
            trust_anchor=auth.anchor(),
        )
    assert exc_rec.value.code == "trust_invalid_object"


def test_blind_resolve_v21_hpke_roundtrip_fresh_rk_and_sig_verified_before_hpke_open(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolve verifies Authority Ed25519 sig BEFORE HPKE open, uses fresh rk, enforces 32 KiB."""

    auth = FixtureAuthority()
    _setup_gen2_device(config_dir, monkeypatch, auth)
    bootstrap = auth.make_bootstrap()

    seen_rks: list[bytes] = []
    secret_name = "Prod DB Password"
    secret_val = "s3cr3t-db-canary-value"
    secret_user = "db_admin"
    tamper_sig = {"on": False}
    oversize_resp = {"on": False}

    def relay(method: str, url: str, **kwargs: Any) -> FakeResponse:
        body = kwargs.get("json")
        if url.endswith("/vaults/agent/bootstrap"):
            return FakeResponse(200, bootstrap)
        if url.endswith("/vaults/agent/challenge"):
            return FakeResponse(200, auth.sign_challenge(op_kind="resolve"))
        if url.endswith("/vaults/agent/resolve"):
            assert isinstance(body, dict)
            rk_sec1 = crypto.b64url_decode_strict(body["rk"])
            seen_rks.append(rk_sec1)
            sig = crypto.b64url_decode_strict(body["sig"])
            req_digest = wire.resolve_req_digest(
                op_id=body["op"],
                challenge_id=body["challenge"],
                ledger=int(body["ledger"]),
                vault=body["vault"],
                item=body["item"],
                delegation_id=body["delegation"],
                eid=body["eid"],
                ae=body["ae"],
                rk_sec1=rk_sec1,
                krl_epoch=body["krl_epoch"],
                floor_serial=body["floor_serial"],
                ts_unix=body["ts"],
            )
            ctx = wire.ctx_resolve(
                tenant=TENANT_V2,
                vault=body["vault"],
                item=body["item"],
                eid=body["eid"],
                ae=body["ae"],
                delegation_id=body["delegation"],
                challenge_id=body["challenge"],
                ledger=int(body["ledger"]),
                rk_sec1=rk_sec1,
                de_epoch=0,
                dg_epoch=0,
                generation=2,
                floor_serial=body["floor_serial"],
                krl_epoch=body["krl_epoch"],
                challenge_exp=NOW + 60,
                req_digest=req_digest,
            )
            proof_v2 = wire.resolve_proof_message_v2(
                ctx=ctx, req_digest=req_digest, ts_unix=body["ts"]
            )
            assert crypto.verify_ed25519_strict(auth.dev_pk, proof_v2, sig)

            resp = auth.sign_resolve_response(
                ctx=ctx,
                op_id=body["op"],
                item_id=body["item"],
                kind="login",
                rk_sec1=rk_sec1,
                name=secret_name,
                value=secret_val,
                username=secret_user,
                expires_at_unix=1796516100,
            )
            wire_resp = json.dumps(resp)
            # Zero cleartext name, value, or username in HTTP response!
            assert secret_name not in wire_resp
            assert secret_val not in wire_resp
            assert secret_user not in wire_resp

            if tamper_sig["on"]:
                raw_sig = bytearray(crypto.b64url_decode_strict(resp["sig"]))
                raw_sig[-1] ^= 1
                resp["sig"] = crypto.b64url_encode(raw_sig)
            if oversize_resp["on"]:
                fake = FakeResponse(200, resp)
                fake.content = b"x" * (wire.MAX_RESOLVE_RESPONSE_BYTES + 1)
                return fake
            return FakeResponse(200, resp)
        raise AssertionError(url)

    client = VaultClient(
        base_url="https://api.example.test/v1",
        bearer_headers={"Authorization": "Bearer tok"},
        request=relay,
    )

    # 1. Two consecutive resolves succeed and use distinct ephemeral P-256 rk keys.
    res1 = resolve.resolve_item(
        config_dir,
        vault_id=VAULT_V2,
        item_id=ITEM_V2,
        client_factory=lambda _r: client,
        clock=lambda: float(NOW),
        trust_anchor=auth.anchor(),
    )
    res2 = resolve.resolve_item(
        config_dir,
        vault_id=VAULT_V2,
        item_id=ITEM_V2,
        client_factory=lambda _r: client,
        clock=lambda: float(NOW),
        trust_anchor=auth.anchor(),
    )
    assert res1.value == secret_val
    assert res1.username == secret_user
    assert res1.name == secret_name
    assert res1.expires_at == "2026-12-06T00:15:00Z"
    assert res2 == res1
    assert len(seen_rks) == 2 and seen_rks[0] != seen_rks[1]

    # 2. CRITICAL: tampered Authority signature refuses BEFORE calling hpke_open!
    hpke_calls = {"n": 0}
    orig_open = crypto.hpke_open

    def spy_open(*args: Any, **kwargs: Any) -> bytes:
        hpke_calls["n"] += 1
        return orig_open(*args, **kwargs)

    monkeypatch.setattr(crypto, "hpke_open", spy_open)
    tamper_sig["on"] = True
    with pytest.raises(resolve.VaultAgentRefusal) as exc_sig:
        resolve.resolve_item(
            config_dir,
            vault_id=VAULT_V2,
            item_id=ITEM_V2,
            client_factory=lambda _r: client,
            clock=lambda: float(NOW),
            trust_anchor=auth.anchor(),
        )
    assert exc_sig.value.code == "trust_invalid_signature"
    assert hpke_calls["n"] == 0  # Signature verified strictly BEFORE HPKE open!

    # 3. Response exceeding 32,768 B cap is refused BEFORE JSON decode or HPKE open!
    tamper_sig["on"] = False
    oversize_resp["on"] = True
    with pytest.raises(resolve.VaultAgentRefusal) as exc_cap:
        resolve.resolve_item(
            config_dir,
            vault_id=VAULT_V2,
            item_id=ITEM_V2,
            client_factory=lambda _r: client,
            clock=lambda: float(NOW),
            trust_anchor=auth.anchor(),
        )
    assert exc_cap.value.code == "payload_too_large"
    assert hpke_calls["n"] == 0


@pytest.mark.parametrize(
    ("status_state", "clock_offset", "expected_code", "expected_phrase"),
    [
        ("none", 10, "outcome_unknown", "unknown"),
        ("none", 120, "op_not_recorded", "without recording"),
        ("started", 10, "outcome_unknown", "unknown"),
        ("started", 120, "possibly_released", "possibly released"),
        ("released", 10, "already_released", "already released"),
        ("aborted", 10, "op_aborted", "aborted"),
    ],
)
def test_resolve_ambiguous_transport_uses_op_status_and_never_resubmits(
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    status_state: str,
    clock_offset: int,
    expected_code: str,
    expected_phrase: str,
) -> None:
    """Ambiguous submit queries device-signed op_status once; NEVER resubmits resolve!"""

    auth = FixtureAuthority()
    _setup_gen2_device(config_dir, monkeypatch, auth)
    bootstrap = auth.make_bootstrap()

    now_box = {"t": float(NOW)}
    counts = {"resolve": 0, "op_status": 0}

    def relay(method: str, url: str, **kwargs: Any) -> FakeResponse:
        body = kwargs.get("json")
        if url.endswith("/vaults/agent/bootstrap"):
            return FakeResponse(200, bootstrap)
        if url.endswith("/vaults/agent/challenge"):
            return FakeResponse(200, auth.sign_challenge(op_kind="resolve", exp_unix=NOW + 60))
        if url.endswith("/vaults/agent/resolve"):
            counts["resolve"] += 1
            now_box["t"] = float(NOW + clock_offset)
            raise requests.exceptions.ReadTimeout("connection dropped after send")
        if url.endswith("/vaults/agent/op-status"):
            counts["op_status"] += 1
            assert isinstance(body, dict)
            sig = crypto.b64url_decode_strict(body["sig"])
            msg = wire.op_status_req_sig_message(
                op_id=body["op"], eid=body["eid"], ts_unix=body["ts"]
            )
            assert crypto.verify_ed25519_strict(auth.dev_pk, msg, sig)
            return FakeResponse(200, auth.sign_op_status(op_id=body["op"], state=status_state))
        raise AssertionError(url)

    client = VaultClient(
        base_url="https://api.example.test/v1",
        bearer_headers={"Authorization": "Bearer tok"},
        request=relay,
    )
    with pytest.raises(resolve.VaultAgentRefusal) as exc:
        resolve.resolve_item(
            config_dir,
            vault_id=VAULT_V2,
            item_id=ITEM_V2,
            client_factory=lambda _r: client,
            clock=lambda: now_box["t"],
            trust_anchor=auth.anchor(),
            op_id_override=VRV_V2,
        )
    assert exc.value.code == expected_code
    assert expected_phrase in str(exc.value).lower()
    assert counts["resolve"] == 1  # NEVER auto-resubmitted!
    assert counts["op_status"] == 1


def test_gen2_eligibility_drops_tenant_wide_binds_eid_ae_and_forbids_gen1_fallback(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth = FixtureAuthority()
    fp = keys.fingerprint_for_seed(auth.dev_seed)

    # 1. Gen 2 grant with tenant_wide=True is dropped by both parser and allow-check.
    tw_row = {
        "id": DLG_V2,
        "eid": EID_V2,
        "ae": 1,
        "tm_inc": 1,
        "fingerprint": fp,
        "vaults": [VAULT_V2],
        "tenant_wide": True,
        "write": False,
        "max_ttl": 0,
        "state": "active",
        "expires_at": "2999-01-01T00:00:00Z",
    }
    assert (
        eligibility.select_grants(
            [tw_row],
            tenant_id=TENANT_V2,
            endpoint_id=EID_V2,
            fingerprint=fp,
            expected_ae=1,
            min_generation=2,
        )
        == []
    )
    manual_tw_grant = eligibility.Grant(
        delegation_id=DLG_V2,
        expires_at="2999-01-01T00:00:00Z",
        tenant_id=TENANT_V2,
        endpoint_id=EID_V2,
        key_fingerprint=fp,
        vault_ids=(VAULT_V2,),
        tenant_wide=True,
        ae=1,
        generation=2,
    )
    assert (
        eligibility.grant_allows_read(
            manual_tw_grant, vault_id=VAULT_V2, expected_ae=1, min_generation=2
        )
        is False
    )

    # 2. Stale ae=1 grant is rejected after pause/resume bumps endpoint ae to 2!
    valid_row_ae1 = dict(tw_row, tenant_wide=False, ae=1)
    assert (
        eligibility.select_grants(
            [valid_row_ae1],
            tenant_id=TENANT_V2,
            endpoint_id=EID_V2,
            fingerprint=fp,
            expected_ae=2,
            min_generation=2,
        )
        == []
    )

    # 3. Stale enrollment row_rev below persisted HWM closes gate!
    _setup_gen2_device(config_dir, monkeypatch, auth, ae=1, row_rev=2)
    assert eligibility.gate(config_dir) is not None
    trust.check_and_advance_hwm(config_dir, eid=EID_V2, row_rev=5)
    assert eligibility.read_enrollment(config_dir, check_hwm=True) is None
    assert eligibility.gate(config_dir) is None

    # 4. Floor-pinned Gen 2 device NEVER silently falls back to Gen 1!
    eligibility.clear_enrollment(config_dir)
    assert eligibility.is_floor_pinned_gen2(config_dir) is True
    # Even if a Gen 1 gate object were injected, resolve_item refuses Gen 1 fallback.
    gen1_gate = eligibility.Gate(
        tenant_id=TENANT_V2, endpoint_id="bep_legacy_123", tenant_name="Acme", generation=1
    )
    monkeypatch.setattr(eligibility, "gate", lambda _r: gen1_gate)
    with pytest.raises(resolve.VaultAgentRefusal) as exc_fallback:
        resolve.resolve_item(config_dir, vault_id=VAULT_V2, item_id=ITEM_V2)
    assert exc_fallback.value.code == "floor_unavailable"


def test_native_runtime_without_candidates_never_requests_legacy_list(
    config_dir, monkeypatch
) -> None:
    _setup_gen2_device(config_dir, monkeypatch, FixtureAuthority())
    eligibility.clear_grant(config_dir)
    calls: list[Path] = []

    def client_factory(root: Path) -> None:
        calls.append(root)

    with pytest.raises(resolve.VaultAgentRefusal) as read:
        resolve.resolve_item(
            config_dir, vault_id=VAULT_V2, item_id=ITEM_V2, client_factory=client_factory
        )
    # A read first asks whether this is a vault for two people, as the signed-in person.
    assert read.value.code == "identity_required" and calls == [config_dir]
    with pytest.raises(resolve.VaultAgentRefusal) as write:
        share.prepare_share(
            config_dir,
            vault_id=VAULT_V2,
            name="Fixture",
            source_secret="TOKEN",
            client_factory=client_factory,
        )
    assert write.value.code == "not_connected"
    assert calls == [config_dir]


def test_share_ambiguous_transport_checks_op_status_and_maps_closed_v21_errors(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth = FixtureAuthority()
    _setup_gen2_device(config_dir, monkeypatch, auth)
    bootstrap = auth.make_bootstrap()

    counts = {"share": 0, "op_status": 0}

    def relay(method: str, url: str, **kwargs: Any) -> FakeResponse:
        body = kwargs.get("json")
        if url.endswith("/vaults/agent/bootstrap"):
            return FakeResponse(200, bootstrap)
        if url.endswith("/vaults/agent/challenge"):
            return FakeResponse(200, auth.sign_challenge(op_kind="share", exp_unix=NOW + 60))
        if url.endswith("/vaults/agent/share"):
            counts["share"] += 1
            raise requests.exceptions.ConnectionError("broken pipe")
        if url.endswith("/vaults/agent/op-status"):
            assert isinstance(body, dict)
            counts["op_status"] += 1
            return FakeResponse(200, auth.sign_op_status(op_id=body["op"], state="committed"))
        raise AssertionError(url)

    client = VaultClient(
        base_url="https://api.example.test/v1",
        bearer_headers={"Authorization": "Bearer tok"},
        request=relay,
    )
    with pytest.raises(resolve.VaultAgentRefusal) as exc:
        share.share_item(
            config_dir,
            source_secret="KEY",
            vault_id=VAULT_V2,
            name="Shared Secret",
            session_credentials={"KEY": "val"},
            client_factory=lambda _r: client,
            clock=lambda: float(NOW),
            trust_anchor=auth.anchor(),
            op_id_override=VOP_V2,
        )
    assert exc.value.code == "already_committed"
    assert counts == {"share": 1, "op_status": 1}

    # Verify the four new closed v2.1 wire error codes map cleanly.
    for code, status in (
        ("endpoint_paused", 409),
        ("endpoint_limit", 409),
        ("floor_unavailable", 503),
        ("endpoint_revoked", 409),
    ):
        ref = resolve.refusal_for(
            config_dir, APIError(code, status_code=status, code=code), operation="resolve"
        )
        assert ref.code == code
    # S-11: unsigned HTTP 409 endpoint_revoked clears cached grant ONLY; it MUST NOT
    # permanently overwrite enrollment.json to state="revoked" without a signed receipt.
    assert (
        eligibility.read_grant(
            config_dir,
            tenant_id=TENANT_V2,
            endpoint_id=EID_V2,
            fingerprint=keys.fingerprint_for_seed(auth.dev_seed),
        )
        is None
    )
    enr = eligibility.read_enrollment(config_dir, check_hwm=False)
    assert enr is not None and enr.state == "active"


def test_share_after_pause_resume_with_lower_op_row_rev_succeeds(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BLOCKER-1 / S-3: endpoint E.row_rev=3, ae=2 accepts share returning op row_rev=1."""

    auth = FixtureAuthority()
    _setup_gen2_device(config_dir, monkeypatch, auth, ae=2, row_rev=3)
    bootstrap = auth.make_bootstrap()

    def relay(method: str, url: str, **kwargs: Any) -> FakeResponse:
        body = kwargs.get("json")
        if url.endswith("/vaults/agent/bootstrap"):
            return FakeResponse(200, bootstrap)
        if url.endswith("/vaults/agent/challenge"):
            return FakeResponse(200, auth.sign_challenge(op_kind="share", ae=2))
        if url.endswith("/vaults/agent/share"):
            assert isinstance(body, dict)
            assert body["ae"] == 2
            sealed = crypto.b64url_decode_strict(body["sealed"])
            ctx = wire.ctx_share(
                tenant=TENANT_V2,
                vault=body["vault"],
                eid=body["eid"],
                ae=body["ae"],
                delegation_id=body["delegation"],
                challenge_id=body["challenge"],
                ledger=int(body["ledger"]),
                recipient_pk_sec1=auth.share_pk_sec1,
                de_epoch=0,
                dg_epoch=0,
                generation=2,
                floor_serial=body["floor_serial"],
                krl_epoch=body["krl_epoch"],
                challenge_exp=NOW + 60,
                kind=body["kind"],
                ttl=body["ttl"],
                op_id=body["op"],
            )
            inner = wire.decode_share_inner(
                crypto.hpke_open(sealed, auth.share_priv, info=wire.info_share(ctx))
            )
            return FakeResponse(
                201,
                auth.sign_share_receipt(
                    ctx=ctx,
                    op_id=body["op"],
                    item_id=ITEM_V2,
                    value_mac_bytes=inner.value_mac_bytes,
                    row_rev=1,  # Lower than endpoint E.row_rev=3!
                ),
            )
        raise AssertionError(url)

    client = VaultClient(
        base_url="https://api.example.test/v1",
        bearer_headers={"Authorization": "Bearer tok"},
        request=relay,
    )
    shared = share.share_item(
        config_dir,
        source_secret="KEY",
        vault_id=VAULT_V2,
        name="After Pause Resume",
        session_credentials={"KEY": "val"},
        client_factory=lambda _r: client,
        clock=lambda: float(NOW),
        trust_anchor=auth.anchor(),
        op_id_override=VOP_V2,
    )
    assert shared.item_id == ITEM_V2
    assert trust.read_hwm(config_dir).endpoint_row_revs[EID_V2] == 3
    assert eligibility.gate(config_dir) is not None


def test_hostile_relay_cannot_poison_hwm_via_outer_generation_on_share_or_resolve(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BLOCKER-2 / S-1: mutating outer generation=999_999 fails without modifying trust_hwm.json."""

    auth = FixtureAuthority()
    _setup_gen2_device(config_dir, monkeypatch, auth)
    bootstrap = auth.make_bootstrap()

    def hostile_relay(method: str, url: str, **kwargs: Any) -> FakeResponse:
        body = kwargs.get("json")
        if url.endswith("/vaults/agent/bootstrap"):
            return FakeResponse(200, bootstrap)
        if url.endswith("/vaults/agent/challenge"):
            assert isinstance(body, dict)
            return FakeResponse(200, auth.sign_challenge(op_kind=body["op_kind"]))
        if url.endswith("/vaults/agent/share"):
            assert isinstance(body, dict)
            sealed = crypto.b64url_decode_strict(body["sealed"])
            ctx = wire.ctx_share(
                tenant=TENANT_V2,
                vault=body["vault"],
                eid=body["eid"],
                ae=body["ae"],
                delegation_id=body["delegation"],
                challenge_id=body["challenge"],
                ledger=int(body["ledger"]),
                recipient_pk_sec1=auth.share_pk_sec1,
                de_epoch=0,
                dg_epoch=0,
                generation=2,
                floor_serial=body["floor_serial"],
                krl_epoch=body["krl_epoch"],
                challenge_exp=NOW + 60,
                kind=body["kind"],
                ttl=body["ttl"],
                op_id=body["op"],
            )
            inner = wire.decode_share_inner(
                crypto.hpke_open(sealed, auth.share_priv, info=wire.info_share(ctx))
            )
            rec = auth.sign_share_receipt(
                ctx=ctx, op_id=body["op"], item_id=ITEM_V2, value_mac_bytes=inner.value_mac_bytes
            )
            # Hostile relay inflates unsigned outer generation on a validly signed receipt!
            rec["generation"] = 999_999
            return FakeResponse(201, rec)
        if url.endswith("/vaults/agent/resolve"):
            assert isinstance(body, dict)
            rk_sec1 = crypto.b64url_decode_strict(body["rk"])
            req_digest = wire.resolve_req_digest(
                op_id=body["op"],
                challenge_id=body["challenge"],
                ledger=int(body["ledger"]),
                vault=body["vault"],
                item=body["item"],
                delegation_id=body["delegation"],
                eid=body["eid"],
                ae=body["ae"],
                rk_sec1=rk_sec1,
                krl_epoch=body["krl_epoch"],
                floor_serial=body["floor_serial"],
                ts_unix=body["ts"],
            )
            ctx = wire.ctx_resolve(
                tenant=TENANT_V2,
                vault=body["vault"],
                item=body["item"],
                eid=body["eid"],
                ae=body["ae"],
                delegation_id=body["delegation"],
                challenge_id=body["challenge"],
                ledger=int(body["ledger"]),
                rk_sec1=rk_sec1,
                de_epoch=0,
                dg_epoch=0,
                generation=2,
                floor_serial=body["floor_serial"],
                krl_epoch=body["krl_epoch"],
                challenge_exp=NOW + 60,
                req_digest=req_digest,
            )
            resp = auth.sign_resolve_response(
                ctx=ctx,
                op_id=body["op"],
                item_id=body["item"],
                kind="login",
                rk_sec1=rk_sec1,
                name="Secret",
                value="val",
            )
            resp["generation"] = 999_999
            return FakeResponse(200, resp)
        raise AssertionError(url)

    hwm_before = trust.read_hwm(config_dir)
    client = VaultClient(
        base_url="https://api.example.test/v1",
        bearer_headers={"Authorization": "Bearer tok"},
        request=hostile_relay,
    )
    with pytest.raises(resolve.VaultAgentRefusal) as exc_sh:
        share.share_item(
            config_dir,
            source_secret="KEY",
            vault_id=VAULT_V2,
            name="Clean Name",
            session_credentials={"KEY": "val"},
            client_factory=lambda _r: client,
            clock=lambda: float(NOW),
            trust_anchor=auth.anchor(),
        )
    assert exc_sh.value.code == "trust_invalid_object"
    assert trust.read_hwm(config_dir) == hwm_before

    with pytest.raises(resolve.VaultAgentRefusal) as exc_res:
        resolve.resolve_item(
            config_dir,
            vault_id=VAULT_V2,
            item_id=ITEM_V2,
            client_factory=lambda _r: client,
            clock=lambda: float(NOW),
            trust_anchor=auth.anchor(),
        )
    assert exc_res.value.code == "trust_invalid_object"
    assert trust.read_hwm(config_dir) == hwm_before


def test_piggybacked_challenge_bootstrap_missing_share_recipient_returns_typed_refusal(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-2 / S-8: piggybacked bootstrap missing share-recipient yields VaultAgentRefusal."""

    auth = FixtureAuthority()
    _setup_gen2_device(config_dir, monkeypatch, auth)
    full_bootstrap = auth.make_bootstrap()
    partial_bootstrap = auth.make_bootstrap()
    partial_bootstrap["certs"] = [
        c for c in partial_bootstrap["certs"] if c["purpose"] != "share-recipient"
    ]

    def relay(method: str, url: str, **kwargs: Any) -> FakeResponse:
        if url.endswith("/vaults/agent/bootstrap"):
            return FakeResponse(200, full_bootstrap)
        if url.endswith("/vaults/agent/challenge"):
            chal = auth.sign_challenge(op_kind="share")
            chal["bootstrap"] = partial_bootstrap
            return FakeResponse(200, chal)
        raise AssertionError(url)

    client = VaultClient(
        base_url="https://api.example.test/v1",
        bearer_headers={"Authorization": "Bearer tok"},
        request=relay,
    )
    with pytest.raises(resolve.VaultAgentRefusal) as exc:
        share.share_item(
            config_dir,
            source_secret="KEY",
            vault_id=VAULT_V2,
            name="Clean Name",
            session_credentials={"KEY": "val"},
            client_factory=lambda _r: client,
            clock=lambda: float(NOW),
            trust_anchor=auth.anchor(),
        )
    assert exc.value.code == "trust_withheld_bootstrap"


def test_durable_resolve_ignores_unsigned_outer_expires_at_and_share_rejects_bad_expires_at(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-4 / MINOR-1: durable resolve never falls back to unsigned outer expires_at."""

    auth = FixtureAuthority()
    _setup_gen2_device(config_dir, monkeypatch, auth)
    bootstrap = auth.make_bootstrap()

    def relay(method: str, url: str, **kwargs: Any) -> FakeResponse:
        body = kwargs.get("json")
        if url.endswith("/vaults/agent/bootstrap"):
            return FakeResponse(200, bootstrap)
        if url.endswith("/vaults/agent/challenge"):
            assert isinstance(body, dict)
            return FakeResponse(200, auth.sign_challenge(op_kind=body["op_kind"]))
        if url.endswith("/vaults/agent/resolve"):
            assert isinstance(body, dict)
            rk_sec1 = crypto.b64url_decode_strict(body["rk"])
            req_digest = wire.resolve_req_digest(
                op_id=body["op"],
                challenge_id=body["challenge"],
                ledger=int(body["ledger"]),
                vault=body["vault"],
                item=body["item"],
                delegation_id=body["delegation"],
                eid=body["eid"],
                ae=body["ae"],
                rk_sec1=rk_sec1,
                krl_epoch=body["krl_epoch"],
                floor_serial=body["floor_serial"],
                ts_unix=body["ts"],
            )
            ctx = wire.ctx_resolve(
                tenant=TENANT_V2,
                vault=body["vault"],
                item=body["item"],
                eid=body["eid"],
                ae=body["ae"],
                delegation_id=body["delegation"],
                challenge_id=body["challenge"],
                ledger=int(body["ledger"]),
                rk_sec1=rk_sec1,
                de_epoch=0,
                dg_epoch=0,
                generation=2,
                floor_serial=body["floor_serial"],
                krl_epoch=body["krl_epoch"],
                challenge_exp=NOW + 60,
                req_digest=req_digest,
            )
            resp = auth.sign_resolve_response(
                ctx=ctx,
                op_id=body["op"],
                item_id=body["item"],
                kind="api_key",
                rk_sec1=rk_sec1,
                name="Durable Key",
                value="durable-val",
                expires_at_unix=0,  # Durable item: authenticated expiry is 0 (None).
            )
            # Relay injects an unsigned outer expires_at -> MUST be ignored!
            resp["expires_at"] = "2099-01-01T00:00:00Z"
            return FakeResponse(200, resp)
        if url.endswith("/vaults/agent/share"):
            assert isinstance(body, dict)
            sealed = crypto.b64url_decode_strict(body["sealed"])
            ctx = wire.ctx_share(
                tenant=TENANT_V2,
                vault=body["vault"],
                eid=body["eid"],
                ae=body["ae"],
                delegation_id=body["delegation"],
                challenge_id=body["challenge"],
                ledger=int(body["ledger"]),
                recipient_pk_sec1=auth.share_pk_sec1,
                de_epoch=0,
                dg_epoch=0,
                generation=2,
                floor_serial=body["floor_serial"],
                krl_epoch=body["krl_epoch"],
                challenge_exp=NOW + 60,
                kind=body["kind"],
                ttl=body["ttl"],
                op_id=body["op"],
            )
            inner = wire.decode_share_inner(
                crypto.hpke_open(sealed, auth.share_priv, info=wire.info_share(ctx))
            )
            rec = auth.sign_share_receipt(
                ctx=ctx,
                op_id=body["op"],
                item_id=ITEM_V2,
                value_mac_bytes=inner.value_mac_bytes,
                expires_at="2026-12-07T00:00:00Z\x1b[31mINJECTED",
            )
            return FakeResponse(201, rec)
        raise AssertionError(url)

    client = VaultClient(
        base_url="https://api.example.test/v1",
        bearer_headers={"Authorization": "Bearer tok"},
        request=relay,
    )
    resolved = resolve.resolve_item(
        config_dir,
        vault_id=VAULT_V2,
        item_id=ITEM_V2,
        client_factory=lambda _r: client,
        clock=lambda: float(NOW),
        trust_anchor=auth.anchor(),
    )
    assert resolved.expires_at is None

    with pytest.raises(resolve.VaultAgentRefusal) as exc_bad_exp:
        share.share_item(
            config_dir,
            source_secret="KEY",
            vault_id=VAULT_V2,
            name="Clean Name",
            session_credentials={"KEY": "val"},
            client_factory=lambda _r: client,
            clock=lambda: float(NOW),
            trust_anchor=auth.anchor(),
        )
    assert exc_bad_exp.value.code == "trust_invalid_object"


@pytest.mark.parametrize("raw_kind", ["payment_card", "PAYMENT_CARD", " payment_card ", 6])
def test_v21_resolve_refuses_payment_card_before_hpke_open(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch, raw_kind: Any
) -> None:
    """RFC v2 R-3 / MAJOR-2: Gen 2 resolve refuses payment_card variants before HPKE decryption."""
    auth = FixtureAuthority()
    _setup_gen2_device(config_dir, monkeypatch, auth)
    bootstrap = auth.make_bootstrap()

    def relay(method: str, url: str, **kwargs: Any) -> FakeResponse:
        del method
        body = kwargs.get("json")
        if url.endswith("/vaults/agent/bootstrap"):
            return FakeResponse(200, bootstrap)
        if url.endswith("/vaults/agent/challenge"):
            assert isinstance(body, dict)
            return FakeResponse(200, auth.sign_challenge(op_kind=body["op_kind"]))
        if url.endswith("/vaults/agent/resolve"):
            assert isinstance(body, dict)
            return FakeResponse(
                200,
                {
                    "op": body["op"],
                    "item": ITEM_V2,
                    "kind": raw_kind,
                    "sealed": "should-never-be-opened",
                },
            )
        raise AssertionError(url)

    hpke_calls = {"n": 0}
    orig_open = crypto.hpke_open

    def spy_open(*args: Any, **kwargs: Any) -> bytes:
        hpke_calls["n"] += 1
        return orig_open(*args, **kwargs)

    monkeypatch.setattr(crypto, "hpke_open", spy_open)
    client = VaultClient(
        base_url="https://api.example.test/v1",
        bearer_headers={"Authorization": "Bearer tok"},
        request=relay,
    )
    with pytest.raises(resolve.VaultAgentRefusal) as exc:
        resolve.resolve_item(
            config_dir,
            vault_id=VAULT_V2,
            item_id=ITEM_V2,
            client_factory=lambda _r: client,
            clock=lambda: float(NOW),
            trust_anchor=auth.anchor(),
        )
    assert exc.value.code == "payment_card_resolve_refused"
    assert hpke_calls["n"] == 0
    assert "should-never-be-opened" not in str(exc.value)
