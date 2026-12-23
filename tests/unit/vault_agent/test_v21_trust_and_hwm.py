"""Trust anchor, cert chain, KRL, Floor GF, beacon, and monotone HWM tests (v2.1)."""

from __future__ import annotations

import hashlib
import secrets
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from local_operator.vault_agent import keys, trust, wire

from ._v21_harness import EID_V2, NOW, TENANT_V2, VAULT_V2, FixtureAuthority


@pytest.fixture(autouse=True, params=["only key", "first of two", "second of two"])
def trusted_roots(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every rule in this file holds whichever trusted root key signed the files."""

    other = keys.public_key_from_seed(secrets.token_bytes(32))
    order: dict[str, Callable[[bytes], tuple[bytes, ...]]] = {
        "only key": lambda own: (own,),
        "first of two": lambda own: (own, other),
        "second of two": lambda own: (other, own),
    }
    monkeypatch.setattr(
        FixtureAuthority, "root_pks", property(lambda self: order[request.param](self.root_pk))
    )


def test_default_trust_anchor_pins_prod_root_and_unpinned_fails_closed() -> None:
    """Production pins exactly the current root key; an unpinned anchor still fails closed."""
    expected_root_pk = bytes.fromhex(
        "d03080aa3a393688fa2d07774177fcb8efbab37e0da523e172f8fdb414d9f3e8"
    )
    assert trust.RELEASE_ROOT_PKS == (expected_root_pk,)

    anchor = trust.TrustAnchor.default()
    assert anchor.root_pks == (expected_root_pk,)

    with pytest.raises(trust.TrustError) as exc:
        trust.TrustAnchor(root_pks=None)
    assert exc.value.code == "trust_anchor_unconfigured"


def test_bootstrap_verification_and_hwm_monotonicity(config_dir: Path) -> None:
    auth = FixtureAuthority()
    anchor = auth.anchor()
    bundle1 = auth.make_bootstrap(krl_epoch=1, floor_serial=1, generation=2)
    verified = anchor.verify_bootstrap(bundle1, config_dir=config_dir, now=NOW, require_beacon=True)
    assert verified.krl.krl_epoch == 1
    assert verified.floor.serial == 1
    assert verified.beacon is not None

    hwm = trust.read_hwm(config_dir)
    assert hwm.krl_epoch == 1
    assert hwm.floor_serial == 1
    assert hwm.generation == 2

    # Advance to epoch 2 / floor 3.
    bundle2 = auth.make_bootstrap(krl_epoch=2, floor_serial=3, generation=2)
    anchor.verify_bootstrap(bundle2, config_dir=config_dir, now=NOW, require_beacon=True)
    hwm2 = trust.read_hwm(config_dir)
    assert hwm2.krl_epoch == 2
    assert hwm2.floor_serial == 3

    # Replaying epoch 1 / floor 1 MUST fail closed (rollback refusal).
    with pytest.raises(trust.TrustError) as exc:
        anchor.verify_bootstrap(bundle1, config_dir=config_dir, now=NOW, require_beacon=True)
    assert exc.value.code == "trust_hwm_rollback"


def test_per_endpoint_row_rev_and_ae_hwm_refuse_rollback(config_dir: Path) -> None:
    trust.check_and_advance_hwm(
        config_dir, krl_epoch=2, floor_serial=2, generation=2, eid=EID_V2, row_rev=4, ae=2
    )
    hwm = trust.read_hwm(config_dir)
    assert hwm.endpoint_row_revs[EID_V2] == 4
    assert hwm.endpoint_ae[EID_V2] == 2

    with pytest.raises(trust.TrustError) as exc_rev:
        trust.check_and_advance_hwm(config_dir, eid=EID_V2, row_rev=3)
    assert exc_rev.value.code == "trust_hwm_rollback"

    with pytest.raises(trust.TrustError) as exc_ae:
        trust.check_and_advance_hwm(config_dir, eid=EID_V2, ae=1)
    assert exc_ae.value.code == "trust_hwm_rollback"

    # Corrupt HWM file fails closed instead of resetting to 0.
    hwm_file = config_dir / "vault" / trust.HWM_NAME
    hwm_file.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(trust.TrustError) as exc_corrupt:
        trust.read_hwm(config_dir)
    assert exc_corrupt.value.code == "trust_hwm_corrupt"


def test_wrong_epoch_is_diagnosed_only_after_trust_and_never_advances_device(
    config_dir: Path,
) -> None:
    auth = FixtureAuthority()
    anchor = auth.anchor()
    bootstrap = anchor.verify_bootstrap(
        auth.make_bootstrap(), config_dir=config_dir, now=NOW, required_purposes=("resolve-op",)
    )
    before = trust.check_and_advance_hwm(config_dir, eid=EID_V2, ae=2, row_rev=2)
    for raw, expected in (
        ({**auth.sign_challenge(op_kind="resolve", ae=2), "ae": 3}, "trust_invalid_signature"),
        (auth.sign_challenge(op_kind="resolve", ae=3, exp_unix=NOW), "trust_expired"),
        (auth.sign_challenge(op_kind="resolve", ae=1), "trust_hwm_rollback"),
        (auth.sign_challenge(op_kind="resolve", ae=3), "trust_endpoint_epoch_mismatch"),
    ):
        with pytest.raises(trust.TrustError) as exc:
            anchor.verify_challenge_response(
                raw,
                bootstrap=bootstrap,
                expected_op_kind="resolve",
                expected_tenant=TENANT_V2,
                expected_vault=VAULT_V2,
                expected_eid=EID_V2,
                expected_ae=2,
                config_dir=config_dir,
                now=NOW,
            )
        assert exc.value.code == expected
        assert trust.read_hwm(config_dir) == before


def test_cert_krl_floor_and_beacon_enforce_zero_grace_valid_until(config_dir: Path) -> None:
    auth = FixtureAuthority()
    anchor = auth.anchor()
    bundle = auth.make_bootstrap(valid_until=NOW + 100, beacon_valid_until=NOW + 50)

    # Just before expiry passes.
    anchor.verify_bootstrap(
        bundle, config_dir=config_dir, now=NOW + 49, require_beacon=True, persist_hwm=False
    )

    # Exact valid_until timestamp MUST fail (ZERO grace period!).
    with pytest.raises(trust.TrustError) as exc_beacon:
        anchor.verify_bootstrap(
            bundle, config_dir=config_dir, now=NOW + 50, require_beacon=True, persist_hwm=False
        )
    assert exc_beacon.value.code == "trust_expired"

    # Cert/KRL/Floor at exact valid_until also fail with zero grace.
    bundle_no_beacon = auth.make_bootstrap(valid_until=NOW + 100, include_beacon=False)
    with pytest.raises(trust.TrustError) as exc_krl:
        anchor.verify_bootstrap(
            bundle_no_beacon,
            config_dir=config_dir,
            now=NOW + 100,
            require_beacon=False,
            persist_hwm=False,
        )
    assert exc_krl.value.code == "trust_expired"

    # Before not_before fails.
    with pytest.raises(trust.TrustError) as exc_early:
        anchor.verify_bootstrap(
            bundle_no_beacon,
            config_dir=config_dir,
            now=NOW - 61,
            require_beacon=False,
            persist_hwm=False,
        )
    assert exc_early.value.code == "trust_not_yet_valid"


def test_krl_revoked_kid_and_withheld_bootstrap_fail_closed(config_dir: Path) -> None:
    auth = FixtureAuthority()
    anchor = auth.anchor()

    # Revoking kid_share_01 causes bootstrap verification to reject that cert.
    revoked_bundle = auth.make_bootstrap(revoked_kids=("kid_share_01",))
    with pytest.raises(trust.TrustError) as exc_revoked:
        anchor.verify_bootstrap(revoked_bundle, config_dir=config_dir, now=NOW)
    assert exc_revoked.value.code == "trust_revoked_kid"

    # Missing KRL, Floor, certs, or beacon fails closed.
    for missing_key in ("krl", "floor", "certs", "beacon"):
        partial = auth.make_bootstrap()
        partial.pop(missing_key)
        with pytest.raises(trust.TrustError) as exc_missing:
            anchor.verify_bootstrap(partial, config_dir=config_dir, now=NOW, require_beacon=True)
        assert exc_missing.value.code == "trust_withheld_bootstrap"

    # Beacon advertising newer krl_epoch than supplied KRL -> withheld KRL refusal!
    stale_krl_bundle = auth.make_bootstrap(krl_epoch=1, floor_serial=1)
    stale_krl_bundle["beacon"] = auth.make_beacon(krl_epoch=2, floor_serial=1)
    with pytest.raises(trust.TrustError) as exc_withheld:
        anchor.verify_bootstrap(
            stale_krl_bundle, config_dir=config_dir, now=NOW, require_beacon=True
        )
    assert exc_withheld.value.code == "trust_withheld_bootstrap"

    # Beacon carrying a tenant ID is refused (Spec §4.3: zero tenant ID in beacon).
    bad_beacon_bundle = auth.make_bootstrap()
    bad_beacon_bundle["beacon"]["tenant_id"] = TENANT_V2
    with pytest.raises(trust.TrustError) as exc_tenant:
        anchor.verify_bootstrap(
            bad_beacon_bundle, config_dir=config_dir, now=NOW, require_beacon=True
        )
    assert exc_tenant.value.code == "trust_invalid_object"


def test_standalone_wire_caps_and_floor_legacy_allowlist() -> None:
    auth = FixtureAuthority()
    anchor = auth.anchor()

    # Oversized cert (> 512 B) refused BEFORE JSON decode.
    with pytest.raises(trust.TrustError) as exc_cap:
        anchor.verify_krl(b"{" + b" " * (wire.MAX_KRL_WIRE_BYTES + 10) + b"}", now=NOW)
    assert exc_cap.value.code == "trust_wire_cap_exceeded"

    # Floor legacy allowlist checks SHA-256(tenant_id) hex exactly.
    legacy_digest = hashlib.sha256(TENANT_V2.encode("utf-8")).hexdigest()
    raw_floor = auth.make_floor(legacy_allowlist=(legacy_digest,))
    verified_floor = anchor.verify_floor(raw_floor, now=NOW)
    assert verified_floor.is_tenant_legacy_allowed(TENANT_V2) is True
    assert verified_floor.is_tenant_legacy_allowed("22222222-2222-4333-8444-555555555555") is False


def test_cached_bootstrap_rechecks_zero_grace_valid_until_on_receipt_verify(
    config_dir: Path,
) -> None:
    """MAJOR-1 / S-2: a cached VerifiedBootstrap expires with zero grace at verify time."""

    auth = FixtureAuthority()
    anchor = auth.anchor()
    bundle = auth.make_bootstrap(valid_until=NOW + 100, beacon_valid_until=NOW + 50)
    verified = anchor.verify_bootstrap(bundle, config_dir=config_dir, now=NOW, require_beacon=True)

    receipt = auth.sign_endpoint_receipt(
        tenant=TENANT_V2, eid=EID_V2, state="active", ae=1, row_rev=1, pk32=auth.dev_pk
    )

    # 100s past valid_until MUST fail closed and NOT advance HWM.
    with pytest.raises(trust.TrustError) as exc_past:
        anchor.verify_endpoint_receipt(
            receipt,
            expected_pk32=auth.dev_pk,
            bootstrap=verified,
            config_dir=config_dir,
            now=NOW + 200,
        )
    assert exc_past.value.code == "trust_expired"
    assert EID_V2 not in trust.read_hwm(config_dir).endpoint_row_revs

    # Exact valid_until boundary also fails (zero grace).
    with pytest.raises(trust.TrustError) as exc_exact:
        anchor.verify_endpoint_receipt(
            receipt,
            expected_pk32=auth.dev_pk,
            bootstrap=verified,
            config_dir=config_dir,
            now=NOW + 100,
        )
    assert exc_exact.value.code == "trust_expired"

    # Inside validity window succeeds and advances endpoint_row_revs.
    verified_rec = anchor.verify_endpoint_receipt(
        receipt,
        expected_pk32=auth.dev_pk,
        bootstrap=verified,
        config_dir=config_dir,
        now=NOW + 99,
    )
    assert verified_rec.row_rev == 1
    assert trust.read_hwm(config_dir).endpoint_row_revs[EID_V2] == 1


def test_beacon_enforces_generation_upper_bound_and_min_krl_floor(config_dir: Path) -> None:
    """BLOCKER-2 / S-1: beacon cannot exceed floor generation or regress below min/HWM."""

    auth = FixtureAuthority()
    anchor = auth.anchor()

    # generation > floor.global_generation -> withheld bootstrap.
    higher_gen = auth.make_bootstrap(krl_epoch=1, floor_serial=1, generation=2)
    higher_gen["beacon"] = auth.make_beacon(krl_epoch=1, floor_serial=1, generation=3)
    with pytest.raises(trust.TrustError) as exc_gen:
        anchor.verify_bootstrap(
            higher_gen, config_dir=config_dir, now=NOW, require_beacon=True, persist_hwm=False
        )
    assert exc_gen.value.code == "trust_withheld_bootstrap"

    # Stale beacon krl_epoch < anchor.min_krl_epoch -> trust_hwm_rollback even when KRL is fresh.
    pinned_krl_anchor = trust.TrustAnchor(root_pks=auth.root_pks, min_krl_epoch=5)
    stale_beacon_krl = auth.make_bootstrap(krl_epoch=5, floor_serial=5, generation=2)
    stale_beacon_krl["beacon"] = auth.make_beacon(krl_epoch=2, floor_serial=5, generation=2)
    with pytest.raises(trust.TrustError) as exc_mk:
        pinned_krl_anchor.verify_bootstrap(
            stale_beacon_krl,
            config_dir=config_dir,
            now=NOW,
            require_beacon=True,
            persist_hwm=False,
        )
    assert exc_mk.value.code == "trust_hwm_rollback"

    # Stale beacon floor_serial < anchor.min_floor_serial -> trust_hwm_rollback.
    pinned_floor_anchor = trust.TrustAnchor(root_pks=auth.root_pks, min_floor_serial=7)
    stale_beacon_floor = auth.make_bootstrap(krl_epoch=5, floor_serial=7, generation=2)
    stale_beacon_floor["beacon"] = auth.make_beacon(krl_epoch=5, floor_serial=3, generation=2)
    with pytest.raises(trust.TrustError) as exc_mf:
        pinned_floor_anchor.verify_bootstrap(
            stale_beacon_floor,
            config_dir=config_dir,
            now=NOW,
            require_beacon=True,
            persist_hwm=False,
        )
    assert exc_mf.value.code == "trust_hwm_rollback"


def test_hwm_concurrent_check_and_advance_is_race_free(config_dir: Path) -> None:
    """S-5: concurrent read-modify-write on trust_hwm.json loses zero monotone updates."""

    worker_count = 12
    steps = 5
    barrier = threading.Barrier(worker_count)
    errors: list[BaseException] = []

    def _worker(idx: int) -> None:
        eid = f"vep_{idx:032x}"
        try:
            barrier.wait(timeout=5.0)
            for rev in range(1, steps + 1):
                trust.check_and_advance_hwm(
                    config_dir,
                    krl_epoch=1,
                    floor_serial=1,
                    generation=2,
                    eid=eid,
                    row_rev=rev,
                    ae=1,
                )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(worker_count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert errors == []
    hwm = trust.read_hwm(config_dir)
    for i in range(worker_count):
        eid = f"vep_{i:032x}"
        assert hwm.endpoint_row_revs.get(eid) == steps
        assert hwm.endpoint_ae.get(eid) == 1


def test_bootstrap_rejects_excessive_cert_count_and_oversized_response(config_dir: Path) -> None:
    """S-10: bootstrap enforces both cert-count ceiling and 64 KiB HTTP wire cap."""

    from local_operator.clients._http import APIError
    from local_operator.vault_agent.client import VaultClient

    from .conftest import FakeResponse

    auth = FixtureAuthority()
    anchor = auth.anchor()
    bundle = auth.make_bootstrap()
    certs = list(bundle["certs"])
    while len(certs) <= trust.MAX_BOOTSTRAP_CERTS:
        certs.append(certs[0])
    bundle["certs"] = certs
    with pytest.raises(trust.TrustError) as exc:
        anchor.verify_bootstrap(bundle, config_dir=config_dir, now=NOW, persist_hwm=False)
    assert exc.value.code == "trust_wire_cap_exceeded"

    def _huge_bootstrap(_method: str, _url: str, **_kwargs: object) -> FakeResponse:
        resp = FakeResponse(200, {})
        resp.content = b"{" + b" " * 70_000 + b"}"
        return resp

    client = VaultClient(
        base_url="https://api.example.test/v1",
        bearer_headers={"Authorization": "Bearer tok"},
        request=_huge_bootstrap,
    )
    with pytest.raises(APIError) as exc_http:
        client.agent_bootstrap()
    assert exc_http.value.code == "payload_too_large"


def test_root_key_set_rejects_empty_duplicate_and_invalid_keys() -> None:
    auth = FixtureAuthority()
    for empty in (None, []):
        with pytest.raises(trust.TrustError) as exc:
            trust.TrustAnchor(root_pks=empty)
        assert exc.value.code == "trust_anchor_unconfigured"
    invalid_sets: list[Any] = [
        [auth.root_pk, auth.root_pk],
        [b"\x01" * 31],
        [bytes(32)],  # not a valid point on the curve
        b"\x01" * 32,  # one bare key is not a key set
    ]
    for invalid in invalid_sets:
        with pytest.raises(trust.TrustError) as exc:
            trust.TrustAnchor(root_pks=invalid)
        assert exc.value.code == "trust_invalid_root"


def test_bootstrap_accepts_any_key_and_a_mix_of_keys(config_dir: Path) -> None:
    one, two = FixtureAuthority(), FixtureAuthority(root_seed=secrets.token_bytes(32))
    anchor = trust.TrustAnchor(root_pks=(one.root_pk, two.root_pk))
    for auth in (one, two):
        anchor.verify_bootstrap(
            auth.make_bootstrap(), config_dir=config_dir, now=NOW, persist_hwm=False
        )
    mixed = two.make_bootstrap()
    mixed["krl"] = one.make_krl()
    mixed["floor"] = two.make_floor()
    mixed["certs"][0] = one.make_cert(
        purpose="enrol-beacon",
        kid="kid_beacon_01",
        alg="ed25519",
        pk_bytes=keys.public_key_from_seed(two.beacon_seed),
        valid_until=NOW + 3600,
        generation=2,
    )
    anchor.verify_bootstrap(
        mixed, config_dir=config_dir, now=NOW, require_beacon=True, persist_hwm=False
    )


def test_unknown_root_says_to_update_but_partial_or_tampered_does_not(
    config_dir: Path,
) -> None:
    one, stranger = FixtureAuthority(), FixtureAuthority(root_seed=secrets.token_bytes(32))
    anchor = trust.TrustAnchor(root_pks=(one.root_pk,))
    whole = stranger.make_bootstrap()
    with pytest.raises(trust.TrustError) as exc:
        anchor.verify_bootstrap(whole, config_dir=config_dir, now=NOW, persist_hwm=False)
    assert exc.value.code == trust.UNKNOWN_ROOT_CODE
    assert str(exc.value) == trust.UNKNOWN_ROOT_MESSAGE
    with pytest.raises(trust.TrustError) as direct:
        anchor.verify_krl(whole["krl"], now=NOW)
    assert direct.value.code == "trust_invalid_signature"

    # A known key signed another file in the set: damage or tampering, not a new root.
    partial = stranger.make_bootstrap()
    partial["floor"] = one.make_floor()
    with pytest.raises(trust.TrustError) as exc_partial:
        anchor.verify_bootstrap(partial, config_dir=config_dir, now=NOW, persist_hwm=False)
    assert exc_partial.value.code == "trust_invalid_signature"

    tampered = one.make_bootstrap()
    tampered["krl"]["valid_until"] += 1
    with pytest.raises(trust.TrustError) as exc_tampered:
        anchor.verify_bootstrap(tampered, config_dir=config_dir, now=NOW, persist_hwm=False)
    assert exc_tampered.value.code == "trust_invalid_signature"

    malformed = one.make_bootstrap()
    malformed["certs"][0]["purpose"] = "not-a-purpose"
    with pytest.raises(trust.TrustError) as exc_bad:
        anchor.verify_bootstrap(malformed, config_dir=config_dir, now=NOW, persist_hwm=False)
    assert exc_bad.value.code == "trust_invalid_object"


def test_two_keys_enforce_rollback_minimum_and_zero_grace_expiry(config_dir: Path) -> None:
    one, two = FixtureAuthority(), FixtureAuthority(root_seed=secrets.token_bytes(32))
    anchor = trust.TrustAnchor(root_pks=(one.root_pk, two.root_pk))
    anchor.verify_bootstrap(
        two.make_bootstrap(krl_epoch=2, floor_serial=2), config_dir=config_dir, now=NOW
    )
    with pytest.raises(trust.TrustError) as rollback:
        anchor.verify_bootstrap(
            one.make_bootstrap(krl_epoch=1, floor_serial=1),
            config_dir=config_dir,
            now=NOW,
            require_beacon=True,
        )
    assert rollback.value.code == "trust_hwm_rollback"
    expired = two.make_bootstrap(krl_epoch=2, floor_serial=2, valid_until=NOW + 100)
    with pytest.raises(trust.TrustError) as exc:
        anchor.verify_bootstrap(expired, config_dir=config_dir, now=NOW + 100, persist_hwm=False)
    assert exc.value.code == "trust_expired"
    beacon_signed_by_root = one.make_bootstrap()
    bh = wire.beacon_body_hash(
        beacon_seq=7,
        not_before=NOW - 60,
        valid_until=NOW + 600,
        random32=bytes([0x99]) * 32,
        provider_profiles=("google-enrol-v1", "microsoft-enrol-v1"),
        krl_epoch=1,
        floor_serial=1,
        generation=2,
        kid="kid_beacon_01",
    )
    beacon_signed_by_root["beacon"]["sig"] = keys.sign_proof(
        one.root_seed, wire.beacon_sig_message(bh)
    )
    with pytest.raises(trust.TrustError) as wrong_signer:
        anchor.verify_bootstrap(
            beacon_signed_by_root, now=NOW, require_beacon=True, persist_hwm=False
        )
    assert wrong_signer.value.code == "trust_invalid_signature"


def test_transfer_verifier_refuses_a_bridge_pin_equal_to_either_root(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.vault_agent.transfer_wire import (
        BRIDGE_PIN,
        TransferError,
        Verifier,
    )

    auth = FixtureAuthority()
    assert BRIDGE_PIN is not None
    for roots in ((BRIDGE_PIN.pk,), (auth.root_pk, BRIDGE_PIN.pk)):
        monkeypatch.setattr(trust, "RELEASE_ROOT_PKS", roots)
        with pytest.raises(TransferError):
            Verifier(
                auth.make_bootstrap(valid_until=int(time.time()) + 3600, include_beacon=False),
                config_dir,
            )


def test_release_root_pks_are_distinct_valid_points() -> None:
    from local_operator.vault_agent import crypto

    assert trust.RELEASE_ROOT_PKS
    for pk in trust.RELEASE_ROOT_PKS:
        assert len(pk) == 32
        assert crypto.validate_ed25519_public_key(pk) == pk
    assert len(set(trust.RELEASE_ROOT_PKS)) == len(trust.RELEASE_ROOT_PKS)


def test_wrong_purpose_alg_and_signer_are_refused_under_two_keys() -> None:
    one, two = FixtureAuthority(), FixtureAuthority(root_seed=secrets.token_bytes(32))
    anchor = trust.TrustAnchor(root_pks=(one.root_pk, two.root_pk))
    bundle = two.make_bootstrap()
    krl = anchor.verify_krl(bundle["krl"], now=NOW)
    good = bundle["certs"][0]
    assert good["purpose"] == "enrol-beacon"

    with pytest.raises(trust.TrustError) as wrong_purpose:
        anchor.verify_cert(good, krl=krl, expected_purpose="resolve-op", now=NOW)
    assert wrong_purpose.value.code == "trust_invalid_object"

    bad_alg = one.make_cert(
        purpose="enrol-beacon",
        kid="kid_beacon_01",
        alg="p256-hpke",
        pk_bytes=two.share_pk_sec1,
        valid_until=NOW + 3600,
    )
    with pytest.raises(trust.TrustError) as wrong_alg:
        anchor.verify_cert(bad_alg, krl=krl, now=NOW)
    assert wrong_alg.value.code == "trust_invalid_object"

    forged = one.make_bootstrap()["certs"][0]
    body_hash = wire.cert_body_hash(
        purpose=forged["purpose"],
        kid=forged["kid"],
        alg=forged["alg"],
        pk_bytes=crypto.b64url_decode_strict(forged["pk"]),
        not_before=forged["not_before"],
        valid_until=forged["valid_until"],
        generation=forged["generation"],
        serial=forged["serial"],
    )
    forged["sig"] = keys.sign_proof(one.share_op_seed, wire.cert_sig_message(body_hash))
    with pytest.raises(trust.TrustError) as wrong_signer:
        anchor.verify_cert(forged, krl=krl, now=NOW)
    assert wrong_signer.value.code == "trust_invalid_signature"
