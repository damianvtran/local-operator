"""Trust anchor, cert chain, KRL, Floor GF, beacon, and monotone HWM tests (v2.1)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from local_operator.vault_agent import trust, wire

from ._v21_harness import EID_V2, NOW, TENANT_V2, FixtureAuthority


def test_default_trust_anchor_fails_closed_in_dark_build() -> None:
    """Production RELEASE_ROOT_PK is unpinned in dark build and MUST fail closed."""
    assert trust.RELEASE_ROOT_PK is None
    with pytest.raises(trust.TrustError) as exc:
        trust.TrustAnchor.default()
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
