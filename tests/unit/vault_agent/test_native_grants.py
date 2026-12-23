"""Native local retention, precedence, and operation-time verification."""

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import time
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.vault_agent import (
    crypto,
    eligibility,
    native_grants,
    resolve,
    share,
    wire,
)
from local_operator.vault_agent.client import VaultClient

from ._v21_harness import DLG_V2, ITEM_V2, NOW, VAULT_V2, FixtureAuthority
from .conftest import FakeResponse
from .test_v21_blind_share_resolve_and_op_status import _setup_gen2_device

MAX_AGE = eligibility.NATIVE_GRANT_MAX_AGE


def _stamp(seconds: int) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def _grant(gate: eligibility.Gate, number: int, expiry: int, *vaults: str) -> eligibility.Grant:
    return eligibility.Grant(
        f"vdl_{number:032x}",
        _stamp(expiry),
        gate.tenant_id,
        gate.endpoint_id,
        gate.key_fingerprint,
        vaults or (VAULT_V2,),
        ae=gate.ae,
        tm_inc=gate.tm_inc,
        generation=gate.generation,
    )


def _commit(
    config_dir: Path,
    gate: eligibility.Gate,
    auth: FixtureAuthority,
    rows: list[eligibility.Grant],
    *,
    now: int,
) -> list[eligibility.Grant]:
    # Retention boundary test seam: the real CLI signs/verifies every scope in
    # test_eligibility; use a verified bootstrap plus synthetic positive scope
    # deadlines here to exercise hours of rotation without sleeping.
    bootstrap = auth.anchor().verify_bootstrap(
        auth.make_bootstrap(include_beacon=False, valid_until=now + 600),
        config_dir=config_dir,
        now=now,
        required_purposes=("resolve-op",),
    )
    proof = native_grants.ReadEvidence(
        bootstrap, {(g.delegation_id, v): (now, now + 60) for g in rows for v in g.vault_ids}
    )
    return native_grants.commit(
        config_dir, gate, eligibility.grant_cache_revision(config_dir), rows, proof
    )


def test_repeated_rotations_bound_and_prune_without_renewing(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth = FixtureAuthority()
    gate = _setup_gen2_device(config_dir, monkeypatch, auth)
    # Put a full pre-history migration in the independent lane, then fill the
    # observed lane to its limit. The real one covers two 30-day lifetimes at 20
    # creates a day; a small one proves the same refusal without 78 commits.
    assert native_grants._HISTORY_ID_LIMIT == 62 * 20
    monkeypatch.setattr(native_grants, "_HISTORY_ID_LIMIT", 80)
    now = (NOW // 86_400 + 2) * 86_400 - 30
    clock = SimpleNamespace(time=lambda: now)
    monkeypatch.setattr(native_grants, "time", clock)
    migrated = [_grant(gate, i, now + 3600) for i in range(16)]
    eligibility.write_grant(config_dir, migrated[0], grants=migrated)
    first_seen = now
    initial_expiry = now + 2400
    first = _grant(gate, 16, initial_expiry)
    assert _commit(config_dir, gate, auth, [first], now=now) == [first]
    now += 31  # Rotate after midnight and send a conflicting later expiry for the first ID.
    overlap = replace(first, expires_at=_stamp(now + 86_400 * 2))
    assert _commit(config_dir, gate, auth, [overlap], now=now) == [first]
    for offset in range(16, 96, 16):
        rows = [_grant(gate, i, now + 3600) for i in range(offset, offset + 16)]
        assert len(_commit(config_dir, gate, auth, rows, now=now)) == 16
        now += 30
    path = eligibility.vault_dir(config_dir) / eligibility.GRANT_NAME
    before = path.read_bytes()
    assert len(native_grants.read_views(config_dir, gate).retained) == 80
    assert not _commit(config_dir, gate, auth, [_grant(gate, 96, now + 3600)], now=now)
    assert path.read_bytes() == before

    # A later claimed expiry did not renew the pair, and its first-seen ID
    # still counts until the immutable horizon; then all expired hints fall out.
    now = initial_expiry
    assert all(
        g.delegation_id != first.delegation_id
        for g in native_grants.read_views(config_dir, gate).retained
    )
    assert not _commit(config_dir, gate, auth, [overlap], now=now)
    assert path.read_bytes() == before
    now = first_seen + MAX_AGE + 240
    next_grant = _grant(gate, 96, now + MAX_AGE * 2)
    assert _commit(config_dir, gate, auth, [next_grant], now=now) == [
        replace(next_grant, expires_at=_stamp(now + MAX_AGE))
    ]
    views = native_grants.read_views(config_dir, gate)
    assert len(views.primary) == 1 and views.retained == []


def test_a_thirty_day_grant_stays_usable_until_it_expires(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth = FixtureAuthority()
    gate = _setup_gen2_device(config_dir, monkeypatch, auth)
    start = now = int(time())
    monkeypatch.setattr(native_grants, "time", SimpleNamespace(time=lambda: now))
    grant = _grant(gate, 7, start + 30 * 86_400)
    assert _commit(config_dir, gate, auth, [grant], now=now) == [grant]
    for elapsed, usable in ((86_400 + 1, True), (30 * 86_400 - 1, True), (30 * 86_400, False)):
        now = start + elapsed
        held = {g.delegation_id for g in native_grants.read_views(config_dir, gate).current}
        assert (grant.delegation_id in held) is usable, elapsed


@pytest.mark.parametrize("authority_skew", [0, 60])
def test_signed_read_overlap_cannot_revive_expired_id(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch, authority_skew: int
) -> None:
    auth = FixtureAuthority()
    gate = _setup_gen2_device(config_dir, monkeypatch, auth)
    first = now = int(time())
    horizon = first + MAX_AGE
    monkeypatch.setattr(native_grants, "time", SimpleNamespace(time=lambda: now))
    old = _grant(gate, 4, horizon)
    assert _commit(config_dir, gate, auth, [old], now=now) == [old]

    anchor = auth.anchor()
    local_seen = horizon - 2
    deadline = local_seen + authority_skew + 60
    bundle = anchor.verify_bootstrap(
        auth.make_bootstrap(include_beacon=False, valid_until=deadline + 600),
        config_dir=config_dir,
        now=local_seen,
    )
    rival = replace(
        old,
        expires_at=_stamp(horizon + 3600),
        write=True,
        max_share_ttl_seconds=600,
        vault_ids=(VAULT_V2, "vlt_" + "f" * 24),
    )
    proof = native_grants.ReadEvidence(
        bundle,
        {
            (old.delegation_id, vault): (
                local_seen,
                anchor.verify_challenge_response(
                    auth.sign_challenge(op_kind="resolve", vault=vault, exp_unix=deadline),
                    bootstrap=bundle,
                    expected_op_kind="resolve",
                    expected_tenant=gate.tenant_id,
                    expected_vault=vault,
                    expected_eid=gate.endpoint_id,
                    expected_ae=gate.ae,
                    config_dir=config_dir,
                    now=local_seen,
                ).exp_unix,
            )
            for vault in rival.vault_ids
        },
    )
    now = deadline - 1  # Include the last second allowed by issuance plus clock skew.
    # An unrelated publication must not prune the non-selectable tombstone.
    new = _grant(gate, 5, now + 3600)
    assert _commit(config_dir, gate, auth, [new], now=now) == [new]
    path = eligibility.vault_dir(config_dir) / eligibility.GRANT_NAME
    before = path.read_bytes()
    views = native_grants.read_views(config_dir, gate)
    assert views.primary == [new]
    assert {g.delegation_id for g in views.retained} == {DLG_V2}  # Unrelated migration only.
    assert proof.verified([rival], now=now) == [rival]
    revision = eligibility.grant_cache_revision(config_dir)
    assert native_grants.commit(config_dir, gate, revision, [rival], proof) == []
    assert path.read_bytes() == before
    assert eligibility.grant_cache_revision(config_dir) == revision


@pytest.mark.parametrize("current", [True, False])
def test_operation_selects_current_before_longer_hint_and_still_requires_proof(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch, current: bool
) -> None:
    auth = FixtureAuthority()
    gate = _setup_gen2_device(config_dir, monkeypatch, auth)
    now = int(time())
    monkeypatch.setattr(native_grants, "time", SimpleNamespace(time=lambda: now))
    omitted = "vlt_" + "f" * 24
    older = replace(
        _grant(gate, 0, now + 7200, VAULT_V2, omitted),
        delegation_id=DLG_V2,
        write=True,
        max_share_ttl_seconds=3600,
    )
    replacement = replace(_grant(gate, 1, now + 1800), write=True, max_share_ttl_seconds=600)
    eligibility.write_grant(config_dir, older)
    assert _commit(config_dir, gate, auth, [replacement], now=now) == [replacement]
    vault = VAULT_V2 if current else omitted
    expected = replacement if current else older
    probes = []

    def relay(method: str, url: str, **kwargs: Any) -> FakeResponse:
        if url.endswith("/vaults/agent/bootstrap"):
            return FakeResponse(
                200, auth.make_bootstrap(include_beacon=False, valid_until=now + 600)
            )
        assert url.endswith("/vaults/agent/challenge"), (method, url)
        body = kwargs["json"]
        assert crypto.verify_ed25519_strict(
            auth.dev_pk,
            wire.challenge_req_sig_message(
                op_kind=body["op_kind"],
                vault=body["vault"],
                delegation_id=body["delegation"],
                eid=body["eid"],
                ts_unix=body["ts"],
            ),
            crypto.b64url_decode_strict(body["sig"]),
        )
        probes.append((body["op_kind"], body["delegation"], body["vault"]))
        return FakeResponse(403, {"code": "delegation_required"})

    client = VaultClient(base_url="https://api.example.test/v1", bearer_headers={}, request=relay)
    path = eligibility.vault_dir(config_dir) / eligibility.GRANT_NAME
    before = path.read_bytes()
    with pytest.raises(resolve.VaultAgentRefusal, match="lop vault connect --sync"):
        resolve.resolve_item(
            config_dir,
            vault_id=vault,
            item_id=ITEM_V2,
            client_factory=lambda _: client,
            trust_anchor=auth.anchor(),
        )
    request = share.prepare_share(
        config_dir, source_secret="FIXTURE", name="fixture", vault_id=vault
    )
    assert request.grant.delegation_id == expected.delegation_id
    assert request.ttl_seconds == expected.max_share_ttl_seconds
    with pytest.raises(resolve.VaultAgentRefusal, match="lop vault connect --sync"):
        share.execute_prepared_share(
            config_dir,
            request,
            secret_reader=lambda *_: b"fixture",
            client_factory=lambda _: client,
            trust_anchor=auth.anchor(),
        )
    assert probes == [(kind, expected.delegation_id, vault) for kind in ("resolve", "share")]
    assert path.read_bytes() == before
