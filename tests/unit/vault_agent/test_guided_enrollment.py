"""Dark guided completion with signed synthetic receipts and the real local store."""

from __future__ import annotations

import io
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest

from local_operator.hub_org import eligibility as hub
from local_operator.secrets import access, client
from local_operator.secrets.errors import SecretNotFound, StaleKeyEpoch
from local_operator.secrets.keys import stage_master_key, store_path
from local_operator.secrets.store import SecretRecord, SecretStore
from local_operator.vault_agent import cli, eligibility, enroll, keys, trust, wire

from ._v21_harness import EID_V2, NOW, TENANT_V2, FixtureAuthority
from .conftest import SEED

_OTHER_EID = "vep_" + "e" * 32


@dataclass
class _Guided:
    root: Path
    authority: FixtureAuthority = field(repr=False)
    attempt: enroll.GuidedEnrollmentAttempt
    now: int = NOW + 1

    @property
    def hwm(self) -> Path:
        return trust._hwm_path(self.root)

    def install(self, **options: Any) -> eligibility.Enrollment:
        defaults: dict[str, Any] = {
            "attempt": self.attempt,
            "seed": self.authority.dev_seed,
            "raw_receipt": self.authority.sign_endpoint_receipt(pk32=self.attempt.pk32),
            "anchor": self.authority.anchor(),
            "bootstrap_bundle": self.authority.make_bootstrap(),
            "clock": lambda: self.now,
        }
        return enroll.install_guided_enrollment(self.root, **(defaults | options))

    def signer(self, eid: str = EID_V2) -> tuple[SecretRecord, bytes] | None:
        if not store_path(self.root).exists():
            return None
        try:
            return access.open_store(self.root).read_for_copy(
                keys.delegation_secret_name(eid), role="delegation"
            )
        except SecretNotFound:
            return None


@pytest.fixture
def guided(config_dir: Path, monkeypatch: pytest.MonkeyPatch) -> _Guided:
    # No daemon or network. Use the real authorized keyfile path, including
    # access.resolve_master_key's interrupted-rotation recovery.
    monkeypatch.setattr(client, "ensure_broker", lambda *_a, **_kw: False)
    authority = FixtureAuthority()
    return _Guided(
        config_dir,
        authority,
        enroll.GuidedEnrollmentAttempt(
            selected_tenant=TENANT_V2,
            access_revision=eligibility.grant_cache_revision(config_dir),
            pk32=authority.dev_pk,
            issued_at=NOW,
            expires_at=NOW + 60,
        ),
    )


def _assert_refused(guided: _Guided, code: str, **options: Any) -> None:
    with pytest.raises(enroll.EnrolError) as refused:
        guided.install(**options)
    assert refused.value.code == code


def test_one_atomic_winner_and_no_replay_or_grant(guided: _Guided, monkeypatch) -> None:
    config_dir = guided.root
    eligibility._write_json(guided.hwm.parent / eligibility.ELIGIBILITY_NAME, {"eligible": False})
    trust.check_and_advance_hwm(config_dir, eid=_OTHER_EID, row_rev=7, ae=5)
    published: list[bytes] = []
    real_replace = os.replace

    def observe_replace(src, dst, **kwargs):
        real_replace(src, dst, **kwargs)
        if Path(dst) == guided.hwm:
            published.append(guided.hwm.read_bytes())

    monkeypatch.setattr(os, "replace", observe_replace)
    barrier = threading.Barrier(2)

    def compete():
        barrier.wait(timeout=5)
        try:
            return guided.install(label="Synthetic device")
        except enroll.EnrolError as exc:
            return exc.code

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(compete) for _ in range(2)]
        first, second = (result.result(timeout=5) for result in results)
    assert "guided_local_state_changed" in (first, second)
    enrolled = eligibility.read_enrollment(config_dir)
    assert enrolled is not None and enrolled in (first, second)
    assert eligibility._native_enrollment(enrolled, trust.read_hwm(config_dir)) == enrolled
    assert (enrolled.tenant_id, enrolled.eid, enrolled.state, enrolled.generation) == (
        TENANT_V2,
        EID_V2,
        "active",
        2,
    )
    assert enrolled.key_fingerprint == wire.key_fingerprint(guided.attempt.pk32)
    signer = guided.signer()
    assert signer is not None and bytes.fromhex(signer[1].decode()) == guided.authority.dev_seed
    assert trust.read_hwm(config_dir) == trust.TrustHWM(
        1, 1, 2, {_OTHER_EID: 7, EID_V2: 1}, {_OTHER_EID: 5, EID_V2: 1}
    )
    assert len(published) == 1 and published[0] == guided.hwm.read_bytes()
    envelope = json.loads(published[0])
    assert envelope["schema"] == 2
    assert envelope["enrollment"] == eligibility._enrollment_payload(enrolled)
    assert not (guided.hwm.parent / eligibility.ENROLLMENT_NAME).exists()
    assert not (guided.hwm.parent / eligibility.GRANT_NAME).exists()
    assert not (guided.hwm.parent / eligibility.ELIGIBILITY_NAME).exists()
    assert eligibility.gate(config_dir) is None
    _assert_refused(guided, "guided_local_state_changed")
    # Even a newly snapshotted revision is not permission to overwrite.
    fresh = replace(guided.attempt, access_revision=eligibility.grant_cache_revision(config_dir))
    _assert_refused(guided, "guided_local_state_exists", attempt=fresh)
    assert fresh.access_revision == guided.attempt.access_revision + 1
    assert len(published) == 1
    assert guided.signer() == signer


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"tenant": TENANT_V2.upper().replace("5555", "5556")}, "trust_invalid_object"),
        ({"pk32": keys.public_key_from_seed(SEED)}, "trust_invalid_object"),
        ({"authority_time": NOW - 1}, "guided_receipt_stale"),
        ({"authority_time": NOW + 60}, "guided_receipt_stale"),
        ({"state": "paused"}, "guided_endpoint_inactive"),
        ({"state": "revoked"}, "guided_endpoint_inactive"),
        ({"generation": 1}, "trust_generation_floor"),
        ({"floor_serial": 0}, "trust_hwm_rollback"),
    ],
    ids=[
        "wrong-team",
        "wrong-key",
        "before-attempt",
        "at-expiry",
        "paused",
        "revoked",
        "gen1",
        "floor",
    ],
)
def test_signed_receipt_must_match_original_attempt(guided: _Guided, changes, code) -> None:
    receipt = guided.authority.sign_endpoint_receipt(**({"pk32": guided.attempt.pk32} | changes))
    _assert_refused(guided, code, raw_receipt=receipt)
    assert eligibility.grant_cache_revision(guided.root) == guided.attempt.access_revision
    assert not guided.hwm.exists()
    assert not store_path(guided.root).exists()


def test_signed_future_generation_leaves_local_state_unchanged(guided: _Guided) -> None:
    trust.check_and_advance_hwm(guided.root, generation=2, eid=_OTHER_EID, row_rev=7, ae=5)
    before = guided.hwm.read_bytes()
    receipt = guided.authority.sign_endpoint_receipt(pk32=guided.attempt.pk32, generation=3)
    anchor = guided.authority.anchor()
    bundle = guided.authority.make_bootstrap(generation=3)
    bootstrap = anchor.verify_bootstrap(bundle, now=guided.now, persist_hwm=False)
    # The trust layer can verify this future generation. Only guided publication
    # must refuse it, because native access cannot use what it would commit.
    verified = anchor.verify_endpoint_receipt(
        receipt,
        bootstrap=bootstrap,
        expected_pk32=guided.attempt.pk32,
        expected_tenant=guided.attempt.selected_tenant,
        now=guided.now,
    )
    assert (verified.state, verified.generation) == ("active", 3)
    _assert_refused(
        guided, "guided_endpoint_inactive", raw_receipt=receipt, bootstrap_bundle=bundle
    )
    assert guided.hwm.read_bytes() == before
    assert not (guided.hwm.parent / eligibility._GRANT_REVISION_NAME).exists()
    assert not store_path(guided.root).exists()
    assert eligibility.read_enrollment(guided.root) is None
    assert not (guided.hwm.parent / eligibility.GRANT_NAME).exists()


def test_derived_key_and_both_signatures_are_required(guided: _Guided) -> None:
    _assert_refused(guided, "guided_seed_mismatch", seed=SEED)
    receipt = guided.authority.sign_endpoint_receipt(pk32=guided.attempt.pk32)
    _assert_refused(guided, "trust_invalid_signature", raw_receipt=dict(receipt, row_rev=2))
    bootstrap = guided.authority.make_bootstrap()
    bootstrap["floor"]["serial"] += 1
    _assert_refused(guided, "trust_invalid_signature", bootstrap_bundle=bootstrap)
    bootstrap = guided.authority.make_bootstrap(revoked_kids=("kid_endpoint_01",))
    _assert_refused(guided, "trust_revoked_kid", bootstrap_bundle=bootstrap)
    assert eligibility.grant_cache_revision(guided.root) == guided.attempt.access_revision
    assert not guided.hwm.exists()
    assert not store_path(guided.root).exists()


@pytest.mark.parametrize("minimum", ["row_rev", "ae", "krl_epoch", "floor_serial"])
def test_no_trust_floor_rewind(guided: _Guided, minimum: str) -> None:
    minima: dict[str, Any] = {minimum: 2}
    trust.check_and_advance_hwm(guided.root, eid=EID_V2, **minima)
    saved = guided.hwm.read_bytes()
    _assert_refused(guided, "trust_hwm_rollback")
    assert guided.hwm.read_bytes() == saved
    assert not store_path(guided.root).exists()
    assert eligibility.grant_cache_revision(guided.root) == guided.attempt.access_revision


@pytest.mark.parametrize(
    ("name", "entry", "code"),
    [
        (eligibility.ENROLLMENT_NAME, "{", "guided_local_state_exists"),
        (eligibility.GRANT_NAME, "{", "guided_local_state_exists"),
        (eligibility.LOCAL_STOP_NAME, "{", "guided_local_state_exists"),
        (eligibility.LOCAL_STOP_NAME, '{"schema":1,"stopped":false}', "guided_local_state_exists"),
        (trust.HWM_NAME, '{"schema":3}', "trust_hwm_corrupt"),
        (trust.HWM_NAME, '{"schema":2,"enrollment":{}}', "trust_hwm_corrupt"),
        (eligibility._GRANT_REVISION_NAME, '{"schema":1,"revision":3,"revision":1}', None),
    ],
)
def test_refuses_existing_targets_without_repair(guided: _Guided, name, entry, code) -> None:
    file = guided.hwm.parent / name
    file.write_text(entry, encoding="utf-8")
    if code is None:
        with pytest.raises(OSError, match="Invalid grant cache revision"):
            guided.install()
    else:
        _assert_refused(guided, code)
        assert eligibility.grant_cache_revision(guided.root) == guided.attempt.access_revision
    assert file.read_text(encoding="utf-8") == entry
    assert not store_path(guided.root).exists()
    if file != guided.hwm:
        assert not guided.hwm.exists()


def test_revision_aba_and_stop_block_guided_completion(guided: _Guided) -> None:
    root = guided.root
    eligibility.set_local_stop(root, True)
    stopped_revision = eligibility.grant_cache_revision(root)
    stopped = replace(guided.attempt, access_revision=stopped_revision)
    _assert_refused(guided, "guided_local_state_exists", attempt=stopped)
    assert eligibility.is_locally_stopped(root)
    eligibility.set_local_stop(root, False)
    _assert_refused(guided, "guided_local_state_changed")
    assert eligibility.grant_cache_revision(root) == guided.attempt.access_revision + 2
    assert not guided.hwm.exists() and not store_path(root).exists()


def test_collision_does_not_consume_revision_or_adopt_signer(guided: _Guided) -> None:
    keys.store_seed(EID_V2, guided.authority.dev_seed, guided.root)
    prior = guided.signer()
    _assert_refused(guided, "guided_seed_exists")
    assert prior is not None and guided.signer() == prior
    assert eligibility.grant_cache_revision(guided.root) == guided.attempt.access_revision
    assert not guided.hwm.exists() and eligibility.read_enrollment(guided.root) is None


@pytest.mark.parametrize("expiry_at", ["staging", "hwm-fsync", "cert-at-hwm-fsync"])
def test_original_attempt_and_cert_must_be_current_after_temp_fsync(
    guided: _Guided, monkeypatch, expiry_at: str
) -> None:
    root = guided.root
    trust.check_and_advance_hwm(root, eid=_OTHER_EID, row_rev=9, ae=3)
    baseline = guided.hwm.read_bytes()
    cached = guided.hwm.parent / eligibility.ELIGIBILITY_NAME
    eligibility._write_json(cached, {"eligible": False})
    cache_before = cached.read_bytes()
    expected = "guided_attempt_stale"
    expire_at = guided.attempt.expires_at
    bundle = guided.authority.make_bootstrap()
    if expiry_at == "cert-at-hwm-fsync":
        expected = "trust_expired"
        expire_at = NOW + 2
        bundle = guided.authority.make_bootstrap(valid_until=expire_at, include_beacon=False)

    expired = False

    def expire() -> None:
        nonlocal expired
        assert guided.signer() is not None
        assert guided.hwm.read_bytes() == baseline
        expired = True
        guided.now = expire_at

    if expiry_at == "staging":
        insert = SecretStore._insert

        def insert_then_expire(store, *args, **kwargs):
            result = insert(store, *args, **kwargs)
            expire()
            return result

        monkeypatch.setattr(SecretStore, "_insert", insert_then_expire)
    else:
        mkstemp, fsync = hub.tempfile.mkstemp, os.fsync
        hwm_fd = None

        def track_hwm_temp(*args, **kwargs):
            nonlocal hwm_fd
            fd, name = mkstemp(*args, **kwargs)
            if kwargs.get("prefix") == f".{trust.HWM_NAME}.":
                hwm_fd = fd
            return fd, name

        def fsync_then_expire(fd):
            fsync(fd)
            if fd == hwm_fd:
                expire()

        monkeypatch.setattr(hub.tempfile, "mkstemp", track_hwm_temp)
        monkeypatch.setattr(os, "fsync", fsync_then_expire)

    _assert_refused(guided, expected, bootstrap_bundle=bundle)
    assert expired and guided.hwm.read_bytes() == baseline and cached.read_bytes() == cache_before
    assert not list(guided.hwm.parent.glob(f".{trust.HWM_NAME}.*.tmp"))
    assert guided.signer() is None
    assert eligibility.grant_cache_revision(root) == guided.attempt.access_revision + 1
    assert eligibility.read_enrollment(root) is None
    assert not eligibility.is_floor_pinned_gen2(root)


@pytest.mark.parametrize("outcome", ["delayed", "uncommitted", "committed", "unknown"])
def test_replace_decision_reconciles_only_on_error(
    guided: _Guided, monkeypatch, outcome: str
) -> None:
    real_replace, read_snapshot = os.replace, trust._read_hwm_snapshot
    replaces = 0

    def replace_or_fail(src, dst, **kwargs):
        nonlocal replaces
        if Path(dst) != guided.hwm:
            return real_replace(src, dst, **kwargs)
        replaces += 1
        # The authorization decision preceded this call. Visibility may come
        # later; the original deadline is not a reason to undo a commit.
        guided.now = guided.attempt.expires_at
        if outcome in ("delayed", "committed"):
            real_replace(src, dst, **kwargs)
        if outcome != "delayed":
            raise OSError("synthetic replace result")

    def read_or_fail(root):
        if replaces and outcome == "unknown":
            raise trust._unreadable_hwm()
        return read_snapshot(root)

    monkeypatch.setattr(os, "replace", replace_or_fail)
    with monkeypatch.context() as unreadable:
        unreadable.setattr(trust, "_read_hwm_snapshot", read_or_fail)
        if outcome == "uncommitted":
            with pytest.raises(OSError, match="synthetic replace result"):
                guided.install()
        elif outcome == "unknown":
            _assert_refused(guided, "guided_publication_uncertain")
        else:
            assert guided.install() == eligibility.read_enrollment(guided.root)
    assert replaces == 1
    assert guided.hwm.exists() == (outcome in ("delayed", "committed"))
    assert (guided.signer() is None) == (outcome == "uncommitted")
    if outcome == "unknown":
        # Reread was unavailable, so keep the inert signer even though no
        # publication actually happened. It cannot become a pending device.
        assert eligibility.read_enrollment(guided.root) is None
        assert eligibility.gate(guided.root) is None


@pytest.mark.parametrize("postcommit", ["plain", "rotated", "new-id", "new-value"])
def test_store_failure_after_commit_erases_only_exact_signer(
    guided: _Guided, monkeypatch, postcommit
):
    restrict = SecretStore._restrict_modes
    root = guided.root
    name = keys.delegation_secret_name(EID_V2)
    owned: SecretRecord | None = None
    surviving: tuple[SecretRecord, bytes] | None = None

    def fail_once_staged(store):
        nonlocal owned, surviving
        restrict(store)
        if owned is not None:
            return
        try:
            record, value = store.read_for_copy(name, role="delegation")
        except SecretNotFound:  # initialize's pre-insert mode check
            return
        owned = record
        if postcommit == "rotated":
            next_key = bytes(reversed(range(32)))
            stage_master_key(root, next_key)
            assert access.open_store(root).rotate(next_key) == 1
            with pytest.raises(StaleKeyEpoch):
                store._delete_staged_delegation(name, record.record_id, value)
        elif postcommit == "new-id":
            store.delete(name, role="delegation")
            new = store.set(name, value, role="delegation")
            assert new.record_id != record.record_id
            surviving = (new, value)
        elif postcommit == "new-value":
            changed = SEED.hex().encode("ascii")
            updated = store.update(name, changed, role="delegation")
            assert updated.record_id == record.record_id
            surviving = (updated, changed)
        raise OSError("synthetic postcommit mode failure")

    monkeypatch.setattr(SecretStore, "_restrict_modes", fail_once_staged)
    with pytest.raises(OSError, match="synthetic postcommit mode failure"):
        guided.install()
    assert owned is not None
    assert guided.signer() == surviving
    store = access.open_store(root)
    if postcommit == "rotated":
        assert store.key_generation() == 2
    assert store.verify_audit()[0]
    if postcommit in ("plain", "rotated"):
        assert [
            (event.event, event.secret_id) for event in store.audit_entries() if event.secret_id
        ] == [("set", owned.record_id), ("delete", owned.record_id)]
    assert eligibility.grant_cache_revision(root) == guided.attempt.access_revision + 1
    assert not guided.hwm.exists()
    assert eligibility.read_enrollment(root) is None


@pytest.mark.parametrize("install_first", [True, False], ids=["install-first", "forget-first"])
def test_actual_disconnect_orders_with_guided_staging(guided: _Guided, monkeypatch, install_first):
    root = guided.root
    entered, waiting, release = threading.Event(), threading.Event(), threading.Event()
    sweep = keys.delete_all_seeds
    real_lock, real_replace = eligibility._signer_lifecycle_lock, os.replace
    out, err = io.StringIO(), io.StringIO()

    def pause() -> None:
        entered.set()
        assert release.wait(5), "test never released the first operation"

    @contextmanager
    def observe_signer_lock(target):
        if entered.is_set():
            waiting.set()
        with real_lock(target):
            yield

    def wait_at_replace(src, dst, **kwargs):
        if install_first and Path(dst) == guided.hwm and not entered.is_set():
            pause()
        real_replace(src, dst, **kwargs)

    def wait_after_sweep(target):
        removed = sweep(target)
        if not install_first:
            pause()
        return removed

    monkeypatch.setattr(eligibility, "_signer_lifecycle_lock", observe_signer_lock)
    monkeypatch.setattr(os, "replace", wait_at_replace)
    monkeypatch.setattr(keys, "delete_all_seeds", wait_after_sweep)
    if not install_first:
        keys.store_seed(_OTHER_EID, SEED, root)

    def forget() -> int:
        return cli.disconnect(root, out=out, err=err)

    def install():
        if install_first:
            return guided.install()
        _assert_refused(guided, "guided_local_state_changed")

    first, second = (install, forget) if install_first else (forget, install)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(first)
        try:
            assert entered.wait(5)
            b = pool.submit(second)
            assert waiting.wait(5)
            assert (guided.signer() is not None) == install_first
            assert guided.signer(_OTHER_EID) is None
            assert not guided.hwm.exists()
        finally:
            release.set()
        a_result, b_result = a.result(timeout=5), b.result(timeout=5)
    assert (b_result if install_first else a_result) == cli.EXIT_OK
    assert out.getvalue() and not err.getvalue()
    assert guided.signer() is None and eligibility.read_enrollment(root) is None
    assert (
        eligibility.grant_cache_revision(root) == guided.attempt.access_revision + 1 + install_first
    )
    if install_first:
        assert json.loads(guided.hwm.read_bytes())["enrollment"] is None
        assert trust.read_hwm(root) == trust.TrustHWM(1, 1, 2, {EID_V2: 1}, {EID_V2: 1})
        assert eligibility.is_floor_pinned_gen2(root)
    else:
        assert not guided.hwm.exists()
