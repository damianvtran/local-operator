"""Vault schema-2 reader and forget contracts, seeded directly on disk."""

from __future__ import annotations

import json
import os
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.hub_org import eligibility as hub
from local_operator.secrets.keys import secrets_dir
from local_operator.vault_agent import cli, eligibility, keys, trust

from ._v21_harness import EID_V2, NOW, TENANT_V2, VAULT_V2, FixtureAuthority
from .conftest import SEED

_OTHER_EID = "vep_" + "e" * 32
_NONCANONICAL_EID = "vep_" + "E" * 32
_U64_MAX = (1 << 64) - 1


@pytest.fixture
def embedded(config_dir: Path) -> tuple[Path, eligibility.Enrollment]:
    enrollment = eligibility.Enrollment(
        eid=EID_V2,
        tenant_id=TENANT_V2,
        ae=3,
        row_rev=5,
        tm_inc=1,
        generation=2,
        key_fingerprint=keys.fingerprint_for_seed(SEED),
        authority_time=17,
        floor_serial=13,
        krl_epoch=11,
    )
    path = config_dir / "vault" / trust.HWM_NAME
    path.parent.mkdir()
    path.write_text(
        json.dumps(
            {
                "schema": 2,
                "krl_epoch": 11,
                "floor_serial": 13,
                "generation": 2,
                "endpoint_row_revs": {EID_V2: 5, _OTHER_EID: 2},
                "endpoint_ae": {EID_V2: 3, _OTHER_EID: 1},
                "enrollment": asdict(enrollment),
            }
        ),
        encoding="utf-8",
    )
    return path, enrollment


def _cache_native_status(config_dir: Path, enrollment: eligibility.Enrollment, monkeypatch) -> None:
    monkeypatch.setattr(
        hub, "eligible_orgs", lambda _: [hub.OrgRef(TENANT_V2, "Fixture", "member")]
    )
    eligibility._write_json(
        config_dir / "vault" / eligibility.ELIGIBILITY_NAME,
        {
            **eligibility._native_binding(enrollment),
            "base_url": eligibility._configured_base_url(config_dir),
            "checked_at": time.time(),
            "native_custody": True,
            "eligible": True,
            "tenant_state": "enabled",
        },
    )


@pytest.mark.parametrize("reader", ["gate", "checked", "status"])
def test_readers_use_one_committed_snapshot(config_dir, embedded, monkeypatch, reader) -> None:
    path, enrollment = embedded
    _cache_native_status(config_dir, enrollment, monkeypatch)
    assert not (path.parent / eligibility.ENROLLMENT_NAME).exists()
    reads = 0
    parse = trust._parse_hwm_snapshot
    replacement = dict(json.loads(path.read_bytes()), generation=3, enrollment=None)

    def replace_at_parse(root: Path, data: Any) -> trust._HwmSnapshot:
        nonlocal reads
        reads += 1
        if reads == 1:
            # The old inode was read and closed, but its contents have not yet
            # been projected. Mixing in the new generation would close the gate.
            hub._atomic_write(path, replacement)
        return parse(root, data)

    monkeypatch.setattr(trust, "_parse_hwm_snapshot", replace_at_parse)
    if reader == "gate":
        gate = eligibility.gate(config_dir)
        assert gate is not None and gate.is_gen2 and gate.endpoint_id == enrollment.eid
    else:
        assert eligibility.read_enrollment(config_dir, check_hwm=reader == "checked") == enrollment
    assert reads == 1
    assert eligibility.read_enrollment(config_dir, check_hwm=False) is None
    assert eligibility.gate(config_dir) is None
    assert eligibility.is_floor_pinned_gen2(config_dir)


def test_advances_keep_enrollment_and_all_floors(config_dir, embedded, monkeypatch) -> None:
    path, enrollment = embedded
    _cache_native_status(config_dir, enrollment, monkeypatch)
    expected = eligibility.Gate(
        TENANT_V2, EID_V2, "Fixture", 2, 3, 5, "", 1, enrollment.key_fingerprint
    )
    assert eligibility.gate(config_dir) == expected

    trust.check_and_advance_hwm(config_dir, krl_epoch=14)
    trust.check_and_advance_hwm(config_dir, floor_serial=15, eid=_OTHER_EID, row_rev=4, ae=2)
    assert eligibility.gate(config_dir) == expected
    trust.check_and_advance_hwm(config_dir, generation=3, eid=EID_V2, row_rev=6, ae=4)
    assert eligibility.read_enrollment(config_dir) is None
    assert eligibility.read_enrollment(config_dir, check_hwm=False) == enrollment
    assert eligibility.gate(config_dir) is None

    eligibility.clear_enrollment(config_dir)
    saved = path.read_bytes()
    assert json.loads(saved) == {
        "schema": 2,
        "krl_epoch": 14,
        "floor_serial": 15,
        "generation": 3,
        "endpoint_row_revs": {EID_V2: 6, _OTHER_EID: 4},
        "endpoint_ae": {EID_V2: 4, _OTHER_EID: 2},
        "enrollment": None,
    }
    for attempt in (
        lambda: trust.check_and_advance_hwm(config_dir, krl_epoch=13),
        lambda: trust.check_and_advance_hwm(config_dir, floor_serial=14),
        lambda: trust.check_and_advance_hwm(config_dir, generation=2),
        lambda: trust.check_and_advance_hwm(config_dir, eid=EID_V2, row_rev=5),
        lambda: trust.check_and_advance_hwm(config_dir, eid=EID_V2, ae=3),
        lambda: trust.check_and_advance_hwm(config_dir, eid=_OTHER_EID, ae=1),
    ):
        with pytest.raises(trust.TrustError) as refusal:
            attempt()
        assert refusal.value.code == "trust_hwm_rollback"
    assert path.read_bytes() == saved
    assert eligibility.is_floor_pinned_gen2(config_dir)


@pytest.mark.parametrize("forget_first", [False, True])
@pytest.mark.parametrize("disconnect", [False, True], ids=["enrollment_only", "disconnect"])
def test_in_flight_advance_and_forget_preserve_both_updates(
    config_dir, embedded, monkeypatch, forget_first, disconnect
) -> None:
    path, _ = embedded
    writing, waiting, resume = threading.Event(), threading.Event(), threading.Event()
    atomic_write, hwm_lock = hub._atomic_write, trust._hwm_lock

    def pause_at_replace(target: Path, payload, **kwargs) -> None:
        if target == path and not writing.is_set():
            writing.set()
            assert resume.wait(5), "test did not release the first publisher"
        atomic_write(target, payload, **kwargs)

    @contextmanager
    def observe_lock_attempt(root: Path):
        if writing.is_set():
            waiting.set()
        with hwm_lock(root):
            yield

    def advance() -> None:
        trust.check_and_advance_hwm(
            config_dir, krl_epoch=16, floor_serial=18, eid=EID_V2, row_rev=6, ae=4
        )

    def forget() -> None:
        clear = eligibility.clear_device_access if disconnect else eligibility.clear_enrollment
        clear(config_dir)

    monkeypatch.setattr(hub, "_atomic_write", pause_at_replace)
    monkeypatch.setattr(trust, "_hwm_lock", observe_lock_attempt)
    first, second = (forget, advance) if forget_first else (advance, forget)
    with ThreadPoolExecutor(max_workers=2) as workers:
        initial = workers.submit(first)
        try:
            assert writing.wait(5), "the first publisher never reached its write"
            concurrent = workers.submit(second)
            assert waiting.wait(5), "the second publisher never attempted the HWM lock"
        finally:
            resume.set()
        initial.result(timeout=5)
        concurrent.result(timeout=5)

    trust.check_and_advance_hwm(config_dir, floor_serial=19)
    assert trust.read_hwm(config_dir) == trust.TrustHWM(
        16, 19, 2, {EID_V2: 6, _OTHER_EID: 2}, {EID_V2: 4, _OTHER_EID: 1}
    )
    assert json.loads(path.read_bytes())["enrollment"] is None
    assert eligibility.read_enrollment(config_dir, check_hwm=False) is None


@pytest.mark.parametrize(
    "fault",
    [
        "json",
        "unknown",
        "missing",
        "partial",
        "unbound",
        "duplicate",
        "low_generation",
        "sidecar",
        "null_with_sidecar",
    ],
)
def test_corrupt_or_ambiguous_state_never_reads_or_rewrites(
    config_dir, embedded, monkeypatch, fault
) -> None:
    path, enrollment = embedded
    snapshot = json.loads(path.read_bytes())
    sidecar = path.parent / eligibility.ENROLLMENT_NAME
    if fault == "unknown":
        snapshot["schema"] = 3
    elif fault == "missing":
        del snapshot["enrollment"]
    elif fault == "partial":
        del snapshot["enrollment"]["authority_time"]
    elif fault == "unbound":
        snapshot["endpoint_ae"] = {}
    elif fault == "low_generation":
        snapshot.update(generation=1, enrollment=None)
    elif fault in ("sidecar", "null_with_sidecar"):
        sidecar.write_text("corrupt sidecar still counts", encoding="utf-8")
        if fault == "null_with_sidecar":
            snapshot["enrollment"] = None
    raw = json.dumps(snapshot)
    if fault == "json":
        raw = raw[:-1]
    elif fault == "duplicate":
        raw = raw[:-1] + ', "endpoint_ae": {}}'
    path.write_text(raw, encoding="utf-8")

    for check_hwm in (False, True):
        assert eligibility.read_enrollment(config_dir, check_hwm=check_hwm) is None
    assert eligibility.is_floor_pinned_gen2(config_dir)
    monkeypatch.setattr(
        hub, "eligible_orgs", lambda _: [hub.OrgRef(TENANT_V2, "Fixture", "member")]
    )
    monkeypatch.setattr(
        eligibility,
        "_owner",
        lambda _: SimpleNamespace(tenant_id=TENANT_V2, endpoint_id="bep_Fake"),
    )
    control = config_dir / "legacy_control"
    legacy_status = {
        "base_url": eligibility._configured_base_url(config_dir),
        "checked_at": time.time(),
        "tenant_id": TENANT_V2,
        "endpoint_id": "bep_Fake",
        "delegations_available": True,
        "eligible": True,
        "tenant_state": "enabled",
        "principal_state": "approved",
    }
    eligibility._write_json(control / "vault" / eligibility.ELIGIBILITY_NAME, legacy_status)
    eligibility._write_json(path.parent / eligibility.ELIGIBILITY_NAME, legacy_status)
    assert eligibility.gate(control) is not None
    assert eligibility.gate(config_dir) is None
    revision = eligibility.grant_cache_revision(config_dir)
    for operation in (
        lambda: trust.read_hwm(config_dir),
        lambda: trust.check_and_advance_hwm(config_dir, krl_epoch=20),
        lambda: eligibility.write_enrollment(config_dir, enrollment),
        lambda: eligibility.clear_enrollment(config_dir),
    ):
        with pytest.raises(trust.TrustError):
            operation()
    assert eligibility.grant_cache_revision(config_dir) == revision
    assert path.read_text(encoding="utf-8") == raw
    if fault in ("sidecar", "null_with_sidecar"):
        assert sidecar.read_text(encoding="utf-8") == "corrupt sidecar still counts"


@pytest.mark.parametrize("forgotten", [False, True], ids=["active", "forgotten"])
@pytest.mark.parametrize("map_name", ["endpoint_row_revs", "endpoint_ae"])
@pytest.mark.parametrize("fault", ["eid", "overflow"])
def test_invalid_map_entry_refused_on_read_and_write(
    config_dir, embedded, monkeypatch, forgotten, map_name, fault
) -> None:
    path, enrollment = embedded
    _cache_native_status(config_dir, enrollment, monkeypatch)
    if forgotten:
        eligibility.clear_enrollment(config_dir)
    else:
        assert eligibility.gate(config_dir) is not None

    def advance(eid: str, value: int) -> trust.TrustHWM:
        return trust.check_and_advance_hwm(
            config_dir,
            eid=eid,
            row_rev=value if map_name == "endpoint_row_revs" else None,
            ae=value if map_name == "endpoint_ae" else None,
        )

    eid, value = (_NONCANONICAL_EID, 1) if fault == "eid" else (_OTHER_EID, _U64_MAX + 1)
    advance(_OTHER_EID, _U64_MAX)
    saved = path.read_bytes()
    assert json.loads(saved)[map_name][_OTHER_EID] == _U64_MAX
    with pytest.raises(trust.TrustError):
        advance(eid, value)
    assert path.read_bytes() == saved

    snapshot = json.loads(saved)
    snapshot[map_name][eid] = value
    corrupt = json.dumps(snapshot).encode()
    path.write_bytes(corrupt)
    assert eligibility.gate(config_dir) is None
    assert eligibility.read_enrollment(config_dir, check_hwm=False) is None
    with pytest.raises(trust.TrustError):
        trust.read_hwm(config_dir)
    with pytest.raises(trust.TrustError):
        trust.check_and_advance_hwm(config_dir, floor_serial=20)
    assert path.read_bytes() == corrupt


@pytest.mark.parametrize(
    "counter",
    ["ae", "row_rev", "tm_inc", "generation", "authority_time", "krl_epoch", "floor_serial"],
)
def test_projected_receipt_rejects_overflow_on_read_and_write(
    config_dir, embedded, monkeypatch, counter
) -> None:
    path, enrollment = embedded
    _cache_native_status(config_dir, enrollment, monkeypatch)
    assert eligibility.gate(config_dir) is not None
    saved = path.read_bytes()
    revision = eligibility.grant_cache_revision(config_dir)
    overflow = replace(enrollment, **{counter: _U64_MAX + 1})
    assert eligibility._enrollment_from_mapping(asdict(overflow), complete=True) is None
    with pytest.raises(trust.TrustError):
        eligibility.write_enrollment(config_dir, overflow)
    assert eligibility.grant_cache_revision(config_dir) == revision
    assert path.read_bytes() == saved

    corrupt = json.dumps(dict(json.loads(saved), enrollment=asdict(overflow))).encode()
    path.write_bytes(corrupt)
    assert eligibility.gate(config_dir) is None
    assert eligibility.read_enrollment(config_dir, check_hwm=False) is None
    with pytest.raises(trust.TrustError):
        eligibility.clear_enrollment(config_dir)
    assert eligibility.grant_cache_revision(config_dir) == revision
    assert path.read_bytes() == corrupt


def test_schema1_legacy_numbers_and_map_shape_stay_compatible(config_dir, embedded) -> None:
    path, enrollment = embedded
    oversized = _U64_MAX + 1
    legacy = {
        "schema": 1,
        "krl_epoch": 11,
        "floor_serial": 13,
        "generation": 2,
        "endpoint_ae": {"bep_legacy": oversized},
    }
    saved = (json.dumps(legacy, indent=2) + "\n").encode()
    path.write_bytes(saved)
    assert trust.read_hwm(config_dir).endpoint_ae == legacy["endpoint_ae"]
    assert trust.read_hwm(config_dir).endpoint_row_revs == {}
    enrollment = replace(enrollment, tm_inc=oversized, authority_time=oversized)
    eligibility.write_enrollment(config_dir, enrollment)
    assert eligibility.read_enrollment(config_dir) == enrollment
    assert json.loads((path.parent / eligibility.ENROLLMENT_NAME).read_bytes()) == dict(
        asdict(enrollment), schema=1
    )
    assert path.read_bytes() == saved
    trust.check_and_advance_hwm(config_dir, floor_serial=14)
    assert json.loads(path.read_bytes()) == dict(legacy, floor_serial=14, endpoint_row_revs={})


@pytest.mark.parametrize("forgotten", [False, True], ids=["active", "forgotten"])
def test_expired_bootstrap_does_not_advance_envelope(config_dir, embedded, forgotten) -> None:
    path, _ = embedded
    if forgotten:
        eligibility.clear_enrollment(config_dir)
    before = path.read_bytes()
    auth = FixtureAuthority()
    anchor = auth.anchor()
    bundle = auth.make_bootstrap(krl_epoch=12, floor_serial=14, beacon_valid_until=NOW + 10)
    anchor.verify_bootstrap(bundle, config_dir=config_dir, now=NOW + 9, persist_hwm=False)
    with pytest.raises(trust.TrustError) as refusal:
        anchor.verify_bootstrap(bundle, config_dir=config_dir, now=NOW + 10)
    assert refusal.value.code == "trust_expired"
    assert path.read_bytes() == before


@pytest.mark.parametrize("fault", ["link", "fifo", "changed_inode", "changed_mode"])
def test_hwm_checks_file_metadata_before_decoding(config_dir, embedded, monkeypatch, fault) -> None:
    path, _ = embedded
    before = path.read_bytes()
    lstat, open_file, fstat = Path.lstat, os.open, os.fstat
    flags_seen = []

    def local_lstat(target, *args, **kwargs):
        if target == path and fault in ("link", "fifo"):
            return SimpleNamespace(st_mode=stat.S_IFLNK if fault == "link" else stat.S_IFIFO)
        return lstat(target, *args, **kwargs)

    def local_open(target, flags, *args, **kwargs):
        if target == path:
            flags_seen.append(flags)
        return open_file(target, flags, *args, **kwargs)

    def local_fstat(fd):
        fields = list(fstat(fd))
        if fault == "changed_mode":
            fields[0] = stat.S_IFIFO
        elif fault == "changed_inode":
            fields[1] += 1
        return os.stat_result(fields)

    # Mock only metadata. No links/FIFOs are created, and decoding must not start.
    with monkeypatch.context() as patch:
        patch.setattr(Path, "lstat", local_lstat)
        patch.setattr(os, "open", local_open)
        patch.setattr(os, "fstat", local_fstat)
        patch.setattr(json, "load", lambda *_a, **_kw: pytest.fail("decoded untrusted inode"))
        with pytest.raises(trust.TrustError) as refusal:
            trust.read_hwm(config_dir)
    assert refusal.value.code == "trust_hwm_corrupt"
    expected_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    assert flags_seen == ([] if fault in ("link", "fifo") else [expected_flags])
    assert path.read_bytes() == before


def test_refresh_refuses_legacy_after_concurrent_first_pin(config_dir, monkeypatch) -> None:
    def person_client(root, _base):
        trust.check_and_advance_hwm(root, generation=2)
        return object(), None

    monkeypatch.setattr(hub, "person_client", person_client)
    monkeypatch.setattr(
        hub, "eligible_orgs", lambda _: [hub.OrgRef(TENANT_V2, "Fixture", "member")]
    )
    monkeypatch.setattr(eligibility, "_owner", lambda _: pytest.fail("must not probe legacy"))
    assert eligibility.refresh(config_dir, boundary="explicit", force=True).state == "no_endpoint"
    assert eligibility.is_floor_pinned_gen2(config_dir)


@pytest.mark.skipif(os.name != "posix", reason="POSIX lock-file link semantics")
@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_grant_lock_refuses_links_to_signer_lock(config_dir: Path, link: str) -> None:
    with eligibility._signer_lifecycle_lock(config_dir):
        pass
    signer_lock = secrets_dir(config_dir) / eligibility._SIGNER_LIFECYCLE_LOCK_NAME
    directory = eligibility.vault_dir(config_dir)
    directory.mkdir(exist_ok=True)
    grant_lock = directory / eligibility._GRANT_LOCK_NAME
    if link == "symlink":
        grant_lock.symlink_to(signer_lock)
    else:
        os.link(signer_lock, grant_lock)

    # Do not hold the signer lock here: on regression, report a failed check
    # instead of blocking the test on a nested flock of the same inode.
    with pytest.raises(OSError), eligibility._grant_lock(config_dir):
        pytest.fail("grant lock accepted a signer lock alias")


@pytest.mark.parametrize(
    "layout,fault",
    [
        ("legacy", "none"),
        ("legacy", "hwm_lock"),
        ("legacy", "truncated_sidecar"),
        ("legacy", "grant_revision"),
        ("legacy", "grant_lock_readonly"),
        pytest.param(
            "legacy",
            "vault_dir_readonly",
            marks=pytest.mark.skipif(os.name != "posix", reason="POSIX directory permissions"),
        ),
        ("legacy", "signer_lock_unavailable"),
        ("embedded", "none"),
        ("embedded", "grant_lock_open"),
        ("embedded", "grant_revision"),
        ("embedded", "hwm_lock"),
        ("embedded", "conflict"),
        ("embedded", "unknown"),
        ("embedded", "truncated_hwm"),
        ("embedded", "stop_unlink"),
    ],
)
def test_disconnect_through_cli_preserves_trust_and_erases_signer(
    config_dir, embedded, capsys, monkeypatch, layout, fault
) -> None:
    from local_operator.cli import build_cli_parser

    path, enrollment = embedded
    sidecar = path.parent / eligibility.ENROLLMENT_NAME
    stop = path.parent / eligibility.LOCAL_STOP_NAME
    if layout == "legacy":
        data = json.loads(path.read_bytes())
        del data["enrollment"]
        path.write_bytes(json.dumps(dict(data, schema=1), indent=2).encode())
        eligibility.write_enrollment(config_dir, enrollment)
    keys.store_seed(EID_V2, SEED, config_dir)
    grant = eligibility.Grant(
        "fixture",
        "2999-01-01T00:00:00Z",
        TENANT_V2,
        EID_V2,
        enrollment.key_fingerprint,
        (VAULT_V2,),
        ae=3,
        tm_inc=1,
        generation=2,
    )
    eligibility.write_grant(config_dir, grant)
    _cache_native_status(config_dir, enrollment, monkeypatch)
    eligibility.set_local_stop(config_dir, True)
    stop_before = stop.read_bytes()
    cache_path = path.parent / eligibility.ELIGIBILITY_NAME
    cache_before = cache_path.read_bytes()
    revision = eligibility.grant_cache_revision(config_dir)
    before = trust.read_hwm(config_dir)
    revision_path = path.parent / eligibility._GRANT_REVISION_NAME
    grant_path = path.parent / eligibility.GRANT_NAME
    saved_grant = grant_path.read_bytes()
    saved_revision = revision_path.read_bytes()
    grant_lock = path.parent / eligibility._GRANT_LOCK_NAME
    signer_lock = secrets_dir(config_dir) / eligibility._SIGNER_LIFECYCLE_LOCK_NAME
    if fault in ("vault_dir_readonly", "signer_lock_unavailable"):
        # An upgrade from manual enrollment has a real signer but no lifecycle lock.
        assert keys.load_seed(EID_V2, config_dir) == SEED
        assert not signer_lock.exists()
        assert not (path.parent / signer_lock.name).exists()
    if fault == "signer_lock_unavailable":
        signer_lock.mkdir()
    elif fault == "grant_lock_readonly":
        grant_lock.chmod(0o400)
    elif fault == "grant_lock_open":
        real_open = os.open

        def fail_grant_lock_open(target, flags, *args, **kwargs):
            if Path(target) == grant_lock:
                raise OSError("synthetic grant lock open failure")
            return real_open(target, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", fail_grant_lock_open)
    elif fault == "grant_revision":
        revision_path.write_bytes(b'{"schema":1,"revision":')
    elif fault == "hwm_lock":
        trust._hwm_lock_path(config_dir).unlink(missing_ok=True)
        trust._hwm_lock_path(config_dir).mkdir()
    elif fault == "truncated_sidecar":
        sidecar.write_bytes(b'{"schema":1,')
    elif fault in ("conflict", "unknown", "truncated_hwm"):
        sidecar.write_bytes(b"unclassified enrollment record")
        if fault == "unknown":
            path.write_bytes(json.dumps(dict(json.loads(path.read_bytes()), schema=3)).encode())
        elif fault == "truncated_hwm":
            # A partial schema-1 header is not positive evidence of ownership.
            path.write_bytes(b'{"schema":1,')
    elif fault == "stop_unlink":
        unlink = Path.unlink

        def fail_stop_unlink(target, *args, **kwargs):
            if target == stop:
                raise PermissionError("synthetic stop-marker unlink failure")
            return unlink(target, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", fail_stop_unlink)
    saved = path.read_bytes()
    sidecar_before = sidecar.read_bytes() if sidecar.exists() else None

    before_revision_write = fault in (
        "grant_lock_readonly",
        "grant_lock_open",
        "vault_dir_readonly",
        "signer_lock_unavailable",
    )
    complete = (layout == "legacy" or fault == "none") and not (
        before_revision_write or fault == "grant_revision"
    )
    cleared = complete or fault == "stop_unlink"
    args = build_cli_parser().parse_args(["vault", "disconnect"])
    if fault == "vault_dir_readonly":
        # The access directory cannot create a lock or revision temp file, but
        # the encrypted signer's separate parent is still writable.
        assert os.access(signer_lock.parent, os.W_OK)
        path.parent.chmod(0o500)
    try:
        if fault == "vault_dir_readonly":
            assert not os.access(path.parent, os.W_OK)
        code = cli.main(args)
        if fault == "vault_dir_readonly":
            assert stat.S_IMODE(path.parent.stat().st_mode) == 0o500
    finally:
        if fault == "vault_dir_readonly":
            path.parent.chmod(0o700)
    assert code == (cli.EXIT_OK if complete else cli.EXIT_NOT_CONNECTED)
    signer_lock_failed = fault == "signer_lock_unavailable"
    signer_erased = keys.load_seed(EID_V2, config_dir) is None
    assert signer_erased == (not signer_lock_failed)
    if fault == "vault_dir_readonly":
        assert signer_lock.is_file()
        assert not (path.parent / signer_lock.name).exists()
    captured = capsys.readouterr()
    assert eligibility.is_floor_pinned_gen2(config_dir)
    if before_revision_write:
        assert revision_path.read_bytes() == saved_revision
        assert grant_path.read_bytes() == saved_grant
        assert cache_path.read_bytes() == cache_before
        assert trust.read_hwm(config_dir) == before
    elif fault == "grant_revision":
        # An unknown CAS must not stop signer erasure or be reinitialized to
        # complete cleanup. Retain the grant, stop and floors for that refusal.
        assert revision_path.read_bytes() == b'{"schema":1,"revision":'
        assert grant_path.read_bytes() == saved_grant
        assert trust.read_hwm(config_dir) == before
        with pytest.raises(OSError, match="Invalid grant cache revision"):
            eligibility.write_grant(config_dir, grant, expected_revision=revision)
    else:
        assert eligibility.grant_cache_revision(config_dir) == revision + 1
        assert not eligibility.write_grant(config_dir, grant, expected_revision=revision)
        assert not grant_path.exists()
    guidance = [
        "To revoke the access you gave, open Agent access in the console:",
        "https://console.radienthq.com/dashboard/vaults/agents",
    ]
    if complete:
        assert captured.out.splitlines() == [
            "Removed this machine's agent key. This agent can no longer read any vault.",
            *guidance,
        ]
        assert not captured.err
        assert not stop.exists()
    else:
        message = (
            "Could not confirm removal of this machine's Vault agent keys. "
            "Local Vault cleanup was not attempted."
            if signer_lock_failed
            else "Removed this machine's Vault agent key. Local Vault cleanup did not finish."
        )
        assert captured.err.splitlines() == [message, *guidance]
        assert not captured.out
        assert stop.read_bytes() == stop_before
    if cleared:
        assert eligibility.read_enrollment(config_dir, check_hwm=False) is None
        assert trust.read_hwm(config_dir) == before
        assert not sidecar.exists()
        if layout == "legacy":
            assert path.read_bytes() == saved
        else:
            assert json.loads(path.read_bytes()) == dict(json.loads(saved), enrollment=None)
    else:
        assert path.read_bytes() == saved
        if sidecar_before is not None:
            assert sidecar.read_bytes() == sidecar_before
        else:
            assert not sidecar.exists()
