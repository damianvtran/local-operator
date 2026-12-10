"""Reader-first Vault state: fixtures, not any product writer, install schema 2."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.hub_org import eligibility as hub
from local_operator.vault_agent import cli, eligibility, keys, trust

from ._v21_harness import EID_V2, TENANT_V2, VAULT_V2
from .conftest import SEED

_OTHER_EID = "vep_" + "e" * 32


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
    real_read = Path.read_text
    replacement = dict(json.loads(path.read_bytes()), generation=3, enrollment=None)

    def read_then_replace(target: Path, *args: Any, **kwargs: Any) -> str:
        nonlocal reads
        text = real_read(target, *args, **kwargs)
        if target == path:
            reads += 1
            if reads == 1:
                # Model a concurrent commit after the read opened the old file.
                # Its generation would reject the old enrollment if mixed in.
                hub._atomic_write(path, replacement)
        return text

    monkeypatch.setattr(Path, "read_text", read_then_replace)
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
def test_in_flight_advance_and_forget_preserve_both_updates(
    config_dir, embedded, monkeypatch, forget_first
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
        eligibility.clear_enrollment(config_dir)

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


@pytest.mark.parametrize("conflict", [False, True])
def test_disconnect_through_cli_preserves_trust_and_erases_signer(
    config_dir, embedded, capsys, conflict
) -> None:
    from local_operator.cli import build_cli_parser

    path, enrollment = embedded
    keys.store_seed(EID_V2, SEED, config_dir)
    eligibility.write_grant(
        config_dir,
        eligibility.Grant(
            "fixture",
            "2999-01-01T00:00:00Z",
            TENANT_V2,
            EID_V2,
            enrollment.key_fingerprint,
            (VAULT_V2,),
            ae=3,
            tm_inc=1,
            generation=2,
        ),
    )
    eligibility.set_local_stop(config_dir, True)
    before = trust.read_hwm(config_dir)
    saved = path.read_bytes()
    sidecar = path.parent / eligibility.ENROLLMENT_NAME
    if conflict:
        sidecar.write_text("ambiguous", encoding="utf-8")

    args = build_cli_parser().parse_args(["vault", "disconnect"])
    assert cli.main(args) == (cli.EXIT_NOT_CONNECTED if conflict else cli.EXIT_OK)
    assert keys.load_seed(EID_V2, config_dir) is None
    captured = capsys.readouterr()
    assert eligibility.read_enrollment(config_dir, check_hwm=False) is None
    assert eligibility.is_floor_pinned_gen2(config_dir)
    if conflict:
        assert captured.err and path.read_bytes() == saved and sidecar.exists()
    else:
        assert captured.out and not captured.err
        assert trust.read_hwm(config_dir) == before
        assert not (path.parent / eligibility.GRANT_NAME).exists()
        assert not eligibility.is_locally_stopped(config_dir)
        assert json.loads(path.read_bytes())["enrollment"] is None
        assert not sidecar.exists()
