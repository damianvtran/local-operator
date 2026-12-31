"""A discovery record can outlive both its writer and the next owner's lease."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from local_operator import procstate, session_lease
from local_operator.session.runtime import registry
from local_operator.session.runtime.types import HEARTBEAT_TIMEOUT_S, SessionRecord


def _record() -> SessionRecord:
    return SessionRecord(
        pid=os.getpid(),
        kind="exec",
        session_id="fixture",
        conversation_name="test",
        cwd="/tmp",
        model_label="test",
        control_port=0,
        control_key="test",
    )


@pytest.fixture(autouse=True)
def fresh_identity():
    registry._publisher_birth.cache_clear()
    yield
    registry._publisher_birth.cache_clear()


def test_publisher_identity_survives_successor_lease_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the real PID occupied and substitute only the old publisher's token."""
    scheme, token = procstate.birth_scheme(), procstate.self_birth_token()
    if not scheme or not token:
        pytest.skip("no process birth identity")
    earlier = (
        procstate._lstart_token(int(time.time()) - 3600)
        if scheme == procstate.BIRTH_SCHEME_PS_LSTART
        else str(int(token) + 1)
    )
    assert earlier != token
    record = _record()
    directory = tmp_path / "sessions" / record.session_id
    directory.mkdir(parents=True)
    publisher = registry.RecordPublisher(record, tmp_path, background=True, defer_publish=True)
    try:
        with monkeypatch.context() as m:
            m.setattr(procstate, "self_birth_token", lambda: earlier)
            publisher.publish()
            publisher.heartbeat()
            publisher.settled().result(timeout=5)
        path = publisher.path
        data = json.loads(path.read_bytes())
        data["heartbeat_at"] = time.time() - HEARTBEAT_TIMEOUT_S - 10
        original = json.dumps(data)
        path.write_text(original)
        # The real successor's lease contradicts this publication. Its
        # release must leave enough proof in the old discovery file.
        lease = session_lease.acquire_session_lease(directory)
        assert registry.scan(tmp_path, for_display=True)[0][1] == "wedged"
        lease.release()
        assert not (directory / session_lease.LEASE_NAME).exists()
        for sweep in (False, True, True):
            [(parsed, state)] = registry.scan(tmp_path, reap=sweep, for_display=True)
            assert state == "stale"
            assert path.read_text() == original
            assert "_publisher_birth" not in parsed.to_json()
            assert "_publisher_birth" not in vars(parsed)
            assert "_publisher_birth" not in asdict(parsed)
            assert "_publisher_birth" not in repr(parsed)
        # No new eligibility for automated rescue or a cheap reader.
        assert registry.scan(tmp_path, reap=False, strict=True)[0][1] == "wedged"
        cheap = registry.scan(tmp_path, check_zombie=False, for_display=True)
        assert cheap[0][1] == "wedged"
    finally:
        publisher.close()


@pytest.mark.parametrize(
    "changes",
    [
        {"pid": True},
        {"pid": 999_999},
        {"birth_scheme": "unknown"},
        {"birth_token": []},
        {"birth_token": {}},
        {"birth_token": True},
        {"birth_token": 100},
        {"birth_token": "00100"},
        {"birth_token": None},
        {"birth_token": "200"},  # a genuine quiet owner
    ],
)
def test_ambiguous_or_matching_publication_is_still_wedged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changes: dict[str, object]
) -> None:
    record = _record()
    scheme = procstate.BIRTH_SCHEME_PROC_STARTTIME
    monkeypatch.setattr(procstate, "birth_scheme", lambda: scheme)
    data = record.to_json()
    data["_publisher_birth"] = dict(
        {"pid": record.pid, "birth_scheme": scheme, "birth_token": "100"}, **changes
    )
    parsed = SessionRecord.from_json(data)
    monkeypatch.setattr(
        session_lease,
        "_read_claim",
        lambda *a, **kw: pytest.fail("no lease I/O without a proven publisher mismatch"),
    )
    verdict = registry.classify(
        parsed,
        session_root=tmp_path,
        sample=procstate.ProcessSample(False, "200"),
        now=record.heartbeat_at + 90,
        for_display=True,
    )
    assert verdict.state == "wedged" and verdict.pid_alive


@pytest.mark.parametrize("case", ["torn", "unreadable", "other-pid", "conflict", "same"])
def test_existing_lease_must_corroborate_a_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    record = _record()
    scheme = procstate.BIRTH_SCHEME_PROC_STARTTIME
    monkeypatch.setattr(procstate, "birth_scheme", lambda: scheme)
    monkeypatch.setattr(procstate, "self_birth_token", lambda: "100")
    parsed = SessionRecord.from_json(json.loads(registry.publish(record, tmp_path).read_bytes()))
    path = tmp_path / "sessions" / record.session_id / session_lease.LEASE_NAME
    path.parent.mkdir(parents=True)
    if case == "unreadable":
        path.mkdir()
    elif case == "torn":
        path.write_text("{")
    else:
        path.write_text(
            json.dumps(
                dict(
                    generation="fixture",
                    pid=record.pid + int(case == "other-pid"),
                    birth_scheme=scheme,
                    birth_token="300" if case == "conflict" else "100",
                )
            )
        )
    verdict = registry.classify(
        parsed,
        session_root=tmp_path,
        sample=procstate.ProcessSample(False, "200"),
        now=record.heartbeat_at + 90,
        for_display=True,
    )
    assert verdict.state == ("stale" if case == "same" else "wedged")
    assert verdict.pid_alive


def test_publish_caches_by_writer_pid_and_never_samples_for_another_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid = os.getpid()
    samples = iter(("100", "200", None))
    monkeypatch.setattr(procstate, "birth_scheme", lambda: procstate.BIRTH_SCHEME_PROC_STARTTIME)
    monkeypatch.setattr(procstate, "self_birth_token", lambda: next(samples))

    def write() -> dict[str, Any]:
        return json.loads(registry.publish(_record(), tmp_path).read_bytes())

    assert write()["_publisher_birth"]["birth_token"] == "100"
    assert write()["_publisher_birth"]["birth_token"] == "100"
    parent = _record()
    # A fork inherits both Python caches and ordinary record objects.
    monkeypatch.setattr(os, "getpid", lambda: pid + 1)
    assert "_publisher_birth" not in json.loads(registry.publish(parent, tmp_path).read_bytes())
    assert "_publisher_birth" not in json.loads(
        registry.publish(_record(), tmp_path, "run/host").read_bytes()
    )
    assert write()["_publisher_birth"]["birth_token"] == "200"
    monkeypatch.setattr(os, "getpid", lambda: pid + 2)
    assert "_publisher_birth" not in write()
    assert "_publisher_birth" not in write()


def test_unsupported_publisher_keeps_the_legacy_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(procstate, "birth_scheme", lambda: None)
    monkeypatch.setattr(procstate, "self_birth_token", lambda: pytest.fail("unsupported probe"))
    record = _record()
    path = registry.publish(record, tmp_path)
    assert json.loads(path.read_bytes()) == record.to_json()


def test_display_records_prefer_heartbeat_over_file_order() -> None:
    """The older file can sort after its successor once the PID space wraps."""
    from dataclasses import replace

    idle = replace(_record(), pid=12, busy=False)
    old = replace(idle, pid=9, busy=True, heartbeat_at=idle.heartbeat_at - 3600)
    lone = replace(old, session_id="other", pid=17)
    for state in ("stale", "wedged", "live"):
        rows = [(idle, "live"), (old, state)]
        for order in (rows, rows[::-1]):
            assert registry.display_records(order) == [(idle, "live")]
            assert len(order) == 2  # The per-process diagnostics keep both rows.
    assert registry.display_records([(lone, "stale"), (idle, "live")]) == [
        (lone, "stale"),
        (idle, "live"),
    ]
    assert registry.display_records([(idle, "stale"), (old, "wedged")]) == [(old, "wedged")]
    newer = replace(idle, pid=30, started_at=idle.started_at + 1)
    tie = replace(newer, pid=40)
    assert registry.display_records([(tie, "live"), (newer, "live"), (idle, "live")]) == [
        (tie, "live")
    ]


def test_heartbeat_skew_policy_is_bounded_and_only_for_display(tmp_path: Path) -> None:
    from local_operator.session.runtime.types import HEARTBEAT_INTERVAL_S

    record = _record()
    now = time.time()
    record.heartbeat_at = now + HEARTBEAT_INTERVAL_S
    assert registry.classify(record, now=now, for_display=True).state == "live"
    record.heartbeat_at += 1
    assert (
        registry.classify(record, now=now, for_display=True, check_zombie=False).state == "wedged"
    )
    assert registry.classify(record, now=now).state == "live"
    # An unusable timestamp must not beat a quiet owner even if a cached
    # scan originally considered it live. It must still beat a stale PID.
    record.heartbeat_at = now + 3600
    quiet = _record()
    quiet.pid += 1
    quiet.heartbeat_at = now - 90
    rows = [(record, "live"), (quiet, "wedged")]
    for order in (rows, rows[::-1]):
        assert registry.display_records(order) == [(quiet, "wedged")]
    assert registry.display_records([(quiet, "stale"), (record, "wedged")]) == [(record, "wedged")]

    registry.ensure_run_dir(tmp_path)
    path = registry.record_path(record.pid, tmp_path)
    payload = record.to_json()
    del payload["heartbeat_at"]
    path.write_text(json.dumps(payload))
    assert registry.scan(tmp_path, for_display=True)[0][1] == "wedged"
    assert registry.scan(tmp_path)[0][1] == "live"
    assert path.exists()


def _legacy_record(root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[SessionRecord, Path]:
    """One old busy publication, before either form of process identity survived."""
    from dataclasses import replace

    beat = time.time() - 300
    record = replace(_record(), busy=True, started_at=beat - 600, heartbeat_at=beat)
    registry.ensure_run_dir(root)
    path = registry.record_path(record.pid, root)
    path.write_text(json.dumps(record.to_json()))
    os.utime(path, (beat + 3, beat + 3))
    monkeypatch.setattr(procstate, "birth_scheme", lambda: procstate.BIRTH_SCHEME_PS_LSTART)
    return record, path


@pytest.mark.parametrize("successor", [False, True])
def test_display_only_ignores_a_later_foreign_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, successor: bool
) -> None:
    record, path = _legacy_record(tmp_path, monkeypatch)
    uid = path.stat().st_uid + 1
    start = int(record.heartbeat_at + 96)
    if successor:
        lease = tmp_path / "sessions" / record.session_id / session_lease.LEASE_NAME
        lease.parent.mkdir(parents=True)
        lease.write_text(
            json.dumps(
                dict(
                    generation="new",
                    pid=record.pid + 1,
                    birth_scheme=procstate.BIRTH_SCHEME_PS_LSTART,
                    birth_token=procstate._lstart_token(start + 100),
                )
            )
        )
    sample = procstate.ProcessSample(
        False,
        procstate._lstart_token(start),
        started_us=start * 1_000_000,
        real_uid=uid,
        effective_uid=uid,
    )
    calls = []

    def sample_pids(pids: list[int]) -> dict[int, procstate.ProcessSample]:
        calls.append(pids)
        return {record.pid: sample}

    monkeypatch.setattr(registry, "process_samples", sample_pids)
    original = path.read_bytes()
    assert registry.scan(tmp_path, for_display=True)[0][1] == "stale"
    assert calls == [[record.pid]]
    assert registry.scan(tmp_path, for_display=True, check_zombie=False)[0][1] == "wedged"
    assert calls == [[record.pid]]
    assert registry.scan(tmp_path)[0][1] == "wedged"
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "condition",
    [
        "same-account",
        "setuid",
        "no-uid",
        "missing-start",
        "clock-skew",
        "fresh-file",
        "missing-file",
        "future-start",
        "torn-lease",
        "matching-lease",
        "invalid-start",
    ],
)
def test_display_needs_independent_matching_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, condition: str
) -> None:
    record, path = _legacy_record(tmp_path, monkeypatch)
    owner = path.stat().st_uid
    other = owner + 1
    start = int(record.heartbeat_at + 96)
    if condition == "fresh-file":
        path.touch()
    elif condition == "missing-file":
        path.unlink()
    elif condition == "future-start":
        start = int(time.time()) + 5
    elif condition == "clock-skew":
        start = int(record.heartbeat_at + 10)
    elif condition == "invalid-start":
        record.started_at = float("nan")
    elif condition in ("torn-lease", "matching-lease"):
        lease = tmp_path / "sessions" / record.session_id / session_lease.LEASE_NAME
        lease.parent.mkdir(parents=True)
        lease.write_text(
            "{"
            if condition == "torn-lease"
            else json.dumps(
                dict(
                    generation="fixture",
                    pid=record.pid,
                    birth_scheme=procstate.BIRTH_SCHEME_PS_LSTART,
                    birth_token=procstate._lstart_token(start),
                )
            )
        )
    sample = procstate.ProcessSample(
        False,
        procstate._lstart_token(start),
        started_us=None if condition == "missing-start" else start * 1_000_000,
        real_uid=(
            None
            if condition == "no-uid"
            else owner if condition in ("same-account", "setuid") else other
        ),
        effective_uid=owner if condition == "same-account" else other,
    )
    verdict = registry.classify(record, sample=sample, session_root=tmp_path, for_display=True)
    assert verdict.state == "wedged" and verdict.pid_alive
