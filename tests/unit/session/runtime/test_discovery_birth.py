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
