"""The ask log's checked, locked append (``store.AskLogWriter``).

Review 7446951850 on #4847 found that the old writers proceeded UNLOCKED after
the bounded retry and trusted one ``O_APPEND`` write to stay whole. A short write
(or a writer that died mid-row) left an unterminated tail, the next row was glued
onto it, and BOTH became unreadable — an acknowledged row lost. These tests pin
the replacement contract on the real files: no unlocked success, no unreadable
accepted row, no byte of an unproven tail ever rewritten.

The contention tests use a separate PROCESS holding the real lock primitive (the
POSIX log flock, or the Windows sidecar byte lock) so they are the same fixture on
either platform; the Windows lane has not been run for this change (see PR body).
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from typing import Any

import pytest

from local_operator.asks import store
from local_operator.asks.queue import AskQueue
from tests.unit.asks.test_queue import BASE, FakeSession
from tests.unit.asks.test_store import _queued
from tests.unit.team_bridge.test_h5_queue_idem import FP, _question


def _hold_lock(session_dir: str, ready: Any, release: Any) -> None:
    from local_operator.asks import store as _store

    with _store.AskLogWriter(Path(session_dir)) as writer:
        assert writer.acquired
        ready.set()
        release.wait(timeout=60)


@pytest.fixture
def session(tmp_path: Path) -> Path:
    directory = store.session_dir(tmp_path, "s1")
    directory.mkdir(parents=True)
    return directory


def _log(session: Path) -> Path:
    return store.asks_log_path(session)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_contended_log_refuses_and_changes_no_bytes(session: Path) -> None:
    """Two processes: while another process holds the lock, NO row is written."""
    assert store.append_event(session, _queued("a-old"))
    before = _digest(_log(session))
    ctx = multiprocessing.get_context("spawn")
    ready, release = ctx.Event(), ctx.Event()
    holder = ctx.Process(target=_hold_lock, args=(str(session), ready, release))
    holder.start()
    try:
        assert ready.wait(timeout=60)
        assert store.append_event(session, _queued("a-new")) is False
        with store.AskLogWriter(session) as writer:
            assert writer.acquired is False
            assert writer.append(_queued("a-new")) is False
        assert _digest(_log(session)) == before
    finally:
        release.set()
        holder.join(timeout=60)
    assert holder.exitcode == 0
    assert store.append_event(session, _queued("a-new")) is True
    assert [e["ask_id"] for e in store.read_events(session)] == ["a-old", "a-new"]


def _short_write(monkeypatch: pytest.MonkeyPatch, keep: int = 10) -> None:
    real_write = os.write

    def short(fd: int, data: bytes) -> int:
        return real_write(fd, data[:keep])

    monkeypatch.setattr(os, "write", short)


def test_a_short_write_is_not_success_and_never_poisons_a_later_row(
    session: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Short write THEN another true writer: nothing accepted is unreadable."""
    assert store.append_event(session, _queued("a-old"))
    old_bytes = _log(session).read_bytes()
    with monkeypatch.context() as patch:
        _short_write(patch)
        assert store.append_event(session, _queued("a-torn")) is False
    torn_tail = _log(session).read_bytes()
    assert torn_tail.startswith(old_bytes) and len(torn_tail) == len(old_bytes) + 10
    # The next true writer refuses behind the torn tail rather than gluing a row
    # onto it, and does not truncate or repair it.
    assert store.append_event(session, _queued("a-after")) is False
    assert _log(session).read_bytes() == torn_tail
    assert [e["ask_id"] for e in store.read_events(session)] == ["a-old"]


def test_a_whole_row_then_a_short_write_keeps_the_whole_row_readable(
    session: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other order: a true writer lands first, the short write comes after."""
    assert store.append_event(session, _queued("a-first"))
    assert store.append_event(session, _queued("a-second"))
    with monkeypatch.context() as patch:
        _short_write(patch)
        assert store.append_event(session, _queued("a-torn")) is False
    assert [e["ask_id"] for e in store.read_events(session)] == ["a-first", "a-second"]


def test_a_dead_writers_torn_tail_is_refused_and_left_alone(session: Path) -> None:
    assert store.append_event(session, _queued("a-old"))
    with open(_log(session), "ab") as handle:
        handle.write(b'{"v":1,"kind":"queued","ask_id":"a-dead')  # no newline: SIGKILL mid-row
    before = _log(session).read_bytes()
    assert store.append_event(session, _queued("a-new")) is False
    assert _log(session).read_bytes() == before
    assert [e["ask_id"] for e in store.read_events(session)] == ["a-old"]


def test_an_empty_log_and_a_terminated_log_both_accept(session: Path) -> None:
    _log(session).touch()
    assert store.append_event(session, _queued("a-1")) is True
    assert store.append_event(session, _queued("a-2")) is True
    raw = _log(session).read_bytes()
    assert raw.endswith(b"\n") and raw.count(b"\n") == 2
    assert [e["ask_id"] for e in store.read_events(session)] == ["a-1", "a-2"]


def test_a_sync_failure_is_not_success(session: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(fd: int) -> None:
        raise OSError(5, "fsync failed")

    monkeypatch.setattr(os, "fsync", broken)
    assert store.append_event(session, _queued("a-1")) is False


def test_a_log_replaced_before_the_lock_is_refused(
    session: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A same-size replacement at the path: the lock is on the OLD inode."""
    assert store.append_event(session, _queued("a-old"))
    original = _log(session).read_bytes()
    replacement = session / "other"
    replacement.write_bytes(b"x" * len(original))
    real_try_lock = store._try_lock

    def swap_then_lock(fd: int) -> bool:
        os.replace(replacement, _log(session))
        return real_try_lock(fd)

    monkeypatch.setattr(store, "_try_lock", swap_then_lock)
    assert store.append_event(session, _queued("a-new")) is False
    assert _log(session).read_bytes() == b"x" * len(original)


def test_a_log_replaced_during_the_append_is_not_success(
    session: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert store.append_event(session, _queued("a-old"))
    replacement = session / "other"
    real_fsync = os.fsync

    def swap_then_sync(fd: int) -> None:
        replacement.write_bytes(b"y")
        os.replace(replacement, _log(session))
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", swap_then_sync)
    assert store.append_event(session, _queued("a-new")) is False


def test_one_writer_holds_one_lock_across_decision_and_append(session: Path) -> None:
    """``append`` never re-acquires: a second append in the same section works."""
    with store.AskLogWriter(session) as writer:
        assert writer.acquired
        assert writer.append(_queued("a-1")) and writer.append(_queued("a-2"))
    assert [e["ask_id"] for e in store.read_events(session)] == ["a-1", "a-2"]


# -- the two raw writers that used to bypass append_event ---------------------


def _queue(tmp_path: Path) -> AskQueue:
    return AskQueue(FakeSession(), config_dir=tmp_path, session_id="s1", clock=lambda: BASE)


def test_keyed_enqueue_refuses_on_a_failed_append_and_not_as_a_semantic_outcome(
    tmp_path: Path,
) -> None:
    queue = _queue(tmp_path)
    log = store.asks_log_path(queue.session_dir)
    queue.session_dir.mkdir(parents=True, exist_ok=True)
    log.write_bytes(b'{"torn":')  # a dead writer's unterminated row
    before = log.read_bytes()
    outcome = queue.enqueue_idempotent(
        issuance_key="iss-1", fingerprint=FP, questions=[_question()]
    )
    assert outcome["ok"] is False
    assert "could not be written" in outcome["error"]
    assert log.read_bytes() == before


def test_keyed_enqueue_still_mints_once_and_dedupes_through_the_checked_path(
    tmp_path: Path,
) -> None:
    queue = _queue(tmp_path)
    first = queue.enqueue_idempotent(issuance_key="iss-1", fingerprint=FP, questions=[_question()])
    second = queue.enqueue_idempotent(issuance_key="iss-1", fingerprint=FP, questions=[_question()])
    assert first["ok"] and second["ok"] and second["details"]["status"] == "existing"
    raw = store.asks_log_path(queue.session_dir).read_bytes()
    assert raw.endswith(b"\n") and raw.count(b"\n") == 1
    assert json.loads(raw)["ask_id"] == first["details"]["ask_id"]


def test_add_context_on_a_torn_log_answers_false_and_changes_nothing(tmp_path: Path) -> None:
    queue = _queue(tmp_path)
    ask_id = str(
        queue.enqueue_idempotent(issuance_key="iss-1", fingerprint=FP, questions=[_question()])[
            "details"
        ]["ask_id"]
    )
    log = store.asks_log_path(queue.session_dir)
    assert queue.add_context(ask_id, title="t", body="b", source="notify") is True
    with open(log, "ab") as handle:
        handle.write(b'{"torn":')
    before = log.read_bytes()
    assert queue.add_context(ask_id, title="t2", body="b2", source="notify") is False
    assert log.read_bytes() == before


def test_add_context_short_write_is_false_not_a_lost_or_garbled_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _queue(tmp_path)
    ask_id = str(
        queue.enqueue_idempotent(issuance_key="iss-1", fingerprint=FP, questions=[_question()])[
            "details"
        ]["ask_id"]
    )
    with monkeypatch.context() as patch:
        _short_write(patch, keep=7)
        assert queue.add_context(ask_id, title="t", body="b", source="notify") is False
    assert [e["kind"] for e in store.read_events(queue.session_dir)] == [store.EVENT_QUEUED]
