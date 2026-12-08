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
from typing import Any, cast

import pytest

from local_operator.asks import store
from local_operator.asks.queue import AskQueue
from tests.unit.asks.test_queue import BASE, FakeSession, _questions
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _queue(tmp_path)
    log = store.asks_log_path(queue.session_dir)
    queue.session_dir.mkdir(parents=True, exist_ok=True)
    log.write_bytes(json.dumps(_queued("a-old")).encode() + b"\n")
    before = log.read_bytes()
    real_write = os.write

    def refusing(fd: int, data: bytes) -> int:
        if os.path.samestat(os.fstat(fd), os.stat(log)):
            raise OSError(28, "ENOSPC")  # write(2) raising stores nothing
        return real_write(fd, data)

    monkeypatch.setattr(os, "write", refusing)
    outcome = queue.enqueue_idempotent(
        issuance_key="iss-1", fingerprint=FP, questions=[_question()]
    )
    assert outcome["ok"] is False and "unconfirmed" not in outcome
    assert "could not be written" in outcome["error"]
    assert log.read_bytes() == before


def test_keyed_enqueue_on_a_dead_writers_torn_tail_is_indeterminate_and_changes_nothing(
    tmp_path: Path,
) -> None:
    """R2-2 supersedes "could not be written" here: the fragment may BE this ask."""
    queue = _queue(tmp_path)
    log = store.asks_log_path(queue.session_dir)
    queue.session_dir.mkdir(parents=True, exist_ok=True)
    log.write_bytes(b'{"torn":')  # a dead writer's unterminated row
    before = log.read_bytes()
    outcome = queue.enqueue_idempotent(
        issuance_key="iss-1", fingerprint=FP, questions=[_question()]
    )
    assert outcome["ok"] is False and outcome["unconfirmed"] is True
    assert "details" not in outcome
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


# -- review round 1 on #4858 --------------------------------------------------
#
# R1-1 visible-but-unsynced rows must not be acknowledged; R1-2 "refused" and
# "unconfirmed" are different facts; R1-3 a definite refusal keeps the draft's
# earlier cells; R1-4 an interrupted entry must not leak the lock; R1-5 fd 0.


def _fail_sync_for(monkeypatch: pytest.MonkeyPatch, log: Path) -> list[int]:
    """Make ``fsync`` fail with EIO for the journal's inode ONLY; count the failures."""
    real_fsync = os.fsync
    failures: list[int] = []

    def selective(fd: int) -> None:
        if os.path.samestat(os.fstat(fd), os.stat(log)):
            failures.append(fd)
            raise OSError(5, "EIO")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", selective)
    return failures


def _rows(queue: AskQueue) -> list[dict[str, Any]]:
    return store.read_events(queue.session_dir)


def _keyed(queue: AskQueue) -> dict[str, Any]:
    return queue.enqueue_idempotent(issuance_key="iss-1", fingerprint=FP, questions=[_question()])


def test_r1_1_a_visible_row_whose_sync_failed_is_not_acknowledged_as_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _queue(tmp_path)
    log = store.asks_log_path(queue.session_dir)
    with monkeypatch.context() as patch:
        # the first writer's row lands whole and visible, but its sync fails
        queue.session_dir.mkdir(parents=True, exist_ok=True)
        log.touch()
        _fail_sync_for(patch, log)
        first = _keyed(queue)
        assert first["ok"] is False and first["unconfirmed"] is True
        retry = _keyed(queue)  # persistent EIO: still cannot be proven on disk
        assert retry["ok"] is False and retry["unconfirmed"] is True
        assert "details" not in retry  # no "existing" acknowledgement
    assert len(_rows(queue)) == 1  # never a duplicate row behind the visible one
    ok = _keyed(queue)  # the disk recovers: the SAME ask is now acknowledged
    assert ok["ok"] is True and ok["details"]["status"] == "existing"
    assert len(_rows(queue)) == 1


def test_r1_1_existing_is_not_acknowledged_when_the_lock_is_on_a_replaced_inode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _queue(tmp_path)
    assert _keyed(queue)["ok"]
    log = store.asks_log_path(queue.session_dir)
    twin = queue.session_dir / "twin"
    twin.write_bytes(log.read_bytes())  # same visible row, a DIFFERENT (unsynced) inode
    real_try_lock = store._try_lock

    def swap_then_lock(fd: int) -> bool:
        os.replace(twin, log)
        return real_try_lock(fd)

    monkeypatch.setattr(store, "_try_lock", swap_then_lock)
    swapped = _keyed(queue)
    assert swapped["ok"] is False and swapped["unconfirmed"] is True
    assert len(_rows(queue)) == 1


def _bridge_stub(tmp_path: Path) -> Any:
    import types

    from local_operator.session.session import Session

    stub = types.SimpleNamespace(_config_dir=tmp_path, session_id="s1")
    # The stub is a deliberate duck-typed double: it carries only the three
    # attributes the unbound bridge methods read, so building a real Session
    # (runtime, store, model wiring) stays out of a log-recovery test. The
    # cast is a type-level alias of the SAME object, narrowed to the two
    # unbound calls below - never a blanket ignore that would hide real drift
    # in those signatures.
    as_session = cast("Session", stub)
    stub._scope_fingerprint = Session._scope_fingerprint
    stub._bridge_ask_scan = lambda m, s, **kw: Session._bridge_ask_scan(as_session, m, s, **kw)
    stub.lookup = lambda m, s: Session._bridge_ask_lookup(as_session, m, s)
    return stub


def test_r1_1_bridge_recovery_finds_only_a_row_confirmed_on_the_locked_inode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.team_bridge.test_h5_queue_idem import MESSAGE_ID, SCOPE

    queue = _queue(tmp_path)
    assert _keyed(queue)["ok"]
    log = store.asks_log_path(queue.session_dir)
    stub = _bridge_stub(tmp_path)
    verdict, ask_id, _ = stub.lookup(MESSAGE_ID, SCOPE)
    assert verdict == "found" and ask_id

    with monkeypatch.context() as patch:  # sync failing: visible, never "found"
        failures = _fail_sync_for(patch, log)
        assert stub.lookup(MESSAGE_ID, SCOPE)[0] == "unavailable"
        assert failures

    twin = queue.session_dir / "twin"  # lock on the old inode, row on the new one
    twin.write_bytes(log.read_bytes())
    real_try_lock = store._try_lock

    def swap_then_lock(fd: int) -> bool:
        os.replace(twin, log)
        return real_try_lock(fd)

    with monkeypatch.context() as patch:
        patch.setattr(store, "_try_lock", swap_then_lock)
        assert stub.lookup(MESSAGE_ID, SCOPE)[0] == "unavailable"

    with monkeypatch.context() as patch:  # a contended lock cannot confirm either
        patch.setattr(store, "_try_lock", lambda fd: False)
        assert stub.lookup(MESSAGE_ID, SCOPE)[0] == "unavailable"
    assert stub.lookup(MESSAGE_ID, SCOPE)[0] == "found"
    assert len(_rows(queue)) == 1


def test_r1_2_the_writer_tells_a_zero_write_refusal_from_an_unconfirmed_append(
    session: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = _log(session)
    with monkeypatch.context() as patch:
        patch.setattr(store, "_try_lock", lambda fd: False)
        assert store.append_event_outcome(session, _queued("a-1")) == store.APPEND_REFUSED
    assert not log.exists() or log.read_bytes() == b""
    with monkeypatch.context() as patch:
        failures = _fail_sync_for(patch, log)
        assert store.append_event_outcome(session, _queued("a-1")) == store.APPEND_UNCONFIRMED
        assert failures
    # the whole row did land; it is neither reported lost nor appended again
    assert [e["ask_id"] for e in store.read_events(session)] == ["a-1"]
    assert store.append_event(session, _queued("a-1")) is True  # a caller's own, explicit retry
    with monkeypatch.context() as patch:
        _short_write(patch)
        assert store.append_event_outcome(session, _queued("a-2")) == store.APPEND_UNCONFIRMED


def test_r1_2_ordinary_enqueue_reports_uncertainty_not_a_lost_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _queue(tmp_path)
    queue.session_dir.mkdir(parents=True, exist_ok=True)
    log = store.asks_log_path(queue.session_dir)
    log.touch()
    with monkeypatch.context() as patch:
        _fail_sync_for(patch, log)
        outcome = queue.enqueue(_questions(1), None)
    assert outcome["ok"] is False and outcome["unconfirmed"] is True
    assert "could not be recorded" not in outcome["error"]
    assert "may have been recorded" in outcome["error"]
    assert len(_rows(queue)) == 1
    with monkeypatch.context() as patch:
        patch.setattr(store, "_try_lock", lambda fd: False)
        refused = queue.enqueue(_questions(1, text="Other?"), None)
    assert refused == {
        "ok": False,
        "error": "the ask could not be recorded on this session's ask log.",
    }


def test_r1_2_a_live_answer_whose_sync_failed_is_uncertain_and_never_reappended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _queue(tmp_path)
    ask_id = str(queue.enqueue(_questions(1), None)["details"]["ask_id"])
    log = store.asks_log_path(queue.session_dir)
    with monkeypatch.context() as patch:
        failures = _fail_sync_for(patch, log)
        outcome = queue.respond(ask_id, {"q0": ["yes"]}, by="terminal")
        assert len(failures) == 1
    assert outcome["ok"] is False and outcome["unconfirmed"] is True
    assert "retryable" not in outcome
    assert "could not be recorded" not in outcome["error"]
    kinds = [e["kind"] for e in _rows(queue)]
    assert kinds == [store.EVENT_QUEUED, store.EVENT_ANSWERED]
    again = queue.respond(ask_id, {"q0": ["no"]}, by="terminal")  # honest "already answered"
    assert again["ok"] is False
    assert [e["kind"] for e in _rows(queue)] == kinds  # no second append


def test_r1_2_a_zero_write_refusal_keeps_its_established_answer_sentence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _queue(tmp_path)
    ask_id = str(queue.enqueue(_questions(1), None)["details"]["ask_id"])
    before = store.asks_log_path(queue.session_dir).read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(store, "_try_lock", lambda fd: False)
        outcome = queue.respond(ask_id, {"q0": ["yes"]}, by="terminal")
    assert outcome["ok"] is False and outcome["error"] == "the answer could not be recorded."
    assert store.asks_log_path(queue.session_dir).read_bytes() == before


def test_r1_3_a_definite_refusal_on_the_last_cell_keeps_the_earlier_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _queue(tmp_path)
    ask_id = str(queue.enqueue(_questions(2), None)["details"]["ask_id"])
    first = queue.answer_one(ask_id, "q0", ["a"], by="mirror")
    assert first == {"ok": True, "settled": False, "waiting": ["q1"]}
    with monkeypatch.context() as patch:
        patch.setattr(store, "_try_lock", lambda fd: False)
        refused = queue.answer_one(ask_id, "q1", ["b"], by="mirror")
    assert refused["ok"] is False and "retryable" not in refused
    assert queue.draft_question_ids(ask_id) == ["q0"]  # q0 survives, q1 can retry
    settled = queue.answer_one(ask_id, "q1", ["b"], by="mirror")
    assert settled == {"ok": True, "settled": True, "waiting": []}
    answered = [e for e in _rows(queue) if e["kind"] == store.EVENT_ANSWERED]
    assert len(answered) == 1 and set(answered[0]["answers"]) == {"q0", "q1"}


def test_r1_3_an_unconfirmed_or_lost_settle_still_discards_the_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _queue(tmp_path)
    ask_id = str(queue.enqueue(_questions(2), None)["details"]["ask_id"])
    assert queue.answer_one(ask_id, "q0", ["a"], by="mirror")["ok"]
    log = store.asks_log_path(queue.session_dir)
    with monkeypatch.context() as patch:
        _fail_sync_for(patch, log)
        outcome = queue.answer_one(ask_id, "q1", ["b"], by="mirror")
    assert outcome["ok"] is False and outcome["unconfirmed"] is True
    assert queue.draft_question_ids(ask_id) == []  # the row may be there: no replay


def test_r1_4_an_interrupted_entry_closes_the_descriptor_and_frees_the_lock(
    session: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_try_lock = store._try_lock

    def lock_then_interrupt(fd: int) -> bool:
        assert real_try_lock(fd)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(store, "_try_lock", lock_then_interrupt)
        writer = store.AskLogWriter(session)
        with pytest.raises(KeyboardInterrupt):
            writer.__enter__()
        assert writer._fd is None and writer.acquired is False
    with store.AskLogWriter(session) as second:  # nothing is left holding the flock
        assert second.acquired is True
        assert second.append(_queued("a-1")) is True


def test_r1_4_exit_closes_even_when_the_unlock_is_interrupted(
    session: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(fd: int) -> None:
        raise KeyboardInterrupt

    writer = store.AskLogWriter(session)
    writer.__enter__()
    with monkeypatch.context() as patch:
        patch.setattr(store, "_unlock", interrupted)
        with pytest.raises(KeyboardInterrupt):
            writer.__exit__(None, None, None)
    assert writer._fd is None
    with store.AskLogWriter(session) as second:
        assert second.acquired is True


def test_r1_5_descriptor_zero_is_a_valid_log_descriptor(session: Path) -> None:
    import subprocess
    import sys

    code = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "from local_operator.asks import store\n"
        "os.close(0)\n"
        "with store.AskLogWriter(Path(sys.argv[1])) as log:\n"
        "    assert log._fd == 0, log._fd\n"
        "    assert log.acquired\n"
        "    ok = log.append({'v': 1, 'kind': 'queued', 'ask_id': 'a-fd0', 'at': 1})\n"
        "print('APPENDED' if ok else 'REFUSED')\n"
    )
    root = Path(__file__).resolve().parents[3]
    env = {**os.environ, "PYTHONPATH": str(root)}
    done = subprocess.run(
        [sys.executable, "-c", code, str(session)],
        capture_output=True,
        text=True,
        env=env,
        cwd=root,
        stdin=subprocess.DEVNULL,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "APPENDED"
    assert [e["ask_id"] for e in store.read_events(session)] == ["a-fd0"]


# -- review round 2 on #4858 --------------------------------------------------
#
# R2-1 / R2-2: a clean ``fsync`` of the locked descriptor used to acknowledge a
# row that descriptor never supplied (the read went through the PATHNAME and the
# queue's stat cache) or a row the writer itself had rejected as unframed (the
# tolerant reader still parses a row missing only its LF). The confirmation is
# now one object: the rows are read from the held descriptor, must all be
# LF-framed, and that same inode at that same size is what gets synced.


def _swap_in_during_path_reads(monkeypatch: pytest.MonkeyPatch, log: Path, twin: Path) -> list[int]:
    """Install ``twin`` at the log's path for the duration of every PATHNAME read.

    The locked inode is put back before the read returns, so a later ``fsync``
    and inode check on the locked descriptor both pass — the window the review
    used. Counts the reads it served.
    """
    real_read = store.read_events
    aside = log.with_name("aside")
    served: list[int] = []

    def swapped(session_directory: Any, **kwargs: Any) -> list[dict[str, Any]]:
        os.rename(log, aside)
        os.rename(twin, log)
        try:
            served.append(1)
            return real_read(session_directory, **kwargs)
        finally:
            os.rename(log, twin)
            os.rename(aside, log)

    monkeypatch.setattr(store, "read_events", swapped)
    return served


def _twin_with_the_keyed_row(tmp_path: Path, queue: AskQueue) -> Path:
    """A second inode holding the only keyed row, minted by the real queue elsewhere."""
    other = _queue(tmp_path / "elsewhere")
    assert _keyed(other)["ok"]
    twin = queue.session_dir / "twin"
    queue.session_dir.mkdir(parents=True, exist_ok=True)
    twin.write_bytes(store.asks_log_path(other.session_dir).read_bytes())
    return twin


def test_r2_1_keyed_enqueue_never_acknowledges_a_row_the_locked_inode_does_not_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _queue(tmp_path)
    twin = _twin_with_the_keyed_row(tmp_path, queue)
    log = store.asks_log_path(queue.session_dir)
    log.touch()  # inode A: current, empty, the one the lock is taken on
    with monkeypatch.context() as patch:
        served = _swap_in_during_path_reads(patch, log, twin)
        result = _keyed(queue)
    on_disk = store.read_events(queue.session_dir)
    # Whatever the answer, it must describe inode A: an acknowledgement needs
    # the row to be there, framed. (Before the fix: ``existing`` over zero rows.)
    if result.get("ok"):
        assert [row["ask_id"] for row in on_disk] == [result["details"]["ask_id"]]
        assert result["details"]["status"] == "queued"
        assert log.read_bytes().endswith(b"\n")
    else:
        assert on_disk == []
    assert served or result.get("ok")  # the race fixture was live for any pathname read


def test_r2_1_bridge_recovery_never_finds_a_row_the_locked_inode_does_not_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.team_bridge.test_h5_queue_idem import MESSAGE_ID, SCOPE

    queue = _queue(tmp_path)
    twin = _twin_with_the_keyed_row(tmp_path, queue)
    log = store.asks_log_path(queue.session_dir)
    log.touch()
    stub = _bridge_stub(tmp_path)
    with monkeypatch.context() as patch:
        served = _swap_in_during_path_reads(patch, log, twin)
        verdict = stub.lookup(MESSAGE_ID, SCOPE)
    assert served  # the unlocked first scan did see the twin's row
    assert verdict == ("unavailable", "", "ask_log_unconfirmed")
    assert log.read_bytes() == b""  # a lookup never writes
    assert stub.lookup(MESSAGE_ID, SCOPE)[0] == "absent"


def _drop_the_newline_once(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    """A REAL short write: every byte of the row but its LF reaches the file."""
    real_write = os.write
    seen: list[tuple[int, int]] = []

    def short(fd: int, data: bytes) -> int:
        if not seen:
            seen.append((real_write(fd, data[:-1]), len(data)))
            return seen[0][0]
        return real_write(fd, data)

    monkeypatch.setattr(os, "write", short)
    return seen


def test_r2_2_a_row_missing_only_its_newline_is_never_promoted_to_an_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.team_bridge.test_h5_queue_idem import MESSAGE_ID, SCOPE

    queue = _queue(tmp_path)
    log = store.asks_log_path(queue.session_dir)
    with monkeypatch.context() as patch:
        seen = _drop_the_newline_once(patch)
        first = _keyed(queue)
    assert seen and seen[0][0] == seen[0][1] - 1
    assert first["ok"] is False and first["unconfirmed"] is True
    torn = log.read_bytes()
    assert torn and not torn.endswith(b"\n")
    assert len(store.read_events(queue.session_dir)) == 1  # the tolerant view DOES parse it

    retry = _keyed(queue)  # same key: not "existing", not a second mint
    assert retry["ok"] is False and retry["unconfirmed"] is True
    assert "details" not in retry
    stub = _bridge_stub(tmp_path)
    assert stub.lookup(MESSAGE_ID, SCOPE) == ("unavailable", "", "ask_log_unconfirmed")
    assert log.read_bytes() == torn  # the tail is left exactly as it was found


def test_r2_2_an_unparseable_torn_tail_is_indeterminate_not_absent(tmp_path: Path) -> None:
    """The keyed row may be the fragment: an unframed tail never permits a mint."""
    queue = _queue(tmp_path)
    queue.session_dir.mkdir(parents=True, exist_ok=True)
    log = store.asks_log_path(queue.session_dir)
    torn = json.dumps(_queued("a-old")).encode() + b'\n{"v":1,"kind":"queued","ask_'
    log.write_bytes(torn)
    result = _keyed(queue)
    assert result["ok"] is False and result["unconfirmed"] is True
    assert log.read_bytes() == torn


def test_r2_the_locked_read_is_the_descriptors_and_only_it_can_be_confirmed(
    session: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert store.append_event(session, _queued("a-1"))
    log = _log(session)
    with store.AskLogWriter(session) as writer:
        assert writer.confirm_current() is False  # no descriptor read to vouch for
        assert [e["ask_id"] for e in writer.read_events() or []] == ["a-1"]
        assert writer.confirm_current() is True
        assert writer.append(_queued("a-2"))  # the snapshot is spent by a write
        assert writer.confirm_current() is False
        assert [e["ask_id"] for e in writer.read_events() or []] == ["a-1", "a-2"]

        # a previous-build writer appends unlocked AFTER the read: the snapshot
        # no longer describes the log, so nothing is confirmed or appended on it
        before_foreign = log.read_bytes()
        foreign = os.open(log, store.append_flags())
        try:
            os.write(foreign, json.dumps(_queued("a-legacy")).encode() + b"\n")
        finally:
            os.close(foreign)
        assert writer.confirm_current() is False
        assert writer.append_outcome(_queued("a-3")) == store.APPEND_REFUSED
        assert log.read_bytes().startswith(before_foreign)
        assert [e["ask_id"] for e in writer.read_events() or []] == ["a-1", "a-2", "a-legacy"]

        # replaced between the read and the sync: the synced inode is not current
        real_fsync = os.fsync
        twin = session / "twin"
        twin.write_bytes(log.read_bytes())

        def swap_then_sync(fd: int) -> None:
            os.replace(twin, log)
            real_fsync(fd)

        monkeypatch.setattr(os, "fsync", swap_then_sync)
        assert writer.confirm_current() is False
        assert writer.read_events() is None  # the path now names another inode
    assert [e["ask_id"] for e in store.read_events(session)] == ["a-1", "a-2", "a-legacy"]


def test_r2_the_locked_read_refuses_an_unterminated_tail_and_an_unheld_lock(
    session: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    whole = json.dumps(_queued("a-1")).encode() + b"\n"
    torn = whole + json.dumps(_queued("a-2")).encode()  # parseable, but no LF
    _log(session).write_bytes(torn)
    assert len(store.read_events(session)) == 2  # the tolerant path view
    with store.AskLogWriter(session) as writer:
        assert writer.read_events() is None
        assert writer.confirm_current() is False
    assert _log(session).read_bytes() == torn
    _log(session).write_bytes(whole)
    monkeypatch.setattr(store, "_try_lock", lambda fd: False)
    with store.AskLogWriter(session) as writer:
        assert not writer.acquired
        assert writer.read_events() is None and writer.confirm_current() is False
