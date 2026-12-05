"""Saved-first answers: admission, the single winner, the hint and the owner's pickup.

The contract is ``docs/design/ask-answer-hold.md`` §1–§2. This file is the CORE
half (no HTTP): what lands on disk before an acknowledgement, who wins when two
writers disagree, what survives a crash between the three writes, and how an
owner that was never asked still delivers exactly one response row. The route
half is ``tests/unit/server/test_ask_answer_hold.py``.

Every id is synthetic and every path is under ``tmp_path``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from local_operator.asks import admission, delivery, policy, render, store
from local_operator.asks.dismiss import dismiss_cold
from local_operator.asks.orphans import withdraw_open_asks
from local_operator.asks.queue import AskQueue
from local_operator.session import cleanup
from tests.unit.asks.test_queue import BASE, FakeSession, _questions

SID = "s1"
SUBMISSION = "0b9f6d2e-5a41-4c1e-9d0a-3f6f2b7c8e10"
OTHER_SUBMISSION = "7c1d0e55-93aa-4f0b-8b6e-1a2b3c4d5e6f"


def _queue(root: Path, session: FakeSession, now: int = BASE) -> AskQueue:
    return AskQueue(session, config_dir=root, session_id=SID, clock=lambda: now)


def _ask(root: Path, *, now: int = BASE, timeout_s: int | None = None, **kwargs: Any) -> str:
    """Queue one ordinary ask through a real queue; return its id."""
    queue = _queue(root, FakeSession(), now)
    return queue.enqueue(_questions(**kwargs), timeout_s)["details"]["ask_id"]


def _hold(root: Path, ask_id: str, answers: dict[str, list[str]] | None = None, **kwargs: Any):
    kwargs.setdefault("submission_id", SUBMISSION)
    kwargs.setdefault("now_ms", BASE + 1)
    return admission.hold_first_answer(root, SID, ask_id, answers or {"q0": ["yes"]}, **kwargs)


def _events(root: Path, kind: str | None = None) -> list[dict[str, Any]]:
    events = store.read_events(store.session_dir(root, SID))
    return [event for event in events if kind is None or event.get("kind") == kind]


def _row(root: Path, ask_id: str) -> dict[str, Any]:
    rows = store.session_asks(root, SID, now=BASE + 2)
    return next(row for row in rows if row["ask_id"] == ask_id)


# ---------------------------------------------------------------------------
# Admission: what is on disk before the receipt
# ---------------------------------------------------------------------------


def test_a_held_answer_is_one_marked_event_an_index_row_and_a_hint(tmp_path: Path) -> None:
    ask_id = _ask(tmp_path)
    assert _hold(tmp_path, ask_id).outcome == "held"

    answered = _events(tmp_path, store.EVENT_ANSWERED)
    assert len(answered) == 1
    event = answered[0]
    assert event["submission_id"] == SUBMISSION
    assert event["submission_digest"] == admission.submission_digest({"q0": ["yes"]})
    assert event["answers"] == {"q0": ["yes"]}
    # Never consent: a saved answer is stamped unverified whoever saved it.
    assert event["by"] == {"surface": "unverified"}

    row = _row(tmp_path, ask_id)
    assert (row["status"], row["delivered"], row["submission_id"]) == (
        store.STATUS_ANSWERED,
        False,
        SUBMISSION,
    )
    # The digest is the server's comparison, never a wire fact.
    assert "submission_digest" not in row
    assert store.has_delivery_hint(tmp_path, SID)
    assert store.hinted_sessions(tmp_path) == [SID]


def test_the_log_append_is_synced_before_the_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No ACK before fsync: a sync failure is a storage error, never a hold."""
    ask_id = _ask(tmp_path)
    log = store.asks_log_path(store.session_dir(tmp_path, SID))
    synced: list[bool] = []
    real_fsync = admission.os.fsync

    def _fsync(fd: int) -> None:
        # Only the LOG's sync is failed; the hint's own sync must still land
        # first, which is the ordering the recovery depends on.
        if admission.os.fstat(fd).st_ino == log.stat().st_ino:
            synced.append(True)
            raise OSError("synthetic: disk refused the sync")
        real_fsync(fd)

    monkeypatch.setattr(admission.os, "fsync", _fsync)
    with pytest.raises(admission.SettlementStorageError):
        _hold(tmp_path, ask_id)
    assert synced == [True]
    # UNCONFIRMED, not "not sent": the hint is what lets a replay or the owner
    # find whatever the failed sync left behind.
    assert store.has_delivery_hint(tmp_path, SID)


def test_the_hint_is_installed_before_the_marked_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ask_id = _ask(tmp_path)
    seen: list[bool] = []
    real = admission.append_settled

    def _append(directory: Path, event: dict[str, Any]) -> bool:
        seen.append(store.has_delivery_hint(tmp_path, SID))
        return real(directory, event)

    monkeypatch.setattr(admission, "append_settled", _append)
    assert _hold(tmp_path, ask_id).outcome == "held"
    assert seen == [True]


@pytest.mark.parametrize(
    ("answers", "sentence"),
    [
        ({"q0": ["a"], "typo": ["b"]}, "typo"),
        ({"q0": ["a"]}, "q1"),
    ],
)
def test_unknown_and_partial_cells_refuse_and_hold_nothing(
    tmp_path: Path, answers: dict[str, list[str]], sentence: str
) -> None:
    ask_id = _ask(tmp_path, count=2)
    hold = _hold(tmp_path, ask_id, answers)
    assert hold.outcome == "refused" and sentence in hold.error
    assert _events(tmp_path, store.EVENT_ANSWERED) == []
    assert not store.has_delivery_hint(tmp_path, SID)


def test_an_explicit_empty_list_is_a_skip_not_a_missing_key(tmp_path: Path) -> None:
    ask_id = _ask(tmp_path, count=2)
    assert _hold(tmp_path, ask_id, {"q0": ["a"], "q1": []}).outcome == "held"


def test_an_unknown_ask_and_a_missing_session_refuse_and_create_nothing(tmp_path: Path) -> None:
    _ask(tmp_path)
    assert _hold(tmp_path, "a-nope").error == render.NOT_IN_QUEUE
    gone = admission.hold_first_answer(
        tmp_path, "no-such-session", "a-0001", {"q0": ["x"]}, submission_id=SUBMISSION
    )
    assert gone.outcome == "refused" and gone.error == render.NOT_IN_QUEUE
    assert not store.session_dir(tmp_path, "no-such-session").exists()
    # A name that is not a session id is never followed onto the filesystem.
    escaped = admission.hold_first_answer(
        tmp_path, "../escape", "a-0001", {"q0": ["x"]}, submission_id=SUBMISSION
    )
    assert escaped.outcome == "refused"
    assert not store.has_delivery_hint(tmp_path, SID)


def test_expired_refuses_and_a_timed_out_ask_takes_a_late_hold(tmp_path: Path) -> None:
    ask_id = _ask(tmp_path, timeout_s=120)
    late_at = BASE + 121_000
    assert _hold(tmp_path, ask_id, now_ms=late_at).outcome == "held"
    record = store.fold(_events(tmp_path), late_at)[0]
    assert record["status"] == store.STATUS_LATE

    other = tmp_path / "other"
    expired_id = _ask(other, timeout_s=120)
    past = BASE + 120_000 + policy.LATE_WINDOW_S * 1000 + 1
    hold = admission.hold_first_answer(
        other, SID, expired_id, {"q0": ["x"]}, submission_id=SUBMISSION, now_ms=past
    )
    assert hold.outcome == "refused" and "expired" in hold.error
    assert not store.has_delivery_hint(other, SID)


def test_the_deadline_instant_itself_is_still_in_window(tmp_path: Path) -> None:
    """``at <= expires_at`` is in-window: the fold says ``answered``, not ``late``."""
    ask_id = _ask(tmp_path, timeout_s=120)
    assert _hold(tmp_path, ask_id, now_ms=BASE + 120_000).outcome == "held"
    assert store.fold(_events(tmp_path), BASE + 120_001)[0]["status"] == store.STATUS_ANSWERED


def test_a_torn_log_is_a_storage_error_not_an_open_ask(tmp_path: Path) -> None:
    ask_id = _ask(tmp_path)
    log = store.asks_log_path(store.session_dir(tmp_path, SID))
    with log.open("ab") as handle:
        handle.write(b'{"v":1,"kind":"answered","ask_id":"')  # torn, no LF
    with pytest.raises(admission.SettlementStorageError):
        _hold(tmp_path, ask_id)
    assert not store.has_delivery_hint(tmp_path, SID)


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda q: q.update(secret=True), "secret"),
        (lambda q: q.update(question_id="req-1"), "bridge"),
    ],
)
def test_a_secret_or_bridge_ask_is_live_only_and_writes_nothing(
    tmp_path: Path, mutate: Any, reason: str
) -> None:
    """Classified from the LOG's record; a secret is never staged on disk."""
    questions = _questions()
    mutate(questions[0])
    directory = store.session_dir(tmp_path, SID)
    store.append_event(
        directory,
        {
            "v": 1,
            "kind": "queued",
            "ask_id": "a-0001",
            "at": BASE,
            "expires_at": BASE + 3_600_000,
            "questions": questions,
        },
    )
    before = store.asks_log_path(directory).read_bytes()
    hold = admission.hold_first_answer(
        tmp_path,
        SID,
        "a-0001",
        {questions[0]["id"]: ["hunter2-sentinel"]},
        submission_id=SUBMISSION,
        now_ms=BASE + 1,
    )
    assert (hold.outcome, hold.reason) == ("live_only", reason)
    assert store.asks_log_path(directory).read_bytes() == before
    assert not store.has_delivery_hint(tmp_path, SID)
    assert store.read_entry(tmp_path, SID) is None


def test_no_answer_text_reaches_the_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel = "raw-answer-sentinel-9f1c"
    ask_id = _ask(tmp_path)
    caplog.set_level(logging.DEBUG)
    assert _hold(tmp_path, ask_id, {"q0": [sentinel]}).outcome == "held"
    # ...and on the two failure paths that log: a refused sync and a conflict.
    assert _hold(tmp_path, ask_id, {"q0": [sentinel + "-changed"]}).code == admission.CODE_CONFLICT
    other = tmp_path / "other"
    other_id = _ask(other)
    monkeypatch.setattr(admission, "append_settled", lambda *_: False)
    with pytest.raises(admission.SettlementStorageError):
        admission.hold_first_answer(
            other,
            SID,
            other_id,
            {"q0": [sentinel]},
            submission_id=OTHER_SUBMISSION,
            now_ms=BASE + 1,
        )
    session = FakeSession()
    queue = _queue(tmp_path, session)
    assert queue.held_work() is True
    asyncio.run(queue.reconcile())
    assert sentinel not in caplog.text


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------


def test_replay_semantics(tmp_path: Path) -> None:
    ask_id = _ask(tmp_path)
    assert _hold(tmp_path, ask_id).outcome == "held"
    # Same id, same payload: the same receipt, and nothing appended.
    assert _hold(tmp_path, ask_id).outcome == "held"
    assert len(_events(tmp_path, store.EVENT_ANSWERED)) == 1
    # Same id, different payload: the caller's own conflict.
    conflict = _hold(tmp_path, ask_id, {"q0": ["no"]})
    assert (conflict.outcome, conflict.code) == ("refused", admission.CODE_CONFLICT)
    # Different id, EQUAL cells: not a replay — the ask's own "already answered".
    other = _hold(tmp_path, ask_id, submission_id=OTHER_SUBMISSION)
    assert other.outcome == "refused" and other.code == ""
    assert "already answered" in other.error
    assert len(_events(tmp_path, store.EVENT_ANSWERED)) == 1


def test_a_replay_after_consumption_reports_delivered(tmp_path: Path) -> None:
    ask_id = _ask(tmp_path)
    assert _hold(tmp_path, ask_id).outcome == "held"
    session = FakeSession()
    queue = _queue(tmp_path, session)
    asyncio.run(queue.reconcile())  # the owner's durable row; its refresh publishes it
    assert _row(tmp_path, ask_id)["delivered"] is True
    assert _hold(tmp_path, ask_id).outcome == "delivered"


def test_a_replay_is_compared_with_the_original_event_after_a_revision(tmp_path: Path) -> None:
    ask_id = _ask(tmp_path)
    assert _hold(tmp_path, ask_id).outcome == "held"
    queue = _queue(tmp_path, FakeSession(persist_at_delivery=False), BASE + 5)
    assert queue.revise(ask_id, {"q0": ["changed my mind"]}, by="tui") == {
        "ok": True,
        "revised": True,
    }
    # The original submission still replays as itself, and the revision's cells
    # are not what it is compared with.
    assert _hold(tmp_path, ask_id).outcome == "held"
    assert _hold(tmp_path, ask_id, {"q0": ["changed my mind"]}).code == admission.CODE_CONFLICT
    assert _row(tmp_path, ask_id)["answers"] == {"q0": ["changed my mind"]}


def test_a_replay_repairs_a_lost_index_publication_and_hint(tmp_path: Path) -> None:
    """Killed after the append: the same id republishes before returning 2xx."""
    ask_id = _ask(tmp_path)
    assert _hold(tmp_path, ask_id).outcome == "held"
    store.remove_entry(tmp_path, SID)
    admission.remove_hint(tmp_path, SID)
    assert _hold(tmp_path, ask_id).outcome == "held"
    assert store.has_delivery_hint(tmp_path, SID)
    assert _row(tmp_path, ask_id)["status"] == store.STATUS_ANSWERED


# ---------------------------------------------------------------------------
# The single winner, in one process
# ---------------------------------------------------------------------------


def test_a_held_answer_refuses_every_later_plain_settle(tmp_path: Path) -> None:
    ask_id = _ask(tmp_path)
    assert _hold(tmp_path, ask_id).outcome == "held"
    queue = _queue(tmp_path, FakeSession(persist_at_delivery=False), BASE + 5)
    answered = render.refusal_copy({"status": store.STATUS_ANSWERED, "answered_by": {}})
    assert queue.respond(ask_id, {"q0": ["second"]}, by="tui")["error"].startswith(
        "already answered"
    )
    assert queue.decline(ask_id, by="tui")["error"].startswith("already answered")
    assert queue.dismiss(ask_id, by="tui")["ok"] is False
    assert queue.withdraw(ask_id, reason="moot")["ok"] is False
    assert queue.withdraw(ask_id, reason="answered_in_chat", answers={"q0": ["x"]})["ok"] is False
    assert asyncio.run(dismiss_cold(tmp_path, SID, ask_id, by="desktop"))["ok"] is False
    assert answered  # the sentence the two answer doors use exists
    kinds = [event["kind"] for event in _events(tmp_path)]
    assert kinds == [store.EVENT_QUEUED, store.EVENT_ANSWERED]


def test_a_marked_late_winner_refuses_the_settles_the_legacy_ladder_accepts(
    tmp_path: Path,
) -> None:
    """``refusal_copy(late)`` is empty, and a later ``declined`` would OUTRANK it."""
    ask_id = _ask(tmp_path, timeout_s=120)
    late = BASE + 121_000
    assert _hold(tmp_path, ask_id, now_ms=late).outcome == "held"
    queue = _queue(tmp_path, FakeSession(persist_at_delivery=False), late + 5)
    assert queue.decline(ask_id, by="tui")["error"].startswith("already answered")
    assert queue.respond(ask_id, {"q0": ["again"]}, by="tui")["ok"] is False
    assert store.fold(_events(tmp_path), late + 6)[0]["status"] == store.STATUS_LATE
    # The unmarked legacy behaviour is untouched: a plain late answer still
    # accepts a second plain answer, as ``refusal_copy`` has always said.
    other = tmp_path / "other"
    other_id = _ask(other, timeout_s=120)
    legacy = _queue(other, FakeSession(persist_at_delivery=False), late)
    assert legacy.respond(other_id, {"q0": ["one"]}, by="tui") == {"ok": True}
    assert legacy.respond(other_id, {"q0": ["two"]}, by="tui") == {"ok": True}


@pytest.mark.parametrize("winner", ["decline", "dismiss", "withdraw", "respond", "cold-dismiss"])
def test_another_terminal_write_first_refuses_the_hold_in_the_asks_own_words(
    tmp_path: Path, winner: str
) -> None:
    ask_id = _ask(tmp_path)
    queue = _queue(tmp_path, FakeSession(persist_at_delivery=False), BASE + 1)
    if winner == "decline":
        assert queue.decline(ask_id, by="tui") == {"ok": True}
        expected = "you already declined this."
    elif winner == "dismiss":
        assert queue.dismiss(ask_id, by="tui") == {"ok": True}
        expected = render.DISMISS_ALREADY_DISMISSED
    elif winner == "cold-dismiss":
        settled = asyncio.run(dismiss_cold(tmp_path, SID, ask_id, by="desktop", now_ms=BASE + 1))
        assert settled == {"ok": True}
        expected = render.DISMISS_ALREADY_DISMISSED
    elif winner == "withdraw":
        assert queue.withdraw(ask_id, reason="moot")["ok"] is True
        expected = render.refusal_copy({"status": store.STATUS_WITHDRAWN})
    else:
        assert queue.respond(ask_id, {"q0": ["live"]}, by="tui") == {"ok": True}
        expected = "already answered by tui."
    hold = _hold(tmp_path, ask_id, now_ms=BASE + 2)
    assert (hold.outcome, hold.error) == ("refused", expected)
    assert not any(store.submission_marker(event) for event in _events(tmp_path))
    assert not store.has_delivery_hint(tmp_path, SID)


def test_a_live_writer_that_read_open_before_the_hold_still_loses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The TOCTOU itself: preflight sees ``open``, the hold lands, the final read decides."""
    ask_id = _ask(tmp_path)
    queue = _queue(tmp_path, FakeSession(persist_at_delivery=False), BASE + 5)
    real_lock = admission.settlement_lock
    landed: list[str] = []

    def _lock_after_the_hold(directory: Path):
        if not landed:
            landed.append("")  # first, so the hold's own lock is the real one
            landed[0] = _hold(tmp_path, ask_id).outcome
        return real_lock(directory)

    monkeypatch.setattr(admission, "settlement_lock", _lock_after_the_hold)
    assert queue.decline(ask_id, by="tui")["error"].startswith("already answered")
    assert landed == ["held"]
    assert [event["kind"] for event in _events(tmp_path)] == ["queued", "answered"]


def test_contention_fails_closed_and_writes_nothing(tmp_path: Path) -> None:
    ask_id = _ask(tmp_path)
    directory = store.session_dir(tmp_path, SID)
    queue = _queue(tmp_path, FakeSession(persist_at_delivery=False), BASE + 5)
    with admission.settlement_lock(directory):
        with pytest.raises(admission.SettlementBusy):
            _hold(tmp_path, ask_id)
        busy = queue.decline(ask_id, by="tui")
        assert busy == {"ok": False, "error": render.STORE_BUSY, "code": admission.CODE_BUSY}
        assert queue.respond(ask_id, {"q0": ["x"]}, by="tui")["code"] == admission.CODE_BUSY
    assert [event["kind"] for event in _events(tmp_path)] == ["queued"]
    # The lock is released, not leaked: the same press now succeeds.
    assert _hold(tmp_path, ask_id).outcome == "held"


# ---------------------------------------------------------------------------
# The single winner, across two processes
# ---------------------------------------------------------------------------

_CHILD = textwrap.dedent("""
    import json, sys, time
    from pathlib import Path
    from local_operator.asks import admission
    root, sid, ask_id, submission, go, done = sys.argv[1:7]
    while not Path(go).exists():   # the parent's barrier, not a guessed delay
        time.sleep(0.005)
    try:
        hold = admission.hold_first_answer(
            root, sid, ask_id, {"q0": ["from the other process"]}, submission_id=submission
        )
        out = {"outcome": hold.outcome, "error": hold.error, "code": hold.code}
    except admission.SettlementBusy:
        out = {"outcome": "busy"}
    Path(done).write_text(json.dumps(out))
    """)


class _OtherProcess:
    """A second PROCESS that saves an answer when the parent opens its barrier."""

    def __init__(self, root: Path, ask_id: str) -> None:
        self.go, self.done = root / "barrier.go", root / "barrier.done"
        self.proc = subprocess.Popen(
            [sys.executable, "-c", _CHILD, str(root), SID, ask_id, SUBMISSION]
            + [str(self.go), str(self.done)],
        )

    def release_and_wait(self) -> dict[str, Any]:
        self.go.write_text("")
        assert self.proc.wait(timeout=60) == 0
        return json.loads(self.done.read_text())


@pytest.mark.parametrize("live_op", ["respond", "decline", "dismiss", "withdraw"])
def test_two_processes_hold_first_the_live_writer_loses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live_op: str
) -> None:
    """The other process commits INSIDE the live writer's check-to-lock gap."""
    # Real time: the other process stamps with its own clock, so the ask must
    # be open on it.
    started = store.now_ms()
    ask_id = _ask(tmp_path, now=started)
    queue = _queue(tmp_path, FakeSession(persist_at_delivery=False), started + 60_000)
    other = _OtherProcess(tmp_path, ask_id)
    real_lock = admission.settlement_lock
    outcomes: list[dict[str, Any]] = []

    def _lock_after_the_other_process(directory: Path):
        if not outcomes:
            outcomes.append(other.release_and_wait())
        return real_lock(directory)

    monkeypatch.setattr(admission, "settlement_lock", _lock_after_the_other_process)
    try:
        if live_op == "respond":
            verdict = queue.respond(ask_id, {"q0": ["live"]}, by="tui")
        elif live_op == "decline":
            verdict = queue.decline(ask_id, by="tui")
        elif live_op == "dismiss":
            verdict = queue.dismiss(ask_id, by="tui")
        else:
            verdict = queue.withdraw(ask_id, reason="moot")
    finally:
        other.proc.kill() if other.proc.poll() is None else None
    assert outcomes == [{"outcome": "held", "error": "", "code": ""}]
    assert verdict["ok"] is False and verdict["error"]
    assert "code" not in verdict  # the ask's own sentence, not a busy refusal
    kinds = [event["kind"] for event in _events(tmp_path)]
    assert kinds == ["queued", "answered"]
    assert _events(tmp_path, "answered")[0]["answers"] == {"q0": ["from the other process"]}


@pytest.mark.parametrize(
    ("live_op", "sentence"),
    [
        ("respond", "already answered by tui."),
        ("decline", "you already declined this."),
        ("dismiss", render.DISMISS_ALREADY_DISMISSED),
        ("withdraw", render.refusal_copy({"status": store.STATUS_WITHDRAWN})),
    ],
)
def test_two_processes_live_first_the_hold_loses_with_the_asks_sentence(
    tmp_path: Path, live_op: str, sentence: str
) -> None:
    started = store.now_ms()
    ask_id = _ask(tmp_path, now=started)
    queue = _queue(tmp_path, FakeSession(persist_at_delivery=False), started)
    other = _OtherProcess(tmp_path, ask_id)
    try:
        if live_op == "respond":
            assert queue.respond(ask_id, {"q0": ["live"]}, by="tui") == {"ok": True}
        elif live_op == "decline":
            assert queue.decline(ask_id, by="tui") == {"ok": True}
        elif live_op == "dismiss":
            assert queue.dismiss(ask_id, by="tui") == {"ok": True}
        else:
            assert queue.withdraw(ask_id, reason="moot")["ok"] is True
        outcome = other.release_and_wait()
    finally:
        other.proc.kill() if other.proc.poll() is None else None
    assert outcome == {"outcome": "refused", "error": sentence, "code": ""}
    assert not any(store.submission_marker(event) for event in _events(tmp_path))
    assert not store.has_delivery_hint(tmp_path, SID)


def test_two_processes_a_held_lock_makes_the_other_process_busy(tmp_path: Path) -> None:
    """The lock is a KERNEL claim: it excludes another process, not just a thread."""
    ask_id = _ask(tmp_path)
    other = _OtherProcess(tmp_path, ask_id)
    try:
        with admission.settlement_lock(store.session_dir(tmp_path, SID)):
            outcome = other.release_and_wait()
    finally:
        other.proc.kill() if other.proc.poll() is None else None
    assert outcome == {"outcome": "busy"}
    assert [event["kind"] for event in _events(tmp_path)] == ["queued"]


# ---------------------------------------------------------------------------
# The index: published before the receipt, never regressed
# ---------------------------------------------------------------------------


def test_the_index_patch_keeps_siblings_cwd_and_proven_delivery(tmp_path: Path) -> None:
    session = FakeSession()
    queue = AskQueue(
        session, config_dir=tmp_path, session_id=SID, cwd="/synthetic/cwd", clock=lambda: BASE
    )
    first = queue.enqueue(_questions(text="first?"), None)["details"]["ask_id"]
    second = queue.enqueue(_questions(text="second?"), None)["details"]["ask_id"]
    assert queue.respond(first, {"q0": ["a"]}, by="tui") == {"ok": True}
    asyncio.run(queue.reconcile())
    assert _row(tmp_path, first)["delivered"] is True

    assert _hold(tmp_path, second).outcome == "held"
    entry = store.read_entry(tmp_path, SID)
    assert entry is not None and entry["cwd"] == "/synthetic/cwd"
    # The cold publisher has no transcript; the sibling's proof must survive it.
    assert _row(tmp_path, first)["delivered"] is True
    assert _row(tmp_path, second)["submission_id"] == SUBMISSION


def test_a_stale_owner_snapshot_is_discarded_not_published_after_the_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner computed ``open`` BEFORE the hold; it must not publish it after."""
    ask_id = _ask(tmp_path)
    queue = _queue(tmp_path, FakeSession(persist_at_delivery=False), BASE + 5)
    real_projection = queue.projection
    landed: list[str] = []

    def _projection_then_the_hold(*args: Any, **kwargs: Any):
        rows = real_projection(*args, **kwargs)
        if not landed:
            landed.append(_hold(tmp_path, ask_id).outcome)
        return rows

    monkeypatch.setattr(queue, "projection", _projection_then_the_hold)
    queue._refresh()
    assert landed == ["held"]
    row = _row(tmp_path, ask_id)
    assert (row["status"], row.get("submission_id")) == (store.STATUS_ANSWERED, SUBMISSION)


def test_a_crash_between_log_and_index_is_overlaid_for_every_reader(tmp_path: Path) -> None:
    """Killed after the append, before the index: no reader may show ``open``."""
    ask_id = _ask(tmp_path)
    stale = store.read_entry(tmp_path, SID)
    assert stale is not None and stale["asks"][0]["status"] == store.STATUS_OPEN
    assert _hold(tmp_path, ask_id).outcome == "held"
    # Put the pre-hold entry back, exactly what a killed publisher leaves.
    store.write_entry(tmp_path, SID, cwd=str(stale.get("cwd") or ""), asks=stale["asks"])
    for rows in (
        store.session_asks(tmp_path, SID, now=BASE + 2),
        store.index_asks(tmp_path, now=BASE + 2),
    ):
        row = next(item for item in rows if item["ask_id"] == ask_id)
        assert (row["status"], row["submission_id"]) == (store.STATUS_ANSWERED, SUBMISSION)
    # ...including when the entry file was never written at all.
    store.remove_entry(tmp_path, SID)
    listed = store.index_asks(tmp_path, now=BASE + 2)
    assert [row["ask_id"] for row in listed] == [ask_id]
    assert listed[0]["status"] == store.STATUS_ANSWERED


def test_a_crash_between_hint_and_log_leaves_a_hint_one_read_clears(tmp_path: Path) -> None:
    ask_id = _ask(tmp_path)
    admission.install_hint(tmp_path, SID)  # killed before the marked append
    assert admission.settle_hint(tmp_path, SID) is True
    assert not store.has_delivery_hint(tmp_path, SID)
    assert _row(tmp_path, ask_id)["status"] == store.STATUS_OPEN


# ---------------------------------------------------------------------------
# Retention: an unconsumed hold is never aged out, capped or cleaned up
# ---------------------------------------------------------------------------


def test_an_unconsumed_hold_survives_the_seven_day_horizon_everywhere(tmp_path: Path) -> None:
    ask_id = _ask(tmp_path, timeout_s=120)
    assert _hold(tmp_path, ask_id).outcome == "held"
    day_eight = BASE + 120_000 + policy.LATE_WINDOW_S * 1000 + 86_400_000
    entry = store.read_entry(tmp_path, SID)
    assert entry is not None
    assert store.entry_is_stale(entry, day_eight, session_exists=True) is False
    assert [row["ask_id"] for row in store.index_asks(tmp_path, now=day_eight)] == [ask_id]
    assert [row["ask_id"] for row in store.session_asks(tmp_path, SID, now=day_eight)] == [ask_id]
    owner = _queue(tmp_path, FakeSession(persist_at_delivery=False), day_eight)
    assert [row["ask_id"] for row in owner.projection(day_eight)] == [ask_id]
    assert cleanup._has_open_asks(store.session_dir(tmp_path, SID)) is True


def test_a_late_hold_stays_late_until_consumed_then_normal_retention_resumes(
    tmp_path: Path,
) -> None:
    ask_id = _ask(tmp_path, timeout_s=120)
    assert _hold(tmp_path, ask_id, now_ms=BASE + 121_000).outcome == "held"
    day_eight = BASE + 120_000 + policy.LATE_WINDOW_S * 1000 + 86_400_000
    events = _events(tmp_path)
    assert store.fold(events, day_eight)[0]["status"] == store.STATUS_LATE
    # The owner finally boots on day eight and delivers it — no bogus timeout.
    session = FakeSession()
    owner = _queue(tmp_path, session, day_eight)
    assert asyncio.run(owner.reconcile()) == [store.response_row_id(ask_id)]
    assert [message.custom_type for message in session.batches[0]] == ["ask_response"]
    assert owner.held_work() is False
    assert not store.has_delivery_hint(tmp_path, SID)
    # Consumed: the ordinary horizon is back, and the directory is reapable.
    present = {store.response_row_id(ask_id)}
    assert store.fold(events, day_eight, present_ids=present)[0]["status"] == store.STATUS_EXPIRED
    assert cleanup._has_open_asks(store.session_dir(tmp_path, SID)) is False


def test_the_presentation_cap_never_hides_a_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(policy, "PROJECTION_CAP", 2)
    monkeypatch.setattr(policy, "OPEN_ASK_CAP", 50, raising=False)
    queue = _queue(tmp_path, FakeSession(persist_at_delivery=False), BASE)
    held = queue.enqueue(_questions(text="the held one"), None)["details"]["ask_id"]
    assert _hold(tmp_path, held).outcome == "held"
    for index in range(4):
        newer = AskQueue(
            FakeSession(), config_dir=tmp_path, session_id=SID, clock=lambda i=index: BASE + 10 + i
        )
        result = newer.enqueue(_questions(text=f"newer {index}"), None)
        assert result.get("details"), result
    rows = _queue(tmp_path, FakeSession(persist_at_delivery=False), BASE + 100).projection()
    assert held in [row["ask_id"] for row in rows]
    # Open first, then the hold: it leads the settled rows.
    assert [row["status"] for row in rows[:2]] == [store.STATUS_OPEN, store.STATUS_OPEN]


def test_explicit_deletion_is_what_releases_a_hold(tmp_path: Path) -> None:
    ask_id = _ask(tmp_path, timeout_s=120)
    assert _hold(tmp_path, ask_id, now_ms=BASE + 121_000).outcome == "held"
    directory = store.session_dir(tmp_path, SID)
    # The delete cascade settles through the same lock and cannot supersede it.
    withdraw_open_asks(directory, by="desktop")
    assert store.fold(_events(tmp_path), BASE + 122_000)[0]["status"] == store.STATUS_LATE
    import shutil

    shutil.rmtree(directory)
    assert admission.settle_hint(tmp_path, SID) is True
    assert not store.has_delivery_hint(tmp_path, SID)


# ---------------------------------------------------------------------------
# The owner: picks up what it was never asked, exactly once
# ---------------------------------------------------------------------------


class _DurableTranscript:
    """A transcript that OUTLIVES an owner, counting every append."""

    def __init__(self) -> None:
        self.rows: list[Any] = []

    def has_entry(self, entry_id: str) -> bool:
        return any(row.id == entry_id for row in self.rows)


class _Owner(FakeSession):
    """One owner run over a transcript shared with its successor.

    ``append`` is the durable half of a delivery, held apart from the hand-off
    so a test can stop the owner between the two.
    """

    def __init__(self, transcript: _DurableTranscript) -> None:
        super().__init__(persist_at_delivery=False)
        self.transcript = transcript  # type: ignore[assignment]

    def append(self, queue: AskQueue) -> None:
        for message in self.batches[-1]:
            queue.begin_row_commit(message.id)
            self.transcript.rows.append(message)
            queue.finish_row_commit(message.id, durable=True)


def _response_rows(transcript: _DurableTranscript, ask_id: str) -> list[Any]:
    return [row for row in transcript.rows if row.id == store.response_row_id(ask_id)]


@pytest.mark.parametrize("stop", ["after-log-sync", "after-handoff", "after-append"])
def test_an_owner_restart_mid_delivery_yields_exactly_one_response_row(
    tmp_path: Path, stop: str
) -> None:
    """Owner A dies at each boundary; owner B boots on the same root."""
    ask_id = _ask(tmp_path, timeout_s=120)
    assert _hold(tmp_path, ask_id, {"q0": ["the saved words"]}).outcome == "held"
    transcript = _DurableTranscript()

    if stop != "after-log-sync":
        owner_a = _Owner(transcript)
        queue_a = _queue(tmp_path, owner_a, BASE + 10)
        assert queue_a.held_work() is True
        assert asyncio.run(queue_a.reconcile()) == [store.response_row_id(ask_id)]
        # Handed is not proof: the hint outlives the hand-off, and a second
        # tick neither re-hands the row nor clears the hint.
        assert queue_a.held_work() is False
        assert store.has_delivery_hint(tmp_path, SID)
        assert len(owner_a.batches) == 1
        if stop == "after-append":
            owner_a.append(queue_a)  # durable; A dies before it can clear the hint
        # ...A is gone: nothing of its memory (``_handed``) reaches B.

    owner_b = _Owner(transcript)
    queue_b = _queue(tmp_path, owner_b, BASE + 20)
    asyncio.run(queue_b.reconcile(load_time=True))
    if stop == "after-append":
        assert owner_b.batches == []  # the row is the marker: no second hand-off
    else:
        owner_b.append(queue_b)
    asyncio.run(queue_b.reconcile())  # reconcile twice: still one row

    rows = _response_rows(transcript, ask_id)
    assert len(rows) == 1
    assert "the saved words" in json.dumps(rows[0].model_dump(), default=str)
    assert [row.custom_type for row in transcript.rows] == ["ask_response"]
    # Past the deadline too: an answered ask never grows a timeout turn.
    late = _queue(tmp_path, owner_b, BASE + 500_000)
    assert asyncio.run(late.reconcile()) == []
    assert [row.custom_type for row in transcript.rows] == ["ask_response"]

    # The hint is cleared only now, on the durable row.
    assert store.has_delivery_hint(tmp_path, SID)
    assert queue_b.held_work() is False
    assert not store.has_delivery_hint(tmp_path, SID)
    assert _row(tmp_path, ask_id)["delivered"] is True


def test_a_boot_delivers_a_saved_answer_whose_hint_did_not_travel(tmp_path: Path) -> None:
    """The hint lives beside the index, not in the session directory.

    A conversation moved to another device carries ``asks.jsonl`` and no hint
    (``network/sync``), so delivery there must come from the LOG alone: the
    hint only spares an idle owner a fold per tick, it never gates a reconcile.
    """
    ask_id = _ask(tmp_path)
    assert _hold(tmp_path, ask_id, {"q0": ["moved words"]}).outcome == "held"
    admission.remove_hint(tmp_path, SID)
    transcript = _DurableTranscript()
    owner = _Owner(transcript)
    queue = _queue(tmp_path, owner, BASE + 10)
    assert asyncio.run(queue.reconcile(load_time=True)) == [store.response_row_id(ask_id)]
    owner.append(queue)
    asyncio.run(queue.reconcile())
    rows = _response_rows(transcript, ask_id)
    assert len(rows) == 1
    assert "moved words" in json.dumps(rows[0].model_dump(), default=str)
    assert _row(tmp_path, ask_id)["delivered"] is True


def test_a_failed_append_is_retried_by_the_next_tick(tmp_path: Path) -> None:
    ask_id = _ask(tmp_path)
    assert _hold(tmp_path, ask_id).outcome == "held"
    transcript = _DurableTranscript()
    owner = _Owner(transcript)
    queue = _queue(tmp_path, owner, BASE + 10)
    asyncio.run(queue.reconcile())
    row_id = store.response_row_id(ask_id)
    queue.begin_row_commit(row_id)
    queue.finish_row_commit(row_id, durable=False)  # the append failed
    assert queue.held_work() is True  # work again, with no counter anywhere
    asyncio.run(queue.reconcile())
    owner.append(queue)
    assert len(_response_rows(transcript, ask_id)) == 1
    assert queue.held_work() is False


def test_the_owner_tick_costs_nothing_without_a_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Steady state is one stat: no fold, no reconcile, when nothing is held."""
    from local_operator.session.runtime import process

    calls: list[str] = []

    class _Session:
        async def deliver_held_asks(self) -> bool:
            calls.append("deliver")
            return False

    class _Handle:
        _session = _Session()

    asyncio.run(process._deliver_held_asks(_Handle()))
    assert calls == ["deliver"]

    class _Broken:
        async def deliver_held_asks(self) -> bool:
            raise RuntimeError("synthetic")

    class _BrokenHandle:
        _session = _Broken()

    # A failed pass costs a log line, never the watcher.
    asyncio.run(process._deliver_held_asks(_BrokenHandle()))
    asyncio.run(process._deliver_held_asks(object()))


# ---------------------------------------------------------------------------
# The dispatcher: who is told to look, and who is left alone
# ---------------------------------------------------------------------------


class _Spy:
    def __init__(self) -> None:
        self.nudged: list[str] = []
        self.engaged: list[tuple[str, str]] = []
        self.gate: asyncio.Event | None = None

    async def nudge(self, root: Path, session_id: str, record: Any) -> None:
        self.nudged.append(session_id)

    async def engage(self, root: Path, session_id: str, cwd: str) -> None:
        if self.gate is not None:
            await self.gate.wait()
        self.engaged.append((session_id, cwd))


def _dispatcher(root: Path, spy: _Spy, **kwargs: Any) -> delivery.HoldDispatcher:
    return delivery.HoldDispatcher(root, nudge=spy.nudge, engage=spy.engage, **kwargs)


def _held_ask(root: Path) -> str:
    queue = AskQueue(
        FakeSession(), config_dir=root, session_id=SID, cwd="/synthetic/cwd", clock=lambda: BASE
    )
    ask_id = queue.enqueue(_questions(), None)["details"]["ask_id"]
    assert _hold(root, ask_id).outcome == "held"
    return ask_id


def test_a_cold_unparked_session_gets_one_coalesced_engage(tmp_path: Path) -> None:
    _held_ask(tmp_path)
    spy = _Spy()

    async def _go() -> None:
        spy.gate = asyncio.Event()
        dispatcher = _dispatcher(tmp_path, spy)
        for _ in range(5):
            dispatcher.notify(SID)  # five presses while one engage is in flight
        await asyncio.sleep(0)
        spy.gate.set()
        await dispatcher.drain()

    asyncio.run(_go())
    # One in flight, one follow-up for everything that arrived during it.
    assert spy.engaged == [(SID, "/synthetic/cwd")] * 2
    assert spy.nudged == []
    assert store.has_delivery_hint(tmp_path, SID)  # only the owner clears it


@pytest.mark.parametrize("marker", ["wake-park", "deliberate-stop"])
def test_a_parked_session_is_held_not_booted_and_its_marker_is_intact(
    tmp_path: Path, marker: str
) -> None:
    from local_operator.session.runtime import registry
    from local_operator.wakes import store as wake_store

    ask_id = _held_ask(tmp_path)
    directory = store.session_dir(tmp_path, SID)
    if marker == "wake-park":
        path = wake_store.entry_path(tmp_path, SID)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "schema": wake_store.INDEX_SCHEMA,
                    "session_id": SID,
                    "cwd": "/synthetic/cwd",
                    "stopped_at": 1.0,
                    "schedules": [{"id": "w1"}],
                }
            )
        )
        before = path.read_bytes()
    else:
        registry.write_stop_marker(directory, {"deliberate": True, "session_id": SID, "at": 1.0})
        before = registry.stop_marker_path(directory).read_bytes()
    assert delivery.parked(tmp_path, SID) is True

    spy = _Spy()

    async def _go() -> None:
        dispatcher = _dispatcher(tmp_path, spy)
        dispatcher.recover()  # startup recovery finds the hint...
        await dispatcher.drain()

    asyncio.run(_go())
    assert spy.engaged == [] and spy.nudged == []  # ...and boots nothing
    after = (
        wake_store.entry_path(tmp_path, SID).read_bytes()
        if marker == "wake-park"
        else registry.stop_marker_path(directory).read_bytes()
    )
    assert after == before
    assert store.has_delivery_hint(tmp_path, SID)
    assert _row(tmp_path, ask_id)["delivered"] is False

    # The operator resumes it: the boot reconcile consumes the answer once.
    transcript = _DurableTranscript()
    owner = _Owner(transcript)
    queue = _queue(tmp_path, owner, BASE + 50)
    asyncio.run(queue.reconcile(load_time=True))
    owner.append(queue)
    assert len(_response_rows(transcript, ask_id)) == 1
    assert queue.held_work() is False and not store.has_delivery_hint(tmp_path, SID)


def test_a_failed_engage_keeps_the_hint_for_the_next_existing_trigger(tmp_path: Path) -> None:
    _held_ask(tmp_path)
    spy = _Spy()
    attempts: list[str] = []

    async def _fail(root: Path, session_id: str, cwd: str) -> None:
        attempts.append(session_id)
        raise TimeoutError("synthetic: no runtime within the engage bound")

    async def _go() -> None:
        failing = delivery.HoldDispatcher(tmp_path, nudge=spy.nudge, engage=_fail)
        failing.notify(SID)
        await failing.drain()
        assert store.has_delivery_hint(tmp_path, SID)
        # No retry clock: the same hint is found again by the next recovery.
        assert attempts == [SID]
        recovered = _dispatcher(tmp_path, spy)
        recovered.recover()
        await recovered.drain()

    asyncio.run(_go())
    assert spy.engaged == [(SID, "/synthetic/cwd")]


def test_shutdown_cancels_a_parked_pass_and_keeps_the_hold(tmp_path: Path) -> None:
    """A pass parked on a stalled owner must not hold the backend's exit."""
    _held_ask(tmp_path)
    spy = _Spy()

    async def _go() -> None:
        spy.gate = asyncio.Event()  # never set: the engage stays parked
        dispatcher = _dispatcher(tmp_path, spy)
        dispatcher.notify(SID)
        dispatcher.notify(SID)  # a folded follow-up must not relaunch after close
        await asyncio.sleep(0)
        await asyncio.wait_for(dispatcher.close(), 5.0)
        await asyncio.sleep(0)
        await dispatcher.drain()

    asyncio.run(_go())
    # Nothing was lost by cancelling: the hint is what the next startup reads.
    assert store.has_delivery_hint(tmp_path, SID)
    assert spy.engaged == []


def test_a_sealed_or_deleted_session_is_never_engaged(tmp_path: Path) -> None:
    _held_ask(tmp_path)
    spy = _Spy()

    async def _go() -> None:
        sealed = _dispatcher(tmp_path, spy, sealed=lambda root, sid: True)
        sealed.notify(SID)
        await sealed.drain()
        import shutil

        shutil.rmtree(store.session_dir(tmp_path, SID))
        plain = _dispatcher(tmp_path, spy)
        plain.notify(SID)
        await plain.drain()

    asyncio.run(_go())
    assert spy.engaged == [] and spy.nudged == []
    assert not store.has_delivery_hint(tmp_path, SID)  # deletion released it


def test_owner_state_reads_the_registry_without_a_dial(tmp_path: Path) -> None:
    import os
    import time

    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import (
        ASK_SETTLEMENT_CAPABILITY,
        LIVE_INBOX_CAPABILITY,
        SessionRecord,
    )

    _held_ask(tmp_path)
    assert delivery.owner_state(tmp_path, SID) == ("absent", None)

    def _publish(capabilities: list[str], *, stale: bool = False) -> None:
        record = SessionRecord(
            pid=os.getpid(),
            kind="daemon",
            session_id=SID,
            conversation_name="synthetic",
            cwd=str(tmp_path),
            model_label="test/model",
            control_port=1,  # never dialled: the point of this test
            control_key="synthetic-key",
            protocol=5,
            capabilities=capabilities,
        )
        if stale:
            record.heartbeat_at = time.time() - (registry.HEARTBEAT_TIMEOUT_S + 5.0)
        registry.ensure_run_dir(tmp_path)
        registry.record_path(os.getpid(), tmp_path).write_text(json.dumps(record.to_json()))
        (store.session_dir(tmp_path, SID) / ".session.pid").write_text(str(os.getpid()))

    both = [ASK_SETTLEMENT_CAPABILITY, LIVE_INBOX_CAPABILITY]
    _publish(both)
    assert delivery.owner_state(tmp_path, SID)[0] == "participant"
    _publish(both, stale=True)  # a stalled owner is still the writer
    assert delivery.owner_state(tmp_path, SID)[0] == "participant"
    _publish([LIVE_INBOX_CAPABILITY])  # an owner from before the lock
    assert delivery.owner_state(tmp_path, SID)[0] == "legacy"
    _publish([ASK_SETTLEMENT_CAPABILITY])  # takes the lock, has no tick
    assert delivery.owner_state(tmp_path, SID)[0] == "legacy"
    registry.record_path(os.getpid(), tmp_path).unlink()  # a live pid, no record
    assert delivery.owner_state(tmp_path, SID)[0] == "legacy"
