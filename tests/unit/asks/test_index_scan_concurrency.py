"""Concurrency and memoization of the aggregate ask-index scan.

Live incident: every desktop poll scanned the whole ``asks/`` directory (61
files on a real store) at once from many worker threads and convoyed on the
stat cache's one lock. These tests pin what fixes it:

* concurrent aggregate reads share a bounded number of scans (not N);
* an unchanged directory is served from a directory-signature memo, and a
  write or a removal invalidates it immediately;
* a caller arriving while a scan is in flight is served by a scan that began
  AFTER it arrived, so no reader gets a state older than its own request;
* the per-call checks (session directory present, orphan handling) run fresh
  even when the raw listing came from the memo;
* a failing scan reaches every waiter and leaves no stale flight behind.
"""

from __future__ import annotations

import errno
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.asks import store

SESSIONS = 61


def _entry(root: Path, session_id: str, ask_ids: list[str]) -> None:
    (root / "sessions" / session_id).mkdir(parents=True, exist_ok=True)
    store.write_entry(
        root,
        session_id,
        cwd=str(root),
        asks=[
            {
                "ask_id": ask_id,
                "status": "open",
                "created_at": 1_000 + n,
                "expires_at": 0,
                "questions": [{"question_id": "q", "options": [{"label": "yes"}]}],
            }
            for n, ask_id in enumerate(ask_ids)
        ],
    )


def _build(root: Path, count: int = SESSIONS) -> None:
    for i in range(count):
        _entry(root, f"session-{i:03d}", [f"a-{i:03d}-0"])


@pytest.fixture
def quiet_memo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Trust the directory memo immediately instead of waiting out the quiet window."""
    monkeypatch.setattr(store, "_DIR_MEMO_QUIET_NS", 0)


def _count_scans(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    cache = store._dir_cache()
    real = cache.scan_entries
    calls: list[str] = []

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append("scan")
        return real(*args, **kwargs)

    monkeypatch.setattr(cache, "scan_entries", counting)
    return calls


def test_concurrent_index_reads_share_a_bounded_number_of_scans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quiet_memo: None
) -> None:
    _build(tmp_path)
    calls = _count_scans(monkeypatch)
    readers = 12
    barrier = threading.Barrier(readers)
    results: list[list[dict[str, Any]]] = []
    errors: list[BaseException] = []
    results_lock = threading.Lock()

    def worker() -> None:
        try:
            barrier.wait(10)
            rows = store.index_asks(tmp_path)
            with results_lock:
                results.append(rows)
        except BaseException as exc:  # noqa: BLE001 -- surfaced below
            with results_lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(readers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)

    assert not errors, errors
    assert len(results) == readers
    assert all(len(rows) == SESSIONS for rows in results)
    assert 1 <= len(calls) <= 2, f"scans must not grow with concurrency: {len(calls)}"


def test_an_unchanged_directory_is_not_rescanned_and_changes_invalidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quiet_memo: None
) -> None:
    _build(tmp_path)
    calls = _count_scans(monkeypatch)
    assert len(store.index_asks(tmp_path)) == SESSIONS
    assert len(calls) == 1

    for _ in range(5):
        assert len(store.index_asks(tmp_path)) == SESSIONS
    assert len(calls) == 1, "an unchanged directory must not be rescanned"

    # A write (staged + os.replace, like every real publisher) invalidates.
    _entry(tmp_path, "session-new", ["a-new-0"])
    assert "session-new" in {row["session_id"] for row in store.index_asks(tmp_path)}
    assert len(calls) == 2

    # A removal invalidates too.
    store.remove_entry(tmp_path, "session-new")
    assert "session-new" not in {row["session_id"] for row in store.index_asks(tmp_path)}
    assert len(calls) == 3


def test_a_just_written_directory_is_not_trusted_until_quiet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Racy-clean guard: a directory inside the quiet window is rescanned.

    The window is driven in PHASES, never by sleeping, so the test does not
    depend on wall-clock time under load. While the directory's own timestamp
    is inside the window its listing is not trusted -- on a coarse clock a
    write landing in the same tick would keep the signature -- so polls
    rescan; once outside it the unchanged directory is memoized.
    """
    _build(tmp_path, count=3)
    calls = _count_scans(monkeypatch)
    # Phase 1: the directory's stamp is inside the window -> never memoized.
    monkeypatch.setattr(store, "_DIR_MEMO_QUIET_NS", 3_600_000_000_000)
    monkeypatch.setattr(store, "_DIR_MEMO_COARSE_QUIET_NS", 3_600_000_000_000)
    assert len(store.index_asks(tmp_path)) == 3
    assert len(store.index_asks(tmp_path)) == 3
    assert len(calls) == 2, "a just-changed directory must be rescanned"
    # Phase 2: the window has elapsed -> the unchanged directory is memoized.
    monkeypatch.setattr(store, "_DIR_MEMO_QUIET_NS", 0)
    monkeypatch.setattr(store, "_DIR_MEMO_COARSE_QUIET_NS", 0)
    assert len(store.index_asks(tmp_path)) == 3
    assert len(store.index_asks(tmp_path)) == 3
    assert len(calls) == 3, "once quiet, the unchanged directory is memoized"


class _CoarseClock:
    """A stat result whose mtime/ctime tick once a second, as HFS+ reports them."""

    __slots__ = ("_info", "st_ctime_ns", "st_dev", "st_ino", "st_mtime_ns")

    def __init__(self, info: os.stat_result) -> None:
        self._info = info
        self.st_dev = info.st_dev
        self.st_ino = info.st_ino
        self.st_mtime_ns = info.st_mtime_ns // 1_000_000_000 * 1_000_000_000
        self.st_ctime_ns = info.st_ctime_ns // 1_000_000_000 * 1_000_000_000

    def __getattr__(self, name: str) -> Any:
        return getattr(self._info, name)


def test_a_whole_second_directory_clock_is_not_trusted_within_its_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Coarse-clock guard: the quiet window must span at least one clock tick.

    Filesystems with whole-second timestamps (HFS+, sshfs, vboxsf, NFSv3, older
    FUSE) can land a write in the same tick as the signature the memo recorded.
    With a 100 ms window the directory looked quiet and the new entry never
    appeared (reviewer probe); with a window at least one tick wide the
    directory is never trusted on the tick it was read, so the write is seen.
    """
    _build(tmp_path, count=3)
    directory_str = os.fspath(store.asks_dir(tmp_path))
    real_stat = os.stat

    def coarse(path: Any, *args: Any, **kwargs: Any) -> Any:
        info = real_stat(path, *args, **kwargs)
        if os.fspath(path) == directory_str:
            return _CoarseClock(info)
        return info

    monkeypatch.setattr(os, "stat", coarse)
    # The whole-second stamp is what marks the directory's clock as coarse.
    assert store._quiet_window_ns(coarse(directory_str)) == store._DIR_MEMO_COARSE_QUIET_NS
    calls = _count_scans(monkeypatch)
    assert len(store.index_asks(tmp_path)) == 3
    assert len(store.index_asks(tmp_path)) == 3
    assert len(calls) == 2, "a whole-second clock is never trusted within its tick"
    # A write in the same second leaves the coarse signature unchanged: the
    # memo must not hide it while the directory has not been quiet.
    _entry(tmp_path, "session-late", ["a-late-0"])
    shown = {row["session_id"] for row in store.index_asks(tmp_path)}
    assert "session-late" in shown
    assert len(calls) == 3


def test_a_quiet_directory_is_memoized_with_the_real_quiet_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Short but non-zero windows, so the real elapsed-time path is exercised
    # without depending on the host filesystem's clock granularity.
    monkeypatch.setattr(store, "_DIR_MEMO_QUIET_NS", 50_000_000)
    monkeypatch.setattr(store, "_DIR_MEMO_COARSE_QUIET_NS", 50_000_000)
    _build(tmp_path, count=3)
    time.sleep(0.1)
    calls = _count_scans(monkeypatch)
    assert len(store.index_asks(tmp_path)) == 3
    for _ in range(3):
        assert len(store.index_asks(tmp_path)) == 3
    assert len(calls) == 1


def test_an_absent_directory_is_memoized_and_its_creation_is_seen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quiet_memo: None
) -> None:
    calls = _count_scans(monkeypatch)
    assert store.index_asks(tmp_path) == []
    assert store.index_asks(tmp_path) == []
    assert len(calls) == 0, "no directory, no scan"
    _entry(tmp_path, "session-1", ["a-0"])
    assert len(store.index_asks(tmp_path)) == 1
    assert len(calls) == 1


def test_a_caller_arriving_during_a_scan_gets_a_newer_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quiet_memo: None
) -> None:
    _build(tmp_path, count=4)
    real_now = store._scan_directory_now
    first_started = threading.Event()
    release_first = threading.Event()
    scan_calls: list[str] = []
    scan_lock = threading.Lock()

    def gated(directory_str: str) -> Any:
        with scan_lock:
            first = not scan_calls
            scan_calls.append(directory_str)
        if not first:
            return real_now(directory_str)
        # Capture the state BEFORE the write, then hold the scan open so the
        # second caller arrives while this scan is still in flight.
        captured = real_now(directory_str)
        first_started.set()
        assert release_first.wait(15)
        return captured

    monkeypatch.setattr(store, "_scan_directory_now", gated)
    first_rows: list[list[dict[str, Any]]] = []
    second_rows: list[list[dict[str, Any]]] = []
    errors: list[BaseException] = []

    def read_into(sink: list[list[dict[str, Any]]]) -> None:
        try:
            sink.append(store.index_asks(tmp_path))
        except BaseException as exc:  # noqa: BLE001 -- surfaced below
            errors.append(exc)

    first = threading.Thread(target=read_into, args=(first_rows,))
    first.start()
    assert first_started.wait(15)
    _entry(tmp_path, "session-late", ["a-late-0"])  # the write lands mid-scan
    second = threading.Thread(target=read_into, args=(second_rows,))
    second.start()
    deadline = time.monotonic() + 15
    while not store._QUEUED_SCANS and time.monotonic() < deadline:
        time.sleep(0.002)
    assert store._QUEUED_SCANS, "the second caller never queued behind the scan"
    release_first.set()
    first.join(30)
    second.join(30)

    assert not errors, errors
    assert len(first_rows) == 1 and len(second_rows) == 1
    # The first caller asked before the write, so its older answer is legitimate.
    assert "session-late" not in {row["session_id"] for row in first_rows[0]}
    # The later caller is served by a scan that began after it asked: it sees
    # the write, never the in-flight scan's older snapshot.
    assert "session-late" in {row["session_id"] for row in second_rows[0]}
    assert len(scan_calls) == 2
    assert store._RUNNING_SCANS == {} and store._QUEUED_SCANS == {}


def test_the_session_check_runs_fresh_even_on_a_memo_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quiet_memo: None
) -> None:
    _build(tmp_path, count=3)
    calls = _count_scans(monkeypatch)
    assert len(store.index_asks(tmp_path, include_orphans=True)) == 3
    # Removing a session directory does not touch asks/, so the raw listing is
    # still memoized -- but the per-call session check must still drop the row.
    shutil.rmtree(tmp_path / "sessions" / "session-000")
    shown = {row["session_id"] for row in store.index_asks(tmp_path)}
    assert "session-000" not in shown
    assert len(shown) == 2
    orphans = {row["session_id"] for row in store.index_asks(tmp_path, include_orphans=True)}
    assert "session-000" in orphans
    assert len(calls) == 1, "the memo still served the listing; checks ran fresh"


def _denied(directory: str) -> BaseException:
    return PermissionError(
        errno.EACCES, "denied", directory, None, os.path.join(directory, "x.json")
    )


def _corrupt(directory: str) -> BaseException:
    return ValueError("unparseable entry")


@pytest.mark.parametrize("make_error", [_denied, _corrupt], ids=["oserror", "non-oserror"])
def test_a_failing_scan_reaches_every_waiter_and_leaves_no_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_error: Any
) -> None:
    _build(tmp_path, count=3)
    cache = store._dir_cache()
    started = threading.Event()
    release = threading.Event()
    directory = str(tmp_path / "asks")

    def failing(*args: Any, **kwargs: Any) -> Any:
        started.set()
        assert release.wait(15)
        raise make_error(directory)

    monkeypatch.setattr(cache, "scan_entries", failing)
    outcomes: list[BaseException] = []
    outcomes_lock = threading.Lock()

    def reader() -> None:
        try:
            store.index_asks(tmp_path, unreadable=set())
        except BaseException as exc:  # noqa: BLE001 -- collected below
            with outcomes_lock:
                outcomes.append(exc)

    first = threading.Thread(target=reader)
    first.start()
    assert started.wait(15)
    second = threading.Thread(target=reader)
    second.start()
    deadline = time.monotonic() + 15
    while not store._QUEUED_SCANS and time.monotonic() < deadline:
        time.sleep(0.002)
    assert store._QUEUED_SCANS
    release.set()
    first.join(30)
    second.join(30)

    assert len(outcomes) == 2
    assert type(outcomes[0]) is type(outcomes[1])
    assert len({id(exc) for exc in outcomes}) == 2, "waiters must not share one exception"
    if isinstance(outcomes[0], OSError):
        oserrors = [exc for exc in outcomes if isinstance(exc, OSError)]
        assert [exc.errno for exc in oserrors] == [errno.EACCES, errno.EACCES]
        assert {exc.filename for exc in oserrors} == {directory}
        assert {exc.filename2 for exc in oserrors} == {os.path.join(directory, "x.json")}
    assert store._RUNNING_SCANS == {} and store._QUEUED_SCANS == {}, "no stale flight remains"
