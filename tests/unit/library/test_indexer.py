"""The background indexer: incremental scan, coalescing, backfill, roster, locks.

The OS event stream is deliberately NOT under test — FSEvents is not reproducible
in CI. What is tested is the contract the watcher feeds: a dirty set, a journal
signature, a roster identity, and the queue that turns a burst into one scan.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest

from local_operator.library import indexer
from local_operator.library import metadata as library_metadata
from local_operator.library import service
from local_operator.library.metadata import MetadataStore
from local_operator.library.store import (
    STATE_LAST_RECONCILE,
    IndexUnavailable,
    LibraryStore,
)
from local_operator.session.attachments import cache_media

from ._fixtures import (
    OTHER,
    SESSION,
    config_root,
    image_rows,
    png,
    session,
    user_row,
    write_rows,
)

CHILD = "0123456789ab"
SECOND = "222222222222"


def names(root: Path, **kwargs: Any) -> set[str]:
    frame = service.list_assets(root, service.Query(**kwargs))
    return {row["name"] for row in frame["rows"]}


def written(root: Path, name: str) -> Path:
    path = root.parent / name
    path.write_text(name)
    return path


def test_incremental_update_after_a_journal_append(tmp_path, monkeypatch) -> None:
    root = config_root(monkeypatch, tmp_path)
    first = written(root, "first.txt")
    directory = session(root, SESSION, write_rows("w1", 1.0, first))
    indexer.rebuild_now(root)
    assert names(root) == {"first.txt"}
    revision = LibraryStore(root).revision()

    second = written(root, "second.txt")
    with (directory / "transcript.jsonl").open("a", encoding="utf-8") as handle:
        for row in write_rows("w2", 2.0, second):
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")

    index = indexer.LibraryIndexer(root)
    assert index.scan_session(SESSION) is True
    assert names(root) == {"first.txt", "second.txt"}
    assert LibraryStore(root).revision() > revision

    # A second pass over an unchanged journal is free and changes nothing.
    assert index.scan_session(SESSION) is False
    assert LibraryStore(root).revision() > revision


def test_a_damaged_checkpoint_inode_rescans_only_its_session(tmp_path, monkeypatch) -> None:
    root = config_root(monkeypatch, tmp_path)
    session(root, SESSION, write_rows("w1", 1.0, written(root, "first.txt")))
    session(root, OTHER, write_rows("w2", 2.0, written(root, "second.txt")))
    indexer.rebuild_now(root)
    store = LibraryStore(root)
    before = store.sessions()
    damaged = 1.6582292655021697e19  # what a wide ID rounds to in an INTEGER column
    connection = sqlite3.connect(store.path)
    with connection:
        connection.execute(
            "UPDATE idx_sessions SET sig_inode = ? WHERE session_id = ?", (damaged, SESSION)
        )
    connection.close()

    known = store.sessions()
    assert known[OTHER] == before[OTHER]
    assert store.session(SESSION) == known[SESSION]
    signature = {"size": known[SESSION]["sig_size"], "mtime": known[SESSION]["sig_mtime"]}
    for inode in (before[SESSION]["sig_inode"], int(damaged)):
        assert not indexer.LibraryIndexer._same_signature(
            known[SESSION], {**signature, "inode": inode}
        )

    index = indexer.LibraryIndexer(root)
    assert index.scan_session(OTHER) is False
    assert index.scan_session(SESSION) is True
    healed = store.session(SESSION)
    assert healed is not None and healed["sig_inode"] == before[SESSION]["sig_inode"]
    assert index.scan_session(SESSION) is False
    assert names(root) == {"first.txt", "second.txt"}


def test_a_burst_coalesces_into_one_batch(tmp_path, monkeypatch) -> None:
    """The dirty SET, not the event stream: 40 events for one session = one scan."""
    root = config_root(monkeypatch, tmp_path)
    index = indexer.LibraryIndexer(root)
    monkeypatch.setattr(indexer, "SETTLE_S", 0.02)
    monkeypatch.setattr(indexer, "MAX_COALESCE_S", 0.05)
    for number in range(40):
        index._mark_dirty(f"session{number}")
    batch, wake = index.coalesce("first")
    assert wake is False
    assert len(batch) == 41
    assert index._queue.empty(), "the batch must consume the whole burst"

    scanned: list[set[str]] = []
    monkeypatch.setattr(
        index, "scan_session", lambda session_id: scanned.append({session_id}) or True
    )
    index.process_dirty(batch)
    assert len(scanned) == 41


def test_backfill_is_resumable_and_reports_partial_progress(tmp_path, monkeypatch) -> None:
    root = config_root(monkeypatch, tmp_path)
    for number, session_id in enumerate((SESSION, OTHER, SECOND)):
        path = written(root, f"file{number}.txt")
        session(root, session_id, write_rows(f"w{number}", float(number + 1), path))

    first = indexer.LibraryIndexer(root)
    assert first.rebuild() == 3
    state = indexer.index_state(root)
    assert state["backfill_done"] == "1"
    assert (state["total"], state["scanned"]) == (3, 3)
    assert names(root) == {"file0.txt", "file1.txt", "file2.txt"}

    # A restart re-scans nothing that still matches its checkpoint.
    store = LibraryStore(root)
    assert indexer.LibraryIndexer(root).rebuild() == 0

    # Losing ONE checkpoint costs exactly one session, not the whole catalog.
    with store.write() as connection:
        connection.execute("DELETE FROM idx_sessions WHERE session_id = ?", (OTHER,))
        store.set_state(connection, backfill_done="0")
    assert indexer.LibraryIndexer(root).rebuild() == 1
    assert names(root) == {"file0.txt", "file1.txt", "file2.txt"}


def test_a_roster_only_change_indexes_the_new_child(tmp_path, monkeypatch) -> None:
    """A child appears by roster edit alone; the parent journal never changes."""
    root = config_root(monkeypatch, tmp_path)
    parent_file = written(root, "parent.txt")
    parent = session(root, SESSION, write_rows("p1", 1.0, parent_file))
    child_dir = session(root, CHILD, write_rows("c1", 2.0, written(root, "child.txt")))
    (child_dir / "origin.json").write_text(json.dumps({"origin": "subagent"}))
    (parent / "subagent-roster.v1.json").write_text(json.dumps(_roster([child_dir])))
    indexer.rebuild_now(root)
    assert names(root) == {"parent.txt", "child.txt"}

    extra = session(root, SECOND, write_rows("c2", 3.0, written(root, "grandchild.txt")))
    (extra / "origin.json").write_text(json.dumps({"origin": "subagent"}))
    before = indexer.index_state(root)
    (parent / "subagent-roster.v1.json").write_text(json.dumps(_roster([child_dir, extra])))

    # The transcript is untouched: only the roster moved.
    assert indexer.LibraryIndexer(root).scan_session(SESSION) is True
    assert names(root) == {"parent.txt", "child.txt", "grandchild.txt"}
    assert indexer.index_state(root)["revision"] != before["revision"]


def test_a_subagent_journal_is_not_indexed_as_its_own_session(tmp_path, monkeypatch) -> None:
    """The watcher reports a child's appends too; its files belong to its parent."""
    root = config_root(monkeypatch, tmp_path)
    parent = session(root, SESSION, write_rows("p1", 1.0, written(root, "parent.txt")))
    child_dir = session(root, CHILD, write_rows("c1", 2.0, written(root, "child.txt")))
    (child_dir / "origin.json").write_text(json.dumps({"origin": "subagent"}))
    worker = indexer.LibraryIndexer(root)
    worker.store.ensure_schema()
    assert indexer._acquire_writer(root)
    assert worker.process_dirty([SESSION, CHILD]) == 1
    assert set(worker.store.sessions()) == {SESSION}

    (parent / "subagent-roster.v1.json").write_text(json.dumps(_roster([child_dir])))
    assert worker.process_dirty([SESSION, CHILD]) == 1
    assert names(root) == {"parent.txt", "child.txt"}
    assert set(worker.store.sessions()) == {SESSION}


def test_the_worker_rests_in_proportion_to_the_cpu_it_used(tmp_path, monkeypatch) -> None:
    """Bounds the indexer's share of the GIL without dropping any of its work."""
    root = config_root(monkeypatch, tmp_path)
    worker = indexer.LibraryIndexer(root)
    cpu = 0.0
    costs = {"a": 0.02, "b": 0.0, "c": 5.0}
    scanned: list[str] = []
    rests: list[float] = []

    def scan(session_id: str) -> bool:
        nonlocal cpu
        cpu += costs[session_id]
        scanned.append(session_id)
        return True

    monkeypatch.setattr(worker, "scan_session", scan)
    monkeypatch.setattr(indexer.time, "thread_time", lambda: cpu)

    def rest(timeout: float) -> bool:
        rests.append(timeout)
        return False

    monkeypatch.setattr(worker._stop, "wait", rest)

    # A synchronous caller waits for the result, so it is never paced.
    assert worker.process_dirty(["a", "b", "c"]) == 3
    assert rests == []

    monkeypatch.setattr(worker, "_thread", threading.current_thread())
    scanned.clear()
    assert worker.process_dirty(["a", "b", "c"]) == 3
    assert scanned == ["a", "b", "c"]
    assert rests == pytest.approx([0.02 * indexer.REST_RATIO, 0.0, indexer.REST_MAX_S])


def test_removing_a_session_drops_its_assets(tmp_path, monkeypatch) -> None:
    root = config_root(monkeypatch, tmp_path)
    keep = written(root, "keep.txt")
    gone = written(root, "gone.txt")
    session(root, SESSION, write_rows("w1", 1.0, keep))
    directory = session(root, OTHER, write_rows("w2", 2.0, gone))
    indexer.rebuild_now(root)
    assert names(root) == {"keep.txt", "gone.txt"}

    import shutil

    shutil.rmtree(directory)
    indexer.LibraryIndexer(root).reconcile()

    assert names(root) == {"keep.txt"}
    assert LibraryStore(root).session(OTHER) is None
    assert LibraryStore(root).counts("all")["category"] == {"document": 1}


def test_only_one_process_writes_one_config(tmp_path, monkeypatch) -> None:
    """``flock`` is the cross-process rule; the singleton is the in-process one."""
    root = config_root(monkeypatch, tmp_path)
    lock_path = root / "cache" / "library" / "indexer.lock"
    first = indexer._ProcessLock(lock_path)
    second = indexer._ProcessLock(lock_path)
    assert first.acquire() is True
    try:
        assert second.acquire() is False, "a second writer must be refused, not queued"
    finally:
        first.release()
    assert second.acquire() is True
    second.release()

    # In-process: one object per resolved config, and it holds the writer lock.
    a = indexer.ensure_started(root)
    b = indexer.ensure_started(root)
    assert a is b
    assert indexer.writer_available(root) is True
    a.stop()
    assert indexer.writer_available(root) is False


def test_thumbnails_are_keyed_by_content_and_width_and_invalidate(tmp_path, monkeypatch) -> None:
    """Pillow is mocked: this pins the KEY and the invalidation rule, not JPEG."""
    root = config_root(monkeypatch, tmp_path)
    image = root.parent / "photo.png"
    image.write_bytes(b"png-bytes")
    session(root, SESSION, write_rows("w1", 1.0, image))
    indexer.rebuild_now(root)
    store = LibraryStore(root)
    # Read the id from the store, NOT ``service.list_assets``: a list read calls
    # ``ensure_started``, which (this process holds the writer lock after the
    # rebuild) starts the real ``library-thumbs`` worker. Its startup sweep then
    # races this test's own ``ensure_thumbnail`` calls on the same row: when it
    # regenerated the v2 image between the ``thumb_is_live`` check and
    # ``saved.clear()`` below, the test's call found a live thumbnail, saved
    # nothing, and failed "a stale thumbnail must be regenerated" (seen once in CI).
    asset_id = store.thumbnail_candidates(width=480)[0][0]
    assert not any(
        t.name == "library-thumbs" and t.is_alive() for t in threading.enumerate()
    ), "a background thumbnail worker would race this test's direct generation"

    saved: list[tuple[str, str, int]] = []

    class FakeImage:
        width = 1200
        height = 800
        mode = "RGB"

        def __enter__(self) -> "FakeImage":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def load(self) -> None:
            return None

        def resize(self, size: tuple[int, int], _resample: Any) -> "FakeImage":
            saved.append(("resize", f"{size[0]}x{size[1]}", 0))
            return self

        def convert(self, mode: str) -> "FakeImage":
            return self

        def save(self, target: Any, fmt: str, quality: int) -> None:
            saved.append((fmt, str(target), quality))
            Path(str(target)).write_bytes(b"webp")

    fake_image = types.SimpleNamespace(
        open=lambda path: FakeImage(), Resampling=types.SimpleNamespace(LANCZOS=1)
    )
    # The module's own seam, not ``sys.modules["PIL"]``: swapping the real
    # package leaked into later tests and made their generation "unavailable".
    monkeypatch.setattr("local_operator.library.store._image_module", lambda: fake_image)

    made = store.ensure_thumbnail(asset_id, width=480, quality=82)
    assert made is not None
    assert made.endswith("-480.webp"), "the key is the content hash plus the width"
    assert saved[0] == ("resize", "480x320", 0)
    assert saved[1][0] == "WEBP" and saved[1][2] == 82
    assert store.thumb_is_live(asset_id, 480) == Path(made)
    assert store.thumb_is_live(asset_id, 240) is None, "a different width is a different file"

    # A source that moved invalidates the cached row, not just the file.
    image.write_bytes(b"png-bytes-v2")
    assert store.thumb_is_live(asset_id, 480) is None
    saved.clear()
    store.ensure_thumbnail(asset_id, width=480, quality=82)
    assert saved, "a stale thumbnail must be regenerated"

    # SVG/GIF are served original: no rasterisation, no cache entry.
    svg = root.parent / "icon.svg"
    svg.write_text("<svg/>")
    session(root, OTHER, write_rows("w2", 2.0, svg))
    indexer.rebuild_now(root)
    svg_id = next(
        row["id"]
        for row in service.list_assets(root, service.Query())["rows"]
        if row["name"] == "icon.svg"
    )
    assert store.ensure_thumbnail(svg_id, width=480, quality=82) is None


def _roster(children: list[Path]) -> dict[str, Any]:
    return {
        "version": 1,
        "generation": 1,
        "jobs": [],
        "accounting": {},
        "records": [
            {
                "job_id": f"j{number}",
                "label": "scout",
                "agent_role": "scout",
                "depth": 1,
                "session_dir": str(child),
            }
            for number, child in enumerate(children)
        ],
    }


def test_a_session_dir_with_no_journal_does_not_hold_the_backfill_open(
    tmp_path, monkeypatch
) -> None:
    """The denominator counts scannable sessions, not directories.

    The operator's real config contains ``sessions/000000000000`` — an empty
    directory. Counting it would leave ``backfill_done`` at 0 forever and the
    grid on "scanning" over a finished index.
    """
    root = config_root(monkeypatch, tmp_path)
    session(root, SESSION, write_rows("w1", 1.0, written(root, "real.txt")))
    session(root, OTHER)  # a directory, no transcript.jsonl

    indexer.rebuild_now(root)
    state = indexer.index_state(root)
    assert state["state"] == "ready" and state["backfill_done"] == "1"
    assert (state["total"], state["scanned"]) == (1, 1)
    assert names(root) == {"real.txt"}


def test_a_reader_only_process_writes_nothing(tmp_path, monkeypatch) -> None:
    """Second process: reads the database, never generates thumbnails."""
    root = config_root(monkeypatch, tmp_path)
    session(root, SESSION, write_rows("w1", 1.0, written(root, "photo.png")))
    indexer.rebuild_now(root)

    # Hand the writer role away, exactly as if a daemon in another process held
    # it: this process must then stay a reader.
    indexer._release_writer(root)
    blocker = indexer._ProcessLock(root / "cache" / "library" / "indexer.lock")
    assert blocker.acquire() is True
    try:
        index = indexer.LibraryIndexer(root)
        index.start()
        try:
            assert indexer.writer_available(root) is False
            assert index._thumb_thread is None, "a reader must not run the writer thread"
            index.enqueue_thumbnail("la_0123456789abcdef")
            assert index._thumb_queue.empty()
        finally:
            index.stop()
    finally:
        blocker.release()


def test_a_deleted_session_directory_is_still_a_session(tmp_path, monkeypatch) -> None:
    """The removal event arrives after the directory is gone; it must queue.

    Reproduced on the round-1 head: ``existing dir -> id`` but
    ``deleted dir -> None``, so a deleted conversation's assets stayed listed
    until the 6 h reconcile.
    """
    import shutil

    root = config_root(monkeypatch, tmp_path)
    session(root, SESSION, write_rows("w1", 1.0, written(root, "gone.txt")))
    handler = indexer._JournalHandler(root / "sessions", lambda _sid: None)

    assert handler.session_id(str(root / "sessions" / SESSION)) == SESSION
    assert handler.session_id(str(root / "sessions" / SESSION / "transcript.jsonl")) == SESSION
    shutil.rmtree(root / "sessions" / SESSION)
    assert handler.session_id(str(root / "sessions" / SESSION)) == SESSION, "deleted directory"
    # A stray FILE in ``sessions/`` is still not a session.
    (root / "sessions" / "notes.txt").write_text("x")
    assert handler.session_id(str(root / "sessions" / "notes.txt")) is None


def test_journal_handler_ignores_deep_scratchpad_and_keeps_indexed_session_files(
    tmp_path, monkeypatch
) -> None:
    """Recursive FSEvents under ``scratchpad/**`` etc. must not wake the indexer."""
    import shutil

    root = config_root(monkeypatch, tmp_path)
    session_dir = session(root, SESSION, write_rows("w1", 1.0, written(root, "keep.txt")))
    seen: list[str] = []
    handler = indexer._JournalHandler(root / "sessions", seen.append)

    # Depth >= 3 subtrees (scratchpad, .git, node_modules, artifacts) are ignored immediately.
    for deep in (
        session_dir / "scratchpad" / "out.txt",
        session_dir / "scratchpad" / "repo" / ".git" / "index.lock",
        session_dir / "scratchpad" / "node_modules" / "pkg" / "index.js",
        session_dir / "worktrees" / "wt1" / "file.py",
    ):
        assert handler.session_id(str(deep)) is None, deep

    # Non-indexed depth-2 entries (subdirectories, inbox, temp files) are ignored.
    for ignored in (
        session_dir / "scratchpad",
        session_dir / "inbox.jsonl",
        session_dir / "checklist.json",
        session_dir / ".transcript.jsonl.123.tmp",
        session_dir / ".title.json.123.tmp",
    ):
        assert handler.session_id(str(ignored)) is None, ignored

    # Indexed depth-2 files (plain + compressed transcripts, roster, title, origin, marker) pass.
    for indexed in (
        session_dir / "transcript.jsonl",
        session_dir / "transcript.jsonl.zst",
        session_dir / "transcript.jsonl.gz",
        session_dir / "subagent-roster.v1.json",
        session_dir / "title.json",
        session_dir / "origin.json",
        session_dir / "desktop.json",
    ):
        assert handler.session_id(str(indexed)) == SESSION, indexed

    # Atomic ``os.replace(tmp, final)`` move event triggers via ``dest_path``.
    handler.on_any_event(
        types.SimpleNamespace(
            src_path=str(session_dir / ".title.json.999.tmp"),
            dest_path=str(session_dir / "title.json"),
        )
    )
    handler.on_any_event(
        types.SimpleNamespace(
            src_path=str(session_dir / "scratchpad" / "noise.tmp"),
            dest_path=str(session_dir / "scratchpad" / "noise.bin"),
        )
    )
    assert seen == [SESSION]

    # Deleted session directory at depth 1 still enqueues the session id.
    shutil.rmtree(session_dir)
    assert handler.session_id(str(session_dir)) == SESSION


def test_a_deleted_session_leaves_the_library_immediately(tmp_path, monkeypatch) -> None:
    """End to end: the event runs ``_forget``, not a 6 h wait."""
    import shutil

    root = config_root(monkeypatch, tmp_path)
    session(root, SESSION, write_rows("w1", 1.0, written(root, "keep.txt")))
    session(root, OTHER, write_rows("w2", 2.0, written(root, "gone.txt")))
    indexer.rebuild_now(root)
    # No lazy worker: a concurrent reconcile that enumerated before the delete
    # would write the old denominator back after this test's decrement.
    indexer.reset_for_tests()

    index = indexer.LibraryIndexer(root)
    index.reconcile()
    assert LibraryStore(root).counts("all")["category"] == {"document": 2}
    handler = indexer._JournalHandler(root / "sessions", index._mark_dirty)
    shutil.rmtree(root / "sessions" / OTHER)
    handler.on_any_event(types.SimpleNamespace(src_path=str(root / "sessions" / OTHER)))

    first = index._queue.get(timeout=1.0)
    index.process_dirty({first})
    assert names(root) == {"keep.txt"}
    store = LibraryStore(root)
    assert store.session(OTHER) is None
    # Q-2: the deleted session also left the denominator, on the spot — the old
    # check ran after ``forget_session`` deleted the row it looked for, so this
    # only ever passed because a lazy worker reconciled behind the test.
    state = indexer.index_state(root)
    assert state["total"] == 1
    assert store.counts("all")["category"] == {"document": 1}


def test_stop_reports_a_worker_that_outlived_the_join(tmp_path, monkeypatch, caplog) -> None:
    """Negative control: workers that ignore the stop flag must not look stopped.

    ``stop`` used to join with a bound, never look at ``is_alive`` afterwards and
    return ``None``, so a worker still writing under the config root was
    indistinguishable from a clean stop; the caller (server lifespan, then a
    test's ``rmtree``) carried on as if the root were quiet. Both threads here
    block on an event the stop flag does not touch. Mutant: the old ``stop``
    returns ``None`` and logs nothing.
    """
    release = threading.Event()
    monkeypatch.setattr(indexer.LibraryIndexer, "_run", lambda self: release.wait(30))
    monkeypatch.setattr(indexer.LibraryIndexer, "_run_thumbnails", lambda self: release.wait(30))
    root = config_root(monkeypatch, tmp_path)
    instance = indexer.LibraryIndexer(root)
    try:
        instance.start()
        with caplog.at_level(logging.WARNING, logger=indexer.logger.name):
            assert instance.stop(timeout=0.05) is False
        warned = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        assert any("library-indexer" in m and "library-thumbs" in m for m in warned), warned
    finally:
        release.set()
        for thread in (instance._thread, instance._thumb_thread):
            if thread is not None:
                thread.join(5)


def test_stop_reports_clean_when_both_workers_exit(tmp_path, monkeypatch) -> None:
    root = config_root(monkeypatch, tmp_path)
    instance = indexer.LibraryIndexer(root)
    instance.start()
    assert instance.stop() is True
    assert instance._thread is not None and not instance._thread.is_alive()


def test_a_reader_only_process_takes_over_when_the_writer_stops(tmp_path, monkeypatch) -> None:
    """Q-1: retry on a short bound, not the 6 h idle cadence."""
    root = config_root(monkeypatch, tmp_path)
    session(root, SESSION, write_rows("w1", 1.0, written(root, "keep.txt")))
    indexer.rebuild_now(root)
    monkeypatch.setattr(indexer, "WRITER_RETRY_S", 0.05)

    indexer._release_writer(root)
    blocker = indexer._ProcessLock(root / "cache" / "library" / "indexer.lock")
    assert blocker.acquire() is True

    reader = indexer.LibraryIndexer(root)
    reader.start()
    try:
        assert indexer.writer_available(root) is False
        assert reader._thumb_thread is None
        # Touch the journal FIRST: an unchanged one is skipped by signature, so
        # the assertion below would pass without proving anything. A changed
        # journal is work the reader-only process must refuse to write.
        journal = root / "sessions" / SESSION / "transcript.jsonl"
        with journal.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(user_row("u2", 9.0, "one more turn"), separators=(",", ":")) + "\n"
            )
        # Nothing may be written while another process owns the index: a scan
        # attempt must leave the revision and the database file untouched.
        with LibraryStore(root).read() as connection:
            revision_before = connection.execute(
                "SELECT value FROM idx_state WHERE key = 'revision'"
            ).fetchone()[0]
        mtime_before = (root / "library" / "library.sqlite3").stat().st_mtime_ns
        reader.scan_session(SESSION)
        with LibraryStore(root).read() as connection:
            revision_after = connection.execute(
                "SELECT value FROM idx_state WHERE key = 'revision'"
            ).fetchone()[0]
        assert revision_after == revision_before
        assert (root / "library" / "library.sqlite3").stat().st_mtime_ns == mtime_before

        blocker.release()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not indexer.writer_available(root):
            time.sleep(0.02)
        assert indexer.writer_available(root) is True, "the reader must retry the lock"
        # Ownership now starts the thumbnail worker it could not run before.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and reader._thumb_thread is None:
            time.sleep(0.02)
        assert reader._thumb_thread is not None
        assert revision_before is not None
    finally:
        reader.stop()


def test_the_thumbnail_queue_is_deduplicated(tmp_path, monkeypatch) -> None:
    """A grid asks for the same tile on every poll; the queue must not grow."""
    root = config_root(monkeypatch, tmp_path)
    image = root.parent / "photo.png"
    image.write_bytes(png())
    session(root, SESSION, write_rows("w1", 1.0, image))
    indexer.rebuild_now(root)
    # Hold the real worker inside its thumbnail write: queue membership and the
    # pending set must not change while the enqueue contract is under inspection.
    worker_at_write = threading.Event()
    release_worker = threading.Event()
    real_ensure_thumbnail = indexer.LibraryStore.ensure_thumbnail

    def held_ensure_thumbnail(self: indexer.LibraryStore, *args: Any, **kwargs: Any) -> str | None:
        # Only the real worker is gated: a read-path caller must not be able to
        # satisfy the handshake on the worker's behalf.
        if threading.current_thread().name != "library-thumbs":
            return real_ensure_thumbnail(self, *args, **kwargs)
        worker_at_write.set()
        if not release_worker.wait(timeout=60):
            raise AssertionError("thumbnail worker was not released from its write gate")
        return real_ensure_thumbnail(self, *args, **kwargs)

    monkeypatch.setattr(indexer.LibraryStore, "ensure_thumbnail", held_ensure_thumbnail)
    index = indexer.ensure_started(root)
    try:
        # The startup sweep owns this read; without its handshake the assertion
        # races that unrelated thumbnail instead of measuring the three enqueues.
        assert worker_at_write.wait(timeout=60), (
            f"thumbnail worker {index._thumb_thread} never reached its write gate; "
            f"pending={sorted(index._thumb_pending)} queued={index._thumb_queue.qsize()}"
        )
        index.enqueue_thumbnail("la_0123456789abcdef", 480)
        index.enqueue_thumbnail("la_0123456789abcdef", 480)
        index.enqueue_thumbnail("la_0123456789abcdef", 240)
        assert index._thumb_queue.qsize() == 2, "one entry per (asset, width)"
        assert ("la_0123456789abcdef", 480) in index._thumb_pending
    finally:
        release_worker.set()
        index.stop()


def test_the_thumbnail_sweep_puts_kept_images_first(tmp_path, monkeypatch) -> None:
    root = config_root(monkeypatch, tmp_path)
    scratch = written(root, "scratch.png")
    scratch.write_bytes(png())
    kept = written(root, "kept.png")
    kept.write_bytes(png())
    # A generated artifact is 'final'; a written path asset is not.
    block = cache_media(png(), "image/png", kind="image", name="kept.png")
    assert block and block.attachment
    session(
        root,
        SESSION,
        [
            *write_rows("w1", 1.0, scratch),
            *image_rows("g1", 2.0, block.attachment),
        ],
    )
    indexer.rebuild_now(root)
    candidates = LibraryStore(root).thumbnail_candidates(width=480)
    assert len(candidates) == 2
    assert (
        candidates[0][0]
        == service.list_assets(root, service.Query(origin_groups=frozenset({"generated"})))["rows"][
            0
        ]["id"]
    )


def test_an_unknown_session_id_does_not_move_the_revision(tmp_path, monkeypatch) -> None:
    """A top-level file under ``sessions/`` maps to an id the index never knew.

    Deleting one must not bump the listing revision: that would reset a
    paginating client's cursor for a cleanup-log rotation.
    """
    root = config_root(monkeypatch, tmp_path)
    session(root, SESSION, write_rows("w1", 1.0, written(root, "keep.txt")))
    indexer.rebuild_now(root)
    indexer.reset_for_tests()
    index = indexer.LibraryIndexer(root)
    index.reconcile()
    before = indexer.index_state(root)["revision"]

    index._forget("last_cleanup.json")

    after = indexer.index_state(root)
    assert after["revision"] == before
    assert after["total"] == 1


def test_recovery_wakes_a_parked_worker(tmp_path, monkeypatch) -> None:
    """A rebuilt index must refill now, not on the next 6 h tick.

    The worker parks on ``queue.get`` with the idle cadence; recovery resets
    ``backfill_done`` from the request thread, so without an explicit wake the
    page would answer "building" with no rows until that timeout expired.
    """
    from local_operator.library.store import IndexUnavailable, LibraryStore

    root = config_root(monkeypatch, tmp_path)
    session(root, SESSION, write_rows("w1", 1.0, written(root, "keep.txt")))
    indexer.rebuild_now(root)
    indexer.reset_for_tests()
    indexer.ensure_started(root)

    original = LibraryStore.query_page
    calls = {"n": 0}

    def flaky(self, *args, **kwargs):
        # Twice: the list retries once before it commits to recovery.
        if calls["n"] < 2:
            calls["n"] += 1
            raise IndexUnavailable("database disk image is malformed")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(LibraryStore, "query_page", flaky)
    assert service.list_assets(root, service.Query())["state"] == "building"

    # Recovery already happened inside that call; the WAKE must make the worker
    # reconcile rather than wait out its timer.
    deadline = time.monotonic() + 5.0
    rows: list[dict[str, object]] = []
    while time.monotonic() < deadline:
        rows = service.list_assets(root, service.Query())["rows"]
        if rows:
            break
        time.sleep(0.05)
    assert rows, "the worker must rebuild immediately after recovery"


def test_a_wake_mid_batch_is_not_a_session_id(tmp_path, monkeypatch) -> None:
    """QA Q-2: ``coalesce`` absorbed the sentinel and the reconcile was lost."""
    root = config_root(monkeypatch, tmp_path)
    session(root, SESSION, write_rows("w1", 1.0, written(root, "keep.txt")))
    indexer.rebuild_now(root)
    index = indexer.LibraryIndexer(root)

    # A wake that arrives while a batch is settling still flags the reconcile
    # and never appears in the dirty set.
    index._queue.put(indexer._WAKE)
    dirty, wake = index.coalesce(SESSION)
    assert wake is True
    assert dirty == {SESSION}

    dirty, wake = index.coalesce(indexer._WAKE)
    assert (dirty, wake) == (set(), True)
    assert indexer._WAKE not in dirty


def test_a_wake_during_a_batch_reaches_the_denominator(tmp_path, monkeypatch) -> None:
    """QA Q-R4-1: a recovery that swaps the file mid-batch must still finish.

    Recovery drops every derived table AND the checkpoints, so the batch that
    the pre-recovery reconcile queued is rescanned from scratch. The build was
    never marked done: every finish check during the scans saw a 0 denominator,
    and the wake reconcile that restored it did not call the finish check.
    """
    root = config_root(monkeypatch, tmp_path)
    session(root, SESSION, write_rows("w1", 1.0, written(root, "keep.txt")))
    session(root, OTHER, write_rows("w2", 2.0, written(root, "other.txt")))
    indexer.rebuild_now(root)

    index = indexer.LibraryIndexer(root)
    store = LibraryStore(root)
    # Recovery's reset, in full: derived rows, checkpoints and counters.
    with store.write() as connection:
        store.set_state(
            connection,
            **{"sessions_total": "0", "backfill_done": "0", "sessions_scanned": "0"},
        )
        connection.execute("DELETE FROM idx_occurrences")
        connection.execute("DELETE FROM idx_assets")
        connection.execute("DELETE FROM idx_sessions")

    index.reconcile()
    # Nothing has been scanned yet: the catalog must NOT be called done.
    assert index._queue.qsize() == 2
    index._maybe_finish_backfill()
    assert store.state()["backfill_done"] == "0"

    first = index._queue.get(timeout=1)
    batch, _wake = index.coalesce(first)
    index._batch_active = True
    index.process_dirty(batch)
    index._batch_active = False
    index._queue.put(indexer._WAKE)
    batch, wake = index.coalesce(index._queue.get(timeout=1))
    assert wake is True
    index.reconcile()

    state = indexer.index_state(root)
    assert state["total"] == 2 and state["scanned"] == 2
    assert state["backfill_done"] == "1"
    assert state["state"] == "ready"
    assert len(service.list_assets(root, service.Query())["rows"]) == 2


def test_backfill_never_finishes_on_a_reset_denominator(tmp_path, monkeypatch) -> None:
    root = config_root(monkeypatch, tmp_path)
    session(root, SESSION, write_rows("w1", 1.0, written(root, "keep.txt")))
    indexer.rebuild_now(root)
    store = LibraryStore(root)
    index = indexer.LibraryIndexer(root)

    with store.write() as connection:
        store.set_state(connection, **{"sessions_total": "0", "backfill_done": "0"})
    index._maybe_finish_backfill()
    assert store.state()["backfill_done"] == "0"

    # An EMPTY sessions directory may finish on 0: a fresh install is done.
    (tmp_path / "empty").mkdir()
    empty = config_root(monkeypatch, tmp_path / "empty")
    LibraryStore(empty).ensure_schema()
    indexer.LibraryIndexer(empty)._maybe_finish_backfill()
    assert LibraryStore(empty).state()["backfill_done"] == "1"


def test_a_fresh_database_is_wal_after_first_use(tmp_path, monkeypatch) -> None:
    """WAL is set at bootstrap; the connection pragma must not be per-connect."""
    import sqlite3

    root = config_root(monkeypatch, tmp_path)
    LibraryStore(root).ensure_schema()
    with sqlite3.connect(root / "library" / "library.sqlite3") as raw:
        assert raw.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    MetadataStore(root).ensure_schema()
    with sqlite3.connect(root / "library" / "library.sqlite3") as raw:
        assert raw.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_a_sessions_dir_with_only_housekeeping_files_is_ready(tmp_path, monkeypatch) -> None:
    """R4-2: a non-session file beside zero journals is a finished empty index."""
    root = config_root(monkeypatch, tmp_path)
    sessions = root / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    (sessions / "last_cleanup.json").write_text("{}")

    index = indexer.LibraryIndexer(root)
    index.reconcile()

    state = indexer.index_state(root)
    assert state["backfill_done"] == "1", "nothing is scannable, so nothing is owed"
    assert state["total"] == 0 and state["state"] == "ready"
    # The idle cadence too: 60 s forever was the visible symptom.
    assert index._idle_timeout() == indexer.RECONCILE_IDLE_S


# ---------------------------------------------------------------------------
# R3: the indexer thread gives way to a desktop first paint
# ---------------------------------------------------------------------------


def _big_session(root: Path, count: int = 400) -> None:
    rows: list[dict[str, Any]] = []
    for number in range(count):
        rows.extend(write_rows(f"w{number}", float(number), written(root, f"f{number}.txt")))
    session(root, SESSION, rows)


def _batch(root: Path) -> int:
    """One watcher batch as ``_run`` runs it: writer taken, schema ensured."""
    index = indexer.LibraryIndexer(root)
    assert indexer._acquire_writer(root)
    index.store.ensure_schema()
    try:
        return index.process_dirty([SESSION])
    finally:
        indexer._release_writer(root)


def _library(root: Path, home: Path) -> list[str]:
    """Every listed asset, with the root-dependent parts (its absolute path and
    the path-derived asset id) normalised so two roots compare."""
    frame = service.list_assets(root, service.Query(limit=1000))
    rows = []
    for row in frame["rows"]:
        row = {key: value for key, value in row.items() if key != "id"}
        # Cold read-path preview extraction applies a 15 ms wall-clock cap when
        # ``idx_previews`` has not been populated yet, so the prefix of rows
        # receiving ephemeral snippets varies with host load; normalize those
        # transient fields so we compare the persisted index itself.
        if isinstance(row.get("preview"), dict):
            row["preview"] = {**row["preview"], "snippet": None, "meta": None}
        rows.append(json.dumps(row, sort_keys=True).replace(str(home), "<root>"))
    return sorted(rows)


def _held(fn: Any, *, stale: bool = False) -> tuple[float, Any]:
    """Run ``fn`` in a worker while a paint hold (another conversation's open)
    is live on a real event loop; returns (wall seconds, result)."""
    import asyncio

    from local_operator.session import transcript_index as ti

    async def go() -> tuple[float, Any]:
        release = ti.hold_paint("/synthetic-root", OTHER)
        if stale:
            ti._PAINT_HOLD_SINCE[ti._key("/synthetic-root", OTHER)] -= ti._YIELD_HOLD_STALE_S + 1
        try:
            started = time.monotonic()
            result = await asyncio.to_thread(fn)
            return time.monotonic() - started, result
        finally:
            release()

    try:
        return asyncio.run(go())
    finally:
        ti._reset_for_tests()


def test_a_batch_pauses_while_a_paint_hold_is_live_and_indexes_the_same(
    tmp_path, monkeypatch
) -> None:
    """The batch path yields (bounded by the budget) and the index it writes is
    identical to one built with no hold. Mutant: no yield -> it finishes in
    well under the 0.4 s budget it should have slept out."""
    from local_operator.session import transcript_index as ti

    monkeypatch.setattr(ti, "_YIELD_BUDGET_S", 0.4)
    slept: list[float] = []
    real_sleep = time.sleep

    def counting_sleep(seconds: float) -> None:
        slept.append(seconds)
        real_sleep(seconds)

    # Counted rather than timed: the batch's own wall time on a loaded host can
    # exceed the budget with no pause at all (it did, which is why).
    monkeypatch.setattr(time, "sleep", counting_sleep)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    root = config_root(monkeypatch, tmp_path / "a")
    _big_session(root)
    wall, scanned = _held(lambda: _batch(root))
    assert scanned == 1
    assert wall >= 0.4, f"the batch did not give way to the open ({wall:.3f} s)"
    assert len(slept) >= 20 and set(slept) == {ti._YIELD_SLICE_S}, slept[:5]
    held = _library(root, tmp_path / "a")
    slept.clear()

    # The control: the same journal under a sibling root, indexed with no hold.
    control_root = config_root(monkeypatch, tmp_path / "b")
    _big_session(control_root)
    assert _batch(control_root) == 1
    control = _library(control_root, tmp_path / "b")
    assert slept == [], "the unheld control paused"
    assert len(held) == 400 and held == control, "pausing changed the index"


class _CountedSleeps:
    """Stand-in for the ``time`` module INSIDE ``transcript_index`` only.

    WHY. These three tests pin how long the batch path yields to a paint hold.
    They used to time the whole batch against a hard-coded wall bound
    (``wall < 2.0``), which is a statement about the host, not the property: it
    read 3.9 s on a loaded CI runner (main job 136576331466) with no yield
    misbehaving at all. The property is "how much did the batch PAUSE", so we
    record every pause and run the pause budget on a fake clock: a pause
    advances the clock by exactly what it asked for, which makes the budget
    arithmetic exact (budget / slice sleeps) however slow the host is. Real
    sleeping also stops, so the tests are faster. Only ``monotonic`` and
    ``sleep`` are faked; every other ``time`` attribute is the real one.
    """

    def __init__(self) -> None:
        self.slept: list[float] = []
        self._offset = 0.0

    def monotonic(self) -> float:
        return time.monotonic() + self._offset

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self._offset += seconds

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


def _counted_sleeps(monkeypatch) -> _CountedSleeps:
    from local_operator.session import transcript_index as ti

    fake = _CountedSleeps()
    monkeypatch.setattr(ti, "time", fake)
    return fake


def test_a_leaked_hold_costs_one_batch_at_most_the_budget(tmp_path, monkeypatch) -> None:
    from local_operator.session import transcript_index as ti

    monkeypatch.setattr(ti, "_YIELD_BUDGET_S", 0.2)
    fake = _counted_sleeps(monkeypatch)
    root = config_root(monkeypatch, tmp_path)
    _big_session(root)
    _wall, scanned = _held(lambda: _batch(root))
    assert scanned == 1
    # It did yield (the hold was live) ...
    assert fake.slept and set(fake.slept) == {ti._YIELD_SLICE_S}, fake.slept[:5]
    # ... and a leaked hold cost the batch at most the budget: the pause loop
    # stops once the cumulative sleep reaches it, so at most budget/slice (+1
    # for the sleep that crosses the line) sleeps, never one per file.
    assert len(fake.slept) <= round(ti._YIELD_BUDGET_S / ti._YIELD_SLICE_S) + 1, len(fake.slept)


def test_a_stale_hold_is_not_yielded_to(tmp_path, monkeypatch) -> None:
    from local_operator.session import transcript_index as ti

    monkeypatch.setattr(ti, "_YIELD_BUDGET_S", 30.0)
    fake = _counted_sleeps(monkeypatch)
    root = config_root(monkeypatch, tmp_path)
    _big_session(root)
    _wall, scanned = _held(lambda: _batch(root), stale=True)
    assert scanned == 1 and fake.slept == [], "a stale hold was yielded to"


def test_a_synchronous_rebuild_never_pauses(tmp_path, monkeypatch) -> None:
    """``rebuild`` (CLI, tests) and the request-path ledger reads run with no
    yield installed. Mutant: the ledger pauses by default -> 30 s budget."""
    from local_operator.session import transcript_index as ti

    monkeypatch.setattr(ti, "_YIELD_BUDGET_S", 30.0)
    fake = _counted_sleeps(monkeypatch)
    root = config_root(monkeypatch, tmp_path)
    _big_session(root)
    _wall, scanned = _held(lambda: indexer.LibraryIndexer(root).rebuild())
    assert scanned == 1 and fake.slept == [], "a synchronous rebuild paused"


def test_reconcile_over_a_replaced_index_heals_without_a_warning(
    tmp_path, monkeypatch, caplog
) -> None:
    """The reconciler must not report a recoverable, expected state as a failure.

    CI 40812326996 failed an entrypoint test whose only sin was asserting that
    the CLI writes nothing to stderr: a library worker leaked by an earlier test
    woke on its 60 s reconcile tick against a file whose derived schema was gone
    and logged ``library: periodic reconcile failed`` with a traceback. The
    tick's job in that state is to re-run the migration and carry on — the index
    is derived and empty is a valid answer — so anything at WARNING here is a
    regression, not a cosmetic difference.
    """
    root = config_root(monkeypatch, tmp_path)
    first = written(root, "first.txt")
    session(root, SESSION, write_rows("w1", 1.0, first))
    indexer.rebuild_now(root)
    assert names(root) == {"first.txt"}

    # ``names`` reads through ``service.list_assets``, which lazily STARTS this
    # root's indexer: two daemon threads that open their own connections for
    # their startup reconcile and sweeps. Left running they raced the unlink
    # below (full-suite run 48509505357: one of them still held a handle on the
    # old file while this thread re-created it, and the reconcile under test
    # answered ``database disk image is malformed``). That race is a product
    # defect with its own forced, single-threaded tests below; what THIS test
    # pins is the reconcile over a replaced file, so the workers are stopped
    # first. ``stop`` keeps the idle keeper connection, so the old file is still
    # held open and its ``-wal``/``-shm`` still outlive the unlink: the state a
    # live process meets, minus the scheduler.
    assert indexer.ensure_started(root).stop(
        timeout=30.0
    ), "the lazily started workers outlived stop"

    # The file the process verified is gone: the config root was cleared under a
    # live process, which is what the failing shard's worker met.
    LibraryStore(root).path.unlink()

    # Only the reconcile is under test: the rebuild above may already have said
    # something about this host (an absent watchdog downgrades the watcher).
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="local_operator.library"):
        indexer.LibraryIndexer(root).reconcile()

    # Scoped to THIS thread: the reconcile runs synchronously here, so a record
    # from it is ours, while a worker or plugin thread from another test is not
    # evidence about this call. Real stderr is proven end-to-end by the
    # entrypoint test in CI and by the harness in the PR description, which is
    # where a `capsys` assertion would have to live to mean anything.
    noisy = [
        record
        for record in caplog.records
        if record.levelno >= logging.WARNING and record.thread == threading.get_ident()
    ]
    assert noisy == [], [record.getMessage() for record in noisy]
    # ...and it healed rather than merely keeping quiet: the recreated file is
    # migrated, which is what the next scan writes into.
    with LibraryStore(root).read() as connection:
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    assert "idx_sessions" in tables and "idx_state" in tables


def _siblings(root: Path) -> dict[str, int]:
    """Inode per ``-wal``/``-shm`` beside the database (absent ones left out)."""
    database = LibraryStore(root).path
    found = {}
    for suffix in ("-wal", "-shm"):
        sibling = Path(f"{database}{suffix}")
        if sibling.exists():
            found[suffix] = sibling.stat().st_ino
    return found


@pytest.mark.parametrize("first_toucher", ["derived", "authoritative"])
def test_a_replaced_index_does_not_inherit_the_old_files_wal_index(
    tmp_path, monkeypatch, first_toucher
) -> None:
    """A handle still open on the removed file must not share the new file's WAL state.

    The forced form of full-suite run 48509505357 (``database disk image is
    malformed`` out of ``LibraryStore._ensure_schema``), with no thread and no
    sleep: ``old`` stands in for the worker connection that was mid-flight when
    the file was removed. RED before ``drop_foreign_siblings``: the old file's
    ``-shm`` outlives the unlink because ``old`` holds it, the bootstrap of the
    recreated file adopts it by name, and the commit through ``old`` rewrites the
    wal-index the new file reads its own WAL with.

    Both bootstraps switch the file to WAL, so both are driven as the first
    connection to the recreated file: the derived index (the reconcile, which is
    what the failing run was in) and the authoritative store.
    """
    root = config_root(monkeypatch, tmp_path)
    first = written(root, "first.txt")
    session(root, SESSION, write_rows("w1", 1.0, first))
    indexer.rebuild_now(root)
    store = LibraryStore(root)
    old = sqlite3.connect(store.path, timeout=5.0)
    try:
        # One completed read attaches ``old`` to the old file's ``-wal``/``-shm``.
        assert old.execute("SELECT count(*) FROM idx_sessions").fetchone() == (1,)
        before = _siblings(root)
        assert set(before) == {"-wal", "-shm"}, "the old file must be in WAL mode with both open"

        store.path.unlink()
        assert _siblings(root) == before, "an open handle keeps both siblings past the unlink"

        if first_toucher == "authoritative":
            assert MetadataStore(root).ensure_schema() is True
        indexer.LibraryIndexer(root).reconcile()

        # The write the in-flight worker would have finished with. It belongs to
        # the unlinked file and must stay there.
        old.execute("BEGIN IMMEDIATE")
        old.execute("INSERT INTO idx_state(key, value) VALUES('written_through_old', '1')")
        old.commit()
        # ...and the old handle still reads ITS file, not the empty new one.
        assert old.execute("SELECT count(*) FROM idx_sessions").fetchone() == (1,)

        with LibraryStore(root).read() as connection:
            assert [tuple(row) for row in connection.execute("PRAGMA integrity_check")] == [("ok",)]
            leaked = connection.execute(
                "SELECT 1 FROM idx_state WHERE key = 'written_through_old'"
            ).fetchone()
            assert leaked is None, "a commit on the removed file reached the new one"
            # A fresh derived index: the removed file's session is not in it.
            assert connection.execute("SELECT count(*) FROM idx_sessions").fetchone()[0] == 0
        # The next tick over the healed file is an ordinary one.
        indexer.LibraryIndexer(root).reconcile()
        after = _siblings(root)
        assert after.get("-shm") != before["-shm"], "the new file adopted the old file's wal-index"
    finally:
        old.close()


def test_a_bootstrap_over_a_live_wal_database_keeps_its_uncheckpointed_rows(
    tmp_path, monkeypatch
) -> None:
    """The sibling guard must never unlink a WAL that still holds committed rows.

    Negative control for ``drop_foreign_siblings``: a database that IS in WAL
    mode, with a committed row that exists only in its ``-wal``, goes through
    both bootstraps again (what a second process, or this one after its cached
    verdict was discarded, does on its first connect). Mutant: unlink whenever
    siblings exist -> the row is gone and both inodes change.
    """
    root = config_root(monkeypatch, tmp_path)
    first = written(root, "first.txt")
    session(root, SESSION, write_rows("w1", 1.0, first))
    indexer.rebuild_now(root)
    store = LibraryStore(root)
    # ``holder`` keeps the file open so no close checkpoints the WAL away, and
    # the writer never auto-checkpoints: the row below lives in ``-wal`` alone.
    holder = sqlite3.connect(store.path, timeout=5.0)
    writer = sqlite3.connect(store.path, timeout=5.0)
    try:
        holder.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("INSERT INTO idx_state(key, value) VALUES('only_in_the_wal', '1')")
        writer.commit()
        writer.close()
        main_only = sqlite3.connect(f"file:{store.path}?immutable=1", uri=True)
        try:
            # ``immutable`` reads the main file and ignores the WAL: the proof
            # that losing the WAL would lose the row.
            assert (
                main_only.execute(
                    "SELECT 1 FROM idx_state WHERE key = 'only_in_the_wal'"
                ).fetchone()
                is None
            ), "the row was checkpointed: this proves nothing"
        finally:
            main_only.close()
        before = _siblings(root)
        assert set(before) == {"-wal", "-shm"}

        # Forget both verdicts, as a fresh process would start: the next connect
        # runs each bootstrap, guard included, against the live WAL database.
        LibraryStore._ready_paths.discard(store._key)
        MetadataStore._ready_paths.discard(MetadataStore(root)._key)
        assert MetadataStore(root).ensure_schema() is True
        assert LibraryStore(root).ensure_schema() is True

        assert _siblings(root) == before, "a live database's siblings were replaced"
        with LibraryStore(root).read() as connection:
            kept = connection.execute(
                "SELECT value FROM idx_state WHERE key = 'only_in_the_wal'"
            ).fetchone()
        assert kept is not None and kept[0] == "1"
        assert names(root) == {"first.txt"}
    finally:
        holder.close()


def test_a_switch_that_lands_before_the_lock_keeps_its_wal(tmp_path, monkeypatch) -> None:
    """The answer that licenses the unlink is the one read UNDER the exclusive lock.

    Forced interleave, no thread and no sleep: the bootstrap's first, unlocked
    look at a fresh file says "not WAL"; before it takes the lock, another
    connection completes the switch and commits a row that lives only in the
    ``-wal``. The siblings are now live and belong to THIS file. Mutant: unlink
    on the first answer (no lock, no second look) -> the row is gone.
    """
    root = config_root(monkeypatch, tmp_path)
    store = LibraryStore(root)
    store.path.parent.mkdir(parents=True)
    real_mode = library_metadata._journal_mode
    peers: list[sqlite3.Connection] = []
    seen: list[str] = []

    def _mode_then_a_peer_switches(connection: sqlite3.Connection) -> str:
        answer = real_mode(connection)
        seen.append(answer)
        if len(seen) == 1:
            # Kept open so no close checkpoints the WAL away, and never
            # auto-checkpointing: the row below exists in ``-wal`` alone.
            peer = sqlite3.connect(store.path, timeout=5.0)
            peers.append(peer)
            peer.execute("PRAGMA journal_mode=WAL")
            peer.execute("PRAGMA wal_autocheckpoint=0")
            peer.execute("CREATE TABLE peer_only(value TEXT)")
            peer.execute("INSERT INTO peer_only(value) VALUES('only_in_the_wal')")
            peer.commit()
        return answer

    monkeypatch.setattr(library_metadata, "_journal_mode", _mode_then_a_peer_switches)
    try:
        assert MetadataStore(root).ensure_schema() is True
        # The interleave happened as written: stale first answer, then the truth.
        assert seen[:2] == ["delete", "wal"], seen
        live = _siblings(root)
        assert set(live) == {"-wal", "-shm"}
        (peer,) = peers
        # The peer's own handle would read its row from an unlinked WAL too, so
        # the proof is a connection that finds the siblings by name, now.
        fresh = sqlite3.connect(store.path, timeout=5.0)
        try:
            assert fresh.execute("SELECT value FROM peer_only").fetchall() == [("only_in_the_wal",)]
        finally:
            fresh.close()
        # ...and the peer still appends to the file every other connection reads.
        peer.execute("INSERT INTO peer_only(value) VALUES('after')")
        peer.commit()
        assert _siblings(root) == live
        with LibraryStore(root).read() as connection:
            assert connection.execute("SELECT count(*) FROM peer_only").fetchone()[0] == 2
    finally:
        for peer in peers:
            peer.close()


def test_a_dropped_derived_table_is_migrated_rather_than_reported(
    tmp_path, monkeypatch, caplog
) -> None:
    """A table missing from the OPEN file is a migration to run, not an error.

    Round 1 (R1-1) moved the readiness verdict from a ``stat`` of the path to a
    probe of the connection about to be read, which tightens this case too: the
    derived table can vanish under a live process (a version move in another
    process, a partial restore, a manual ``DROP``) and the next read now
    re-creates it in the same call instead of raising.
    """
    root = config_root(monkeypatch, tmp_path)
    store = LibraryStore(root)
    assert store.ensure_schema()
    raw = sqlite3.connect(store.path)
    try:
        raw.execute("DROP TABLE idx_sessions")
        raw.commit()
    finally:
        raw.close()

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="local_operator.library"):
        indexer.LibraryIndexer(root).reconcile()

    noisy = [
        record
        for record in caplog.records
        if record.levelno >= logging.WARNING and record.thread == threading.get_ident()
    ]
    assert noisy == [], [record.getMessage() for record in noisy]
    assert LibraryStore(root).sessions() == {}


def test_a_missing_derived_table_is_one_actionable_line_not_a_traceback(
    tmp_path, monkeypatch, caplog
) -> None:
    """An unmigrated index must say which table and which migration, on one line.

    Not silence: a store whose derived schema is absent is a real condition a
    user can hit, and the warning has to name what is missing and what creates
    it. Not a traceback either: thirty frames ending in ``IndexUnavailable`` is
    what the CLI's stderr saw in CI, and it tells nobody which table to
    recreate.

    This pins the FORMATTER's contract for the residual window, not the common
    path: since round 1 the store heals a missing table from the open handle
    (above), so the only way this reaches the worker is a cross-process race —
    another connection dropping the derived tables mid version-move after this
    one's probe passed. Provoking that window deterministically would need a
    mock, so the typed error the store raises is constructed directly and the
    CONTRAST is asserted too: every other failure must keep its traceback.
    """
    root = config_root(monkeypatch, tmp_path)
    store = LibraryStore(root)
    assert store.ensure_schema()

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="local_operator.library.indexer"):
        indexer._log_worker_failure(
            "periodic reconcile failed", IndexUnavailable("no such table: idx_sessions"), store
        )
        indexer._log_worker_failure(
            "periodic reconcile failed", IndexUnavailable("database disk image is malformed"), store
        )
        indexer._log_worker_failure("periodic reconcile failed", RuntimeError("boom"), store)

    missing = caplog.records[0]
    assert missing.levelno == logging.WARNING
    assert missing.exc_info is None, "a missing derived table is not an unexpected failure"
    message = missing.getMessage()
    assert message.startswith("library: periodic reconcile failed")
    assert "idx_sessions" in message
    assert str(store.path) in message
    assert "LibraryStore.ensure_schema" in message and "derived schema v" in message

    # Nothing silenced: a damaged file and an unknown error still say so, with
    # the traceback that makes them diagnosable.
    damaged, unexpected = caplog.records[1], caplog.records[2]
    assert damaged.exc_info is not None
    assert unexpected.exc_info is not None


def test_a_periodic_reconcile_over_a_broken_index_still_warns(
    tmp_path, monkeypatch, caplog
) -> None:
    """The WORKER still reaches the warning from a real file, not just the formatter.

    The test above pins the formatter's contract by constructing the typed error,
    because the store heals a table it finds missing from the handle it opens.
    That leaves one arm unexercised: nothing proved the worker's own
    ``periodic reconcile failed`` branch still fires against a file that is
    genuinely broken, which is the arm that contaminated another test's captured
    stderr in CI.

    So this test breaks the file the way a live process meets one — a config root
    restored from somewhere else, or another connection moving the derived schema
    while this worker is parked on its timer — and drives ``_run``: the reconcile
    raises out of a real SQLite handle, the handler logs, and the loop survives
    the failure. ``idx_occurrences`` is the table dropped, never ``idx_sessions``:
    the latter is the schema sentinel, so dropping it makes the next read migrate
    the file instead of failing (see ``test_a_dropped_derived_table_is_migrated…``).
    """
    import shutil

    root = config_root(monkeypatch, tmp_path)
    directory = session(root, SESSION, write_rows("w1", 1.0, written(root, "keep.txt")))
    indexer.rebuild_now(root)

    index = indexer.LibraryIndexer(root)
    ticks: list[int] = []

    def the_file_changes_under_the_worker() -> None:
        """Stand in for the observer: the session and a derived table both go."""
        shutil.rmtree(directory)
        raw = sqlite3.connect(index.store.path)
        try:
            raw.execute("DROP TABLE idx_occurrences")
            raw.commit()
        finally:
            raw.close()
        index.observer_failed = True

    def idle() -> float:
        # No clock anywhere: the idle arm is taken on the FIRST wait and the
        # SECOND tick parks the worker, so exactly one periodic reconcile runs.
        ticks.append(1)
        if len(ticks) > 1:
            index._stop.set()
        return 0.0

    monkeypatch.setattr(index, "_start_observer", the_file_changes_under_the_worker)
    monkeypatch.setattr(index, "_idle_timeout", idle)
    # Not this test's subject, and a real thumb worker would need its own reap.
    monkeypatch.setattr(index, "_start_thumb_worker", lambda: None)

    caplog.clear()
    try:
        with caplog.at_level(logging.WARNING, logger="local_operator.library.indexer"):
            index._run()
    finally:
        index.stop()

    failures = [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING
        and record.getMessage().startswith("library: periodic reconcile failed")
    ]
    assert len(failures) == 1, [record.getMessage() for record in caplog.records]
    failure = failures[0]
    assert failure.exc_info is None, "a missing derived table is not a traceback"
    message = failure.getMessage()
    assert "idx_occurrences" in message
    assert str(index.store.path) in message

    # The failure the worker logged is the product's typed refusal, raised by the
    # store, not an arbitrary exception the worker happened to catch.
    with pytest.raises(IndexUnavailable, match="no such table: idx_occurrences"):
        index.reconcile()


def _catalog_rows(root: Path) -> dict[str, Any]:
    """Every derived row with its rowid and ``indexed_at``: a rewrite moves one."""
    connection = sqlite3.connect(root / "library" / "library.sqlite3")
    try:
        return {
            "occurrences": connection.execute(
                "SELECT rowid, * FROM idx_occurrences ORDER BY asset_id, child_id"
            ).fetchall(),
            "assets": connection.execute(
                "SELECT rowid, * FROM idx_assets ORDER BY asset_id"
            ).fetchall(),
        }
    finally:
        connection.close()


def test_a_rescan_that_finds_nothing_new_rewrites_no_catalog_row(tmp_path, monkeypatch) -> None:
    """Regression (2026-11-10, ``lop serve`` ~1 GiB/min of disk writes).

    Every journal append rescans its session. The old write path deleted and
    re-inserted every occurrence of the session and re-upserted every asset it
    touched (bumping ``indexed_at``, which fired the FTS and facet-count
    triggers), so an append that recorded no file still rewrote the session's
    whole slice of the catalog. Now an append with no new file record leaves
    every occurrence and asset row byte-identical — same rowid, same
    ``indexed_at`` — and an append that adds one file writes only that asset.
    """
    root = config_root(monkeypatch, tmp_path)
    # An opening user line pins the derived session title, so the later chat
    # line cannot legitimately change ``session_titles``.
    rows: list[dict[str, Any]] = [user_row("u0", 0.5, "opening line")]
    for number in range(6):
        rows.extend(write_rows(f"w{number}", float(number + 1), written(root, f"f{number}.txt")))
    directory = session(root, SESSION, rows)
    indexer.rebuild_now(root)
    before = _catalog_rows(root)
    assert len(before["assets"]) == 6

    # A plain chat line: the journal moved, so the session is rescanned.
    with (directory / "transcript.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(user_row("u1", 10.0, "just talking")) + "\n")
    revision = LibraryStore(root).revision()
    index = indexer.LibraryIndexer(root)
    assert index.scan_session(SESSION) is True
    assert _catalog_rows(root) == before
    # Nothing a listing shows moved, so no listing cursor is invalidated.
    assert LibraryStore(root).revision() == revision

    # One new file: exactly one new asset row, the other six untouched.
    with (directory / "transcript.jsonl").open("a", encoding="utf-8") as handle:
        for row in write_rows("w9", 11.0, written(root, "new.txt")):
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    assert index.scan_session(SESSION) is True
    after = _catalog_rows(root)
    assert set(before["assets"]) < set(after["assets"])
    assert len(after["assets"]) == 7
    assert LibraryStore(root).revision() > revision
    assert set(before["occurrences"]) < set(after["occurrences"])
    assert names(root) == {f"f{number}.txt" for number in range(6)} | {"new.txt"}


@pytest.mark.parametrize("on_worker", [True, False])
def test_a_stopped_worker_leaves_reconcile_between_sessions(
    tmp_path, monkeypatch, on_worker: bool
) -> None:
    """``stop`` must interrupt a reconcile, but only on the worker it joins.

    WHY: ``stop`` joins the daemon threads for at most 5 s. A backfill over
    thousands of journals ran longer, so the worker outlived its owner's
    teardown and kept opening the database under a config dir the owner (a test)
    then deleted — the directory was recreated and a fresh WAL file opened beside
    live connections to the old one (SIGBUS in CI). The flag is honoured between
    sessions on the worker thread. A synchronous caller on its own thread keeps
    the old contract and runs the whole pass (the ``on_worker=False`` arm).
    """
    root = config_root(monkeypatch, tmp_path)
    for sid in (SESSION, OTHER, SECOND):
        session(root, sid, [user_row("u1", 1.0, "hello")])
    index = indexer.LibraryIndexer(root)
    index.store.ensure_schema()
    real_signature = indexer.library_index._signature
    stats: list[Path] = []

    def signature_then_stop(session_dir: Path) -> Any:
        stats.append(session_dir)
        # The stop lands mid-reconcile, after the first unit of work.
        index._stop.set()
        return real_signature(session_dir)

    monkeypatch.setattr(indexer.library_index, "_signature", signature_then_stop)
    monkeypatch.setattr(index, "_mark_dirty", lambda _sid: None)
    worker = threading.Thread(target=index.reconcile, name="library-indexer-under-test")
    if on_worker:
        # ``reconcile`` asks whether it runs on THIS indexer's worker.
        index._thread = worker
    worker.start()
    worker.join(10.0)
    assert not worker.is_alive()

    if on_worker:
        assert len(stats) == 1, "the worker kept stat'ing journals after stop"
        assert STATE_LAST_RECONCILE not in index.store.state(), "an interrupted pass wrote state"
    else:
        # Distinct dirs: the denominator count (``_scannable``) stats each again.
        assert len(set(stats)) == 3
        assert STATE_LAST_RECONCILE in index.store.state()
