"""The Library's background indexer: journal watch, incremental scan, thumbnails.

WHY A WORKER AND NOT A REQUEST PATH. The catalog used to be built inside the
list request: 620 journals scanned, 22,485 assets materialised and sorted in
Python (26.5 s cold on the operator's config). Every surface polls that route.
The index now lives in SQLite (see :mod:`local_operator.library.store`) and this
module is the only thing that writes it, so a list request is one indexed query.

WHAT DRIVES IT. ``watchdog`` watches ``<config>/sessions`` recursively. FSEvents
is the only mechanism on macOS that reports journal appends without polling, and
a hand-rolled ctypes shim for it was measured NOT to deliver events on this
machine while watchdog 6.0.0 did — hence a base dependency (inotify on Linux,
ReadDirectoryChangesW on Windows) rather than a bespoke binding per platform.
Events are COALESCED: one agent turn writes several journal lines, a subagent
fan-out writes hundreds of files, and each of those must become one scan, not
one scan per event.

WHEN IT IS NOT RUNNING. A first run (or a migration from the JSON index) starts
with ``backfill_done = 0`` and walks the visible sessions newest-first, one
transaction per session, so the grid fills from the top instead of showing an
empty page for half a minute. ``idx_sessions`` records each session's journal
signature, so a restart resumes instead of rescanning. If the observer cannot
start (no FSEvents, a missing directory) the worker falls back to a slow
reconcile: every 60 s while backfilling, every 6 h when idle. It never spins.

ONE WRITER. Reads and writes share the metadata database; every write here is a
short ``BEGIN IMMEDIATE`` transaction per session, and ``MetadataStore`` opens
its own connection per call, so the two never nest a connection inside another
transaction (that is how a writer deadlocks against itself).
"""

from __future__ import annotations

import logging
import os
import queue
import re
import sys
import threading
import time
import weakref
from collections import OrderedDict, deque
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Final, Generic, TypeVar

from local_operator import resume
from local_operator.library import identity
from local_operator.library import index as library_index
from local_operator.library import session_watch
from local_operator.library.metadata import MetadataStore
from local_operator.library.store import (
    SCHEMA_VERSION,
    STATE_BACKFILL_DONE,
    STATE_BUILT_AT,
    STATE_LAST_RECONCILE,
    STATE_SESSIONS_SCANNED,
    STATE_SESSIONS_TOTAL,
    IndexUnavailable,
    LibraryStore,
    release_keepers,
)
from local_operator.session_files import ledger
from local_operator.session_files import scan as files_scan
from local_operator.session_files import service as files_service

logger = logging.getLogger(__name__)

#: How long a burst keeps being absorbed after its first event. A journal
#: append arrives as several events within milliseconds; 0.5 s is enough for one
#: turn's writes to land while staying under a user's perception of "instant".
SETTLE_S: Final = 0.5
#: Hard cap on one coalescing window. A build that keeps writing (a long tool
#: call streaming output) must still be indexed while it runs.
MAX_COALESCE_S: Final = 2.0
#: Minimum per-session rescan cooldown on the background worker for sessions
#: that have already been indexed at least once. Prevents continuously streaming
#: transcripts or rapid volatile sidecar rewrites from rescanning the same
#: session on every 0.5–2 s coalescing tick, while keeping first-seen sessions,
#: synchronous ``scan_session`` / ``rebuild`` calls, and explicit ``wake()``
#: recovery immediate. Deferred sessions are re-checked automatically once the
#: cooldown expires so no final write is ever lost.
RESCAN_COOLDOWN_S: Final = 5.0
#: Reconcile cadence when the observer is unavailable, and when it is idle. A
#: timer shorter than the idle value is the spin this module exists to avoid.
RECONCILE_BACKFILL_S: Final = 60.0
RECONCILE_IDLE_S: Final = 6 * 3600.0
#: How often the Library's remote feeder re-reads the peer catalogue when this device
#: is in a network (remote files parity §5). Per pass it costs one catalogue read and
#: one owner listing per remote session whose ``mtime`` moved.
REMOTE_FEED_S: Final = 300.0
#: How often a READER-ONLY process retries the writer lock. One ``flock`` per
#: bound: cheap enough to be frequent, slow enough not to spin.
WRITER_RETRY_S: Final = 30.0

#: PACING. The worker is pure Python, so while it runs every other thread of the
#: server waits for the GIL. With a couple of dozen live conversations appending,
#: one batch ends as the next is due and it never stopped: ``scan_session`` was in
#: 148 of 151 stack dumps of a busy server. After each session the worker therefore
#: rests for this multiple of the CPU that session cost, which holds it to about
#: 1/(1+ratio) of one core (more only while a journal costs over
#: ``REST_MAX_S / REST_RATIO`` CPU seconds by itself). Proportional, not a fixed
#: delay, so a small batch still lands at once and a backfill still finishes (in
#: about four times its CPU). Appends that arrive during a rest coalesce into the
#: next batch, so the rest also removes scans instead of only delaying them.
REST_RATIO: Final = 3.0
#: The longest single rest: one huge journal must not park the queue behind it.
REST_MAX_S: Final = 1.0

#: Thumbnails: the same 480 px WebP the request path used to produce inline,
#: moved off it. Quality 82 is the value the route shipped with.
THUMB_MAX_WIDTH: Final = 480
THUMB_QUALITY: Final = 82

#: One indexer per resolved config root. Keyed on the resolved path so two
#: spellings of one config share one worker (and one observer).
_INSTANCES: dict[str, "LibraryIndexer"] = {}
_INSTANCES_LOCK = threading.Lock()

#: Every indexer with a started worker, whether or not it came through
#: :func:`ensure_started`. WEAK on purpose: this set is a lifetime handle for
#: :func:`reset_for_tests`, never an owner — a stopped instance the caller drops
#: must stay collectable, and a strong set here would keep every worker of the
#: process (and its observer, its SQLite handles) alive.
#:
#: WHY IT IS NOT ``_INSTANCES``. The cache is keyed by config root and only holds
#: what :func:`ensure_started` built, so a worker a test started directly with
#: ``LibraryIndexer(root).start()`` was invisible to the reset and outlived its
#: test. It then kept reconciling a deleted ``tmp_path``, and its warning landed
#: in whichever test was capturing stderr at that moment (the CLI entrypoint test
#: that asserts an empty stderr was the one that caught it).
_LIVE: weakref.WeakSet["LibraryIndexer"] = weakref.WeakSet()

#: One writer per config root ACROSS PROCESSES. The desktop server, a TUI
#: session and a measurement harness can all reach the same config, and three
#: workers would race on the same SQLite file, three observers would each queue
#: the same session, and the thumbnail queue would generate the same WebP three
#: times. Readers are unaffected: any process may read the database.
_WRITERS: dict[str, "_ProcessLock"] = {}


class _ProcessLock:
    """An exclusive advisory lock on ``<config>/cache/library/indexer.lock``.

    ``flock`` on POSIX, ``msvcrt.locking`` on Windows — both are released by the
    kernel when the process dies, which is the property that matters: a crashed
    indexer must never leave a lock that blocks the next run forever. The lock
    file is created, never truncated to a meaningful body; its CONTENT is not
    the lock.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fd: int | None = None

    def acquire(self) -> bool:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        except OSError:
            return False
        try:
            if os.name == "nt":  # pragma: no cover - Windows only
                import msvcrt

                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False
        self._fd = fd
        return True

    def release(self) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            if os.name == "nt":  # pragma: no cover - Windows only
                import msvcrt

                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            logger.debug("library: indexer lock release failed", exc_info=True)
        finally:
            os.close(fd)


def _acquire_writer(config_dir: str | Path) -> bool:
    """Become (or confirm being) this config's single writer. Never blocks."""
    key = str(Path(config_dir).resolve())
    with _INSTANCES_LOCK:
        if key in _WRITERS:
            # Already ours in this process: a second fd would be a second lock
            # and the tests' synchronous rebuild would deadlock against its own
            # worker.
            return True
        lock = _ProcessLock(Path(key) / "cache" / "library" / "indexer.lock")
        if not lock.acquire():
            return False
        _WRITERS[key] = lock
        return True


def _release_writer(config_dir: str | Path) -> None:
    key = str(Path(config_dir).resolve())
    with _INSTANCES_LOCK:
        lock = _WRITERS.pop(key, None)
    if lock is not None:
        lock.release()


def writer_available(config_dir: str | Path) -> bool:
    """Whether this process may write the index (read-only when another owns it)."""
    return str(Path(config_dir).resolve()) in _WRITERS


def ensure_started(config_dir: str | Path) -> "LibraryIndexer":
    """Start (or return) the indexer for a config root. Idempotent, never raises.

    Called from the server lifespan and lazily from :func:`service.list_assets`,
    so the TUI and the phone portal get an index too. A failure to start is
    logged and reported by the returned object's :attr:`running` flag rather
    than raised: an index that cannot start must not break the app that owns
    the journal.
    """
    key = str(Path(config_dir).resolve())
    with _INSTANCES_LOCK:
        instance = _INSTANCES.get(key)
        if instance is None:
            instance = LibraryIndexer(Path(key))
            _INSTANCES[key] = instance
    instance.start()
    return instance


def is_running(config_dir: str | Path) -> bool:
    """Whether this process already runs an indexer for ``config_dir``.

    The server lifespan asks BEFORE :func:`ensure_started` so its teardown stops
    only an indexer that boot started, never one a lazy read or a caller owns.
    """
    key = str(Path(config_dir).resolve())
    with _INSTANCES_LOCK:
        instance = _INSTANCES.get(key)
    return instance is not None and instance.running


def stop_started(instance: "LibraryIndexer") -> bool:
    """Stop an indexer :func:`ensure_started` returned and forget it.

    WHY IT EXISTS: the worker threads are daemons, so an in-process owner that
    exits (a server lifespan, every ``with TestClient(app)``) otherwise leaves
    them running against a config dir that may then be deleted — the database
    layer recreates the directory and opens a fresh WAL file beside the old
    file's live connections (a SIGBUS in CI). Evicting the cache entry lets the
    next boot of the same root start a fresh instance, and the held idle
    connection for THIS root's database is closed too, leaving other roots'.
    Returns :meth:`LibraryIndexer.stop`'s ``stopped_cleanly``.
    """
    stopped_cleanly = instance.stop()
    with _INSTANCES_LOCK:
        if _INSTANCES.get(str(instance.config_dir)) is instance:
            del _INSTANCES[str(instance.config_dir)]
    release_keepers(Path(instance.store._key))
    return stopped_cleanly


def reset_for_tests() -> None:
    """Stop every indexer this process started, cached or not. Tests own the lifetime."""
    with _INSTANCES_LOCK:
        # ``dict.fromkeys`` dedupes by identity (the class defines no ``__eq__``):
        # an ``ensure_started`` instance is in BOTH the cache and the live set,
        # and stopping it twice would be a second ``join`` for no reason.
        targets = dict.fromkeys([*_INSTANCES.values(), *_LIVE])
        _INSTANCES.clear()
        _LIVE.clear()
    for instance in targets:
        instance.stop()
    # The held idle connections belong to the process, not an indexer; a test's
    # temporary index must not stay open into the next test.
    release_keepers()


def _titles(
    entry: dict[str, Any], session_id: str, title: str
) -> list[tuple[str, str | None, list[dict[str, Any]], str]]:
    """``(child_id, label, records, title)`` for a parent entry and its children."""
    groups: list[tuple[str, str | None, list[dict[str, Any]], str]] = [
        ("", None, entry.get("entries") or [], title)
    ]
    children = entry.get("children")
    if isinstance(children, dict):
        for child_id, child in children.items():
            if isinstance(child, dict):
                groups.append(
                    (str(child_id), child.get("label"), child.get("entries") or [], title)
                )
    return groups


def _occurrence_rows(
    session_id: str,
    entry: dict[str, Any],
    title: str,
    *,
    realpath_cache: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Flatten one scanned session (parent + proven children) into index rows.

    Each row carries the RECORD fragments the aggregate merges (name, size,
    dimensions, content type) as well as the occurrence identity. Without them a
    session's removal could not recompute an asset's fields from its remaining
    occurrences, and an asset seen in two sessions would keep whichever name it
    happened to be indexed with.
    """
    rows: list[dict[str, Any]] = []
    cache = {} if realpath_cache is None else realpath_cache
    for child_id, label, records, group_title in _titles(entry, session_id, title):
        for record in records:
            if not isinstance(record, dict):
                continue
            path = record.get("path")
            digest = record.get("digest")
            try:
                key = identity.key_for(path, digest, realpath_cache=cache)
            except ValueError:
                # A record with neither path nor digest cannot be identified;
                # ``_build_assets`` skipped those too.
                continue
            rows.append(
                {
                    "asset_id": identity.asset_id(key),
                    "key": key,
                    "session_id": session_id,
                    "title": group_title,
                    "child_id": child_id,
                    "label": str(label) if label else None,
                    "origin": str(record.get("origin") or "mentioned"),
                    "tool": str(record.get("tool") or ""),
                    "intent": str(record["intent"]) if record.get("intent") else None,
                    "first_ts": float(record.get("first_ts") or 0.0),
                    "last_ts": float(record.get("last_ts") or 0.0),
                    "first_seq": int(record.get("first_seq") or 0),
                    "last_seq": int(record.get("last_seq") or 0),
                    "touches": int(record.get("touches") or 1),
                    "highlighted": 1 if record.get("highlighted") else 0,
                    "name": str(record.get("name") or ""),
                    "path": str(path) if path else None,
                    "kind": str(record.get("kind") or "other"),
                    "content_type": record.get("content_type"),
                    "size_bytes": record.get("size"),
                    "width": record.get("width"),
                    "height": record.get("height"),
                    "duration_s": record.get("duration_s"),
                }
            )
    return rows


def _scannable(config_dir: Path, visible: Iterable[tuple[str, float, str, bool]]) -> int:
    """How many visible sessions actually have a journal to scan.

    The denominator, not the discovered count: a session DIRECTORY with no
    ``transcript.jsonl`` (a draft, or the empty dir a desktop session pool leaves
    behind) can never produce a checkpoint, so counting it would hold
    ``backfill_done`` at 0 and leave the UI on "scanning" forever — measured on
    the operator's config, where ``sessions/000000000000`` is an empty dir.
    """
    return sum(
        1
        for session_id, _mtime, _title, _flag in visible
        if library_index._signature(config_dir / "sessions" / session_id) is not None
    )


def _roster_key(session_dir: Path) -> str:
    """Structural identity of the parent's roster sidecar, stored in the checkpoint.

    A roster-only edit adds or retracts whole child journals without touching
    the parent transcript, so the journal signature cannot see it. Keyed ONLY
    on the structural child-identity digest (never raw file size, mtime, or
    inode) so volatile generation/usage/progress rewrites match the stored
    checkpoint and avoid redundant ``_session_entry`` rescans.
    """
    signature = library_index._roster_signature(session_dir)
    if not signature:
        return ""
    return str(signature.get("digest") or "")


#: Session-root filenames whose edits affect the Library index.
#:
#: Everything ``library/index.py`` and ``LibraryIndexer.scan_session`` read
#: lives directly inside ``sessions/<sid>/``: the transcript (plain or
#: compressed ``transcript.jsonl.*``), the subagent roster sidecar, the stored
#: title sidecar, the session origin marker, and the desktop cwd marker.
#: Filtering watchdog events to these depth-2 filenames (and depth-1 session
#: directories) keeps recursive FSEvents activity inside ``scratchpad/**``,
#: ``.git/**``, ``node_modules/**``, build trees, and non-indexed sidecars from
#: waking the indexer thread and contending for the GIL.
_INDEXED_SESSION_FILES: Final = frozenset(
    {
        library_index.ROSTER_SIDECAR,
        resume.TITLE_SIDECAR_NAME,
        "origin.json",
        "desktop.json",
    }
)


def _is_indexed_session_file(filename: str) -> bool:
    """Whether a direct child filename under ``sessions/<sid>/`` can move the Library index."""
    return (
        filename == "transcript.jsonl"
        or filename.startswith("transcript.jsonl.")
        or filename in _INDEXED_SESSION_FILES
    )


class _JournalHandler:
    """Map relevant filesystem events under ``sessions/`` to a session id.

    A duck-typed ``watchdog`` handler: subclassing ``FileSystemEventHandler``
    would bind the import to this module even when no observer ever starts, and
    the fallback path must work on a host where watchdog is unavailable.
    """

    def __init__(self, root: Path, on_session: Any) -> None:
        self.root = root
        self.on_session = on_session

    def dispatch(self, event: Any) -> None:
        self.on_any_event(event)

    def on_any_event(self, event: Any) -> None:
        session_id = self.session_id(event.src_path)
        if session_id is None:
            # Atomic ``os.replace(tmp, final)`` emits a move event whose
            # ``src_path`` is a hidden temp file and ``dest_path`` is the
            # indexed target (e.g. ``title.json``, ``subagent-roster.v1.json``,
            # ``transcript.jsonl.zst``).
            dest = getattr(event, "dest_path", None)
            if isinstance(dest, str) and dest:
                session_id = self.session_id(dest)
        if session_id is not None:
            self.on_session(session_id)

    def session_id(self, raw: str) -> str | None:
        try:
            relative = Path(raw).relative_to(self.root)
        except (ValueError, OSError):
            return None
        depth = len(relative.parts)
        if depth == 0 or depth >= 3:
            # Everything indexed lives at depth 1 (session dir) or depth 2
            # (indexed session-root file). Drop depth >= 3 immediately so
            # ``scratchpad/**``, ``.git/**``, ``node_modules/**``, etc. never
            # wake the indexer or stat the filesystem.
            return None
        candidate = relative.parts[0]
        if depth == 1:
            # A plain FILE directly in ``sessions/`` is not a session —
            # but a path that no longer EXISTS is: the removal event for a
            # deleted conversation arrives after the directory is gone, and
            # ``is_dir()`` being false there is exactly the case that must
            # still be queued, or the session's assets stay in the Library
            # until the 6 h reconcile.
            path = self.root / candidate
            if not path.is_dir() and path.exists():
                return None
            return candidate
        # depth == 2: only indexed session-root files can change the Library.
        if not _is_indexed_session_file(relative.parts[1]):
            return None
        return candidate


#: Queue sentinel that asks the worker to reconcile NOW. Recovery resets
#: ``backfill_done`` after the worker may already be parked on its 6 h idle
#: timeout, and a rebuilt index that only starts refilling on the next timer tick
#: leaves the Library empty for hours. It is a string so the queue stays
#: ``Queue[str]``, and ``_run`` answers it before ``process_dirty`` so the
#: sentinel can never be mistaken for a session id.
_WAKE: Final = "\x00library-wake"

#: A derived table name out of SQLite's own ``no such table`` message.
_MISSING_DERIVED_TABLE: Final = re.compile(r"no such table: (idx_[A-Za-z0-9_]+)")


def _log_worker_failure(headline: str, error: BaseException, store: LibraryStore) -> None:
    """Report a worker failure: one actionable line, or a traceback when earned.

    WHY NOT ``exc_info`` FOR EVERYTHING. The reconciler can legitimately meet a
    file whose derived schema is absent — a database replaced under a live
    process, a config directory recreated beneath it, a cache restored from
    somewhere else. That state is recoverable and has exactly one thing to do
    about it, but a traceback ending in ``IndexUnavailable: no such table:
    idx_sessions`` names neither the file nor the migration, and it reached the
    CLI's stderr as if the process had failed (CI shard 40812326996: an
    entrypoint test asserted nothing was written to stderr while a leaked worker
    reconciled an unmigrated file). Naming the table, the file and the migration
    that creates it is what makes the warning actionable; everything else (a
    torn page, a lapsed lock, an I/O error) is genuinely unexpected and keeps
    its traceback. The level stays WARNING either way: a broken store must not
    become silent.
    """
    missing = _MISSING_DERIVED_TABLE.search(str(error))
    if missing is None or not isinstance(error, IndexUnavailable):
        logger.warning("library: %s", headline, exc_info=True)
        return
    logger.warning(
        "library: %s \u2014 derived table %s is missing from %s, so its schema has not "
        "been migrated; it is created by the derived-index migration "
        "(LibraryStore.ensure_schema, derived schema v%d), which the next read on "
        "this file re-runs. Indexing for this file stays off until it succeeds.",
        headline,
        missing.group(1),
        store.path,
        SCHEMA_VERSION,
    )


_T = TypeVar("_T")


class _DequeQueue(Generic[_T]):
    """Thread-safe deque with front-priority insertion and ``Queue``-compatible probes."""

    def __init__(self, cond: threading.Condition) -> None:
        self._cond = cond
        self._items: deque[_T] = deque()

    def put(self, item: _T, *, priority: bool = False) -> None:
        with self._cond:
            if priority:
                self._items.appendleft(item)
            else:
                self._items.append(item)
            self._cond.notify()

    def pop_nowait_locked(self) -> _T:
        return self._items.popleft()

    def qsize(self) -> int:
        with self._cond:
            return len(self._items)

    def empty(self) -> bool:
        with self._cond:
            return not self._items

    def __len__(self) -> int:
        return self.qsize()


class LibraryIndexer:
    """One background worker per config root. Use :func:`ensure_started`."""

    def __init__(
        self,
        config_dir: str | Path,
        *,
        home: str | None = None,
        rescan_cooldown_s: float | None = None,
    ) -> None:
        self.config_dir = Path(config_dir)
        self.home = home or str(Path.home())
        self._rescan_cooldown_s = rescan_cooldown_s
        self.store = LibraryStore(self.config_dir)
        self._queue: queue.Queue[str] = queue.Queue()
        self._media_cond = threading.Condition()
        self._thumb_queue: _DequeQueue[tuple[str, int]] = _DequeQueue(self._media_cond)
        self._preview_queue: _DequeQueue[str] = _DequeQueue(self._media_cond)
        #: ``(asset_id, width)`` already queued: a grid asks for the same tile on
        #: every poll and the queue must not grow by one entry per request.
        self._thumb_pending: set[tuple[str, int]] = set()
        self._preview_pending: set[str] = set()
        self._thumb_pending_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._thumb_thread: threading.Thread | None = None
        #: True for the duration of one ``process_dirty`` batch. A finish check
        #: reads the checkpoint table, which has no row yet for a session the
        #: batch has not reached, so without this it could mark a half-built
        #: catalog done between two scans.
        self._batch_active = False
        self._observer: Any = None
        self._cwd_cache: OrderedDict[str, str] = OrderedDict()
        #: Bounded LRU of ``session_id -> monotonic time`` last checked/scanned
        #: by the background worker, paired with ``_deferred_dirty`` (sessions
        #: skipped due to cooldown and awaiting their ready deadline).
        self._last_scanned_at: OrderedDict[str, float] = OrderedDict()
        self._deferred_dirty: dict[str, float] = {}
        self._last_scan_was_indexed = False
        self._batch_realpath_cache: dict[str, str] | None = None
        self._batch_deny: Any = None
        self._deny: Any = None
        # Reentrant: ``start`` holds it while calling ``_start_thumb_worker``,
        # which takes it again to stay race-free with a takeover.
        self._lock = threading.RLock()
        #: Set when the observer could not start; drives the slow reconcile.
        self.observer_failed = False
        #: One fallback warning per indexer, not one per failed session add.
        self._watch_warned = False
        #: Guard orphan thumbnail pruning to at most once per idle reconcile pass.
        self._pruned_thumbs_once = False

    # -- lifecycle ----------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Start the worker (and the thumbnail worker). Idempotent.

        The writer lock is taken HERE, on the caller's thread, not inside the
        worker: a caller that must know whether this process owns the index (the
        server, a diagnostic, a test) cannot race the thread's first instruction.
        A process that loses the race still starts its threads — they read the
        database and retry the lock on the idle cadence.
        """
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            if not _acquire_writer(self.config_dir):
                logger.info("library: another process owns the index; reader only")
            self._stop.clear()
            # Registered BEFORE the threads start: from here on this instance can
            # spawn a worker, and a reset that raced the start would otherwise
            # leave that worker running with nothing left to stop it.
            with _INSTANCES_LOCK:
                _LIVE.add(self)
            self._thread = threading.Thread(target=self._run, name="library-indexer", daemon=True)
            self._thread.start()
            # NO thumbnail worker without the writer lock. It WRITES
            # ``idx_thumbnails`` and decodes every image; a reader-only process
            # that ran it would break the single-writer rule and duplicate the
            # owner's work on the same files.
            self._start_thumb_worker()

    def _start_thumb_worker(self) -> None:
        """Start the thumbnail thread once, and only while this process is writer."""
        with self._lock:
            if not writer_available(self.config_dir):
                return
            if self._thumb_thread is not None and self._thumb_thread.is_alive():
                return
            self._thumb_thread = threading.Thread(
                target=self._run_thumbnails, name="library-thumbs", daemon=True
            )
            self._thumb_thread.start()

    def stop(self, timeout: float = 5.0) -> bool:
        """Ask both workers to stop and wait for them; return whether they did.

        Returns ``stopped_cleanly``: ``True`` only when neither worker thread is
        alive after the join. WHY A RESULT: the join is bounded (a worker stuck
        in a long unit of work must not hold a shutdown forever) but it used to
        be silent, so a worker that outlived the bound looked exactly like a
        clean stop while it could still write ``-wal``/``-shm``/db files under
        the config root. A caller that is about to delete or reuse that root
        (the server lifespan, a test's ``rmtree``) needs to know the root is
        not yet quiet. The remaining teardown (observer, writer lock, registry)
        still runs either way: a stuck worker is reported, never allowed to
        wedge the exit, and the daemon threads cannot outlive the process.
        """
        self._stop.set()
        # Unblock both queue waits without inventing work.
        self._queue.put("")
        with self._media_cond:
            self._media_cond.notify_all()
        survivors: list[str] = []
        for thread in (self._thread, self._thumb_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout)
                if thread.is_alive():
                    survivors.append(thread.name)
        if survivors:
            logger.warning(
                "library: %s still running %.1f s after stop; it may write under %s",
                " and ".join(survivors),
                timeout,
                self.config_dir,
            )
        self._stop_observer()
        # Another process may now take over. The lock is also released by the
        # kernel on exit, which is why a crashed run cannot wedge the next one.
        _release_writer(self.config_dir)
        # Stopped is not live: leaving it in the set would make the next reset
        # join threads that are already gone (harmless) and, worse, imply this
        # instance still owns work.
        with _INSTANCES_LOCK:
            _LIVE.discard(self)
        return not survivors

    def _stop_observer(self) -> None:
        observer = self._observer
        self._observer = None
        if observer is None:
            return
        try:
            observer.stop()
            observer.join(timeout=2.0)
        except Exception:  # noqa: BLE001 - a stuck observer must not block exit
            logger.debug("library: observer shutdown failed", exc_info=True)

    # -- thread body --------------------------------------------------------

    def _run(self) -> None:
        serve_qos = sys.modules.get("local_operator.server.serve_qos")
        promote = getattr(serve_qos, "prioritize_worker_thread", None)
        if callable(promote):
            promote()
        try:
            self.store.ensure_schema()
        except Exception:  # noqa: BLE001 - an unavailable index must not kill the app
            logger.warning("library: index schema unavailable; indexing off", exc_info=True)
            return
        self._deny = files_service.make_deny(self.config_dir)
        while not self._stop.is_set() and not _acquire_writer(self.config_dir):
            # Another process owns the writer. Keep serving READS from the
            # database and retry on a SHORT bound — one flock syscall, no path
            # scan. Waiting the 6 h idle cadence left this process stale for its
            # whole life after a desktop restart raced a TUI session.
            logger.info("library: another process owns the index; reader only")
            self._stop.wait(WRITER_RETRY_S)
        if self._stop.is_set():
            return
        # We own it now: the thumbnail worker belongs to the writer.
        self._start_thumb_worker()
        try:
            self.reconcile()
        except Exception as error:  # noqa: BLE001 - a first reconcile is best effort
            _log_worker_failure("initial reconcile failed", error, self.store)
        if self._stop.is_set():
            # Stopped mid-reconcile: an observer started now would outlive the
            # ``stop`` that already ran its teardown.
            return
        self._start_observer()
        # One-time safe compaction of legacy pure-derived stubs in authoritative
        # ``assets``; chunked with short yields and stop-aware so it never stalls
        # startup or normal requests.
        try:
            removed = MetadataStore(self.config_dir).compact_derived_stubs(stop_event=self._stop)
            if removed:
                logger.info("library: compacted %d orphaned derived metadata stubs", removed)
        except Exception:  # noqa: BLE001 - compaction is best-effort hygiene
            logger.debug("library: derived stub compaction failed", exc_info=True)
        if self._stop.is_set():
            self._stop_observer()
            return
        # Kick off the startup preview sweep AFTER initial reconcile and a short
        # settle delay so cold startup reads never race or contend with bulk
        # background preview writes.
        if not self._stop.wait(0.25):
            try:
                for asset_id in self.store.preview_candidates(limit=200):
                    if self._stop.is_set():
                        break
                    self._queue_preview(asset_id)
            except Exception:  # noqa: BLE001 - previews are cosmetic
                logger.debug("library: preview sweep failed", exc_info=True)
        try:
            while not self._stop.is_set():
                due_deferred = self._pop_due_deferred()
                if due_deferred:
                    self._batch_active = True
                    try:
                        self.process_dirty(due_deferred)
                    except Exception as error:  # noqa: BLE001 - keep worker alive
                        _log_worker_failure("session batch failed", error, self.store)
                    finally:
                        self._batch_active = False
                    try:
                        self._maybe_finish_backfill()
                    except Exception:  # noqa: BLE001 - keep the worker alive
                        logger.warning("library: finish check failed", exc_info=True)
                    continue
                idle_timeout = self._idle_timeout()
                deferred_wait = self._next_deferred_wait()
                wait_timeout = (
                    idle_timeout if deferred_wait is None else min(idle_timeout, deferred_wait)
                )
                try:
                    first = self._queue.get(timeout=wait_timeout)
                except queue.Empty:
                    if self._stop.is_set():
                        break
                    if deferred_wait is not None and deferred_wait < idle_timeout:
                        # Woke for a cooldown-deferred session, not the idle reconcile.
                        continue
                    try:
                        self.reconcile()
                    except Exception as error:  # noqa: BLE001 - keep the worker alive
                        _log_worker_failure("periodic reconcile failed", error, self.store)
                    continue
                if self._stop.is_set() or not first:
                    continue
                batch, wake = self.coalesce(first)
                if wake:
                    # Explicit wake/recovery bypasses any per-session rescan cooldown.
                    # Merge deferred sessions BEFORE clearing so title/roster-only
                    # changes (not detected by transcript-only ``reconcile()``) are
                    # never lost.
                    self._last_scanned_at.clear()
                    batch.update(self._deferred_dirty)
                    self._deferred_dirty.clear()
                else:
                    batch.update(self._pop_due_deferred())
                self._batch_active = True
                try:
                    self.process_dirty(batch)
                except Exception as error:  # noqa: BLE001 - one bad session must not stop the index
                    _log_worker_failure("session batch failed", error, self.store)
                finally:
                    self._batch_active = False
                if not wake:
                    # The batch may have been the last work owed; finish here so
                    # the UI leaves "building" without waiting for a timer.
                    try:
                        self._maybe_finish_backfill()
                    except Exception:  # noqa: BLE001 - keep the worker alive
                        logger.warning("library: finish check failed", exc_info=True)
                if wake:
                    # A recovery or an explicit kick wants the backfill to start
                    # now rather than on the next 6 h tick. Reconcile AFTER the
                    # batch so the sessions it scanned keep their rows.
                    try:
                        self.reconcile()
                    except Exception:  # noqa: BLE001 - keep the worker alive
                        logger.warning("library: wake reconcile failed", exc_info=True)
        finally:
            self._stop_observer()

    def _interrupted(self) -> bool:
        """Whether THIS indexer's worker thread has been asked to stop.

        Scoped to the worker thread on purpose: ``stop`` exists to end the
        daemon before its owner tears the config dir down, so only the loop
        ``stop`` joins needs to bail out. A synchronous caller on its own thread
        (``reconcile`` from a test or a diagnostic) keeps running to completion
        and keeps its errors, whatever the flag says.
        """
        return self._stop.is_set() and threading.current_thread() is self._thread

    def wake(self) -> None:
        """Ask a parked worker to reconcile immediately. Never blocks."""
        self._queue.put(_WAKE)

    def _idle_timeout(self) -> float:
        """How long to wait before a reconcile. Never a spin, never a short poll."""
        try:
            done = self.store.state().get(STATE_BACKFILL_DONE, "0") == "1"
        except Exception:  # noqa: BLE001 - an unreadable state means "still building"
            done = False
        timeout = RECONCILE_IDLE_S if done else RECONCILE_BACKFILL_S
        try:
            from local_operator.network.store import list_networks

            if list_networks(self.config_dir):
                # Peers' sessions change without a local journal event to wake on, so
                # the remote feed (run by reconcile) needs its own cadence.
                return min(timeout, REMOTE_FEED_S)
        except Exception:  # noqa: BLE001 — no readable network store means no peers
            pass
        return timeout

    def _start_observer(self) -> None:
        root = self.config_dir / "sessions"
        if not root.is_dir():
            self.observer_failed = True
            logger.info("library: no sessions directory at %s; using slow reconcile", root)
            return
        if session_watch.supported():
            # LINUX NEVER WATCHES THE TREE RECURSIVELY. Recursive inotify is one
            # watch per directory, and scratchpads made that 126,757 watches in
            # one serve — the whole per-user budget (session_watch's docstring
            # has the measurement). The shallow watch covers every file this
            # index reads, from one close-on-exec fd.
            self._start_session_watch(root)
            return
        if session_watch.mac_supported():
            # MACOS NEVER USES RECURSIVE WATCHDOG FSEVENTS. watchdog's macOS
            # emitter runs ``os.walk()`` in ``generate_sub_moved_events`` over
            # moved directories inside ``sessions/*/scratchpad/**``, burning
            # thousands of GIL acquisitions inside ``lop serve``. The shallow
            # kqueue watch watches only ``sessions/`` + a bounded 64-session LRU
            # (<= 129 O_EVTONLY FDs) and never descends into ``scratchpad/``.
            self._start_mac_session_watch(root)
            return
        observer: Any = None
        try:
            from watchdog.observers import Observer

            # Duck-typed handler (``dispatch``/``on_any_event``): typed as Any so
            # this module does not import watchdog at module scope. A host
            # without the package still runs the app — it falls back to the
            # slow reconcile instead of failing to import the Library.
            handler: Any = _JournalHandler(root, self._mark_dirty)
            observer = Observer()
            observer.schedule(handler, str(root), recursive=True)
            observer.start()
            self._observer = observer
            self.observer_failed = False
        except Exception:  # noqa: BLE001 - fall back to the timer, never to a crash
            self.observer_failed = True
            if observer is not None:
                # A half-started observer still owns its OS handle; dropping the
                # reference without stop() leaked it for the process's life.
                try:
                    observer.stop()
                except Exception:  # noqa: BLE001 - best effort on a failed start
                    pass
            logger.warning(
                "library: journal watch unavailable; using slow reconcile", exc_info=True
            )

    def _start_mac_session_watch(self, root: Path) -> None:
        try:
            watch = session_watch.MacSessionWatch(
                root,
                self._mark_dirty,
                on_overflow=self.wake,
                on_failure=self._session_watch_failed,
            )
            watch.start()
        except Exception as error:  # noqa: BLE001 - fall back to the timer, never to a crash
            self._session_watch_failed(error)
            return
        self._observer = watch
        self.observer_failed = False

    def _start_session_watch(self, root: Path) -> None:
        # Construction is inside the try: it loads libc through ctypes, and a
        # host where that fails (no inotify symbols, a stripped container libc)
        # must fall back to the reconcile like the watchdog branch does. This
        # runs on the worker thread with no handler above it, so anything that
        # escaped here would end the worker, not just the watch.
        try:
            watch = session_watch.SessionDirWatch(
                root,
                self._mark_dirty,
                # Lost events: a reconcile re-reads every journal's signature.
                on_overflow=self.wake,
                on_failure=self._session_watch_failed,
            )
            watch.start()
        except Exception as error:  # noqa: BLE001 - fall back to the timer, never to a crash
            # ``start`` closes its inotify fd and wake pipe on every failure
            # path, late ones included, so nothing it took is held.
            self._session_watch_failed(error)
            return
        self._observer = watch
        self.observer_failed = False

    def _session_watch_failed(self, error: Exception) -> None:
        """Fall back to the timed reconcile, saying so ONCE per indexer.

        Budget exhaustion is the case this exists for: the old recursive watch
        hit ENOSPC silently and kept squatting on what it had taken. Here the
        watch has already released every descriptor, and one warning names the
        limit and the remedy; repeating it per session would only flood the log
        of a host that is already short on watches.

        ``observer_failed`` is set LAST, in ``finally``: readers (status
        surfaces, and the tests that wait on it before inspecting the log)
        treat the flag as "the failure is fully reported". Setting it first
        let a reader on another thread see the flag while the warning was
        still being built (``budget_limit`` runs inside its arguments), and
        read a log with no warning in it. ``finally`` keeps the flag set on
        the already-warned early return and if logging itself raises.
        """
        try:
            if self._watch_warned:
                return
            self._watch_warned = True
            code = getattr(error, "errno", None)
            if code in session_watch.BUDGET_ERRNOS:
                logger.warning(
                    "library: inotify limit reached (%s); journal watch off, using the timed "
                    "reconcile. Raise %s, or find the holder with `lop mobile doctor`.",
                    error,
                    session_watch.budget_limit(code),
                )
            else:
                # A non-OSError is a bug or a broken libc, not a budget: keep its
                # traceback (an OSError's message already says everything).
                logger.warning(
                    "library: journal watch stopped (%s); using the timed reconcile",
                    error,
                    exc_info=None if isinstance(error, OSError) else error,
                )
        finally:
            self.observer_failed = True

    def _mark_dirty(self, session_id: str) -> None:
        if session_id:
            self._queue.put(session_id)

    # -- coalescing ---------------------------------------------------------

    def coalesce(self, first: str) -> tuple[set[str], bool]:
        """Absorb a burst into one batch: settle ~0.5 s, never longer than 2 s.

        Returns ``(dirty_session_ids, wake)``. The wake sentinel is DROPPED here,
        not added to the batch: it is not a session id, and letting it through
        meant ``scan_session`` scanned a session called ``\x00library-wake`` and
        the reconcile the recovery asked for never ran.

        Exposed (rather than inlined in the loop) because that is the unit the
        tests exercise: OS events are not reproducible in CI, the dirty-set
        contract is.
        """
        dirty: set[str] = set()
        wake = first == _WAKE
        if first and not wake:
            dirty.add(first)
        if wake:
            # Nothing to settle: the caller wants a reconcile, not a batch.
            return dirty, True
        start = time.monotonic()
        settle = start + SETTLE_S
        hard = start + MAX_COALESCE_S
        while True:
            now = time.monotonic()
            if now >= hard or self._stop.is_set():
                break
            if now < settle:
                timeout = min(settle, hard) - now
                try:
                    item = self._queue.get(timeout=timeout)
                except queue.Empty:
                    continue
                if item == _WAKE:
                    wake = True
                elif item:
                    dirty.add(item)
                continue
            # The settle window has passed: take whatever is already queued and
            # stop, so one session's arrival does not delay the batch forever.
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item == _WAKE:
                wake = True
            elif item:
                dirty.add(item)
        return dirty, wake

    # -- scanning -----------------------------------------------------------

    def process_dirty(self, session_ids: Iterable[str]) -> int:
        """Scan every dirty session once. Returns how many were rescanned.

        A watcher batch gives way to a desktop first paint: while any open
        holds its paint (``transcript_index.hold_paint``), the ledger pauses
        between journal lines in 2 ms slices, at most
        ``transcript_index._YIELD_BUDGET_S`` per batch (R3; the why and the
        measurement are on ``transcript_index.yield_to_any_open``). Only here:
        :meth:`rebuild` (the CLI's and the tests' synchronous path) and every
        request-path ledger read run unpaused. :meth:`reconcile` (the startup
        backfill, the idle-timeout pass and the wake reconcile after a batch) is
        not an exception: it only stats journals and queues the moved ids, which
        are then scanned HERE, paused.

        The worker thread also RESTS between sessions (:data:`REST_RATIO`). No
        ledger lock and no write transaction is held while it does, so a reader
        never waits on a rest. A synchronous caller on its own thread is not
        paced: it is waiting for the result.
        """
        # Deferred: the index module graph costs ~0.4 s to import, and the
        # Library's readers (the TUI, the phone portal) load this module without
        # ever running a batch. A daemon that serves opens has it loaded already.
        from local_operator.session import transcript_index

        scanned = 0
        self._batch_realpath_cache = {}
        # Fresh per-batch denylist memo: cuts repeated realpath() churn across
        # mentions inside a 487 MB transcript scan to O(1) while guaranteeing
        # symlink changes between batches are always re-checked.
        batch_memo: dict[str, bool] = {}
        self._batch_deny = files_service.make_deny(self.config_dir, memo=batch_memo)
        open_yield = transcript_index.yield_to_any_open()
        on_worker = threading.current_thread() is self._thread

        def _cooperative_yield() -> None:
            open_yield()
            if on_worker and not self._stop.is_set():
                time.sleep(0.001)

        token = ledger.YIELD_TO.set(open_yield)
        coop_token = files_scan.COOPERATIVE_YIELD.set(_cooperative_yield)
        cooldown = self._rescan_cooldown() if on_worker else 0.0
        try:
            for session_id in session_ids:
                if self._stop.is_set():
                    break
                if cooldown > 0.0:
                    last = self._last_scanned_at.get(session_id)
                    if last is not None:
                        now = time.monotonic()
                        if now - last < cooldown:
                            self._deferred_dirty[session_id] = last + cooldown
                            continue
                started = time.thread_time()
                self._last_scan_was_indexed = False
                did_scan = False
                try:
                    did_scan = self.scan_session(session_id)
                    if did_scan:
                        scanned += 1
                except Exception:  # noqa: BLE001 - one session cannot poison the batch
                    logger.warning("library: scan failed for %s", session_id, exc_info=True)
                if on_worker:
                    if did_scan or self._last_scan_was_indexed:
                        self._mark_recently_indexed(session_id, time.monotonic())
                    else:
                        self._deferred_dirty.pop(session_id, None)
                self._rest(time.thread_time() - started)
        finally:
            self._batch_realpath_cache = None
            self._batch_deny = None
            files_scan.COOPERATIVE_YIELD.reset(coop_token)
            ledger.YIELD_TO.reset(token)
        return scanned

    def _rescan_cooldown(self) -> float:
        value = RESCAN_COOLDOWN_S if self._rescan_cooldown_s is None else self._rescan_cooldown_s
        return max(0.0, float(value))

    def _mark_recently_indexed(self, session_id: str, now: float) -> None:
        self._deferred_dirty.pop(session_id, None)
        self._last_scanned_at[session_id] = now
        self._last_scanned_at.move_to_end(session_id)
        while len(self._last_scanned_at) > self._CWD_CACHE_MAX_ENTRIES:
            self._last_scanned_at.popitem(last=False)

    def _pop_due_deferred(self) -> list[str]:
        if not self._deferred_dirty:
            return []
        now = time.monotonic()
        due = [sid for sid, ready_at in self._deferred_dirty.items() if ready_at <= now]
        for sid in due:
            self._deferred_dirty.pop(sid, None)
        return due

    def _next_deferred_wait(self) -> float | None:
        if not self._deferred_dirty:
            return None
        return max(0.0, min(self._deferred_dirty.values()) - time.monotonic())

    def _rest(self, spent_s: float) -> None:
        """Give the GIL back for a multiple of the CPU just used; ``stop`` ends it."""
        if threading.current_thread() is self._thread:
            self._stop.wait(min(spent_s * REST_RATIO, REST_MAX_S))

    _CWD_CACHE_MAX_ENTRIES: Final[int] = 2048

    def _cwd(self, session_id: str, session_dir: Path) -> str:
        """Cached per-session cwd: the registry fallback costs ~20 ms a call."""
        cached = self._cwd_cache.get(session_id)
        if cached is not None:
            self._cwd_cache.move_to_end(session_id)
            return cached
        cwd = files_service.session_cwd(self.config_dir, session_id, session_dir)
        self._cwd_cache[session_id] = cwd
        self._cwd_cache.move_to_end(session_id)
        while len(self._cwd_cache) > self._CWD_CACHE_MAX_ENTRIES:
            self._cwd_cache.popitem(last=False)
        return cwd

    def _forget(self, session_id: str) -> None:
        """Drop one session's contributions, including its share of the totals.

        ``sessions_total`` is set by reconcile, so without the decrement here a
        delete left ``scan`` reporting 2/2 with one session gone — a progress
        readout that never completes until the next reconcile.
        """
        self._last_scanned_at.pop(session_id, None)
        self._deferred_dirty.pop(session_id, None)
        # The existence check must come BEFORE ``forget_session``: that call
        # deletes the checkpoint row, so the old "did it exist?" query inside the
        # same transaction always answered no and the counter never moved.
        existed = self.store.session(session_id) is not None
        with self.store.write() as connection:
            affected = self.store.forget_session(connection, session_id)
            if existed:
                connection.execute("DELETE FROM idx_sessions WHERE session_id = ?", (session_id,))
                connection.execute(
                    "UPDATE idx_state SET value = CAST(MAX(CAST(value AS INTEGER) - 1, 0) AS TEXT) "
                    "WHERE key = ?",
                    (STATE_SESSIONS_TOTAL,),
                )
            if not existed and not affected:
                # A top-level file under ``sessions/`` (``last_cleanup.json``)
                # maps to an id this index never knew. Nothing changed, so the
                # listing revision must not move and reset a paging cursor.
                return
            self.store.recompute_assets(connection, affected)
            self.store.bump_revision(connection)

    def scan_session(self, session_id: str) -> bool:
        """Index one session if its journal moved. Returns whether it was scanned."""
        if not writer_available(self.config_dir):
            # Single-writer rule, enforced at the WRITE boundary and not only by
            # the loop that calls this: a reader-only process may serve reads for
            # its whole life, and a direct scan must not slip a write past the
            # flock (the strengthened takeover test caught exactly that).
            logger.debug("library: scan skipped for %s; another process owns the index", session_id)
            return False
        session_dir = self.config_dir / "sessions" / session_id
        if not session_dir.is_dir():
            self._forget(session_id)
            return False
        signature = library_index._signature(session_dir)
        if signature is None:
            # A draft directory with no journal yet: nothing to index, and it is
            # not an error the next pass should retry every 60 s.
            return False
        known = self.store.session(session_id)
        title_key = self._stored_title(session_dir)
        roster_key = _roster_key(session_dir)
        if known is not None and known.get("complete") and self._same_signature(known, signature):
            # The journal did not move, but the LIST is filtered and searched by
            # conversation title and a child journal is only reachable through
            # the parent roster, so both are part of the checkpoint: a
            # ``/rename`` and a roster-only membership edit trigger no append.
            if str(known.get("title_key") or "") != title_key:
                self._refresh_title(session_id, title_key)
            if str(known.get("roster_key") or "") == roster_key:
                self._last_scan_was_indexed = True
                return False
        if not resume.is_user_session(session_dir):
            # A SUBAGENT'S OWN DIRECTORY IS NOT A LIBRARY SESSION. The watcher
            # reports every journal under ``sessions/``, and a child's files belong
            # to its parent's entry (``_session_entry`` walks the proven roster).
            # Indexing the child as well stored them twice, under the wrong
            # conversation, only for the next reconcile to forget the row and the
            # child's next append to add it again: half of a live server's rescans.
            # Same predicate as ``_visible_sessions``, so the two cannot disagree.
            # A row an older build left is not dropped here but by ``reconcile``,
            # which also rewrites the total ``_forget`` would wrongly decrement.
            return False
        entry, revision = library_index._session_entry(
            self.config_dir,
            session_id,
            session_dir,
            title=title_key,
            cwd=self._cwd(session_id, session_dir),
            home=self.home,
            deny=self._batch_deny or self._deny or files_service.make_deny(self.config_dir),
            budget_s=None,
        )
        if entry is None:
            self._forget(session_id)
            return False
        # The resolved label: the stored title, else the scan's opening line.
        title = str(entry.get("title") or "") or title_key or session_id
        rows = _occurrence_rows(session_id, entry, title, realpath_cache=self._batch_realpath_cache)
        assets = {row["asset_id"]: (row["key"], row["name"]) for row in rows if row["asset_id"]}
        with self.store.write() as connection:
            # Only the assets whose occurrence rows actually changed are
            # recomputed: a rescan that found the same records (a roster
            # sidecar replaced by a sibling's heartbeat, an append that touched
            # no file) must not rewrite the session's whole slice of the
            # catalog. See ``replace_session_occurrences`` for the measurement.
            affected = self.store.replace_session_occurrences(connection, session_id, rows)
            self.store.recompute_assets(connection, affected)
            self.store.record_session(
                connection,
                session_id,
                title=title,
                title_key=title_key,
                roster_key=roster_key,
                sig=signature,
                complete=bool(entry.get("complete")),
                revision=revision,
            )
            # The catalog revision is what tells a listing its cursor is stale
            # (``cursor_reset``), so it moves only when something a listing
            # shows moved: an asset row, a new session, its title or its
            # completeness (the scanned/total progress). A rescan that changed
            # none of those — the common case at ~2 rescans/s — keeps the
            # revision, sparing the idx_state write and a needless client
            # refetch, the same rule ``_forget`` applies to a no-op removal.
            listing_moved = (
                bool(affected)
                or known is None
                or bool(known.get("complete")) != bool(entry.get("complete"))
                or str(known.get("title") or "") != title
            )
            if listing_moved:
                revision = self.store.bump_revision(connection)
            else:
                revision = self.store._revision(connection)
        self._enqueue_thumbs(assets)
        if affected:
            self._enqueue_previews(affected)
        # The revision ``bump_revision`` returned, not a fresh read: that would
        # open another connection per session (623 of them on a cold backfill).
        logger.info(
            "library: indexed %s (%d records, %d assets, revision %d)",
            session_id,
            len(rows),
            len(affected),
            revision,
        )
        self._maybe_finish_backfill()
        self._last_scan_was_indexed = True
        return True

    def _refresh_title(self, session_id: str, title: str) -> None:
        with self.store.write() as connection:
            affected = self.store.refresh_session_title(connection, session_id, title)
            self.store.recompute_assets(connection, affected)
            self.store.bump_revision(connection)

    @staticmethod
    def _same_signature(known: dict[str, Any], signature: dict[str, Any]) -> bool:
        return library_index._sig_matches(
            {
                "size": known.get("sig_size"),
                "mtime": known.get("sig_mtime"),
                "inode": known.get("sig_inode"),
            },
            signature,
        )

    def _stored_title(self, session_dir: Path) -> str:
        """The title the user last saw, or ``""`` when nobody ever titled it.

        Empty, NOT the session id: ``_session_entry`` falls back to the scan's
        opening-line capture for an untitled session, which is the label the
        Library has always shown. Returning the id here made that fallback
        unreachable and every untitled conversation read as a hex string.
        """
        try:
            return resume.stored_session_title(session_dir) or ""
        except Exception:  # noqa: BLE001 - a title is a label, never a failure
            return ""

    # -- backfill and reconcile ---------------------------------------------

    def _maybe_finish_backfill(self) -> None:
        """Mark the build done ONLY when every scannable session has a checkpoint.

        Three separate ways this used to lie, all of them observed in QA:
        a recovery-reset denominator (0) read as "nothing owed"; a batch that
        was already queued made rows appear before their sessions were scanned;
        and a non-session file under ``sessions/`` kept ``sessions_dir_empty``
        false forever. So: an expected count derived the SAME way ``reconcile``
        writes it, a complete-checkpoint count against it, and no pending work.
        """
        state = self.store.state()
        if self._interrupted():
            # ``stop`` must return inside its join bound; a finish check is
            # recomputed by the next run, so skipping it loses nothing.
            return
        if state.get(STATE_BACKFILL_DONE) == "1":
            return
        if self.store.incomplete_sessions():
            return
        total = int(state.get(STATE_SESSIONS_TOTAL) or 0)
        if total == 0:
            # Recovery resets the denominator. Measurement, not "is the dir
            # empty": ``sessions/last_cleanup.json`` alone is a finished empty
            # index; forty journals with a 0 denominator are not (R4-2).
            total = _scannable(self.config_dir, library_index._visible_sessions(self.config_dir))
            if total:
                # ``reconcile`` writes the real count; until then this is unknown
                # and finishing would freeze a partial catalog as ready.
                return
        if self.store.complete_session_count() < total:
            # Work is queued or in flight: rows from a previous life are not a
            # finished build (QA Q-R4-1).
            return
        if self._batch_active or not self._queue.empty():
            return
        with self.store.write() as connection:
            self.store.set_state(
                connection,
                **{
                    STATE_BACKFILL_DONE: 1,
                    STATE_SESSIONS_SCANNED: self.store._count_sessions(connection, complete=True),
                    STATE_BUILT_AT: time.time(),
                },
            )
        self._drop_legacy_index()

    def _drop_legacy_index(self) -> None:
        """Delete the JSON catalog this module replaced. It is derived.

        Left behind it costs 11 MB and misleads anyone reading the config dir
        into thinking it is still the source; the log line records the reclaim.
        """
        cache = self.config_dir / "cache" / "library"
        freed = 0
        for name in (library_index.INDEX_FILENAME, f"{library_index.INDEX_FILENAME}.lock"):
            path = cache / name
            try:
                freed += path.stat().st_size
                path.unlink()
            except OSError:
                continue
        if freed:
            logger.info("library: removed the superseded JSON index (%.1f MB)", freed / 1e6)

    def reconcile(self) -> None:
        """Enumerate visible sessions, drop the vanished ones, queue the moved.

        Cheap when nothing changed: one session-store listing, one stat per
        visible journal, and no write unless the visible set or a signature
        actually moved.
        """
        visible = library_index._visible_sessions(self.config_dir)
        live = {row[0] for row in visible}
        known = self.store.sessions()
        # A PEER session's rows are the remote feeder's (``library/remote.py``): it has
        # no directory here by definition, so "not visible" must not forget it.
        vanished = {sid for sid, row in known.items() if not row.get("origin_device")} - live
        # THE STOP FLAG IS CHECKED BETWEEN SESSIONS: a backfill over thousands of
        # journals otherwise outran ``stop``'s 5 s join, and the daemon thread
        # kept writing into a config dir its owner (a test) was about to delete.
        # An interrupted reconcile writes nothing more; the next one redoes it.
        for session_id in vanished:
            if self._interrupted():
                return
            self._forget(session_id)
            self._cwd_cache.pop(session_id, None)
        from local_operator.session import transcript_index

        yield_to = transcript_index.yield_to_any_open()
        dirty = 0
        scannable = 0
        for session_id, _mtime, _title, _flag in visible:
            if self._interrupted():
                return
            yield_to()
            session_dir = self.config_dir / "sessions" / session_id
            signature = library_index._signature(session_dir)
            if signature is None:
                continue
            scannable += 1
            row = known.get(session_id)
            if row is not None and row.get("complete") and self._same_signature(row, signature):
                continue
            self._mark_dirty(session_id)
            dirty += 1
        if self._interrupted():
            return
        with self.store.write() as connection:
            self.store.set_state(
                connection,
                **{
                    STATE_SESSIONS_TOTAL: scannable,
                    STATE_LAST_RECONCILE: time.time(),
                },
            )
        # ALWAYS, not only for an empty config: a reconcile is what writes the
        # denominator, and a recovery that swapped the database while a batch was
        # scanning leaves ``backfill_done`` at 0 with every row already served
        # (QA Q-R4-1). The finish check needs the denominator this call just set.
        self._maybe_finish_backfill()
        try:
            from local_operator.library import remote as remote_feed

            remote_feed.feed(self)
        except Exception:  # noqa: BLE001 — the remote feed never fails a local reconcile
            logger.warning("library: remote feed failed", exc_info=True)
        if (
            not self._pruned_thumbs_once
            and dirty == 0
            and not self._interrupted()
            and self.store.state().get(STATE_BACKFILL_DONE) == "1"
        ):
            self._pruned_thumbs_once = True
            try:
                pruned = self.store.prune_orphan_thumbnails()
                if pruned:
                    logger.info("library: pruned %d orphan thumbnail cache file(s)", pruned)
            except Exception:  # noqa: BLE001 - cache pruning is cosmetic
                logger.debug("library: orphan thumbnail prune failed", exc_info=True)
        logger.debug(
            "library: reconciled %d visible sessions (%d dirty, %d removed)",
            len(visible),
            dirty,
            len(vanished),
        )

    # -- thumbnails & derived previews --------------------------------------

    def enqueue_thumbnail(
        self, asset_id: str, width: int = THUMB_MAX_WIDTH, *, priority: bool = True
    ) -> None:
        """Ask for one thumbnail at one width. Called from a read.

        Never blocks, and never queues the same ``(asset, width)`` twice: a grid
        renders the same tile on every poll, and an undeduplicated queue grew by
        one entry per request for the life of the process.
        """
        if not asset_id or not self.running or not writer_available(self.config_dir):
            return
        if self._thumb_thread is None:
            # Reader-only right now; the thread starts if we take the lock.
            return
        self._queue_thumb(asset_id, width, priority=priority)

    def _queue_thumb(self, asset_id: str, width: int, *, priority: bool = False) -> None:
        key = (asset_id, int(width))
        with self._thumb_pending_lock:
            if key in self._thumb_pending:
                return
            self._thumb_pending.add(key)
        self._thumb_queue.put(key, priority=priority)

    def enqueue_previews(self, asset_ids: Iterable[str], *, priority: bool = False) -> None:
        """Ask the background worker to populate ``idx_previews`` for ``asset_ids``."""
        if not self.running or not writer_available(self.config_dir):
            return
        if self._thumb_thread is None:
            return
        ids = [aid for aid in asset_ids if aid]
        if priority:
            # Push in reverse order so the first visible card pops first from left.
            ids.reverse()
        for asset_id in ids:
            self._queue_preview(asset_id, priority=priority)

    def _queue_preview(self, asset_id: str, *, priority: bool = False) -> None:
        if not asset_id:
            return
        with self._thumb_pending_lock:
            if asset_id in self._preview_pending:
                return
            self._preview_pending.add(asset_id)
        self._preview_queue.put(asset_id, priority=priority)

    def _enqueue_thumbs(self, assets: Iterable[str]) -> None:
        """Queue freshly indexed images at the card width; stale ones are skipped."""
        try:
            for asset_id, width in self.store.thumbnail_candidates(assets):
                self._queue_thumb(asset_id, width)
        except Exception:  # noqa: BLE001 - thumbnails are cosmetic
            logger.debug("library: thumbnail enqueue failed", exc_info=True)

    def _enqueue_previews(self, assets: Iterable[str]) -> None:
        """Queue freshly indexed previewable non-images for ``idx_previews``."""
        try:
            for asset_id in self.store.preview_candidates(assets):
                self._queue_preview(asset_id)
        except Exception:  # noqa: BLE001 - previews are cosmetic
            logger.debug("library: preview enqueue failed", exc_info=True)

    def _next_media_work(self, timeout: float = 60.0) -> tuple[str, str, int] | None:
        """Pop next thumbnail or preview task, prioritizing thumbnails & front nudges."""
        with self._media_cond:
            if not self._thumb_queue._items and not self._preview_queue._items:
                if self._stop.is_set():
                    return None
                self._media_cond.wait(timeout=timeout)
            if self._stop.is_set():
                return None
            if self._thumb_queue._items:
                asset_id, width = self._thumb_queue.pop_nowait_locked()
                return ("thumb", asset_id, width)
            if self._preview_queue._items:
                asset_id = self._preview_queue.pop_nowait_locked()
                return ("preview", asset_id, 0)
            return None

    def _run_thumbnails(self) -> None:
        serve_qos = sys.modules.get("local_operator.server.serve_qos")
        promote = getattr(serve_qos, "prioritize_worker_thread", None)
        if callable(promote):
            promote()
        # The startup sweep covers the CARD width only, kept images first: a
        # migration run must not spend its first minutes decoding the whole
        # image catalog before drawing anything. Any other width is generated on
        # demand when a surface asks for it.
        try:
            for asset_id, width in self.store.thumbnail_candidates(width=THUMB_MAX_WIDTH):
                if self._stop.is_set():
                    # Same join bound as the reconcile loop: no sweep past stop.
                    return
                self._queue_thumb(asset_id, width)
        except Exception:  # noqa: BLE001 - a startup miss is retried per session
            logger.debug("library: thumbnail sweep failed", exc_info=True)
        from local_operator.session import transcript_index

        yield_to = transcript_index.yield_to_any_open()
        deny = self._deny or files_service.make_deny(self.config_dir)
        while not self._stop.is_set():
            work = self._next_media_work(timeout=60.0)
            if work is None or self._stop.is_set():
                continue
            kind, asset_id, width = work
            if not asset_id:
                continue
            if kind == "thumb":
                with self._thumb_pending_lock:
                    self._thumb_pending.discard((asset_id, int(width)))
                if not writer_available(self.config_dir):
                    # Ownership moved (or was never ours): stop writing, keep reading.
                    continue
                yield_to()
                try:
                    self.store.ensure_thumbnail(asset_id, width=int(width), quality=THUMB_QUALITY)
                except Exception:  # noqa: BLE001 - one bad image must not stop the queue
                    logger.debug("library: thumbnail failed for %s", asset_id, exc_info=True)
            else:
                with self._thumb_pending_lock:
                    self._preview_pending.discard(asset_id)
                if not writer_available(self.config_dir):
                    continue
                yield_to()
                try:
                    self.store.ensure_preview(
                        asset_id, deny=deny, width=THUMB_MAX_WIDTH, quality=THUMB_QUALITY
                    )
                except Exception:  # noqa: BLE001 - one bad file must not stop the queue
                    logger.debug("library: preview failed for %s", asset_id, exc_info=True)

    # -- synchronous entry points -------------------------------------------

    def rebuild(self) -> int:
        """Index every visible session to completion, in the calling thread.

        The tests' and the CLI's entry point: no observer, no thread, and a
        return value that says how many sessions were actually rescanned. This
        is also what makes a partial backfill resumable — it skips every session
        whose checkpoint still matches its journal.
        """
        if not _acquire_writer(self.config_dir):
            logger.warning("library: rebuild skipped, another process owns the index")
            return 0
        self.store.ensure_schema()
        self._deny = files_service.make_deny(self.config_dir)
        visible = library_index._visible_sessions(self.config_dir)
        live = {row[0] for row in visible}
        for session_id in set(self.store.sessions()) - live:
            self._forget(session_id)
        # The denominator goes in FIRST: ``_maybe_finish_backfill`` runs after
        # every session, and with an unset total the first scan looked like a
        # finished backfill (0 owed) and froze ``sessions_scanned`` at 1.
        with self.store.write() as connection:
            self.store.set_state(
                connection, **{STATE_SESSIONS_TOTAL: _scannable(self.config_dir, visible)}
            )
        scanned = 0
        self._batch_realpath_cache = {}
        self._batch_deny = files_service.make_deny(self.config_dir, memo={})
        try:
            for session_id, _mtime, title, _flag in visible:
                session_dir = self.config_dir / "sessions" / session_id
                if library_index._signature(session_dir) is None:
                    continue
                if self.scan_session(session_id):
                    scanned += 1
        finally:
            self._batch_realpath_cache = None
            self._batch_deny = None
        self._maybe_finish_backfill()
        return scanned


def rebuild_now(config_dir: str | Path, *, home: str | None = None) -> int:
    """Build the index synchronously for a config root. Returns sessions scanned."""
    return LibraryIndexer(Path(config_dir), home=home).rebuild()


def index_state(config_dir: str | Path) -> dict[str, Any]:
    """``idx_state`` plus the two counters, for diagnostics and tests."""
    store = LibraryStore(config_dir)
    state = store.state()
    listing = store.listing_state()
    return {**state, "state": listing[0], "scanned": listing[1], "total": listing[2]}


def wait_until_idle(indexer: LibraryIndexer, timeout: float = 30.0) -> bool:
    """Block until the worker's queue is empty. Tests only; never on a request path."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if indexer._queue.empty() and not indexer._deferred_dirty:
            return True
        time.sleep(0.02)
    return False


__all__ = [
    "LibraryIndexer",
    "ensure_started",
    "index_state",
    "rebuild_now",
    "reset_for_tests",
    "writer_available",
    "wait_until_idle",
]
