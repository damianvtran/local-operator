"""The Library's Linux journal watch: one inotify fd, shallow watches only.

WHY THIS EXISTS (measured on node2, 2026-11-17). The indexer used to hand
``<config>/sessions`` to watchdog with ``recursive=True``. On Linux that is one
inotify watch per DIRECTORY under the tree, and a session directory is not
shallow: it carries ``scratchpad/`` with whole rigs, evidence trees and copied
checkouts. One ``lop serve`` held 126,757 of the user's 126,814 watches
(``fs.inotify.max_user_watches``); systemd and every other inotify user on the
host then failed with "No space left on device" (ENOSPC). The depth bought
nothing: :class:`~local_operator.library.indexer._JournalHandler` only ever
reads ``parts[0]`` of an event path — WHICH session moved — and everything the
index reads lives at a session's ROOT (the journal or its compressed archive,
the roster sidecar ``subagent-roster.v1.json``, the stored title inside the
journal). Subagent journals are sibling session directories under
``sessions/``, not nested ones. So the watch set this module keeps is exactly:

* ``sessions/`` itself, non-recursive — a session directory created, renamed
  or removed;
* each ``sessions/<id>/``, non-recursive — a journal append, a roster or
  sidecar replaced. ``scratchpad/`` and anything else below a session root is
  never watched.

That is ``1 + <number of sessions>`` watches (481 for 480 sessions) instead of
one per directory in every scratchpad (17,501 directories on the same host).

WHY NOT watchdog FOR THIS. watchdog cannot express "these N directories, each
shallow" cheaply: every ``Observer.schedule`` is its own emitter THREAD, and
under watchdog 6.0.0 (the floor ``pyproject.toml`` allows) its own inotify
INSTANCE too — 480 sessions would exceed ``fs.inotify.max_user_instances``
(128 by default) and fail with EMFILE. One fd and one reader thread is the
shape inotify itself offers, so this speaks it directly through ``ctypes``
(the three syscalls are in every Linux libc). macOS and Windows keep watchdog:
FSEvents and ReadDirectoryChangesW watch a tree as ONE kernel object, so
recursion costs them nothing.

WHY ``IN_CLOEXEC``. ``lop serve`` re-execs itself in place, and watchdog opens
its inotify fd with plain ``inotify_init()`` (no close-on-exec). The same
node2 process carried 20 inotify fds, 17 of them each holding a full recursive
watch of ``sessions/`` from an earlier image, with no thread left to read or
close them (``/proc/<pid>/fdinfo``: ``flags: 00``). Opening this fd with
``IN_CLOEXEC`` means an exec drops it, and its watches with it.

FAILURE IS A FALLBACK, NOT A CRASH. Any ``OSError`` while arming the watch —
``EMFILE`` from ``inotify_init1``, ``ENOSPC`` from ``inotify_add_watch`` when
the user's watch budget is spent — closes the fd (handing back every watch
taken so far, so a failed start does not keep squatting on the budget) and is
raised to the indexer, which falls back to its timed reconcile. The same
budget errors on a LATER per-session add (a new conversation while the host
is at its limit) tear the watch down and report through ``on_failure`` once.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import errno
import logging
import os
import select
import struct
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

logger = logging.getLogger(__name__)

# <sys/inotify.h>. Stable kernel ABI since 2.6.13 (IN_CLOEXEC/IN_NONBLOCK:
# 2.6.27), identical on every Linux architecture this ships to.
IN_MODIFY: Final = 0x00000002
IN_ATTRIB: Final = 0x00000004
IN_CLOSE_WRITE: Final = 0x00000008
IN_MOVED_FROM: Final = 0x00000040
IN_MOVED_TO: Final = 0x00000080
IN_CREATE: Final = 0x00000100
IN_DELETE: Final = 0x00000200
IN_DELETE_SELF: Final = 0x00000400
IN_MOVE_SELF: Final = 0x00000800
IN_Q_OVERFLOW: Final = 0x00004000
IN_IGNORED: Final = 0x00008000
IN_ONLYDIR: Final = 0x01000000
IN_ISDIR: Final = 0x40000000
IN_CLOEXEC: Final = 0o2000000
IN_NONBLOCK: Final = 0o4000

#: ``sessions/``: only directory-level membership changes matter here; a
#: plain file written straight into ``sessions/`` is not a session
#: (``_JournalHandler`` drops it too).
ROOT_MASK: Final = (
    IN_CREATE | IN_DELETE | IN_MOVED_FROM | IN_MOVED_TO | IN_DELETE_SELF | IN_MOVE_SELF | IN_ONLYDIR
)
#: ``sessions/<id>/``: the same event classes watchdog delivered for files at a
#: session root. IN_MODIFY keeps a long-running turn indexed WHILE it streams
#: (the coalescer's ``MAX_COALESCE_S`` cap relies on events arriving); the
#: create/move pair catches ``os.replace`` of a sidecar or journal.
SESSION_MASK: Final = (
    IN_MODIFY
    # No IN_DELETE_SELF/IN_MOVE_SELF here: a session directory's removal
    # already arrives as the root's IN_DELETE/IN_MOVED_FROM (which drops its
    # watch and re-queues the id), and the kernel's IN_IGNORED, which every
    # watch receives when it goes away, clears the stale wd mapping.
    | IN_ATTRIB
    | IN_CLOSE_WRITE
    | IN_CREATE
    | IN_DELETE
    | IN_MOVED_FROM
    | IN_MOVED_TO
    | IN_ONLYDIR
)

#: Errors that mean "the per-user inotify budget is spent", as opposed to a
#: path that vanished between ``scandir`` and ``inotify_add_watch``.
BUDGET_ERRNOS: Final = frozenset({errno.ENOSPC, errno.EMFILE, errno.ENFILE, errno.ENOMEM})

#: Which limit each budget errno means, for the one warning a failed watch
#: logs. ENOSPC is inotify_add_watch past max_user_watches; EMFILE is
#: inotify_init1 past max_user_instances (or this process's own open-file
#: limit, which the same errno reports); ENFILE is the system-wide file table.
#: Naming both sysctls for every errno sent operators to raise the wrong one.
_BUDGET_LIMITS: Final = {
    errno.ENOSPC: "fs.inotify.max_user_watches",
    errno.EMFILE: "fs.inotify.max_user_instances (or the process's open-file limit)",
    errno.ENFILE: "fs.file-max",
}


def budget_limit(code: int | None) -> str:
    """The limit to raise for a ``BUDGET_ERRNOS`` failure (log text, English)."""
    return _BUDGET_LIMITS.get(
        code if code is not None else -1,
        "fs.inotify.max_user_watches / fs.inotify.max_user_instances",
    )


_EVENT: Final = struct.Struct("iIII")
#: Large enough for a burst of hundreds of events per read; the kernel never
#: splits one event across reads, so any size >= one max event is correct.
_READ_SIZE: Final = 64 * 1024


def supported() -> bool:
    """Whether this host can use the shallow inotify watch (Linux only)."""
    return sys.platform.startswith("linux")


#: Maximum hot session directories watched simultaneously via macOS ``kqueue``
#: ``EVFILT_VNODE`` (at most ``1 + 2 * 64 = 129`` ``O_EVTONLY`` FDs total).
MAC_MAX_HOT_SESSIONS: Final = 64
#: Cold-session shallow stat sweep interval while recent cold/root activity occurred.
MAC_SWEEP_ACTIVE_S: Final = 15.0
#: Cold-session shallow stat sweep interval when cold sessions are idle.
MAC_SWEEP_IDLE_S: Final = 60.0
_MAC_ACTIVE_WINDOW_S: Final = 120.0
#: Cold sessions untouched for longer than this age (in seconds) are treated as
#: dormant and have their existing ``transcript.jsonl`` statted on a slower
#: tiered cadence (:data:`_MAC_DORMANT_TRANSCRIPT_EVERY`) while their directory
#: metadata is unchanged.
_MAC_DORMANT_AGE_S: Final = 24.0 * 3600.0
#: Check existing ``transcript.jsonl`` files of dormant cold sessions once every
#: N cold sweeps (~300 s at :data:`MAC_SWEEP_IDLE_S`).
_MAC_DORMANT_TRANSCRIPT_EVERY: Final = 5
#: Shallow filenames statted per session root on macOS (never descends into
#: ``scratchpad/`` or any nested subtree).
_MAC_INDEXED_FILENAMES: Final = (
    "transcript.jsonl",
    "transcript.jsonl.zst",
    "transcript.jsonl.gz",
    "subagent-roster.v1.json",
    "title.json",
    "origin.json",
    "desktop.json",
)


def mac_supported() -> bool:
    """Whether this host can use the shallow macOS ``kqueue`` watch."""
    return (
        sys.platform == "darwin"
        and callable(getattr(select, "kqueue", None))
        and callable(getattr(select, "kevent", None))
        and isinstance(getattr(select, "KQ_FILTER_VNODE", None), int)
        and isinstance(getattr(select, "KQ_FILTER_READ", None), int)
    )


class _Syscalls:
    """The three inotify syscalls. A seam: tests replace it to count watches."""

    def __init__(self) -> None:
        libc = self._libc()
        self._init1 = libc.inotify_init1
        self._init1.argtypes = [ctypes.c_int]
        self._init1.restype = ctypes.c_int
        self._add = libc.inotify_add_watch
        self._add.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
        self._add.restype = ctypes.c_int
        self._rm = libc.inotify_rm_watch
        self._rm.argtypes = [ctypes.c_int, ctypes.c_int]
        self._rm.restype = ctypes.c_int

    @staticmethod
    def _libc() -> ctypes.CDLL:
        """The process's own symbols first, a named libc second.

        ``CDLL(None)`` is ``dlopen(NULL)``: the libc CPython is already linked
        against, with no lookup cost. ``find_library`` is the fallback only,
        because on Linux it may spawn ``ldconfig``/``gcc`` subprocesses to
        search for the library. A failure here raises to the indexer, which
        falls back to the timed reconcile.
        """
        libc = ctypes.CDLL(None, use_errno=True)
        try:
            libc.inotify_init1  # noqa: B018 - probe the symbol
            return libc
        except AttributeError:
            name = ctypes.util.find_library("c") or "libc.so.6"
            return ctypes.CDLL(name, use_errno=True)

    @staticmethod
    def _error(path: str | None = None) -> OSError:
        code = ctypes.get_errno()
        return OSError(code, os.strerror(code), path) if path else OSError(code, os.strerror(code))

    def init(self) -> int:
        fd = self._init1(IN_CLOEXEC | IN_NONBLOCK)
        if fd < 0:
            raise self._error()
        return int(fd)

    def add_watch(self, fd: int, path: str, mask: int) -> int:
        wd = self._add(fd, os.fsencode(path), mask)
        if wd < 0:
            raise self._error(path)
        return int(wd)

    def rm_watch(self, fd: int, wd: int) -> None:
        # EINVAL here means the kernel already dropped it (the directory went
        # away): nothing left to release.
        self._rm(fd, wd)

    def read(self, fd: int) -> bytes:
        try:
            return os.read(fd, _READ_SIZE)
        except BlockingIOError:
            return b""

    def close(self, fd: int) -> None:
        os.close(fd)


class SessionDirWatch:
    """Shallow watches on ``sessions/`` and each session directory, one fd.

    ``on_session(session_id)`` is called for every relevant event, from the
    reader thread; ``on_overflow()`` when the kernel queue overflowed (events
    were lost, so the caller should reconcile); ``on_failure(error)`` once, if
    the watch had to tear itself down (budget exhausted, ``sessions/`` gone).
    """

    def __init__(
        self,
        root: Path,
        on_session: Callable[[str], None],
        *,
        on_overflow: Callable[[], None] | None = None,
        on_failure: Callable[[OSError], None] | None = None,
        syscalls: Any = None,
    ) -> None:
        self.root = Path(root)
        self._on_session = on_session
        self._on_overflow = on_overflow
        self._on_failure = on_failure
        self._sys = syscalls if syscalls is not None else _Syscalls()
        self._fd: int | None = None
        self._root_wd: int | None = None
        self._wd_session: dict[int, str] = {}
        self._session_wd: dict[str, int] = {}
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._kill_r: int | None = None
        self._kill_w: int | None = None
        self._failed = False

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        """Arm every watch and start the reader. Raises ``OSError`` on failure.

        On any failure the fd is closed before raising, so the watches already
        added go back to the user's budget instead of leaking with it. That
        includes the LATE steps (the wake pipe can hit EMFILE, the thread start
        can raise RuntimeError under thread exhaustion): the indexer catches
        whatever ``start`` raises and drops this object, so anything still open
        here would stay held for the life of the process (review R2-m1).
        """
        fd = self._sys.init()
        self._fd = fd
        try:
            self._root_wd = self._sys.add_watch(fd, str(self.root), ROOT_MASK)
            with os.scandir(self.root) as entries:
                names = sorted(e.name for e in entries if e.is_dir(follow_symlinks=False))
            for name in names:
                self._add_session(name)
            self._kill_r, self._kill_w = os.pipe()  # close-on-exec by default (PEP 446)
            self._thread = threading.Thread(target=self._run, name="library-watch", daemon=True)
            self._thread.start()
        except BaseException:
            self._thread = None
            self._close_fd()
            self._close_pipe()
            raise

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._kill_w is not None:
            try:
                os.write(self._kill_w, b"!")
            except OSError:
                pass
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout)
        self._close_fd()
        self._close_pipe()

    def _close_pipe(self) -> None:
        for name in ("_kill_r", "_kill_w"):
            pipe_fd = getattr(self, name)
            setattr(self, name, None)
            if pipe_fd is not None:
                try:
                    os.close(pipe_fd)
                except OSError:
                    pass

    def join(self, timeout: float | None = None) -> None:
        """Duck-types watchdog's ``Observer.join`` for the indexer's shutdown path."""
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout)

    def watch_count(self) -> int:
        """Watches this instance holds: ``sessions/`` plus one per session."""
        with self._lock:
            if self._fd is None:
                return 0
            return (1 if self._root_wd is not None else 0) + len(self._session_wd)

    def watched_paths(self) -> list[Path]:
        with self._lock:
            paths = [self.root] if self._root_wd is not None else []
            return paths + [self.root / name for name in sorted(self._session_wd)]

    # -- watches ------------------------------------------------------------

    def _add_session(self, name: str) -> bool:
        """Watch one session root. False when it vanished first; raises on budget."""
        fd = self._fd
        if fd is None:
            return False
        try:
            wd = self._sys.add_watch(fd, str(self.root / name), SESSION_MASK)
        except OSError as error:
            if error.errno in BUDGET_ERRNOS:
                raise
            # ENOENT/ENOTDIR: removed or replaced by a file between the listing
            # and the add. The removal event (or the reconcile) covers it.
            return False
        with self._lock:
            # A rename reuses a wd only after IN_IGNORED, which drops the old
            # mapping first; overwrite is still the safe order. A name already
            # mapped to a DIFFERENT wd is a stale entry whose removal events an
            # overflow swallowed (the rescan re-adds it): forget that old wd so
            # it cannot later be resolved to this name.
            stale = self._session_wd.get(name)
            if stale is not None and stale != wd and self._wd_session.get(stale) == name:
                del self._wd_session[stale]
            self._wd_session[wd] = name
            self._session_wd[name] = wd
        return True

    def _rescan_sessions(self) -> list[str]:
        """Re-arm every session directory's watch. Raises on budget.

        Returns the names newly watched. EVERY listed directory is re-added,
        not only those missing from the map (review R2-m2): if an overflow
        swallowed a session's IN_DELETE and IN_IGNORED and the same id was then
        recreated, the map still holds the dead wd and a missing-only rescan
        would skip the new directory until the timed reconcile. Re-adding is
        idempotent — the kernel returns the existing wd for an inode it
        already watches — so a changed wd is exactly the recreated case. One
        syscall per session, on an overflow only. Mappings for directories no
        longer listed are left to the reconcile, which drops their assets.
        """
        with os.scandir(self.root) as entries:
            names = sorted(e.name for e in entries if e.is_dir(follow_symlinks=False))
        added = []
        for name in names:
            with self._lock:
                before = self._session_wd.get(name)
            if self._add_session(name):
                with self._lock:
                    if self._session_wd.get(name) != before:
                        added.append(name)
        for name in added:
            # Files may have landed before the watch did, as on IN_CREATE.
            self._on_session(name)
        return added

    def _drop_session(self, name: str, *, rm: bool) -> None:
        with self._lock:
            wd = self._session_wd.pop(name, None)
            if wd is not None:
                self._wd_session.pop(wd, None)
        if rm and wd is not None and self._fd is not None:
            # A directory MOVED out keeps its watch in the kernel (it follows
            # the inode); a deleted one is dropped by the kernel itself.
            self._sys.rm_watch(self._fd, wd)

    def _close_fd(self) -> None:
        with self._lock:
            fd, self._fd = self._fd, None
            self._root_wd = None
            self._wd_session.clear()
            self._session_wd.clear()
        if fd is not None:
            try:
                # Closing the inotify fd releases every watch on it at once.
                self._sys.close(fd)
            except OSError:
                pass

    def _fail(self, error: OSError) -> None:
        if self._failed:
            return
        self._failed = True
        self._stop.set()
        self._close_fd()
        if self._on_failure is not None:
            self._on_failure(error)

    # -- reader -------------------------------------------------------------

    def _run(self) -> None:
        serve_qos = sys.modules.get("local_operator.server.serve_qos")
        promote = getattr(serve_qos, "prioritize_worker_thread", None)
        if callable(promote):
            promote()
        poller = select.poll()
        fd = self._fd
        if fd is None or self._kill_r is None:
            return
        poller.register(fd, select.POLLIN)
        poller.register(self._kill_r, select.POLLIN)
        while not self._stop.is_set():
            try:
                ready = poller.poll()
            except InterruptedError:
                continue
            if self._stop.is_set():
                break
            if not any(ready_fd == fd for ready_fd, _ in ready):
                continue
            try:
                self.handle(self._sys.read(fd))
            except OSError as error:
                self._fail(error)
                break
            except Exception:  # noqa: BLE001 - a callback bug must not kill the watch
                logger.warning("library: journal watch event handling failed", exc_info=True)

    def handle(self, buffer: bytes) -> None:
        """Dispatch one ``read()`` worth of ``struct inotify_event`` records."""
        offset = 0
        while offset + _EVENT.size <= len(buffer):
            wd, mask, _cookie, length = _EVENT.unpack_from(buffer, offset)
            raw = buffer[offset + _EVENT.size : offset + _EVENT.size + length]
            offset += _EVENT.size + length
            name = os.fsdecode(raw.split(b"\0", 1)[0]) if length else ""
            self._event(wd, mask, name)
            if self._stop.is_set():
                return

    def _event(self, wd: int, mask: int, name: str) -> None:
        if mask & IN_Q_OVERFLOW:
            # Events were lost, possibly including a session directory's
            # IN_CREATE: without its watch that session's later writes would
            # stay invisible until the slow reconcile. Rescan first so the
            # reconcile the callback triggers reads into a complete watch set.
            try:
                self._rescan_sessions()
            except OSError as error:
                self._fail(error)
                return
            if self._on_overflow is not None:
                self._on_overflow()
            return
        if wd == self._root_wd:
            if mask & (IN_DELETE_SELF | IN_MOVE_SELF | IN_IGNORED):
                self._fail(OSError(errno.ENOENT, "sessions directory went away", str(self.root)))
                return
            if not name or not mask & IN_ISDIR:
                return
            if mask & (IN_CREATE | IN_MOVED_TO):
                try:
                    self._add_session(name)
                except OSError as error:
                    self._fail(error)
                    return
            elif mask & (IN_DELETE | IN_MOVED_FROM):
                self._drop_session(name, rm=bool(mask & IN_MOVED_FROM))
            # Created (scan what is already there — files may have landed
            # before the watch did) or removed (``_forget`` its assets).
            self._on_session(name)
            return
        with self._lock:
            session = self._wd_session.get(wd)
            if session is not None and mask & IN_IGNORED:
                # The kernel dropped this watch (directory deleted, or its
                # filesystem unmounted); the root's IN_DELETE carries the news.
                self._wd_session.pop(wd, None)
                if self._session_wd.get(session) == wd:
                    self._session_wd.pop(session, None)
                return
        if session is not None:
            self._on_session(session)


@dataclass
class _HotSession:
    """Open ``O_EVTONLY`` vnode descriptors for one hot macOS session."""

    dir_fd: int
    dir_token: int
    transcript_fd: int | None = None
    transcript_token: int | None = None


_StatTuple = tuple[int, int, int]
_DirStamp = tuple[int, int, int]
_AuxStamp = tuple[_StatTuple | None, ...]
_SessionStamp = tuple[_StatTuple | None, ...]


def _stat_file_tuple(path: Path) -> _StatTuple | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))


def _stat_dir_tuple(path: Path) -> _DirStamp | None:
    try:
        st = os.lstat(path)
    except OSError:
        return None
    return (int(st.st_mtime_ns), int(st.st_ctime_ns), int(st.st_ino))


class MacSessionWatch:
    """Shallow macOS ``kqueue`` watch on ``sessions/`` + bounded LRU of hot sessions.

    WHY THIS REPLACES ``watchdog`` ``FSEventsObserver(recursive=True)`` ON MACOS.
    ``watchdog``'s macOS FSEvents emitter calls ``os.walk()`` inside
    ``generate_sub_moved_events`` whenever a directory moves anywhere under
    ``sessions/`` — including ``sessions/<sid>/scratchpad/**`` worktrees and
    build trees (measured live: 1,744 GIL waits / 5 s inside ``lop serve``).

    ``MacSessionWatch`` watches ONLY:
    * ``sessions/`` (1 ``O_EVTONLY`` FD): detects top-level session creation,
      deletion, and rename immediately via shallow ``os.scandir(sessions)``;
    * up to ``max_hot_sessions`` (default 64) most-recently-active sessions,
      each with 1 ``O_EVTONLY`` FD on ``sessions/<sid>`` (catches atomic
      replaces of ``title.json``, ``subagent-roster.v1.json``, archives) and 1
      ``O_EVTONLY`` FD on ``sessions/<sid>/transcript.jsonl`` when present
      (catches ``O_APPEND`` writes, which do not fire directory ``NOTE_WRITE``
      on macOS) — at most ``2 * 64 + 1 = 129`` vnode FDs total;
    * a periodic shallow stat sweep on ``kqueue.control`` timeout (15 s active,
      60 s idle) over cold sessions outside the 64-FD hot LRU, statting only
      indexed root files and NEVER descending into ``scratchpad/``.

    All macOS-only ``os``/``select`` constants are fetched via ``getattr`` so
    cross-platform AST checks (``test_windows_posix_calls``) stay clean.
    """

    def __init__(
        self,
        root: Path,
        on_session: Callable[[str], None],
        *,
        on_overflow: Callable[[], None] | None = None,
        on_failure: Callable[[OSError], None] | None = None,
        max_hot_sessions: int = MAC_MAX_HOT_SESSIONS,
        sweep_interval_s: float | None = None,
    ) -> None:
        self.root = Path(root)
        self._on_session = on_session
        self._on_overflow = on_overflow
        self._on_failure = on_failure
        self._max_hot_sessions = max(1, int(max_hot_sessions))
        self._sweep_interval_s = sweep_interval_s
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._kq: Any = None
        self._root_fd: int | None = None
        self._kill_r: int | None = None
        self._kill_w: int | None = None
        self._known_dirs: set[str] = set()
        self._hot: OrderedDict[str, _HotSession] = OrderedDict()
        # Maps open vnode fd -> (monotonic_token, session_id, kind). Every
        # kevent carries its registration token in ``udata`` so a stale event
        # from a closed FD whose integer was recycled in the same ``kevent``
        # batch (e.g. ``os.rename(s1, s2)``) is ignored instead of mis-dispatched.
        self._fd_map: dict[int, tuple[int, str, str]] = {}
        self._next_token: int = 1
        self._kill_token: int = 0
        self._root_token: int = 0
        self._hot_stamps: dict[str, _SessionStamp] = {}
        self._cold_dir_stamps: dict[str, _DirStamp] = {}
        self._cold_tx_stamps: dict[str, _StatTuple | None] = {}
        self._cold_aux_stamps: dict[str, _AuxStamp] = {}
        self._last_event_at = time.monotonic()
        # Track cold/root activity separately from hot-session kqueue traffic so
        # continuous writes inside the 64 hot sessions do not pin cold sweeps at
        # ``MAC_SWEEP_ACTIVE_S`` (15 s) forever.
        self._last_cold_event_at = float("-inf")
        self._cold_sweep_count = 0
        self._failed = False

        # Resolve kqueue/vnode constants once via getattr for cross-platform safety.
        self._kqueue_ctor: Any = getattr(select, "kqueue", None)
        self._kevent_ctor: Any = getattr(select, "kevent", None)
        self._filter_vnode: int = int(getattr(select, "KQ_FILTER_VNODE", 0))
        self._filter_read: int = int(getattr(select, "KQ_FILTER_READ", 0))
        self._ev_add_clear: int = int(getattr(select, "KQ_EV_ADD", 0)) | int(
            getattr(select, "KQ_EV_CLEAR", 0)
        )
        self._note_write: int = int(getattr(select, "KQ_NOTE_WRITE", 0))
        self._note_extend: int = int(getattr(select, "KQ_NOTE_EXTEND", 0))
        self._note_rename: int = int(getattr(select, "KQ_NOTE_RENAME", 0))
        self._note_delete: int = int(getattr(select, "KQ_NOTE_DELETE", 0))
        self._note_attrib: int = int(getattr(select, "KQ_NOTE_ATTRIB", 0))
        o_evtonly = int(getattr(os, "O_EVTONLY", 0))
        o_cloexec = int(getattr(os, "O_CLOEXEC", 0))
        self._open_flags: int = (o_evtonly if o_evtonly else os.O_RDONLY) | o_cloexec

    # -- lifecycle ----------------------------------------------------------

    def _alloc_token(self) -> int:
        with self._lock:
            token = self._next_token
            self._next_token += 1
            return token

    def start(self) -> None:
        """Open kqueue, seed root + top-N hot sessions, and start the reader thread."""
        if not callable(self._kqueue_ctor) or not callable(self._kevent_ctor):
            raise OSError(errno.ENOSYS, "kqueue unavailable on this platform")
        kq: Any = self._kqueue_ctor()
        self._kq = kq
        try:
            kill_r, kill_w = os.pipe()
            os.set_blocking(kill_r, False)
            os.set_blocking(kill_w, False)
            self._kill_r = kill_r
            self._kill_w = kill_w
            self._kill_token = self._alloc_token()
            kq.control(
                [
                    self._kevent_ctor(
                        kill_r,
                        filter=self._filter_read,
                        flags=self._ev_add_clear,
                        udata=self._kill_token,
                    )
                ],
                0,
                0,
            )

            root_fd = self._open_evtonly(self.root)
            if root_fd is None:
                raise OSError(errno.ENOENT, os.strerror(errno.ENOENT), str(self.root))
            self._root_fd = root_fd
            self._root_token = self._alloc_token()
            root_fflags = (
                self._note_write | self._note_rename | self._note_delete | self._note_extend
            )
            kq.control(
                [
                    self._kevent_ctor(
                        root_fd,
                        filter=self._filter_vnode,
                        flags=self._ev_add_clear,
                        fflags=root_fflags,
                        udata=self._root_token,
                    )
                ],
                0,
                0,
            )

            # Seed top-level session directories ordered by mtime (newest hot).
            dirs = self._list_session_dirs_with_stat()
            self._known_dirs = {name for name, _mtime, _dir_stamp in dirs}
            dirs.sort(key=lambda item: item[1], reverse=True)
            hot_seed = dirs[: self._max_hot_sessions]
            cold_seed = dirs[self._max_hot_sessions :]
            # Insert oldest-first so the newest session sits at the LRU tail.
            for name, _mtime, _dir_stamp in reversed(hot_seed):
                self._add_hot_session(name)
            for name, _mtime, dir_stamp in cold_seed:
                self._cold_dir_stamps[name] = dir_stamp
                self._cold_tx_stamps[name] = _stat_file_tuple(self.root / name / "transcript.jsonl")

            self._last_event_at = time.monotonic()
            self._last_cold_event_at = float("-inf")
            self._thread = threading.Thread(target=self._run, name="library-watch", daemon=True)
            self._thread.start()
        except BaseException:
            self._thread = None
            self._close_all()
            raise

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        # Hold ``self._lock`` across reading and writing ``_kill_w`` (opened
        # non-blocking via ``os.set_blocking(..., False)``) and pair with
        # closing ``_kill_w`` under the same lock in ``_close_all`` so a
        # concurrent shutdown can never write ``b"!"`` into a closed/reused FD.
        with self._lock:
            kill_w = self._kill_w
            if kill_w is not None:
                try:
                    os.write(kill_w, b"!")
                except OSError:
                    pass
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout)
        self._close_all()

    def join(self, timeout: float | None = None) -> None:
        """Duck-types watchdog's ``Observer.join`` for the indexer's shutdown path."""
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout)

    def watch_count(self) -> int:
        """Watched session count plus root (matches :meth:`SessionDirWatch.watch_count`)."""
        with self._lock:
            if self._kq is None:
                return 0
            return (1 if self._root_fd is not None else 0) + len(self._hot)

    def fd_count(self) -> int:
        """Number of open ``O_EVTONLY`` vnode descriptors currently held."""
        with self._lock:
            if self._kq is None:
                return 0
            total = 1 if self._root_fd is not None else 0
            for entry in self._hot.values():
                total += 1 + (1 if entry.transcript_fd is not None else 0)
            return total

    def watched_paths(self) -> list[Path]:
        with self._lock:
            paths = [self.root] if self._root_fd is not None else []
            return paths + [self.root / name for name in sorted(self._hot)]

    # -- vnode fd management ------------------------------------------------

    def _open_evtonly(self, path: Path) -> int | None:
        try:
            return os.open(os.fsencode(path), self._open_flags)
        except OSError as exc:
            if exc.errno in BUDGET_ERRNOS:
                raise
            return None

    def _register_vnode(self, fd: int, fflags: int, token: int) -> bool:
        with self._lock:
            kq = self._kq
            stopped = self._stop.is_set()
        if kq is None or stopped:
            return False
        try:
            kq.control(
                [
                    self._kevent_ctor(
                        fd,
                        filter=self._filter_vnode,
                        flags=self._ev_add_clear,
                        fflags=fflags,
                        udata=token,
                    )
                ],
                0,
                0,
            )
            return True
        except ValueError:
            # ``kq`` was closed concurrently during shutdown.
            return False
        except OSError as exc:
            if exc.errno in BUDGET_ERRNOS:
                raise
            return False

    def _list_session_dirs_with_stat(self) -> list[tuple[str, float, _DirStamp]]:
        out: list[tuple[str, float, _DirStamp]] = []
        with os.scandir(self.root) as entries:
            for entry in entries:
                try:
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                out.append(
                    (
                        entry.name,
                        float(st.st_mtime),
                        (int(st.st_mtime_ns), int(st.st_ctime_ns), int(st.st_ino)),
                    )
                )
        return out

    def _shallow_stat(self, session_id: str) -> _SessionStamp:
        session_dir = self.root / session_id
        return tuple(_stat_file_tuple(session_dir / name) for name in _MAC_INDEXED_FILENAMES)

    def _shallow_aux_stat(self, session_id: str) -> _AuxStamp:
        session_dir = self.root / session_id
        return tuple(_stat_file_tuple(session_dir / name) for name in _MAC_INDEXED_FILENAMES[1:])

    def _attach_transcript_fd(self, session_id: str, entry: _HotSession) -> None:
        with self._lock:
            if (
                self._stop.is_set()
                or self._kq is None
                or self._hot.get(session_id) is not entry
                or entry.transcript_fd is not None
            ):
                return
        tx_fd = self._open_evtonly(self.root / session_id / "transcript.jsonl")
        if tx_fd is None:
            return
        tx_token = self._alloc_token()
        tx_fflags = (
            self._note_write
            | self._note_extend
            | self._note_rename
            | self._note_delete
            | self._note_attrib
        )
        if not self._register_vnode(tx_fd, tx_fflags, tx_token):
            try:
                os.close(tx_fd)
            except OSError:
                pass
            return
        # Re-check lifecycle and eviction state under lock before storing so a
        # concurrent ``stop()``/``_close_all()`` or LRU eviction never leaks ``tx_fd``.
        discard_fd: int | None = None
        with self._lock:
            if (
                self._stop.is_set()
                or self._kq is None
                or self._hot.get(session_id) is not entry
                or entry.transcript_fd is not None
            ):
                discard_fd = tx_fd
            else:
                entry.transcript_fd = tx_fd
                entry.transcript_token = tx_token
                self._fd_map[tx_fd] = (tx_token, session_id, "transcript")
        if discard_fd is not None:
            try:
                os.close(discard_fd)
            except OSError:
                pass

    def _detach_transcript_fd(self, entry: _HotSession) -> None:
        with self._lock:
            tx_fd, entry.transcript_fd = entry.transcript_fd, None
            tx_token, entry.transcript_token = entry.transcript_token, None
            if tx_fd is not None:
                mapped = self._fd_map.get(tx_fd)
                if mapped is not None and mapped[0] == tx_token:
                    self._fd_map.pop(tx_fd, None)
        if tx_fd is not None:
            try:
                os.close(tx_fd)
            except OSError:
                pass

    def _add_hot_session(self, session_id: str) -> bool:
        with self._lock:
            if self._stop.is_set() or self._kq is None:
                return False
            existing = self._hot.get(session_id)
            if existing is not None:
                self._hot.move_to_end(session_id)
        if existing is not None:
            self._attach_transcript_fd(session_id, existing)
            return True

        while True:
            with self._lock:
                if self._stop.is_set() or self._kq is None:
                    return False
                if len(self._hot) < self._max_hot_sessions:
                    evicted_id: str | None = None
                else:
                    evicted_id = next(iter(self._hot))
            if evicted_id is None:
                break
            self._unwatch_session(evicted_id, keep_cold_stamp=True)

        dir_fd = self._open_evtonly(self.root / session_id)
        if dir_fd is None:
            return False
        dir_token = self._alloc_token()
        dir_fflags = self._note_write | self._note_rename | self._note_delete
        if not self._register_vnode(dir_fd, dir_fflags, dir_token):
            try:
                os.close(dir_fd)
            except OSError:
                pass
            return False

        entry = _HotSession(dir_fd=dir_fd, dir_token=dir_token)
        # Re-check lifecycle state under lock before storing so a concurrent
        # ``stop()``/``_close_all()`` after a ``join()`` timeout never leaks ``dir_fd``.
        discard_fd: int | None = None
        with self._lock:
            if self._stop.is_set() or self._kq is None or session_id in self._hot:
                discard_fd = dir_fd
            else:
                self._hot[session_id] = entry
                self._fd_map[dir_fd] = (dir_token, session_id, "dir")
                self._cold_dir_stamps.pop(session_id, None)
                self._cold_tx_stamps.pop(session_id, None)
                self._cold_aux_stamps.pop(session_id, None)
        if discard_fd is not None:
            try:
                os.close(discard_fd)
            except OSError:
                pass
            return False

        self._attach_transcript_fd(session_id, entry)
        stamp = self._shallow_stat(session_id)
        with self._lock:
            if not self._stop.is_set() and self._hot.get(session_id) is entry:
                self._hot_stamps[session_id] = stamp
        return True

    def _unwatch_session(self, session_id: str, *, keep_cold_stamp: bool = False) -> None:
        dir_fd: int | None = None
        tx_fd: int | None = None
        with self._lock:
            entry = self._hot.pop(session_id, None)
            if entry is not None:
                dir_fd = entry.dir_fd
                tx_fd, entry.transcript_fd = entry.transcript_fd, None
                tx_token, entry.transcript_token = entry.transcript_token, None
                mapped_dir = self._fd_map.get(dir_fd)
                if mapped_dir is not None and mapped_dir[0] == entry.dir_token:
                    self._fd_map.pop(dir_fd, None)
                if tx_fd is not None:
                    mapped_tx = self._fd_map.get(tx_fd)
                    if mapped_tx is not None and mapped_tx[0] == tx_token:
                        self._fd_map.pop(tx_fd, None)
            stamp = self._hot_stamps.pop(session_id, None)
        if keep_cold_stamp:
            dir_stamp = _stat_dir_tuple(self.root / session_id)
            if dir_stamp is not None:
                self._cold_dir_stamps[session_id] = dir_stamp
            else:
                self._cold_dir_stamps.pop(session_id, None)
            full_stamp = stamp if stamp is not None else self._shallow_stat(session_id)
            self._cold_tx_stamps[session_id] = full_stamp[0]
            self._cold_aux_stamps[session_id] = full_stamp[1:]
        else:
            self._cold_dir_stamps.pop(session_id, None)
            self._cold_tx_stamps.pop(session_id, None)
            self._cold_aux_stamps.pop(session_id, None)
        for fd in (tx_fd, dir_fd):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass

    def _close_all(self) -> None:
        fds_to_close: list[int] = []
        with self._lock:
            kq, self._kq = self._kq, None
            if self._root_fd is not None:
                fds_to_close.append(self._root_fd)
                self._root_fd = None
            for entry in self._hot.values():
                tx_fd, entry.transcript_fd = entry.transcript_fd, None
                entry.transcript_token = None
                if tx_fd is not None:
                    fds_to_close.append(tx_fd)
                fds_to_close.append(entry.dir_fd)
            self._hot.clear()
            self._fd_map.clear()
            self._hot_stamps.clear()
            self._cold_dir_stamps.clear()
            self._cold_tx_stamps.clear()
            self._cold_aux_stamps.clear()
            if self._kill_r is not None:
                fds_to_close.append(self._kill_r)
                self._kill_r = None
            # Close ``_kill_w`` INSIDE ``self._lock`` so ``stop()`` (which
            # holds ``self._lock`` across ``os.write(_kill_w, b"!")``) can
            # never race against closing and recycling ``_kill_w``.
            kill_w, self._kill_w = self._kill_w, None
            if kill_w is not None:
                try:
                    os.close(kill_w)
                except OSError:
                    pass
        for fd in fds_to_close:
            try:
                os.close(fd)
            except OSError:
                pass
        if kq is not None:
            try:
                kq.close()
            except OSError:
                pass

    def _fail(self, error: OSError) -> None:
        if self._failed:
            return
        self._failed = True
        self._stop.set()
        self._close_all()
        if self._on_failure is not None:
            self._on_failure(error)

    # -- event loop ---------------------------------------------------------

    def _sweep_timeout(self) -> float:
        if self._sweep_interval_s is not None:
            return max(0.01, float(self._sweep_interval_s))
        if time.monotonic() - self._last_cold_event_at < _MAC_ACTIVE_WINDOW_S:
            return MAC_SWEEP_ACTIVE_S
        return MAC_SWEEP_IDLE_S

    def _reconcile_root_dirs(self, current: set[str]) -> None:
        added = current - self._known_dirs
        removed = self._known_dirs - current
        self._known_dirs = current
        if added or removed:
            self._last_cold_event_at = time.monotonic()
        for sid in sorted(removed):
            self._unwatch_session(sid, keep_cold_stamp=False)
            self._on_session(sid)
        for sid in sorted(added):
            try:
                self._add_hot_session(sid)
            except OSError as exc:
                self._fail(exc)
                return
            self._on_session(sid)

    def _handle_root_change(self) -> None:
        try:
            with os.scandir(self.root) as entries:
                current = {e.name for e in entries if e.is_dir(follow_symlinks=False)}
        except OSError as exc:
            self._fail(exc)
            return
        self._reconcile_root_dirs(current)

    def _shallow_sweep(self) -> None:
        """Shallow stat pass over cold sessions outside the 64-FD hot LRU.

        Performs ONE ``os.scandir(self.root)`` with ``entry.stat(follow_symlinks=False)``
        to both reconcile top-level session additions/removals and check each cold
        session directory's ``(st_mtime_ns, st_ctime_ns, st_ino)``. Auxiliary
        files (roster, title, archives, origin, desktop) are only statted when
        the directory stamp itself changed. Existing ``transcript.jsonl`` files
        (which append in-place without always bumping directory mtime) are
        statted on every sweep when recently active (< 24 h) and on a tiered
        cadence (every 5th sweep) when dormant (> 24 h); directories with no
        ``transcript.jsonl`` skip it completely while their dir stamp holds.
        """
        self._cold_sweep_count += 1
        current_dirs: dict[str, _DirStamp] = {}
        try:
            with os.scandir(self.root) as entries:
                for entry in entries:
                    try:
                        if not entry.is_dir(follow_symlinks=False):
                            continue
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    current_dirs[entry.name] = (
                        int(st.st_mtime_ns),
                        int(st.st_ctime_ns),
                        int(st.st_ino),
                    )
        except OSError as exc:
            self._fail(exc)
            return
        self._reconcile_root_dirs(set(current_dirs))
        if self._stop.is_set() or self._failed:
            return
        with self._lock:
            hot_ids = set(self._hot)
        check_dormant = (self._cold_sweep_count % _MAC_DORMANT_TRANSCRIPT_EVERY) == 0
        dormant_cutoff_ns = time.time_ns() - int(_MAC_DORMANT_AGE_S * 1_000_000_000)
        for sid, dir_stamp in current_dirs.items():
            if self._stop.is_set():
                return
            if sid in hot_ids:
                continue
            prev_dir = self._cold_dir_stamps.get(sid)
            dir_changed = prev_dir is None or prev_dir != dir_stamp
            has_tx = sid in self._cold_tx_stamps
            prev_tx = self._cold_tx_stamps.get(sid)
            tx_changed = False
            aux_changed = False
            if dir_changed:
                new_aux = self._shallow_aux_stat(sid)
                if sid in self._cold_aux_stamps:
                    aux_changed = new_aux != self._cold_aux_stamps[sid]
                elif prev_dir is not None:
                    # Directory metadata moved for a cold-seeded session whose
                    # aux files had not been statted yet; surface the change.
                    aux_changed = True
                self._cold_aux_stamps[sid] = new_aux
                new_tx = _stat_file_tuple(self.root / sid / "transcript.jsonl")
                tx_changed = has_tx and new_tx != prev_tx
                self._cold_tx_stamps[sid] = new_tx
                self._cold_dir_stamps[sid] = dir_stamp
            elif not has_tx:
                self._cold_tx_stamps[sid] = _stat_file_tuple(self.root / sid / "transcript.jsonl")
            elif prev_tx is not None:
                latest_ns = max(dir_stamp[0], prev_tx[2])
                if latest_ns >= dormant_cutoff_ns or check_dormant:
                    new_tx = _stat_file_tuple(self.root / sid / "transcript.jsonl")
                    if new_tx != prev_tx:
                        self._cold_tx_stamps[sid] = new_tx
                        tx_changed = True
            if tx_changed or aux_changed:
                now = time.monotonic()
                self._last_cold_event_at = now
                self._last_event_at = now
                try:
                    self._add_hot_session(sid)
                except OSError as exc:
                    self._fail(exc)
                    return
                self._on_session(sid)

    def _run(self) -> None:
        serve_qos = sys.modules.get("local_operator.server.serve_qos")
        promote = getattr(serve_qos, "prioritize_worker_thread", None)
        if callable(promote):
            promote()
        kill_r_fd = self._kill_r
        kill_token = self._kill_token
        root_fd = self._root_fd
        root_token = self._root_token
        next_sweep_at = time.monotonic() + self._sweep_timeout()
        try:
            while not self._stop.is_set():
                with self._lock:
                    kq = self._kq
                if kq is None:
                    break
                # Bound ``kq.control`` wait by a monotonic sweep deadline so
                # continuous hot-session traffic can never starve cold sessions.
                now = time.monotonic()
                sweep_interval = self._sweep_timeout()
                if next_sweep_at > now + sweep_interval:
                    next_sweep_at = now + sweep_interval
                remaining = max(0.0, next_sweep_at - now)
                try:
                    events = kq.control(None, 64, remaining)
                except InterruptedError:
                    continue
                except ValueError:
                    # ``kq`` was closed concurrently during shutdown.
                    break
                except OSError as error:
                    if not self._stop.is_set():
                        self._fail(error)
                    break
                if self._stop.is_set():
                    break
                for ev in events:
                    if self._stop.is_set():
                        break
                    ident = int(ev.ident)
                    fflags = int(ev.fflags)
                    ev_token = int(ev.udata)
                    if ident == kill_r_fd and ev_token == kill_token:
                        return
                    if ident == root_fd and ev_token == root_token:
                        self._last_event_at = time.monotonic()
                        if fflags & (self._note_delete | self._note_rename):
                            self._fail(
                                OSError(
                                    errno.ENOENT,
                                    "sessions directory went away",
                                    str(self.root),
                                )
                            )
                            return
                        self._handle_root_change()
                        continue
                    with self._lock:
                        target = self._fd_map.get(ident)
                    if target is None:
                        continue
                    token, sid, kind = target
                    if ev_token != token:
                        # Stale event from a closed FD whose integer was
                        # recycled within the same ``kevent`` batch.
                        continue
                    self._last_event_at = time.monotonic()
                    try:
                        self._dispatch_session_event(sid, kind, fflags)
                    except OSError as error:
                        self._fail(error)
                        return
                    except Exception:  # noqa: BLE001 - a callback bug must not kill the watch
                        logger.warning(
                            "library: macOS journal watch event handling failed", exc_info=True
                        )
                if not self._stop.is_set() and time.monotonic() >= next_sweep_at:
                    try:
                        self._shallow_sweep()
                    except Exception:  # noqa: BLE001 - keep watcher alive
                        logger.warning("library: macOS cold sweep failed", exc_info=True)
                    next_sweep_at = time.monotonic() + self._sweep_timeout()
        finally:
            self._close_all()

    def _dispatch_session_event(self, sid: str, kind: str, fflags: int) -> None:
        if kind == "dir":
            if fflags & (self._note_delete | self._note_rename):
                self._known_dirs.discard(sid)
                self._unwatch_session(sid, keep_cold_stamp=False)
                self._on_session(sid)
                return
            with self._lock:
                entry = self._hot.get(sid)
                if entry is not None:
                    self._hot.move_to_end(sid)
            if entry is not None:
                self._attach_transcript_fd(sid, entry)
            new_stamp = self._shallow_stat(sid)
            old_stamp = self._hot_stamps.get(sid)
            if new_stamp != old_stamp:
                self._hot_stamps[sid] = new_stamp
                self._on_session(sid)
            return

        # kind == "transcript": in-place append, attribute change, or rotation/compression.
        with self._lock:
            entry = self._hot.get(sid)
            if entry is not None:
                self._hot.move_to_end(sid)
        if entry is not None and fflags & (self._note_delete | self._note_rename):
            self._detach_transcript_fd(entry)
            self._attach_transcript_fd(sid, entry)
        self._hot_stamps[sid] = self._shallow_stat(sid)
        self._on_session(sid)
