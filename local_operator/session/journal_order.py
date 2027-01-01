"""Row numbers for freshly written journal rows, without holding the index.

WHY. A viewer orders the rows it streams by each row's place in the journal, so
the runtime tells it that number once the row is durable. The runtime used to get
the number from a full :class:`~local_operator.session.transcript_index.TranscriptIndex`
of its own journal, refreshed after every append and kept resident. Measured on a
40 MB journal (isolated runtime, 2 runs each): 433 and 413 MB with that refresh,
302 and 309 MB without it, and peaks of 508 and 506 MB against 310 and 309 MB.

WHAT THE NUMBER IS. A row's number is the count of complete lines before it, and
its domain is the index's ``journal_generation``. Both are already on disk in the
first bytes of the published index (``ti._read_resume_head``), so the lines after
the published coverage are the only ones to read.

Two pieces live here:

* :class:`JournalOrder` answers "which numbers do these new rows have".
* :class:`IndexKeeper` publishes an index from a short-lived child process, and
  rarely: the journal is the authority, and every reader catches up from the last
  published offset by itself.

THE ONE READER THAT STILL NEEDS THE WHOLE INDEX in a runtime is the peer-cycle
display (``harness/peer_cycle_display.py``): it follows call ownership, not only
row numbers. It says so through :func:`want_full_index`, and that session then
keeps the resident refresh it had before.
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Collection, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

from local_operator.interpreter import python_argv
from local_operator.session import transcript_index as ti

logger = logging.getLogger(__name__)

#: The writer's identity for a durable row: ``(inode, size, mtime)`` after it.
Source = tuple[int, int, float]

#: Below this a journal is indexed where it is needed: parsing it costs a few MB
#: and a fraction of a second, less than starting an interpreter.
SMALL_JOURNAL_BYTES = 4 << 20

#: Every journal publishes whenever it goes quiet with ANY unindexed row, whatever
#: its size. One new message is enough to stop a reader using the published read
#: model (``index_read_model._prefix_tail``), and its catch-up costs nearly the
#: same for any tail, because the cost is the index and not the tail: 1.7-1.8 s of
#: CPU at 40 MB and 3.6-3.8 s at 100 MB for tails of 1 and 4 MB, against 0.15 and
#: 0.31 s when nothing is missing. An unattended session must not leave that to
#: whoever first opens it. A build at those sizes took 3.9-5.7 s of CPU and
#: 230-286 MB; the one-builder lock and the 60 s idle period bound larger ones.
#: Quiet this long counts as idle.
_IDLE_S = 60.0
#: After a build that failed or was skipped, wait this long before another.
_RETRY_S = 60.0
#: How long a terminated builder child is given to exit and be reaped.
_REAP_TIMEOUT_S = 2.0

#: What a local index build may see of this process's environment: locale, temp,
#: Windows system directories and the same Python's import path. Provider keys,
#: tokens and everything else are omitted rather than copied into the child.
_BUILDER_ENV_KEYS = frozenset(
    {
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TMPDIR",
        "TEMP",
        "TMP",
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "WINDIR",
        "PYTHONPATH",
        "PYTHONUTF8",
        "PYTHONIOENCODING",
    }
)


def _builder_env() -> dict[str, str]:
    """The child's complete environment, built from a closed allowlist."""
    return {key: value for key, value in os.environ.items() if key in _BUILDER_ENV_KEYS}


_FULL_INDEX_WANTED: set[tuple[str, str]] = set()


def want_full_index(root: str | Path, session_id: str) -> None:
    """Record that a reader in THIS process needs the session's whole index."""
    _FULL_INDEX_WANTED.add((str(root), session_id))


def full_index_wanted(root: str | Path, session_id: str) -> bool:
    return (str(root), session_id) in _FULL_INDEX_WANTED


@dataclass(frozen=True)
class OrderAnswer:
    """Row numbers read from one journal file, under one index generation."""

    generation: str
    source: Source
    rows: Mapping[str, int] = field(repr=False)
    scan_end: int | None = None

    def appended_after_scan(self, source: Source) -> bool:
        """Whether a new notification lies beyond the complete lines we read.

        The closing stat can include an append that raced EOF. Keep that stat
        intact for rewrite checks, but let the relay retry rows beyond the
        scan instead of treating them as missing. A resident index already
        carries the size of its own snapshot.
        """
        end = self.source[1] if self.scan_end is None else self.scan_end
        return source[0] == self.source[0] and source[1] > end

    def number(self, row_id: str, source: Source) -> int | None:
        """``row_id``'s number, or ``None`` when this file cannot vouch for it.

        A later append keeps the row where ``source`` saw it. A replaced file, a
        shorter one, or a same-size file with another mtime does not.
        """
        inode, size, mtime = self.source
        if inode != source[0] or size < source[1]:
            return None
        if size == source[1] and mtime != source[2]:
            return None
        return self.rows.get(row_id)


class JournalOrder:
    """Numbers new rows from the published index's head plus the lines after it.

    NOT THREAD-SAFE: one caller at a time, which the relay's single correction
    task already guarantees.
    """

    def __init__(self, root: str | Path, session_id: str) -> None:
        self._root = root
        self._session_id = session_id
        #: ``(inode, generation, offset, rows, size, mtime)``: every line before
        #: ``offset`` is counted, so a long run after the last publication is not
        #: re-read for each new row. The last two fields detect an in-place rewrite
        #: between lookups, which keeps the inode and may keep the size.
        self._cursor: tuple[int, str, int, int, int, float] | None = None

    def lookup(self, sources: Mapping[str, Source]) -> OrderAnswer | None:
        """Numbers for the ids in ``sources``; ``None`` without a usable index.

        ``None`` means no published index describes this file: it was never
        built, or the journal was rewritten. The numbers alone would still be
        countable, but not the generation a viewer compares them under.
        """
        head = ti._read_resume_head(self._root, self._session_id)
        if head is None:
            return None
        sig, scan, generation, _bytes = head
        path = ti._journal_path(self._root, self._session_id)
        try:
            with path.open("rb") as handle:
                first_stat = os.fstat(handle.fileno())
                inode = first_stat.st_ino
                cursor = self._cursor
                if cursor is not None and cursor[:2] == (inode, generation):
                    was_size, was_mtime = cursor[4], cursor[5]
                    if first_stat.st_size < was_size or (
                        first_stat.st_size == was_size and first_stat.st_mtime != was_mtime
                    ):
                        # Rewritten in place since the last lookup: the cached counts
                        # no longer describe this prefix, so refuse and rebuild.
                        self._cursor = None
                        return None
                if cursor is None or cursor[:2] != (inode, generation):
                    if (
                        not generation
                        or sig.get("inode") != inode
                        or sig.get("size") != scan.offset
                        or first_stat.st_size < scan.offset
                        or (
                            first_stat.st_size == scan.offset
                            and first_stat.st_mtime != sig.get("mtime")
                        )
                        or not ti._verify_tail(path, scan.offset, str(sig.get("last_id", "")))
                    ):
                        return None
                    covered = [id_ for id_, source in sources.items() if source[1] <= scan.offset]
                    start = _step_back(handle, scan.offset, scan.rows, covered)
                    cursor = (inode, generation, *start, first_stat.st_size, first_stat.st_mtime)
                assert cursor is not None
                _, _, offset, number, _, _ = cursor
                # Rows still to be asked about lie beyond everything asked now, so
                # the next lookup may start where the newest of these ends.
                asked_end = max((source[1] for source in sources.values()), default=offset)
                resume = (offset, number)
                handle.seek(offset)
                rows: dict[str, int] = {}
                for line in handle:
                    if not line.endswith(b"\n"):
                        break  # A row still being written has no number yet.
                    # Every row, not only the asked ones: one that landed since
                    # the caller asked is in this file too, and has its number.
                    if row_id := ti._head_id(line[: ti._ROW_HEAD_BYTES]):
                        rows[row_id] = number
                    offset += len(line)
                    number += 1
                    if offset <= asked_end:
                        resume = (offset, number)
                st = os.fstat(handle.fileno())
        except OSError:
            return None
        if st.st_size < offset:
            self._cursor = None
            return None
        self._cursor = (inode, generation, *resume, st.st_size, st.st_mtime)
        return OrderAnswer(generation, (inode, st.st_size, st.st_mtime), rows, scan_end=offset)


def _step_back(handle: BinaryIO, offset: int, number: int, ids: Collection[str]) -> tuple[int, int]:
    """``(offset, number)`` of the earliest line in ``ids``, all of them before ``offset``.

    A publication can land between a row's append and this read, so the row is
    already behind the published coverage. It was just written, so it is near the
    end; the window grows only when it is not.
    """
    if not ids:
        return offset, number
    window = 1 << 20
    while True:
        low = max(0, offset - window)
        handle.seek(low)
        # The leading newline marks the line that starts the file as a line start.
        data = (b"\n" if low == 0 else b"") + handle.read(offset - low)
        found = [data.rfind(b'\n{"id":"%s"' % id_.encode()) for id_ in ids]
        if low == 0 or -1 not in found:
            starts = [at + 1 for at in found if at >= 0]
            if not starts:
                return offset, number
            first = min(starts)
            return offset - (len(data) - first), number - data.count(b"\n", first)
        window *= 4


class IndexBuildError(RuntimeError):
    """The index child could not be started or did not finish cleanly."""


def _terminate_and_reap_sync(proc: Any, *, timeout_s: float) -> None:
    """Terminate and reap a detached index-builder child synchronously (off-loop).

    Used when a coroutine is cancelled before the spawned child is handed back
    to the event loop, or if starting the reaper thread fails. Escalates from
    ``terminate()`` to ``kill()`` past ``timeout_s`` so no orphan or zombie leaks.
    """
    if proc.poll() is not None:
        return
    with suppress(ProcessLookupError, OSError):
        proc.terminate()
    try:
        proc.wait(timeout=timeout_s)
        return
    except (subprocess.TimeoutExpired, OSError):
        pass
    if proc.poll() is None:
        with suppress(ProcessLookupError, OSError):
            proc.kill()
        with suppress(subprocess.TimeoutExpired, OSError):
            proc.wait(timeout=timeout_s)


def _consume_future_exception(fut: asyncio.Future[Any]) -> None:
    """Mark any failed future exception retrieved on interrupted cancellation."""
    if not fut.cancelled():
        with suppress(BaseException):
            fut.exception()


async def run_detached_index_builder(
    config_dir: str | Path,
    session_id: str,
    *,
    reap_timeout_s: float = _REAP_TIMEOUT_S,
) -> int:
    """Run ``local_operator.session.index_builder`` detached and off ``MainThread``.

    Spawns via :func:`~local_operator.macos_disclaim.spawn_disclaimed` inside
    :func:`asyncio.to_thread` instead of ``asyncio.create_subprocess_exec(...,
    start_new_session=True)``: CPython disables ``os.posix_spawn`` whenever
    ``start_new_session=True`` is passed, forcing a synchronous ``fork()`` on
    ``MainThread`` that freezes a multi-hundred-MiB, multi-threaded ``lop serve``
    event loop for tens of seconds under host load.

    Reaping runs in one lightweight daemon thread (``reap-idx-<pid>``) parked on
    ``proc.wait()`` — kernel ``kqueue(KQ_FILTER_PROC, KQ_NOTE_EXIT)`` on macOS
    with zero polling and zero GIL — resolving an ``asyncio.Future`` back onto
    the event loop. Cancellation before spawn returns, between spawn and wait,
    or during wait always terminates and reaps the child (escalating to
    ``kill()`` past ``reap_timeout_s``).
    """
    from local_operator import macos_disclaim

    loop = asyncio.get_running_loop()
    argv = [
        *python_argv("-m", "local_operator.session.index_builder"),
        str(config_dir),
        session_id,
    ]
    # Curated environment and its own session: a local index build needs no
    # provider credential, and a Ctrl-C or group kill aimed at the runtime
    # must not reach a child that publishes atomically in the background.
    env = _builder_env()
    exit_future: asyncio.Future[int] = loop.create_future()
    state_lock = threading.Lock()
    cancelled_before_handoff = False

    def _resolve_exit(code: int) -> None:
        if not exit_future.done():
            exit_future.set_result(code)

    def _fail_exit(exc: BaseException) -> None:
        if not exit_future.done():
            exit_future.set_exception(exc)

    def _start_reaper(proc: Any) -> None:
        def _reap_loop() -> None:
            try:
                code = int(proc.wait())
            except BaseException as exc:  # noqa: BLE001 — surface wait error to awaiter
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(_fail_exit, exc)
                return
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(_resolve_exit, code)

        pid = getattr(proc, "pid", None)
        reaper = threading.Thread(
            target=_reap_loop,
            name=f"reap-idx-{pid}" if pid is not None else "reap-idx",
            daemon=True,
        )
        reaper.start()

    def _spawn_off_loop() -> Any:
        with state_lock:
            if cancelled_before_handoff:
                return None
        proc = macos_disclaim.spawn_disclaimed(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            record_spawn_chain=False,
        )
        with state_lock:
            abort_now = cancelled_before_handoff
        if abort_now:
            _terminate_and_reap_sync(proc, timeout_s=reap_timeout_s)
            return None
        try:
            _start_reaper(proc)
        except BaseException:
            _terminate_and_reap_sync(proc, timeout_s=reap_timeout_s)
            raise
        return proc

    def _reap_late_spawn(fut: asyncio.Future[Any]) -> None:
        if fut.cancelled():
            return
        try:
            late = fut.result()
        except BaseException:
            return
        if late is not None:
            if not exit_future.done():
                exit_future.add_done_callback(_consume_future_exception)
            else:
                _consume_future_exception(exit_future)
            threading.Thread(
                target=_terminate_and_reap_sync,
                args=(late,),
                kwargs={"timeout_s": reap_timeout_s},
                name=f"reap-late-idx-{getattr(late, 'pid', 'x')}",
                daemon=True,
            ).start()

    async def _terminate_and_await_reap(proc: Any) -> None:
        # A cancelled build is stopped and reaped here: a publication is written
        # beside the old one and moved into place, so a stopped build leaves the
        # previous index, and a slow child must not stay a zombie.
        try:
            if not exit_future.done():
                if getattr(proc, "returncode", None) is None:
                    with suppress(ProcessLookupError, OSError):
                        proc.terminate()
                try:
                    await asyncio.wait_for(asyncio.shield(exit_future), reap_timeout_s)
                except TimeoutError:
                    if not exit_future.done() and getattr(proc, "returncode", None) is None:
                        with suppress(ProcessLookupError, OSError):
                            proc.kill()
                    with suppress(TimeoutError, OSError):
                        await asyncio.wait_for(asyncio.shield(exit_future), reap_timeout_s)
                except OSError:
                    pass
        finally:
            if not exit_future.done():
                exit_future.add_done_callback(_consume_future_exception)
            else:
                _consume_future_exception(exit_future)

    spawn_task: asyncio.Future[Any] = asyncio.ensure_future(asyncio.to_thread(_spawn_off_loop))
    try:
        proc = await asyncio.shield(spawn_task)
    except asyncio.CancelledError:
        with state_lock:
            cancelled_before_handoff = True
        reap_handled = False
        try:
            try:
                late_proc = await asyncio.shield(spawn_task)
            except BaseException:
                late_proc = None
                if isinstance(sys.exc_info()[1], asyncio.CancelledError):
                    raise
            if late_proc is not None:
                reap_handled = True
                await _terminate_and_await_reap(late_proc)
            else:
                reap_handled = True
        finally:
            if not reap_handled:
                spawn_task.add_done_callback(_reap_late_spawn)
        raise

    if proc is None:  # pragma: no cover - defensive: only reachable if cancelled
        raise asyncio.CancelledError

    try:
        # Shield ``exit_future`` so cancelling this coroutine does NOT cancel
        # ``exit_future`` itself: ``_terminate_and_await_reap`` relies on
        # ``exit_future`` staying pending until the reaper thread observes the
        # terminated/killed child exit.
        return await asyncio.shield(exit_future)
    except asyncio.CancelledError:
        await _terminate_and_await_reap(proc)
        raise


class IndexKeeper:
    """Publishes one session's index from outside this process, when it pays.

    A build parses the journal and holds several times the finished index while it
    runs. CPython keeps that memory, so doing it here would leave the runtime at
    its peak for good; a child gives all of it back when it exits.

    TWO OCCASIONS ONLY. The session goes quiet with any rows the published index
    lacks; that happens once per quiet spell, and not at all while a server has the
    session open, because the server publishes sooner. Or a viewer needs a number
    and no published index describes the file (:meth:`build_now`). Never during a
    run, and never on closing: a reader can catch up, and a child must not outlive
    its runtime.
    """

    def __init__(self, root: str | Path, session_id: str) -> None:
        self._root = root
        self._session_id = session_id
        self._timer: asyncio.TimerHandle | None = None
        self._idle: asyncio.Task[None] | None = None
        self._build: asyncio.Task[None] | None = None
        self._retry_at = 0.0
        self._closed = False

    def note_append(self, journal_bytes: int) -> None:
        """Restart the idle clock."""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if not self._closed and journal_bytes >= SMALL_JOURNAL_BYTES:
            self._timer = asyncio.get_running_loop().call_later(_IDLE_S, self._went_idle)

    def _went_idle(self) -> None:
        self._timer = None
        if self._idle is None or self._idle.done():
            self._idle = asyncio.get_running_loop().create_task(self._publish_when_idle())

    async def _publish_when_idle(self) -> None:
        if not await asyncio.to_thread(self._publication_owed):
            return
        try:
            await self.build_now()
        except (OSError, IndexBuildError) as exc:
            logger.info("transcript index for %s not published: %s", self._session_id, exc)

    def _publication_owed(self) -> bool:
        try:
            st = ti._journal_path(self._root, self._session_id).stat()
        except OSError:
            return False
        head = ti._read_resume_head(self._root, self._session_id)
        if head is None or head[0].get("inode") != st.st_ino:
            return True
        return st.st_size != head[1].offset

    async def build_now(self) -> None:
        """Publish an index for the file as it is, for a caller that waits on it.

        Joins a build in flight. After a failure it raises until the retry time, so
        a journal that cannot be indexed does not start a child per row.
        """
        if self._closed:
            raise IndexBuildError("the session is closing")
        if self._build is None or self._build.done():
            if time.monotonic() < self._retry_at:
                raise IndexBuildError("the last build did not finish")
            self._build = asyncio.get_running_loop().create_task(self._run_child())
        try:
            await asyncio.shield(self._build)
        except (OSError, IndexBuildError):
            self._retry_at = time.monotonic() + _RETRY_S
            raise

    async def _run_child(self) -> None:
        code = await run_detached_index_builder(
            self._root,
            self._session_id,
            reap_timeout_s=_REAP_TIMEOUT_S,
        )
        if code != 0:
            raise IndexBuildError(f"index builder exited {code}")

    def close(self) -> None:
        self._closed = True
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        for task in (self._idle, self._build):
            if task is not None:
                task.cancel()


def answer_from_index(index: Any) -> OrderAnswer:
    """The same answer from a resident index, for the sessions that keep one."""
    sig = index.sig
    return OrderAnswer(
        index.journal_generation,
        (sig.get("inode"), sig.get("size", -1), sig.get("mtime")),
        index.journal_rows,
    )
