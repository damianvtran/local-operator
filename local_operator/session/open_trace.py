"""Env-gated JSONL trace for the open-frame read path.

WHY AN ENV-GATED TRACE RATHER THAN A LOG LINE. Opening a peer conversation
spans THREE processes — the desktop daemon, this device's relay and the owner's
relay — and "where did the milliseconds go" is a question only rows from more
than one of them can answer, correlated by time. A log line forces a choice of
level the operator must enable globally; this trace is one file per process,
turned on with ``LOP_OPEN_TRACE=<path>`` in exactly the process under study
(a rig cell, or a live machine with the env set for one daemon). Disabled
tracing performs no JSON encoding or file I/O: the writer returns on a
module-level ``None`` check. Call sites still read span-start clocks, so the
disabled overhead is small, not literally zero.

ROWS ARE APPEND-ONLY JSONL under a lock: ``at`` (epoch ms), ``stage``,
``pid``, an optional ``ms`` span the caller just finished timing, and whatever fields the
site knows. The writer NEVER raises — a trace that can break the read it
observes is worse than no trace — and the module is inert when the variable is
unset.

THE MARKS SHIP with the change they instrumented (all guarded by
:func:`enabled`), so the numbers on the PR stay reproducible on any machine:
set the variable, run the same drive, read the JSONL rows back.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import stat
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager, suppress
from enum import StrEnum
from pathlib import Path
from typing import Any, ParamSpec, TypeVar
from uuid import uuid4

from local_operator.session import open_io

#: Reads the variable ONCE at import: the mark sites guard on :func:`enabled`,
#: and a per-call ``getenv`` would be a string lookup on the read path the trace
#: exists to measure. A process that wants a trace sets the variable before it
#: starts — there is deliberately no setter, so no second opinion about whether
#: tracing is on can grow beside this one.
_PATH = os.environ.get("LOP_OPEN_TRACE") or None
_LOCK = threading.Lock()

#: Flush buffered trace rows once either threshold is met (200 ms or 64 rows).
_FLUSH_INTERVAL_S = 0.2
_FLUSH_MAX_ROWS = 64
#: Cap trace file at 16 MiB, rotating to ``<path>.1`` (one backup retained).
_ROTATE_MAX_BYTES = 16 * 1024 * 1024
#: Directory holding trace files under ``<config_dir>/open-trace/`` and bounds
#: enforced by :func:`sweep_open_traces`.
OPEN_TRACE_DIRNAME = "open-trace"
OPEN_TRACE_MAX_BYTES = _ROTATE_MAX_BYTES
OPEN_TRACE_BACKUP_MAX_AGE_DAYS = 7

_OPEN_PATH: str | None = None
_BUFFER_PATH: str | None = None
_FD: int | None = None
_OPEN_PID: int | None = None
_BUFFER: list[bytes] = []
_LAST_FLUSH_MONO: float = 0.0
_TIMER: threading.Timer | None = None


def _close_fd_locked() -> None:
    global _FD, _OPEN_PATH, _OPEN_PID
    fd = _FD
    _FD = None
    _OPEN_PATH = None
    _OPEN_PID = None
    if fd is not None:
        with suppress(OSError):
            os.close(fd)


def _open_fd_locked(path: str) -> int:
    global _FD, _OPEN_PATH, _OPEN_PID
    pid = os.getpid()
    if _FD is not None and _OPEN_PATH == path and _OPEN_PID == pid:
        return _FD
    _close_fd_locked()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    _FD = fd
    _OPEN_PATH = path
    _OPEN_PID = pid
    return fd


def _maybe_rotate_locked(path: str, pending_bytes: int) -> None:
    try:
        st = os.stat(path)
    except OSError:
        # Path was unlinked or moved externally (e.g. rotated by a sibling
        # process before creating the fresh file): drop any cached FD so the
        # next open targets ``path`` rather than an orphaned/rotated inode.
        _close_fd_locked()
        return
    if _FD is not None:
        try:
            fst = os.fstat(_FD)
        except OSError:
            _close_fd_locked()
        else:
            if (fst.st_dev, fst.st_ino) != (st.st_dev, st.st_ino):
                # Cross-process rotation replaced ``path`` with a new inode.
                _close_fd_locked()
    if not stat.S_ISREG(st.st_mode):
        return
    if st.st_size + pending_bytes <= _ROTATE_MAX_BYTES:
        return
    _close_fd_locked()
    with suppress(OSError):
        os.replace(path, f"{path}.1")


def _flush_locked(target_path: str | None = None) -> None:
    global _LAST_FLUSH_MONO, _TIMER, _BUFFER_PATH
    timer = _TIMER
    _TIMER = None
    if timer is not None:
        timer.cancel()
    if not _BUFFER:
        _BUFFER_PATH = None
        return
    path = target_path or _BUFFER_PATH or _OPEN_PATH or _PATH
    payload = b"".join(_BUFFER)
    _BUFFER.clear()
    _BUFFER_PATH = None
    _LAST_FLUSH_MONO = _real_monotonic()
    if not path:
        return
    try:
        _maybe_rotate_locked(path, len(payload))
        fd = _open_fd_locked(path)
        view = memoryview(payload)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            if n <= 0:
                break
            written += n
    except Exception:  # noqa: BLE001 — observability must never fail a read
        _close_fd_locked()


_real_monotonic = time.monotonic


def flush() -> None:
    """Flush any buffered trace rows to disk immediately. Never raises."""
    with _LOCK:
        _flush_locked()


def close() -> None:
    """Flush buffered rows and close the persistent append descriptor."""
    with _LOCK:
        _flush_locked()
        _close_fd_locked()


def _schedule_timer_locked() -> None:
    global _TIMER
    if _TIMER is not None:
        return
    timer = threading.Timer(_FLUSH_INTERVAL_S, flush)
    timer.daemon = True
    _TIMER = timer
    timer.start()


atexit.register(close)


def enabled() -> bool:
    """Whether this process traces. Gates every mark site."""
    return _PATH is not None


def sweep_open_traces(
    config_dir: str | Path,
    *,
    now: float | None = None,
    max_bytes: int = OPEN_TRACE_MAX_BYTES,
    backup_max_age_days: int = OPEN_TRACE_BACKUP_MAX_AGE_DAYS,
) -> dict[str, int]:
    """Bound ``<config_dir>/open-trace/*.jsonl`` files and prune old ``.1`` backups.

    Unlinks any regular ``*.jsonl`` file that is BOTH larger than ``max_bytes``
    (default 16 MiB) AND older than ``backup_max_age_days`` (default 7 days)
    directly instead of rotating it to ``.1`` for another sweep cycle. Rotates
    recent regular ``*.jsonl`` files larger than ``max_bytes`` onto ``<name>.1``
    via ``os.replace``. Removes regular ``*.jsonl.1`` backups older than
    ``backup_max_age_days``. ``S_ISREG``-guarded via ``os.lstat``; never removes
    directories or symlinks.
    """
    trace_dir = Path(config_dir) / OPEN_TRACE_DIRNAME
    moment = time.time() if now is None else now
    cutoff = moment - max(0, backup_max_age_days) * 86400.0
    rotated = 0
    removed = 0
    try:
        entries = list(os.scandir(trace_dir))
    except OSError:
        return {"rotated": 0, "removed": 0}
    for entry in entries:
        path = Path(entry.path)
        try:
            st = os.lstat(path)
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        if (entry.name.endswith(".jsonl.1") and st.st_mtime < cutoff) or (
            entry.name.endswith(".jsonl") and st.st_size > max_bytes and st.st_mtime < cutoff
        ):
            try:
                os.unlink(path)
                removed += 1
            except OSError:
                continue
        elif entry.name.endswith(".jsonl") and st.st_size > max_bytes:
            backup = path.with_name(f"{entry.name}.1")
            try:
                os.replace(path, backup)
                rotated += 1
            except OSError:
                continue
    return {"rotated": rotated, "removed": removed}


def mark(stage: str, ms: float | None = None, **fields: object) -> None:
    """Append one trace row via persistent append FD + bounded buffer. Never raises."""
    path = _PATH
    if path is None:
        return
    row: dict[str, object] = {"at": time.time() * 1000.0, "stage": stage, "pid": os.getpid()}
    if ms is not None:
        row["ms"] = round(ms, 3)
    row.update(fields)
    try:
        line = (json.dumps(row, separators=(",", ":"), default=str) + "\n").encode("utf-8")
        now_mono = _real_monotonic()
        with _LOCK:
            global _BUFFER_PATH
            if _BUFFER_PATH is not None and _BUFFER_PATH != path:
                _flush_locked(_BUFFER_PATH)
                _close_fd_locked()
            elif _OPEN_PATH is not None and _OPEN_PATH != path:
                _flush_locked(_OPEN_PATH)
                _close_fd_locked()
            _BUFFER_PATH = path
            _BUFFER.append(line)
            if (
                len(_BUFFER) >= _FLUSH_MAX_ROWS
                or (now_mono - _LAST_FLUSH_MONO) >= _FLUSH_INTERVAL_S
            ):
                _flush_locked(path)
            else:
                _schedule_timer_locked()
    except Exception:  # noqa: BLE001 — see the module docstring: observability
        pass  # must never fail the read it observes.


class DesktopEventsIngressTrace:
    """Join one authenticated desktop first-paint request across ASGI stages.

    The entry clock is sampled before middleware/auth awaits but written only
    after the validated route is reached. This is ASGI dispatch, not arrival on
    the socket. Epoch milliseconds join other processes' rows; monotonic
    elapsed milliseconds measure this request even if wall time jumps.

    On ``desktop.events.*`` rows, ``ms`` is always since ASGI entry, and
    ``open_id`` joins the request without its URL or session id. The acquire
    row's separate ``acquire_id`` joins to the existing ``a.acquire`` span
    (whose ``ms`` remains its own duration), and to ``cold.summary.span`` only
    when that acquire built the facade. A reused facade/shared cold work is
    not a cold construction cost attributable to each waiter. A read attach's
    ``a.attach.owner_lookup`` also joins by ``acquire_id``; it can arrive after
    headers, so it must not backfill ``a.acquire.owner_lookup_result_at_acquire``.

    The optional client stream ID appears only on ``asgi_entry``. Later phases
    use the server's own ID so even repeated client IDs cannot conflate them.
    """

    def __init__(
        self, entry_mono: float, entry_at: float, *, client_stream: str | None = None
    ) -> None:
        self._entry_mono = entry_mono
        self._entry_at = entry_at
        self._client_stream = client_stream
        self.open_id = uuid4().hex
        self.started = False

    def start(self) -> None:
        route_ms = (time.monotonic() - self._entry_mono) * 1000
        route_at = time.time() * 1000
        self.started = True
        # Record both boundaries, not the writer's later emission times: the
        # first row's write must not count as time spent in middleware.
        client = {} if self._client_stream is None else {"client_stream": self._client_stream}
        mark("desktop.events.asgi_entry", 0.0, at=self._entry_at, open_id=self.open_id, **client)
        mark("desktop.events.route", route_ms, at=route_at, open_id=self.open_id)

    def mark(self, stage: str, **fields: object) -> None:
        mark(stage, (time.monotonic() - self._entry_mono) * 1000, open_id=self.open_id, **fields)


class OwnerLookupResult(StrEnum):
    """The initial locate tuple, not whether the owner bound or was reachable."""

    UNKNOWN = "unknown"
    NONE = "none"
    RECORD = "record"
    PID_ONLY = "pid_only"


class ReadAttachOwnerLookupTrace:
    """Only the request that starts a read-attach flight can observe its lookup.

    ``acquire_id`` joins to ``desktop.events.acquire``, not to a session or
    whichever request happens to be waiting when the result arrives. The
    attempt can outlive that request's grace: still log the actual result,
    but never backfill the acquisition's already-frozen observation.
    """

    def __init__(self, acquire_id: str) -> None:
        self._acquire_id = acquire_id
        self._during_acquire: OwnerLookupResult | None = OwnerLookupResult.UNKNOWN
        # Created on first wait: a traced acquire that skips the attach grace
        # waits for the lookup observation itself (bounded by that grace)
        # instead of for the whole attempt.
        self._recorded: asyncio.Event | None = None

    def record(self, *, has_record: bool, has_pid: bool) -> None:
        # ``none`` means the seam returned (None, None). On a peer, that
        # answer can also reflect a failed relay; it is not proof of absence.
        if has_record:
            result = OwnerLookupResult.RECORD
        elif has_pid:
            result = OwnerLookupResult.PID_ONLY
        else:
            result = OwnerLookupResult.NONE
        if self._during_acquire is not None:
            self._during_acquire = result
        mark("a.attach.owner_lookup", acquire_id=self._acquire_id, result=result)
        recorded = self._recorded
        if recorded is not None:
            recorded.set()

    async def wait_recorded(self, timeout: float) -> OwnerLookupResult:
        """Wait up to ``timeout`` for the lookup to be observed, then report it.

        Only a traced acquire whose attach grace was skipped calls this: it
        needs the claim-mirror lookup that justified the skip attributed at
        acquire exit, without waiting for the whole attach attempt. An
        already-recorded (or already-frozen) observation returns at once; a
        slow or blocked lookup leaves ``UNKNOWN`` at timeout.
        """
        if self._during_acquire is None or self._during_acquire is not OwnerLookupResult.UNKNOWN:
            return self._during_acquire or OwnerLookupResult.UNKNOWN
        event = self._recorded
        if event is None:
            event = self._recorded = asyncio.Event()
        with suppress(TimeoutError):
            await asyncio.wait_for(event.wait(), timeout=timeout)
        result = self._during_acquire
        return result if result is not None else OwnerLookupResult.UNKNOWN

    def finish_acquire(self) -> OwnerLookupResult:
        result = self._during_acquire
        self._during_acquire = None
        return result if result is not None else OwnerLookupResult.UNKNOWN


class ColdWorkerPhase(StrEnum):
    """The selected worker handoffs, never request-supplied labels."""

    MODEL_SYNTHESIS = "model_synthesis"
    ACCOUNT_CONTEXT = "account_context"
    DURABLE_VALIDATE = "durable_validate"


_P = ParamSpec("_P")
_T = TypeVar("_T")


class ColdOpenTrace:
    """A bounded summary per cold call, plus worker timing for desktop acquires.

    Phases include scheduling time in existing awaits. The final row also closes
    failed/cancelled calls, with no exception text or extra task/thread/timer.
    Construct only behind ``enabled()`` so disabled opens read no new clocks.
    Session + span joins the enclosing acquire when supplied; otherwise epoch
    interval + a fresh span disambiguates
    concurrent cold calls for the same session without a global registry.
    """

    def __init__(self, session_id: str, span: str | None = None) -> None:
        self.fields: dict[str, object] = {
            "session": session_id,
            "span": span or uuid4().hex,
            "started_at": time.time() * 1000.0,
        }
        self.started = time.monotonic()
        self._acquire_id = span or None
        # Non-acquire cold opens still have summaries but no existing acquire
        # ID to join to. Worker samples live only on this acquire's trace.
        self._workers: dict[ColdWorkerPhase, tuple[int, int, int, int, int]] | None = (
            {} if self._acquire_id is not None else None
        )

    async def worker(
        self, phase: ColdWorkerPhase, func: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs
    ) -> _T:
        """Measure an existing ``to_thread`` call without moving or owning its work.

        Submit→start includes handoff, executor queuing and worker scheduling;
        end→resume includes future delivery and loop scheduling. Neither alone
        proves saturation or a blocked loop. The CPU delta belongs to the same
        worker thread; wall without CPU does not identify who held the GIL.
        """
        return await self._measured(phase, func, args, kwargs, open_io.offload)

    async def worker_blocking(
        self, phase: ColdWorkerPhase, func: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs
    ) -> _T:
        """``worker`` for a call that can BLOCK (a socket wait, its own event loop).

        The same sample, but the call goes to ``open_io.offload_blocking`` --
        never the bounded parse lane, which ``resolve_context_metadata``'s
        ``asyncio.run`` resolve would hold for the whole resolve.
        """
        return await self._measured(phase, func, args, kwargs, open_io.offload_blocking)

    async def _measured(
        self,
        phase: ColdWorkerPhase,
        func: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        run_off_loop: Callable[..., Awaitable[Any]],
    ) -> Any:
        workers = self._workers
        if workers is None:
            return await run_off_loop(func, *args, **kwargs)

        sample: tuple[int, int, int] | None = None

        def run() -> Any:
            nonlocal sample
            started = cpu_started = None
            # Publish only a complete numeric tuple, without I/O or locks on
            # the measured worker. The original to_thread Future delivers it.
            with suppress(Exception):
                started = time.monotonic_ns()
                cpu_started = time.thread_time_ns()
            try:
                return func(*args, **kwargs)
            finally:
                if started is not None and cpu_started is not None:
                    with suppress(Exception):
                        cpu_ns = time.thread_time_ns() - cpu_started
                        sample = (started, time.monotonic_ns(), cpu_ns)

        try:
            submitted = time.monotonic_ns()
        except Exception:  # noqa: BLE001 — failed diagnostics are not failed work
            submitted = None
        if submitted is None:
            return await run_off_loop(func, *args, **kwargs)

        cancelled = False
        try:
            return await run_off_loop(run)
        except asyncio.CancelledError:
            # Don't join the original worker or read a sample that it may
            # still be writing. Cancellation is not result delivery.
            cancelled = True
            raise
        finally:
            if not cancelled and sample is not None:
                with suppress(Exception):
                    resumed = time.monotonic_ns()
                    started, ended, cpu_ns = sample
                    if submitted <= started <= ended <= resumed and cpu_ns >= 0:
                        workers[phase] = (submitted, started, ended, resumed, cpu_ns)

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        started = time.monotonic()
        try:
            yield
        finally:
            self.fields[name + "_ms"] = round((time.monotonic() - started) * 1000.0, 3)

    def finish(self, outcome: str) -> None:
        mark(
            "cold.summary",
            (time.monotonic() - self.started) * 1000.0,
            outcome=outcome,
            **self.fields,
        )
        # Bound output to one row per constant phase, after the existing
        # state install and summary. The acquire ID is the only correlation
        # value; no session, model, checkpoint or exception data enter here.
        if self._workers is not None:
            with suppress(Exception):
                for phase in ColdWorkerPhase:
                    sample = self._workers.get(phase)
                    if sample is not None:
                        submitted, started, ended, resumed, cpu_ns = sample
                        mark(
                            "cold.worker",
                            acquire_id=self._acquire_id,
                            phase=phase.value,
                            submit_ns=submitted,
                            worker_start_ns=started,
                            worker_end_ns=ended,
                            resume_ns=resumed,
                            worker_cpu_ns=cpu_ns,
                        )
