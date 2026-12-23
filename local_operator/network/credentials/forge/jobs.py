"""The owner's job table: long forge work, off the relay's shared workers.

A clone can take minutes, and the relay's few slow workers also serve credential borrows, so
a forge request only STARTS a job and the borrower polls. Each worker has its own two threads:
one organization whose forge hangs cannot hold up another.

Every subprocess runs in its own process group so that turning access off can end the whole
tree (git starts helpers of its own) and not just the process this module knows about.
"""

from __future__ import annotations

import base64
import collections
import contextlib
import logging
import os
import secrets
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from local_operator.network.credentials.forge.errors import REFUSAL_CODES, ForgeRefusal
from local_operator.network.credentials.forge.workers import ForgeWorker
from local_operator.network.sync import SYNC_CHUNK_BYTES

logger = logging.getLogger(__name__)

THREADS_PER_WORKER = 2
MAX_QUEUED = 64
#: One device may not use up what the others need, so these count per device, over all workers.
MAX_WAITING_PER_DEVICE = 32
MAX_UPLOADS_PER_DEVICE = 4
#: A borrower polls every second, and goes on for half a minute when the link drops. A job nobody
#: has asked about for this long is ended: its borrower was stopped and could not say so.
ABANDONED_S = 60.0
#: Finished jobs kept per device: those that hold a file until it is read, and the rest. Counted
#: apart, so that many small answers cannot push out a pack somebody is still downloading.
MAX_DOWNLOADS = 8
#: Finished downloads one device may hold on disk at once. Ordinary 250 MiB clones and fetches
#: fit (two of them fit side by side); one download larger than this is admitted only when the
#: device holds nothing else, so a single very large fetch still completes.
MAX_HELD_DOWNLOAD_BYTES = 512 * 1024 * 1024
#: A released download keeps its final chunk for a retry. Polling never extends this fixed
#: grace, and a device keeps at most this many released jobs/tails (4 MiB of tails at the
#: 512 KiB chunk size), evicting the oldest released ones first. Longer than the client's
#: 60 s ask timeout plus its reconnect allowance, so a retry after a silent timeout replays.
RELEASED_GRACE_S = 120.0
MAX_DOWNLOAD_TAILS = MAX_DOWNLOADS
MAX_DOWNLOAD_TAIL_BYTES = MAX_DOWNLOAD_TAILS * SYNC_CHUNK_BYTES
MAX_ANSWERS = 256
FINISHED_TTL_S = 600.0
JOB_DEADLINE_S = 1800.0
#: An upload ends when no byte arrives for this long. It holds disk, never a thread.
UPLOAD_IDLE_S = 60.0
#: TERM lets git remove its lock and temporary files; the whole cut-off has two seconds.
KILL_GRACE_S = 0.5
KILL_WAIT_S = 1.8
CLOSE_WAIT_S = 1.0
MAX_OUTPUT_BYTES = 32 * 1024 * 1024
_STDERR_TAIL_BYTES = 16 * 1024
_IDLE_THREAD_S = 30.0

#: Memory and file size for a command that reads a borrower's objects. The second line behind
#: ``packscan``. ``-d`` counts heap and private mappings on Linux, not mapped packs; macOS does
#: not enforce it, and there ``GIT_ALLOC_LIMIT`` (``gitexec``) is what holds.
UNTRUSTED_MEMORY_BYTES = 2 * 1024**3
_UNTRUSTED_FILE_BLOCKS = 2 * 1024 * 1024  # of 512 bytes
_LIMITED = 'ulimit -d "$0" 2>/dev/null; ulimit -f "$1" 2>/dev/null; shift; exec "$@"'


def forge_root(root: Path) -> Path:
    """Where the owner keeps mirrors and job files."""
    return Path(root) / "network" / "forge"


@dataclass(frozen=True)
class Completed:
    returncode: int
    stdout: bytes
    stderr: str


class UploadPending(BaseException):
    """Not an error: the job goes on once its upload is complete (:meth:`ForgeJob.receive`).

    Not an ``Exception``, so a handler's own catch-all cannot take it for a failure.
    """

    def __init__(self, size: int) -> None:
        super().__init__(size)
        self.size = size


class ForgeJob:
    """One operation. ``run``, ``receive`` and ``serve`` are for the handler's thread only."""

    def __init__(
        self,
        jobs: ForgeJobs,
        worker_name: str,
        device_id: str,
        verb: str,
        request_id: str,
        fn: Callable[[ForgeJob], dict[str, Any]],
    ) -> None:
        self.id = secrets.token_hex(16)
        self.worker_name = worker_name
        self.device_id = device_id
        self.verb = verb
        self.request_id = request_id
        self.state = "queued"
        self.result: dict[str, Any] | None = None
        self.error: ForgeRefusal | None = None
        self.touched = time.monotonic()
        self._fn = fn
        self._jobs = jobs
        self._dir = jobs.jobs_dir / self.id
        self._deadline = 0.0
        self._cond = threading.Condition()
        self._killed: ForgeRefusal | None = None
        self._kill_event = threading.Event()
        self._proc: subprocess.Popen[bytes] | None = None
        self._upload: Path | None = None
        self._upload_size = 0
        self._received = 0
        #: Set once the forge may have been changed: what happened is then reported as it is,
        #: even when the job was ended meanwhile.
        self.settled = False
        #: Ends what the job holds at the forge. A thread inside a call there unwinds on its own
        #: time, so a kill does not leave this to it.
        self.on_kill: Callable[[], object] = lambda: None
        #: When the last upload byte arrived. A poll does not count.
        self._fed = 0.0
        self._download: Path | None = None
        self._download_size = 0
        self._download_released = False
        #: The last chunk, kept after EOF so a retried final chunk gets the same bytes.
        self._download_tail: tuple[int, int, bytes] | None = None
        self._download_released_at = 0.0
        self._setup_done = False
        self._pending: tuple[dict[str, Any] | None, ForgeRefusal | None] | None = None
        self._files = 0

    # -- for handlers --------------------------------------------------------

    @property
    def dir(self) -> Path:
        """This job's private folder, removed with the job."""
        self._dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        return self._dir

    def check(self) -> None:
        """Stop here if the job was ended or ran out of time."""
        self._end_if_abandoned()
        if self._killed is not None:
            raise self._killed
        if self._deadline and time.monotonic() > self._deadline:
            raise ForgeRefusal("forge_error", "the operation took too long and was stopped")

    def _end_if_abandoned(self) -> None:
        if time.monotonic() - self.touched > ABANDONED_S and not self.settled:
            self._kill(ForgeRefusal("forge_error", "the operation was given up by its device"))

    def allow(self, seconds: float) -> None:
        """Time to find out what a command that ran out of it has done. Never revives a kill."""
        self._deadline = time.monotonic() + seconds

    def wait(self, seconds: float) -> None:
        """Sleep that ends at once when the job is killed."""
        self._kill_event.wait(seconds)
        self.check()

    def run(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path | None = None,
        stdin: bytes | Path | None = None,
        stdout: Path | None = None,
        timeout: float = JOB_DEADLINE_S,
        limited: bool = False,
        file_bytes: int | None = None,
    ) -> Completed:
        """Run one command in its own process group and wait for it.

        Input and output go through files in the job's folder: no pipe can fill up and block,
        and output of any size stays out of the relay's memory. ``limited`` caps the command's
        own memory and the files it writes.

        A relay that is killed outright (SIGKILL) cannot end the command. It then runs on until
        it is done or its network limits stop it: a parent-death signal would reach git, but not
        the transport process below it, which is the one that talks to the forge.
        """
        self.check()
        if limited and os.name != "nt":
            # Set by a shell that then becomes the command: a ``preexec_fn`` is not safe here,
            # because the relay has other threads.
            blocks = _UNTRUSTED_FILE_BLOCKS
            if file_bytes is not None:
                blocks = max(1, file_bytes // 512)
            sizes = (str(UNTRUSTED_MEMORY_BYTES // 1024), str(blocks))
            argv = ["/bin/sh", "-c", _LIMITED, *sizes, *argv]
        self._files += 1
        base = self.dir / f"run-{self._files}"
        out_path = stdout or base.with_suffix(".out")
        err_path = base.with_suffix(".err")
        in_path = stdin if isinstance(stdin, Path) else None
        if isinstance(stdin, bytes):
            in_path = base.with_suffix(".in")
            in_path.write_bytes(stdin)
        try:
            with (
                open(in_path or os.devnull, "rb") as source,
                open(out_path, "wb") as out,
                open(err_path, "wb") as err,
            ):
                with self._cond:
                    # Under the lock kill() takes: a kill lands either before the start
                    # (nothing runs) or after it (the group is known and is signalled).
                    self.check()
                    proc = self._proc = subprocess.Popen(
                        list(argv),
                        stdin=source,
                        stdout=out,
                        stderr=err,
                        env=dict(env),
                        cwd=cwd or self.dir,
                        start_new_session=True,
                    )
                code = self._wait_group(proc, time.monotonic() + timeout)
            self.check()
            data = b""
            if stdout is None:
                if out_path.stat().st_size > MAX_OUTPUT_BYTES:
                    raise ForgeRefusal("too_large", "the operation produced too much output")
                data = out_path.read_bytes()
            with open(err_path, "rb") as handle:
                handle.seek(max(0, err_path.stat().st_size - _STDERR_TAIL_BYTES))
                tail = handle.read().decode("utf-8", "replace")
            return Completed(code, data, tail)
        finally:
            err_path.unlink(missing_ok=True)
            if stdout is None:
                out_path.unlink(missing_ok=True)
            if isinstance(stdin, bytes) and in_path is not None:
                in_path.unlink(missing_ok=True)

    def _wait_group(self, proc: subprocess.Popen[bytes], until: float) -> int:
        """Wait for the leader, then make sure nothing of its group outlives it."""
        until = min(until, self._deadline or until)
        force_at: float | None = None
        delay = 0.002
        while True:
            with self._cond:
                # Reaping under the lock keeps the group id ours whenever kill() signals it.
                code = proc.poll()
                if code is not None:
                    _signal_group(proc.pid, force=True)
                    self._proc = None
                    self._cond.notify_all()
                    return code
            self._end_if_abandoned()
            now = time.monotonic()
            if force_at is None and (self._killed is not None or now > until):
                if self._killed is None:
                    self._deadline = now - 1  # reported by check()
                _signal_group(proc.pid, force=False)
                force_at = now + KILL_GRACE_S
            elif force_at is not None and now > force_at:
                _signal_group(proc.pid, force=True)
            if force_at is not None:
                time.sleep(0.01)
            else:
                self._kill_event.wait(delay)
                delay = min(delay * 1.5, 0.05)

    @property
    def uploaded(self) -> Path | None:
        """The finished upload, or ``None`` while there is none."""
        return self._upload if self._upload_size and self._received == self._upload_size else None

    def receive(self, size: int, limit: int) -> Path:
        """The borrower's upload of exactly ``size`` bytes.

        IT DOES NOT WAIT. Until the bytes are here it raises :class:`UploadPending`, which gives
        the thread back; when they are, the handler is run again FROM ITS START and this
        returns. So a handler changes nothing before it calls this.
        """
        if self.uploaded is not None:
            return self.uploaded
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ForgeRefusal("forge_error", "the upload size is missing or not a number")
        if size > limit:
            raise ForgeRefusal(
                "too_large", f"this push is over the {limit // (1024 * 1024)} MiB limit"
            )
        raise UploadPending(size)

    def serve(self, path: Path) -> int:
        """Offer ``path`` for ``chunk_get`` once the job is done; returns its size."""
        size = path.stat().st_size
        self._download = path
        self._download_size = size
        self._download_tail = None
        self._download_released_at = 0.0
        return size

    # -- for the table -------------------------------------------------------

    def _kill(self, cause: ForgeRefusal) -> None:
        with self._cond:
            if self._killed is None:
                self._killed = cause
            self._kill_event.set()
            if self._proc is not None and self._proc.returncode is None:
                _signal_group(self._proc.pid, force=False)
            if self.state in ("waiting", "waiting_download", "receiving"):  # no thread to finish
                self.state = "failed"
                self.touched = time.monotonic()
                self._discard()
            self._cond.notify_all()
        self.on_kill()

    def _wait_quiet(self, until: float) -> bool:
        with self._cond:
            while self._proc is not None:
                left = until - time.monotonic()
                if left <= 0:
                    return False
                self._cond.wait(left)
        return True

    def _put(self, offset: int, data: bytes) -> tuple[int, bool]:
        """Bytes received so far, and whether this chunk was the one that completed them."""
        with self._cond:
            self.check()
            if self._upload_size and offset + len(data) <= self._received:
                return self._received, False  # its reply was lost; do not append it twice
            if self.state != "receiving" or self._upload is None:
                raise ForgeRefusal("forge_error", "this operation is not waiting for an upload")
            if offset != self._received:
                raise ForgeRefusal("forge_error", "upload chunks must arrive in order")
            if offset + len(data) > self._upload_size:
                refusal = ForgeRefusal("too_large", "the upload is larger than announced")
                self._kill(refusal)
                raise refusal
            with open(self._upload, "ab") as handle:
                handle.write(data)
            self._received += len(data)
            self._fed = time.monotonic()
            complete = self._received == self._upload_size
            if complete:
                self.state = "queued"
            return self._received, complete

    def _view(self) -> dict[str, Any]:
        with self._cond:
            view: dict[str, Any] = {
                "job": self.id,
                "state": (
                    "running"
                    if self.state in ("waiting", "waiting_download", "receiving")
                    else self.state
                ),
                "receiving": self.state == "receiving",
                "received": self._received,
            }
            if self._killed is not None and not self.settled:
                view.update(state="failed", error=self._killed.to_detail())
            elif self.error is not None:
                view["error"] = self.error.to_detail()
            elif self.state == "done":
                view["result"] = self.result
            return view

    def _execute(self) -> None:
        with self._cond:
            if self._killed is not None:
                self.state = "failed"
                self._discard()
                return
            if self._setup_done:
                result, error = self._pending or (None, None)
                self._finish(result, error)
                return
            self.state = "running"
            self._deadline = time.monotonic() + JOB_DEADLINE_S
        result: dict[str, Any] | None = None
        error: ForgeRefusal | None = None
        try:
            result = self._fn(self)
        except UploadPending as pending:
            self._await_upload(pending.size)
            return
        except ForgeRefusal as exc:
            error = exc
        except Exception as exc:  # noqa: BLE001 — a handler fault is an answer, not a dead thread
            # The type only: an exception's text can quote a header or a command environment.
            logger.warning("forge job %s failed: %s", self.verb, type(exc).__name__)
            error = ForgeRefusal("forge_error", "the owner device could not run this operation")
        with self._cond:
            self._pending = (result, error)
            self._setup_done = True
        self._finish(result, error)

    def _finish(self, result: dict[str, Any] | None, error: ForgeRefusal | None) -> None:
        defer = False
        dropped: Path | None = None
        with self._jobs._cond:  # jobs -> job lock order everywhere
            with self._cond:
                self.result, self.error = result, error
                if error is None and self._download is not None:
                    if self._jobs.download_slot(self):
                        self.state = "done"
                        self.touched = time.monotonic()
                    elif self._killed is not None:
                        self.state = "failed"
                        self.touched = time.monotonic()
                    else:
                        # Do not keep a full pack on disk while waiting for a slot: the next
                        # turn rebuilds it, so a device cannot fill the disk with waiting copies.
                        dropped = self._download
                        self._download = None
                        # Keep _download_size: _next uses it to reserve this job's bytes
                        # when it is picked again, before the handler rebuilds the pack.
                        self._pending = None
                        self._setup_done = False
                        self.state = "waiting_download"
                        self.touched = time.monotonic()
                        defer = True
                else:
                    self.state = "done" if error is None else "failed"
                    self.touched = time.monotonic()
            if defer:
                self._jobs._cond.notify_all()
        if dropped is not None:
            with contextlib.suppress(OSError):
                dropped.unlink()
        if not defer and (
            self.error is not None or self._killed is not None or self._download is None
        ):
            self._discard()

    def _await_upload(self, size: int) -> None:
        # Only now, with the handler unwound: the last chunk may arrive at once and start it
        # again on the other thread.
        with self._cond:
            if self._killed is not None:
                self.state = "failed"
                self._discard()
                return
            self._upload_size, self._deadline = size, 0.0
            self.state = "waiting"
        self._jobs.admit_upload(self)

    def _open_upload(self) -> None:
        with self._cond:
            if self.state == "waiting":
                self._upload = self.dir / "upload"
                self._upload.write_bytes(b"")
                self._fed = time.monotonic()
                self.state = "receiving"

    def _discard(self) -> None:
        with self._cond:  # the job's thread and a cancel can both get here
            self._download = None
            self._download_size = 0
            self._download_released = True
            self._download_tail = None
            self._download_released_at = 0.0
            shutil.rmtree(self._dir, ignore_errors=True)


def _signal_group(pid: int, *, force: bool) -> None:
    """Signal the group ``pid`` leads. A group that is already gone is fine."""
    try:
        if os.name == "nt":  # pragma: no cover - Windows has no process groups to signal
            from local_operator.procstate import terminate_process_tree

            terminate_process_tree(pid, force=force)
        else:
            os.killpg(pid, signal.SIGKILL if force else signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        # macOS answers EPERM for a group whose only members are zombies.
        pass


class _Lane:
    def __init__(self) -> None:
        self.queue: collections.deque[ForgeJob] = collections.deque()
        self.running: list[ForgeJob] = []
        self.threads = 0
        self.idle = 0
        self.last_device = ""


class ForgeJobs:
    """The job table of one relay. Thread-safe."""

    def __init__(self, server: Any) -> None:
        self.server = server
        self.jobs_dir = forge_root(server.root) / "jobs"
        # Jobs live in memory, so anything here belongs to a relay that is gone.
        shutil.rmtree(self.jobs_dir, ignore_errors=True)
        self._cond = threading.Condition()
        self._jobs: dict[str, ForgeJob] = {}
        self._lanes: dict[str, _Lane] = {}
        self._closed = False
        self._pruned_at = 0.0

    def start(
        self,
        worker: ForgeWorker,
        device_id: str,
        verb: str,
        fn: Callable[[ForgeJob], dict[str, Any]],
        request_id: str,
    ) -> dict[str, Any]:
        """Queue ``fn``. The same ``request_id`` again returns its first job, unless that failed."""
        with self._cond:
            if self._closed:
                raise ForgeRefusal("forge_error", "the owner device is shutting down")
            self._sweep()
            asked = (worker.name, device_id, verb, request_id)
            for job in self._jobs.values():
                # A job that failed or was ended is not reused: the retry must reach the
                # handler, which may know that the forge took the first request after all.
                if (
                    request_id
                    and (job.worker_name, job.device_id, job.verb, job.request_id) == asked
                    and job.state != "failed"
                    and job._killed is None
                ):
                    return {"job": job.id}
            waiting = sum(
                job.device_id == device_id
                and job.state in ("queued", "waiting", "waiting_download")
                for job in self._jobs.values()
            )
            if waiting >= MAX_WAITING_PER_DEVICE:
                raise ForgeRefusal(
                    "forge_error", "too many operations of this device are waiting; try again soon"
                )
            lane = self._lanes.setdefault(worker.name, _Lane())
            if len(lane.queue) >= MAX_QUEUED:
                raise ForgeRefusal(
                    "forge_error", f"too many {worker.name} operations are waiting; try again soon"
                )
            job = ForgeJob(self, worker.name, device_id, verb, request_id, fn)
            self._jobs[job.id] = job
            self._enqueue(lane, job)
            return {"job": job.id}

    def _enqueue(self, lane: _Lane, job: ForgeJob) -> None:
        """Hand ``job`` to a thread of its worker. Caller holds the lock."""
        lane.queue.append(job)
        if lane.idle < len(lane.queue) and lane.threads < THREADS_PER_WORKER:
            lane.threads += 1
            threading.Thread(
                target=self._work, args=(lane,), name=f"forge-{job.worker_name}", daemon=True
            ).start()
        self._cond.notify_all()

    def poll(self, job_id: str, device_id: str) -> dict[str, Any]:
        job = self._find(job_id, device_id)
        if job.state == "waiting":
            self.admit_upload(job)
        return job._view()

    def chunk_put(self, job_id: str, device_id: str, offset: int, data: bytes) -> dict[str, Any]:
        job = self._find(job_id, device_id)
        if len(data) > SYNC_CHUNK_BYTES:
            raise ForgeRefusal("too_large", "one upload chunk is over the limit")
        if not data or not _is_offset(offset):
            raise ForgeRefusal("forge_error", "the upload chunk is malformed")
        received, complete = job._put(offset, data)
        if complete:
            with self._cond:
                self._enqueue(self._lanes[job.worker_name], job)
        return {"received": received}

    def admit_upload(self, job: ForgeJob) -> None:
        """Let ``job`` receive its upload, unless its device has as many as it may have.

        Each holds up to a full pack on disk. One more waits, and is asked again at each poll.
        """
        with self._cond:
            open_now = sum(
                other.device_id == job.device_id
                and other._upload is not None
                and other.state not in ("done", "failed")
                for other in self._jobs.values()
            )
            if open_now < MAX_UPLOADS_PER_DEVICE:
                job._open_upload()

    def chunk_get(self, job_id: str, device_id: str, offset: int, limit: int) -> dict[str, Any]:
        job = self._find(job_id, device_id)
        if not _is_offset(offset) or not _is_offset(limit) or limit == 0:
            raise ForgeRefusal("forge_error", "the download request is malformed")
        with self._cond:
            with job._cond:
                path = job._download
                released = job._download_released
                tail = job._download_tail
                state = job.state
                killed = job._killed
        if state != "done" or path is None or killed is not None:
            raise ForgeRefusal("forge_error", "this operation has nothing to download")
        if released:
            if tail is None or offset != tail[0] or min(limit, SYNC_CHUNK_BYTES) < len(tail[2]):
                raise ForgeRefusal("forge_error", "this operation has nothing to download")
            return {
                "data": base64.b64encode(tail[2]).decode("ascii"),
                "offset": offset,
                "size": tail[1],
                "eof": True,
            }
        try:
            with open(path, "rb") as handle:
                size = os.fstat(handle.fileno()).st_size
                handle.seek(offset)
                data = handle.read(min(limit, SYNC_CHUNK_BYTES))
        except OSError as exc:
            raise ForgeRefusal("forge_error", "the download is no longer available") from exc
        eof = offset + len(data) >= size
        if eof:
            with self._cond:
                with job._cond:
                    # Publish the tail before the released flag a retry reads under the lock.
                    job._download_tail = (offset, size, data)
                    job._download_released = True
                    job._download_released_at = time.monotonic()
                    job._download_size = 0
                self._prune_released(job._download_released_at)
                self._cond.notify_all()
            # The whole file has been read: free its disk now rather than waiting for a sweep.
            with contextlib.suppress(OSError):
                path.unlink()
        return {
            "data": base64.b64encode(data).decode("ascii"),
            "offset": offset,
            "size": size,
            "eof": eof,
        }

    def _held_downloads(self, job: ForgeJob) -> list[ForgeJob]:
        """Other finished downloads held on disk for ``job``'s device. Holds the lock."""
        return [
            other
            for other in self._jobs.values()
            if other.device_id == job.device_id
            and other.id != job.id
            and other.state == "done"
            and other._download is not None
            and not other._download_released
        ]

    def downloads_used(self, job: ForgeJob) -> int:
        """Downloads held by ``job``'s device, excluding ``job`` itself. Holds the lock."""
        return len(self._held_downloads(job))

    def download_bytes_used(self, job: ForgeJob) -> int:
        """Bytes of other downloads held for ``job``'s device. Holds the lock."""
        return sum(other._download_size for other in self._held_downloads(job))

    def download_slot(self, job: ForgeJob) -> bool:
        """Whether a waiting download may be admitted now. Holds the lock."""
        if self.downloads_used(job) >= MAX_DOWNLOADS:
            return False
        held = self.download_bytes_used(job)
        if job._download_size > MAX_HELD_DOWNLOAD_BYTES:
            return held == 0
        return held + job._download_size <= MAX_HELD_DOWNLOAD_BYTES

    def cancel(self, job_id: str, device_id: str) -> dict[str, Any]:
        """End a job, or release a finished one's files."""
        job = self._find(job_id, device_id)
        self._end([job], ForgeRefusal("forge_error", "the operation was cancelled"))
        return {"job": job_id}

    def kill(
        self,
        worker_name: str | None = None,
        device_id: str | None = None,
        cause: ForgeRefusal | str = "access_off",
    ) -> int:
        """End every matching job and drop its files; returns once their processes are gone.

        ``None`` matches everything, so a panic is ``kill(cause=...)``.
        """
        if not isinstance(cause, ForgeRefusal):
            text = "access was turned off while this was running"
            cause = (
                ForgeRefusal(cause, text)
                if cause in REFUSAL_CODES
                else ForgeRefusal("forge_error", f"the operation was stopped: {cause}")
            )
        with self._cond:
            jobs = [
                job
                for job in self._jobs.values()
                if worker_name in (None, job.worker_name) and device_id in (None, job.device_id)
            ]
        return self._end(jobs, cause)

    def close(self) -> None:
        """Relay shutdown: nothing this table started may outlive it."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self.kill(cause=ForgeRefusal("forge_error", "the owner device is shutting down"))
        until = time.monotonic() + CLOSE_WAIT_S
        with self._cond:
            # A thread inside a forge API call ends on its own timeout; do not wait for that.
            while any(lane.threads for lane in self._lanes.values()):
                if not self._cond.wait(max(0.0, until - time.monotonic())):
                    break
        shutil.rmtree(self.jobs_dir, ignore_errors=True)

    # -- internals -----------------------------------------------------------

    def _end(self, jobs: list[ForgeJob], cause: ForgeRefusal) -> int:
        ended = 0
        for job in jobs:
            finished = job.state in ("done", "failed")
            ended += not finished
            job._kill(cause)
            if finished:
                job._discard()
        until = time.monotonic() + KILL_WAIT_S
        for job in jobs:
            if not job._wait_quiet(until):
                logger.warning("forge job %s did not stop in time", job.verb)
        return ended

    def _find(self, job_id: str, device_id: str) -> ForgeJob:
        with self._cond:
            now = time.monotonic()
            if now - self._pruned_at >= 0.05:
                self._prune_released(now)
            job = self._jobs.get(job_id) if isinstance(job_id, str) else None
            if job is not None and (
                job._download is not None
                and job._download_released
                and now - (job._download_released_at or now) > RELEASED_GRACE_S
            ):
                del self._jobs[job.id]
                job._discard()
                job = None
            if job is None or not device_id or job.device_id != device_id:
                # One answer for both: another device's job must not be observable.
                raise ForgeRefusal("forge_error", "there is no such operation")
            job.touched = now
            return job

    def _prune_released(self, now: float) -> None:
        """Bound released downloads and their retry tails, independently of polling.

        Holds the lock. Released jobs keep one final chunk for a retry: they expire after a
        fixed grace from release, and each device keeps at most MAX_DOWNLOAD_TAILS tails /
        MAX_DOWNLOAD_TAIL_BYTES, evicting the oldest released jobs.
        """
        self._pruned_at = now
        released: dict[str, list[ForgeJob]] = {}
        for job in list(self._jobs.values()):
            if job._download is None or not job._download_released:
                continue
            released_at = job._download_released_at or now
            if now - released_at > RELEASED_GRACE_S:
                del self._jobs[job.id]
                job._discard()
                continue
            released.setdefault(job.device_id, []).append(job)
        for jobs in released.values():
            jobs.sort(key=lambda job: job._download_released_at)
            while jobs and (
                len(jobs) > MAX_DOWNLOAD_TAILS
                or sum(len(job._download_tail[2]) if job._download_tail else 0 for job in jobs)
                > MAX_DOWNLOAD_TAIL_BYTES
            ):
                victim = jobs.pop(0)
                del self._jobs[victim.id]
                victim._discard()

    def _sweep(self) -> None:
        """End stalled uploads and abandoned jobs, and drop finished jobs nobody came back for.

        Holds the lock."""
        now = time.monotonic()
        for job in self._jobs.values():
            if job.state == "receiving" and now - job._fed > UPLOAD_IDLE_S:
                job._kill(ForgeRefusal("forge_error", "the upload stopped part-way"))
            elif job.state in ("queued", "waiting", "waiting_download"):  # running ones self-check
                job._end_if_abandoned()
        self._prune_released(now)
        finished = sorted(
            (job for job in self._jobs.values() if job.state in ("done", "failed")),
            key=lambda job: job.touched,
            reverse=True,
        )
        downloads: collections.Counter[str] = collections.Counter()
        download_bytes: collections.Counter[str] = collections.Counter()
        answers: collections.Counter[str] = collections.Counter()
        for job in finished:
            expired = now - job.touched > FINISHED_TTL_S
            if job._download is not None:
                downloads[job.device_id] += 1
                download_bytes[job.device_id] += job._download_size
                over = downloads[job.device_id] > MAX_DOWNLOADS or (
                    downloads[job.device_id] > 1
                    and download_bytes[job.device_id] > MAX_HELD_DOWNLOAD_BYTES
                )
                # A download touched in the last minute may still be in flight; never drop it.
                old = now - job.touched > ABANDONED_S
                if expired or (over and old):
                    del self._jobs[job.id]
                    job._discard()
            else:
                answers[job.device_id] += 1
                if expired or answers[job.device_id] > MAX_ANSWERS:
                    del self._jobs[job.id]
                    job._discard()

    def _next(self, lane: _Lane) -> ForgeJob | None:
        """The oldest runnable job whose device has nothing running here; when a device already
        holds a thread, another device's job goes first. A waiting download also needs a slot."""
        busy = {job.device_id for job in lane.running}

        def runnable(job: ForgeJob) -> bool:
            waiting = job.state == "waiting_download" or (
                job._setup_done and job._download is not None and not job._download_released
            )
            return not waiting or self.download_slot(job)

        ready = [j for j in lane.queue if runnable(j)]
        if not ready:
            return None
        free = [j for j in ready if j.device_id not in busy]
        candidates = free or ready
        # Round-robin: after one device's job, another queued device goes next even if the
        # first device's jobs are fast enough that none is running at that instant.
        job = next((j for j in candidates if j.device_id != lane.last_device), candidates[0])
        lane.last_device = job.device_id
        lane.queue.remove(job)
        lane.running.append(job)
        return job

    def _work(self, lane: _Lane) -> None:
        while True:
            with self._cond:
                lane.idle += 1
                try:
                    until = time.monotonic() + _IDLE_THREAD_S
                    job = None
                    while not self._closed:
                        self._sweep()
                        job = self._next(lane)
                        if job is not None:
                            break
                        left = until - time.monotonic()
                        # The last thread stays while finished jobs still hold files.
                        if left <= 0 and (lane.threads > 1 or not self._jobs):
                            break
                        self._cond.wait(min(5.0, UPLOAD_IDLE_S))
                    if job is None:
                        lane.threads -= 1
                        self._cond.notify_all()
                        return
                finally:
                    lane.idle -= 1
            try:
                job._execute()
            finally:
                with self._cond:
                    lane.running.remove(job)
                    if job.state == "waiting_download" and job not in lane.queue:
                        lane.queue.append(job)
                    self._cond.notify_all()


def _is_offset(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0
