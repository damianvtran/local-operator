"""Read-only source helpers: streaming JSONL, SQLite snapshots, IDs, lock.

**The read-only contract is enforced by construction, not by discipline.**
JSONL is opened ``"r"``. SQLite is never opened in place: a private snapshot
copies the database plus any ``-wal``/``-shm`` into our config root, and the
copy is opened ``immutable=1``. Opening the original in ``mode=ro`` would make
SQLite create a ``-shm`` beside a WAL database — a write to a foreign root,
which the design forbids.

Everything else here is deliberately small: bounded streaming, stable ids, a
process-wide import lock and atomic writes for TARGET files only.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import sqlite3
import stat
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, TextIO

#: A single JSONL line larger than this is skipped rather than materialised.
MAX_LINE_BYTES = 16 * 1024 * 1024
#: Hard ceiling for one source body read; a larger file is refused, not streamed
#: forever (the design's resource bound).
MAX_SOURCE_BYTES = 512 * 1024 * 1024
#: Prefix hashed for the manifest fingerprint. Hashing all 33 MB of a job
#: transcript on every listing is wasted I/O; a 1 MiB prefix plus the stat tuple
#: distinguishes an in-place append from a rotation in practice.
FINGERPRINT_PREFIX = 1024 * 1024
#: Import lock older than this is stale even if its pid cannot be checked.
LOCK_STALE_SECONDS = 30 * 60


def imports_root(config: Path) -> Path:
    root = Path(config) / "imports"
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    return root


def source_exists(path: Path, *, directory: bool = False) -> bool:
    """Only absence is a negative probe. Path.is_* also hides permission errors."""
    try:
        mode = path.stat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        return False
    return stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode)


@dataclass(slots=True)
class BrowseStatus:
    """Per-request authority to prune missing picks, never shared by concurrent scans."""

    complete: bool = True

    def files(self, root: Path, *, subdirs: tuple[str, ...] | None = None) -> Iterator[Path]:
        # pathlib's glob silently omits inaccessible subtrees. Keep the other
        # rows, but don't turn that omission into evidence of a deletion.
        def on_error(error: OSError) -> None:
            if not isinstance(error, FileNotFoundError) or error.filename != str(root):
                self.complete = False

        for directory, children, files in os.walk(
            root, onerror=on_error, followlinks=subdirs is not None
        ):
            parent = Path(directory)
            if subdirs is not None:
                # Match explicit glob components (Pi's */ and Claude's */tmp/),
                # not arbitrary descendants. Only recursive ** declines links.
                depth = len(parent.relative_to(root).parts)
                if depth < len(subdirs):
                    component = subdirs[depth]
                    if component != "*":
                        children[:] = [name for name in children if name == component]
                    continue
                children.clear()
            for name in files:
                yield parent / name


def is_confined(root: Path, candidate: Path) -> bool:
    """True when ``candidate`` resolves inside ``root`` after symlinks.

    The source roots are the user's own harness directories, but a planted
    symlink must not turn "list my conversations" into "read /etc". A link whose
    real path escapes the detected root is skipped by the adapters.
    """
    try:
        root_real = Path(root).resolve()
        candidate_real = Path(candidate).resolve()
    except OSError:
        return False
    return candidate_real == root_real or root_real in candidate_real.parents


class AgentFileTooLarge(ValueError):
    """A confined auxiliary file exceeds its caller's byte limit."""


def _validate_components(components: tuple[str, ...]) -> None:
    if any(part in ("", ".", "..") or "/" in part or "\\" in part for part in components):
        raise ValueError("agent file components must be single names")


@contextlib.contextmanager
def open_source_directory(root: Path | int, *components: str) -> Iterator[int]:
    """Walk from a trusted root (or pinned fd) without following any links.

    Resolve-then-open leaves a swap window. Pin directories at each step, and
    fail closed where descriptor-relative opens are unavailable.
    """
    _validate_components(components)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    directory = getattr(os, "O_DIRECTORY", 0)
    if not (nofollow and directory and os.open in os.supports_dir_fd):
        raise OSError("confined agent-file reads are unavailable")
    flags = os.O_RDONLY | nofollow | directory
    with contextlib.ExitStack() as stack:
        if isinstance(root, int):
            parent = root
        else:
            parent = os.open(root, flags)
            stack.callback(os.close, parent)
        for component in components:
            parent = os.open(component, flags, dir_fd=parent)
            stack.callback(os.close, parent)
        yield parent


@contextlib.contextmanager
def open_source_file(root: Path | int, *components: str, name: str) -> Iterator[BinaryIO]:
    """Open a regular source file read-only, never following a final symlink."""
    _validate_components((name,))
    with open_source_directory(root, *components) as parent:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise OSError("agent file is not a regular file")
            with os.fdopen(fd, "rb", closefd=False) as handle:
                yield handle
        finally:
            os.close(fd)


def read_agent_file(
    agent_dir: Path, name: str, *, subdirectory: str | None = None, limit: int
) -> bytes:
    """Read one bounded auxiliary file under a chosen source root."""
    components = () if subdirectory is None else (subdirectory,)
    with open_source_file(agent_dir, *components, name=name) as handle:
        if os.fstat(handle.fileno()).st_size > limit:
            raise AgentFileTooLarge
        data = handle.read(limit + 1)
        if len(data) > limit:
            raise AgentFileTooLarge
        return data


def fingerprint(path: Path) -> dict[str, Any]:
    """Cheap identity for a source body: stat plus a hashed prefix."""
    try:
        stat = Path(path).stat()
    except OSError:
        return {"size": 0, "mtime_ns": 0, "sha256_prefix": ""}
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            remaining = FINGERPRINT_PREFIX
            while remaining > 0:
                chunk = handle.read(min(65536, remaining))
                if not chunk:
                    break
                digest.update(chunk)
                remaining -= len(chunk)
    except OSError:
        return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256_prefix": ""}
    return {
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256_prefix": digest.hexdigest(),
    }


def sha256_stream_prefix(handle: BinaryIO, length: int) -> str:
    """Hash at most ``length`` bytes from a newly opened source handle."""
    digest = hashlib.sha256()
    remaining = max(0, int(length))
    while remaining > 0:
        chunk = handle.read(min(65536, remaining))
        if not chunk:
            break
        digest.update(chunk)
        remaining -= len(chunk)
    return digest.hexdigest()


def sha256_prefix(path: Path, length: int) -> str:
    """Hash exactly ``length`` leading bytes (bounded by a short read)."""
    with Path(path).open("rb") as handle:
        return sha256_stream_prefix(handle, length)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_jsonl(
    path: Path, *, stats: dict[str, int] | None = None
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Stream ``(line_number, object)`` from a JSONL file, bounded and tolerant.

    Malformed and oversized lines are skipped INDIVIDUALLY: a truncated tail
    (a live writer) must not discard the conversation before it. The one
    exception is a file over the total byte ceiling, which raises; importing
    half of a 2 GB body silently would be worse than telling the user.

    ``stats`` is the observability half: when supplied it receives
    ``skipped_lines``/``oversized_lines``/``malformed_lines`` so a caller can
    report that the source was partial instead of importing it as complete.
    Passing it is optional so the read-only listing paths stay allocation-free.
    """
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError:
        return
    if size > MAX_SOURCE_BYTES:
        raise ValueError(f"source exceeds the {MAX_SOURCE_BYTES} byte import cap")
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        yield from iter_jsonl_stream(handle, stats=stats)


def iter_jsonl_stream(
    handle: TextIO, *, stats: dict[str, int] | None = None, max_chars: int | None = None
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Parse the same logical lines from paths and already-confined descriptors."""

    def readline() -> str:
        nonlocal max_chars
        # Use the historical decoded-line limit, not a second UTF-8 byte cap.
        # A confined caller may separately bound the read even if the file grows.
        cap = MAX_LINE_BYTES + 1
        if max_chars is None:
            return handle.readline(cap)
        line = handle.readline(min(cap, max_chars))
        max_chars -= len(line)
        return line

    number = 0
    while line := readline():
        number += 1
        if len(line) > MAX_LINE_BYTES:
            if stats is not None:
                stats["skipped_lines"] = stats.get("skipped_lines", 0) + 1
                stats["oversized_lines"] = stats.get("oversized_lines", 0) + 1
            # Drain only this line in bounded pieces. Its suffix may itself
            # look like a valid JSON row; never mistake it for the next line.
            while line and not line.endswith("\n"):
                line = readline()
            continue
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except ValueError:
            if stats is not None:
                stats["skipped_lines"] = stats.get("skipped_lines", 0) + 1
                stats["malformed_lines"] = stats.get("malformed_lines", 0) + 1
            continue
        if isinstance(value, dict):
            yield number, value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [value for _, value in iter_jsonl(path)]


def read_head_tail_lines(
    handle: BinaryIO,
    *,
    file_size: int,
    head_bytes: int = 65_536,
    tail_bytes: int = 32_768,
) -> tuple[list[bytes], list[bytes], bool]:
    """Read complete head and tail lines from a seekable binary handle.

    Returns ``(head_lines, tail_lines, covered_entire_file)``. Small files
    (``file_size <= head_bytes + tail_bytes``) are read once in full so callers
    can run exact counts without duplicate I/O. Larger files read only bounded
    head and tail slices, dropping partial boundary lines so every returned
    line is complete (apart from an intentionally truncated final EOF line or
    an oversized line 1 capped at ``MAX_LINE_BYTES + 1``).
    """
    if file_size <= 0:
        return [], [], True
    if file_size <= head_bytes + tail_bytes:
        raw = handle.read(file_size + 1)
        if not raw:
            return [], [], True
        return raw.splitlines(keepends=True), [], True

    head = handle.read(head_bytes)
    head_lines: list[bytes]
    if not head:
        head_lines = []
    elif b"\n" not in head:
        # Line 1 exceeds head_bytes; extend bounded up to MAX_LINE_BYTES + 1
        # so large leading headers/messages still parse and oversized lines are
        # caught without unbounded reads.
        if len(head) > MAX_LINE_BYTES:
            head_lines = [head]
        else:
            remaining = MAX_LINE_BYTES - len(head) + 1
            extra = handle.readline(remaining)
            head_lines = [head + extra]
    else:
        last_nl = head.rfind(b"\n")
        head_lines = head[: last_nl + 1].splitlines(keepends=True)

    tail_start = max(0, file_size - tail_bytes)
    handle.seek(tail_start)
    tail = handle.read(tail_bytes + 1)
    tail_lines: list[bytes]
    if not tail:
        tail_lines = []
    else:
        first_nl = tail.find(b"\n")
        if first_nl < 0:
            tail_lines = []
        else:
            after = tail[first_nl + 1 :]
            tail_lines = after.splitlines(keepends=True) if after else []

    return head_lines, tail_lines, False


def stable_session_id(source: str, source_id: str, *, suffix: str = "") -> str:
    """Deterministic target id; ``suffix`` marks a copy of a changed source."""
    payload = f"lop-harness-import/v1\0{source}\0{source_id}{suffix}"
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def stable_entry_id(source: str, source_id: str, source_event_id: str, ordinal: int) -> str:
    payload = (
        f"lop-harness-import/v1/entry\0{source}\0{source_id}\0" f"{source_event_id}\0{ordinal}"
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def atomic_write_text(path: Path, text: str, *, mode: int = 0o600) -> None:
    """Publish complete bytes with ``os.replace`` and an fsync."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, delete=False, prefix=f".{path.name}."
        ) as handle:
            temporary = handle.name
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temporary)


@dataclass
class SourceSnapshot:
    """One copied SQLite database and the columns read from it."""

    path: Path
    original: Path


@contextlib.contextmanager
def sqlite_snapshot(config: Path, database: Path) -> Iterator[SourceSnapshot]:
    """Copy ``database`` (+ WAL/SHM) under the config root, then open the COPY.

    The copy is deleted on exit. A missing database raises ``FileNotFoundError``
    so the adapter can report "metadata unavailable" rather than an empty list.
    ``connect_snapshot`` deliberately uses a normal read-only connection so the
    copied WAL is replayed (see its docstring for the measured failure).
    """
    database = Path(database)
    if not database.exists():
        raise FileNotFoundError(database)
    stat = database.stat()
    key = hashlib.sha256(f"{database}\0{stat.st_size}\0{stat.st_mtime_ns}".encode()).hexdigest()[
        :16
    ]
    directory = imports_root(config) / "snapshots" / key
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = directory / database.name
    try:
        shutil.copy2(database, target)
        for suffix in ("-wal", "-shm"):
            side = Path(str(database) + suffix)
            if side.exists():
                shutil.copy2(side, Path(str(target) + suffix))
        yield SourceSnapshot(path=target, original=database)
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def connect_snapshot(snapshot: SourceSnapshot) -> sqlite3.Connection:
    """Open the private COPY read-only, allowing SQLite to replay its WAL.

    Deliberately NOT ``immutable=1``: that flag declares the database
    unchanging, so SQLite skips the ``-wal`` we just copied and a live Codex
    store (writer holding the WAL open) lists zero threads or fails with
    "no such table". The copy is already private to us; a normal read-only
    connection cannot reach the foreign original and still gets WAL replay.
    (Documented deviation from design §7, whose ``immutable=1`` prescription
    is what caused the invisible-thread failure.)
    """
    return sqlite3.connect(f"file:{snapshot.path}?mode=ro", uri=True, timeout=5)


class ImportLock:
    """One import job per process root; stale after 30 minutes or dead pid."""

    def __init__(self, config: Path):
        # Do not create <config>/imports here: constructing a service for a
        # read-only sources/preview call must not write. acquire() creates it.
        self.path = Path(config) / "imports" / ".lock"

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        payload = json.dumps({"pid": os.getpid(), "at": time.time()})
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            if not self._stale():
                return False
            with contextlib.suppress(OSError):
                self.path.unlink()
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                return False
        with os.fdopen(fd, "w") as handle:
            handle.write(payload)
        return True

    def _stale(self) -> bool:
        try:
            stat = self.path.stat()
        except OSError:
            return True
        if time.time() - stat.st_mtime > LOCK_STALE_SECONDS:
            return True
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            pid = int(payload.get("pid", 0))
        except (OSError, ValueError, TypeError):
            return True
        if pid <= 0:
            return True
        if os.name != "posix":
            # On Windows ``os.kill(pid, 0)`` is TerminateProcess, not a
            # liveness probe: it would KILL the process it is checking. The
            # mtime rule above is the only safe cross-platform signal there.
            return False
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        return False

    def release(self) -> None:
        with contextlib.suppress(OSError):
            self.path.unlink()
