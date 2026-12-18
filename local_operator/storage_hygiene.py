"""Auxiliary storage hygiene: launchd log copytruncate, exec/session log bounds & backups.

Runs periodically from ``session_factory``'s store-maintenance daemon thread
(under a cross-process non-blocking lock + 1-hour freshness stamp) to keep
every auxiliary store under ``<config_dir>`` permanently bounded without
breaking open file descriptors or touching active sessions:

* **Launchd logs** (``logs/wake-supervisor.log``, ``logs/mobile.log``,
  ``logs/network.log``): copytruncate at 10 MiB — archive the last 2 MiB tail
  to ``<name>.1.{zst,gz}`` atomically, then ``os.ftruncate(fd, 0)`` on the same
  ``O_NOFOLLOW`` descriptor so open launchd ``StandardOutPath`` FDs keep
  appending cleanly at offset 0 without a symlink TOCTOU window.
* **Exec logs** (``logs/exec-*.log``): sweep regular files older than 14 days
  (skipping files modified within 24 hours or belonging to a live/unknowable
  PID from ``exec-jobs.jsonl`` or the filename).
* **Session JSONL maintenance logs** (``sessions/.cleanup-log.jsonl`` and
  ``sessions/.compression-log.jsonl``): rotate when > 10 MiB, archiving older
  lines to ``<name>.1.{zst,gz}`` while keeping the newest 1,000 lines active
  with ``fsync`` durability and non-blocking sweep-lock coordination.
* **Backups** (``backups/``): sweep regular files older than 30 days while
  always retaining the newest 1 backup per filename prefix.
* **Coordinated cache/DB bounds**: triggers rate-limited secrets audit
  checkpointing, transcript-index / prefix-cache / cold-replay / code-requests
  LRU eviction, browser artifact sweeping, open-trace rotation, and library
  SQLite incremental vacuuming.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import re
import secrets as _secrets
import stat
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

try:  # PEP 784 — Python 3.14+ stdlib zstd; <3.14 falls back to gzip.
    from compression import zstd as _zstd  # pyright: ignore[reportMissingImports]
except ImportError:
    _zstd = None

logger = logging.getLogger(__name__)

#: Launchd-owned stdout logs truncated in place (never unlinked/replaced) so
#: existing ``StandardOutPath`` descriptors continue appending after rotation.
LAUNCHD_LOG_NAMES: tuple[str, ...] = (
    "wake-supervisor.log",
    "mobile.log",
    "network.log",
)
LAUNCHD_LOG_MAX_BYTES = 10 * 1024 * 1024
LAUNCHD_LOG_TAIL_BYTES = 2 * 1024 * 1024

#: Retention bounds for ``logs/exec-*.log`` files.
EXEC_LOG_MAX_AGE_DAYS = 14
EXEC_LOG_RECENT_GRACE_S = 24 * 3600.0
_EXEC_LOG_RE = re.compile(r"^exec-.+\.log$")
#: Match explicit PID-named exec logs (``exec-pid-<pid>[-...].log`` or bare
#: ``exec-<1..7 digits>.log``) without colliding with ISO timestamp prefixes
#: such as ``exec-20261213-011016-<slug>-<id>.log``.
_EXEC_LOG_PID_RE = re.compile(r"^exec-(?:pid-(\d+)(?:[-.].*)?|(\d{1,7}))\.log$")

#: Bounds for ``sessions/.cleanup-log.jsonl`` and ``sessions/.compression-log.jsonl``.
#: The coordinating cross-process lock lives directly under ``<config_dir>/``
#: (never inside ``sessions/``) so ``sessions/`` never accumulates lock files.
SESSION_LOG_MAX_BYTES = 10 * 1024 * 1024
SESSION_LOG_KEEP_LINES = 1000
SESSION_LOG_LOCK_NAME = ".session-logs.lock"
SESSION_LOG_LOCK_TIMEOUT_S = 10.0

#: Retention bound for ``<config_dir>/backups/`` (newest 1 per prefix always kept).
BACKUPS_DIRNAME = "backups"
BACKUPS_MAX_AGE_DAYS = 30

#: Cross-process election lock and freshness stamp for :func:`run_storage_hygiene`.
STORAGE_HYGIENE_INTERVAL_S = 3600.0
_HYGIENE_LOCK_NAME = "storage-hygiene.lock"
_HYGIENE_STAMP_NAME = "storage-hygiene.json"

#: Patterns stripped from the right side of backup filenames to group backups
#: of the same underlying artifact into one prefix bucket.
_BACKUP_COMPRESSION_SUFFIX_RE = re.compile(r"\.(?:zst|gz|bz2|xz)$", re.IGNORECASE)
_BACKUP_TRAILING_STAMP_RE = re.compile(
    r"(?:[-._](?:"
    r"\d{4}-\d{2}-\d{2}(?:[T_-]\d{2}[:_-]?\d{2}[:_-]?\d{2})?"
    r"|\d{8}(?:[T_-]?\d{6})?"
    r"|\d{9,}"
    r"|\d+"
    r")(?:\.bak)?)+$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class StorageHygieneResult:
    """Counts collected during one :func:`run_storage_hygiene` sweep."""

    ran: bool = False
    launchd_logs_rotated: int = 0
    exec_logs_removed: int = 0
    session_logs_rotated: int = 0
    backups_removed: int = 0
    open_traces_rotated: int = 0
    open_traces_removed: int = 0
    browser_files_removed: int = 0
    code_requests_removed: int = 0
    transcript_index_removed: int = 0
    prefix_cache_removed: int = 0
    cold_replay_removed: int = 0
    secrets_audit_archived: int = 0
    library_vacuum_action: str = "skipped"


def _archive_ext() -> str:
    return ".zst" if _zstd is not None else ".gz"


def _unlink_regular(path: Path) -> bool:
    """Unlink ``path`` only after ``os.lstat`` confirms ``S_ISREG``."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    try:
        os.unlink(path)
        return True
    except OSError:
        return False


def _fsync_dir(directory: Path) -> None:
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _atomic_write_compressed(target: Path, data: bytes, *, mode: int = 0o600) -> None:
    """Write ``data`` compressed (zstd-L1 on 3.14+, gzip-L6 below) via O_EXCL + replace."""
    tmp = target.parent / f".{target.name}.{os.getpid()}.{_secrets.token_hex(6)}.tmp"
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, mode)
    published = False
    try:
        with os.fdopen(fd, "wb") as raw:
            if _zstd is not None:
                with _zstd.ZstdFile(raw, mode="wb", level=1) as comp:
                    comp.write(data)
            else:
                with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=6) as comp:
                    comp.write(data)
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(tmp, target)
        published = True
        _fsync_dir(target.parent)
    finally:
        if not published:
            _unlink_regular(tmp)


def _atomic_write_bytes_durable(target: Path, data: bytes, *, mode: int = 0o600) -> None:
    """Write raw bytes to ``target`` via O_EXCL tmp + fsync + os.replace."""
    tmp = target.parent / f".{target.name}.{os.getpid()}.{_secrets.token_hex(6)}.tmp"
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, mode)
    published = False
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
        published = True
        _fsync_dir(target.parent)
    finally:
        if not published:
            _unlink_regular(tmp)


@contextmanager
def _try_flock(lock_path: Path) -> Iterator[bool]:
    """Acquire a non-blocking cross-process advisory lock, yielding True if held."""
    from local_operator.procstate import O_BINARY
    from local_operator.wakes.lock import _try_lock, _unlock

    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | O_BINARY, 0o600)
    except OSError:
        yield False
        return
    acquired = False
    try:
        try:
            acquired = _try_lock(fd)
        except OSError:
            acquired = False
        yield acquired
    finally:
        if acquired:
            try:
                _unlock(fd)
            except OSError:
                pass
        try:
            os.close(fd)
        except OSError:
            pass


@contextmanager
def session_log_lock(
    config_dir: str | Path,
    *,
    blocking: bool,
    timeout_s: float = SESSION_LOG_LOCK_TIMEOUT_S,
) -> Iterator[bool]:
    """Coordinate ``sessions/.cleanup-log.jsonl`` / ``.compression-log.jsonl`` across processes.

    Lives at ``<config_dir>/.session-logs.lock`` (never inside ``sessions/``).
    Receipt appenders (``cleanup._append_cleanup_log`` and
    ``compression._append_log``) acquire with ``blocking=True`` (bounded
    non-blocking retry so worker threads never park inside kernel ``flock``),
    while :func:`rotate_session_jsonl_logs` acquires with ``blocking=False`` so
    background rotation skips cleanly whenever a durable receipt write is active.
    """
    from local_operator.procstate import O_BINARY
    from local_operator.wakes.lock import _try_lock, _unlock

    lock_path = Path(config_dir) / SESSION_LOG_LOCK_NAME
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | O_BINARY, 0o600)
    except OSError:
        yield False
        return
    acquired = False
    try:
        if not blocking:
            try:
                acquired = _try_lock(fd)
            except OSError:
                acquired = False
        else:
            deadline = time.monotonic() + max(0.0, timeout_s)
            sleep_s = 0.01
            while True:
                try:
                    if _try_lock(fd):
                        acquired = True
                        break
                except OSError:
                    acquired = False
                    break
                if time.monotonic() >= deadline:
                    break
                time.sleep(sleep_s)
                sleep_s = min(sleep_s * 1.5, 0.05)
        yield acquired
    finally:
        if acquired:
            try:
                _unlock(fd)
            except OSError:
                pass
        try:
            os.close(fd)
        except OSError:
            pass


def copytruncate_launchd_logs(
    config_dir: str | Path,
    *,
    max_bytes: int = LAUNCHD_LOG_MAX_BYTES,
    tail_bytes: int = LAUNCHD_LOG_TAIL_BYTES,
    log_names: tuple[str, ...] = LAUNCHD_LOG_NAMES,
) -> int:
    """Copytruncate oversized launchd stdout logs without breaking open FDs.

    For each regular log in ``<config_dir>/logs/<name>`` larger than
    ``max_bytes`` (default 10 MiB), opens it once with ``O_RDWR | O_NOFOLLOW``,
    verifies ``S_ISREG`` via ``fstat``, copies the final ``tail_bytes``
    (default 2 MiB) into a compressed ``<name>.1.{zst,gz}`` archive atomically,
    and truncates the SAME open descriptor via ``os.ftruncate(fd, 0)``. Never
    unlinks or replaces the active log file, so daemons appending through
    launchd ``StandardOutPath`` FDs keep writing at offset 0 and no symlink
    TOCTOU window exists between reading and truncating.
    """
    from local_operator.procstate import O_BINARY

    logs_dir = Path(config_dir) / "logs"
    if not logs_dir.is_dir():
        return 0
    rotated = 0
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    for name in log_names:
        path = logs_dir / name
        try:
            st = os.lstat(path)
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode) or st.st_size <= max_bytes:
            continue
        try:
            fd = os.open(path, os.O_RDWR | nofollow | O_BINARY)
        except OSError:
            continue
        try:
            fst = os.fstat(fd)
            if not stat.S_ISREG(fst.st_mode) or fst.st_size <= max_bytes:
                continue
            read_len = max(0, min(fst.st_size, tail_bytes))
            start_offset = max(0, fst.st_size - read_len)
            if start_offset:
                os.lseek(fd, start_offset, os.SEEK_SET)
            chunks: list[bytes] = []
            remaining = read_len
            while remaining > 0:
                piece = os.read(fd, min(remaining, 256 * 1024))
                if not piece:
                    break
                chunks.append(piece)
                remaining -= len(piece)
            tail_data = b"".join(chunks)

            archive = logs_dir / f"{name}.1{_archive_ext()}"
            _atomic_write_compressed(archive, tail_data, mode=0o600)
            os.ftruncate(fd, 0)
            rotated += 1
        except OSError:
            logger.debug("storage_hygiene: copytruncate failed for %s", path, exc_info=True)
            continue
        finally:
            os.close(fd)
    return rotated


def _live_exec_log_paths(logs_dir: Path) -> set[str]:
    """Return log paths/names referenced by live (or unprovably dead) exec jobs."""
    from local_operator.procstate import pid_liveness

    protected: set[str] = set()
    jobs_file = logs_dir / "exec-jobs.jsonl"
    try:
        st = os.lstat(jobs_file)
        if not stat.S_ISREG(st.st_mode):
            return protected
        raw = jobs_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return protected

    pid_cache: dict[int, bool | None] = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict):
            continue
        pid_raw = rec.get("pid")
        if isinstance(pid_raw, bool) or not isinstance(pid_raw, int) or pid_raw <= 0:
            continue
        if pid_raw not in pid_cache:
            pid_cache[pid_raw] = pid_liveness(pid_raw)
        # Fail-closed: only a provable False is dead; True or None protects the log.
        if pid_cache[pid_raw] is False:
            continue
        for key in ("log", "log_path", "logfile"):
            val = rec.get(key)
            if isinstance(val, str) and val:
                protected.add(val)
                protected.add(os.path.basename(val))
        job_id = rec.get("job_id") or rec.get("id")
        if isinstance(job_id, str) and job_id:
            protected.add(f"exec-{job_id}.log")
    return protected


def sweep_exec_logs(
    config_dir: str | Path,
    *,
    now: float | None = None,
    max_age_days: int = EXEC_LOG_MAX_AGE_DAYS,
    recent_grace_s: float = EXEC_LOG_RECENT_GRACE_S,
) -> int:
    """Sweep ``<config_dir>/logs/exec-*.log`` files older than ``max_age_days``.

    Skips files modified within ``recent_grace_s`` (24h) and files owned by any
    live (or unprovably dead) PID recorded in ``exec-jobs.jsonl`` or embedded in
    the filename. ``S_ISREG``-guarded via ``os.lstat``.
    """
    from local_operator.procstate import pid_liveness

    logs_dir = Path(config_dir) / "logs"
    if not logs_dir.is_dir():
        return 0
    moment = time.time() if now is None else now
    cutoff = moment - max(recent_grace_s, max(0, max_age_days) * 86400.0)
    protected = _live_exec_log_paths(logs_dir)

    removed = 0
    try:
        entries = list(os.scandir(logs_dir))
    except OSError:
        return 0
    for entry in entries:
        if not _EXEC_LOG_RE.fullmatch(entry.name):
            continue
        if entry.name in protected or entry.path in protected:
            continue
        pid_match = _EXEC_LOG_PID_RE.fullmatch(entry.name)
        if pid_match is not None:
            pid_str = pid_match.group(1) or pid_match.group(2)
            pid_val = int(pid_str)
            if pid_val > 0 and pid_liveness(pid_val) is not False:
                continue
        path = Path(entry.path)
        try:
            st = os.lstat(path)
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        if st.st_mtime < cutoff:
            if _unlink_regular(path):
                removed += 1
    return removed


def rotate_session_jsonl_logs(
    config_dir: str | Path,
    *,
    max_bytes: int = SESSION_LOG_MAX_BYTES,
    keep_lines: int = SESSION_LOG_KEEP_LINES,
) -> int:
    """Rotate ``sessions/.cleanup-log.jsonl`` and ``.compression-log.jsonl`` over ``max_bytes``.

    Archives older lines into ``<name>.1.{zst,gz}`` and atomically replaces the
    active file with the newest ``keep_lines`` (fsync'd before replace). Uses
    non-blocking locks exclusively under ``<config_dir>/`` (never inside
    ``sessions/``): ``<config_dir>/.delegated-retention.lock``
    (``delegated_retention.SWEEP_LOCK_NAME``) for ``.cleanup-log.jsonl`` and
    ``<config_dir>/.session-logs.lock`` (shared with ``cleanup._append_cleanup_log``
    and ``compression._append_log``) so concurrent sweeps and receipt writes
    never lose durable records across ``os.replace``.
    """
    from local_operator.session.cleanup import CLEANUP_LOG_NAME
    from local_operator.session.compression import COMPRESSION_LOG_NAME
    from local_operator.session.delegated_retention import SWEEP_LOCK_NAME

    root = Path(config_dir)
    sessions_dir = root / "sessions"
    if not sessions_dir.is_dir():
        return 0

    rotated = 0
    for log_name in (CLEANUP_LOG_NAME, COMPRESSION_LOG_NAME):
        path = sessions_dir / log_name
        try:
            st = os.lstat(path)
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode) or st.st_size <= max_bytes:
            continue

        if log_name == CLEANUP_LOG_NAME:
            # Lock order matches delegated_retention (SWEEP_LOCK_NAME -> SESSION_LOG_LOCK_NAME)
            # and both attempts are non-blocking so rotation skips cleanly when busy.
            with _try_flock(root / SWEEP_LOCK_NAME) as sweep_free:
                if not sweep_free:
                    continue
                with session_log_lock(root, blocking=False) as log_free:
                    if not log_free:
                        continue
                    if _rotate_one_jsonl(path, max_bytes=max_bytes, keep_lines=keep_lines):
                        rotated += 1
        else:
            with session_log_lock(root, blocking=False) as log_free:
                if not log_free:
                    continue
                if _rotate_one_jsonl(path, max_bytes=max_bytes, keep_lines=keep_lines):
                    rotated += 1
    return rotated


def _rotate_one_jsonl(path: Path, *, max_bytes: int, keep_lines: int) -> bool:
    try:
        st = os.lstat(path)
        if not stat.S_ISREG(st.st_mode) or st.st_size <= max_bytes:
            return False
        raw = path.read_bytes()
    except OSError:
        return False
    lines = raw.splitlines(keepends=True)
    keep = max(1, keep_lines)
    if len(lines) <= keep:
        return False
    older = b"".join(lines[:-keep])
    recent = b"".join(lines[-keep:])
    archive = path.with_name(f"{path.name}.1{_archive_ext()}")
    try:
        _atomic_write_compressed(archive, older, mode=0o600)
        _atomic_write_bytes_durable(path, recent, mode=0o600)
        return True
    except OSError:
        logger.debug("storage_hygiene: failed to rotate %s", path, exc_info=True)
        return False


def _backup_prefix(filename: str) -> str:
    """Group backup filenames into stable per-artifact prefix buckets.

    Examples::

        memory.db.bak-20261101T120000 -> memory.db.bak
        store.db.20261101-120000      -> store.db
        store.db.1700000000.bak       -> store.db
        config.yml.2026-11-01.gz      -> config.yml
    """
    stem = _BACKUP_COMPRESSION_SUFFIX_RE.sub("", filename)
    stripped = _BACKUP_TRAILING_STAMP_RE.sub("", stem)
    return stripped or stem or filename


def sweep_backups(
    config_dir: str | Path,
    *,
    now: float | None = None,
    max_age_days: int = BACKUPS_MAX_AGE_DAYS,
) -> int:
    """Sweep ``<config_dir>/backups/`` files older than ``max_age_days``.

    Always retains the newest 1 regular file per filename prefix (regardless of
    age) so a long-quiet database backup is never left without a fallback copy.
    Regular files only (``S_ISREG`` via ``os.lstat``); never touches
    subdirectories or symlinks.
    """
    backups_dir = Path(config_dir) / BACKUPS_DIRNAME
    if not backups_dir.is_dir():
        return 0
    moment = time.time() if now is None else now
    cutoff = moment - max(0, max_age_days) * 86400.0

    groups: dict[str, list[tuple[int, float, Path]]] = {}
    try:
        entries = list(os.scandir(backups_dir))
    except OSError:
        return 0
    for entry in entries:
        path = Path(entry.path)
        try:
            st = os.lstat(path)
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        prefix = _backup_prefix(entry.name)
        groups.setdefault(prefix, []).append((st.st_mtime_ns, st.st_mtime, path))

    removed = 0
    for items in groups.values():
        items.sort(key=lambda item: item[0], reverse=True)
        # Index 0 is the newest backup for this prefix — ALWAYS kept.
        for _mtime_ns, mtime, path in items[1:]:
            if mtime < cutoff:
                if _unlink_regular(path):
                    removed += 1
    return removed


def _hygiene_stamp_is_fresh(stamp_path: Path, moment: float, min_interval_s: float) -> bool:
    if min_interval_s <= 0:
        return False
    try:
        raw = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(raw, dict):
        return False
    ts = raw.get("completed_at")
    if isinstance(ts, bool) or not isinstance(ts, (int, float)):
        return False
    return 0.0 <= moment - float(ts) < min_interval_s


def _write_hygiene_stamp(stamp_path: Path, moment: float) -> None:
    payload = json.dumps({"completed_at": moment, "pid": os.getpid()}).encode("utf-8")
    _atomic_write_bytes_durable(stamp_path, payload, mode=0o600)


def run_storage_hygiene(
    config_dir: str | Path,
    *,
    now: float | None = None,
    min_interval_s: float = STORAGE_HYGIENE_INTERVAL_S,
) -> StorageHygieneResult:
    """Run all auxiliary storage-hygiene passes under a cross-process hourly lock.

    Fail-soft per pass: a failure in any individual store never aborts the
    remaining passes or raises into the caller.
    """
    root = Path(config_dir)
    moment = time.time() if now is None else now
    run_dir = root / "run"
    lock_path = run_dir / _HYGIENE_LOCK_NAME
    stamp_path = run_dir / _HYGIENE_STAMP_NAME

    with _try_flock(lock_path) as acquired:
        if not acquired:
            return StorageHygieneResult(ran=False)
        if _hygiene_stamp_is_fresh(stamp_path, moment, min_interval_s):
            return StorageHygieneResult(ran=False)

        launchd_rot = 0
        exec_rm = 0
        sess_rot = 0
        bak_rm = 0
        ot_rot = 0
        ot_rm = 0
        browser_rm = 0
        cr_rm = 0
        ti_rm = 0
        pfx_rm = 0
        cold_rm = 0
        audit_arch = 0
        lib_vac = "skipped"

        try:
            from local_operator.secrets.audit import maybe_rotate_store_audit

            res = maybe_rotate_store_audit(root, now=moment)
            if res is not None:
                audit_arch = res.archived_rows
        except Exception:  # noqa: BLE001
            logger.debug("storage_hygiene: secrets audit rotation failed", exc_info=True)

        try:
            from local_operator.session.transcript_index import (
                evict_transcript_index_cache,
            )

            ti_rm = evict_transcript_index_cache(root)
        except Exception:  # noqa: BLE001
            logger.debug("storage_hygiene: transcript_index eviction failed", exc_info=True)

        try:
            from local_operator.session.prefix_cache import evict_prefix_cache

            pfx_rm = evict_prefix_cache(root)
        except Exception:  # noqa: BLE001
            logger.debug("storage_hygiene: prefix_cache eviction failed", exc_info=True)

        try:
            from local_operator.session.cold_metadata import evict_cold_metadata_cache

            cold_rm = evict_cold_metadata_cache(root)
        except Exception:  # noqa: BLE001
            logger.debug("storage_hygiene: cold_replay eviction failed", exc_info=True)

        try:
            from local_operator.code_requests.cache import sweep as sweep_code_requests

            cr_rm = sweep_code_requests(root, now=moment, min_interval_s=0.0)
        except Exception:  # noqa: BLE001
            logger.debug("storage_hygiene: code_requests sweep failed", exc_info=True)

        try:
            from local_operator.browser_files import sweep_browser_artifacts

            b_res = sweep_browser_artifacts(root, now=moment)
            browser_rm = b_res.removed_files
        except Exception:  # noqa: BLE001
            logger.debug("storage_hygiene: browser artifact sweep failed", exc_info=True)

        try:
            from local_operator.session.open_trace import sweep_open_traces

            ot_res = sweep_open_traces(root, now=moment)
            ot_rot = ot_res.get("rotated", 0)
            ot_rm = ot_res.get("removed", 0)
        except Exception:  # noqa: BLE001
            logger.debug("storage_hygiene: open-trace sweep failed", exc_info=True)

        try:
            launchd_rot = copytruncate_launchd_logs(root)
        except Exception:  # noqa: BLE001
            logger.debug("storage_hygiene: launchd copytruncate failed", exc_info=True)

        try:
            exec_rm = sweep_exec_logs(root, now=moment)
        except Exception:  # noqa: BLE001
            logger.debug("storage_hygiene: exec log sweep failed", exc_info=True)

        try:
            sess_rot = rotate_session_jsonl_logs(root)
        except Exception:  # noqa: BLE001
            logger.debug("storage_hygiene: session jsonl rotation failed", exc_info=True)

        try:
            bak_rm = sweep_backups(root, now=moment)
        except Exception:  # noqa: BLE001
            logger.debug("storage_hygiene: backup sweep failed", exc_info=True)

        try:
            from local_operator.library.store import maintain_library_vacuum

            lib_vac = maintain_library_vacuum(root)
        except Exception:  # noqa: BLE001
            logger.debug("storage_hygiene: library vacuum failed", exc_info=True)

        try:
            _write_hygiene_stamp(stamp_path, moment)
        except OSError:
            logger.debug("storage_hygiene: stamp write failed", exc_info=True)

        return StorageHygieneResult(
            ran=True,
            launchd_logs_rotated=launchd_rot,
            exec_logs_removed=exec_rm,
            session_logs_rotated=sess_rot,
            backups_removed=bak_rm,
            open_traces_rotated=ot_rot,
            open_traces_removed=ot_rm,
            browser_files_removed=browser_rm,
            code_requests_removed=cr_rm,
            transcript_index_removed=ti_rm,
            prefix_cache_removed=pfx_rm,
            cold_replay_removed=cold_rm,
            secrets_audit_archived=audit_arch,
            library_vacuum_action=lib_vac,
        )


__all__ = [
    "BACKUPS_DIRNAME",
    "BACKUPS_MAX_AGE_DAYS",
    "EXEC_LOG_MAX_AGE_DAYS",
    "EXEC_LOG_RECENT_GRACE_S",
    "LAUNCHD_LOG_MAX_BYTES",
    "LAUNCHD_LOG_NAMES",
    "LAUNCHD_LOG_TAIL_BYTES",
    "SESSION_LOG_KEEP_LINES",
    "SESSION_LOG_LOCK_NAME",
    "SESSION_LOG_LOCK_TIMEOUT_S",
    "SESSION_LOG_MAX_BYTES",
    "STORAGE_HYGIENE_INTERVAL_S",
    "StorageHygieneResult",
    "copytruncate_launchd_logs",
    "rotate_session_jsonl_logs",
    "run_storage_hygiene",
    "session_log_lock",
    "sweep_backups",
    "sweep_exec_logs",
]
