"""Three-tier attachment lifecycle: all-root orphan GC, progressive compression & expiration.

WHY THIS MODULE EXISTS
======================

The content-addressed attachment store (``<config_dir>/attachments/``) deduplicates
screenshots, generated media, documents, and turn-supplement components under their
32-hex logical sha256 digest. Without lifecycle management, raw PNG screenshots and
large HTML/JSON payloads accumulate without bound.

This module implements a bounded, crash-safe, fail-closed three-tier lifecycle that
preserves every logical ``<digest>`` identity (so no transcript, Library row, or Ask
record ever needs rewriting):

- **Tier 0 — All-Root Fail-Closed Orphan GC:** scans EVERY live reference root
  (session transcripts in plain/``.zst``/``.gz`` form streamed directly without
  materializing ``cache/decompressed/``, ``asks.jsonl``, ``inbox.jsonl``,
  ``wakes/spooled/*.json``, ``library/library.sqlite3``, ``projects/*.json``, and
  ``agents/*/transcript.*``). If ANY root is unreadable, Tier 0 and Tier 2 abort
  completely (fail-closed). Unreferenced blobs older than 24h (both ``.json`` and
  ``.bin`` mtime checked) unlink ``.json`` FIRST (atomic visibility cutoff), then
  ``.bin``, ``.peaks.json``, and extracted ``.txt``.
- **Tier 1 — Progressive Compression:**
  - *Lossless zstd* (``encoding="zstd", tier="lossless"``) for compressible text,
    HTML, JSON, NDJSON, XML, and SVG blobs > 8 KiB and older than 24h when
    compressed size < 80% of raw and round-trip decode SHA-256 verifies identically.
  - *Lossy WebP* (``encoding="raw", mime_type="image/webp", tier="lossy"``) for
    PNG/BMP/JPEG > 64 KiB when Pillow is available and WebP < 80% of raw:
    session-only idle (>24h) images > 7d use quality=75 / max 1600px; Library and
    open-project images > 14d use quality=80 / max 2048px.
  - Atomic publish writes ``.bin.tmp`` and ``.json.tmp`` (``O_EXCL`` + fsync),
    replaces ``.bin`` FIRST then ``.json`` SECOND, fsyncs the directory, preserves
    the original mtime, and verifies ``AttachmentStore.get_bytes(digest)``.
- **Tier 2 — Inactive-Only Expiration:** removes blobs > 30d old ONLY when NOT in
  Library, NOT in any open project, NOT referenced by any auxiliary root or
  protected/live/waking/monitored/pinned/held/Aida/Librarian/CoS/unread-mail/
  open-ask session, AND ALL referencing sessions have been idle > 30d. Existing
  replay tombstones render expired digests gracefully.

The 6-hour maintenance sweep also invokes
:func:`local_operator.projects.sweep_project_attachments` to optimize
``projects/attachments/`` under the same bounded schedule.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import secrets
import sqlite3
import stat as _stat
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from local_operator.atomic_files import is_link
from local_operator.procstate import O_BINARY

_fcntl: Any
try:  # POSIX advisory locks; absent on Windows.
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows only
    _fcntl = None

_msvcrt: Any
try:  # Windows advisory locks; absent on POSIX.
    import msvcrt as _msvcrt
except ImportError:  # pragma: no cover - POSIX only
    _msvcrt = None

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants (internal maintenance bounds; no /settings or i18n bloat)
# ---------------------------------------------------------------------------

#: Cross-process sweep lock and freshness state at ``<config_dir>/``.
LOCK_NAME: Final = ".attachment-gc.lock"
STATE_NAME: Final = ".attachment-gc-state.json"

#: Maintenance cadence and per-pass wall-clock budgets.
STEADY_SWEEP_S: Final = 6 * 60 * 60.0
DRAIN_RESUME_S: Final = 30.0
LOCK_BUSY_RETRY_S: Final = 10.0
DEFAULT_BUDGET_S: Final = 30.0
PROJECT_ATTACHMENTS_BUDGET_S: Final = 15.0

#: Tier 0 — All-root orphan grace window (24h).
ORPHAN_GRACE_SECONDS: Final = 24 * 60 * 60.0

#: Tier 1 — Lossless zstd bounds.
LOSSLESS_MIN_BYTES: Final = 8 * 1024
LOSSLESS_MIN_AGE_SECONDS: Final = 24 * 60 * 60.0
ZSTD_LEVEL: Final = 6
_LOSSLESS_PROFILE_KEY: Final = f"zstd:{ZSTD_LEVEL}"
LOSSLESS_MIME_EXACT: Final[frozenset[str]] = frozenset(
    {
        "application/json",
        "application/x-ndjson",
        "application/xml",
        "image/svg+xml",
    }
)

#: Tier 1 — Lossy WebP bounds.
LOSSY_MIN_BYTES: Final = 64 * 1024
LOSSY_SOURCE_MIMES: Final[frozenset[str]] = frozenset({"image/png", "image/bmp", "image/jpeg"})
SESSION_IMAGE_MIN_AGE_SECONDS: Final = 7 * 24 * 60 * 60.0
SESSION_IMAGE_IDLE_SECONDS: Final = 24 * 60 * 60.0
SESSION_IMAGE_WEBP_QUALITY: Final = 75
SESSION_IMAGE_MAX_DIM: Final = 1600
LIBRARY_IMAGE_MIN_AGE_SECONDS: Final = 14 * 24 * 60 * 60.0
LIBRARY_IMAGE_WEBP_QUALITY: Final = 80
LIBRARY_IMAGE_MAX_DIM: Final = 2048

#: Compression savings gate: compressed size must be strictly < 80% of raw.
COMPRESSION_SAVINGS_RATIO: Final = 0.80

#: Tier 2 — Inactive-only expiration threshold (30d blob age & session idle).
EXPIRATION_MIN_AGE_SECONDS: Final = 30 * 24 * 60 * 60.0

#: Matches 32-hex attachment digests referenced across transcripts, asks,
#: inbox rows, spooled wakes, projects, pruned ``details.artifacts`` rows,
#: and legacy multi-video ``"digests": [...]`` arrays.
_DIGEST_REF_RE: Final = re.compile(rb'"(?:attachment|digest)"\s*:\s*"([0-9a-f]{32})"')
_DIGESTS_ARRAY_RE: Final = re.compile(rb'"digests"\s*:\s*\[([^\]]*)\]')
_QUOTED_DIGEST_RE: Final = re.compile(rb'"([0-9a-f]{32})"')
_DIGEST_SHAPE_RE: Final = re.compile(r"^[0-9a-f]{32}$")
_SHARD_DIR_RE: Final = re.compile(r"^[0-9a-f]{2}$")
_SCAN_CHUNK_BYTES: Final = 1 << 20
_SCAN_OVERLAP_BYTES: Final = 1024
_SCAN_DIGESTS_ARRAY_MAX_CARRY: Final = 64 * 1024
_PROJECT_CLOSED_STATUSES: Final[frozenset[str]] = frozenset({"done", "archived"})


# ---------------------------------------------------------------------------
# Result & Reference Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class DigestRefInfo:
    """Aggregated liveness & protection facts for one 32-hex attachment digest."""

    session_ids: set[str] = field(default_factory=set)
    newest_session_activity: float | None = None
    any_protected_session: bool = False
    any_live_session: bool = False
    in_library: bool = False
    in_open_project: bool = False
    in_other_root: bool = False
    any_unknown_activity: bool = False


@dataclass
class LiveAttachmentRefs:
    """All-root scan output. Any entry in ``problems`` fails Tier 0 & Tier 2 closed."""

    refs: dict[str, DigestRefInfo] = field(default_factory=dict)
    library_digests: set[str] = field(default_factory=set)
    open_project_sessions: set[str] = field(default_factory=set)
    protected_sessions: set[str] = field(default_factory=set)
    scanned_sessions: int = 0
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


@dataclass
class _DiskBlobGroup:
    """All physical files belonging to one logical 32-hex digest on disk."""

    digest: str
    content_paths: list[Path] = field(default_factory=list)
    meta_paths: list[Path] = field(default_factory=list)
    peaks_paths: list[Path] = field(default_factory=list)
    text_paths: list[Path] = field(default_factory=list)
    newest_mtime: float = 0.0
    total_bytes: int = 0
    file_sigs: dict[Path, tuple[int, int, int]] = field(default_factory=dict)

    def all_files_unlink_order(self) -> list[Path]:
        """Unlink ``.json`` FIRST (atomic visibility cutoff), then content & sidecars."""
        return [*self.meta_paths, *self.content_paths, *self.peaks_paths, *self.text_paths]


@dataclass
class AttachmentGCResult:
    """Counters & diagnostics from one :func:`run_attachment_gc_pass` execution."""

    scanned_sessions: int = 0
    blobs_examined: int = 0
    orphans_deleted: int = 0
    orphans_bytes_freed: int = 0
    lossless_compressed: int = 0
    lossy_compressed: int = 0
    compression_bytes_freed: int = 0
    expired_deleted: int = 0
    expired_bytes_freed: int = 0
    project_orphans_deleted: int = 0
    project_images_transcoded: int = 0
    project_text_compressed: int = 0
    project_bytes_freed: int = 0
    aborted_reason: str = ""
    budget_exhausted: bool = False
    drain_cursor: tuple[float, str] | None = None
    elapsed_ms: float = 0.0


# ---------------------------------------------------------------------------
# Cross-process locking & freshness state
# ---------------------------------------------------------------------------


def _fsync_dir(directory: Path) -> None:
    if not hasattr(os, "O_DIRECTORY"):  # pragma: no cover - Windows
        return
    try:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _acquire_gc_lock(config_dir: Path) -> int | None:
    """Non-blocking exclusive cross-process lock; returns fd or ``None`` if busy."""
    root = Path(config_dir)
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root / LOCK_NAME, os.O_CREAT | os.O_RDWR | O_BINARY, 0o600)
    try:
        if _fcntl is not None:
            try:
                _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                return None
        elif _msvcrt is not None:  # pragma: no cover - Windows
            try:
                _msvcrt.locking(fd, _msvcrt.LK_NBLCK, 1)
            except OSError:
                os.close(fd)
                return None
    except OSError:
        os.close(fd)
        raise
    return fd


def _release_gc_lock(fd: int) -> None:
    try:
        if _fcntl is not None:
            _fcntl.flock(fd, _fcntl.LOCK_UN)
        elif _msvcrt is not None:  # pragma: no cover - Windows
            _msvcrt.locking(fd, _msvcrt.LK_UNLCK, 1)
    except OSError:
        pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _read_gc_state(config_dir: Path) -> dict[str, Any]:
    path = Path(config_dir) / STATE_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _read_drain_cursor(config_dir: Path) -> tuple[float, str] | None:
    """Return persisted ``(drain_after_mtime, drain_after_digest)`` when draining."""
    state = _read_gc_state(config_dir)
    if not state.get("budget_exhausted"):
        return None
    mtime = state.get("drain_after_mtime")
    digest = state.get("drain_after_digest")
    if (
        isinstance(mtime, bool)
        or not isinstance(mtime, (int, float))
        or not isinstance(digest, str)
        or not _DIGEST_SHAPE_RE.fullmatch(digest)
    ):
        return None
    return float(mtime), digest


def _write_gc_state(
    config_dir: Path,
    *,
    now: float,
    budget_exhausted: bool,
    drain_cursor: tuple[float, str] | None = None,
) -> None:
    root = Path(config_dir)
    target = root / STATE_NAME
    tmp = root / f".{STATE_NAME}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    state_obj: dict[str, Any] = {
        "last_sweep_at": float(now),
        "budget_exhausted": bool(budget_exhausted),
    }
    if budget_exhausted and drain_cursor is not None:
        state_obj["drain_after_mtime"] = float(drain_cursor[0])
        state_obj["drain_after_digest"] = str(drain_cursor[1])
    payload = json.dumps(state_obj, sort_keys=True).encode("utf-8")
    created = False
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_BINARY, 0o600)
        created = True
        try:
            os.write(fd, payload)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, target)
        created = False
        _fsync_dir(root)
    except OSError:
        if created:
            _unlink_regular_within(tmp, root)


def _made_gc_progress(result: AttachmentGCResult) -> bool:
    """True when a pass examined blobs or completed project-attachment work."""
    return (
        result.blobs_examined > 0
        or (
            result.project_orphans_deleted
            + result.project_images_transcoded
            + result.project_text_compressed
        )
        > 0
    )


def _gc_is_fresh(config_dir: Path, *, now: float) -> bool:
    state = _read_gc_state(config_dir)
    if state.get("budget_exhausted"):
        return False
    stamp = state.get("last_sweep_at")
    if isinstance(stamp, bool) or not isinstance(stamp, (int, float)):
        return False
    return 0.0 <= now - float(stamp) < STEADY_SWEEP_S


# ---------------------------------------------------------------------------
# Safe regular-file helpers (S_ISREG-guarded, containment-checked)
# ---------------------------------------------------------------------------


def _unlink_regular_within(path: Path, allowed_root: Path) -> bool:
    """Unlink one regular non-symlink file strictly inside ``allowed_root``."""
    try:
        lstat = path.lstat()
        if not _stat.S_ISREG(lstat.st_mode):
            return False
        if not path.resolve().is_relative_to(allowed_root.resolve()):
            return False
        path.unlink()
        return True
    except OSError:
        return False


def _atomic_publish_blob(
    content_path: Path,
    meta_path: Path,
    new_content: bytes,
    new_meta: dict[str, Any],
    *,
    attachments_root: Path,
    orig_sig: tuple[int, int, int],
    mtime_ns_pair: tuple[int, int],
) -> bool:
    """Atomically publish compressed ``.bin`` (FIRST) and ``.json`` (SECOND).

    Writes both sibling temps with ``O_EXCL`` + ``fsync``, verifies the live
    blob did not change while compressing, swaps ``.bin`` first then ``.json``
    second, fsyncs the directory, and preserves original mtime so age clocks do
    not drift. A reader racing the microsecond window between the two renames
    sees new ``.bin`` + old ``.json``, fails its hash check cleanly, and never
    serves corrupt bytes or a mismatched MIME type.
    """
    parent = content_path.parent
    try:
        root_resolved = attachments_root.resolve()
        if not parent.resolve().is_relative_to(root_resolved):
            return False
    except OSError:
        return False
    token = f"{os.getpid()}.{secrets.token_hex(6)}"
    bin_tmp = parent / f".{content_path.name}.{token}.tmp"
    meta_tmp = parent / f".{meta_path.name}.{token}.tmp"
    meta_bytes = json.dumps(new_meta).encode("utf-8")
    bin_created = False
    meta_created = False
    try:
        fd_bin = os.open(bin_tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_BINARY, 0o600)
        bin_created = True
        try:
            os.write(fd_bin, new_content)
            os.fsync(fd_bin)
        finally:
            os.close(fd_bin)
        os.utime(bin_tmp, ns=mtime_ns_pair)

        fd_meta = os.open(meta_tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_BINARY, 0o600)
        meta_created = True
        try:
            os.write(fd_meta, meta_bytes)
            os.fsync(fd_meta)
        finally:
            os.close(fd_meta)
        os.utime(meta_tmp, ns=mtime_ns_pair)

        # Confirm the source blob wasn't removed or replaced mid-compression.
        cur = content_path.lstat()
        if (cur.st_ino, cur.st_size, cur.st_mtime_ns) != orig_sig:
            return False

        os.replace(bin_tmp, content_path)
        bin_created = False
        os.replace(meta_tmp, meta_path)
        meta_created = False
        _fsync_dir(parent)
        return True
    except OSError:
        return False
    finally:
        if bin_created:
            _unlink_regular_within(bin_tmp, attachments_root)
        if meta_created:
            _unlink_regular_within(meta_tmp, attachments_root)


def _atomic_stamp_skip_tier1(
    meta_path: Path,
    existing_meta: dict[str, Any],
    profile_key: str,
    *,
    attachments_root: Path,
    orig_meta_sig: tuple[int, int, int],
    mtime_ns_pair: tuple[int, int],
) -> None:
    """Record ``skip_tier1`` in ``meta_path`` so incompressible blobs aren't retried."""
    parent = meta_path.parent
    try:
        if not parent.resolve().is_relative_to(attachments_root.resolve()):
            return
    except OSError:
        return
    token = f"{os.getpid()}.{secrets.token_hex(6)}"
    meta_tmp = parent / f".{meta_path.name}.{token}.tmp"
    updated = dict(existing_meta)
    updated["skip_tier1"] = profile_key
    meta_bytes = json.dumps(updated).encode("utf-8")
    created = False
    try:
        fd = os.open(meta_tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_BINARY, 0o600)
        created = True
        try:
            os.write(fd, meta_bytes)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.utime(meta_tmp, ns=mtime_ns_pair)
        cur = meta_path.lstat()
        if (cur.st_ino, cur.st_size, cur.st_mtime_ns) != orig_meta_sig:
            return
        os.replace(meta_tmp, meta_path)
        created = False
        _fsync_dir(parent)
    except OSError:
        return
    finally:
        if created:
            _unlink_regular_within(meta_tmp, attachments_root)


# ---------------------------------------------------------------------------
# Streaming reference scanners (zero cache/decompressed materialization)
# ---------------------------------------------------------------------------


def _extract_digests(data: bytes) -> set[str]:
    """Extract 32-hex digests from scalar refs and legacy ``"digests": [...]`` arrays."""
    found = {m.decode("ascii") for m in _DIGEST_REF_RE.findall(data)}
    for arr_body in _DIGESTS_ARRAY_RE.findall(data):
        found.update(m.decode("ascii") for m in _QUOTED_DIGEST_RE.findall(arr_body))
    return found


def _scan_stream_for_digests(stream: Any) -> set[str]:
    """Stream chunks from ``stream`` and return every 32-hex digest reference."""
    found: set[str] = set()
    tail = b""
    while True:
        chunk = stream.read(_SCAN_CHUNK_BYTES)
        if not chunk:
            break
        window = tail + chunk
        found.update(_extract_digests(window))
        # Preserve an open ``"digests": [...]`` array split across chunk boundaries.
        idx = window.rfind(b'"digests"')
        if (
            idx != -1
            and b"]" not in window[idx:]
            and len(window) - idx <= _SCAN_DIGESTS_ARRAY_MAX_CARRY
        ):
            tail = window[idx:]
        else:
            tail = window[-_SCAN_OVERLAP_BYTES:]
    return found


def _scan_json_object_file(path: Path) -> set[str]:
    """Read a JSON object file strictly (UTF-8 + dict) and extract digest refs.

    Raises ``OSError`` or ``ValueError`` on unreadable/corrupt content so
    callers record a problem and fail closed.
    """
    raw = path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("expected JSON object")
    return _extract_digests(raw)


def _scan_jsonl_objects_file(path: Path) -> set[str]:
    """Validate a UTF-8 JSONL file (every non-empty line a JSON dict) and extract digests.

    Raises ``OSError`` or ``ValueError`` on any corrupt line so Tier 0 and
    Tier 2 abort fail-closed instead of silently missing digest references.
    """
    found: set[str] = set()
    with path.open("rb") as handle:
        for raw_line in handle:
            stripped = raw_line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("expected JSON object line")
            found.update(_extract_digests(stripped))
    return found


def _scan_transcript_dir(directory: Path) -> tuple[set[str], str | None]:
    """Stream-scan a session or agent transcript without materializing cache files.

    Returns ``(digests, problem)``. A non-``None`` ``problem`` signals that the
    transcript exists (or could not be stat'd) and could NOT be reliably read —
    callers MUST fail closed.
    """
    from local_operator.session import compression

    for attempt in range(2):
        state = compression.transcript_state(directory)
        if state == compression.TRANSCRIPT_UNREADABLE:
            return set(), f"transcript_stat:{directory.name}"
        if state == compression.TRANSCRIPT_ABSENT:
            return set(), None
        try:
            path, codec = compression.transcript_source(directory)
        except OSError:
            return set(), f"transcript_source:{directory.name}"
        try:
            with ExitStack() as stack:
                if codec is None:
                    reader: Any = stack.enter_context(path.open("rb"))
                else:
                    reader = stack.enter_context(
                        compression._open_archive_reader(path, codec)  # noqa: SLF001
                    )
                return _scan_stream_for_digests(reader), None
        except FileNotFoundError:
            # Handle concurrent plain <-> compressed transition or session deletion.
            if attempt == 0 and directory.exists():
                continue
            if not directory.exists():
                return set(), None
            return set(), f"transcript_missing:{directory.name}"
        except Exception:  # noqa: BLE001 - archive corrupt, missing decoder, permission
            return set(), f"transcript_read:{directory.name}"
    return set(), f"transcript_retry:{directory.name}"


# ---------------------------------------------------------------------------
# All-Root Fail-Closed Reference & Protection Collection
# ---------------------------------------------------------------------------


def _scan_library_digests(config_dir: Path, live: LiveAttachmentRefs) -> None:
    """Read-only SQLite query over ``library/library.sqlite3`` (fail-closed)."""
    db_path = config_dir / "library" / "library.sqlite3"
    try:
        db_path.stat()
    except FileNotFoundError:
        return
    except OSError:
        live.problems.append("library_stat")
        return

    conn: sqlite3.Connection | None = None
    try:
        uri = f"{db_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        tables = {
            str(row[0])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        digests: set[str] = set()
        if "idx_assets" in tables:
            for (raw_digest,) in conn.execute(
                "SELECT DISTINCT digest FROM idx_assets WHERE digest IS NOT NULL AND digest != ''"
            ):
                if isinstance(raw_digest, str) and _DIGEST_SHAPE_RE.fullmatch(raw_digest):
                    digests.add(raw_digest)
        if "assets" in tables:
            for (raw_digest,) in conn.execute(
                "SELECT DISTINCT substr(key, 3) FROM assets WHERE key LIKE 'a:%'"
            ):
                if isinstance(raw_digest, str) and _DIGEST_SHAPE_RE.fullmatch(raw_digest):
                    digests.add(raw_digest)
        for digest in digests:
            live.library_digests.add(digest)
            info = live.refs.setdefault(digest, DigestRefInfo())
            info.in_library = True
    except (sqlite3.Error, OSError) as exc:
        live.problems.append(f"library_db:{type(exc).__name__}")
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass


def _scan_projects_root(config_dir: Path, live: LiveAttachmentRefs) -> None:
    """Scan ``projects/*.json`` for open-project sessions & digest refs (fail-closed)."""
    projects_dir = config_dir / "projects"
    try:
        entries = list(os.scandir(projects_dir))
    except FileNotFoundError:
        return
    except OSError:
        live.problems.append("projects_list")
        return

    for entry in entries:
        if entry.name.startswith(".") or not entry.name.endswith(".json"):
            continue
        path = Path(entry.path)
        try:
            if not entry.is_file():
                continue
            raw = path.read_bytes()
            payload = json.loads(raw.decode("utf-8"))
        except (OSError, ValueError):
            live.problems.append(f"project:{entry.name}")
            continue
        if not isinstance(payload, dict):
            live.problems.append(f"project:{entry.name}")
            continue
        status = payload.get("status")
        is_open = not (
            isinstance(status, str) and status.strip().lower() in _PROJECT_CLOSED_STATUSES
        )
        if is_open:
            sessions = payload.get("sessions")
            if isinstance(sessions, list):
                for sid in sessions:
                    if isinstance(sid, str) and sid:
                        live.open_project_sessions.add(sid)
                        live.protected_sessions.add(sid)
        for digest in _extract_digests(raw):
            info = live.refs.setdefault(digest, DigestRefInfo())
            info.in_other_root = True
            if is_open:
                info.in_open_project = True


def _scan_wakes_spooled(config_dir: Path, live: LiveAttachmentRefs) -> None:
    """Scan ``wakes/spooled/*.json`` for digests & collect pending wake sessions."""
    spooled_dir = config_dir / "wakes" / "spooled"
    try:
        entries = list(os.scandir(spooled_dir))
    except FileNotFoundError:
        entries = []
    except OSError:
        live.problems.append("wakes_spooled_list")
        entries = []

    for entry in entries:
        if entry.name.startswith(".") or not entry.name.endswith(".json"):
            continue
        path = Path(entry.path)
        try:
            if not entry.is_file():
                continue
        except OSError:
            live.problems.append(f"wakes_spooled:{entry.name}")
            continue
        live.protected_sessions.add(path.stem)
        try:
            digests = _scan_json_object_file(path)
        except (OSError, ValueError):
            live.problems.append(f"wakes_spooled:{entry.name}")
            continue
        for digest in digests:
            info = live.refs.setdefault(digest, DigestRefInfo())
            info.in_other_root = True

    # Also treat pending wake deliveries & triggers as protected sessions.
    for subdir in (
        config_dir / "wakes" / "deliveries",
        config_dir / "wakes" / "triggers" / "pending",
    ):
        try:
            sub_entries = list(os.scandir(subdir))
        except FileNotFoundError:
            continue
        except OSError:
            live.problems.append(f"wakes_list:{subdir.name}")
            continue
        for entry in sub_entries:
            if not entry.name.startswith(".") and entry.name.endswith(".json"):
                live.protected_sessions.add(Path(entry.name).stem)


def _scan_agents_root(config_dir: Path, live: LiveAttachmentRefs) -> None:
    """Scan ``agents/*/transcript.*`` for digest refs (fail-closed)."""
    agents_dir = config_dir / "agents"
    try:
        entries = list(os.scandir(agents_dir))
    except FileNotFoundError:
        return
    except OSError:
        live.problems.append("agents_list")
        return

    for entry in entries:
        try:
            if not entry.is_dir():
                continue
        except OSError:
            live.problems.append(f"agent_stat:{entry.name}")
            continue
        digests, problem = _scan_transcript_dir(Path(entry.path))
        if problem is not None:
            live.problems.append(f"agent_{problem}")
            continue
        for digest in digests:
            info = live.refs.setdefault(digest, DigestRefInfo())
            info.in_other_root = True


def _collect_global_protected_sessions(
    config_dir: Path,
    live: LiveAttachmentRefs,
    *,
    live_dir: Path | None,
) -> set[str]:
    """Collect singleton/global protected session IDs (fail-closed on unreadable state)."""
    from local_operator.session import cleanup

    live_sessions: set[str] = set()
    if live_dir is not None:
        live_sessions.add(Path(live_dir).name)
        live.protected_sessions.add(Path(live_dir).name)

    # Pinned sessions (raises GuardUnavailable on unreadable sidebar-pins.json).
    try:
        live.protected_sessions.update(cleanup.pinned_session_ids(config_dir))
    except Exception:  # noqa: BLE001 - fail closed if pin state cannot be read
        live.problems.append("pinned_sessions")

    # Operator holds file readability check (fail-closed if unreadable/corrupt).
    try:
        cleanup.hold_for(config_dir / "sessions", "__probe__")
    except cleanup.HoldsUnreadable:
        live.problems.append("holds_unreadable")
    except Exception:  # noqa: BLE001
        live.problems.append("holds_error")

    # Aida & Librarian singleton sessions (fail-closed if state file exists & unreadable).
    for name, rel_path in (
        ("aida", config_dir / "aida" / "state.json"),
        ("librarian", config_dir / "librarian" / "state.json"),
    ):
        try:
            raw = rel_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            continue
        except OSError:
            live.problems.append(f"{name}_state")
            continue
        try:
            payload = json.loads(raw)
        except ValueError:
            live.problems.append(f"{name}_state")
            continue
        if isinstance(payload, dict):
            sid = payload.get("session_id")
            if isinstance(sid, str) and sid:
                live.protected_sessions.add(sid)

    # Team Bridge designated chief-of-staff session.
    tb_dir = config_dir / "team_bridge"
    if tb_dir.is_dir():
        try:
            from local_operator.team_bridge.store import Store

            tb_store = Store(config_dir)
            owner = tb_store.active_owner_readonly()
            if owner is not None:
                cos = tb_store.designated_session_for_readonly(owner)
                if isinstance(cos, str) and cos:
                    live.protected_sessions.add(cos)
        except Exception:  # noqa: BLE001 - unreadable bridge store fails closed
            live.problems.append("team_bridge_state")

    return live_sessions


def _session_protection_flags(
    session_dir: Path,
    config_dir: Path,
    *,
    now: float,
    global_protected: set[str],
    live_sessions: set[str],
) -> tuple[bool, bool]:
    """Return ``(is_live, is_protected)`` for one session directory (fail-closed)."""
    from local_operator.session import cleanup, compression

    sid = session_dir.name
    sessions_dir = config_dir / "sessions"
    is_live = sid in live_sessions
    try:
        if not is_live:
            if (
                cleanup._claimed(session_dir, now)  # noqa: SLF001
                or bool(cleanup._lease_runtime_alive(session_dir))  # noqa: SLF001
                or compression.lock_is_busy(session_dir)
            ):
                is_live = True
    except Exception:  # noqa: BLE001 - unprovable => live
        return True, True

    if is_live or sid in global_protected:
        return is_live, True

    try:
        if cleanup.hold_for(sessions_dir, sid) is not None:
            return False, True
        if cleanup._has_armed_wake(config_dir, sid):  # noqa: SLF001
            return False, True
        if cleanup._has_armed_monitor(config_dir, sid):  # noqa: SLF001
            return False, True
        if cleanup._has_spooled_mail(session_dir):  # noqa: SLF001
            return False, True
        if cleanup._has_open_asks(session_dir):  # noqa: SLF001
            return False, True
    except Exception:  # noqa: BLE001 - fail closed
        return False, True

    return False, False


def collect_live_attachment_refs(
    config_dir: Path,
    *,
    now: float | None = None,
    live_dir: Path | None = None,
) -> LiveAttachmentRefs:
    """Scan EVERY live attachment reference root and protection signal.

    Fail-closed by construction: any unreadable directory, corrupt JSON/SQLite
    root, or undecodable transcript records an entry in ``result.problems`` so
    callers abort Tier 0 & Tier 2 deletions cleanly.
    """
    from local_operator.session import retention

    moment = time.time() if now is None else float(now)
    root = Path(config_dir)
    live = LiveAttachmentRefs()

    _scan_projects_root(root, live)
    _scan_library_digests(root, live)
    _scan_wakes_spooled(root, live)
    _scan_agents_root(root, live)
    live_sessions = _collect_global_protected_sessions(root, live, live_dir=live_dir)

    sessions_dir = root / "sessions"
    try:
        session_entries = list(os.scandir(sessions_dir))
    except FileNotFoundError:
        session_entries = []
    except OSError:
        live.problems.append("sessions_list")
        session_entries = []

    for entry in session_entries:
        try:
            if not entry.is_dir():
                continue
        except OSError:
            live.problems.append(f"session_stat:{entry.name}")
            continue
        sdir = Path(entry.path)
        sid = entry.name
        live.scanned_sessions += 1

        is_live, is_protected = _session_protection_flags(
            sdir,
            root,
            now=moment,
            global_protected=live.protected_sessions,
            live_sessions=live_sessions,
        )
        if is_protected:
            live.protected_sessions.add(sid)
        in_open_project = sid in live.open_project_sessions
        activity = retention.session_activity(sdir)

        session_digests: set[str] = set()
        t_digests, t_problem = _scan_transcript_dir(sdir)
        if t_problem is not None:
            live.problems.append(t_problem)
        else:
            session_digests.update(t_digests)

        for aux_name in ("asks.jsonl", "inbox.jsonl"):
            aux_path = sdir / aux_name
            try:
                aux_digests = _scan_jsonl_objects_file(aux_path)
            except FileNotFoundError:
                continue
            except (OSError, ValueError):
                live.problems.append(f"{aux_name}:{sid}")
                continue
            session_digests.update(aux_digests)

        for digest in session_digests:
            info = live.refs.setdefault(digest, DigestRefInfo())
            info.session_ids.add(sid)
            if activity is None:
                info.any_unknown_activity = True
            elif info.newest_session_activity is None or activity > info.newest_session_activity:
                info.newest_session_activity = activity
            if is_live:
                info.any_live_session = True
            if is_protected:
                info.any_protected_session = True
            if in_open_project:
                info.in_open_project = True

    return live


# ---------------------------------------------------------------------------
# Attachment Store Enumeration (Flat + Sharded)
# ---------------------------------------------------------------------------


def _classify_attachment_filename(name: str) -> tuple[str, str] | None:
    """Parse ``<32hex>.(bin|json|peaks.json|txt)`` into ``(digest, kind)``."""
    for suffix, kind in (
        (".peaks.json", "peaks"),
        (".bin", "bin"),
        (".json", "json"),
        (".txt", "txt"),
    ):
        if name.endswith(suffix):
            stem = name[: -len(suffix)]
            if _DIGEST_SHAPE_RE.fullmatch(stem):
                return stem, kind
            return None
    return None


def _enumerate_attachment_blobs(attachments_root: Path) -> list[_DiskBlobGroup]:
    """Discover all attachment blob groups across flat and ``<ab>/`` sharded layouts."""
    groups: dict[str, _DiskBlobGroup] = {}
    try:
        if is_link(attachments_root) or not attachments_root.is_dir():
            return []
        top_entries = list(os.scandir(attachments_root))
    except OSError:
        return []

    def _record_file(path: Path, digest: str, kind: str, st: os.stat_result) -> None:
        grp = groups.setdefault(digest, _DiskBlobGroup(digest=digest))
        if kind == "bin":
            grp.content_paths.append(path)
        elif kind == "json":
            grp.meta_paths.append(path)
        elif kind == "peaks":
            grp.peaks_paths.append(path)
        else:
            grp.text_paths.append(path)
        if st.st_mtime > grp.newest_mtime:
            grp.newest_mtime = st.st_mtime
        grp.total_bytes += st.st_size
        grp.file_sigs[path] = (st.st_ino, st.st_size, st.st_mtime_ns)

    for entry in top_entries:
        try:
            if is_link(entry):
                continue
            if entry.is_file(follow_symlinks=False):
                parsed = _classify_attachment_filename(entry.name)
                if parsed is None:
                    continue
                st = entry.stat(follow_symlinks=False)
                if _stat.S_ISREG(st.st_mode):
                    _record_file(Path(entry.path), parsed[0], parsed[1], st)
            elif entry.is_dir(follow_symlinks=False) and _SHARD_DIR_RE.fullmatch(entry.name):
                shard = entry.name
                try:
                    shard_entries = list(os.scandir(entry.path))
                except OSError:
                    continue
                for child in shard_entries:
                    try:
                        if is_link(child) or not child.is_file(follow_symlinks=False):
                            continue
                        parsed = _classify_attachment_filename(child.name)
                        if parsed is None or parsed[0][:2] != shard:
                            continue
                        st = child.stat(follow_symlinks=False)
                        if _stat.S_ISREG(st.st_mode):
                            _record_file(Path(child.path), parsed[0], parsed[1], st)
                    except OSError:
                        continue
        except OSError:
            continue

    ordered = list(groups.values())
    # Deterministic oldest-first ordering so bounded passes always make progress.
    ordered.sort(key=lambda g: (g.newest_mtime, g.digest))
    return ordered


# ---------------------------------------------------------------------------
# Tier 1 Compression Helpers
# ---------------------------------------------------------------------------


def _is_lossless_compressible_mime(mime_type: str) -> bool:
    base = mime_type.split(";", 1)[0].strip().lower()
    return base.startswith("text/") or base in LOSSLESS_MIME_EXACT


def _try_lossless_zstd(
    store: Any,
    digest: str,
    *,
    now: float,
    dry_run: bool,
) -> int:
    """Attempt Tier 1 lossless zstd compression. Returns bytes freed (0 if skipped)."""
    from local_operator.session import compression

    desc = store.describe_blob(digest)
    if desc is None or desc.encoding != "raw" or desc.tier != "raw":
        return 0
    if desc.skip_tier1 == _LOSSLESS_PROFILE_KEY:
        return 0
    if desc.size_bytes <= LOSSLESS_MIN_BYTES:
        return 0
    if not _is_lossless_compressible_mime(desc.mime_type):
        return 0

    meta_path = desc.path.with_suffix(".json")
    try:
        bin_st = desc.path.lstat()
        meta_st = meta_path.lstat()
        if not (_stat.S_ISREG(bin_st.st_mode) and _stat.S_ISREG(meta_st.st_mode)):
            return 0
    except OSError:
        return 0
    blob_mtime = max(bin_st.st_mtime, meta_st.st_mtime)
    if now - blob_mtime <= LOSSLESS_MIN_AGE_SECONDS:
        return 0

    zstd_mod = compression.zstd_decoder()
    if zstd_mod is None or not hasattr(zstd_mod, "compress"):
        return 0

    try:
        raw = desc.path.read_bytes()
        existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    if not isinstance(existing_meta, dict):
        return 0
    raw_sha = hashlib.sha256(raw).hexdigest()
    if not desc.matches_disk_sha256(raw_sha):
        return 0

    try:
        compressed = bytes(zstd_mod.compress(raw, level=ZSTD_LEVEL))
        if not compressed or len(compressed) >= int(len(raw) * COMPRESSION_SAVINGS_RATIO):
            if not dry_run:
                _atomic_stamp_skip_tier1(
                    meta_path,
                    existing_meta,
                    _LOSSLESS_PROFILE_KEY,
                    attachments_root=store.root,
                    orig_meta_sig=(meta_st.st_ino, meta_st.st_size, meta_st.st_mtime_ns),
                    mtime_ns_pair=(meta_st.st_atime_ns, meta_st.st_mtime_ns),
                )
            return 0
        # Verify round-trip SHA-256 identity before swapping on disk.
        decoded = bytes(zstd_mod.decompress(compressed))
    except Exception:  # noqa: BLE001
        return 0
    if hashlib.sha256(decoded).hexdigest() != raw_sha or raw_sha[:32] != digest:
        return 0

    freed = len(raw) - len(compressed)
    if dry_run:
        return freed

    stored_sha256 = hashlib.sha256(compressed).hexdigest()
    new_meta = dict(existing_meta)
    new_meta.update(
        {
            "digest": digest,
            "mime_type": desc.mime_type,
            "bytes": len(compressed),
            "encoding": "zstd",
            "stored_sha256": stored_sha256,
            "original_mime_type": desc.original_mime_type or desc.mime_type,
            "original_bytes": desc.original_bytes if desc.original_bytes is not None else len(raw),
            "tier": "lossless",
            "compressed_at": int(now),
        }
    )
    ok = _atomic_publish_blob(
        desc.path,
        meta_path,
        compressed,
        new_meta,
        attachments_root=store.root,
        orig_sig=(bin_st.st_ino, bin_st.st_size, bin_st.st_mtime_ns),
        mtime_ns_pair=(bin_st.st_atime_ns, bin_st.st_mtime_ns),
    )
    if not ok:
        return 0
    verified = store.get_bytes(digest)
    if verified is None or verified[0] != raw:
        logger.warning("attachment_gc: post-publish lossless verification failed for %s", digest)
        return 0
    return freed


def _encode_lossy_webp(raw: bytes, *, quality: int, max_dim: int) -> bytes | None:
    """Encode PNG/BMP/JPEG bytes as WebP preserving alpha & orientation."""
    try:
        from PIL import Image, ImageOps
    except ImportError:
        return None
    try:
        with Image.open(io.BytesIO(raw)) as img:
            # Skip animated PNGs so multi-frame animations are never flattened.
            if getattr(img, "is_animated", False) or getattr(img, "n_frames", 1) > 1:
                return None
            img.load()
            oriented = ImageOps.exif_transpose(img)
            if oriented is None:
                oriented = img
            has_alpha = oriented.mode in ("RGBA", "LA") or (
                oriented.mode == "P" and "transparency" in oriented.info
            )
            converted = oriented.convert("RGBA" if has_alpha else "RGB")
            if max(converted.width, converted.height) > max_dim:
                converted.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            converted.save(out, format="WEBP", quality=quality, method=4)
            webp = out.getvalue()
        if not webp:
            return None
        with Image.open(io.BytesIO(webp)) as check:
            check.load()
        return webp
    except Exception:  # noqa: BLE001 - unreadable/unsupported image stays raw
        return None


def _try_lossy_webp(
    store: Any,
    digest: str,
    ref_info: DigestRefInfo,
    *,
    now: float,
    dry_run: bool,
) -> int:
    """Attempt Tier 1 lossy WebP compression. Returns bytes freed (0 if skipped)."""
    desc = store.describe_blob(digest)
    if desc is None or desc.encoding != "raw" or desc.tier != "raw":
        return 0
    if desc.size_bytes <= LOSSY_MIN_BYTES:
        return 0
    base_mime = desc.mime_type.split(";", 1)[0].strip().lower()
    if base_mime not in LOSSY_SOURCE_MIMES:
        return 0

    meta_path = desc.path.with_suffix(".json")
    try:
        bin_st = desc.path.lstat()
        meta_st = meta_path.lstat()
        if not (_stat.S_ISREG(bin_st.st_mode) and _stat.S_ISREG(meta_st.st_mode)):
            return 0
    except OSError:
        return 0
    blob_age = now - max(bin_st.st_mtime, meta_st.st_mtime)

    if ref_info.in_library or ref_info.in_open_project:
        if blob_age <= LIBRARY_IMAGE_MIN_AGE_SECONDS:
            return 0
        quality = LIBRARY_IMAGE_WEBP_QUALITY
        max_dim = LIBRARY_IMAGE_MAX_DIM
    else:
        if blob_age <= SESSION_IMAGE_MIN_AGE_SECONDS:
            return 0
        if ref_info.any_live_session or ref_info.any_unknown_activity:
            return 0
        if (
            ref_info.newest_session_activity is not None
            and now - ref_info.newest_session_activity <= SESSION_IMAGE_IDLE_SECONDS
        ):
            return 0
        quality = SESSION_IMAGE_WEBP_QUALITY
        max_dim = SESSION_IMAGE_MAX_DIM

    profile_key = f"webp:q{quality}:d{max_dim}"
    if desc.skip_tier1 == profile_key:
        return 0

    try:
        raw = desc.path.read_bytes()
        existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    if not isinstance(existing_meta, dict):
        return 0
    if not desc.matches_disk_sha256(hashlib.sha256(raw).hexdigest()):
        return 0

    webp = _encode_lossy_webp(raw, quality=quality, max_dim=max_dim)
    if webp is None:
        return 0
    if len(webp) >= int(len(raw) * COMPRESSION_SAVINGS_RATIO):
        if not dry_run:
            _atomic_stamp_skip_tier1(
                meta_path,
                existing_meta,
                profile_key,
                attachments_root=store.root,
                orig_meta_sig=(meta_st.st_ino, meta_st.st_size, meta_st.st_mtime_ns),
                mtime_ns_pair=(meta_st.st_atime_ns, meta_st.st_mtime_ns),
            )
        return 0

    freed = len(raw) - len(webp)
    if dry_run:
        return freed

    stored_sha256 = hashlib.sha256(webp).hexdigest()
    new_meta = dict(existing_meta)
    new_meta.update(
        {
            "digest": digest,
            "mime_type": "image/webp",
            "bytes": len(webp),
            "encoding": "raw",
            "stored_sha256": stored_sha256,
            "original_mime_type": desc.original_mime_type or desc.mime_type,
            "original_bytes": desc.original_bytes if desc.original_bytes is not None else len(raw),
            "tier": "lossy",
            "compressed_at": int(now),
        }
    )
    ok = _atomic_publish_blob(
        desc.path,
        meta_path,
        webp,
        new_meta,
        attachments_root=store.root,
        orig_sig=(bin_st.st_ino, bin_st.st_size, bin_st.st_mtime_ns),
        mtime_ns_pair=(bin_st.st_atime_ns, bin_st.st_mtime_ns),
    )
    if not ok:
        return 0
    verified = store.get_bytes(digest)
    if verified is None or verified[0] != webp or verified[1] != "image/webp":
        logger.warning("attachment_gc: post-publish WebP verification failed for %s", digest)
        return 0
    return freed


# ---------------------------------------------------------------------------
# Tier 2 Eligibility & Unlink Helper
# ---------------------------------------------------------------------------


def _eligible_for_tier2_expiration(
    group: _DiskBlobGroup,
    ref_info: DigestRefInfo,
    *,
    now: float,
) -> bool:
    """True iff blob is >30d old, unprotected, non-Library, non-open-project & idle >30d."""
    if now - group.newest_mtime <= EXPIRATION_MIN_AGE_SECONDS:
        return False
    if (
        ref_info.in_library
        or ref_info.in_open_project
        or ref_info.in_other_root
        or ref_info.any_protected_session
        or ref_info.any_live_session
        or ref_info.any_unknown_activity
    ):
        return False
    if not ref_info.session_ids or ref_info.newest_session_activity is None:
        return False
    return now - ref_info.newest_session_activity > EXPIRATION_MIN_AGE_SECONDS


def _recheck_deletable_file(
    path: Path,
    expected_sig: tuple[int, int, int] | None,
    *,
    now: float,
    grace_seconds: float,
) -> tuple[bool, int | None]:
    """Re-stat ``path`` immediately before unlink.

    Returns ``(safe_to_proceed, current_size_or_none)``. Returns ``(False, None)``
    if the file changed ``(st_ino, st_size, st_mtime_ns)``, became non-regular,
    is unreadable, or now has an mtime within ``grace_seconds`` of ``now``.
    """
    try:
        st = path.lstat()
    except FileNotFoundError:
        return True, None
    except OSError:
        return False, None
    if not _stat.S_ISREG(st.st_mode):
        return False, None
    if expected_sig is not None and (st.st_ino, st.st_size, st.st_mtime_ns) != expected_sig:
        return False, None
    if st.st_mtime >= now - grace_seconds:
        return False, None
    return True, st.st_size


def _delete_blob_group(
    group: _DiskBlobGroup,
    attachments_root: Path,
    *,
    now: float,
    grace_seconds: float,
) -> tuple[int, bool]:
    """Unlink ``.json`` FIRST (atomic visibility cutoff), then ``.bin`` & sidecars.

    Returns ``(bytes_freed, aborted)``. Re-stats every ``.json`` and ``.bin``
    BEFORE unlinking ``.json`` AND re-stats every ``.bin`` again BEFORE
    unlinking ``.bin`` so a concurrent ``put_bytes()`` / ``adopt_file()`` touch
    or republish aborts deletion cleanly without racing away a live blob.
    """
    freed = 0
    # 1. Pre-`.json` verification across ALL `.json` and `.bin` paths.
    for path in (*group.meta_paths, *group.content_paths):
        ok, _size = _recheck_deletable_file(
            path,
            group.file_sigs.get(path),
            now=now,
            grace_seconds=grace_seconds,
        )
        if not ok:
            return 0, True

    # 2. Unlink `.json` sidecars first (atomic visibility cutoff).
    for path in group.meta_paths:
        ok, size = _recheck_deletable_file(
            path,
            group.file_sigs.get(path),
            now=now,
            grace_seconds=grace_seconds,
        )
        if not ok:
            return freed, True
        if size is not None and _unlink_regular_within(path, attachments_root):
            freed += size

    # 3. Pre-`.bin` verification: abort if a writer recreated `.json` or touched/replaced `.bin`.
    for meta_path in group.meta_paths:
        try:
            meta_path.lstat()
            return freed, True
        except FileNotFoundError:
            pass
        except OSError:
            return freed, True

    for path in group.content_paths:
        ok, _size = _recheck_deletable_file(
            path,
            group.file_sigs.get(path),
            now=now,
            grace_seconds=grace_seconds,
        )
        if not ok:
            return freed, True

    for path in group.content_paths:
        ok, size = _recheck_deletable_file(
            path,
            group.file_sigs.get(path),
            now=now,
            grace_seconds=grace_seconds,
        )
        if not ok:
            return freed, True
        if size is not None and _unlink_regular_within(path, attachments_root):
            freed += size

    # 4. Remaining sidecars (`.peaks.json`, extracted `.txt`).
    for path in (*group.peaks_paths, *group.text_paths):
        ok, size = _recheck_deletable_file(
            path,
            group.file_sigs.get(path),
            now=now,
            grace_seconds=grace_seconds,
        )
        if not ok:
            return freed, True
        if size is not None and _unlink_regular_within(path, attachments_root):
            freed += size

    return freed, False


# ---------------------------------------------------------------------------
# Public Pass & Maintenance Loop Entry Points
# ---------------------------------------------------------------------------


def run_attachment_gc_pass(
    config_dir: Path,
    *,
    now: float | None = None,
    live_dir: Path | None = None,
    budget_s: float = DEFAULT_BUDGET_S,
    dry_run: bool = False,
    include_project_attachments: bool = True,
    should_stop: Callable[[], bool] | None = None,
    drain_after: tuple[float, str] | None = None,
) -> AttachmentGCResult:
    """Execute one bounded three-tier attachment GC pass (+ project attachments)."""
    from local_operator.session.attachments import ATTACHMENTS_DIRNAME, AttachmentStore

    started = time.perf_counter()
    moment = time.time() if now is None else float(now)
    total_budget = max(0.0, float(budget_s))
    if include_project_attachments and total_budget > 0.0:
        # Reserve 20% (up to PROJECT_ATTACHMENTS_BUDGET_S) so a large attachment
        # backlog never starves project-attachment cleanup/optimization.
        proj_reserved = min(PROJECT_ATTACHMENTS_BUDGET_S, total_budget * 0.20)
        blob_budget = max(0.0, total_budget - proj_reserved)
    else:
        proj_reserved = 0.0
        blob_budget = total_budget
    stop = should_stop or (lambda: False)
    root = Path(config_dir)
    attachments_root = root / ATTACHMENTS_DIRNAME
    result = AttachmentGCResult()
    blob_deadline: float | None = None

    try:
        groups = _enumerate_attachment_blobs(attachments_root)
        if drain_after is not None:
            groups = [g for g in groups if (g.newest_mtime, g.digest) > drain_after]
        if groups:
            live = collect_live_attachment_refs(root, now=moment, live_dir=live_dir)
            result.scanned_sessions = live.scanned_sessions
            if not live.ok:
                result.aborted_reason = "scan:" + ",".join(live.problems[:4])
                if len(live.problems) > 4:
                    result.aborted_reason += f",+{len(live.problems) - 4}"
            store = AttachmentStore(attachments_root)

            # Start the per-blob deadline AFTER reference scanning so a large
            # store scan never burns the whole budget before examining blob #0.
            blob_deadline = time.monotonic() + blob_budget
            last_cursor: tuple[float, str] | None = drain_after
            for group in groups:
                if stop() or (
                    (result.blobs_examined > 0 or blob_budget == 0.0)
                    and time.monotonic() >= blob_deadline
                ):
                    result.budget_exhausted = True
                    result.drain_cursor = last_cursor
                    break
                result.blobs_examined += 1
                last_cursor = (group.newest_mtime, group.digest)
                ref_info = live.refs.get(group.digest)

                # Tier 0: All-root fail-closed orphan GC (strictly aborted if scan failed).
                if ref_info is None:
                    if not live.ok:
                        continue
                    if moment - group.newest_mtime > ORPHAN_GRACE_SECONDS:
                        if dry_run:
                            result.orphans_deleted += 1
                            result.orphans_bytes_freed += group.total_bytes
                        else:
                            freed, aborted = _delete_blob_group(
                                group,
                                attachments_root,
                                now=moment,
                                grace_seconds=ORPHAN_GRACE_SECONDS,
                            )
                            if not aborted and (freed > 0 or not store.has(group.digest)):
                                result.orphans_deleted += 1
                                result.orphans_bytes_freed += freed
                    continue

                # Tier 2: Inactive-only expiration (strictly aborted if scan failed).
                if live.ok and _eligible_for_tier2_expiration(group, ref_info, now=moment):
                    if dry_run:
                        result.expired_deleted += 1
                        result.expired_bytes_freed += group.total_bytes
                    else:
                        freed, aborted = _delete_blob_group(
                            group,
                            attachments_root,
                            now=moment,
                            grace_seconds=EXPIRATION_MIN_AGE_SECONDS,
                        )
                        if not aborted and (freed > 0 or not store.has(group.digest)):
                            result.expired_deleted += 1
                            result.expired_bytes_freed += freed
                    continue

                # Tier 1A: Lossless zstd (safe even if auxiliary root failed: bit-identical).
                freed_lossless = _try_lossless_zstd(
                    store, group.digest, now=moment, dry_run=dry_run
                )
                if freed_lossless > 0:
                    result.lossless_compressed += 1
                    result.compression_bytes_freed += freed_lossless
                    continue

                # Tier 1B: Lossy WebP (needs complete Library/project/session facts).
                if live.ok:
                    freed_lossy = _try_lossy_webp(
                        store, group.digest, ref_info, now=moment, dry_run=dry_run
                    )
                    if freed_lossy > 0:
                        result.lossy_compressed += 1
                        result.compression_bytes_freed += freed_lossy

        if include_project_attachments and not stop():
            unused_blob = (
                max(0.0, blob_deadline - time.monotonic())
                if blob_deadline is not None
                else blob_budget
            )
            proj_budget = (
                min(PROJECT_ATTACHMENTS_BUDGET_S, proj_reserved + unused_blob)
                if total_budget > 0.0
                else 0.0
            )
            if proj_budget > 0.0 or total_budget == 0.0:
                from local_operator.projects import sweep_project_attachments

                proj = sweep_project_attachments(
                    root,
                    now=moment,
                    budget_s=proj_budget,
                    dry_run=dry_run,
                )
                result.project_orphans_deleted = proj.orphans_deleted
                result.project_images_transcoded = proj.images_transcoded
                result.project_text_compressed = proj.text_compressed
                result.project_bytes_freed = proj.orphans_bytes_freed + proj.compression_bytes_freed
                if proj.budget_exhausted:
                    result.budget_exhausted = True
    except Exception:  # noqa: BLE001 - housekeeping never crashes the host
        logger.debug("attachment_gc: pass failed", exc_info=True)
        if not result.aborted_reason:
            result.aborted_reason = "error"
    finally:
        result.elapsed_ms = (time.perf_counter() - started) * 1000.0
    return result


def run_attachment_gc_if_due(
    config_dir: Path,
    *,
    live_dir: Path | None = None,
    budget_s: float = DEFAULT_BUDGET_S,
    now: float | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> AttachmentGCResult | None:
    """Run one locked pass iff the 6h freshness stamp is stale (or draining)."""
    moment = time.time() if now is None else float(now)
    root = Path(config_dir)
    try:
        fd = _acquire_gc_lock(root)
    except OSError:
        logger.debug("attachment_gc: lock unavailable", exc_info=True)
        return None
    if fd is None:
        return None
    try:
        if _gc_is_fresh(root, now=moment):
            return None
        cursor = _read_drain_cursor(root)
        result = run_attachment_gc_pass(
            root,
            now=moment,
            live_dir=live_dir,
            budget_s=budget_s,
            should_stop=should_stop,
            drain_after=cursor,
        )
        if not result.aborted_reason:
            keep_draining = result.budget_exhausted and _made_gc_progress(result)
            _write_gc_state(
                root,
                now=moment,
                budget_exhausted=keep_draining,
                drain_cursor=result.drain_cursor if keep_draining else None,
            )
        return result
    finally:
        _release_gc_lock(fd)


def run_attachment_gc_sweeps(
    config_dir: Path,
    *,
    live_dir: Path | None = None,
    should_stop: Callable[[], bool],
    wait: Callable[[float], bool],
    budget_s: float = DEFAULT_BUDGET_S,
) -> str:
    """Recurring 6h maintenance loop sharing the store-maintenance ``stop_event``."""
    root = Path(config_dir)
    while not should_stop():
        delay = STEADY_SWEEP_S
        try:
            fd = _acquire_gc_lock(root)
        except OSError:
            logger.debug("attachment_gc: sweep lock unavailable", exc_info=True)
            return "lock unavailable"
        if fd is None:
            delay = LOCK_BUSY_RETRY_S
        else:
            try:
                moment = time.time()
                if not _gc_is_fresh(root, now=moment):
                    cursor = _read_drain_cursor(root)
                    result = run_attachment_gc_pass(
                        root,
                        now=moment,
                        live_dir=live_dir,
                        budget_s=budget_s,
                        should_stop=should_stop,
                        drain_after=cursor,
                    )
                    keep_draining = result.budget_exhausted and _made_gc_progress(result)
                    if not result.aborted_reason:
                        _write_gc_state(
                            root,
                            now=moment,
                            budget_exhausted=keep_draining,
                            drain_cursor=result.drain_cursor if keep_draining else None,
                        )
                    if keep_draining:
                        delay = DRAIN_RESUME_S
            except Exception:  # noqa: BLE001 - housekeeping never crashes the host
                logger.warning("attachment_gc: sweep failed", exc_info=True)
            finally:
                _release_gc_lock(fd)
        if wait(delay):
            return "stopped"
    return "stopped"
