"""The tamper-evident audit chain (design §12).

Every store, retrieval, update, delete and rename appends a row whose hash
covers the previous row's hash, so an attacker who edits or removes an entry in
the middle breaks the chain at that point and ``lop secret audit --verify``
reports where.

The claim is **tamper-evident, not tamper-proof**, and the design is explicit
that it must not be described as an immutable log: whoever owns the file can
still delete the whole thing, and the ``chflags uappnd`` half of §12 (which
blocks truncation and unlink but which the owner can clear) belongs to the
broker PR along with the mirrored ``audit.log`` file — the broker is the
process that has the peer pid and executable path worth recording. What lands
here is the chain itself and its verifier, over the ``audit`` table.

Never record a value. The columns are deliberately limited to the record's id,
the event, and the peer identity, so a leaked audit log tells an attacker what
happened, not what the secrets are.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import re
import secrets as _secrets
import shutil
import sqlite3
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

try:  # PEP 784 — Python 3.14+ stdlib zstd; <3.14 falls back to gzip for writing.
    from compression import zstd as _zstd  # pyright: ignore[reportMissingImports]
except ImportError:
    _zstd = None

#: The chain's anchor. A fixed non-empty seed rather than ``b""`` so that a row
#: whose ``prev_hash`` was blanked out by an attacker is distinguishable from a
#: genuine first row.
GENESIS = hashlib.sha256(b"local-operator/secret-store/audit/v1").digest()

#: ``meta`` keys written by :func:`rotate_checkpoint`. When ``audit_anchor_hash``
#: is present, :func:`verify` and :func:`last_hash` anchor the remaining hot
#: chain at that hash instead of :data:`GENESIS`, so archived prefix rows can be
#: pruned from SQLite without breaking tamper detection over surviving rows.
AUDIT_ANCHOR_HASH_KEY = "audit_anchor_hash"
AUDIT_ANCHOR_SEQ_KEY = "audit_anchor_seq"

#: Keep 30 days of hot audit rows in ``secrets/store.db`` and 90 days of
#: compressed JSONL archives beside it.
AUDIT_HOT_RETENTION_DAYS = 30
AUDIT_ARCHIVE_RETENTION_DAYS = 90

#: Skip checkpoint rotation on tiny stores so routine maintenance never churns
#: small databases (< 1,000 old rows and < 16 MiB DB size).
AUDIT_ROTATE_MIN_ROWS = 1000
AUDIT_ROTATE_MIN_DB_BYTES = 16 * 1024 * 1024

#: Post-rotation ``VACUUM`` thresholds (reclaim dead space only when worthwhile
#: and disk headroom is safe).
AUDIT_VACUUM_MIN_FREELIST_BYTES = 4 * 1024 * 1024
AUDIT_VACUUM_MIN_FREELIST_RATIO = 0.25
AUDIT_VACUUM_MIN_FREE_DISK_BYTES = 1024 * 1024 * 1024

#: Batch size for streaming verification and archive export so multi-million-row
#: audit tables run in bounded memory rather than loading all rows with fetchall.
_STREAM_BATCH_SIZE = 2048

#: Strict filename shape for rotated audit archives swept past
#: :data:`AUDIT_ARCHIVE_RETENTION_DAYS`.
_ARCHIVE_FILE_RE = re.compile(r"^audit-archive-\d{6}(?:-\d+){0,2}\.jsonl\.(?:zst|gz)$")

#: Per-store rate-limit marker for background audit rotation (once per 24h).
_ROTATE_STAMP_FILENAME = ".audit-rotate-stamp"

#: Default interval between automatic background audit rotations (24 hours).
AUDIT_ROTATE_INTERVAL_S = 86400.0


@dataclass(frozen=True)
class AuditRotationResult:
    """Summary of one :func:`rotate_checkpoint` pass."""

    archived_rows: int
    archive_path: Path | None
    vacuumed: bool
    swept_archives: int


@dataclass(frozen=True)
class AuditEntry:
    """One row of the audit table, as the verifier sees it."""

    ts: float
    event: str
    secret_id: str | None
    session_id: str | None
    pid: int | None
    exe: str | None
    outcome: str
    prev_hash: bytes
    hash: bytes


def _row_to_entry(row: tuple[Any, ...]) -> AuditEntry:
    return AuditEntry(
        ts=row[0],
        event=row[1],
        secret_id=row[2],
        session_id=row[3],
        pid=row[4],
        exe=row[5],
        outcome=row[6],
        prev_hash=bytes(row[7]) if row[7] is not None else b"",
        hash=bytes(row[8]) if row[8] is not None else b"",
    )


def _read_anchor_row(connection: sqlite3.Connection) -> tuple[bool, bytes | None]:
    """Return ``(has_anchor_row, raw_bytes_or_none)`` from ``meta``.

    A missing ``meta`` table (e.g. a minimal test table) is treated as absent
    rather than an error. A present row whose value is not a 32-byte digest is
    returned as ``(True, None)`` so :func:`verify` fails closed.
    """
    try:
        row = connection.execute(
            "SELECT v FROM meta WHERE k = ?", (AUDIT_ANCHOR_HASH_KEY,)
        ).fetchone()
    except sqlite3.OperationalError:
        return False, None
    if row is None:
        return False, None
    raw = row[0]
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        return True, None
    blob = bytes(raw)
    if len(blob) != 32:
        return True, None
    return True, blob


def anchor_hash(connection: sqlite3.Connection) -> bytes:
    """The starting hash for the hot ``audit`` table: checkpoint anchor or ``GENESIS``."""
    has_row, blob = _read_anchor_row(connection)
    if not has_row:
        return GENESIS
    if blob is None:
        return b""
    return blob


def canonical_row(
    ts: float,
    event: str,
    secret_id: str | None,
    session_id: str | None,
    pid: int | None,
    exe: str | None,
    outcome: str,
) -> bytes:
    """Serialise a row for hashing, unambiguously.

    Length-prefixed fields rather than a separator: a session id containing the
    separator byte would otherwise let two different rows serialise identically,
    which is the standard way a naive chain is forged. ``ts`` is formatted with
    a fixed repr so the same row always hashes the same on re-read from SQLite.
    """
    parts: list[bytes] = [
        f"{ts:.6f}".encode("ascii"),
        event.encode("utf-8"),
        (secret_id or "").encode("utf-8"),
        (session_id or "").encode("utf-8"),
        str(pid if pid is not None else "").encode("ascii"),
        (exe or "").encode("utf-8"),
        outcome.encode("utf-8"),
    ]
    return b"".join(len(part).to_bytes(4, "big") + part for part in parts)


def chain_hash(prev_hash: bytes, row: bytes) -> bytes:
    """``SHA256(prev_hash || canonical(row))`` — the link itself."""
    return hashlib.sha256(prev_hash + row).digest()


def last_hash(connection: sqlite3.Connection) -> bytes:
    """The hash the next appended row must chain from.

    Ordered by ``rowid``, not by ``ts``: two appends inside the same
    millisecond, or a clock that steps backwards, must not reorder the chain.
    When the hot table is empty after a checkpoint rotation, continues from
    ``meta["audit_anchor_hash"]`` rather than resetting to :data:`GENESIS`.
    """
    cursor = connection.execute("SELECT hash FROM audit ORDER BY rowid DESC LIMIT 1")
    row = cursor.fetchone()
    if row is not None and row[0] is not None:
        return bytes(row[0])
    return anchor_hash(connection)


def append(
    connection: sqlite3.Connection,
    *,
    event: str,
    ts: float,
    outcome: str,
    secret_id: str | None = None,
    session_id: str | None = None,
    pid: int | None = None,
    exe: str | None = None,
) -> bytes:
    """Append one entry and return its hash.

    Takes the caller's open connection and does not commit: the audit row and
    the change it describes belong in the same transaction, or a crash between
    them produces a store whose history disagrees with its contents.
    """
    previous = last_hash(connection)
    digest = chain_hash(
        previous, canonical_row(ts, event, secret_id, session_id, pid, exe, outcome)
    )
    connection.execute(
        "INSERT INTO audit(ts, event, secret_id, session_id, pid, exe, outcome, prev_hash, hash)"
        " VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (ts, event, secret_id, session_id, pid, exe, outcome, previous, digest),
    )
    return digest


def entries(connection: sqlite3.Connection, limit: int | None = None) -> list[AuditEntry]:
    """Read the chain in append order, newest last.

    When ``limit`` is provided, fetches only the newest ``limit`` rows via
    ``ORDER BY rowid DESC LIMIT ?`` and reverses them so large tables never
    materialise millions of rows in RAM.
    """
    if limit is not None:
        if limit <= 0:
            return []
        sql = (
            "SELECT ts, event, secret_id, session_id, pid, exe, outcome, prev_hash, hash"
            " FROM audit ORDER BY rowid DESC LIMIT ?"
        )
        rows = connection.execute(sql, (limit,)).fetchall()
        rows.reverse()
        return [_row_to_entry(row) for row in rows]
    sql = (
        "SELECT ts, event, secret_id, session_id, pid, exe, outcome, prev_hash, hash"
        " FROM audit ORDER BY rowid"
    )
    cursor = connection.execute(sql)
    result: list[AuditEntry] = []
    while True:
        batch = cursor.fetchmany(_STREAM_BATCH_SIZE)
        if not batch:
            break
        result.extend(_row_to_entry(row) for row in batch)
    return result


def verify(connection: sqlite3.Connection) -> tuple[bool, int | None, str]:
    """Walk the chain in streaming batches; return ``(ok, broken_position, message)``.

    ``broken_position`` is the 1-based index of the first hot entry that does
    not verify, which is the number the operator needs — it says *where* history
    stopped being trustworthy, and everything before it is still evidence.

    Anchors at ``meta["audit_anchor_hash"]`` when checkpoint rotation has
    archived an older prefix, else :data:`GENESIS`.

    Two distinct breaks are reported separately because they mean different
    things: a wrong ``prev_hash`` means a row was removed or reordered ahead of
    this one (or the checkpoint anchor was altered), while a wrong ``hash`` over
    a correct ``prev_hash`` means this row's own contents were edited in place.
    """
    has_anchor, anchor_blob = _read_anchor_row(connection)
    if has_anchor:
        if anchor_blob is None:
            return (
                False,
                1,
                "audit chain broken at entry 1: checkpoint anchor hash is corrupt",
            )
        expected = anchor_blob
    else:
        expected = GENESIS

    cursor = connection.execute(
        "SELECT ts, event, secret_id, session_id, pid, exe, outcome, prev_hash, hash"
        " FROM audit ORDER BY rowid"
    )
    position = 0
    while True:
        batch = cursor.fetchmany(_STREAM_BATCH_SIZE)
        if not batch:
            break
        for row in batch:
            position += 1
            entry = _row_to_entry(row)
            if entry.prev_hash != expected:
                return (
                    False,
                    position,
                    f"audit chain broken at entry {position}: an earlier entry was removed "
                    "or reordered",
                )
            recomputed = chain_hash(
                expected,
                canonical_row(
                    entry.ts,
                    entry.event,
                    entry.secret_id,
                    entry.session_id,
                    entry.pid,
                    entry.exe,
                    entry.outcome,
                ),
            )
            if recomputed != entry.hash:
                return (
                    False,
                    position,
                    f"audit chain broken at entry {position}: this entry was edited after "
                    "it was written",
                )
            expected = entry.hash
    return True, None, "audit chain intact"


def _archive_suffix() -> str:
    return ".jsonl.zst" if _zstd is not None else ".jsonl.gz"


def _choose_archive_path(secrets_dir: Path, cut_ts: float, cut_rowid: int, now_ts: float) -> Path:
    ym = time.strftime("%Y%m", time.gmtime(cut_ts))
    suffix = _archive_suffix()
    candidate = secrets_dir / f"audit-archive-{ym}{suffix}"
    if not candidate.exists():
        return candidate
    candidate = secrets_dir / f"audit-archive-{ym}-{cut_rowid}{suffix}"
    if not candidate.exists():
        return candidate
    return secrets_dir / f"audit-archive-{ym}-{cut_rowid}-{int(now_ts)}{suffix}"


class _AuditChainCorruptError(ValueError):
    """Raised internally when the archived prefix fails hash-chain verification."""


def _write_archive_stream(
    connection: sqlite3.Connection,
    cut_rowid: int,
    secrets_dir: Path,
    *,
    expected_anchor: bytes,
    expected_count: int,
    expected_h_cut: bytes,
) -> Path:
    """Stream and verify rows ``rowid <= cut_rowid`` into a ``0600`` ``O_EXCL`` temp archive.

    Verifies every row's ``prev_hash`` and recomputed ``chain_hash`` inline from
    ``expected_anchor`` so checkpoint rotation can never advance
    ``meta["audit_anchor_hash"]`` over a tampered prefix and launder a broken
    audit chain into a green one. Fails closed (unlinks temp file and raises
    :class:`_AuditChainCorruptError`) on any chain break, type corruption, count
    mismatch, or cutoff hash mismatch.
    """
    suffix = _archive_suffix()
    tmp_path = secrets_dir / (f".audit-archive.{os.getpid()}.{_secrets.token_hex(6)}{suffix}.tmp")
    fd = os.open(tmp_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        expected = expected_anchor
        position = 0
        last_rowid: int | None = None
        with os.fdopen(fd, "wb") as raw_handle:
            if _zstd is not None:
                compressor: Any = _zstd.ZstdFile(raw_handle, mode="wb", level=1)
            else:
                compressor = gzip.GzipFile(fileobj=raw_handle, mode="wb", compresslevel=6)
            with compressor as out:
                cursor = connection.execute(
                    "SELECT rowid, ts, event, secret_id, session_id, pid, exe, outcome,"
                    " prev_hash, hash FROM audit WHERE rowid <= ? ORDER BY rowid",
                    (cut_rowid,),
                )
                while True:
                    batch = cursor.fetchmany(_STREAM_BATCH_SIZE)
                    if not batch:
                        break
                    chunk = bytearray()
                    for row in batch:
                        position += 1
                        rowid = int(row[0])
                        entry = _row_to_entry(row[1:])
                        if entry.prev_hash != expected:
                            raise _AuditChainCorruptError(
                                f"audit chain broken at entry {position} (rowid {rowid}): "
                                "prev_hash mismatch"
                            )
                        try:
                            recomputed = chain_hash(
                                expected,
                                canonical_row(
                                    entry.ts,
                                    entry.event,
                                    entry.secret_id,
                                    entry.session_id,
                                    entry.pid,
                                    entry.exe,
                                    entry.outcome,
                                ),
                            )
                        except (TypeError, ValueError, AttributeError) as exc:
                            raise _AuditChainCorruptError(
                                f"audit chain broken at entry {position} (rowid {rowid}): "
                                "corrupt row fields"
                            ) from exc
                        if recomputed != entry.hash:
                            raise _AuditChainCorruptError(
                                f"audit chain broken at entry {position} (rowid {rowid}): "
                                "row hash mismatch"
                            )
                        expected = entry.hash
                        last_rowid = rowid
                        record = {
                            "rowid": rowid,
                            "ts": entry.ts,
                            "event": entry.event,
                            "secret_id": entry.secret_id,
                            "session_id": entry.session_id,
                            "pid": entry.pid,
                            "exe": entry.exe,
                            "outcome": entry.outcome,
                            "prev_hash": entry.prev_hash.hex(),
                            "hash": entry.hash.hex(),
                        }
                        chunk.extend(
                            (json.dumps(record, separators=(",", ":")) + "\n").encode("utf-8")
                        )
                    out.write(chunk)
            if position != expected_count or last_rowid != cut_rowid or expected != expected_h_cut:
                raise _AuditChainCorruptError(
                    "audit prefix changed or failed cutoff hash check during archive export"
                )
            raw_handle.flush()
            os.fsync(raw_handle.fileno())
    except BaseException:
        _unlink_regular_file(tmp_path)
        raise
    return tmp_path


def _unlink_regular_file(path: Path) -> bool:
    """Unlink ``path`` only if ``lstat`` confirms it is a regular file."""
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


def sweep_audit_archives(
    secrets_dir: Path,
    *,
    now: float | None = None,
    max_age_days: int = AUDIT_ARCHIVE_RETENTION_DAYS,
) -> int:
    """Remove rotated ``audit-archive-*.jsonl.{zst,gz}`` files older than ``max_age_days``."""
    moment = time.time() if now is None else now
    cutoff = moment - max(0, max_age_days) * 86400.0
    removed = 0
    try:
        entries_iter = list(os.scandir(secrets_dir))
    except OSError:
        return 0
    for entry in entries_iter:
        if not _ARCHIVE_FILE_RE.fullmatch(entry.name):
            continue
        target = Path(entry.path)
        try:
            st = os.lstat(target)
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        if st.st_mtime < cutoff:
            if _unlink_regular_file(target):
                removed += 1
    return removed


def _read_meta_int_safe(connection: sqlite3.Connection, key: str, default: int) -> int:
    row = connection.execute("SELECT v FROM meta WHERE k = ?", (key,)).fetchone()
    if row is None or row[0] is None:
        return default
    try:
        return int(bytes(row[0]).decode("ascii"))
    except (TypeError, ValueError, UnicodeDecodeError):
        return default


def rotate_checkpoint(
    connection: sqlite3.Connection,
    secrets_dir: Path,
    *,
    db_path: Path | None = None,
    now: float | None = None,
    hot_retention_days: int = AUDIT_HOT_RETENTION_DAYS,
    archive_retention_days: int = AUDIT_ARCHIVE_RETENTION_DAYS,
    min_rows: int = AUDIT_ROTATE_MIN_ROWS,
    min_db_bytes: int = AUDIT_ROTATE_MIN_DB_BYTES,
    vacuum_min_freelist_bytes: int = AUDIT_VACUUM_MIN_FREELIST_BYTES,
    vacuum_min_freelist_ratio: float = AUDIT_VACUUM_MIN_FREELIST_RATIO,
    vacuum_min_free_disk_bytes: int = AUDIT_VACUUM_MIN_FREE_DISK_BYTES,
) -> AuditRotationResult:
    """Archive and prune audit rows older than ``hot_retention_days``, preserving chain integrity.

    Exports a strictly contiguous prefix (``rowid <= cut``) so non-monotonic
    timestamps can never punch a hole in the hash chain. Records the cutoff
    row's hash in ``meta["audit_anchor_hash"]`` and cumulative count in
    ``meta["audit_anchor_seq"]`` in the same ``BEGIN IMMEDIATE`` transaction as
    the ``DELETE``, then runs a disk-headroom-guarded ``VACUUM`` when dead pages
    exceed the threshold. Always sweeps archives past ``archive_retention_days``.
    """
    moment = time.time() if now is None else now

    # Refuse to mutate stores from a schema version newer than this binary knows.
    # Lazy import avoids an import cycle (`store` imports `audit`) while staying
    # in sync with schema promotions such as v2's transfer inbox.
    from local_operator.secrets.store import SCHEMA_VERSION

    if _read_meta_int_safe(connection, "schema_version", 1) > SCHEMA_VERSION:
        swept = sweep_audit_archives(secrets_dir, now=moment, max_age_days=archive_retention_days)
        return AuditRotationResult(0, None, False, swept)

    # Validate any existing checkpoint anchor BEFORE sweeping or archiving.
    # Fail closed on a corrupt anchor so tamper evidence is never masked.
    has_anchor, anchor_blob = _read_anchor_row(connection)
    if has_anchor and anchor_blob is None:
        logger.warning("secrets audit rotation aborted: checkpoint anchor hash in meta is corrupt")
        return AuditRotationResult(
            archived_rows=0, archive_path=None, vacuumed=False, swept_archives=0
        )
    expected_anchor = anchor_blob if (has_anchor and anchor_blob is not None) else GENESIS

    cutoff_ts = moment - max(0, hot_retention_days) * 86400.0
    first_hot = connection.execute(
        "SELECT MIN(rowid) FROM audit WHERE ts >= ?", (cutoff_ts,)
    ).fetchone()
    if first_hot is not None and first_hot[0] is not None:
        cut_limit = int(first_hot[0]) - 1
    else:
        max_row = connection.execute("SELECT MAX(rowid) FROM audit").fetchone()
        cut_limit = int(max_row[0]) if (max_row is not None and max_row[0] is not None) else 0
    if cut_limit <= 0:
        swept = sweep_audit_archives(secrets_dir, now=moment, max_age_days=archive_retention_days)
        return AuditRotationResult(0, None, False, swept)

    summary = connection.execute(
        "SELECT COUNT(*), MAX(rowid) FROM audit WHERE rowid <= ?", (cut_limit,)
    ).fetchone()
    if summary is None or not summary[0] or summary[1] is None:
        swept = sweep_audit_archives(secrets_dir, now=moment, max_age_days=archive_retention_days)
        return AuditRotationResult(0, None, False, swept)
    old_count = int(summary[0])
    actual_cut = int(summary[1])

    db_size = 0
    if db_path is not None:
        try:
            db_size = db_path.stat().st_size
        except OSError:
            db_size = 0
    if old_count < min_rows and db_size < min_db_bytes:
        swept = sweep_audit_archives(secrets_dir, now=moment, max_age_days=archive_retention_days)
        return AuditRotationResult(0, None, False, swept)

    cut_row = connection.execute(
        "SELECT hash, ts FROM audit WHERE rowid = ?", (actual_cut,)
    ).fetchone()
    if cut_row is None or cut_row[0] is None or cut_row[1] is None:
        logger.warning("secrets audit rotation aborted: cutoff row %d is corrupt", actual_cut)
        return AuditRotationResult(
            archived_rows=0, archive_path=None, vacuumed=False, swept_archives=0
        )
    h_cut = bytes(cut_row[0])
    if len(h_cut) != 32:
        logger.warning(
            "secrets audit rotation aborted: cutoff row %d has invalid hash length %d",
            actual_cut,
            len(h_cut),
        )
        return AuditRotationResult(
            archived_rows=0, archive_path=None, vacuumed=False, swept_archives=0
        )
    try:
        cut_ts = float(cut_row[1])
    except (TypeError, ValueError):
        logger.warning(
            "secrets audit rotation aborted: cutoff row %d has invalid timestamp", actual_cut
        )
        return AuditRotationResult(
            archived_rows=0, archive_path=None, vacuumed=False, swept_archives=0
        )

    # Export and verify the entire archived prefix hash chain outside the write
    # lock so multi-million-row compression does not stall concurrent broker
    # requests; re-verify anchor/bounds under BEGIN IMMEDIATE below.
    try:
        tmp_archive = _write_archive_stream(
            connection,
            actual_cut,
            secrets_dir,
            expected_anchor=expected_anchor,
            expected_count=old_count,
            expected_h_cut=h_cut,
        )
    except _AuditChainCorruptError as exc:
        logger.warning("secrets audit rotation aborted: %s", exc)
        return AuditRotationResult(
            archived_rows=0, archive_path=None, vacuumed=False, swept_archives=0
        )

    archive_path = _choose_archive_path(secrets_dir, cut_ts, actual_cut, moment)
    published = False
    try:
        connection.execute("BEGIN IMMEDIATE")
        try:
            cur_has_anchor, cur_anchor_blob = _read_anchor_row(connection)
            recheck = connection.execute(
                "SELECT COUNT(*), MIN(rowid), MAX(rowid) FROM audit WHERE rowid <= ?",
                (actual_cut,),
            ).fetchone()
            recheck_hash = connection.execute(
                "SELECT hash FROM audit WHERE rowid = ?", (actual_cut,)
            ).fetchone()
            first_prev = (
                connection.execute(
                    "SELECT prev_hash FROM audit WHERE rowid = ?", (int(recheck[1]),)
                ).fetchone()
                if (recheck is not None and recheck[1] is not None)
                else None
            )
            if (
                cur_has_anchor != has_anchor
                or cur_anchor_blob != anchor_blob
                or recheck is None
                or int(recheck[0]) != old_count
                or recheck[2] is None
                or int(recheck[2]) != actual_cut
                or first_prev is None
                or first_prev[0] is None
                or bytes(first_prev[0]) != expected_anchor
                or recheck_hash is None
                or recheck_hash[0] is None
                or bytes(recheck_hash[0]) != h_cut
            ):
                # Another process already rotated this prefix or anchor/bounds changed.
                connection.execute("ROLLBACK")
                _unlink_regular_file(tmp_archive)
                return AuditRotationResult(
                    archived_rows=0, archive_path=None, vacuumed=False, swept_archives=0
                )

            prev_seq = _read_meta_int_safe(connection, AUDIT_ANCHOR_SEQ_KEY, 0)
            new_seq = prev_seq + old_count
            connection.execute(
                "INSERT INTO meta(k, v) VALUES(?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                (AUDIT_ANCHOR_HASH_KEY, h_cut),
            )
            connection.execute(
                "INSERT INTO meta(k, v) VALUES(?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                (AUDIT_ANCHOR_SEQ_KEY, str(new_seq).encode("ascii")),
            )
            connection.execute("DELETE FROM audit WHERE rowid <= ?", (actual_cut,))
            os.replace(tmp_archive, archive_path)
            published = True
            _fsync_dir(secrets_dir)
            connection.execute("COMMIT")
        except BaseException:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
    finally:
        if not published:
            _unlink_regular_file(tmp_archive)

    vacuumed = _maybe_vacuum_after_rotation(
        connection,
        secrets_dir,
        min_freelist_bytes=vacuum_min_freelist_bytes,
        min_freelist_ratio=vacuum_min_freelist_ratio,
        min_free_disk_bytes=vacuum_min_free_disk_bytes,
    )
    swept = sweep_audit_archives(secrets_dir, now=moment, max_age_days=archive_retention_days)
    return AuditRotationResult(old_count, archive_path, vacuumed, swept)


def _truncate_wal_if_wal(connection: sqlite3.Connection) -> None:
    """Non-blocking ``PASSIVE`` then ``busy_timeout=0`` ``TRUNCATE`` checkpoint in WAL mode.

    Saves and restores ``PRAGMA busy_timeout`` in ``finally`` so a concurrent
    reader pinning a snapshot never stalls rotation or alters connection
    timeout settings. Non-fatal on ``sqlite3.Error``.
    """
    try:
        mode_row = connection.execute("PRAGMA journal_mode").fetchone()
        if mode_row is None or str(mode_row[0]).lower() != "wal":
            return
        row = connection.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
        if row is None or row[0] != 0 or row[1] < 0 or row[1] != row[2]:
            return
        timeout_row = connection.execute("PRAGMA busy_timeout").fetchone()
        prev_timeout = int(timeout_row[0]) if timeout_row is not None else 0
        connection.execute("PRAGMA busy_timeout=0")
        try:
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        finally:
            connection.execute("PRAGMA busy_timeout=%d" % prev_timeout)
    except sqlite3.Error:
        logger.debug("secrets audit: wal_checkpoint(TRUNCATE) skipped/failed", exc_info=True)


def _maybe_vacuum_after_rotation(
    connection: sqlite3.Connection,
    secrets_dir: Path,
    *,
    min_freelist_bytes: int,
    min_freelist_ratio: float,
    min_free_disk_bytes: int,
) -> bool:
    try:
        pc_row = connection.execute("PRAGMA page_count").fetchone()
        fl_row = connection.execute("PRAGMA freelist_count").fetchone()
        ps_row = connection.execute("PRAGMA page_size").fetchone()
    except sqlite3.Error:
        return False
    if pc_row is None or fl_row is None or ps_row is None:
        return False
    page_count = int(pc_row[0])
    freelist_count = int(fl_row[0])
    page_size = int(ps_row[0])
    if page_count <= 0 or page_size <= 0:
        return False
    freelist_bytes = freelist_count * page_size
    if freelist_bytes <= min_freelist_bytes or (freelist_count / page_count) <= min_freelist_ratio:
        return False
    est_live_bytes = max(0, (page_count - freelist_count) * page_size)
    required_free = max(2 * est_live_bytes, min_free_disk_bytes)
    try:
        free_bytes = shutil.disk_usage(secrets_dir).free
    except OSError:
        return False
    if free_bytes < required_free:
        return False
    try:
        connection.execute("VACUUM")
    except sqlite3.Error:
        return False
    _truncate_wal_if_wal(connection)
    return True


def maybe_rotate_store_audit(
    base: Path | None = None,
    *,
    now: float | None = None,
    min_interval_s: float = AUDIT_ROTATE_INTERVAL_S,
) -> AuditRotationResult | None:
    """Rate-limited (24h), fail-soft checkpoint rotation for ``secrets/store.db``.

    Does not require the master key because ``audit`` and ``meta`` are plaintext
    tables. Skips silently when the store does not exist, was already checked
    within ``min_interval_s``, or is busy under broker contention.
    """
    from local_operator.secrets.keys import secrets_dir as resolve_secrets_dir
    from local_operator.secrets.keys import store_path as resolve_store_path

    directory = resolve_secrets_dir(base)
    db_file = resolve_store_path(base)
    if not db_file.exists():
        return None

    moment = time.time() if now is None else now
    stamp = directory / _ROTATE_STAMP_FILENAME
    try:
        st = os.lstat(stamp)
        if stat.S_ISREG(st.st_mode) and 0.0 <= moment - st.st_mtime < min_interval_s:
            return None
    except OSError:
        pass

    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(db_file, timeout=2.0, isolation_level=None)
        connection.execute("PRAGMA busy_timeout=2000")
        result = rotate_checkpoint(connection, directory, db_path=db_file, now=moment)
    except (sqlite3.Error, OSError):
        return None
    finally:
        if connection is not None:
            try:
                connection.close()
            except sqlite3.Error:
                pass

    try:
        fd = os.open(stamp, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        try:
            os.write(fd, f"{moment:.3f}\n".encode("ascii"))
        finally:
            os.close(fd)
        os.utime(stamp, (moment, moment))
    except OSError:
        pass
    return result
