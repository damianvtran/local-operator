"""Durable at-most-once receipts for desktop control requests.

The runtime already reserves natural prompt IDs across process replacement. Slash
controls do not have that property, so an HTTP retry must not re-run a side
effect merely because its response was lost. A pending receipt after a crash is
explicitly indeterminate; only replay-safe runtime admissions may resume it. No
secret input or raw request body is journalled here.
"""

from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import os
import sqlite3
import stat
import threading
import time
import uuid
import weakref
from collections.abc import Awaitable, Callable
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from local_operator.atomic_files import stat_is_link
from local_operator.server.utils.executors import get_executors, run_interactive
from local_operator.session.channel_spend import ChannelSpendRecord
from local_operator.session.store_failures import BUSY_ERRONAMES, SPACE_ERRNOS

#: How long a lock wait on this store's connections may last, in milliseconds.
#: Matches the attention store's house window rather than the driver's own
#: ``timeout=10`` above it, and for the same reason: the wait exists for an
#: OVERLAPPING request handler, not for a queue.
_RECEIPT_BUSY_TIMEOUT_MS = 10000

#: The WAL adoption's own retry budget and window -- see :func:`_adopt_wal`.
_WAL_ATTEMPTS = 6
_WAL_RETRY_BACKOFF_S = 0.05
_WAL_BUSY_TIMEOUT_MS = 250

#: Retention cap for completed rows in ``receipts`` (by ``rowid``, zero schema
#: migration). Pending rows (``result IS NULL``) are never pruned.
_MAX_COMPLETED_RECEIPTS = 2000
#: Opportunistically prune completed receipts and run a passive WAL checkpoint
#: once every N committed receipt writes.
_MAINTENANCE_WRITE_INTERVAL = 200


def _adopt_wal(db: sqlite3.Connection) -> None:
    """Convert the receipts store to WAL: bounded retry, short window, optional.

    Mirrors ``analytics/store.py::_set_wal`` and
    ``session/attention.py::_adopt_wal``. The journal-mode change is NOT covered
    by ``busy_timeout`` -- SQLite needs an exclusive lock for it and, against a
    RESERVED holder, fails the acquisition without invoking the busy handler --
    so the statement gets a SHORT WINDOW of its own plus a bounded retry, and
    the window is restored on every path.

    BOTH REFUSAL SHAPES ARE ACCEPTED: a raised ``sqlite3.Error`` and a
    non-"wal" answer both leave this store working exactly as it did, in
    whatever journal mode it has. Conversion is persistent per file, so a
    process that wins makes every later attempt a no-op.
    """
    db.execute(f"PRAGMA busy_timeout={_WAL_BUSY_TIMEOUT_MS}")
    try:
        for attempt in range(_WAL_ATTEMPTS):
            try:
                # The answer itself is not inspected: a non-"wal" reply is
                # SQLite declining (a filesystem that cannot host WAL), which
                # is accepted just as quietly as a raise.
                db.execute("PRAGMA journal_mode=WAL").fetchone()
            except sqlite3.Error as error:
                # The SHARED busy set, not a restated pair: the retry set and the
                # classify-as-busy set are one fact or they drift -- the exact
                # shape of the attention store's review-round-1 MINOR-1 (its
                # local copy held two of five names).
                name = str(getattr(error, "sqlite_errorname", ""))
                if name not in BUSY_ERRONAMES or attempt + 1 >= _WAL_ATTEMPTS:
                    return
                time.sleep(_WAL_RETRY_BACKOFF_S * (attempt + 1))
                continue
            return
    finally:
        db.execute(f"PRAGMA busy_timeout={_RECEIPT_BUSY_TIMEOUT_MS}")


def _current_uid() -> int | None:
    getuid = getattr(os, "getuid", None)
    if not callable(getuid):
        return None
    value: Any = getuid()
    return value if type(value) is int else None


def _check_owner(st: os.stat_result, path: Path) -> None:
    uid = _current_uid()
    if uid is not None and st.st_uid != uid:
        raise ReceiptStoreSafetyError(f"receipt path is not owned by current user: {path}")


def _cantopen_error(path: Path) -> sqlite3.OperationalError:
    """Return an ``OperationalError`` carrying ``SQLITE_CANTOPEN`` for unopenable paths.

    Preserves SQLite's exact ``SQLITE_CANTOPEN`` classification when a receipt
    path cannot be opened due to ordinary storage/OS failures (e.g. a directory
    at the DB path, ``EACCES``, ``EROFS``, ``EIO``) so the desktop error ladder
    classifies disk-full (HTTP 507) vs unavailable (HTTP 500) identically to
    direct ``sqlite3.connect``, while keeping ``ReceiptStoreSafetyError`` (HTTP
    409) strictly for security violations (symlinks, special non-regular files,
    foreign ownership).
    """
    error = sqlite3.OperationalError(f"unable to open database file: {path}")
    error.sqlite_errorcode = getattr(sqlite3, "SQLITE_CANTOPEN", 14)
    error.sqlite_errorname = "SQLITE_CANTOPEN"
    return error


def _classify_path_oserror(error: OSError, path: Path) -> Exception:
    """Map an ``OSError`` from receipt path inspection/open without masking storage errors."""
    if error.errno == errno.ELOOP:
        return ReceiptStoreSafetyError(f"receipt path is a symlink: {path}")
    if error.errno in SPACE_ERRNOS:
        return error
    return _cantopen_error(path)


def _close_sqlite_connection(conn: sqlite3.Connection) -> None:
    """Close ``conn`` quietly; used by both ``close()`` and refcount finalizers."""
    try:
        conn.close()
    except sqlite3.Error:
        pass


def _run_background_maintenance_ref(
    receipts_ref: Callable[[], DesktopReceipts | None],
    expected_generation: int,
) -> None:
    """Run scheduled receipt maintenance if the owning store is still alive."""
    receipts = receipts_ref()
    if receipts is None:
        return
    receipts._run_background_maintenance(expected_generation)


class ReceiptConflict(ValueError):
    pass


class ReceiptStoreError(sqlite3.DatabaseError):
    """Base class for a receipt store whose state cannot be trusted."""


class ReceiptStoreIdentityError(ReceiptStoreError):
    """The receipt store was absent, missing its schema, or replaced."""


class ReceiptStoreSafetyError(ReceiptStoreError):
    """A receipt path or sidecar was a symlink, non-regular, or foreign-owned."""


class Unclaimed(Exception):
    """An operation's outcome that must NOT be recorded against its key.

    THE ONE WAY TO SAY "this outcome is not FINAL for this request id". ``run``
    records whatever the operation returns, and a recorded outcome is REPLAYED.
    That is the right answer for a request that may already have left something
    behind (a created conversation, a snapshot written before the base moved),
    and the wrong one for an outcome whose own next step is the SAME id running
    again:

    * a refusal raised before any write — its sentence tells the caller to
      retry, so replaying it would refuse a retry that could have succeeded,
      forever, for that id (review round 2, Q4);
    * an intermediate ``pending-reconciliation`` answer — the remote row exists
      but local reconciliation has not landed, and a retry with the same id is
      the only action that can finish it; replaying the pending answer would
      make that action unreachable.

    The CALLER decides finality; the journal never infers it. Raised from inside
    the operation rather than acted on afterwards, so the withdrawal happens
    INSIDE this journal's critical section: the row never exists in its recorded
    state, and a same-id request waiting on the lock sees a free key rather than
    an outcome it has to distinguish as final or not.
    """

    def __init__(self, result: dict[str, Any]) -> None:
        super().__init__("unrecorded outcome")
        #: What the operation wants to return; the caller still renders it.
        self.result = result


class DesktopReceipts:
    def __init__(self, root: Path, *, executors: Any = None) -> None:
        self.path = root / "desktop-receipts.db"
        self.locks: dict[str, tuple[asyncio.Lock, int]] = {}
        self._executors = executors
        # Persistent WAL connection guarded by a process-local lock and the
        # file's ``(st_dev, st_ino)`` identity. Kept ``None`` until the first
        # write so read-only probes never create or mutate the store, and
        # closed explicitly on lifespan teardown to avoid SIGBUS if a test
        # deletes its ``tmp_path`` under an open WAL/SHM mapping.
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._conn_key: tuple[int, int] | None = None
        self._conn_finalizer: weakref.finalize[Any, Any] | None = None
        self._closed = False
        self._conn_generation = 0
        self._writes_since_maintenance = 0
        self._maintenance_scheduled = False
        self._initial_maintenance_done = False

    def _checked_identity(
        self,
        path: Path,
        *,
        create: bool = False,
        missing_ok: bool = True,
        ensure_mode: bool = False,
    ) -> tuple[int, int] | None:
        """Open one path with O_NOFOLLOW, verify regular/owner, return ``(dev, ino)``.

        SQLite opens paths itself without ``O_NOFOLLOW``, so callers pair this
        preflight with a post-open main-DB identity check. ``os.fchmod`` on the
        opened descriptor sets ``0o600`` race-free and POSIX-portably (Linux
        ``os.chmod(..., follow_symlinks=False)`` raises ``NotImplementedError``).
        """
        published: os.stat_result | None = None
        try:
            published = path.lstat()
        except FileNotFoundError:
            if not create:
                if missing_ok:
                    return None
                raise ReceiptStoreIdentityError(f"receipt path is absent: {path}") from None
        except OSError as error:
            classified = _classify_path_oserror(error, path)
            if classified is error:
                raise
            raise classified from error
        if published is not None:
            if stat_is_link(published):
                raise ReceiptStoreSafetyError(f"receipt path is a symlink: {path}")
            _check_owner(published, path)
            if stat.S_ISDIR(published.st_mode):
                raise _cantopen_error(path)
            if not stat.S_ISREG(published.st_mode):
                raise ReceiptStoreSafetyError(f"receipt path is not a regular file: {path}")

        flags = (os.O_RDWR if create else os.O_RDONLY) | getattr(os, "O_BINARY", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        if create:
            flags |= os.O_CREAT
        fd = -1
        try:
            fd = os.open(path, flags, 0o600)
            held = os.fstat(fd)
            _check_owner(held, path)
            if stat.S_ISDIR(held.st_mode):
                raise _cantopen_error(path)
            if not stat.S_ISREG(held.st_mode):
                raise ReceiptStoreSafetyError(f"receipt path is not a regular file: {path}")
            if ensure_mode:
                if hasattr(os, "fchmod"):
                    os.fchmod(fd, 0o600)
                else:
                    os.chmod(path, 0o600)
            current = path.lstat()
            if stat_is_link(current):
                raise ReceiptStoreSafetyError(f"receipt path is a symlink: {path}")
            _check_owner(current, path)
            if stat.S_ISDIR(current.st_mode):
                raise _cantopen_error(path)
            if not stat.S_ISREG(current.st_mode):
                raise ReceiptStoreSafetyError(f"receipt path is not a regular file: {path}")
            if (held.st_dev, held.st_ino) != (current.st_dev, current.st_ino):
                raise ReceiptStoreIdentityError(f"receipt path changed during open: {path}")
            if published is not None and (current.st_dev, current.st_ino) != (
                published.st_dev,
                published.st_ino,
            ):
                raise ReceiptStoreIdentityError(f"receipt path was replaced: {path}")
            return (held.st_dev, held.st_ino)
        except ReceiptStoreError:
            raise
        except FileNotFoundError as error:
            if missing_ok:
                return None
            raise ReceiptStoreIdentityError(f"receipt path is absent: {path}") from error
        except OSError as error:
            classified = _classify_path_oserror(error, path)
            if classified is error:
                raise
            raise classified from error
        finally:
            if fd >= 0:
                os.close(fd)

    def _stat_key(self) -> tuple[int, int] | None:
        return self._checked_identity(self.path, create=False, missing_ok=True)

    def _check_sidecar_lstat(self, path: Path) -> None:
        """Verify one WAL/SHM sidecar via ``lstat`` without ``open``/``fstat``/``close``.

        Preserves every sidecar safety invariant (non-symlink, owned by current
        user, regular file, directory classified as ``SQLITE_CANTOPEN``) without
        burning 3 extra fd syscalls per sidecar on hot reads.
        """
        try:
            info = path.lstat()
        except FileNotFoundError:
            return
        except OSError as error:
            classified = _classify_path_oserror(error, path)
            if classified is error:
                raise
            raise classified from error
        if stat_is_link(info):
            raise ReceiptStoreSafetyError(f"receipt path is a symlink: {path}")
        _check_owner(info, path)
        if stat.S_ISDIR(info.st_mode):
            raise _cantopen_error(path)
        if not stat.S_ISREG(info.st_mode):
            raise ReceiptStoreSafetyError(f"receipt path is not a regular file: {path}")

    def _check_sidecars_safety_locked(self, *, fast: bool = False) -> None:
        """Verify WAL/SHM sidecars are safe paths when present — never pin their inodes.

        SQLite legitimately unlinks and recreates ``-wal``/``-shm`` across
        checkpoints, clean restarts, and interleaved STT writes; pinning sidecar
        inodes would cause false-positive identity failures.
        """
        for path in (Path(f"{self.path}-wal"), Path(f"{self.path}-shm")):
            if fast:
                self._check_sidecar_lstat(path)
            else:
                self._checked_identity(path, create=False, missing_ok=True)

    def _check_parent_locked(self, *, create: bool, missing_ok: bool = False) -> bool:
        parent = self.path.parent
        try:
            info = parent.lstat()
        except FileNotFoundError:
            if create:
                parent.mkdir(parents=True, exist_ok=True)
                info = parent.lstat()
            elif missing_ok:
                return False
            else:
                raise ReceiptStoreIdentityError("receipt parent is absent") from None
        except OSError as error:
            classified = _classify_path_oserror(error, parent)
            if classified is error:
                raise
            raise classified from error
        if stat_is_link(info):
            raise ReceiptStoreSafetyError("receipt parent is a symlink")
        _check_owner(info, parent)
        if not stat.S_ISDIR(info.st_mode):
            raise ReceiptStoreSafetyError("receipt parent is not a real directory")
        return True

    def _require_receipts_table(self, db: sqlite3.Connection) -> None:
        with closing(
            db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='receipts'")
        ) as cur:
            if cur.fetchone() is None:
                raise ReceiptStoreIdentityError("receipts table is absent")

    def _verify_main_identity_locked(
        self, expected_key: tuple[int, int], *, fast_sidecars: bool = False
    ) -> None:
        if self._checked_identity(self.path, create=False, missing_ok=False) != expected_key:
            raise ReceiptStoreIdentityError("receipt database was replaced")
        self._check_sidecars_safety_locked(fast=fast_sidecars)

    def _close_locked(self) -> None:
        self._closed = True
        self._conn_generation += 1
        self._maintenance_scheduled = False
        finalizer = self._conn_finalizer
        self._conn_finalizer = None
        if finalizer is not None:
            finalizer.detach()
        conn = self._conn
        self._conn = None
        self._conn_key = None
        if conn is not None:
            _close_sqlite_connection(conn)

    def close(self) -> None:
        """Close the persistent SQLite connection if open. Safe to call repeatedly."""
        with self._lock:
            self._close_locked()

    def _ensure_conn_locked(
        self, expected_identity: tuple[int, int] | None = None
    ) -> sqlite3.Connection:
        """Return a live WAL connection for ``self.path`` (caller holds ``self._lock``).

        Validates ``(st_dev, st_ino)`` of the main DB file before reusing
        ``self._conn`` and checks path safety (non-symlink, regular, owned by
        current uid) on the parent dir, DB file, and WAL/SHM sidecars. A pinned
        caller (``expected_identity is not None``) never creates a missing store
        or adopts a replaced inode.
        """
        if self._conn is not None:
            try:
                current_key = self._stat_key()
                if current_key is not None and current_key == self._conn_key:
                    if expected_identity is not None and current_key != expected_identity:
                        self._close_locked()
                        raise ReceiptStoreIdentityError("receipt database identity changed")
                    self._check_sidecars_safety_locked(fast=True)
                    if expected_identity is not None:
                        self._require_receipts_table(self._conn)
                    return self._conn
            except ReceiptStoreError:
                self._close_locked()
                raise
            self._close_locked()
            if expected_identity is not None:
                raise ReceiptStoreIdentityError("receipt database was replaced")

        self._check_parent_locked(create=expected_identity is None)
        self._check_sidecars_safety_locked()
        conn_key = self._checked_identity(
            self.path,
            create=expected_identity is None,
            missing_ok=False,
            ensure_mode=expected_identity is None,
        )
        if conn_key is None or (expected_identity is not None and conn_key != expected_identity):
            raise ReceiptStoreIdentityError("pinned receipt database is absent or replaced")
        # ``check_same_thread=False`` because async callers dispatch sync DB
        # work onto worker-pool threads; ``self._lock`` serialises every use.
        db = sqlite3.connect(self.path, timeout=10, check_same_thread=False)
        has_table = False
        try:
            self._verify_main_identity_locked(conn_key)
            # THE BUSY POLICY, spelled where the connection is opened. This
            # store is served by ONE desktop host process, but overlapping
            # request handlers reach `_claim` concurrently, and the journal it
            # shipped with (rollback) makes every reader block every writer at
            # COMMIT -- the same mechanism as the 2026-09 attention incident,
            # one database over.
            db.execute(f"PRAGMA busy_timeout={_RECEIPT_BUSY_TIMEOUT_MS}")
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute("PRAGMA temp_store=MEMORY")
            if expected_identity is not None:
                self._require_receipts_table(db)
            else:
                _adopt_wal(db)
                with closing(
                    db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='receipts'")
                ) as cur:
                    has_table = cur.fetchone() is not None
                if not has_table:
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS receipts (id TEXT PRIMARY KEY, fingerprint "
                        "TEXT NOT NULL, result TEXT)"
                    )
                with closing(
                    db.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='stt_receipts'"
                    )
                ) as cur:
                    has_stt = cur.fetchone() is not None
                if has_stt:
                    db.execute(
                        "CREATE INDEX IF NOT EXISTS idx_stt_receipts_session_delivered "
                        "ON stt_receipts(session_id, delivered)"
                    )
            db.commit()
            self._verify_main_identity_locked(conn_key)
        except BaseException:
            db.close()
            raise
        self._conn = db
        self._conn_key = conn_key
        self._closed = False
        self._conn_generation += 1
        # Close the WAL connection deterministically when this instance is
        # dropped without an explicit `close()` (e.g. ASGI clients that skip
        # lifespan shutdown or one-shot callers). CPython's `sqlite3.Connection`
        # sits in a reference cycle with its own statement cache, so dropping
        # `DesktopReceipts` without a finalizer leaves 3 WAL descriptors open
        # until a generation-2 GC. Keep `atexit=False` so interpreter shutdown
        # never closes a handle without `self._lock` while daemon threads run.
        finalizer = weakref.finalize(self, _close_sqlite_connection, db)
        finalizer.atexit = False
        self._conn_finalizer = finalizer
        # Frequent ``lop serve`` reloads reset ``_writes_since_maintenance`` to
        # zero before 200 writes accumulate, letting completed receipts grow
        # unboundedly across restarts. Schedule one best-effort background prune
        # when opening a pre-existing receipts table (skipped on a brand-new
        # empty DB so fresh stores wake zero background work).
        if expected_identity is None and has_table and not self._initial_maintenance_done:
            self._initial_maintenance_done = True
            self._schedule_maintenance_locked()
        return db

    def initialize(self) -> tuple[int, int]:
        """Initialize a brand-new binding's store and return its pinned identity."""

        with self._lock:
            self._ensure_conn_locked()
            if self._conn_key is None:
                raise ReceiptStoreIdentityError("receipt store did not initialize")
            return self._conn_key

    def issue_stt(
        self, record: ChannelSpendRecord, session_id: str | None = None
    ) -> tuple[ChannelSpendRecord, str | None]:
        """Register one composer event, returning a claim only while unbound.

        The same usage ID can arrive from both a draft and an existing chat.
        Keep the first charge (never audio, words or a client price), and let
        the first local destination win regardless of which path found it.
        """
        from local_operator.server.utils.voice_spend import composer_session_dir

        if record.channel != "stt" or record.session_id:
            return record, None
        # Check again after the provider call: the destination can disappear
        # during transcription. In that case the take stays transferable.
        directory = composer_session_dir(self.path.parent, session_id) if session_id else None
        with self._lock:
            db = self._ensure_conn_locked()
            with db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS stt_receipts (id TEXT PRIMARY KEY, "
                    "record_id TEXT UNIQUE NOT NULL, details TEXT NOT NULL, session_id TEXT, "
                    "delivered INTEGER NOT NULL DEFAULT 0)"
                )
                db.execute(
                    "CREATE INDEX IF NOT EXISTS idx_stt_receipts_session_delivered "
                    "ON stt_receipts(session_id, delivered)"
                )
                db.execute(
                    "INSERT OR IGNORE INTO stt_receipts(id, record_id, details) VALUES (?, ?, ?)",
                    (uuid.uuid4().hex, record.record_id, json.dumps(record.to_details())),
                )
                (key,) = db.execute(
                    "SELECT id FROM stt_receipts WHERE record_id = ?", (record.record_id,)
                ).fetchone()
                stored, delivered = self._stt_owner(db, key, directory)
        if stored is None:
            return record, None
        if not stored.session_id:
            return stored, key
        if directory and stored.session_id == directory.name and not delivered:
            self._deliver_stt(directory, [(key, stored)])
        return stored, None

    @staticmethod
    def _stt_owner(
        db: sqlite3.Connection, key: str, destination: Path | None
    ) -> tuple[ChannelSpendRecord | None, bool]:
        """Decide inside the caller's write transaction; never move a binding."""
        if destination is not None:
            db.execute(
                "UPDATE stt_receipts SET session_id = ? WHERE id = ? AND session_id IS NULL",
                (destination.name, key),
            )
        row = db.execute(
            "SELECT details, session_id, delivered FROM stt_receipts WHERE id = ?", (key,)
        ).fetchone()
        if row is None:
            return None, False
        details, owner, delivered = row
        record = ChannelSpendRecord.from_details(json.loads(details))
        if record is not None and owner:
            # The immutable stored event is rev 0. Both delivery paths and
            # every replay reconstruct the same higher analytics revision.
            record = replace(record, session_id=owner, rev=record.rev + 1)
        return record, bool(delivered)

    def claim_stt(self, session_id: str, receipt_ids: list[str], *, replay: bool = False) -> None:
        """Bind on local admission only. Commit the one-owner decision FIRST.

        A retry after a crash between the binding and handoff may redeliver to
        that owner (record_id + rev dedup), never to another conversation.
        """
        from local_operator.server.utils.voice_spend import composer_session_dir

        directory = composer_session_dir(self.path.parent, session_id)
        if directory is None:
            return
        with self._lock:
            db = self._ensure_conn_locked()
            if not db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='stt_receipts'"
            ).fetchone():
                return  # An expired/missing store cannot manufacture a charge.
            with db:
                db.execute("BEGIN IMMEDIATE")
                rows = []
                for key in dict.fromkeys(receipt_ids):
                    # Cached success is authority to retry the handoff only,
                    # never to acquire an unbound receipt on a later request.
                    record, delivered = self._stt_owner(db, key, None if replay else directory)
                    if record and record.session_id == session_id and not delivered:
                        rows.append((key, record))
        self._deliver_stt(directory, rows)

    def _deliver_stt(self, directory: Path, rows: list[tuple[str, ChannelSpendRecord]]) -> None:
        from local_operator.server.utils.voice_spend import handoff_stt

        delivered = [(key,) for key, record in rows if handoff_stt(directory, record)]
        if delivered:
            with self._lock:
                db = self._ensure_conn_locked()
                with db:
                    db.executemany("UPDATE stt_receipts SET delivered = 1 WHERE id = ?", delivered)

    def _claim(
        self,
        key: str,
        fingerprint: str,
        retry_safe: bool,
        equivalent: tuple[str, ...],
        expected_identity: tuple[int, int] | None = None,
    ) -> tuple[str, dict[str, Any] | None]:
        with self._lock:
            db = self._ensure_conn_locked(expected_identity)
            if self._conn_key is None:
                raise ReceiptStoreIdentityError("receipt connection has no identity")
            # ``_ensure_conn_locked`` just verified ``self.path``'s (dev, ino)
            # identity (via O_NOFOLLOW + fstat + lstat) and WAL/SHM sidecar
            # safety under this same ``self._lock`` acquisition; do not repeat
            # those syscalls back-to-back on every ``POST /messages`` claim.
            try:
                db.execute("BEGIN IMMEDIATE")
                with closing(
                    db.execute("SELECT fingerprint, result FROM receipts WHERE id = ?", (key,))
                ) as cur:
                    row = cur.fetchone()
                if row is not None:
                    if row[0] != fingerprint and row[0] not in equivalent:
                        raise ReceiptConflict("Request ID was already used with different input")
                    if row[1] is not None:
                        result = json.loads(row[1])
                        db.commit()
                        return row[0], result
                    if not retry_safe:
                        raise ReceiptConflict(
                            "Request outcome is indeterminate. Reconcile session state "
                            "before issuing a new request"
                        )
                    db.commit()
                    return row[0], None
                db.execute("INSERT INTO receipts VALUES (?, ?, NULL)", (key, fingerprint))
                db.commit()
            except BaseException:
                try:
                    db.rollback()
                except sqlite3.Error:
                    pass
                raise
        return fingerprint, None

    @staticmethod
    def fingerprint(body: dict[str, Any]) -> str:
        """The digest ``run`` compares a same-key retry's body by."""
        return hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def _read(
        self,
        sql: str,
        parameters: tuple[Any, ...],
        *,
        expected_identity: tuple[int, int] | None = None,
        strict: bool = False,
        missing_table_ok: bool = False,
    ) -> tuple[Any, ...] | None:
        """Read without creating a store, refusing links and identity changes."""

        def operational(error: sqlite3.OperationalError) -> None:
            if missing_table_ok and "no such table" in str(error).lower():
                return
            if expected_identity is not None:
                raise ReceiptStoreIdentityError("receipt claim outcome is unavailable") from error
            if strict:
                raise error
            return None

        with self._lock:
            if not self._check_parent_locked(create=False, missing_ok=expected_identity is None):
                return None
            if self._conn is not None:
                current_key = self._stat_key()
                if current_key is None:
                    self._close_locked()
                    if expected_identity is not None:
                        raise ReceiptStoreIdentityError("receipt database is absent")
                    return None
                if current_key == self._conn_key:
                    if expected_identity is not None and current_key != expected_identity:
                        self._close_locked()
                        raise ReceiptStoreIdentityError("receipt database identity changed")
                    try:
                        self._check_sidecars_safety_locked(fast=True)
                        with closing(self._conn.execute(sql, parameters)) as cur:
                            return cur.fetchone()
                    except sqlite3.OperationalError as error:
                        operational(error)
                        return None
                    except ReceiptStoreError:
                        self._close_locked()
                        raise
                self._close_locked()
                if expected_identity is not None:
                    raise ReceiptStoreIdentityError("receipt database was replaced")

            try:
                key = self._checked_identity(
                    self.path, create=False, missing_ok=expected_identity is None
                )
            except sqlite3.OperationalError as error:
                operational(error)
                return None
            if key is None:
                return None
            if expected_identity is not None and key != expected_identity:
                raise ReceiptStoreIdentityError("receipt database identity changed")
            try:
                self._check_sidecars_safety_locked(fast=True)
            except sqlite3.OperationalError as error:
                operational(error)
                return None
            try:
                with closing(
                    sqlite3.connect(
                        self.path.absolute().as_uri() + "?mode=ro", uri=True, timeout=10
                    )
                ) as db:
                    self._verify_main_identity_locked(key, fast_sidecars=True)
                    with closing(db.execute(sql, parameters)) as cur:
                        return cur.fetchone()
            except sqlite3.OperationalError as error:
                operational(error)
                return None
            except ReceiptStoreError:
                raise

    def recorded_fingerprint(
        self, key: str, *, expected_identity: tuple[int, int] | None = None
    ) -> str | None:
        """The fingerprint ``key`` was claimed with, or ``None``; a read, never a claim.

        For a caller that chooses part of the body itself (the voice route picks
        ``mode``), so it can rebuild the SAME body for a retry instead of the one
        the current state would pick. It goes through :meth:`_read`, so the
        database file is not created by asking and a store that cannot be read
        (no table, a held lock) answers ``None`` rather than raising into the
        request.
        """
        row = self._read(
            "SELECT fingerprint FROM receipts WHERE id = ?",
            (key,),
            expected_identity=expected_identity,
        )
        return None if row is None else str(row[0])

    def recorded(self, key: str, *, expected_identity: tuple[int, int] | None = None) -> bool:
        """Has ``key`` already been claimed, WITHOUT claiming it or writing.

        WHY THE PROBE EXISTS AT ALL, and why it must stay a read rather than
        becoming a pre-emptive claim: the two answers it has to satisfy cannot be
        served by one write. A RECORDED key has to be REPLAYED, not re-executed —
        the create operation behind it migrates, leases and starts things, so
        running it a second time is precisely the duplicated side effect the
        at-most-once contract exists to prevent. A FRESH key has to be claimed by
        the request that OWNS it rather than by a mere reading — a claim is a
        durable row, and a row left behind here would make the request's own first
        attempt an "indeterminate" conflict with itself. Answering both at once is
        what makes this a read that neither claims nor executes; a caller that
        "simplifies" it into ``run`` gets one of those two wrong every time.

        WHY a separate read, concretely: the create route's pre-flight admissions
        have to be skipped for a request whose first attempt already succeeded, or
        a retry would be REFUSED (a directory that has since vanished, a model that
        has since been retired) instead of answered from its receipt — turning a
        success into a failure for the client the at-most-once contract exists for
        (review round 2, R7).

        It reads through :meth:`_read`, so an absent store, a store with no receipts
        table yet, and a write lock held elsewhere all answer "nothing recorded" —
        and a write before a refusal is exactly what must not happen.
        """
        return (
            self._read(
                "SELECT 1 FROM receipts WHERE id = ?",
                (key,),
                expected_identity=expected_identity,
            )
            is not None
        )

    def claim_state(
        self, key: str, *, expected_identity: tuple[int, int] | None = None
    ) -> Literal["missing", "pending", "finished"]:
        """Read one claim strictly, without creating or changing the store.

        Unlike ``recorded``/``_read``, an unreadable database or malformed
        result raises instead of looking like an absent claim.  The dedicated
        Computer ensure path needs that distinction before it may clear an
        empty record or retry a create; an indeterminate read must fail closed.
        """

        def state(row: tuple[Any, ...] | None) -> Literal["missing", "pending", "finished"]:
            if row is None:
                return "missing"
            if row[0] is None:
                return "pending"
            try:
                payload = json.loads(row[0])
            except (TypeError, ValueError):
                raise sqlite3.DatabaseError("malformed receipt result") from None
            if not isinstance(payload, dict):
                raise sqlite3.DatabaseError("malformed receipt result")
            return "finished"

        row = self._read(
            "SELECT result FROM receipts WHERE id = ?",
            (key,),
            expected_identity=expected_identity,
            strict=True,
            missing_table_ok=expected_identity is None,
        )
        return state(row)

    @staticmethod
    def _prune_completed_locked(db: sqlite3.Connection, *, max_completed: int | None = None) -> int:
        """Delete completed ``receipts`` older than the newest ``max_completed`` by ``rowid``.

        Pending rows (``result IS NULL``) are never deleted. Zero schema migration.
        """
        keep = max(0, int(_MAX_COMPLETED_RECEIPTS if max_completed is None else max_completed))
        if keep == 0:
            cursor = db.execute("DELETE FROM receipts WHERE result IS NOT NULL")
            return int(cursor.rowcount or 0)
        cutoff = db.execute(
            "SELECT rowid FROM receipts WHERE result IS NOT NULL "
            "ORDER BY rowid DESC LIMIT 1 OFFSET ?",
            (keep - 1,),
        ).fetchone()
        if cutoff is None:
            return 0
        cursor = db.execute(
            "DELETE FROM receipts WHERE result IS NOT NULL AND rowid < ?",
            (int(cutoff[0]),),
        )
        return int(cursor.rowcount or 0)

    def prune_completed(self, *, max_completed: int | None = None) -> int:
        """Prune completed ``receipts`` beyond ``max_completed`` and passively checkpoint WAL."""
        with self._lock:
            if not self.path.exists():
                return 0
            db = self._ensure_conn_locked()
            try:
                deleted = self._prune_completed_locked(db, max_completed=max_completed)
                if db.in_transaction:
                    db.commit()
                if deleted > 0:
                    try:
                        db.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchall()
                    except sqlite3.Error:
                        pass
                return deleted
            except BaseException:
                try:
                    if db.in_transaction:
                        db.rollback()
                except sqlite3.Error:
                    pass
                raise

    def _maybe_maintain_locked(self, db: sqlite3.Connection) -> None:
        """Best-effort periodic prune + passive WAL checkpoint after committed writes."""
        try:
            self._prune_completed_locked(db)
            if db.in_transaction:
                db.commit()
            db.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchall()
        except sqlite3.Error:
            try:
                if db.in_transaction:
                    db.rollback()
            except sqlite3.Error:
                pass

    def _schedule_maintenance_locked(self) -> None:
        """Queue at most one best-effort off-hot-path prune + passive WAL checkpoint.

        Caller holds ``self._lock``. Dispatches via a weak reference to ``self``
        so queued maintenance never keeps an unclosed ``DesktopReceipts`` alive
        past refcount drop, and pins ``self._conn_generation`` so a stale task
        never touches a closed or reopened store.
        """
        if self._closed or self._conn is None or self._maintenance_scheduled:
            return
        expected_generation = self._conn_generation
        self._maintenance_scheduled = True
        self_ref = weakref.ref(self)
        executors = get_executors(self._executors)
        if executors is not None:
            if executors.closed:
                self._maintenance_scheduled = False
                return
            try:
                executors.background.submit(
                    _run_background_maintenance_ref,
                    self_ref,
                    expected_generation,
                )
                return
            except RuntimeError:
                self._maintenance_scheduled = False
                return
        thread = threading.Thread(
            target=_run_background_maintenance_ref,
            args=(self_ref, expected_generation),
            name="lop-receipt-maint",
            daemon=True,
        )
        try:
            thread.start()
        except RuntimeError:
            self._maintenance_scheduled = False

    def _run_background_maintenance(self, expected_generation: int) -> None:
        """Run queued prune + passive WAL checkpoint without ever reopening a closed store."""
        with self._lock:
            if self._closed or self._conn is None or self._conn_generation != expected_generation:
                return
            self._maintenance_scheduled = False
            db = self._conn
            try:
                current_key = self._stat_key()
                if current_key is None or current_key != self._conn_key:
                    self._close_locked()
                    return
                self._check_sidecars_safety_locked(fast=True)
            except ReceiptStoreError:
                self._close_locked()
                return
            except (sqlite3.Error, OSError):
                return
            self._maybe_maintain_locked(db)

    def _write_locked(
        self,
        sql: str,
        parameters: tuple[Any, ...],
        *,
        expected_identity: tuple[int, int] | None = None,
    ) -> None:
        """Execute one guarded write and commit on the same verified inode."""

        with self._lock:
            db = self._ensure_conn_locked(expected_identity)
            if self._conn_key is None:
                raise ReceiptStoreIdentityError("receipt connection has no identity")
            # ``_ensure_conn_locked`` just verified ``self.path``'s (dev, ino)
            # identity and WAL/SHM sidecar safety under this same ``self._lock``
            # acquisition; avoid repeating those syscalls on every write.
            try:
                db.execute(sql, parameters)
                db.commit()
            except BaseException:
                try:
                    db.rollback()
                except sqlite3.Error:
                    pass
                raise
            self._writes_since_maintenance += 1
            if self._writes_since_maintenance >= _MAINTENANCE_WRITE_INTERVAL:
                self._writes_since_maintenance = 0
                self._schedule_maintenance_locked()

    def _release(self, key: str, *, expected_identity: tuple[int, int] | None = None) -> None:
        """Delete an UNFINISHED claim on ``key``, so the same id may run again.

        THE ``result IS NULL`` GUARD IS THE SAFETY, not a tidy-up: a recorded
        result — a success, or a refusal the route chose to keep — is never
        deleted, so nothing here can make a completed request repeatable. Called
        only from :meth:`run`, on :class:`Unclaimed`, which is the moment the row
        is exactly that: an unfinished claim.
        """
        self._write_locked(
            "DELETE FROM receipts WHERE id = ? AND result IS NULL",
            (key,),
            expected_identity=expected_identity,
        )

    def _finish(
        self,
        key: str,
        result: dict[str, Any],
        *,
        expected_identity: tuple[int, int] | None = None,
    ) -> None:
        self._write_locked(
            "UPDATE receipts SET result = ? WHERE id = ?",
            (json.dumps(result), key),
            expected_identity=expected_identity,
        )

    def _replace(
        self,
        key: str,
        result: dict[str, Any],
        *,
        expected_identity: tuple[int, int] | None = None,
    ) -> None:
        """Supersede a RECORDED outcome for ``key`` with a later one.

        THE INVARIANT, stated where the write happens: at-most-once exists to
        stop a lost response from duplicating a LIVE side effect. When a recorded
        outcome names something that is provably gone by the time the retry
        arrives — the draft id a mint journalled, dropped from the registry on
        expiry or materialised into a conversation since deleted — replaying it
        hands the caller a name this daemon cannot serve, and re-running the
        operation is NOT a second effect: the first one has nothing left to
        duplicate. The CALLER proves that before asking for this, through
        ``run``'s ``replay_guard``; the journal never infers it.

        ``result IS NOT NULL`` keeps this to FINAL outcomes. A pending claim is
        :meth:`_release`'s business, and rewriting one here would be
        indistinguishable from recording an attempt that never completed.

        ACROSS PROCESSES the claim's transaction serialises only the READ: two
        daemons sharing one store can both see the same dead row and both mint.
        Accepted rather than fixed, because the at-most-once guarantee this
        journal exists for — a LIVE side effect run twice — is untouched (both
        re-ran an operation with nothing left to duplicate), and a draft mint
        starts nothing: the loser's id is one registry entry that ages out.
        """
        self._write_locked(
            "UPDATE receipts SET result = ? WHERE id = ? AND result IS NOT NULL",
            (json.dumps(result), key),
            expected_identity=expected_identity,
        )

    async def run(
        self,
        key: str,
        body: dict[str, Any],
        operation: Callable[[], Awaitable[dict[str, Any]]],
        *,
        retry_safe: bool = False,
        replay_guard: Callable[[dict[str, Any]], bool] | None = None,
        expected_identity: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        """Run ``operation`` once per ``key``, replaying its recorded outcome.

        ``replay_guard`` makes the replay CONDITIONAL: it is asked, inside the
        per-key lock and only for a recorded outcome, whether that outcome may
        still be served. A recorded success can name a resource that has since
        ceased to exist (a mint's draft id — see :meth:`_replace`), and replaying
        it is the defect rather than the protection. Answering ``False`` runs
        the operation again and supersedes the row, under the SAME lock and
        fingerprint check, so a same-id retry still coalesces and a different
        body still raises :class:`ReceiptConflict`.
        """
        return await self._run(
            key,
            self.fingerprint(body),
            lambda _: operation(),
            retry_safe=retry_safe,
            replay_guard=replay_guard,
            expected_identity=expected_identity,
        )

    @classmethod
    def prompt_fingerprints(cls, body: dict[str, Any]) -> tuple[str, str, str]:
        """Return the absent, false and true digests for the same prompt.

        Voice mode recovery must use the same aliases as the eventual claim:
        only presentation support may differ; mode and words stay fingerprinted.
        """
        base = {field: value for field, value in body.items() if field != "inline_ui"}
        return (
            cls.fingerprint(base),
            cls.fingerprint({**base, "inline_ui": False}),
            cls.fingerprint({**base, "inline_ui": True}),
        )

    async def run_prompt(
        self,
        key: str,
        body: dict[str, Any],
        operation: Callable[[bool], Awaitable[dict[str, Any]]],
    ) -> dict[str, Any]:
        """Retry the same send even if the viewer's rendering support changed.

        Accept both historical digests and the pre-feature digest, but keep the
        original claim. Even if the first attempt left an unfinished receipt
        (including a timeout followed by a spool), the retry cannot upgrade or
        downgrade the original send's negotiated authoring flag. Storing a
        matching digest rather than rewriting it also keeps older receipt rows
        readable without a schema migration.
        """
        legacy, false, true = self.prompt_fingerprints(body)
        return await self._run(
            key,
            true if body.get("inline_ui") is True else legacy,
            lambda claimed: operation(claimed == true),
            equivalent=(legacy, false, true),
            retry_safe=True,
        )

    async def _run(
        self,
        key: str,
        fingerprint: str,
        operation: Callable[[str], Awaitable[dict[str, Any]]],
        *,
        equivalent: tuple[str, ...] = (),
        retry_safe: bool = False,
        replay_guard: Callable[[dict[str, Any]], bool] | None = None,
        expected_identity: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        # Coalesce retries of THIS request, not unrelated sessions: a runtime
        # compaction can wait on a provider, and must not block another session's
        # prompt admission. Cross-process races still use the SQLite transaction.
        lock, users = self.locks.get(key, (asyncio.Lock(), 0))
        self.locks[key] = (lock, users + 1)
        try:
            async with lock:
                claimed, cached = await run_interactive(
                    self._executors,
                    self._claim,
                    key,
                    fingerprint,
                    retry_safe,
                    equivalent,
                    expected_identity,
                )
                superseding = False
                if cached is not None:
                    # The guard runs HERE, under the per-key lock, so two
                    # requests for this id in THIS process cannot both decide to
                    # re-run: the second waits, then judges the row the first
                    # wrote. (Across processes the claim serialises the read
                    # only — see ``_replace``.)
                    if replay_guard is None or replay_guard(cached):
                        return {**cached, "replayed": True}
                    superseding = True
                try:
                    result = await operation(claimed)
                except Unclaimed as unclaimed:
                    # The operation refused this request in a way that leaves
                    # nothing behind, so its id must stay usable: withdraw the
                    # claim and hand the refusal back for rendering. See
                    # :class:`Unclaimed` for why this is not an ``_finish``.
                    if expected_identity is None:
                        await run_interactive(self._executors, self._release, key)
                    else:
                        await run_interactive(
                            self._executors,
                            self._release,
                            key,
                            expected_identity=expected_identity,
                        )
                    return unclaimed.result
                if superseding:
                    if expected_identity is None:
                        await run_interactive(self._executors, self._replace, key, result)
                    else:
                        await run_interactive(
                            self._executors,
                            self._replace,
                            key,
                            result,
                            expected_identity=expected_identity,
                        )
                else:
                    if expected_identity is None:
                        await run_interactive(self._executors, self._finish, key, result)
                    else:
                        await run_interactive(
                            self._executors,
                            self._finish,
                            key,
                            result,
                            expected_identity=expected_identity,
                        )
                return result
        finally:
            # Include waiters in the count so removing an entry can never admit
            # a second lock for a request whose previous operation is still live.
            remaining = self.locks[key][1] - 1
            if remaining:
                self.locks[key] = (lock, remaining)
            else:
                self.locks.pop(key)
