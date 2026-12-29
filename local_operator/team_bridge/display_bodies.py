"""Display-only retention of ADMITTED Team Bridge message bodies.

WHY THIS EXISTS. An inbound bridge card in the journal is metadata only (see
``connector.conversation.build_conversation_card``), and the screened body
reaches the agent exactly once, in a hash-bound ephemeral frame
(``pending_turn``/``request_body``). That kept the model boundary airtight but
left the operator looking at "Message body unavailable" for every message the
agent had in fact read, with no way to review it later. This store keeps the
body the agent was actually given so a surface can render it inline.

WHY A SEPARATE DATABASE. ``state.sqlite3`` carries a contentless invariant that
reviews and docstrings lean on (reservations, holds and receipts hold ids,
digests and closed codes only). Putting third-party text in the same file would
quietly end that guarantee for every table beside it. A separate
``display_bodies.sqlite3`` (0600) keeps the state store body-free, and keeps
this content out of transcripts, forks, exports, transfers, search and
compaction — none of which read this file.

WHO MAY WRITE (closed set, all hash-verified):

* ``source='turn'`` — :meth:`PendingTurn.settle` on a ``completed`` outcome
  only, from the ``FetchedBody`` whose sha256 matched the screened reservation.
  A turn that drifted, aborted or failed writes nothing.
* ``source='hub'`` — the card-body resolver's backfill, only when the hub's
  admitted-only history read returned a body whose digest equals the row's
  ``body_hash``.
* ``source='admit'`` — the screening pipeline once an inbound message is
  admitted, seeding the local screening context ring (never downgrading a live
  ``source='turn'`` row and never read by ``card_projection``).
* ``source='outbound'`` — our own agent's confirmed sent messages (hash-verified
  against ``body_sha256``), enabling bidirectional continuity checks in
  :meth:`DisplayBodyStore.load_screening_context`.

WHAT IT IS NEVER. A model input on its own: the chat history excerpt gate in
``card_projection`` reads ``source='turn'`` rows ONLY (live owner + consent),
and the screening context ring (:meth:`DisplayBodyStore.load_screening_context`)
reads bounded, sender-class-filtered admitted history strictly before the
incoming sequence number. Never logged. Never an admission proof: replaying a
row from here does not count as the agent receiving it.

BOUNDS (stated, not tuned): a body over the frame's ``MAX_BODY_BYTES`` (16 KiB,
the most a turn could ever have been given) is refused; rows older than 90 days
are dropped; total body bytes over 64 MiB evict oldest-first. The bounds are
storage hygiene for a cache that the hub can refill, not correctness limits.

REVOCATION. Every row is keyed by the owner namespace (``store._owner_key``),
and a read answers only for the live owner. Purges are EAGER, at the event that
ends the standing (review R3 / QA Q1), not only when a card is next viewed:

* Radient sign-out — ``AuthStore.org_hub_signed_out``, the hook every logout
  host and the desktop's account removal share;
* bridge opt-out — the one-click Turn off (``client._apply_local_opt_out``) and
  every explicit ``team_bridge.enabled`` write, which all reach
  ``connector.install.sync_connector_service`` (:func:`purge_if_bridge_off`);
* consent withdrawn or the bridge off as observed by the excerpt gate
  (``Session._bridge_history_transform``) at the next model request;
* another namespace's enrollment commit (account switch, ``keep_owner_key``).

The resolver still purges when it observes the same states (defence in depth).
The hub backfill can restore what the viewer is still authorised to see.
"""

from __future__ import annotations

import hashlib
import logging
import os
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "DisplayBodyStore",
    "MAX_TOTAL_BYTES",
    "TTL_SECONDS",
    "display_db_path",
]

#: Rows older than this are dropped on the next write (90 days).
TTL_SECONDS = 90 * 24 * 60 * 60
#: Total stored body bytes before oldest-first eviction (64 MiB).
MAX_TOTAL_BYTES = 64 * 1024 * 1024
_SOURCES = frozenset({"turn", "hub", "admit", "outbound"})
_SENDER_KINDS = frozenset({"human", "agent", "integration", "unknown"})
_ADMISSIBLE_CONTEXT_KINDS = frozenset({"human", "agent"})
_FILE_MODE = 0o600
_BUSY_TIMEOUT_S = 5.0
_BUSY_TIMEOUT_MS = 5000

_VERIFIED_INODES_LOCK = threading.Lock()
_VERIFIED_INODES_MAXSIZE = 32
_VERIFIED_INODES: OrderedDict[tuple[str, int, int], int] = OrderedDict()


def _verified_inode_get(key: tuple[str, int, int]) -> int | None:
    with _VERIFIED_INODES_LOCK:
        version = _VERIFIED_INODES.get(key)
        if version is not None:
            _VERIFIED_INODES.move_to_end(key)
        return version


def _verified_inode_set(key: tuple[str, int, int], schema_version: int) -> None:
    if schema_version <= 0:
        return
    with _VERIFIED_INODES_LOCK:
        _VERIFIED_INODES[key] = schema_version
        _VERIFIED_INODES.move_to_end(key)
        while len(_VERIFIED_INODES) > _VERIFIED_INODES_MAXSIZE:
            _VERIFIED_INODES.popitem(last=False)


def _verified_inode_discard(key: tuple[str, int, int]) -> None:
    with _VERIFIED_INODES_LOCK:
        _VERIFIED_INODES.pop(key, None)


_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS display_bodies ("
    "owner_key TEXT NOT NULL, message_id TEXT NOT NULL, "
    "conversation_id TEXT NOT NULL, body TEXT NOT NULL, body_sha256 TEXT NOT NULL, "
    "sender_kind TEXT NOT NULL, admitted_at REAL NOT NULL, source TEXT NOT NULL, "
    "thread_root_id TEXT, conversation_seq INTEGER, sender_account_id TEXT, "
    "PRIMARY KEY (owner_key, message_id))"
)
_ADDED_COLUMNS = (
    ("thread_root_id", "TEXT"),
    ("conversation_seq", "INTEGER"),
    ("sender_account_id", "TEXT"),
)
_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_display_bodies_thread "
    "ON display_bodies (owner_key, conversation_id, thread_root_id, conversation_seq DESC)",
    "CREATE INDEX IF NOT EXISTS idx_display_bodies_conv_seq "
    "ON display_bodies (owner_key, conversation_id, conversation_seq DESC)",
)
#: The per-owner key ``card_projection.ExcerptMemo`` HMACs its body digests
#: with. It lives HERE, beside the bodies. ``purge`` destroys it with the rows
#: (bridge off, consent revoke, sign-out, account switch), and it expires on
#: its own 90-day TTL measured from its creation. It SURVIVES ``delete`` of a
#: single hub-deleted row, the 64 MiB eviction and a row's TTL, so a keyed
#: digest of a gone body can remain in a session's memo file until that
#: session next resumes, when the entry drops. Acceptable because confirming a
#: guess needs the key, which sits in the owner-only local database, and the
#: memo file is device-local and never synced (review R1-1, R2-1 on PR #4629).
_MEMO_KEY_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS excerpt_memo_keys ("
    "owner_key TEXT PRIMARY KEY, key BLOB NOT NULL, created_at REAL NOT NULL)"
)
_MEMO_KEY_BYTES = 32


def display_db_path(config_dir: Path) -> Path:
    """``<config_dir>/team_bridge/display_bodies.sqlite3`` — beside, never inside, state."""

    return Path(config_dir) / "team_bridge" / "display_bodies.sqlite3"


def purge_if_bridge_off(config_dir: Path) -> int:
    """Purge every row when ``team_bridge.enabled`` reads a DEFINITE off. Never raises.

    Only a readable config that says off counts: a torn or missing read is not
    an opt-out, and dropping the cache on one would make a transient read error
    cost the operator every retained body (the hub can refill, but only for
    messages it still serves).
    """

    try:
        from local_operator.config import read_config_values

        from .settings import TeamBridgeSettings

        values = read_config_values(Path(config_dir))
        if values is None or TeamBridgeSettings.from_values(values).enabled:
            return 0
        return DisplayBodyStore(Path(config_dir)).purge()
    except Exception:  # noqa: BLE001 — every caller already did its real work
        logger.debug("bridge display: opt-out purge skipped", exc_info=False)
        return 0


#: Serialises reads of the process-shared ``AuthStore`` connection from this
#: module. The TUI resolves every card as it mounts, each on a worker thread,
#: and concurrent reads through the one shared connection interleaved: measured
#: in the round-2 rig as a random card answering "signed out" (a row read back
#: as ``None`` / a ``TypeError`` from a half-read row) while the operator was
#: signed in.
_AUTH_READ_LOCK = threading.Lock()


def radient_sign_in_state(config_dir: Path, credential_id: Any) -> bool | None:
    """Is the owner's own Radient OAuth row on this machine? ``None`` = unreadable.

    Local read only: no network and no token refresh. ``False`` is a definite
    answer (no row, a foreign or disabled row); ``None`` means the store could
    not be read, which a caller must not report as "signed out".
    """

    try:
        wanted = int(credential_id)
    except (TypeError, ValueError):
        return False
    try:
        from local_operator.providers.auth_store import shared_auth_store

        root = Path(config_dir)
        with _AUTH_READ_LOCK:
            row = shared_auth_store(db_path=root / "auth.db", config_dir=root).get_credential(
                wanted
            )
    except Exception:  # noqa: BLE001 — unreadable is not "signed out"
        return None
    return (
        row is not None
        and row.provider == "radient"
        and row.credential_type == "oauth"
        and not getattr(row, "disabled_cause", None)
    )


def radient_signed_in(config_dir: Path, credential_id: Any) -> bool:
    """The excerpt gate's sign-in check (QA Q1); unreadable fails closed.

    ``authority_fence`` proves the enrollment, consent and designation, but
    those rows outlive a ``lop logout radient`` — so without this a signed-out
    machine kept feeding excerpts to the model. ``False`` only withholds
    excerpts (the ids-only marker).
    """

    return radient_sign_in_state(config_dir, credential_id) is True


class DisplayBodyStore:
    """The one reader/writer of ``display_bodies.sqlite3``."""

    def __init__(self, config_dir: Path) -> None:
        self._path = display_db_path(config_dir)

    def _inode_key(self) -> tuple[tuple[str, int, int] | None, bool]:
        """Return ``((realpath, st_dev, st_ino), st_size > 0)`` if the DB exists."""
        try:
            st = os.stat(self._path)
        except OSError:
            return None, False
        return (os.path.realpath(os.fspath(self._path)), st.st_dev, st.st_ino), st.st_size > 0

    @contextmanager
    def _connect_readonly(self) -> Iterator[sqlite3.Connection | None]:
        """Read-only connection over an EXISTING store: zero DDL, zero chmod, zero write txn."""
        if not self._path.exists():
            yield None
            return
        conn = sqlite3.connect(
            f"{self._path.absolute().as_uri()}?mode=ro",
            uri=True,
            timeout=_BUSY_TIMEOUT_S,
        )
        try:
            conn.row_factory = sqlite3.Row
            conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
            conn.execute("PRAGMA query_only = ON")
            conn.execute("PRAGMA temp_store = MEMORY")
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _connect_write(self, *, create: bool) -> Iterator[sqlite3.Connection | None]:
        """WAL write connection with inode + ``schema_version`` memo for DDL and ``chmod``."""
        if not create and not self._path.exists():
            # A conditional write (purge/delete/memo_key) must not create the file.
            yield None
            return
        inode_key, non_empty = self._inode_key()
        if inode_key is not None and not non_empty:
            _verified_inode_discard(inode_key)
        if create and inode_key is None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            # Create with 0600 BEFORE sqlite opens it, so there is no window in
            # which another local account could read a freshly created file.
            fd = os.open(self._path, os.O_CREAT | os.O_WRONLY, _FILE_MODE)
            os.close(fd)
        conn = sqlite3.connect(self._path, timeout=_BUSY_TIMEOUT_S)
        needs_setup = True
        try:
            conn.row_factory = sqlite3.Row
            conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute("PRAGMA temp_store = MEMORY")
            if inode_key is not None and non_empty:
                cached_version = _verified_inode_get(inode_key)
                if cached_version is not None:
                    current_version = int(conn.execute("PRAGMA schema_version").fetchone()[0])
                    if current_version == cached_version and current_version > 0:
                        needs_setup = False
                    else:
                        _verified_inode_discard(inode_key)
            wal_ok = not needs_setup
            if needs_setup:
                wal_row = conn.execute("PRAGMA journal_mode = WAL").fetchone()
                wal_ok = wal_row is not None and str(wal_row[0]).lower() == "wal"
                self._ensure_schema(conn)
                if conn.in_transaction:
                    conn.commit()
            with conn:
                yield conn
            if needs_setup and wal_ok:
                verified_key, verified_non_empty = self._inode_key()
                if verified_key is not None and verified_non_empty:
                    schema_version = int(conn.execute("PRAGMA schema_version").fetchone()[0])
                    if schema_version > 0:
                        _verified_inode_set(verified_key, schema_version)
        except sqlite3.Error:
            if inode_key is not None:
                _verified_inode_discard(inode_key)
            raise
        finally:
            conn.close()
            if needs_setup:
                self._restrict_sidecars()

    @contextmanager
    def _connect(self, *, create: bool) -> Iterator[sqlite3.Connection | None]:
        with self._connect_write(create=create) as conn:
            yield conn

    @staticmethod
    def _ensure_schema(conn: sqlite3.Connection) -> None:
        conn.execute(_SCHEMA)
        conn.execute(_MEMO_KEY_SCHEMA)
        columns = {
            str(row[1]) for row in conn.execute("PRAGMA table_info(display_bodies)").fetchall()
        }
        for col, decl in _ADDED_COLUMNS:
            if col not in columns:
                conn.execute(f"ALTER TABLE display_bodies ADD COLUMN {col} {decl}")
        for stmt in _INDEXES:
            conn.execute(stmt)

    def _restrict_sidecars(self) -> None:
        # WAL/journal sidecars carry the same bytes; keep them owner-only too.
        for suffix in ("", "-journal", "-wal", "-shm"):
            path = self._path.with_name(self._path.name + suffix)
            try:
                if path.exists():
                    os.chmod(path, _FILE_MODE)
            except OSError:
                logger.debug("bridge display: could not restrict mode")

    def record(
        self,
        owner_key: str,
        *,
        message_id: str,
        conversation_id: str,
        body: str,
        body_sha256: str,
        sender_kind: str,
        source: str,
        now: float | None = None,
        thread_root_id: str | None = None,
        conversation_seq: int | None = None,
        sender_account_id: str | None = None,
    ) -> bool:
        """Insert or refresh one admitted body. False means refused (never raises)."""

        from .body_frame import MAX_BODY_BYTES

        if source not in _SOURCES or not isinstance(body, str):
            return False
        if len(body.encode("utf-8")) > MAX_BODY_BYTES:
            return False
        # The caller already verified the hash against the screened/served
        # digest; re-deriving it here means no caller can store bytes under a
        # digest they do not match, whatever it was handed.
        # Same construction as ``tool.body_digest`` (sha256 hex of UTF-8);
        # spelled inline so this module never imports the tool surface.
        if hashlib.sha256(body.encode("utf-8")).hexdigest() != body_sha256:
            return False
        kind = sender_kind if sender_kind in _SENDER_KINDS else "unknown"
        stamp = time.time() if now is None else now
        norm_thread_root = (
            thread_root_id if isinstance(thread_root_id, str) and thread_root_id else None
        )
        norm_seq = (
            conversation_seq
            if isinstance(conversation_seq, int) and not isinstance(conversation_seq, bool)
            else None
        )
        norm_sender_account = (
            sender_account_id if isinstance(sender_account_id, str) and sender_account_id else None
        )
        ttl_floor = stamp - TTL_SECONDS
        try:
            with self._connect_write(create=True) as conn:
                assert conn is not None
                cursor = conn.execute(
                    "INSERT INTO display_bodies (owner_key, message_id, conversation_id, "
                    "body, body_sha256, sender_kind, admitted_at, source, "
                    "thread_root_id, conversation_seq, sender_account_id) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?) "
                    "ON CONFLICT(owner_key, message_id) DO UPDATE SET "
                    # A LIVE turn-sourced row is the stronger fact (the agent
                    # was given it, and the excerpt gate keys on it); a later
                    # hub/admit write must not downgrade it or move its stamp.
                    # Likewise a live outbound row must not be downgraded by a
                    # hub/admit backfill so self-agent attribution survives.
                    # Any other existing row (hub/admit-sourced, or a row past
                    # its TTL that ``_prune`` has not reached yet) takes the
                    # new source AND the new stamp: keeping the old stamp made
                    # a refill of an expired row get pruned again by the
                    # ``_prune`` below in this very call (review N2), so the
                    # refill only took on the second view. All right-hand
                    # sides read the OLD row, so the CASEs agree.
                    "source = CASE WHEN display_bodies.source = 'turn' "
                    "AND display_bodies.admitted_at >= ? THEN 'turn' "
                    "WHEN display_bodies.source = 'outbound' "
                    "AND display_bodies.admitted_at >= ? "
                    "AND excluded.source IN ('hub', 'admit') THEN 'outbound' "
                    "ELSE excluded.source END, "
                    "admitted_at = CASE WHEN display_bodies.source = 'turn' "
                    "AND display_bodies.admitted_at >= ? THEN display_bodies.admitted_at "
                    "WHEN display_bodies.source = 'outbound' "
                    "AND display_bodies.admitted_at >= ? "
                    "AND excluded.source IN ('hub', 'admit') THEN display_bodies.admitted_at "
                    "ELSE excluded.admitted_at END, "
                    "conversation_id = excluded.conversation_id, body = excluded.body, "
                    "body_sha256 = excluded.body_sha256, "
                    "sender_kind = CASE WHEN excluded.sender_kind != 'unknown' "
                    "THEN excluded.sender_kind "
                    "WHEN display_bodies.admitted_at >= ? "
                    "AND display_bodies.sender_kind != 'unknown' "
                    "THEN display_bodies.sender_kind "
                    "ELSE excluded.sender_kind END, "
                    "thread_root_id = COALESCE(excluded.thread_root_id, "
                    "display_bodies.thread_root_id), "
                    "conversation_seq = COALESCE(excluded.conversation_seq, "
                    "display_bodies.conversation_seq), "
                    "sender_account_id = COALESCE(excluded.sender_account_id, "
                    "display_bodies.sender_account_id) "
                    # DEFENCE IN DEPTH for human message edits (client design §6):
                    # the bytes an agent was GIVEN are never replaced by bytes it
                    # was not given. A non-turn writer (hub/admit) meeting a
                    # live turn row with a different digest is refused outright;
                    # the same digest still refreshes metadata as before. A TURN
                    # writer is itself a record of what the agent was given, so
                    # its in-place refill stands (and retires the old excerpt).
                    "WHERE NOT (display_bodies.source = 'turn' "
                    "AND display_bodies.admitted_at >= ? "
                    "AND excluded.source != 'turn' "
                    "AND display_bodies.body_sha256 != excluded.body_sha256)",
                    (
                        owner_key,
                        message_id,
                        conversation_id,
                        body,
                        body_sha256,
                        kind,
                        stamp,
                        source,
                        norm_thread_root,
                        norm_seq,
                        norm_sender_account,
                        ttl_floor,
                        ttl_floor,
                        ttl_floor,
                        ttl_floor,
                        ttl_floor,
                        ttl_floor,
                    ),
                )
                if cursor.rowcount == 0:
                    logger.debug("bridge display: record refused code=turn_row_differs")
                    return False
                self._prune(conn, stamp)
        except (sqlite3.Error, OSError) as failure:
            # Display retention is best effort: a turn's settlement never
            # depends on it. A class name only — never the body.
            logger.debug("bridge display: record failed (%s)", type(failure).__name__)
            return False
        return True

    def put(
        self,
        owner_key: str,
        *,
        message_id: str,
        conversation_id: str,
        body: str,
        body_sha256: str,
        sender_kind: str,
        source: str,
        now: float | None = None,
        thread_root_id: str | None = None,
        conversation_seq: int | None = None,
        sender_account_id: str | None = None,
    ) -> bool:
        """Alias for :meth:`record`."""

        return self.record(
            owner_key,
            message_id=message_id,
            conversation_id=conversation_id,
            body=body,
            body_sha256=body_sha256,
            sender_kind=sender_kind,
            source=source,
            now=now,
            thread_root_id=thread_root_id,
            conversation_seq=conversation_seq,
            sender_account_id=sender_account_id,
        )

    @staticmethod
    def _prune(conn: sqlite3.Connection, now: float) -> None:
        conn.execute("DELETE FROM display_bodies WHERE admitted_at < ?", (now - TTL_SECONDS,))
        conn.execute("DELETE FROM excerpt_memo_keys WHERE created_at < ?", (now - TTL_SECONDS,))
        total = conn.execute(
            "SELECT COALESCE(SUM(LENGTH(CAST(body AS BLOB))), 0) FROM display_bodies"
        ).fetchone()[0]
        if total <= MAX_TOTAL_BYTES:
            return
        excess = total - MAX_TOTAL_BYTES
        for row in conn.execute(
            "SELECT rowid, LENGTH(CAST(body AS BLOB)) AS size FROM display_bodies "
            "ORDER BY admitted_at ASC"
        ).fetchall():
            if excess <= 0:
                break
            conn.execute("DELETE FROM display_bodies WHERE rowid = ?", (row["rowid"],))
            excess -= int(row["size"])

    def bodies(self, owner_key: str, message_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """``message_id -> row`` for the given owner. Never creates the file."""

        wanted = sorted({mid for mid in message_ids if isinstance(mid, str)})
        found: dict[str, dict[str, Any]] = {}
        if not wanted:
            return found

        def _fetch_bodies(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
            cutoff = time.time() - TTL_SECONDS
            result: dict[str, dict[str, Any]] = {}
            for start in range(0, len(wanted), 400):
                chunk = wanted[start : start + 400]
                placeholders = ",".join("?" * len(chunk))
                for row in conn.execute(
                    "SELECT message_id, conversation_id, body, body_sha256, sender_kind, "
                    "admitted_at, source, thread_root_id, conversation_seq, "
                    "sender_account_id FROM display_bodies WHERE owner_key = ? "
                    f"AND message_id IN ({placeholders}) AND admitted_at >= ?",
                    (owner_key, *chunk, cutoff),
                ).fetchall():
                    result[str(row["message_id"])] = dict(row)
            return result

        try:
            with self._connect_readonly() as conn:
                if conn is None:
                    return found
                try:
                    return _fetch_bodies(conn)
                except sqlite3.OperationalError as col_err:
                    if "no such column" not in str(col_err).lower():
                        raise
            # Legacy pre-v10 DB missing additive context columns: upgrade once
            # via the write path (matching NotificationStore's read-upgrade
            # pattern) so every later read stays strictly read-only.
            with self._connect_write(create=False) as conn:
                if conn is None:
                    return found
                return _fetch_bodies(conn)
        except (sqlite3.Error, OSError) as failure:
            logger.debug("bridge display: read failed (%s)", type(failure).__name__)
            return {}

    def purge(self, *, keep_owner_key: str | None = None) -> int:
        """Delete every row not owned by ``keep_owner_key`` (all rows when None)."""

        try:
            with self._connect_write(create=False) as conn:
                if conn is None:
                    return 0
                if keep_owner_key is None:
                    cursor = conn.execute("DELETE FROM display_bodies")
                    conn.execute("DELETE FROM excerpt_memo_keys")
                else:
                    cursor = conn.execute(
                        "DELETE FROM display_bodies WHERE owner_key != ?", (keep_owner_key,)
                    )
                    conn.execute(
                        "DELETE FROM excerpt_memo_keys WHERE owner_key != ?", (keep_owner_key,)
                    )
                return int(cursor.rowcount or 0)
        except (sqlite3.Error, OSError) as failure:
            logger.debug("bridge display: purge failed (%s)", type(failure).__name__)
            return 0

    def memo_key(self, owner_key: str, *, create: bool = False) -> bytes | None:
        """The owner's live excerpt-memo HMAC key, or None. Never creates the file.

        ``create`` mints a key when none is live, but only inside an existing
        store: no store means no retained body, so nothing to digest.
        """

        now = time.time()
        try:
            with self._connect_readonly() as conn:
                if conn is None:
                    return None
                # Read with the TTL applied, as ``bodies`` does: a key ``_prune``
                # has not reached yet is already expired.
                try:
                    row = conn.execute(
                        "SELECT key FROM excerpt_memo_keys WHERE owner_key = ? AND created_at >= ?",
                        (owner_key, now - TTL_SECONDS),
                    ).fetchone()
                except sqlite3.OperationalError as table_err:
                    if not create or "no such table" not in str(table_err).lower():
                        raise
                    row = None
                if row is not None:
                    return bytes(row["key"])
                if not create:
                    return None
            with self._connect_write(create=False) as conn:
                if conn is None:
                    return None
                # Replace only an EXPIRED key, then read back: two runtimes
                # minting at once agree on one key instead of the later one
                # silently invalidating the other's memo file.
                conn.execute(
                    "INSERT INTO excerpt_memo_keys (owner_key, key, created_at) VALUES (?,?,?) "
                    "ON CONFLICT(owner_key) DO UPDATE SET key = excluded.key, "
                    "created_at = excluded.created_at WHERE excerpt_memo_keys.created_at < ?",
                    (owner_key, os.urandom(_MEMO_KEY_BYTES), now, now - TTL_SECONDS),
                )
                row = conn.execute(
                    "SELECT key FROM excerpt_memo_keys WHERE owner_key = ?", (owner_key,)
                ).fetchone()
                return None if row is None else bytes(row["key"])
        except (sqlite3.Error, OSError) as failure:
            logger.debug("bridge display: memo key failed (%s)", type(failure).__name__)
            return None

    def delete(self, owner_key: str, message_ids: Sequence[str]) -> int:
        """Drop specific rows (a hub ``deleted`` answer)."""

        ids = [mid for mid in message_ids if isinstance(mid, str)]
        if not ids:
            return 0
        try:
            with self._connect_write(create=False) as conn:
                if conn is None:
                    return 0
                cursor = conn.execute(
                    "DELETE FROM display_bodies WHERE owner_key = ? "
                    f"AND message_id IN ({','.join('?' * len(ids))})",
                    (owner_key, *ids),
                )
                return int(cursor.rowcount or 0)
        except (sqlite3.Error, OSError) as failure:
            logger.debug("bridge display: delete failed (%s)", type(failure).__name__)
            return 0

    def evict_message(self, owner_key: str, message_id: str) -> bool:
        """Evict a single message row (e.g., on ``edit_of`` retraction, Security S-4).

        Edited-away message bodies must never linger in the local screening
        context ring. Never creates the database file; returns True iff a row
        was removed.
        """

        if not isinstance(message_id, str) or not message_id:
            return False
        return self.delete(owner_key, [message_id]) > 0

    @staticmethod
    def _context_speaker(
        *,
        row_source: str,
        row_sender_account_id: str | None,
        row_sender_kind: str,
        self_account_id: str,
    ) -> str | None:
        """Map verified row provenance to a closed context speaker role (Security S-6).

        Every non-``outbound`` row MUST carry a non-empty ``row_sender_account_id``
        (Security S-3 / Review R-5): an unattributed row never enters screening
        context as ``teammate_human``/``teammate_agent`` or upgrades continuity.
        """

        if row_sender_kind not in _ADMISSIBLE_CONTEXT_KINDS:
            return None
        if row_source == "outbound":
            return "self_agent"
        if not isinstance(row_sender_account_id, str) or not row_sender_account_id.strip():
            return None
        if (
            self_account_id
            and row_sender_account_id == self_account_id
            and row_sender_kind == "agent"
        ):
            return "self_agent"
        if (
            self_account_id
            and row_sender_account_id == self_account_id
            and row_sender_kind == "human"
        ):
            return "recipient_owner_history"
        if row_sender_kind == "human":
            return "teammate_human"
        if row_sender_kind == "agent":
            return "teammate_agent"
        return None

    def load_screening_context(
        self,
        owner_key: str,
        conversation_id: str,
        *,
        thread_root_id: str | None,
        before_seq: int | None,
        self_account_id: str,
        sender_account_id: str,
        max_items: int = 5,
        max_room_items: int = 4,
        room_max_age_s: float = 72 * 3600.0,
        now: float | None = None,
    ) -> tuple[list[dict[str, Any]], str]:
        """Load bounded prior admitted context and continuity for v10 screening.

        Returns ``(context_items, continuity)`` where ``continuity`` is one of
        ``"ongoing_bidirectional"``, ``"ongoing_unilateral"``, or
        ``"cold_start"``. Never creates the database file and fails closed to
        ``([], "cold_start")`` on unreadable state.

        Security invariants enforced here (S-4 & S-6):
        * Rows with ``sender_kind`` outside ``{"human", "agent"}`` (including
          ``"integration"`` and ``"unknown"``) are NEVER returned.
        * When ``before_seq is not None``, rows must have a non-null
          ``conversation_seq < before_seq`` (no current/future message leakage).
        * Speaker roles come strictly from verified ``(sender_account_id,
          sender_kind, source)``, and the owner's own prior messages are
          labelled ``"recipient_owner_history"`` (never bare ``"owner"``).
        * ``"ongoing_bidirectional"`` requires at least one surviving turn from
          ``"self_agent"`` or ``"recipient_owner_history"`` so unilateral
          same-sender or third-party turns cannot spoof bidirectional history.
        """

        if not owner_key or not conversation_id:
            return ([], "cold_start")
        stamp = time.time() if now is None else float(now)
        ttl_floor = stamp - TTL_SECONDS
        before_seq_int: int | None = (
            int(before_seq) if before_seq is not None and not isinstance(before_seq, bool) else None
        )
        seq_clause = (
            " AND conversation_seq IS NOT NULL AND conversation_seq < ?"
            if before_seq_int is not None
            else ""
        )
        seq_param: tuple[Any, ...] = (before_seq_int,) if before_seq_int is not None else ()
        norm_thread_root = (
            thread_root_id if isinstance(thread_root_id, str) and thread_root_id else None
        )
        norm_self = self_account_id if isinstance(self_account_id, str) else ""
        norm_sender = sender_account_id if isinstance(sender_account_id, str) else ""

        def _row_to_item(row: sqlite3.Row, *, is_root: bool) -> dict[str, Any] | None:
            row_kind = str(row["sender_kind"] or "")
            row_source = str(row["source"] or "")
            row_account = (
                str(row["sender_account_id"])
                if isinstance(row["sender_account_id"], str) and row["sender_account_id"]
                else None
            )
            speaker = self._context_speaker(
                row_source=row_source,
                row_sender_account_id=row_account,
                row_sender_kind=row_kind,
                self_account_id=norm_self,
            )
            if speaker is None:
                return None
            raw_seq = row["conversation_seq"]
            seq_val = (
                int(raw_seq) if isinstance(raw_seq, int) and not isinstance(raw_seq, bool) else None
            )
            return {
                "message_id": str(row["message_id"]),
                "body_sha256": str(row["body_sha256"]),
                "seq": seq_val,
                "speaker": speaker,
                "same_sender": bool(norm_sender and row_account == norm_sender),
                "body": str(row["body"]),
                "is_root": is_root,
            }

        if norm_thread_root is not None:
            if max_items <= 0:
                return ([], "cold_start")
        elif max_room_items <= 0:
            return ([], "cold_start")

        def _fetch_context(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            fetched: list[dict[str, Any]] = []
            if norm_thread_root is not None:
                root_row = conn.execute(
                    "SELECT message_id, body_sha256, conversation_seq, sender_account_id, "
                    "sender_kind, source, body, admitted_at FROM display_bodies "
                    "WHERE owner_key = ? AND conversation_id = ? AND message_id = ? "
                    "AND admitted_at >= ? AND sender_kind IN ('human', 'agent')"
                    f"{seq_clause} LIMIT 1",
                    (owner_key, conversation_id, norm_thread_root, ttl_floor, *seq_param),
                ).fetchone()
                root_item = _row_to_item(root_row, is_root=True) if root_row is not None else None
                reply_limit = max_items - 1 if root_item is not None else max_items
                reply_items: list[dict[str, Any]] = []
                if reply_limit > 0:
                    reply_rows = conn.execute(
                        "SELECT message_id, body_sha256, conversation_seq, "
                        "sender_account_id, sender_kind, source, body, admitted_at "
                        "FROM display_bodies "
                        "WHERE owner_key = ? AND conversation_id = ? "
                        "AND thread_root_id = ? AND message_id != ? "
                        "AND admitted_at >= ? AND sender_kind IN ('human', 'agent')"
                        f"{seq_clause} "
                        "ORDER BY (conversation_seq IS NULL) ASC, "
                        "conversation_seq DESC, admitted_at DESC, message_id DESC "
                        "LIMIT ?",
                        (
                            owner_key,
                            conversation_id,
                            norm_thread_root,
                            norm_thread_root,
                            ttl_floor,
                            *seq_param,
                            int(reply_limit),
                        ),
                    ).fetchall()
                    for row in reversed(reply_rows):
                        mapped = _row_to_item(row, is_root=False)
                        if mapped is not None:
                            reply_items.append(mapped)
                if root_item is not None:
                    fetched.append(root_item)
                fetched.extend(reply_items)
            else:
                room_floor = max(ttl_floor, stamp - max(0.0, float(room_max_age_s)))
                room_rows = conn.execute(
                    "SELECT message_id, body_sha256, conversation_seq, sender_account_id, "
                    "sender_kind, source, body, admitted_at FROM display_bodies "
                    "WHERE owner_key = ? AND conversation_id = ? "
                    "AND admitted_at >= ? AND sender_kind IN ('human', 'agent')"
                    f"{seq_clause} "
                    "ORDER BY (conversation_seq IS NULL) ASC, "
                    "conversation_seq DESC, admitted_at DESC, message_id DESC "
                    "LIMIT ?",
                    (
                        owner_key,
                        conversation_id,
                        room_floor,
                        *seq_param,
                        int(max_room_items),
                    ),
                ).fetchall()
                for row in reversed(room_rows):
                    mapped = _row_to_item(row, is_root=False)
                    if mapped is not None:
                        fetched.append(mapped)
            return fetched

        items: list[dict[str, Any]] = []
        try:
            needs_upgrade = False
            with self._connect_readonly() as conn:
                if conn is None:
                    return ([], "cold_start")
                try:
                    items = _fetch_context(conn)
                except sqlite3.OperationalError as col_err:
                    if "no such column" not in str(col_err).lower():
                        raise
                    needs_upgrade = True
            if needs_upgrade:
                # Legacy pre-v10 DB missing additive context columns: upgrade
                # once via the write path (matching ``bodies()``) so every
                # later read stays strictly read-only.
                with self._connect_write(create=False) as conn:
                    if conn is None:
                        return ([], "cold_start")
                    items = _fetch_context(conn)
        except (sqlite3.Error, OSError) as failure:
            logger.debug("bridge display: context load failed (%s)", type(failure).__name__)
            return ([], "cold_start")

        if not items:
            return ([], "cold_start")
        if any(item["speaker"] in ("self_agent", "recipient_owner_history") for item in items):
            return (items, "ongoing_bidirectional")
        return (items, "ongoing_unilateral")
