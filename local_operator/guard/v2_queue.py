"""Single-destination scoped v2 Guard queue (``guard_v2_queue.sqlite3``).

WHY A BRAND-NEW V2 QUEUE WITH ZERO LEGACY MIGRATION.
Legacy v1 ``outbox.sqlite3`` and ``activity.sqlite3`` were install-wide shared
queues fanned out to every consented org. C4 work-only mode eliminates
multi-org fan-out completely:

* Every promoted record is pinned strictly to ONE
  ``(account_id, tenant_id, install_id)`` destination plus the session's
  ``team_id``, ``policy_gen``, and ``session_id``.
* The v2 queue starts EMPTY on install/upgrade and NEVER reads, migrates, or
  replays legacy v1 rows.
* Only closed-enum ``decisions``, ``task_time``, ``review_cycles``, and
  normalized ``traces`` may enter. ``posture`` is refused unconditionally.
* Construction does ZERO I/O (zero-cost rule for non-Team installs).
"""

from __future__ import annotations

import datetime as _dt
import json
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from . import ingest, team_names
from ._sqlite import open_store

V2_QUEUE_SCHEMA_VERSION: Final = 1

FAMILY_DECISIONS: Final = ingest.FAMILY_DECISIONS
FAMILY_TASK_TIME: Final = ingest.FAMILY_TASK_TIME
FAMILY_REVIEW_CYCLES: Final = ingest.FAMILY_REVIEW_CYCLES
FAMILY_TRACES: Final = "traces"

V2_FAMILIES: Final = frozenset(
    {FAMILY_DECISIONS, FAMILY_TASK_TIME, FAMILY_REVIEW_CYCLES, FAMILY_TRACES}
)
V2_BATCH_FAMILIES: Final = (FAMILY_DECISIONS, FAMILY_TASK_TIME, FAMILY_REVIEW_CYCLES)

#: Event/trace queue TTL (72 h, matching server window).
V2_TTL_DAYS: Final = 3

#: Per-destination safety cap to prevent unbounded disk growth while offline.
MAX_PENDING_PER_DEST: Final = 4096

_DDL: Final = (
    "CREATE TABLE queued_records ("
    " id INTEGER PRIMARY KEY AUTOINCREMENT,"
    " account_id TEXT NOT NULL,"
    " tenant_id TEXT NOT NULL,"
    " install_id TEXT NOT NULL,"
    " team_id TEXT NOT NULL,"
    " policy_gen INTEGER NOT NULL,"
    " session_id TEXT NOT NULL,"
    " family TEXT NOT NULL CHECK (family IN ('decisions', 'task_time', 'review_cycles', 'traces')),"
    " record_id TEXT NOT NULL,"
    " day TEXT NOT NULL,"
    " body TEXT NOT NULL,"
    " created_at REAL NOT NULL,"
    " state TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending', 'sent')),"
    " UNIQUE (account_id, tenant_id, install_id, family, record_id)"
    ")",
    "CREATE INDEX queued_records_dest"
    " ON queued_records (account_id, tenant_id, install_id, state, family, id)",
    "CREATE INDEX queued_records_session ON queued_records (session_id)",
)


# Optional LOCAL sidecar for a decision's bound team name (C4 step 3a).
#
# It lives in the SAME queue file but is deliberately NOT part of ``_DDL`` and
# does not bump ``V2_QUEUE_SCHEMA_VERSION``: an older client (``.13``-``.16``)
# opens this file by ``user_version`` alone, ignores any table it does not know
# and keeps deleting ``queued_records`` rows by id. It is created lazily, only by
# an ENABLED write (never in 3a), so no shipped path changes a member's queue
# bytes. Keying on ``queued_records.id`` -- an AUTOINCREMENT rowid SQLite never
# reuses -- is what makes an orphan harmless: an older client that deletes the
# parent row cannot cause a later row to inherit its name. There is deliberately
# no grant-stamp backfill: a row that predates a grant simply has no sidecar row.
_TEAM_NAME_SIDECAR_DDL: Final = (
    "CREATE TABLE IF NOT EXISTS queued_record_team_names ("
    " queued_id INTEGER PRIMARY KEY,"
    " account_id TEXT NOT NULL,"
    " tenant_id TEXT NOT NULL,"
    " install_id TEXT NOT NULL,"
    " team_id TEXT NOT NULL,"
    " policy_gen INTEGER NOT NULL,"
    " grant_handle TEXT NOT NULL,"
    " team_name TEXT NOT NULL,"
    " created_at REAL NOT NULL"
    ")"
)
_SIDECAR_TABLE: Final = "queued_record_team_names"


@dataclass(frozen=True)
class QueuedTeamName:
    """A sidecar row, already matched against its parent row's binding."""

    queued_id: int
    team_name: str
    grant_handle: str


@dataclass(frozen=True)
class PromotionResult:
    """Only returned after COMMIT. A durable ID can also be an earlier replay."""

    inserted: int
    durable: frozenset[tuple[str, str]]
    deferred: frozenset[tuple[str, str]]


@dataclass(frozen=True)
class QueuedV2Row:
    id: int
    account_id: str
    tenant_id: str
    install_id: str
    team_id: str
    policy_gen: int
    session_id: str
    family: str
    record_id: str
    day: str
    body: dict[str, Any]


def guard_v2_queue_path(config_dir: Path | str) -> Path:
    return Path(config_dir) / "guard" / "guard_v2_queue.sqlite3"


def _validate_v2_row(family: str, body: Mapping[str, Any]) -> str | None:
    """Validate ``body`` against ``family``'s closed grammar; return its id or ``None``."""

    if family == FAMILY_TRACES:
        if not ingest.validate_trace_record(body):
            return None
        return str(body["trace_id"])
    if family in V2_BATCH_FAMILIES:
        if not ingest.validate_record(family, body):
            return None
        return str(body["record_id"])
    return None


class GuardV2Queue:
    """Single-destination scoped v2 queue. Every method opens one short connection."""

    def __init__(
        self,
        config_dir: Path | str,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        # Zero I/O on construction.
        self._path = guard_v2_queue_path(config_dir)
        self._clock = clock

    @property
    def path(self) -> Path:
        return self._path

    def exists(self) -> bool:
        return self._path.is_file()

    def _connect(self):  # -> sqlite3.Connection
        return open_store(self._path, version=V2_QUEUE_SCHEMA_VERSION, ddl=_DDL)

    def promote(
        self,
        *,
        account_id: str,
        tenant_id: str,
        install_id: str,
        team_id: str,
        policy_gen: int,
        session_id: str,
        decisions: Sequence[Mapping[str, Any]] = (),
        task_time: Sequence[Mapping[str, Any]] = (),
        review_cycles: Sequence[Mapping[str, Any]] = (),
        traces: Sequence[Mapping[str, Any]] = (),
    ) -> int:
        """Promote validated closed-enum records for ONE pinned destination atomically.

        Refuses invalid records (or posture) before touching SQLite. Returns
        the count of newly stored rows.
        """

        return self.promote_with_result(
            account_id=account_id,
            tenant_id=tenant_id,
            install_id=install_id,
            team_id=team_id,
            policy_gen=policy_gen,
            session_id=session_id,
            decisions=decisions,
            task_time=task_time,
            review_cycles=review_cycles,
            traces=traces,
        ).inserted

    def promote_with_result(
        self,
        *,
        account_id: str,
        tenant_id: str,
        install_id: str,
        team_id: str,
        policy_gen: int,
        session_id: str,
        decisions: Sequence[Mapping[str, Any]] = (),
        task_time: Sequence[Mapping[str, Any]] = (),
        review_cycles: Sequence[Mapping[str, Any]] = (),
        traces: Sequence[Mapping[str, Any]] = (),
    ) -> PromotionResult:
        """Distinguish committed IDs (including duplicates) from capacity deferrals."""

        if not (account_id and tenant_id and install_id and team_id and session_id):
            raise ValueError("v2 queue promotion requires complete destination identity")

        staged: list[tuple[str, str, str, str]] = []  # (family, record_id, day, json_body)
        for family, rows in (
            (FAMILY_DECISIONS, decisions),
            (FAMILY_TASK_TIME, task_time),
            (FAMILY_REVIEW_CYCLES, review_cycles),
            (FAMILY_TRACES, traces),
        ):
            for body in rows:
                rid = _validate_v2_row(family, body)
                if rid is None:
                    raise ValueError(f"invalid guard v2 {family} record refused before queueing")
                staged.append(
                    (family, rid, str(body["day"]), json.dumps(dict(body), separators=(",", ":")))
                )

        if not staged:
            return PromotionResult(0, frozenset(), frozenset())

        now = self._clock()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            current = int(
                conn.execute(
                    "SELECT COUNT(*) FROM queued_records"
                    " WHERE account_id = ? AND tenant_id = ?"
                    " AND install_id = ? AND state = 'pending'",
                    (account_id, tenant_id, install_id),
                ).fetchone()[0]
            )
            available = max(0, MAX_PENDING_PER_DEST - current)
            inserted = 0
            durable: set[tuple[str, str]] = set()
            deferred: set[tuple[str, str]] = set()
            for family, rid, day, payload_json in staged:
                # A replay (pending or sent) consumes no slot, even at the cap.
                # BEGIN IMMEDIATE keeps this check and the insert indivisible.
                key = (family, rid)
                if conn.execute(
                    "SELECT 1 FROM queued_records WHERE account_id = ? AND tenant_id = ?"
                    " AND install_id = ? AND family = ? AND record_id = ?",
                    (account_id, tenant_id, install_id, family, rid),
                ).fetchone():
                    durable.add(key)
                    continue
                if inserted >= available:
                    deferred.add(key)
                    continue
                cur = conn.execute(
                    "INSERT INTO queued_records"
                    " (account_id, tenant_id, install_id, team_id, policy_gen, session_id,"
                    "  family, record_id, day, body, created_at, state)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')",
                    (
                        account_id,
                        tenant_id,
                        install_id,
                        team_id,
                        int(policy_gen),
                        session_id,
                        family,
                        rid,
                        day,
                        payload_json,
                        now,
                    ),
                )
                if cur.rowcount != 1:
                    raise RuntimeError("Guard v2 queue did not store the record")
                inserted += 1
                durable.add(key)
            conn.execute("COMMIT")
            return PromotionResult(inserted, frozenset(durable), frozenset(deferred))
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    # -- team-name sidecar (disabled in 3a: no shipped caller can reach a write) --

    @staticmethod
    def _has_sidecar(conn: Any) -> bool:
        return (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (_SIDECAR_TABLE,),
            ).fetchone()
            is not None
        )

    def _sweep_sidecar(self, conn: Any) -> None:
        """Drop sidecar rows whose parent is gone or no longer pending (inside the caller's txn).

        A no-op unless the optional table exists, so a queue that never held a
        name is never touched by this build.
        """

        if self._has_sidecar(conn):
            conn.execute(
                f"DELETE FROM {_SIDECAR_TABLE} WHERE NOT EXISTS ("  # noqa: S608 -- constant
                f" SELECT 1 FROM queued_records q WHERE q.id = {_SIDECAR_TABLE}.queued_id"
                " AND q.state = 'pending')"
            )

    def put_team_name(
        self,
        row_id: int,
        *,
        account_id: str,
        tenant_id: str,
        install_id: str,
        team_id: str,
        policy_gen: int,
        grant_handle: str,
        team_name: str,
    ) -> bool:
        """Bind ``team_name`` to ONE pending decision row; ``False`` when anything disagrees.

        Atomic with the parent: the INSERT selects from ``queued_records`` and
        only matches while that row is still pending, still a decision, and
        still pinned to exactly this account/tenant/install/team/work generation.
        Refuses outright while names are disabled (always, in 3a) or when the name
        or grant handle is outside the v1 grammar, so the sidecar can never hold
        text the signer would have to second-guess.
        """

        if not team_names.names_enabled():
            return False
        if not team_names.valid_team_name(team_name) or not team_names.valid_grant_handle(
            grant_handle
        ):
            return False
        if not self.exists():
            return False
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(_TEAM_NAME_SIDECAR_DDL)
            cur = conn.execute(
                f"INSERT OR REPLACE INTO {_SIDECAR_TABLE}"  # noqa: S608 -- constant
                " (queued_id, account_id, tenant_id, install_id, team_id, policy_gen,"
                "  grant_handle, team_name, created_at)"
                " SELECT id, account_id, tenant_id, install_id, team_id, policy_gen, ?, ?, ?"
                " FROM queued_records WHERE id = ? AND state = 'pending' AND family = ?"
                " AND account_id = ? AND tenant_id = ? AND install_id = ? AND team_id = ?"
                " AND policy_gen = ?",
                (
                    grant_handle,
                    team_name,
                    self._clock(),
                    int(row_id),
                    FAMILY_DECISIONS,
                    account_id,
                    tenant_id,
                    install_id,
                    team_id,
                    int(policy_gen),
                ),
            )
            conn.execute("COMMIT")
            return cur.rowcount == 1
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def team_names_for(self, rows: Sequence[QueuedV2Row]) -> dict[int, QueuedTeamName]:
        """Sidecar names for ``rows``, only where the binding still equals the row's own.

        Read-only: never creates the table or the file. Missing table, missing
        row, or any mismatch (account/tenant/install/team/work generation) is
        simply absent, which the signer treats as "no name".
        """

        if not team_names.names_enabled() or not rows or not self.exists():
            return {}
        conn = self._connect()
        try:
            if not self._has_sidecar(conn):
                return {}
            found: dict[int, QueuedTeamName] = {}
            for row in rows:
                if row.family != FAMILY_DECISIONS:
                    continue
                hit = conn.execute(
                    f"SELECT team_name, grant_handle FROM {_SIDECAR_TABLE}"  # noqa: S608
                    " WHERE queued_id = ? AND account_id = ? AND tenant_id = ?"
                    " AND install_id = ? AND team_id = ? AND policy_gen = ?",
                    (
                        row.id,
                        row.account_id,
                        row.tenant_id,
                        row.install_id,
                        row.team_id,
                        row.policy_gen,
                    ),
                ).fetchone()
                if hit is not None:
                    found[row.id] = QueuedTeamName(
                        row.id, str(hit["team_name"]), str(hit["grant_handle"])
                    )
            return found
        finally:
            conn.close()

    def purge_team_names(self, account_id: str, tenant_id: str) -> int:
        """Names-only cut: drop every sidecar name for ONE destination; the rows stay queued.

        Always allowed (narrowing never needs the enabled gate) and a no-op on a
        queue that never held a name. A sender re-reads the sidecar under the
        dispatch gate, so a signature parked with a name is re-signed without it.
        """

        if not self.exists():
            return 0
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            removed = 0
            if self._has_sidecar(conn):
                removed = conn.execute(
                    f"DELETE FROM {_SIDECAR_TABLE}"  # noqa: S608 -- constant table name
                    " WHERE account_id = ? AND tenant_id = ?",
                    (account_id, tenant_id),
                ).rowcount
            conn.execute("COMMIT")
            return removed
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def destinations(self) -> list[tuple[str, str, str]]:
        """Distinct ``(account_id, tenant_id, install_id)`` tuples with pending rows."""

        if not self.exists():
            return []
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT DISTINCT account_id, tenant_id, install_id FROM queued_records"
                " WHERE state = 'pending' ORDER BY account_id, tenant_id, install_id"
            ).fetchall()
            return [(str(r["account_id"]), str(r["tenant_id"]), str(r["install_id"])) for r in rows]
        finally:
            conn.close()

    def pending_for_destination(
        self,
        account_id: str,
        tenant_id: str,
        install_id: str,
        family: str,
        *,
        min_day: str | None = None,
        limit: int = 500,
    ) -> list[QueuedV2Row]:
        """Pending rows STRICTLY for ``(account_id, tenant_id, install_id, family)``."""

        if not self.exists() or family not in V2_FAMILIES:
            return []
        conn = self._connect()
        try:
            if min_day is not None:
                rows = conn.execute(
                    "SELECT * FROM queued_records"
                    " WHERE account_id = ? AND tenant_id = ? AND install_id = ?"
                    " AND family = ? AND state = 'pending' AND day >= ?"
                    " ORDER BY id LIMIT ?",
                    (account_id, tenant_id, install_id, family, min_day, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM queued_records"
                    " WHERE account_id = ? AND tenant_id = ? AND install_id = ?"
                    " AND family = ? AND state = 'pending'"
                    " ORDER BY id LIMIT ?",
                    (account_id, tenant_id, install_id, family, int(limit)),
                ).fetchall()
            out: list[QueuedV2Row] = []
            for r in rows:
                try:
                    parsed = json.loads(r["body"])
                except ValueError:
                    continue
                if not isinstance(parsed, dict):
                    continue
                out.append(
                    QueuedV2Row(
                        id=int(r["id"]),
                        account_id=str(r["account_id"]),
                        tenant_id=str(r["tenant_id"]),
                        install_id=str(r["install_id"]),
                        team_id=str(r["team_id"]),
                        policy_gen=int(r["policy_gen"]),
                        session_id=str(r["session_id"]),
                        family=str(r["family"]),
                        record_id=str(r["record_id"]),
                        day=str(r["day"]),
                        body=parsed,
                    )
                )
            return out
        finally:
            conn.close()

    def mark_sent(self, row_ids: Iterable[int]) -> int:
        ids = [int(i) for i in row_ids]
        if not ids or not self.exists():
            return 0
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            moved = conn.executemany(
                "UPDATE queued_records SET state = 'sent' WHERE id = ? AND state = 'pending'",
                [(i,) for i in ids],
            ).rowcount
            self._sweep_sidecar(conn)
            conn.execute("COMMIT")
            return moved
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def delete_rows(self, row_ids: Iterable[int]) -> int:
        ids = [int(i) for i in row_ids]
        if not ids or not self.exists():
            return 0
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            removed = conn.executemany(
                "DELETE FROM queued_records WHERE id = ?", [(i,) for i in ids]
            ).rowcount
            self._sweep_sidecar(conn)
            conn.execute("COMMIT")
            return removed
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def pending_count_for_session(self, session_id: str) -> int:
        if not self.exists() or not session_id:
            return 0
        conn = self._connect()
        try:
            return int(
                conn.execute(
                    "SELECT COUNT(*) FROM queued_records"
                    " WHERE session_id = ? AND state = 'pending'",
                    (session_id,),
                ).fetchone()[0]
            )
        finally:
            conn.close()

    def sent_count_for_session(self, session_id: str) -> int:
        if not self.exists() or not session_id:
            return 0
        conn = self._connect()
        try:
            return int(
                conn.execute(
                    "SELECT COUNT(*) FROM queued_records WHERE session_id = ? AND state = 'sent'",
                    (session_id,),
                ).fetchone()[0]
            )
        finally:
            conn.close()

    def pending_count(self, *, tenant_id: str | None = None) -> int:
        if not self.exists():
            return 0
        conn = self._connect()
        try:
            if tenant_id is None:
                row = conn.execute(
                    "SELECT COUNT(*) FROM queued_records WHERE state = 'pending'"
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) FROM queued_records WHERE tenant_id = ? AND state = 'pending'",
                    (tenant_id,),
                ).fetchone()
            return int(row[0])
        finally:
            conn.close()

    def purge_destination(
        self,
        account_id: str,
        tenant_id: str,
        *,
        team_id: str | None = None,
    ) -> int:
        """Delete pending rows for one destination (Pause, Stop, or local-team detach)."""

        if not self.exists():
            return 0
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            if team_id is not None:
                removed = conn.execute(
                    "DELETE FROM queued_records"
                    " WHERE account_id = ? AND tenant_id = ? AND team_id = ? AND state = 'pending'",
                    (account_id, tenant_id, team_id),
                ).rowcount
            else:
                removed = conn.execute(
                    "DELETE FROM queued_records"
                    " WHERE account_id = ? AND tenant_id = ? AND state = 'pending'",
                    (account_id, tenant_id),
                ).rowcount
            self._sweep_sidecar(conn)
            conn.execute("COMMIT")
            return removed
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def purge_tenant(self, tenant_id: str) -> int:
        """Delete all pending rows for ``tenant_id`` across accounts (revoke / console stop)."""

        if not self.exists():
            return 0
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            removed = conn.execute(
                "DELETE FROM queued_records WHERE tenant_id = ? AND state = 'pending'",
                (tenant_id,),
            ).rowcount
            self._sweep_sidecar(conn)
            conn.execute("COMMIT")
            return removed
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def strip_work_safety_for_tenant(self, tenant_id: str) -> int:
        """Remove ``work_safety_v1`` from pending trace rows for ``tenant_id``."""

        if not self.exists() or not tenant_id:
            return 0
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                "SELECT id, body FROM queued_records"
                " WHERE tenant_id = ? AND family = ? AND state = 'pending'",
                (tenant_id, FAMILY_TRACES),
            ).fetchall()
            stripped = 0
            for row in rows:
                try:
                    parsed = json.loads(row["body"])
                except ValueError:
                    continue
                if isinstance(parsed, dict) and "work_safety_v1" in parsed:
                    parsed.pop("work_safety_v1", None)
                    conn.execute(
                        "UPDATE queued_records SET body = ? WHERE id = ?",
                        (json.dumps(parsed, sort_keys=True, separators=(",", ":")), int(row["id"])),
                    )
                    stripped += 1
            conn.execute("COMMIT")
            return stripped
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def strip_all_work_safety(self) -> int:
        """Remove ``work_safety_v1`` from every pending trace row across all tenants."""

        if not self.exists():
            return 0
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                "SELECT id, body FROM queued_records WHERE family = ? AND state = 'pending'",
                (FAMILY_TRACES,),
            ).fetchall()
            stripped = 0
            for row in rows:
                try:
                    parsed = json.loads(row["body"])
                except ValueError:
                    continue
                if isinstance(parsed, dict) and "work_safety_v1" in parsed:
                    parsed.pop("work_safety_v1", None)
                    conn.execute(
                        "UPDATE queued_records SET body = ? WHERE id = ?",
                        (json.dumps(parsed, sort_keys=True, separators=(",", ":")), int(row["id"])),
                    )
                    stripped += 1
            conn.execute("COMMIT")
            return stripped
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def purge_session(self, session_id: str) -> int:
        """Delete pending rows belonging to ``session_id`` (private veto)."""

        if not self.exists() or not session_id:
            return 0
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            removed = conn.execute(
                "DELETE FROM queued_records WHERE session_id = ? AND state = 'pending'",
                (session_id,),
            ).rowcount
            self._sweep_sidecar(conn)
            conn.execute("COMMIT")
            return removed
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def purge(self) -> int:
        """Drop every row (``namespace_reset`` or ``device_revoked``). Creates no file."""

        if not self.exists():
            return 0
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            removed = conn.execute("DELETE FROM queued_records").rowcount
            self._sweep_sidecar(conn)
            conn.execute("COMMIT")
            return removed
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def prune(self, *, today: _dt.date | None = None) -> int:
        """Delete sent rows and pending rows older than :data:`V2_TTL_DAYS`."""

        if not self.exists():
            return 0
        ref = today or _dt.datetime.now(_dt.UTC).date()
        cutoff = (ref - _dt.timedelta(days=V2_TTL_DAYS)).isoformat()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            removed = conn.execute(
                "DELETE FROM queued_records WHERE state = 'sent' OR day < ?",
                (cutoff,),
            ).rowcount
            self._sweep_sidecar(conn)
            conn.execute("COMMIT")
            return removed
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()


__all__ = [
    "FAMILY_DECISIONS",
    "FAMILY_REVIEW_CYCLES",
    "FAMILY_TASK_TIME",
    "FAMILY_TRACES",
    "MAX_PENDING_PER_DEST",
    "QueuedTeamName",
    "QueuedV2Row",
    "V2_BATCH_FAMILIES",
    "V2_FAMILIES",
    "V2_QUEUE_SCHEMA_VERSION",
    "V2_TTL_DAYS",
    "GuardV2Queue",
    "guard_v2_queue_path",
]
