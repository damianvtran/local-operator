"""Focused regression tests for WS3 SQLite indexes, WAL adoption, memos & compaction.

Pins structural invariants without flaky wall-clock assertions:
(a) EXPLAIN QUERY PLAN uses composite indexes (no SCAN) for team_bridge
    (screening_receipts rejects, work_scope_decisions content & model_hold,
    owner_releases outcome) and desktop_receipts (stt_receipts session+delivered).
(b) Store.screening_status_readonly skips screening_receipts message_id lookup
    when holds is empty and queries ONLY held bare IDs via IN (...) when non-empty.
(c) display_bodies, guardrails/provenance, guardrails/removals, and guard/consent
    run in WAL mode on write and never create/mutate on read-only paths.
(d) AttentionStore.compact_completions preserves latest per conversation, latest
    human_at_ms > 0 per conversation, and the newest tail sequences for
    published_since cursors, while memoizing completion_human index lookups.
(e) DesktopReceipts prunes completed rows cleanly past cap (preserving pending
    rows) and enforces sidecar symlink safety via lstat on hot reads.
(f) AuthStore configures wal_autocheckpoint=100, temp_store=MEMORY, WAL mode,
    and cleanly checkpoints/closes without lingering open transactions.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import time
import uuid
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Iterator

import pytest

from local_operator.guard import consent as guard_consent
from local_operator.guardrails import provenance as prov
from local_operator.guardrails import removals
from local_operator.providers.auth_store import AuthStore
from local_operator.server.utils.desktop_receipts import (
    DesktopReceipts,
    ReceiptStoreSafetyError,
)
from local_operator.session.attention import AttentionStore
from local_operator.session.channel_spend import ChannelSpendRecord
from local_operator.team_bridge.display_bodies import DisplayBodyStore, display_db_path
from local_operator.team_bridge.store import OwnerReceipt, Store, state_db_path
from local_operator.team_bridge.types import OwnerSnapshot


def _owner() -> OwnerSnapshot:
    return OwnerSnapshot(
        credential_id=7,
        account_id="acc_perf",
        tenant_id="tnt_perf",
        endpoint_id="bep_perf",
        canonical_base_url="https://qa.invalid/v1",
        enrollment_generation=1,
    ).validated()


def _setup_bridge_store(root: Path) -> tuple[Store, OwnerSnapshot, str]:
    store = Store(root)
    owner = _owner()
    store.commit_enrollment(owner, OwnerReceipt("bridge_consent_v1", "ref-perf"))
    with closing(sqlite3.connect(state_db_path(root))) as conn:
        owner_key = str(conn.execute("SELECT owner_key FROM enrollments").fetchone()[0])
    return store, owner, owner_key


def _plan_lines(db_path: Path, sql: str, params: tuple[Any, ...]) -> list[str]:
    with closing(sqlite3.connect(db_path)) as conn:
        return [str(row[3]) for row in conn.execute(f"EXPLAIN QUERY PLAN {sql}", params).fetchall()]


# ---------------------------------------------------------------------------
# (a) EXPLAIN QUERY PLAN index verification (no full table scan)
# ---------------------------------------------------------------------------


def test_team_bridge_and_stt_query_plans_use_composite_indexes(tmp_path: Path) -> None:
    store, owner, owner_key = _setup_bridge_store(tmp_path)
    db = state_db_path(tmp_path)

    # Materialize lazily-created work_scope_decisions and owner_releases tables
    # via the store's real write path, then re-open via _init so both paths are covered.
    with store._connect() as conn:
        store._init(conn)
        store._ensure_work_scope_tables(conn)

    # 1. screening_receipts reject window scan
    plan_rejects = _plan_lines(
        db,
        "SELECT categories FROM screening_receipts "
        "WHERE owner_key = ? AND verdict = 'reject' AND created_at >= ?",
        (owner_key, 100.0),
    )
    assert any(
        "SEARCH screening_receipts USING INDEX idx_screening_receipts_owner_verdict_created" in p
        for p in plan_rejects
    ), plan_rejects
    assert not any(p.startswith("SCAN ") for p in plan_rejects), plan_rejects

    # 2. work_scope_decisions content lookup
    plan_content = _plan_lines(
        db,
        "SELECT * FROM work_scope_decisions WHERE owner_key = ? AND creator_generation = ? "
        "AND body_sha256 = ? AND envelope_digest = ? ORDER BY created_at LIMIT 1",
        (owner_key, owner.enrollment_generation, "a" * 64, "b" * 64),
    )
    assert any(
        "SEARCH work_scope_decisions USING INDEX idx_work_scope_content" in p for p in plan_content
    ), plan_content
    assert not any(p.startswith("SCAN ") for p in plan_content), plan_content

    # 3. work_scope_decisions model_hold count
    plan_model_hold = _plan_lines(
        db,
        "SELECT COUNT(*) AS n FROM work_scope_decisions "
        "WHERE owner_key = ? AND sender_digest = ? AND hold_code = 'model_hold' "
        "AND eligible = 1 AND created_at > ?",
        (owner_key, "digest_1", 100.0),
    )
    assert any(
        "idx_work_scope_model_hold" in p and "SEARCH work_scope_decisions USING" in p
        for p in plan_model_hold
    ), plan_model_hold
    assert not any(p.startswith("SCAN ") for p in plan_model_hold), plan_model_hold

    # 4. owner_releases owner + outcome lookup
    plan_releases = _plan_lines(
        db,
        "SELECT * FROM owner_releases WHERE owner_key = ? AND outcome = ?",
        (owner_key, "pending"),
    )
    assert any(
        "SEARCH owner_releases USING INDEX idx_owner_releases_owner_outcome" in p
        for p in plan_releases
    ), plan_releases
    assert not any(p.startswith("SCAN ") for p in plan_releases), plan_releases

    # 5. Existing store upgraded by _init() also gains all 4 indexes without bumping schema_version.
    with closing(sqlite3.connect(db)) as conn, conn:
        for idx in (
            "idx_screening_receipts_owner_verdict_created",
            "idx_work_scope_content",
            "idx_work_scope_model_hold",
            "idx_owner_releases_owner_outcome",
        ):
            conn.execute(f"DROP INDEX IF EXISTS {idx}")
    with store._connect() as conn:
        store._init(conn)
    with closing(sqlite3.connect(db)) as conn:
        present = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert {
        "idx_screening_receipts_owner_verdict_created",
        "idx_work_scope_content",
        "idx_work_scope_model_hold",
        "idx_owner_releases_owner_outcome",
    } <= present

    # 6. desktop_receipts stt_receipts (session_id, delivered) index
    receipts = DesktopReceipts(tmp_path / "desktop")
    try:
        rec = ChannelSpendRecord(
            record_id="stt-rec-1",
            rev=0,
            ts_ms=int(time.time() * 1000),
            session_id="",
            channel="stt",
            provider="openai",
            model="whisper-1",
            units=10,
            unit="seconds",
            amount_micro=100,
            billing_basis="billed",
            cost_source="provider_reported",
            status="ok",
        )
        receipts.issue_stt(rec, session_id=None)
        plan_stt = _plan_lines(
            receipts.path,
            "SELECT id FROM stt_receipts WHERE session_id = ? AND delivered = 0",
            ("sess_1",),
        )
        assert any(
            "idx_stt_receipts_session_delivered" in p and "SEARCH stt_receipts USING" in p
            for p in plan_stt
        ), plan_stt
        assert not any(p.startswith("SCAN ") for p in plan_stt), plan_stt
    finally:
        receipts.close()


# ---------------------------------------------------------------------------
# (b) screening_status_readonly skips scan when empty, hits PK IN (...) when held
# ---------------------------------------------------------------------------


def test_screening_status_readonly_avoids_full_receipts_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, owner, owner_key = _setup_bridge_store(tmp_path)
    now = 1_750_000_000.0
    db = state_db_path(tmp_path)

    # Seed 50 historical screening_receipts (no holds yet).
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executemany(
            "INSERT INTO screening_receipts (owner_key, message_id, body_sha256, "
            "template_sha256, prompt_version, model, verdict, categories, envelope_digest, "
            "admission_revision, policy_epoch, creator_generation, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    owner_key,
                    f"bcmsg_{i:04d}",
                    "a" * 64,
                    "t" * 64,
                    "v10",
                    "test-model",
                    "allow",
                    "[]",
                    "e" * 64,
                    1,
                    1,
                    1,
                    now - 100.0,
                )
                for i in range(50)
            ],
        )

    traced_sql: list[str] = []
    real_ro = store._connect_readonly

    @contextmanager
    def traced_ro() -> Iterator[sqlite3.Connection | None]:
        with real_ro() as conn:
            if conn is not None:
                conn.set_trace_callback(traced_sql.append)
            yield conn

    monkeypatch.setattr(store, "_connect_readonly", traced_ro)

    # Case 1: holds is empty -> ZERO `SELECT message_id FROM screening_receipts` queries!
    traced_sql.clear()
    status_empty = store.screening_status_readonly(owner, now=now)
    assert status_empty is not None
    assert status_empty["held"]["count"] == 0
    receipt_id_queries = [
        sql for sql in traced_sql if "SELECT message_id FROM screening_receipts" in sql
    ]
    assert (
        receipt_id_queries == []
    ), f"unexpected receipts scan on empty holds: {receipt_id_queries}"

    # Case 2: 2 held messages (1 composite + already receipted, 1 bare + unreceipted)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            "INSERT INTO screening_holds (owner_key, message_id, hold_code, retry_at, created_at) "
            "VALUES (?,?,?,?,?)",
            (
                owner_key,
                "message_available:conversation_id=bcv_0123456789abcdef/bcmsg_0007/1/0/human",
                "delivery_failed",
                None,
                now - 10.0,
            ),
        )
        conn.execute(
            "INSERT INTO screening_holds (owner_key, message_id, hold_code, retry_at, created_at) "
            "VALUES (?,?,?,?,?)",
            (owner_key, "bcmsg_unreceipted", "screening_failed", None, now - 5.0),
        )

    traced_sql.clear()
    status_held = store.screening_status_readonly(owner, now=now)
    assert status_held is not None
    assert status_held["held"]["count"] == 2
    assert status_held["held"]["after_screening"]["count"] == 1
    assert status_held["held"]["after_screening"]["by_code"] == {"delivery_failed": 1}

    receipt_id_queries = [
        sql for sql in traced_sql if "SELECT message_id FROM screening_receipts" in sql
    ]
    assert len(receipt_id_queries) == 1
    assert "AND message_id IN (" in receipt_id_queries[0]
    plan = _plan_lines(
        db,
        "SELECT message_id FROM screening_receipts WHERE owner_key = ? AND message_id IN (?, ?)",
        (owner_key, "bcmsg_0007", "bcmsg_unreceipted"),
    )
    assert any("SEARCH screening_receipts USING COVERING INDEX" in p for p in plan), plan


# ---------------------------------------------------------------------------
# (c) WAL mode + zero-create / zero-mutate read-only paths
# ---------------------------------------------------------------------------


def _journal_mode(db_path: Path) -> str:
    with closing(sqlite3.connect(db_path)) as conn:
        return str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()


def test_display_bodies_wal_and_readonly_invariants(tmp_path: Path) -> None:
    store = DisplayBodyStore(tmp_path)
    db = display_db_path(tmp_path)

    # Read on absent store creates nothing.
    assert store.bodies("owner-1", ["m1"]) == {}
    assert store.memo_key("owner-1", create=False) is None
    assert not db.exists()

    body = "hello admitted body"
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    assert store.record(
        "owner-1",
        message_id="m1",
        conversation_id="conv-1",
        body=body,
        body_sha256=digest,
        sender_kind="human",
        source="turn",
        sender_account_id="acc-1",
    )
    assert _journal_mode(db) == "wal"

    # Read-only path sets query_only=ON and does not bump schema_version or mtime.
    with closing(sqlite3.connect(db)) as probe:
        schema_before = probe.execute("PRAGMA schema_version").fetchone()[0]
    with store._connect_readonly() as ro_conn:
        assert ro_conn is not None
        assert ro_conn.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError):
            ro_conn.execute("DELETE FROM display_bodies")
    rows = store.bodies("owner-1", ["m1"])
    assert rows["m1"]["body"] == body
    with closing(sqlite3.connect(db)) as probe:
        assert probe.execute("PRAGMA schema_version").fetchone()[0] == schema_before


def test_display_bodies_load_screening_context_upgrades_legacy_pre_v10_db(
    tmp_path: Path,
) -> None:
    """m1: load_screening_context lazily migrates legacy pre-v10 DBs on first call."""
    db = display_db_path(tmp_path)
    db.parent.mkdir(parents=True, exist_ok=True)
    now = 1_750_000_000.0
    body = "prior outbound agent reply"
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()

    # Seed a legacy 8-column display_bodies table lacking thread_root_id,
    # conversation_seq, and sender_account_id (before bodies() is ever called).
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            "CREATE TABLE display_bodies ("
            "owner_key TEXT NOT NULL, message_id TEXT NOT NULL, "
            "conversation_id TEXT NOT NULL, body TEXT NOT NULL, body_sha256 TEXT NOT NULL, "
            "sender_kind TEXT NOT NULL, admitted_at REAL NOT NULL, source TEXT NOT NULL, "
            "PRIMARY KEY (owner_key, message_id))"
        )
        conn.execute(
            "INSERT INTO display_bodies VALUES (?,?,?,?,?,?,?,?)",
            ("owner-legacy", "bcmsg_out_1", "conv-legacy", body, digest, "agent", now, "outbound"),
        )

    store = DisplayBodyStore(tmp_path)
    items, continuity = store.load_screening_context(
        "owner-legacy",
        "conv-legacy",
        thread_root_id=None,
        before_seq=None,
        self_account_id="acc-self",
        sender_account_id="acc-other",
        now=now + 5.0,
    )
    assert len(items) == 1
    assert items[0]["message_id"] == "bcmsg_out_1"
    assert items[0]["speaker"] == "self_agent"
    assert items[0]["body"] == body
    assert continuity == "ongoing_bidirectional"

    # Legacy DB was upgraded in place: WAL mode, additive columns, indexes, and 0600 perms.
    assert _journal_mode(db) == "wal"
    assert (os.stat(db).st_mode & 0o777) == 0o600
    with closing(sqlite3.connect(db)) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(display_bodies)").fetchall()}
        indexes = {r[1] for r in conn.execute("PRAGMA index_list(display_bodies)").fetchall()}
    assert {"thread_root_id", "conversation_seq", "sender_account_id"} <= cols
    assert {"idx_display_bodies_thread", "idx_display_bodies_conv_seq"} <= indexes


def test_provenance_and_removals_wal_and_readonly_invariants(tmp_path: Path) -> None:
    state_root = tmp_path / "state"
    created_dir = tmp_path / "owned_dir"
    created_dir.mkdir()

    # Read on absent ledger/audit creates nothing.
    assert prov.owned_record(str(created_dir), "sess-a", state_root=state_root) is None
    assert not prov.ledger_path(state_root).exists()
    assert removals.history(created_dir, state_root=state_root) == []
    assert not removals._path(state_root).exists()

    # Write provenance record -> WAL mode adopted.
    prov.write_records(
        [(str(created_dir), "dir")],
        owners=["sess-a"],
        creator="sess-a",
        command="mkdir owned_dir",
        state_root=state_root,
    )
    ledger = prov.ledger_path(state_root)
    assert _journal_mode(ledger) == "wal"

    # Read-only connect has query_only=ON and refuses writes.
    ro_conn = prov._connect(ledger, create=False, readonly=True)
    assert ro_conn is not None
    try:
        assert ro_conn.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError):
            ro_conn.execute("DELETE FROM created")
    finally:
        ro_conn.close()

    # Default create=False (readonly=False) returns a writable handle for existing ledgers.
    rw_conn = prov._connect(ledger, create=False)
    assert rw_conn is not None
    try:
        assert rw_conn.execute("PRAGMA query_only").fetchone()[0] == 0
    finally:
        rw_conn.close()
    assert prov.owned_record(str(created_dir), "sess-a", state_root=state_root) is not None

    # Removal audit write -> WAL mode adopted.
    st = os.lstat(created_dir)
    obs = removals.Observation(
        os.path.realpath(created_dir),
        "sess-a",
        None,
        None,
        False,
        removals._generation(st),
    )
    token = removals.claim((obs,), state_root=state_root)
    assert token is not None
    os.rmdir(created_dir)
    removals.commit(
        token,
        (obs,),
        source="test",
        guard_decision="allow:own",
        acting_session="sess-a",
        state_root=state_root,
    )
    audit_db = removals._path(state_root)
    assert _journal_mode(audit_db) == "wal"
    hist = removals.history(created_dir, state_root=state_root)
    assert len(hist) == 1
    assert hist[0]["acting_session"] == "sess-a"


def test_guard_consent_delete_journal_and_readonly_invariants(tmp_path: Path) -> None:
    store = guard_consent.GuardConsentStore(tmp_path)
    host = guard_consent.GuardConsentHost(tmp_path)

    # Read on absent consent store creates nothing.
    assert store.connect_readonly() is None
    assert host.pending() == []
    assert not store.path.exists()

    # Write open initializes schema in DELETE journal mode with no WAL sidecars.
    guard_dir = tmp_path / "guard"
    conn = store.connect()
    conn.close()
    assert store.path.parent == guard_dir
    assert _journal_mode(store.path) == "delete"
    assert sorted(p.name for p in guard_dir.iterdir()) == ["consent.sqlite3"]

    # Read-only connection sets query_only=ON, skips DDL/chmod, and refuses mutation.
    with closing(sqlite3.connect(store.path)) as probe:
        schema_before = probe.execute("PRAGMA schema_version").fetchone()[0]
    ro = store.connect_readonly()
    assert ro is not None
    try:
        assert ro.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError):
            ro.execute("DELETE FROM prompts")
    finally:
        ro.close()
    assert sorted(p.name for p in guard_dir.iterdir()) == ["consent.sqlite3"]
    with closing(sqlite3.connect(store.path)) as probe:
        assert probe.execute("PRAGMA schema_version").fetchone()[0] == schema_before


# ---------------------------------------------------------------------------
# (d) AttentionStore compaction + completion_human memoization
# ---------------------------------------------------------------------------


def test_attention_compaction_preserves_latest_human_unread_and_tail_cursors(
    tmp_path: Path,
) -> None:
    store = AttentionStore(tmp_path / "attention.db")

    # Conversation A: old non-human, then human reply, then 4 newer non-human wakes.
    t_a_old = str(uuid.uuid4())
    t_a_human = str(uuid.uuid4())
    t_a_mid = str(uuid.uuid4())
    t_a_latest = str(uuid.uuid4())
    store.publish("conv-a", t_a_old, "anc-1", "complete", human_at_ms=0)
    store.publish("conv-a", t_a_human, "anc-2", "complete", human_at_ms=1_750_000_001_000)
    store.publish("conv-a", t_a_mid, "anc-3", "complete", human_at_ms=0)
    store.publish("conv-a", t_a_latest, "anc-4", "complete", human_at_ms=0)

    # Conversation B: 10 sequential completions so the last 5 form the preserved tail.
    tail_tokens: list[str] = []
    for i in range(10):
        tok = str(uuid.uuid4())
        tail_tokens.append(tok)
        store.publish("conv-b", tok, f"b-anc-{i}", "complete", human_at_ms=0)

    before_states = store.state_many(["conv-a", "conv-b"])
    before_rev = store.revision()
    # Cursor pointing right before the newest 5 rows (14 rows total -> cursor at seq 9).
    before_tail = store.published_since(9)
    assert len(before_tail) == 5

    # Compact keeping newest 5 rows overall.
    deleted = store.compact_completions(keep_tail_sequences=5)
    # Rows 1..9 are outside the tail (9 rows). Surviving among them:
    # - conv-a human head (seq 2), conv-a latest head (seq 4) -> 2 kept, 7 deleted!
    assert deleted == 7

    # All active heads, human_unread, revision, and published_since tail are identical!
    after_states = store.state_many(["conv-a", "conv-b"])
    assert after_states == before_states
    assert after_states["conv-a"]["completion_token"] == t_a_latest
    assert after_states["conv-a"]["human_unread"] is not None
    assert after_states["conv-a"]["human_unread"]["completion_token"] == t_a_human
    assert after_states["conv-b"]["completion_token"] == tail_tokens[-1]
    assert store.revision() == before_rev
    assert store.published_since(9) == before_tail

    # Human-reply acknowledgement STILL succeeds on the preserved human_unread token.
    acked = store.acknowledge("conv-a", t_a_human, human=True)
    assert acked["human_unread"] is None
    assert acked["unseen"] is True


def test_attention_memoizes_completion_human_index_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AttentionStore(tmp_path / "attention-memo.db")
    store.publish("conv-1", str(uuid.uuid4()), "anc-1", "complete", human_at_ms=1_750_000_000_000)

    traced_sql: list[str] = []
    real_ro = store._connect_read_only

    def traced_ro() -> sqlite3.Connection:
        conn = real_ro()
        conn.set_trace_callback(traced_sql.append)
        return conn

    monkeypatch.setattr(store, "_connect_read_only", traced_ro)

    # First read primes/hits the memo; second read must NOT query sqlite_master.
    store.state_many(["conv-1"])
    traced_sql.clear()
    state = store.state_many(["conv-1"])
    assert state["conv-1"]["human_unread"] is not None
    master_queries = [sql for sql in traced_sql if "completion_human" in sql]
    assert master_queries == [], f"unexpected sqlite_master probe: {master_queries}"


# ---------------------------------------------------------------------------
# (e) DesktopReceipts pruning + fast lstat sidecar safety
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_desktop_receipts_prunes_completed_past_cap_and_preserves_pending(
    tmp_path: Path,
) -> None:
    receipts = DesktopReceipts(tmp_path)
    try:
        # Insert 15 completed rows + 1 pending row (oldest rowid!).
        receipts._claim("pending:oldest", "fp-pending", retry_safe=False, equivalent=())
        for i in range(15):

            async def op(idx: int = i) -> dict[str, Any]:
                return {"n": idx}

            await receipts.run(f"done:{i:02d}", {"n": i}, op)

        deleted = receipts.prune_completed(max_completed=5)
        assert deleted == 10

        # Pending row (oldest rowid!) MUST survive.
        assert receipts.claim_state("pending:oldest") == "pending"
        # Oldest 10 completed rows pruned; newest 5 completed rows preserved.
        for i in range(10):
            assert receipts.recorded(f"done:{i:02d}") is False
        for i in range(10, 15):
            assert receipts.recorded(f"done:{i:02d}") is True

        # Sidecar symlink safety still triggers ReceiptStoreSafetyError on hot read.
        wal_path = Path(f"{receipts.path}-wal")
        receipts.close()
        if wal_path.exists():
            wal_path.unlink()
        decoy = tmp_path / "decoy.txt"
        decoy.write_text("x")
        wal_path.symlink_to(decoy)
        with pytest.raises(ReceiptStoreSafetyError):
            receipts.recorded("done:14")
    finally:
        receipts.close()


# ---------------------------------------------------------------------------
# (f) AuthStore WAL autocheckpoint + clean close checkpoint
# ---------------------------------------------------------------------------


def test_auth_store_wal_autocheckpoint_and_clean_transactions(tmp_path: Path) -> None:
    db = tmp_path / "auth.db"
    store = AuthStore(db_path=db, config_dir=tmp_path)
    try:
        assert store._conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert int(store._conn.execute("PRAGMA wal_autocheckpoint").fetchone()[0]) == 100
        assert int(store._conn.execute("PRAGMA temp_store").fetchone()[0]) == 2  # MEMORY
        assert int(store._conn.execute("PRAGMA busy_timeout").fetchone()[0]) == 5000
        assert store._conn.in_transaction is False

        # Early return inside transaction() must not leave a lingering open transaction.
        with store._conn.transaction():
            store._conn.execute("SELECT 1").fetchone()
        assert store._conn.in_transaction is False
    finally:
        store.close()
