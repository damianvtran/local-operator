"""The audit hash chain: appending verifies, editing breaks it detectably.

Design §12. The claim is tamper-EVIDENT, not tamper-proof — whoever owns the
file can still delete the whole thing — so what these prove is the narrower and
achievable property: an attacker cannot silently EDIT history. Either the chain
verifies, or it reports the first entry that does not.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from local_operator.secrets.store import SecretStore


def test_every_operation_appends_an_entry(store: SecretStore) -> None:
    store.set("TOKEN", b"value")
    store.get("TOKEN")
    store.update("TOKEN", b"new-value")
    store.get("TOKEN")
    store.delete("TOKEN")

    events = [entry.event for entry in store.audit_entries()]
    assert events == ["set", "get", "update", "get", "delete"]


def test_an_intact_chain_verifies(store: SecretStore) -> None:
    for index in range(10):
        store.set(f"SECRET_{index}", b"value")
        store.get(f"SECRET_{index}")

    ok, position, message = store.verify_audit()
    assert ok, message
    assert position is None
    assert message == "audit chain intact"


def test_an_empty_chain_verifies(store: SecretStore) -> None:
    ok, position, _ = store.verify_audit()
    assert ok and position is None


def test_no_entry_ever_records_a_value(store: SecretStore) -> None:
    """The audit log must not become the leak it exists to detect."""
    store.set("TOKEN", b"super-secret-value")
    store.get("TOKEN")
    for entry in store.audit_entries():
        assert "super-secret-value" not in repr(entry)
        assert entry.secret_id is not None
        assert "TOKEN" not in repr(entry), "the audit log records ids, not names"


def test_editing_an_entry_in_place_breaks_the_chain(store: SecretStore) -> None:
    """The attack: rewrite a retrieval you made to look like something else."""
    store.set("TOKEN", b"value")
    for _ in range(4):
        store.get("TOKEN")

    with sqlite3.connect(store.path) as connection:
        connection.execute(
            "UPDATE audit SET event = 'describe' WHERE rowid = "
            "(SELECT rowid FROM audit ORDER BY rowid LIMIT 1 OFFSET 2)"
        )

    ok, position, message = store.verify_audit()
    assert not ok
    assert position == 3
    assert "edited after it was written" in message


def test_deleting_a_middle_entry_breaks_the_chain(store: SecretStore) -> None:
    """The other attack: remove the retrieval entirely.

    ``prev_hash`` of the following entry no longer matches, so the gap is
    reported at the entry that now sits where the deleted one used to link.
    """
    store.set("TOKEN", b"value")
    for _ in range(4):
        store.get("TOKEN")

    with sqlite3.connect(store.path) as connection:
        connection.execute(
            "DELETE FROM audit WHERE rowid = "
            "(SELECT rowid FROM audit ORDER BY rowid LIMIT 1 OFFSET 2)"
        )

    ok, position, message = store.verify_audit()
    assert not ok
    assert position == 3
    assert "removed or reordered" in message


def test_reordering_entries_breaks_the_chain(store: SecretStore) -> None:
    store.set("ALPHA", b"value")
    store.set("BETA", b"value")
    store.get("ALPHA")

    with sqlite3.connect(store.path) as connection:
        rows = connection.execute("SELECT rowid, ts FROM audit ORDER BY rowid").fetchall()
        # Swap the timestamps of entries 1 and 2, which is enough to change the
        # canonical row bytes without touching the hashes.
        connection.execute("UPDATE audit SET ts = ? WHERE rowid = ?", (rows[1][1], rows[0][0]))
        connection.execute("UPDATE audit SET ts = ? WHERE rowid = ?", (rows[0][1], rows[1][0]))

    ok, position, _ = store.verify_audit()
    assert not ok
    assert position == 1


def test_appending_a_forged_entry_breaks_the_chain(store: SecretStore) -> None:
    """An attacker cannot append plausible history without the chain state.

    They CAN compute a correct hash if they read the previous row — the chain
    is not a MAC and §12 does not claim it is. What this pins is that a naive
    insert, which is what an attacker scripting sqlite3 actually does, is
    detected.
    """
    store.set("TOKEN", b"value")

    with sqlite3.connect(store.path) as connection:
        connection.execute(
            "INSERT INTO audit(ts, event, secret_id, session_id, pid, exe, outcome,"
            " prev_hash, hash) VALUES(?, 'get', 'x', NULL, 1, NULL, 'ok', ?, ?)",
            (1.0, b"\x00" * 32, b"\x11" * 32),
        )

    ok, position, message = store.verify_audit()
    assert not ok
    assert position == 2
    assert "removed or reordered" in message


def test_the_chain_survives_a_reopen(store: SecretStore) -> None:
    """The chain is state on disk, not in the object; a new process continues it."""
    store.set("TOKEN", b"value")
    reopened = SecretStore(store._master_key, base=store.path.parent.parent)
    reopened.get("TOKEN")
    reopened.get("TOKEN")

    ok, _, message = reopened.verify_audit()
    assert ok, message
    assert len(reopened.audit_entries()) == 3


def test_a_rotation_is_recorded(store: SecretStore) -> None:
    from local_operator.secrets.crypto import generate_master_key

    store.set("TOKEN", b"value")
    store.rotate(generate_master_key())

    assert "rotate" in [entry.event for entry in store.audit_entries()]
    ok, _, message = store.verify_audit()
    assert ok, message


def test_entries_limit_reads_newest_in_oldest_first_order(store: SecretStore) -> None:
    """``audit.entries(limit=N)`` fetches via SQL DESC LIMIT and reverses to oldest-first."""
    store.set("A", b"1")
    store.get("A")
    store.update("A", b"2")
    store.get("A")
    store.delete("A")

    all_events = [entry.event for entry in store.audit_entries()]
    assert all_events == ["set", "get", "update", "get", "delete"]
    assert [entry.event for entry in store.audit_entries(limit=3)] == ["update", "get", "delete"]
    assert [entry.event for entry in store.audit_entries(limit=1)] == ["delete"]
    assert store.audit_entries(limit=0) == []


def test_streaming_verify_handles_multiple_batches(store: SecretStore) -> None:
    """Streaming verification walks >2,500 rows across multiple fetchmany batches."""
    from contextlib import closing

    from local_operator.secrets import audit

    with closing(sqlite3.connect(store.path, isolation_level=None)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        for idx in range(2505):
            audit.append(
                conn,
                event="get",
                ts=1_700_000_000.0 + idx,
                outcome="ok",
                secret_id=f"sec-{idx % 10}",
            )
        conn.execute("COMMIT")

    ok, position, message = store.verify_audit()
    assert ok, message
    assert position is None
    assert len(store.audit_entries(limit=5)) == 5


def test_checkpoint_rotation_archives_prunes_and_preserves_tamper_evidence(
    store: SecretStore,
) -> None:
    """Rotating old rows creates a 0600 archive, anchors meta, keeps verify green,
    and still detects tampering with either remaining rows or the anchor hash."""
    import gzip
    import json
    import os
    import stat
    from contextlib import closing

    from local_operator.secrets import audit

    now = 1_800_000_000.0
    old_ts = now - 45 * 86400.0
    hot_ts = now - 5 * 86400.0

    with closing(sqlite3.connect(store.path, isolation_level=None)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        for i in range(40):
            audit.append(
                conn,
                event="deny:key",
                ts=old_ts + i,
                outcome="deny",
                pid=1234,
            )
        for i in range(10):
            audit.append(
                conn,
                event="get",
                ts=hot_ts + i,
                outcome="ok",
                secret_id=f"hot-{i}",
            )
        conn.execute("COMMIT")

    # Below min_rows threshold (default 1000) on a tiny DB -> no churn.
    noop = store.rotate_audit_checkpoint(now=now)
    assert noop.archived_rows == 0
    assert noop.archive_path is None

    # Rotate with explicit min_rows=10 -> archives the 40 old rows, keeps 10 hot rows.
    res = store.rotate_audit_checkpoint(now=now, min_rows=10)
    assert res.archived_rows == 40
    assert res.archive_path is not None and res.archive_path.exists()
    assert stat.S_IMODE(os.lstat(res.archive_path).st_mode) == 0o600

    # Decompress archive (handles both 3.14 .zst and 3.12 .gz) and verify 40 valid JSONL rows.
    raw_bytes = res.archive_path.read_bytes()
    if res.archive_path.suffix == ".zst":
        from compression import zstd  # pyright: ignore[reportMissingImports]

        text = zstd.decompress(raw_bytes).decode("utf-8")
    else:
        text = gzip.decompress(raw_bytes).decode("utf-8")
    archived = [json.loads(line) for line in text.splitlines() if line.strip()]
    assert len(archived) == 40
    assert archived[0]["event"] == "deny:key"

    # Remaining hot chain still verifies cleanly, and new appends continue chaining!
    assert len(store.audit_entries()) == 10
    ok, pos, msg = store.verify_audit()
    assert ok and pos is None, msg

    store.set("POST_ROTATE", b"secret-after-rotation")
    ok, pos, msg = store.verify_audit()
    assert ok and pos is None, msg
    assert len(store.audit_entries()) == 11

    # Tampering with a post-rotation row MUST still fail verification.
    with closing(sqlite3.connect(store.path)) as conn:
        orig_event = conn.execute(
            "SELECT event FROM audit ORDER BY rowid LIMIT 1 OFFSET 2"
        ).fetchone()[0]
        conn.execute(
            "UPDATE audit SET event = 'tampered' WHERE rowid = "
            "(SELECT rowid FROM audit ORDER BY rowid LIMIT 1 OFFSET 2)"
        )
        conn.commit()
    ok, pos, msg = store.verify_audit()
    assert not ok and pos == 3 and "edited after it was written" in msg

    # Restore that row, then tamper with meta['audit_anchor_hash'] -> MUST fail at entry 1!
    with closing(sqlite3.connect(store.path)) as conn:
        conn.execute(
            "UPDATE audit SET event = ? WHERE rowid = "
            "(SELECT rowid FROM audit ORDER BY rowid LIMIT 1 OFFSET 2)",
            (orig_event,),
        )
        anchor = bytes(
            conn.execute(
                "SELECT v FROM meta WHERE k = ?", (audit.AUDIT_ANCHOR_HASH_KEY,)
            ).fetchone()[0]
        )
        flipped = bytes([anchor[0] ^ 0xFF]) + anchor[1:]
        conn.execute(
            "UPDATE meta SET v = ? WHERE k = ?",
            (flipped, audit.AUDIT_ANCHOR_HASH_KEY),
        )
        conn.commit()
    ok, pos, msg = store.verify_audit()
    assert not ok and pos == 1 and "removed or reordered" in msg

    # Corrupt anchor length -> fails closed as corrupt anchor.
    with closing(sqlite3.connect(store.path)) as conn:
        conn.execute(
            "UPDATE meta SET v = ? WHERE k = ?",
            (b"short", audit.AUDIT_ANCHOR_HASH_KEY),
        )
        conn.commit()
    ok, pos, msg = store.verify_audit()
    assert not ok and pos == 1 and "corrupt" in msg


def test_rotating_all_rows_and_appending_afterwards_chains_from_anchor(
    store: SecretStore,
) -> None:
    """When every row is older than 30d and rotated out, the next append chains from the anchor."""
    from contextlib import closing

    from local_operator.secrets import audit

    now = 1_800_000_000.0
    old_ts = now - 60 * 86400.0
    with closing(sqlite3.connect(store.path, isolation_level=None)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        for i in range(15):
            audit.append(conn, event="get", ts=old_ts + i, outcome="ok", secret_id="s")
        conn.execute("COMMIT")

    res = store.rotate_audit_checkpoint(now=now, min_rows=10)
    assert res.archived_rows == 15
    assert store.audit_entries() == []
    assert store.verify_audit()[0] is True

    # Appending after empty hot table chains from meta['audit_anchor_hash'] (not GENESIS).
    store.set("AFTER_EMPTY", b"v")
    assert len(store.audit_entries()) == 1
    assert store.verify_audit() == (True, None, "audit chain intact")


def test_checkpoint_rotation_handles_non_monotonic_ts_and_sweeps_90d_archives(
    store: SecretStore,
) -> None:
    """Out-of-order timestamps never create a middle hole; >90d archives are swept."""
    import os
    from contextlib import closing

    from local_operator.secrets import audit

    now = 1_800_000_000.0
    old_ts = now - 50 * 86400.0
    hot_ts = now - 2 * 86400.0
    with closing(sqlite3.connect(store.path, isolation_level=None)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        for i in range(12):
            audit.append(conn, event="get", ts=old_ts + i, outcome="ok")
        # Hot row arrives, followed by a clock-skewed older row -> prefix cut stops BEFORE hot row!
        audit.append(conn, event="set", ts=hot_ts, outcome="ok")
        audit.append(conn, event="get", ts=old_ts + 999, outcome="ok")
        conn.execute("COMMIT")

    # Seed one >90d archive and one fresh archive beside store.db.
    secrets_dir = store.path.parent
    ancient_archive = secrets_dir / "audit-archive-202501.jsonl.zst"
    recent_archive = secrets_dir / "audit-archive-202612.jsonl.gz"
    unrelated = secrets_dir / "keep-me.txt"
    for p in (ancient_archive, recent_archive, unrelated):
        p.write_bytes(b"x")
    os.utime(ancient_archive, (now - 100 * 86400.0, now - 100 * 86400.0))
    os.utime(recent_archive, (now - 10 * 86400.0, now - 10 * 86400.0))
    os.utime(unrelated, (now - 200 * 86400.0, now - 200 * 86400.0))

    res = store.rotate_audit_checkpoint(now=now, min_rows=5)
    assert res.archived_rows == 12
    assert res.swept_archives == 1
    assert not ancient_archive.exists()
    assert recent_archive.exists()
    assert unrelated.exists()
    assert len(store.audit_entries()) == 2
    assert store.verify_audit() == (True, None, "audit chain intact")


def test_broker_coalesces_identical_denials_within_60s_and_never_suppresses_grants(
    store: SecretStore, monkeypatch
) -> None:
    """Identical broker denials within 60s coalesce; grants and distinct keys never coalesce."""
    from local_operator.secrets import broker as broker_mod
    from local_operator.secrets.broker import DENIAL_COALESCE_WINDOW_S, SecretBroker
    from local_operator.secrets.peer import ProcessIdentity

    base = store.path.parent.parent
    b = SecretBroker(base=base, key_provider=lambda: store._master_key)
    monkeypatch.setattr(broker_mod, "executable_path", lambda _pid: "/usr/bin/poll-client")

    fake_clock = [1000.0]
    monkeypatch.setattr(broker_mod.time, "monotonic", lambda: fake_clock[0])

    peer_a = ProcessIdentity(pid=4242, start_time=1)
    peer_b = ProcessIdentity(pid=4243, start_time=1)

    # 100 identical deny:key calls from peer_a inside 60s -> only 1 row written!
    for _ in range(100):
        b._audit_denial(peer_a, "key", "not authorized")
        fake_clock[0] += 0.2

    # Distinct operation, distinct pid, and non-denial allow grants MUST NOT be suppressed!
    b._audit_denial(peer_a, "retrieve", "not authorized")
    b._audit_denial(peer_b, "key", "not authorized")
    b._audit(peer_a, "key", "allow")
    b._audit(peer_a, "key", "allow")

    rows = store.audit_entries()
    assert [(r.event, r.outcome, r.pid) for r in rows] == [
        ("deny:key", "deny", 4242),
        ("deny:retrieve", "deny", 4242),
        ("deny:key", "deny", 4243),
        ("key", "allow", 4242),
        ("key", "allow", 4242),
    ]

    # Advance past 60s -> next deny:key writes summary with (+99 coalesced)!
    fake_clock[0] = 1000.0 + DENIAL_COALESCE_WINDOW_S + 1.0
    b._audit_denial(peer_a, "key", "not authorized")
    latest = store.audit_entries()[-1]
    assert latest.event == "deny:key"
    assert latest.outcome == "deny (+99 coalesced)"

    # Additional repeats within new window flush on shutdown via flush_coalesced_denials().
    b._audit_denial(peer_a, "key", "not authorized")
    b._audit_denial(peer_a, "key", "not authorized")
    assert b.flush_coalesced_denials() == 1
    assert store.audit_entries()[-1].outcome == "deny (+2 coalesced)"
    assert store.verify_audit() == (True, None, "audit chain intact")


def test_checkpoint_rotation_refuses_tampered_prefix_and_preserves_evidence(
    store: SecretStore,
) -> None:
    """rotate_checkpoint must verify the archived prefix hash chain and fail closed
    on tampering so automatic 24h rotation can never launder a broken audit log green."""
    import os
    from contextlib import closing

    from local_operator.secrets import audit

    now = 1_800_000_000.0
    old_ts = now - 45 * 86400.0
    hot_ts = now - 5 * 86400.0

    with closing(sqlite3.connect(store.path, isolation_level=None)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        for i in range(40):
            audit.append(
                conn,
                event="get",
                ts=old_ts + i,
                outcome="ok",
                secret_id=f"old-{i}",
            )
        for i in range(10):
            audit.append(
                conn,
                event="get",
                ts=hot_ts + i,
                outcome="ok",
                secret_id=f"hot-{i}",
            )
        conn.execute("COMMIT")

    # Seed an >90d archive beside store.db: tamper refusal must not sweep evidence either.
    secrets_dir = store.path.parent
    prior_archive = secrets_dir / "audit-archive-202501.jsonl.gz"
    prior_archive.write_bytes(b"prior-forensic-archive")
    os.utime(prior_archive, (now - 100 * 86400.0, now - 100 * 86400.0))

    # Tamper old row 10 in place (inside the >30d prefix about to be rotated).
    with closing(sqlite3.connect(store.path)) as conn:
        conn.execute("UPDATE audit SET event = 'ATTACKER_EDITED' WHERE rowid = 10")
        conn.commit()

    res = store.rotate_audit_checkpoint(now=now, min_rows=10)
    assert res == audit.AuditRotationResult(
        archived_rows=0,
        archive_path=None,
        vacuumed=False,
        swept_archives=0,
    )

    # SQLite audit rows, meta anchor, and existing archive must remain untouched,
    # with zero leftover .tmp files.
    assert len(store.audit_entries()) == 50
    with closing(sqlite3.connect(store.path)) as conn:
        anchor_row = conn.execute(
            "SELECT v FROM meta WHERE k = ?", (audit.AUDIT_ANCHOR_HASH_KEY,)
        ).fetchone()
    assert anchor_row is None
    assert prior_archive.exists()
    assert not list(secrets_dir.glob(".audit-archive.*.tmp"))
    assert [p.name for p in secrets_dir.glob("audit-archive-*.jsonl.*")] == [prior_archive.name]

    # verify_audit() MUST STILL report tamper at entry 10!
    ok, pos, msg = store.verify_audit()
    assert not ok
    assert pos == 10
    assert "edited after it was written" in msg

    # Also verify a corrupt checkpoint anchor in meta fails closed immediately.
    with closing(sqlite3.connect(store.path)) as conn:
        conn.execute(
            "INSERT INTO meta(k, v) VALUES(?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            (audit.AUDIT_ANCHOR_HASH_KEY, b"corrupt-short-anchor"),
        )
        conn.commit()
    corrupt_res = store.rotate_audit_checkpoint(now=now, min_rows=10)
    assert corrupt_res == audit.AuditRotationResult(
        archived_rows=0,
        archive_path=None,
        vacuumed=False,
        swept_archives=0,
    )
    assert len(store.audit_entries()) == 50


def test_rotation_allows_current_schema_version_and_refuses_future_schema(
    store: SecretStore,
) -> None:
    """Stores promoted to current ``SCHEMA_VERSION`` (v2 inbox) rotate; newer versions refuse."""
    from contextlib import closing

    from local_operator.secrets import audit
    from local_operator.secrets.store import SCHEMA_VERSION

    assert SCHEMA_VERSION >= 2
    now = 1_800_000_000.0
    old_ts = now - 45 * 86400.0
    hot_ts = now - 2 * 86400.0

    with closing(sqlite3.connect(store.path, isolation_level=None)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        for i in range(30):
            audit.append(conn, event="get", ts=old_ts + i, outcome="ok", secret_id=f"old-{i}")
        for i in range(20):
            audit.append(conn, event="get", ts=hot_ts + i, outcome="ok", secret_id=f"hot-{i}")
        conn.execute("COMMIT")

    # Future schema (SCHEMA_VERSION + 1) MUST refuse mutation at audit.rotate_checkpoint directly.
    with closing(sqlite3.connect(store.path, isolation_level=None)) as conn:
        conn.execute(
            "INSERT INTO meta(k, v) VALUES('schema_version', ?)"
            " ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            (str(SCHEMA_VERSION + 1).encode("ascii"),),
        )
        refused = audit.rotate_checkpoint(
            conn,
            store.path.parent,
            db_path=store.path,
            now=now,
            min_rows=10,
        )
    assert refused.archived_rows == 0
    assert refused.archive_path is None

    # Current SCHEMA_VERSION (v2 inbox promotion) MUST rotate cleanly and preserve chain validity.
    with closing(sqlite3.connect(store.path)) as conn:
        conn.execute(
            "UPDATE meta SET v = ? WHERE k = 'schema_version'",
            (str(SCHEMA_VERSION).encode("ascii"),),
        )
        conn.commit()
    assert len(store.audit_entries()) == 50
    rotated = store.rotate_audit_checkpoint(now=now, min_rows=10)
    assert rotated.archived_rows == 30
    assert rotated.archive_path is not None and rotated.archive_path.is_file()
    assert len(store.audit_entries()) == 20
    ok, bad_pos, _msg = store.verify_audit()
    assert ok and bad_pos is None


def test_rotate_checkpoint_truncates_wal_after_vacuum(
    store: SecretStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In WAL mode, rotate_checkpoint follows VACUUM with PRAGMA wal_checkpoint(TRUNCATE)
    so the -wal file shrinks back to zero on disk."""
    import shutil
    from collections import namedtuple
    from contextlib import closing

    from local_operator.secrets import audit

    now = 1_800_000_000.0
    old_ts = now - 45 * 86400.0
    hot_ts = now - 2 * 86400.0
    wal_path = Path(f"{store.path}-wal")

    DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: DiskUsage(10**11, 10**9, 10 * 1024**3))

    with closing(sqlite3.connect(store.path, isolation_level=None)) as conn:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() == "wal"
        conn.execute("PRAGMA busy_timeout=4321")
        conn.execute("PRAGMA wal_autocheckpoint=0")
        conn.execute("BEGIN IMMEDIATE")
        for i in range(400):
            audit.append(
                conn,
                event="get",
                ts=old_ts + i,
                outcome="ok",
                secret_id=f"old-{i:04d}-{'x' * 80}",
            )
        for i in range(10):
            audit.append(conn, event="get", ts=hot_ts + i, outcome="ok", secret_id=f"hot-{i}")
        conn.execute("COMMIT")
        assert wal_path.exists() and wal_path.stat().st_size > 0

        res = audit.rotate_checkpoint(
            conn,
            store.path.parent,
            db_path=store.path,
            now=now,
            min_rows=10,
            vacuum_min_freelist_bytes=1,
            vacuum_min_freelist_ratio=0.01,
        )
        assert res.archived_rows == 400
        assert res.vacuumed is True
        assert (not wal_path.exists()) or wal_path.stat().st_size == 0
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 4321

        # Non-blocking behind a pinning reader (must not stall for 4.3s busy_timeout).
        import time

        conn.execute("BEGIN IMMEDIATE")
        audit.append(conn, event="get", ts=hot_ts + 99, outcome="ok", secret_id="pin-row")
        conn.execute("COMMIT")
        with closing(sqlite3.connect(store.path, isolation_level=None)) as reader:
            reader.execute("BEGIN")
            reader.execute("SELECT COUNT(*) FROM audit").fetchone()
            t0 = time.monotonic()
            audit._truncate_wal_if_wal(conn)
            assert time.monotonic() - t0 < 1.0
            assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 4321
            reader.execute("ROLLBACK")

    assert store.verify_audit() == (True, None, "audit chain intact")
