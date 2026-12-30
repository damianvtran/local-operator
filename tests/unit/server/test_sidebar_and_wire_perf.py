"""Regression tests for Workstream B sidebar list acceleration & fast desktop slim wire projection.

Covers:
1. ``agent_avatar._build_index`` CSafeLoader + bounded per-manifest stat cache + FIFO safety.
2. ``AttentionStore.state_many`` / ``revision`` persistent RO connection + ``PRAGMA data_version``
   validation across in-process writes, external writes (including WAL reuse), inode
   replacement/deletion, mutation isolation, and bounded FD LRU.
3. ``DesktopSessions.list`` coalescing across differing ``status_stamps`` (preserving the
   pre-scan ``status_stamps`` race invariant), 1.5 s validated base-page cache hit/invalidation/
   bypass, and fast attachment binding without ``skills.manifest`` import.
4. ``_wire_state_of`` direct cached desktop slim projection: 100% byte-identical JSON parity with
   ``sync_wire_payload`` + ``slim_desktop_job_rows_in_place``, mutation isolation, weakref cache
   hygiene, and residual ``_MODEL_CATALOGUE_LINE_LIMIT`` trimming.
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import sqlite3
import subprocess
import sys
import threading
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import yaml

from local_operator import agent_avatar
from local_operator.harness.types import Usage
from local_operator.server.utils import desktop_sessions as ds_mod
from local_operator.server.utils.desktop_sessions import (
    DesktopSessions,
    _wire_state_of,
    _WireCapture,
    slim_desktop_job_rows_in_place,
)
from local_operator.session import attention as attn_mod
from local_operator.session.archived import set_archived
from local_operator.session.attention import AttentionStore, close_read_cache
from local_operator.session.frontend_state import (
    JOB_LAUNCH_IDS_FRAME_BUDGET_CHARS,
    JOB_LAUNCH_PROMPTS_FRAME_BUDGET_CHARS,
    FrontendSessionState,
    FrontendSync,
    FrontendUsage,
    JobState,
    _frame_line_bytes,
    _freeze_job,
    _FrozenUsage,
    sync_wire_payload,
)
from local_operator.session.list_signal import touch_session_list_epoch
from local_operator.session.session_tags import write_categories
from local_operator.session.temporary import CHANGES_NAME as TEMP_CHANGES_NAME
from local_operator.tui.sidebar_pins import set_pin


def _write_session(
    root: Path,
    sid: str,
    *,
    name: str = "Chat",
    user_text: str = "hello",
    assistant_text: str = "world",
) -> Path:
    sdir = root / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                "type": "session",
                "timestamp": "2026-12-01T10:00:00Z",
                "payload": {"id": sid, "name": name, "cwd": str(root)},
            }
        ),
        json.dumps(
            {
                "type": "message",
                "timestamp": "2026-12-01T10:00:01Z",
                "payload": {
                    "role": "user",
                    "content": [{"type": "text", "text": user_text}],
                },
            }
        ),
        json.dumps(
            {
                "type": "message",
                "timestamp": "2026-12-01T10:00:02Z",
                "payload": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": assistant_text}],
                },
            }
        ),
    ]
    (sdir / "transcript.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sdir


# ---------------------------------------------------------------------------
# 1. agent_avatar: CSafeLoader + stat cache + FIFO safety
# ---------------------------------------------------------------------------


def test_agent_avatar_build_index_uses_stat_cache_and_csafeloader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agents_dir = tmp_path / "agents"
    for idx in range(5):
        adir = agents_dir / f"agent-{idx}"
        adir.mkdir(parents=True)
        (adir / "agent.yml").write_text(
            yaml.safe_dump(
                {
                    "id": f"agent-{idx}",
                    "name": f"Agent {idx}",
                    "avatar": {
                        "sha256": f"{idx:064x}",
                        "mime": "image/png",
                        "filename": "avatar.png",
                    },
                }
            ),
            encoding="utf-8",
        )
    # Invalid YAML file must be tolerated without raising.
    bad_dir = agents_dir / "agent-bad"
    bad_dir.mkdir(parents=True)
    (bad_dir / "agent.yml").write_text(":::invalid: [yaml\n", encoding="utf-8")

    read_calls: list[Path] = []
    real_read = agent_avatar._read_manifest_text

    def spy_read(path: Path) -> str:
        read_calls.append(path)
        return real_read(path)

    monkeypatch.setattr(agent_avatar, "_read_manifest_text", spy_read)

    first = agent_avatar._build_index(agents_dir)
    assert len(first) == 5
    assert first["Agent 0"].agent_id == "agent-0"
    assert first["Agent 0"].avatar_sha256 == f"{0:064x}"
    assert len(read_calls) == 6

    # Second build with unchanged manifests reads ZERO files.
    read_calls.clear()
    second = agent_avatar._build_index(agents_dir)
    assert second == first
    assert read_calls == []

    # Atomic replace of one manifest re-reads ONLY that one manifest.
    target = agents_dir / "agent-2" / "agent.yml"
    staging = target.with_name(".agent.yml.tmp")
    staging.write_text(
        yaml.safe_dump(
            {
                "id": "agent-2",
                "name": "Agent 2 Renamed",
                "avatar": {
                    "sha256": "b" * 64,
                    "mime": "image/png",
                    "filename": "avatar.png",
                },
            }
        ),
        encoding="utf-8",
    )
    os.replace(staging, target)

    third = agent_avatar._build_index(agents_dir)
    assert read_calls == [target]
    assert "Agent 2" not in third
    assert third["Agent 2 Renamed"].avatar_sha256 == "b" * 64


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFOs only")
def test_agent_avatar_manifest_cache_never_caches_or_blocks_on_fifo(tmp_path: Path) -> None:
    agents_dir = tmp_path / "agents"
    adir = agents_dir / "fifo-agent"
    adir.mkdir(parents=True)
    manifest = adir / "agent.yml"
    manifest.write_text(
        yaml.safe_dump({"id": "fifo-agent", "name": "FifoBot"}),
        encoding="utf-8",
    )
    # Prime cache with regular file first.
    first = agent_avatar._build_index(agents_dir)
    assert "FifoBot" in first

    # Replace with a FIFO: must not hang and must drop stale cached entry.
    manifest.unlink()
    os.mkfifo(manifest)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(agent_avatar._build_index, agents_dir)
        try:
            second = future.result(timeout=2.0)
        finally:
            if not future.done():
                # Unblock any accidental blocking open so the test thread can exit.
                try:
                    fd = os.open(manifest, os.O_WRONLY | os.O_NONBLOCK)
                    os.close(fd)
                except OSError:
                    pass
    assert "FifoBot" not in second
    assert str(manifest) not in agent_avatar._manifest_cache


# ---------------------------------------------------------------------------
# 2. AttentionStore: targeted indexed per-identity cache + revision validation
# ---------------------------------------------------------------------------


def test_attention_state_many_caches_invalidates_and_isolates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not hasattr(AttentionStore, "_all_states_on")
    db_path = tmp_path / "attention.db"
    store = AttentionStore(db_path)
    try:
        tok_a = str(uuid.uuid4())
        tok_b = str(uuid.uuid4())
        tok_d = str(uuid.uuid4())
        store.publish("session/a", tok_a, "anc-a", "complete", human_at_ms=1_700_000_000_000)
        store.publish("session/b", tok_b, "anc-b", "complete")
        store.publish("session/d", tok_d, "anc-d", "complete")

        queried_batches: list[list[str]] = []
        real_states_on = AttentionStore._states_on

        def spy_states_on(
            conn: sqlite3.Connection, identities: list[str], **kwargs: Any
        ) -> dict[str, dict[str, Any]]:
            # Exclude write-path ``_state()`` reads (which pass current_schema=True).
            if not kwargs.get("current_schema"):
                queried_batches.append(list(identities))
            return real_states_on(conn, identities, **kwargs)

        monkeypatch.setattr(AttentionStore, "_states_on", staticmethod(spy_states_on))

        # Cold read queries ONLY the requested identities (never unrequested session/d).
        s1 = store.state_many(["session/a", "session/b", "session/missing"])
        assert queried_batches == [["session/a", "session/b", "session/missing"]]
        assert s1["session/a"]["unseen"] is True
        assert s1["session/a"]["human_unread"] is not None
        assert s1["session/missing"]["unseen"] is False

        # Repeat reads hit both positive states AND cached missing-ID None sentinels (0 queries).
        s2 = store.state_many(["session/a", "session/b", "session/missing"])
        s3, rev = store.state_many_and_revision(["session/a", "session/b", "session/missing"])
        rev_only = store.revision()
        assert len(queried_batches) == 1
        assert s2["session/a"] == s1["session/a"]
        assert s2["session/missing"] == s1["session/missing"]
        assert s3["session/a"] == s1["session/a"]
        assert rev == rev_only and rev[0] >= 3

        # Partial miss at the SAME revision queries ONLY the uncached IDs and merges them.
        s4 = store.state_many(["session/a", "session/missing", "session/d", "session/never"])
        assert queried_batches == [
            ["session/a", "session/b", "session/missing"],
            ["session/d", "session/never"],
        ]
        assert s4["session/d"]["unseen"] is True
        assert s4["session/never"]["unseen"] is False

        # All five (hits + cached None sentinels) now serve with 0 SQLite queries.
        _ = store.state_many(
            ["session/a", "session/b", "session/d", "session/missing", "session/never"]
        )
        assert len(queried_batches) == 2

        # Mutation isolation: caller mutations on cold OR warm results never poison cache.
        s1["session/a"]["unseen"] = False
        s2["session/a"]["unseen"] = False
        s2["session/a"]["revision"].append(999)
        s2["session/a"]["human_unread"]["kind"] = "tampered"
        fresh = store.state_many(["session/a"])
        assert len(queried_batches) == 2
        assert fresh["session/a"]["unseen"] is True
        assert len(fresh["session/a"]["revision"]) == 2
        assert fresh["session/a"]["human_unread"]["kind"] == "complete"

        # In-process acknowledge incrementally invalidates ONLY the acknowledged session.
        store.acknowledge("session/a", tok_a)
        after_ack = store.state_many(["session/a", "session/b"])
        assert len(queried_batches) == 3
        assert queried_batches[-1] == ["session/a"]
        assert after_ack["session/a"]["unseen"] is False
        assert after_ack["session/b"]["unseen"] is True

        # External process write + WAL checkpoint/reuse incrementally invalidates ONLY session/c.
        tok_c = str(uuid.uuid4())
        script = (
            "import sqlite3, sys; "
            "c = sqlite3.connect(sys.argv[1]); "
            "c.execute('PRAGMA wal_checkpoint(TRUNCATE)'); "
            'c.execute("INSERT INTO completions(conversation,token,anchor,kind) '
            "VALUES ('session/c', ?, 'anc-c', 'complete')\", (sys.argv[2],)); "
            "c.commit(); c.close()"
        )
        subprocess.run([sys.executable, "-c", script, str(db_path), tok_c], check=True)
        after_ext = store.state_many(["session/a", "session/b", "session/c"])
        assert len(queried_batches) == 4
        assert queried_batches[-1] == ["session/c"]
        assert after_ext["session/c"]["unseen"] is True
        assert after_ext["session/c"]["completion_token"] == tok_c

        # Delete & replace inode invalidates immediately.
        for suffix in ("", "-wal", "-shm"):
            Path(f"{db_path}{suffix}").unlink(missing_ok=True)
        after_del = store.state_many(["session/c"])
        assert after_del["session/c"]["unseen"] is False
        assert after_del["session/c"]["completion_token"] is None

        tok_new = str(uuid.uuid4())
        store.publish("session/new", tok_new, "anc-new", "complete")
        after_recreate = store.state_many(["session/new", "session/c"])
        assert after_recreate["session/new"]["unseen"] is True
        assert after_recreate["session/c"]["unseen"] is False
    finally:
        store.close()


def test_attention_concurrent_disjoint_misses_merge_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "attention.db"
    store = AttentionStore(db_path)
    try:
        store.publish("session/a", str(uuid.uuid4()), "anc-a", "complete")
        store.publish("session/b", str(uuid.uuid4()), "anc-b", "complete")
        close_read_cache(db_path)

        barrier = threading.Barrier(2, timeout=5.0)
        queried_batches: list[list[str]] = []
        batch_lock = threading.Lock()
        real_states_on = AttentionStore._states_on

        def synced_states_on(
            conn: sqlite3.Connection, identities: list[str], **kwargs: Any
        ) -> dict[str, dict[str, Any]]:
            with batch_lock:
                queried_batches.append(list(identities))
            if len(identities) == 2:
                barrier.wait()
            return real_states_on(conn, identities, **kwargs)

        monkeypatch.setattr(AttentionStore, "_states_on", staticmethod(synced_states_on))

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(store.state_many, ["session/a", "session/missing-1"])
            f2 = pool.submit(store.state_many, ["session/b", "session/missing-2"])
            r1 = f1.result(timeout=5.0)
            r2 = f2.result(timeout=5.0)

        assert r1["session/a"]["unseen"] is True
        assert r1["session/missing-1"]["unseen"] is False
        assert r2["session/b"]["unseen"] is True
        assert r2["session/missing-2"]["unseen"] is False
        assert len(queried_batches) == 2

        # Both disjoint misses merged into one entry; reading all four needs 0 SQL queries.
        combined = store.state_many(
            ["session/a", "session/b", "session/missing-1", "session/missing-2"]
        )
        assert len(queried_batches) == 2
        assert combined["session/a"]["unseen"] is True
        assert combined["session/b"]["unseen"] is True
        assert combined["session/missing-1"]["unseen"] is False
        assert combined["session/missing-2"]["unseen"] is False
    finally:
        store.close()


def test_attention_per_store_identity_cache_is_lru_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "attention.db"
    store = AttentionStore(db_path)
    try:
        for idx in range(6):
            store.publish(f"session/s{idx}", str(uuid.uuid4()), f"anc-{idx}", "complete")
        close_read_cache(db_path)
        monkeypatch.setattr(attn_mod, "_SNAPSHOT_IDENTITY_MAXSIZE", 4)

        queried: list[list[str]] = []
        real_states_on = AttentionStore._states_on

        def spy_states_on(
            conn: sqlite3.Connection, identities: list[str], **kwargs: Any
        ) -> dict[str, dict[str, Any]]:
            queried.append(list(identities))
            return real_states_on(conn, identities, **kwargs)

        monkeypatch.setattr(AttentionStore, "_states_on", staticmethod(spy_states_on))

        store.state_many(["session/s0", "session/s1", "session/s2", "session/s3"])
        store.state_many(["session/s4", "session/s5"])

        path_key = os.path.abspath(os.fspath(db_path))
        entry = attn_mod._SNAPSHOT_CACHE[path_key]
        assert len(entry.states) == 4
        assert list(entry.states.keys()) == ["session/s2", "session/s3", "session/s4", "session/s5"]

        # Most recent 4 are cached hits (0 queries); evicted s0 triggers a 1-ID lookup.
        store.state_many(["session/s2", "session/s3", "session/s4", "session/s5"])
        assert len(queried) == 2
        store.state_many(["session/s0"])
        assert queried[-1] == ["session/s0"]
        assert len(attn_mod._SNAPSHOT_CACHE[path_key].states) == 4

        close_read_cache(db_path)
        assert path_key not in attn_mod._SNAPSHOT_CACHE
    finally:
        store.close()


def test_attention_snapshot_cache_is_bounded_and_leaves_wal_clean(tmp_path: Path) -> None:
    close_read_cache()
    try:
        total = attn_mod._SNAPSHOT_CACHE_MAXSIZE + 4
        for idx in range(total):
            db = tmp_path / f"db-{idx}" / "attention.db"
            store = AttentionStore(db)
            store.publish(f"session/s{idx}", str(uuid.uuid4()), "anc", "complete")
            got = store.state_many([f"session/s{idx}"])
            assert got[f"session/s{idx}"]["unseen"] is True
        assert len(attn_mod._SNAPSHOT_CACHE) <= attn_mod._SNAPSHOT_CACHE_MAXSIZE
    finally:
        close_read_cache()
        assert len(attn_mod._SNAPSHOT_CACHE) == 0


def test_attention_incremental_delta_publish_ack_and_compaction_on_200_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publishing 1 completion, acknowledging 1 session, or compacting history on a
    200-session store never triggers a full 200-row cache flush."""
    db_path = tmp_path / "attention.db"
    store = AttentionStore(db_path)
    try:
        all_ids = [f"session/s{idx:03d}" for idx in range(200)]
        tokens: dict[str, str] = {}
        for cid in all_ids:
            tok = str(uuid.uuid4())
            tokens[cid] = tok
            store.publish(cid, tok, f"anc-{cid}", "complete", human_at_ms=1_700_000_000_000)

        queried_batches: list[list[str]] = []
        real_states_on = AttentionStore._states_on

        def spy_states_on(
            conn: sqlite3.Connection, identities: list[str], **kwargs: Any
        ) -> dict[str, dict[str, Any]]:
            if not kwargs.get("current_schema"):
                queried_batches.append(list(identities))
            return real_states_on(conn, identities, **kwargs)

        monkeypatch.setattr(AttentionStore, "_states_on", staticmethod(spy_states_on))

        # Cold warm-up loads all 200 once.
        warm, rev0 = store.state_many_and_revision(all_ids)
        assert len(queried_batches) == 1 and len(queried_batches[0]) == 200
        assert all(warm[cid]["unseen"] is True for cid in all_ids)

        # Publish 1 new completion on s007: only s007 is re-queried (1 != 200!).
        tok_new = str(uuid.uuid4())
        store.publish("session/s007", tok_new, "anc-new", "complete", human_at_ms=1_700_000_005_000)
        after_pub, rev1 = store.state_many_and_revision(all_ids)
        assert rev1[0] > rev0[0]
        assert queried_batches[-1] == ["session/s007"]
        assert after_pub["session/s007"]["completion_token"] == tok_new
        assert after_pub["session/s000"]["completion_token"] == tokens["session/s000"]

        # Publish on an unrequested session: advances cache with ZERO _states_on calls.
        store.publish("session/unlisted", str(uuid.uuid4()), "anc-u", "complete")
        before_count = len(queried_batches)
        _ = store.state_many(all_ids)
        assert len(queried_batches) == before_count

        # Acknowledge s007: only s007 is re-queried.
        store.acknowledge("session/s007", tok_new)
        after_ack = store.state_many(all_ids)
        assert queried_batches[-1] == ["session/s007"]
        assert after_ack["session/s007"]["unseen"] is False
        assert after_ack["session/s008"]["unseen"] is True

        # Compaction preserves heads and keeps 0-query cache hits intact.
        for extra in range(10):
            store.publish("session/s000", str(uuid.uuid4()), f"anc-extra-{extra}", "complete")
        _ = store.state_many(all_ids)
        deleted = store.compact_completions(keep_tail_sequences=5)
        assert deleted > 0
        before_compact_read = len(queried_batches)
        after_compact = store.state_many(all_ids)
        assert len(queried_batches) == before_compact_read
        assert after_compact["session/s007"]["unseen"] is False
        assert after_compact["session/s000"]["unseen"] is True
    finally:
        store.close()
        close_read_cache(db_path)


# ---------------------------------------------------------------------------
# 3. DesktopSessions.list: status_stamps coalescing, 1.5 s cache, fast binding
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_desktop_sessions_list_coalesces_status_stamps_preserving_prescan_revisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "a1b2c3d4e5f6"
    _write_session(tmp_path, sid, name="Live chat")

    real_cat = ds_mod.catalogue_page
    entered = threading.Event()
    release = threading.Event()
    calls = 0

    def gated_cat(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            assert release.wait(timeout=5.0)
        return real_cat(*args, **kwargs)

    monkeypatch.setattr(ds_mod, "catalogue_page", gated_cat)
    pool = DesktopSessions(tmp_path)
    try:
        leader = asyncio.create_task(pool.list(50, status_stamps=("epoch-1", {sid: 5})))
        await asyncio.to_thread(entered.wait, 5.0)
        # Joiner arrives with a NEWER status revision; must coalesce AND keep revision 5!
        joiner = asyncio.create_task(pool.list(50, status_stamps=("epoch-1", {sid: 9})))
        await asyncio.sleep(0.02)
        release.set()
        page_leader, page_joiner = await asyncio.gather(leader, joiner)

        assert calls == 1
        assert page_leader.rows[0]["status_epoch"] == "epoch-1"
        assert page_leader.rows[0]["status_revision"] == 5
        assert page_joiner.rows[0]["status_epoch"] == "epoch-1"
        assert page_joiner.rows[0]["status_revision"] == 5

        # Subsequent cached hit with an even newer revision STILL carries pre-scan stamp 5.
        cached_page = await pool.list(50, status_stamps=("epoch-1", {sid: 14}))
        assert calls == 1
        assert cached_page.rows[0]["status_revision"] == 5

        # Unstamped call does NOT reuse stamped cache and emits no status_epoch/revision.
        plain_page = await pool.list(50)
        assert calls == 2
        assert "status_epoch" not in plain_page.rows[0]
        assert "status_revision" not in plain_page.rows[0]
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_desktop_sessions_list_short_ttl_cache_invalidation_and_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid1 = "111111111111"
    _write_session(tmp_path, sid1, name="First", user_text="initial prompt")
    (tmp_path / "run").mkdir(exist_ok=True)

    real_cat = ds_mod.catalogue_page
    calls = 0

    def counting_cat(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return real_cat(*args, **kwargs)

    monkeypatch.setattr(ds_mod, "catalogue_page", counting_cat)
    pool = DesktopSessions(tmp_path)
    try:
        # 1. Cold miss -> 1 scan; immediate warm repeat -> 0 scans + copy isolation.
        p1 = await pool.list(50)
        p2 = await pool.list(50)
        assert calls == 1
        original_name = p2.rows[0]["name"]
        assert original_name != "mutated"
        p1.rows[0]["name"] = "mutated"
        assert p2.rows[0]["name"] == original_name

        # 2. Bypass on workspace_rest_ids and include_peers=True.
        await pool.list(50, workspace_rest_ids=frozenset({sid1}), workspace_rest_epoch="ep")
        assert calls == 2
        # Base cache still serves normal calls.
        await pool.list(50)
        assert calls == 2

        # 3. bump_list_epoch invalidates immediately.
        pool.bump_list_epoch()
        await pool.list(50)
        assert calls == 3

        # 4. session_list_epoch doorbell invalidates immediately.
        touch_session_list_epoch(tmp_path)
        await pool.list(50)
        assert calls == 4

        # 5. Creating a new session dir in sessions/ invalidates immediately.
        sid2 = "222222222222"
        _write_session(tmp_path, sid2, name="Second")
        p_new = await pool.list(50)
        assert calls == 5
        assert {r["id"] for r in p_new.rows} == {sid1, sid2}

        # 6. Appending to a cached session's transcript invalidates immediately.
        with open(tmp_path / "sessions" / sid1 / "transcript.jsonl", "a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "type": "message",
                        "timestamp": "2026-12-01T10:01:00Z",
                        "payload": {
                            "role": "user",
                            "content": [{"type": "text", "text": "fresh append"}],
                        },
                    }
                )
                + "\n"
            )
        await pool.list(50)
        assert calls == 6

        # 7. AttentionStore publish invalidates immediately.
        AttentionStore(tmp_path / "attention.db").publish(
            f"session/{sid1}", str(uuid.uuid4()), "anc-1", "complete"
        )
        p_attn = await pool.list(50)
        assert calls == 7
        row1 = next(r for r in p_attn.rows if r["id"] == sid1)
        assert row1["attention"]["unseen"] is True

        # 8. Pins / archived / tags / temporary / wakes dirs invalidate immediately.
        set_pin(tmp_path, sid1, True)
        await pool.list(50)
        assert calls == 8

        set_archived(tmp_path, sid2, True)
        await pool.list(50)
        assert calls == 9

        write_categories(tmp_path, [(None, "Urgent")])
        await pool.list(50)
        assert calls == 10

        (tmp_path / "sessions" / TEMP_CHANGES_NAME).write_text("1", encoding="utf-8")
        await pool.list(50)
        assert calls == 11

        (tmp_path / "wakes").mkdir(exist_ok=True)
        await pool.list(50)
        assert calls == 12

        # 9. TTL expiry (> 1.5 s) forces fresh scan.
        for entry in pool._list_page_cache.values():
            entry.cached_at -= ds_mod._LIST_PAGE_CACHE_TTL_S + 0.5
        await pool.list(50)
        assert calls == 13
    finally:
        await pool.close()
        close_read_cache(tmp_path / "attention.db")


@pytest.mark.asyncio
async def test_desktop_sessions_list_fast_binding_skips_skills_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "333333333333"
    sdir = _write_session(tmp_path, sid, name="Bound chat")
    (sdir / "attachment.json").write_text(
        json.dumps(
            {
                "version": 1,
                "team": "alpha",
                "agent": "coder",
                "skill_manifest": {"version": 1, "skills": ["a", "b"]},
            }
        ),
        encoding="utf-8",
    )

    from local_operator.skills import manifest as manifest_mod

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("parse_skill_manifest must not be called by DesktopSessions.list")

    monkeypatch.setattr(manifest_mod, "parse_skill_manifest", _boom)

    pool = DesktopSessions(tmp_path)
    try:
        page = await pool.list(50)
    finally:
        await pool.close()

    assert len(page.rows) == 1
    assert page.rows[0]["binding"] == {"team": "alpha", "agent": "coder"}


# ---------------------------------------------------------------------------
# 4. _wire_state_of: fast cached desktop slim projection byte-identical parity
# ---------------------------------------------------------------------------


def _reference_wire_state_of(capture: _WireCapture) -> dict[str, Any]:
    """Reference path: full Pydantic sync_wire_payload + slim_desktop_job_rows_in_place."""
    state = capture.reference.model_copy(update={"attention": capture.attention})
    payload = sync_wire_payload(
        FrontendSync(
            epoch=state.epoch,
            sequence=state.sequence,
            snapshot=state,
            live_cursor=state.history_cursor,
        ),
        desktop=True,
        inline_ui_capable=True,
    )
    snapshot = payload.get("snapshot")
    if isinstance(snapshot, dict):
        slim_desktop_job_rows_in_place(snapshot)
    return payload


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"))


def test_wire_state_of_byte_identical_json_parity_across_all_job_shapes(tmp_path: Path) -> None:
    frozen_details = {
        "step": "searching",
        "count": 3,
        "ratio": 0.75,
        "flag": True,
        "empty": None,
        "tags": ["a", "b", {"nested": 1}],
    }
    music_details = {
        "music": {"stage": "failed", "tracks": [{"title": "Track 1", "duration": 12.5}]}
    }
    frozen_usage = _FrozenUsage(
        input_tokens=1200,
        output_tokens=300,
        context_tokens=4500,
        usd_cost=0.05,
        cost_components=[
            Usage(input_tokens=600, output_tokens=150, provider="openai", model_id="gpt-5"),
            Usage(input_tokens=600, output_tokens=150, provider="openai", model_id="gpt-5"),
        ],
    )
    zero_usage = _FrozenUsage(input_tokens=0, output_tokens=0, context_tokens=0)
    none_ctx_usage = Usage(input_tokens=42, context_tokens=None)
    descendants = [
        FrontendUsage(input_tokens=500, output_tokens=100, account_ref="acct-1"),
        FrontendUsage(input_tokens=200, output_tokens=50, account_ref="acct-2"),
    ]
    heavy_traj = [{"seq": i, "type": "tool", "text": "z" * 200} for i in range(10)]

    jobs: list[JobState] = [
        # 1. Running job with frozen details, composer flags, custom launch_message_id/prompts
        JobState(
            id="job-run-1",
            type="task",
            status="running",
            queued=False,
            label="Scout",
            agent_role="scout",
            latest_details=frozen_details,
            error_text="",
            result_text="partial " * 40,
            model_label="openai/gpt-5",
            requested_model_label="openai/gpt-5-mini",
            context_window=128000,
            usage=frozen_usage,
            direct_cost=0.123,
            start_time=1700000000.5,
            settled_at=None,
            trajectory=heavy_traj,
            descendant_usage=descendants,
            prompt="Investigate " * 40,
            parent_job_id="root-1",
            session_id="aaaaaaaaaaaa",
            launch_message_id="custom-non-derivable-id",
            launch_prompts={"subagent-launch:old": "prior prompt", "blank": "   "},
            attempt_aliases=["old"],
            todos=[{"content": "todo 1", "status": "in_progress"}],
            streaming=True,
            queued_steers=2,
            input_ready=True,
            paused=True,
            roster_released=True,
            cut_off_cause="timeout",
        ),
        # 2. Settled job: latest_details stripped, derivable launch_message_id elided,
        #    and zero readings kept!
        JobState(
            id="job-done-zero",
            type="task",
            status="completed",
            queued=False,
            label="",
            latest_details=frozen_details,
            error_text="err " * 50,
            result_text="",
            context_window=0,
            usage=zero_usage,
            direct_cost=0.0,
            start_time=0.0,
            settled_at=0.0,
            launch_message_id="subagent-launch:job-done-zero",
            launch_prompts={"only-blank": "   "},
            queued_steers=0,
        ),
        # 3. Settled music job (must KEEP latest_details!)
        JobState(
            id="job-music-1",
            type="music",
            status="failed",
            queued=False,
            latest_details=music_details,
            usage=none_ctx_usage,
        ),
        # 4. Settled queued=True job (must KEEP latest_details!)
        JobState(
            id="job-queued-1",
            type="task",
            status="cancelled",
            queued=True,
            latest_details=frozen_details,
        ),
    ]

    # Add settled statuses + launch_prompts/launch_ids budget exhaustion rows.
    for idx, st in enumerate(("done", "canceled", "interrupted", "gone")):
        jobs.append(
            JobState(
                id=f"job-settled-{idx}",
                type="bash",
                status=st,
                latest_details={"should": "drop"},
                result_text="ok",
            )
        )

    # Trigger Tier 1 -> Tier 2 -> Tier 3 launch_prompts budgeting AND launch_ids budget.
    big_prompt = "P" * 200
    prompt_rows = max(12, JOB_LAUNCH_PROMPTS_FRAME_BUDGET_CHARS // 1500 + 8)
    for idx in range(prompt_rows):
        jobs.append(
            JobState(
                id=f"job-lp-{idx:03d}",
                type="task",
                status="completed",
                launch_message_id=f"custom-launch-id-{idx:03d}-" + ("x" * 180),
                launch_prompts={f"subagent-launch:att-{idx}-{k}": big_prompt for k in range(6)},
            )
        )
    # Extra custom launch ids to exceed JOB_LAUNCH_IDS_FRAME_BUDGET_CHARS.
    id_rows = max(20, JOB_LAUNCH_IDS_FRAME_BUDGET_CHARS // 180 + 5)
    for idx in range(id_rows):
        jobs.append(
            JobState(
                id=f"job-lid-{idx:03d}",
                type="task",
                status="completed",
                launch_message_id=f"non-derivable-id-{idx:03d}-" + ("y" * 180),
            )
        )

    frozen_jobs = [_freeze_job(j) for j in jobs]
    state = FrontendSessionState(
        session_id="s-parity",
        epoch="e-parity",
        cwd=str(tmp_path),
        jobs=frozen_jobs,
    )
    capture = _WireCapture(reference=state, attention={})
    expected = _reference_wire_state_of(capture)
    actual_cold = _wire_state_of(capture)
    actual_warm = _wire_state_of(capture)

    assert _canonical_json(actual_cold) == _canonical_json(expected)
    assert _canonical_json(actual_warm) == _canonical_json(expected)
    # Spot check key contracts so parity cannot pass vacuously.
    by_id = {j["id"]: j for j in actual_warm["snapshot"]["jobs"]}
    assert "latest_details" in by_id["job-run-1"]
    assert "latest_details" not in by_id["job-done-zero"]
    assert "latest_details" in by_id["job-music-1"]
    assert "latest_details" in by_id["job-queued-1"]
    assert by_id["job-done-zero"]["direct_cost"] == 0.0
    assert by_id["job-done-zero"]["context_window"] == 0
    assert by_id["job-done-zero"]["usage"] == {"input_tokens": 0, "context_tokens": 0}
    assert "launch_message_id" not in by_id["job-done-zero"]
    assert "launch_prompts" not in by_id["job-done-zero"]


def test_wire_state_of_256_job_roster_parity_isolation_and_weakref_gc(tmp_path: Path) -> None:
    usage = _FrozenUsage(
        input_tokens=1500,
        output_tokens=300,
        context_tokens=9000,
        cost_components=[Usage(input_tokens=1500, output_tokens=300)],
    )
    desc = [FrontendUsage(input_tokens=500, output_tokens=50, account_ref="acct-0")]
    jobs = [
        _freeze_job(
            JobState(
                id=f"job-{i:04d}",
                type="task",
                status="running" if i < 3 else "completed",
                label=f"Worker {i}",
                latest_details={"phase": "active", "index": i},
                result_text="R" * 400,
                prompt="Do work " * 40,
                usage=usage,
                descendant_usage=desc,
                direct_cost=0.01 * i,
                start_time=1700000000.0 + i,
                settled_at=None if i < 3 else 1700000010.0 + i,
                launch_message_id=f"subagent-launch:job-{i:04d}" if i % 2 == 0 else f"alt-{i}",
                launch_prompts={f"subagent-launch:prev-{i}": f"prev {i}"} if i < 5 else {},
            )
        )
        for i in range(256)
    ]
    state = FrontendSessionState(session_id="s-256", epoch="e-256", cwd=str(tmp_path), jobs=jobs)
    capture = _WireCapture(reference=state, attention={})

    expected = _reference_wire_state_of(capture)
    first = _wire_state_of(capture)
    assert _canonical_json(first) == _canonical_json(expected)

    # Poison returned containers and verify cached base rows are untouched.
    first["snapshot"]["jobs"][0]["status"] = "POISONED"
    first["snapshot"]["jobs"][0]["usage"]["input_tokens"] = -999
    first["snapshot"]["jobs"][0]["latest_details"]["phase"] = "POISONED"
    first["snapshot"]["jobs"][0]["launch_prompts"]["subagent-launch:prev-0"] = "POISONED"

    second = _wire_state_of(capture)
    assert _canonical_json(second) == _canonical_json(expected)

    # Weakref hygiene: releasing references allows JobState GC.
    sample_ref = weakref.ref(jobs[0])
    del jobs, state, capture, expected, first, second
    gc.collect()
    assert sample_ref() is None


def test_wire_state_of_reapplies_line_limit_trim_when_slim_jobs_cross_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 400 catalogue rows (well above MODEL_CATALOGUE_FLOOR_ROWS=64) so trimming
    # model_catalogue recovers enough bytes to fit after slim jobs are attached.
    catalogue: list[dict[str, Any]] = [
        {
            "provider": "openai",
            "model_id": f"model-{i:04d}",
            "label": f"Model {i:04d} " + ("M" * 80),
            "context_window": 128000,
        }
        for i in range(400)
    ]
    jobs = [
        _freeze_job(
            JobState(
                id=f"job-{i:04d}",
                type="task",
                status="completed",
                label=f"Worker {i:04d}",
                result_text="X" * 200,
            )
        )
        for i in range(40)
    ]
    state = FrontendSessionState(
        session_id="s-limit",
        epoch="e-limit",
        cwd=str(tmp_path),
        model_catalogue=catalogue,
        jobs=jobs,
    )
    capture = _WireCapture(reference=state, attention={})
    # Measure empty-jobs payload vs full-slim-jobs payload, and place the limit
    # strictly between them so sync_wire_payload(jobs=()) stays under the limit
    # while attaching slim jobs crosses it and triggers residual trimming!
    no_jobs_capture = _WireCapture(reference=state.model_copy(update={"jobs": ()}), attention={})
    no_jobs_bytes = _frame_line_bytes(_wire_state_of(no_jobs_capture))
    full_bytes = _frame_line_bytes(_wire_state_of(capture))
    assert full_bytes > no_jobs_bytes + 2000

    tight_limit = no_jobs_bytes + 1500
    from local_operator.session import frontend_state as fs_mod

    monkeypatch.setattr(fs_mod, "_MODEL_CATALOGUE_LINE_LIMIT", tight_limit)
    monkeypatch.setattr(ds_mod, "_MODEL_CATALOGUE_LINE_LIMIT", tight_limit)

    trimmed = _wire_state_of(capture)
    assert _frame_line_bytes(trimmed) <= tight_limit
    assert len(trimmed["snapshot"]["model_catalogue"]) < len(catalogue)
    assert len(trimmed["snapshot"]["jobs"]) == len(jobs)
