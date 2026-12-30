"""Tests for the shared pool-level AttentionCoordinator and AttentionStore inode memoization.

Covers Workstreams 4a & 5c:
- 32 registered bridges share 1 batched ``state_many`` per DB change and wake only changed sessions.
- Quiet ticks between periodic authoritative checks execute 0 SQLite queries.
- Periodic authoritative checks detect writes even if the stat fingerprint did not move.
- Lazy start on first registration, stop on last unregister, and clean shutdown on
  ``DesktopSessions.close()``.
- Local pool bridges keep ``bridge.attention_task`` and ``bridge.attention_poll_key`` intact while
  delegating polling to ``pool.attention_coordinator``.
- ``AttentionStore`` memoizes verified WAL/schema inodes to skip repeated setup PRAGMAs, re-verifies
  on inode replacement or in-place schema mutation, and keeps read-only calls non-creating.
"""

from __future__ import annotations

import asyncio
import sqlite3
import uuid
from pathlib import Path
from typing import Any

import pytest

from local_operator.server.utils import attention_coordinator as coord_mod
from local_operator.server.utils.attention_coordinator import AttentionCoordinator
from local_operator.server.utils.desktop_sessions import DesktopSessions
from local_operator.session.attention import AttentionStore


def _sid(index: int) -> str:
    return f"{index + 1:012x}"


def _publish(store: AttentionStore, sid: str, seq: int = 1) -> str:
    token = str(uuid.uuid4())
    store.publish(f"session/{sid}", token, f"anc-{sid}-{seq}", "complete")
    return token


@pytest.mark.asyncio
async def test_thirty_two_subscribers_share_one_batched_state_many_and_wake_only_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """32 sessions pay <= 1 batched state_many per DB change and wake only the changed one."""
    store = AttentionStore(tmp_path / "attention.db")
    coordinator = AttentionCoordinator(
        store,
        poll_interval_s=60.0,
        authoritative_interval_s=300.0,
    )

    revision_calls = 0
    state_many_calls: list[list[str]] = []
    real_revision = store.revision
    real_state_many = store.state_many

    def spy_revision() -> tuple[int, int, int]:
        nonlocal revision_calls
        revision_calls += 1
        return real_revision()

    def spy_state_many(conversations: Any) -> dict[str, dict[str, Any]]:
        identities = list(conversations)
        state_many_calls.append(identities)
        return real_state_many(identities)

    monkeypatch.setattr(store, "revision", spy_revision)
    monkeypatch.setattr(store, "state_many", spy_state_many)

    subs = [coordinator.register(_sid(i), auto_start=False) for i in range(32)]
    try:
        # Initial tick populates all 32 baselines in a single batch read.
        assert await coordinator.tick() is True
        assert revision_calls == 1
        assert len(state_many_calls) == 1
        assert len(state_many_calls[0]) == 32
        for sub in subs:
            assert sub.event.is_set()
            sub.event.clear()

        # Publish a completion for ONLY session #17.
        target_index = 17
        target_sid = _sid(target_index)
        _publish(store, target_sid, seq=1)

        revision_calls = 0
        state_many_calls.clear()

        assert await coordinator.tick() is True
        assert revision_calls == 1
        assert len(state_many_calls) == 1
        assert len(state_many_calls[0]) == 32

        woken = [idx for idx, sub in enumerate(subs) if sub.event.is_set()]
        assert woken == [target_index]
        target_state = subs[target_index].state
        assert target_state is not None
        assert target_state["kind"] == "complete"
        assert target_state["unseen"] is True
    finally:
        await coordinator.close()


@pytest.mark.asyncio
async def test_quiet_ticks_between_authoritative_checks_do_zero_sqlite_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Quiet ticks between authoritative intervals perform stat doorbells and 0 SQLite calls."""
    store = AttentionStore(tmp_path / "attention.db")
    _publish(store, _sid(0), seq=1)

    coordinator = AttentionCoordinator(
        store,
        poll_interval_s=60.0,
        authoritative_interval_s=300.0,
    )
    subs = [coordinator.register(_sid(i), auto_start=False) for i in range(8)]
    try:
        assert await coordinator.tick() is True
        for sub in subs:
            sub.event.clear()

        revision_calls = 0
        state_many_calls = 0
        real_revision = store.revision
        real_state_many = store.state_many

        def spy_revision() -> tuple[int, int, int]:
            nonlocal revision_calls
            revision_calls += 1
            return real_revision()

        def spy_state_many(conversations: Any) -> dict[str, dict[str, Any]]:
            nonlocal state_many_calls
            state_many_calls += 1
            return real_state_many(conversations)

        monkeypatch.setattr(store, "revision", spy_revision)
        monkeypatch.setattr(store, "state_many", spy_state_many)

        for _ in range(5):
            assert await coordinator.tick() is False

        assert revision_calls == 0
        assert state_many_calls == 0
        assert all(not sub.event.is_set() for sub in subs)
    finally:
        await coordinator.close()


@pytest.mark.asyncio
async def test_authoritative_interval_catches_change_when_fingerprint_is_constant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even if stat fingerprints stay constant, the authoritative clock catches DB changes."""
    store = AttentionStore(tmp_path / "attention.db")
    now = 100.0

    monkeypatch.setattr(coord_mod.time, "monotonic", lambda: now)
    monkeypatch.setattr(
        coord_mod,
        "_db_fingerprint",
        lambda _path: ((1, 1024, 1000), None, None),
    )

    coordinator = AttentionCoordinator(
        store,
        poll_interval_s=60.0,
        authoritative_interval_s=3.0,
    )
    sub0 = coordinator.register(_sid(0), auto_start=False)
    sub1 = coordinator.register(_sid(1), auto_start=False)
    try:
        assert await coordinator.tick() is True
        sub0.event.clear()
        sub1.event.clear()

        revision_calls = 0
        state_many_calls = 0
        real_revision = store.revision
        real_state_many = store.state_many

        def spy_revision() -> tuple[int, int, int]:
            nonlocal revision_calls
            revision_calls += 1
            return real_revision()

        def spy_state_many(conversations: Any) -> dict[str, dict[str, Any]]:
            nonlocal state_many_calls
            state_many_calls += 1
            return real_state_many(conversations)

        monkeypatch.setattr(store, "revision", spy_revision)
        monkeypatch.setattr(store, "state_many", spy_state_many)

        # Mutate the store while the fake fingerprint remains frozen.
        _publish(store, _sid(0), seq=1)

        # Before authoritative_interval_s elapses: quiet, 0 SQLite calls.
        now = 101.0
        assert await coordinator.tick() is False
        assert revision_calls == 0
        assert state_many_calls == 0
        assert not sub0.event.is_set()

        # Once authoritative_interval_s elapses: 1 revision + 1 batched state_many, wakes sub0 only.
        now = 103.5
        assert await coordinator.tick() is True
        assert revision_calls == 1
        assert state_many_calls == 1
        assert sub0.event.is_set()
        sub0_state = sub0.state
        assert sub0_state is not None
        assert sub0_state["kind"] == "complete"
        assert not sub1.event.is_set()
    finally:
        await coordinator.close()


@pytest.mark.asyncio
async def test_coordinator_lifecycle_lazy_start_unregister_stop_and_pool_close(
    tmp_path: Path,
) -> None:
    """Coordinator starts lazily on first register, stops on last unregister, and closes cleanly."""
    store = AttentionStore(tmp_path / "attention.db")
    coordinator = AttentionCoordinator(store, poll_interval_s=60.0)
    assert not coordinator.running
    assert coordinator.subscriber_count == 0

    sub = coordinator.register(_sid(0))
    assert coordinator.running
    assert coordinator.subscriber_count == 1
    await asyncio.wait_for(sub.event.wait(), timeout=5.0)

    coordinator.unregister(sub)
    assert coordinator.subscriber_count == 0
    assert not coordinator.running
    await asyncio.sleep(0)

    # DesktopSessions owns a coordinator and shuts it down on close().
    pool = DesktopSessions(tmp_path)
    assert not pool.attention_coordinator.running
    pool_sub = pool.attention_coordinator.register(_sid(1))
    assert pool.attention_coordinator.running
    await asyncio.wait_for(pool_sub.event.wait(), timeout=5.0)

    await pool.close()
    assert pool.attention_coordinator.subscriber_count == 0
    assert not pool.attention_coordinator.running


@pytest.mark.asyncio
async def test_pool_bridges_share_coordinator_and_preserve_attention_task_and_poll_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resident local pool bridges keep attention_task/attention_poll_key and share one poller."""
    pool = DesktopSessions(tmp_path)
    sid1 = await pool.create(str(tmp_path))
    sid2 = await pool.create(str(tmp_path))

    per_session_state_calls = 0
    real_state = AttentionStore.state

    def spy_state(self: AttentionStore, conversation: str) -> dict[str, Any]:
        nonlocal per_session_state_calls
        per_session_state_calls += 1
        return real_state(self, conversation)

    monkeypatch.setattr(AttentionStore, "state", spy_state)

    try:
        async with (
            pool.session(sid1, read=True) as bridge1,
            pool.session(sid2, read=True) as bridge2,
        ):
            assert bridge1.attention_task is not None and not bridge1.attention_task.done()
            assert bridge2.attention_task is not None and not bridge2.attention_task.done()

            # Let both bridges' attention_task coroutines register and observe initial poll keys.
            deadline = asyncio.get_running_loop().time() + 5.0
            while (
                pool.attention_coordinator.subscriber_count < 2
                or bridge1.attention_poll_key is None
                or bridge2.attention_poll_key is None
            ):
                assert asyncio.get_running_loop().time() < deadline
                await asyncio.sleep(0.01)
            assert pool.attention_coordinator.subscriber_count == 2

            watcher1 = bridge1.subscribe()
            watcher2 = bridge2.subscribe()
            per_session_state_calls = 0

            # Publish attention for sid1 only and drive a deterministic coordinator tick.
            _publish(AttentionStore(tmp_path / "attention.db"), sid1, seq=1)
            assert await pool.attention_coordinator.tick() is True

            # Wait for bridge1's zero-I/O attention task to publish the attention frame.
            frame = await asyncio.wait_for(watcher1.queue.get(), timeout=5.0)
            assert frame is not None
            assert frame[0]["type"] == "attention"
            assert frame[0]["payload"]["kind"] == "complete"
            assert bridge1.attention["kind"] == "complete"
            # Bridge2 received no spurious attention frame, and no per-bridge AttentionStore.state()
            # call was needed because the coordinator delivered the batched state directly.
            assert watcher2.queue.empty()
            assert per_session_state_calls == 0
    finally:
        await pool.close()
    assert pool.attention_coordinator.subscriber_count == 0
    assert not pool.attention_coordinator.running


def test_attention_store_inode_memoization_skips_redundant_pragma_and_rechecks_on_replace_or_ddl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verified WAL/schema inodes skip setup PRAGMAs on repeat connects and re-check on change."""
    db_path = tmp_path / "attention.db"
    store = AttentionStore(db_path)

    # Read-only operations on a nonexistent store still create nothing on disk.
    assert store.revision() == (0, 0, 0)
    assert store.state(f"session/{_sid(0)}")["kind"] is None
    assert store.state_many([f"session/{_sid(0)}"])[f"session/{_sid(0)}"]["kind"] is None
    assert not db_path.exists()

    counts = {"adopt_wal": 0, "probe": 0, "uninitialized": 0, "migrations": 0}
    real_adopt_wal = AttentionStore._adopt_wal
    real_probe = AttentionStore._probe_existing_schema
    real_uninit = AttentionStore._uninitialized
    real_migrations = AttentionStore._additive_migrations_pending

    def spy_adopt_wal(self: AttentionStore, connection: sqlite3.Connection) -> bool:
        counts["adopt_wal"] += 1
        return real_adopt_wal(self, connection)

    def spy_probe(connection: sqlite3.Connection) -> None:
        counts["probe"] += 1
        real_probe(connection)

    def spy_uninit(connection: sqlite3.Connection) -> bool:
        counts["uninitialized"] += 1
        return real_uninit(connection)

    def spy_migrations(connection: sqlite3.Connection) -> bool:
        counts["migrations"] += 1
        return real_migrations(connection)

    monkeypatch.setattr(AttentionStore, "_adopt_wal", spy_adopt_wal)
    monkeypatch.setattr(AttentionStore, "_probe_existing_schema", staticmethod(spy_probe))
    monkeypatch.setattr(AttentionStore, "_uninitialized", staticmethod(spy_uninit))
    monkeypatch.setattr(
        AttentionStore, "_additive_migrations_pending", staticmethod(spy_migrations)
    )

    # First write creates schema, adopts WAL, and memoizes the inode.
    token = _publish(store, _sid(0), seq=1)
    assert counts["adopt_wal"] == 1
    assert counts["uninitialized"] >= 1

    # Subsequent writes on the SAME verified inode skip all schema/WAL setup probes.
    counts = {k: 0 for k in counts}
    for turn in range(2, 7):
        token = _publish(store, _sid(0), seq=turn)
    store.acknowledge(f"session/{_sid(0)}", token)
    assert counts == {"adopt_wal": 0, "probe": 0, "uninitialized": 0, "migrations": 0}

    # Dropping a table in-place on the SAME inode bumps SQLite schema_version -> forces re-check!
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("DROP TABLE receipts")
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(sqlite3.DatabaseError):
        _publish(store, _sid(0), seq=99)
    assert counts["probe"] >= 1

    # Deleting and recreating the DB file (new inode) triggers full verification cleanly.
    for suffix in ("", "-wal", "-shm", "-journal"):
        candidate = Path(f"{db_path}{suffix}")
        if candidate.exists():
            candidate.unlink()

    counts = {k: 0 for k in counts}
    _publish(store, _sid(1), seq=1)
    assert counts["adopt_wal"] == 1
    assert counts["uninitialized"] >= 1


@pytest.mark.asyncio
async def test_confirmed_at_names_the_state_the_last_tick_confirmed_for_a_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``confirmed_at`` is the shared poll's confirmation of ONE session's state.

    A bridge chains its snapshot reuse off this answer, so it must be 0.0 for a
    state the coordinator does not hold for that session, must survive a write
    to SOME OTHER conversation (which moves the store revision but not this
    session's state), and must be withdrawn by a failed tick and by the last
    unsubscribe (nothing is polled any more).
    """
    store = AttentionStore(tmp_path / "attention.db")
    _publish(store, _sid(0), seq=1)
    coordinator = AttentionCoordinator(store, poll_interval_s=60.0, authoritative_interval_s=300.0)
    try:
        sub = coordinator.register(_sid(0), auto_start=False)
        assert await coordinator.tick() is True
        state = sub.state
        assert state is not None
        assert coordinator.confirmed_at(_sid(0), state) > 0.0
        # Not the state held for this session, and no such session at all.
        assert coordinator.confirmed_at(_sid(0), {**state, "completion_token": "x"}) == 0.0
        assert coordinator.confirmed_at(_sid(1), state) == 0.0

        # A write to an UNRELATED conversation moves the store revision; the
        # state held for this session is unchanged, so it stays confirmed.
        _publish(store, _sid(1), seq=1)
        stamp = coordinator.confirmed_at(_sid(0), state)
        assert await coordinator.tick() is True
        assert coordinator.confirmed_at(_sid(0), state) >= stamp

        # A quiet tick (the fingerprint did not move) confirms it again.
        quiet_stamp = coordinator.confirmed_at(_sid(0), state)
        assert await coordinator.tick() is False
        assert coordinator.confirmed_at(_sid(0), state) >= quiet_stamp

        # A failed tick confirmed nothing: the poll's answer is withdrawn.
        real_revision = store.revision

        def broken_revision() -> tuple[int, int, int]:
            raise sqlite3.OperationalError("database is locked")

        _publish(store, _sid(1), seq=2)  # moves the fingerprint -> tick reads revision
        monkeypatch.setattr(store, "revision", broken_revision)
        assert await coordinator.tick() is False
        assert coordinator.confirmed_at(_sid(0), state) == 0.0

        # Recovery confirms the state the next tick read.
        monkeypatch.setattr(store, "revision", real_revision)
        assert await coordinator.tick() is True
        assert coordinator.confirmed_at(_sid(0), state) > 0.0

        # With no subscriber nothing is polled, so nothing is confirmed.
        coordinator.unregister(sub)
        assert coordinator.confirmed_at(_sid(0), state) == 0.0
    finally:
        await coordinator.close()
