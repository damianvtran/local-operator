"""Regression tests for Phase 8: presence lock split, open-path hops/cliff, and memory bounds."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.harness.types import Message, TextContent, Usage
from local_operator.library.indexer import LibraryIndexer
from local_operator.mobile import attach_client
from local_operator.mobile.attach_client import AttachClient
from local_operator.resume import ORIGIN_NAME, ORIGIN_SUBAGENT
from local_operator.server.routes import desktop_sessions as routes_mod
from local_operator.server.utils import desktop_feed, desktop_presence
from local_operator.server.utils import desktop_sessions as ds
from local_operator.server.utils.desktop_presence import DesktopDeliveryPublisher
from local_operator.server.utils.desktop_sessions import (
    DesktopSessionBridge,
    DesktopSessions,
    DesktopSubscription,
    PreEncodedFrame,
)
from local_operator.server.utils.executors import ServerExecutors
from local_operator.session import (
    cold_metadata,
    index_prewarm,
    index_read_model,
    open_io,
    replay_cache,
    row_clip,
    transcript_index,
)
from local_operator.session.attached import AttachedSession
from local_operator.session.creation import CWD_RECORD_NAME, write_session_cwd
from local_operator.session.frontend_state import (
    FRONTEND_CHECKPOINT_CUSTOM_TYPE,
    FrontendSessionState,
    FrontendUpdate,
    TodoItemState,
    TodoPhaseState,
)
from local_operator.session.runtime.presence import (
    PRESENCE_TTL_S,
    delivery_record_path,
    ensure_delivery_dir,
)
from local_operator.session.runtime.presence import reset_cache as reset_presence_cache
from local_operator.session.spend import SESSION_SPEND_CUSTOM_TYPE, SessionSpend
from local_operator.session.transcript import Transcript


def _never_take_over() -> Any:
    raise AssertionError("cold facade must never invoke takeover_factory")


def _write_sibling_dead_record(root: Path, instance_id: str) -> Path:
    ensure_delivery_dir(root)
    path = delivery_record_path(instance_id, root)
    path.write_text(
        json.dumps(
            {
                "pid": 999_999_999,
                "instance_id": instance_id,
                "can_notify": True,
                "can_notify_kinds": ["complete"],
                "subscribers": 1,
                "window": {
                    "exists": True,
                    "focused": True,
                    "visible": True,
                    "minimized": False,
                },
                "session_id": "a" * 12,
                "heartbeat_at": time.time() - 3 * PRESENCE_TTL_S,
            }
        ),
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# A. Presence lock separation, non-resurrection, off-loop routes & CSafeLoader
# ---------------------------------------------------------------------------


def test_presence_claims_snapshot_never_blocks_while_write_is_in_disk_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reset_presence_cache()
    publisher = DesktopDeliveryPublisher(tmp_path)
    entered_io = threading.Event()
    release_io = threading.Event()
    real_replace = os.replace

    def blocked_replace(src: Any, dst: Any) -> None:
        entered_io.set()
        assert release_io.wait(timeout=5.0)
        real_replace(src, dst)

    monkeypatch.setattr(desktop_presence.os, "replace", blocked_replace)

    worker = threading.Thread(
        target=lambda: publisher.update(
            "sub-1",
            can_notify=True,
            can_notify_kinds=["complete"],
            session_id="a" * 12,
            window={"exists": True, "focused": True, "visible": True, "minimized": False},
        )
    )
    worker.start()
    try:
        assert entered_io.wait(timeout=5.0)
        started = time.monotonic()
        snap = publisher.claims_snapshot()
        present = publisher.present()
        kinds = publisher.kinds()
        elapsed = time.monotonic() - started
        assert elapsed < 0.25, f"in-memory reads blocked on disk I/O for {elapsed:.3f}s"
        assert len(snap) == 1 and snap[0][0] == "sub-1"
        assert present is True
        assert kinds == frozenset({"complete"})
    finally:
        release_io.set()
        worker.join(timeout=5.0)
        publisher.close()
        reset_presence_cache()


@pytest.mark.parametrize("action", ["close", "drop"])
def test_presence_blocked_write_cannot_resurrect_after_close_or_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    reset_presence_cache()
    publisher = DesktopDeliveryPublisher(tmp_path)
    entered_replace = threading.Event()
    release_replace = threading.Event()
    real_replace = os.replace

    def blocked_replace(src: Any, dst: Any) -> None:
        entered_replace.set()
        assert release_replace.wait(timeout=5.0)
        real_replace(src, dst)

    monkeypatch.setattr(desktop_presence.os, "replace", blocked_replace)

    writer = threading.Thread(
        target=lambda: publisher.update(
            "sub-1",
            can_notify=True,
            can_notify_kinds=["complete"],
            window={"exists": True, "focused": True, "visible": True, "minimized": False},
        )
    )
    writer.start()
    assert entered_replace.wait(timeout=5.0)

    # Trigger close() or drop() on another thread while writer is right inside os.replace
    # under _io_lock; in-memory state updates immediately and final disk state must be absent.
    revoker = threading.Thread(
        target=(publisher.close if action == "close" else lambda: publisher.drop("sub-1"))
    )
    revoker.start()
    # Wait until the revoker has cleared claims under _lock (proving _lock was free).
    deadline = time.monotonic() + 5.0
    while publisher.claims_snapshot() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert publisher.claims_snapshot() == ()

    release_replace.set()
    writer.join(timeout=5.0)
    revoker.join(timeout=5.0)

    record = delivery_record_path(publisher.instance_id, tmp_path)
    assert not record.exists(), f"{action}() allowed in-flight write to resurrect {record}"
    publisher.close()
    reset_presence_cache()


@pytest.mark.asyncio
async def test_presence_update_off_loop_runs_off_mainthread_and_skips_prune(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reset_presence_cache()
    dead = _write_sibling_dead_record(tmp_path, "deadbeef")
    publisher = DesktopDeliveryPublisher(tmp_path)
    main_tid = threading.get_ident()
    write_tids: list[int] = []
    real_write = publisher._write

    def spy_write(*, expected_gen: int | None = None, prune: bool = True) -> None:
        write_tids.append(threading.get_ident())
        real_write(expected_gen=expected_gen, prune=prune)

    monkeypatch.setattr(publisher, "_write", spy_write)
    executors = ServerExecutors(interactive_workers=1, background_workers=1)
    try:
        await publisher.update_off_loop(
            "sub-1",
            can_notify=True,
            can_notify_kinds=["complete"],
            session_id="b" * 12,
            window={"exists": True, "focused": True, "visible": True, "minimized": False},
            executors=executors,
        )
        assert write_tids and write_tids[0] != main_tid
        record = delivery_record_path(publisher.instance_id, tmp_path)
        assert record.exists(), "update_off_loop must persist before returning"
        assert dead.exists(), "hot update_off_loop must skip sibling pruning (prune=False)"
        # Periodic beat / explicit prune=True still sweeps dead siblings.
        publisher._write(prune=True)
        assert not dead.exists()
    finally:
        publisher.close()
        executors.shutdown(wait=True)
        reset_presence_cache()


@pytest.mark.asyncio
async def test_desktop_feed_unsubscribe_off_loop_and_csafeloader_config_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "config.yml"
    cfg.write_text(
        "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\ndisplay.language: fr\n",
        encoding="utf-8",
    )
    parsed = desktop_feed._read_config_values(cfg)
    assert parsed == {"hosting": "test", "model_name": "mock", "display.language": "fr"}
    assert desktop_feed._read_config_values(tmp_path / "missing.yml") == {}
    bad = tmp_path / "bad.yml"
    bad.write_text(":\n  - [unclosed\n", encoding="utf-8")
    assert desktop_feed._read_config_values(bad) is None

    executors = ServerExecutors(interactive_workers=1, background_workers=1)
    feed = desktop_feed.DesktopFeed(tmp_path, executors=executors)
    try:
        sub = feed.subscribe(baseline_completion_sequence=0)
        await feed.presence.update_off_loop(
            sub.id,
            can_notify=True,
            can_notify_kinds=["complete"],
            executors=executors,
        )
        record = delivery_record_path(feed.presence.instance_id, tmp_path)
        assert record.exists()

        main_tid = threading.get_ident()
        write_tids: list[int] = []
        real_write = feed.presence._write

        def spy_write(*, expected_gen: int | None = None, prune: bool = True) -> None:
            write_tids.append(threading.get_ident())
            real_write(expected_gen=expected_gen, prune=prune)

        monkeypatch.setattr(feed.presence, "_write", spy_write)
        await feed.unsubscribe_off_loop(sub)
        assert sub.id not in feed.subscribers
        assert not record.exists()
        assert write_tids and write_tids[0] != main_tid

        # Legacy _unsubscribe_off_loop alias still delegates cleanly.
        sub2 = feed.subscribe(baseline_completion_sequence=0)
        await feed.presence.update_off_loop(
            sub2.id,
            can_notify=True,
            can_notify_kinds=["complete"],
            executors=executors,
        )
        assert record.exists()
        write_tids.clear()
        await feed._unsubscribe_off_loop(sub2)
        assert sub2.id not in feed.subscribers
        assert not record.exists()
        assert write_tids and write_tids[0] != main_tid

        # Starlette runs SSE disconnect cleanup inside an already-cancelled
        # anyio.CancelScope; unsubscribe_off_loop MUST still revoke and unlink
        # the on-disk delivery lease file immediately.
        from anyio import CancelScope

        sub3 = feed.subscribe(baseline_completion_sequence=0)
        await feed.presence.update_off_loop(
            sub3.id,
            can_notify=True,
            can_notify_kinds=["complete"],
            executors=executors,
        )
        assert record.exists()
        with CancelScope() as scope:
            scope.cancel()
            await feed.unsubscribe_off_loop(sub3)
        assert sub3.id not in feed.subscribers
        assert feed.presence.claims_snapshot() == ()
        assert not record.exists(), "cancelled CancelScope left stale delivery lease on disk"
    finally:
        await feed.close()
        executors.shutdown(wait=True)


@pytest.mark.asyncio
async def test_desktop_presence_route_awaits_update_off_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executors = ServerExecutors(interactive_workers=1, background_workers=1)
    feed = desktop_feed.DesktopFeed(tmp_path, executors=executors)
    sub = feed.subscribe(baseline_completion_sequence=0)
    calls: list[str] = []

    def forbid_sync_update(*_a: Any, **_kw: Any) -> None:
        raise AssertionError("POST /v1/desktop/presence must not call sync presence.update")

    real_async = feed.presence.update_off_loop

    async def spy_async(sub_id: str, **kwargs: Any) -> None:
        calls.append(sub_id)
        await real_async(sub_id, **kwargs)

    monkeypatch.setattr(feed.presence, "update", forbid_sync_update)
    monkeypatch.setattr(feed.presence, "update_off_loop", spy_async)
    monkeypatch.setattr(routes_mod, "feed", lambda _req: feed)

    req: Any = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(executors=executors)))
    body = routes_mod.PresenceBeat(
        subscription_id=sub.id,
        can_notify=True,
        can_notify_kinds=["complete"],
        session_id="c" * 12,
    )
    try:
        resp = await routes_mod.desktop_presence(body, req)
        assert resp.status == 200
        assert calls == [sub.id]
        assert delivery_record_path(feed.presence.instance_id, tmp_path).exists()

        # SSE disconnect release_once() must call unsubscribe_off_loop, not sync unsubscribe.
        unsub_calls: list[str] = []

        def forbid_sync_unsub(*_a: Any, **_kw: Any) -> None:
            raise AssertionError("SSE disconnect must not call sync engine.unsubscribe")

        real_unsub_async = feed.unsubscribe_off_loop

        async def spy_unsub_async(subscription: Any) -> None:
            unsub_calls.append(subscription.id)
            await real_unsub_async(subscription)

        monkeypatch.setattr(feed, "unsubscribe", forbid_sync_unsub)
        monkeypatch.setattr(feed, "unsubscribe_off_loop", spy_unsub_async)
        stream_req: Any = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(executors=executors, desktop_sessions=None))
        )
        stream_resp = await routes_mod.desktop_events(stream_req)
        assert stream_resp.background is not None
        await stream_resp.background()
        assert len(unsub_calls) == 1
    finally:
        await feed.close()
        executors.shutdown(wait=True)


# ---------------------------------------------------------------------------
# B. cwd.json fast locate, skip probe_cwd, _locate_cache LRU, coalesced cold & cliff
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_locate_fast_and_locate_use_cwd_json_and_enforce_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "5e65a62fc9a9"
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True)
    work_a = tmp_path / "proj-a"
    work_b = tmp_path / "proj-b"
    work_a.mkdir()
    work_b.mkdir()

    pool = DesktopSessions(tmp_path)
    try:
        # Bare remnant with cwd.json but NO transcript/activity must NOT open.
        assert write_session_cwd(sdir, str(work_a), source="birth") is True
        assert pool._locate_fast(sid) is None
        with pytest.raises(KeyError):
            pool._locate(sid)

        # Add real transcript activity (no desktop.json, no checkpoint row).
        await Transcript(sdir).append_message(
            Message(role="user", content=[TextContent(text="tui session")])
        )

        def forbid_transcript_walk(*_a: Any, **_kw: Any) -> Any:
            raise AssertionError("cwd.json session must not walk transcript for checkpoint")

        monkeypatch.setattr(ds, "read_latest_custom", forbid_transcript_walk)

        located = pool._locate_fast(sid)
        assert located is not None
        assert located.cwd == str(work_a)
        assert located.marker_cwd is None
        # Memo hit works and invalidates when cwd.json updates.
        assert pool._locate_fast(sid) == located
        assert write_session_cwd(sdir, str(work_b), source="runtime") is True
        moved = pool._locate_fast(sid)
        assert moved is not None and moved.cwd == str(work_b) and moved.marker_cwd is None

        # _locate() also resolves cwd.json without scanning transcript.
        located_full = pool._locate(sid)
        assert located_full is not None
        assert located_full.cwd == str(work_b)
        assert located_full.marker_cwd is None

        # Origin backfill to subagent immediately invalidates _locate_fast.
        (sdir / ORIGIN_NAME).write_text(json.dumps({"origin": ORIGIN_SUBAGENT}), encoding="utf-8")
        assert pool._locate_fast(sid) is None
        (sdir / ORIGIN_NAME).unlink()

        # Relative path or session-dir self-path or symlink is rejected.
        (sdir / CWD_RECORD_NAME).write_text(json.dumps({"v": 1, "cwd": "relative/path"}))
        assert pool._locate_fast(sid) is None
        (sdir / CWD_RECORD_NAME).write_text(json.dumps({"v": 1, "cwd": str(sdir)}))
        assert pool._locate_fast(sid) is None
        target = tmp_path / "ext_cwd.json"
        target.write_text(json.dumps({"v": 1, "cwd": str(work_a)}))
        (sdir / CWD_RECORD_NAME).unlink()
        os.symlink(target, sdir / CWD_RECORD_NAME)
        assert pool._locate_fast(sid) is None
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_acquire_skips_probe_cwd_when_marker_cwd_is_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "5e65a62fc9a0"
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    write_session_cwd(sdir, str(work), source="birth")
    await Transcript(sdir).append_message(
        Message(role="user", content=[TextContent(text="hello from cli")])
    )

    async def fake_cold(*_a: Any, **_kw: Any) -> Any:
        return SimpleNamespace(
            is_cold=True,
            cold_reason="no-runtime",
            attaching=False,
            verified_at=None,
            dispose=lambda: asyncio.sleep(0),
            attach_existing=lambda *_a, **_kw: asyncio.sleep(0, False),
            set_refresh_callback=lambda _cb: None,
            set_local_cwd_callback=lambda _cb: None,
            subscribe=lambda _cb: lambda: None,
            subscribe_frontend=lambda _cb: SimpleNamespace(unsubscribe=lambda: None),
            supplements_for=lambda *_a, **_kw: asyncio.sleep(0, {}),
            _runtime_record=None,
            frontend_state=FrontendSessionState(session_id=sid, epoch="e-cli", cwd=str(work)),
        )

    async def idle_attention(self: Any) -> None:
        await asyncio.Event().wait()

    def forbid_unconfirmed(*_a: Any, **_kw: Any) -> bool:
        raise AssertionError("_cwd_is_unconfirmed must not be spawned when marker_cwd is None")

    monkeypatch.setattr(ds.AttachedSession, "cold", fake_cold)
    monkeypatch.setattr(ds.DesktopSessionBridge, "_poll_attention", idle_attention)
    monkeypatch.setattr(ds, "_cwd_is_unconfirmed", forbid_unconfirmed)

    pool = DesktopSessions(tmp_path)
    try:
        async with pool.session(sid, read=True, allow_draft=True, interactive_open=True) as bridge:
            assert bridge.cwd == str(work)
            assert bridge.cwd_unconfirmed is False
            assert bridge._pending_unconfirmed_task is None
            assert bridge._unconfirmed_probe is None
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_locate_cache_lru_cap_evicts_oldest_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ds, "_LOCATE_CACHE_MAX_ENTRIES", 4)
    pool = DesktopSessions(tmp_path)
    try:
        sids = [f"loc{i:09d}" for i in range(6)]
        for sid in sids:
            sdir = tmp_path / "sessions" / sid
            sdir.mkdir(parents=True)
            (sdir / "desktop.json").write_text(json.dumps({"version": 1, "cwd": str(tmp_path)}))
        for sid in sids[:4]:
            assert pool._locate_fast(sid) is not None
        # Refresh sids[0] so sids[1] becomes the LRU victim.
        assert pool._locate_fast(sids[0]) is not None
        assert pool._locate_fast(sids[4]) is not None
        assert pool._locate_fast(sids[5]) is not None
        assert len(pool._locate_cache) == 4
        assert sids[0] in pool._locate_cache
        assert sids[1] not in pool._locate_cache
        assert sids[2] not in pool._locate_cache
    finally:
        await pool.close()


async def _seed_rich_journal(
    root: Path,
    sid: str,
    *,
    padding_after_checkpoint_bytes: int = 0,
    title: str = "Phase 8 Title",
    spend_micro: int = 2_500_000,
) -> Path:
    sdir = root / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    transcript = Transcript(sdir)
    await transcript.append_message(
        Message(role="user", content=[TextContent(text="initial question")])
    )
    checkpoint_state = FrontendSessionState(
        session_id=sid,
        epoch=f"e-{sid}",
        cwd=str(root),
        conversation_title=title,
        todos=[
            TodoPhaseState(
                name="Phase 8",
                items=[TodoItemState(text="verify phase 8", status="completed")],
            )
        ],
    )
    await transcript.append_custom(
        FRONTEND_CHECKPOINT_CUSTOM_TYPE,
        {"state": checkpoint_state.model_dump(mode="json")},
    )
    if padding_after_checkpoint_bytes > 0:
        # Append dense non-usage tool/assistant rows directly so we can build
        # realistic multi-MB tails quickly without quadratic transcript rewrites.
        jpath = sdir / "transcript.jsonl"
        payload_chunk = "x" * (64 * 1024)
        written = 0
        idx = 0
        with jpath.open("a", encoding="utf-8") as handle:
            while written < padding_after_checkpoint_bytes:
                line = (
                    json.dumps(
                        {
                            "id": f"pad{idx}",
                            "ts": 100.0 + idx,
                            "type": "message",
                            "payload": {
                                "kind": "message",
                                "role": "assistant",
                                "content": [{"type": "text", "text": payload_chunk}],
                            },
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                handle.write(line)
                written += len(line.encode("utf-8"))
                idx += 1
        transcript = Transcript(sdir)
    spend = SessionSpend(
        micro=spend_micro,
        calls=3,
        priced_calls=3,
        unpriced_calls=0,
    )
    await transcript.append_custom(SESSION_SPEND_CUSTOM_TYPE, spend.to_details())
    await transcript.append_message(
        Message(
            role="assistant",
            content=[TextContent(text="done")],
            usage=Usage(
                input_tokens=1200,
                output_tokens=200,
                provider="test",
                model_id="mock",
            ),
        )
    )
    return sdir


@pytest.mark.asyncio
async def test_cold_open_coalesces_offload_hops_and_matches_eager_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "config.yml").write_text(
        "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n",
        encoding="utf-8",
    )
    sid = "coalesce0001"
    await _seed_rich_journal(tmp_path, sid, title="Coalesced Session")
    replay_cache.replay_cache().clear()

    # Build eager baseline and file cold metadata record.
    eager = await AttachedSession.cold(
        sid,
        config_dir=tmp_path,
        cwd=str(tmp_path),
        takeover_factory=_never_take_over,
        deferred_history=False,
    )
    try:
        eager_title = eager.frontend_state.conversation_title
        eager_todos = list(eager.frontend_state.todos)
        eager_cost = eager.frontend_state.cumulative_parent_cost
    finally:
        await eager.dispose()

    offload_names: list[str] = []
    real_offload = open_io.offload

    async def spy_offload(fn: Any, *args: Any, **kwargs: Any) -> Any:
        offload_names.append(getattr(fn, "__name__", str(fn)))
        return await real_offload(fn, *args, **kwargs)

    monkeypatch.setattr(open_io, "offload", spy_offload)
    facade = await AttachedSession.cold(
        sid,
        config_dir=tmp_path,
        cwd=str(tmp_path),
        takeover_factory=_never_take_over,
        deferred_history=True,
    )
    try:
        assert facade._deferred_history is not None
        assert len(offload_names) <= 3, f"expected <=3 coalesced hops, got {offload_names}"
        assert "_cold_record_or_tail_proof" in offload_names
        assert "_restore_goal_and_prepare_cold_install" in offload_names
        assert facade.frontend_state.conversation_title == eager_title == "Coalesced Session"
        assert list(facade.frontend_state.todos) == eager_todos
        assert facade.frontend_state.cumulative_parent_cost == eager_cost
    finally:
        await facade.dispose()

    # Forked session (origin.json present) also folds spend_boundary into the
    # _cold_record_or_tail_proof hop rather than adding an extra thread hop.
    (tmp_path / "sessions" / sid / ORIGIN_NAME).write_text(
        json.dumps({"origin": "fork", "spend_session_id": sid}), encoding="utf-8"
    )
    offload_names.clear()
    fork_facade = await AttachedSession.cold(
        sid,
        config_dir=tmp_path,
        cwd=str(tmp_path),
        takeover_factory=_never_take_over,
        deferred_history=True,
    )
    try:
        assert fork_facade._deferred_history is not None
        assert fork_facade._cold_boundary is not None
        assert fork_facade._cold_boundary.session_id == sid
        assert "spend_boundary" not in offload_names
        assert len(offload_names) <= 3, f"forked open hops: {offload_names}"
    finally:
        await fork_facade.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_companion", [True, False])
async def test_below_tail_presence_cliff_avoids_eager_history_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_companion: bool
) -> None:
    (tmp_path / "config.yml").write_text(
        "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n",
        encoding="utf-8",
    )
    sid = "be56520a2f6c" if with_companion else "be56520a2f6d"
    index_read_model.reset_for_tests()
    transcript_index._reset_for_tests()
    replay_cache.replay_cache().clear()

    if with_companion:
        # Seed checkpoint first, publish SQLite companion at covered_end, then
        # append >4.5 MiB delta so replay_cache._cold_metadata_from_index hits
        # its 4 MiB delta cap and our extended companion scanner takes over.
        sdir = await _seed_rich_journal(
            tmp_path, sid, padding_after_checkpoint_bytes=0, title="Extended Companion"
        )
        idx = transcript_index.refresh_index(tmp_path, sid)
        assert idx is not None
        assert index_read_model.publish(tmp_path, sid, idx) is not None
        # Append >8.5 MiB of padding + fresh spend & usage so BOTH the 4 MiB
        # companion cap AND the 8 MiB read_cold_tail recovery window are exceeded.
        jpath = sdir / "transcript.jsonl"
        payload_chunk = "z" * (64 * 1024)
        written = 0
        row_i = 0
        with jpath.open("a", encoding="utf-8") as handle:
            while written < 9 * 1024 * 1024:
                line = (
                    json.dumps(
                        {
                            "id": f"delta{row_i}",
                            "ts": 500.0 + row_i,
                            "type": "message",
                            "payload": {
                                "kind": "message",
                                "role": "assistant",
                                "content": [{"type": "text", "text": payload_chunk}],
                            },
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                handle.write(line)
                written += len(line.encode("utf-8"))
                row_i += 1
        transcript = Transcript(sdir)
        new_spend = SessionSpend(micro=4_200_000, calls=5, priced_calls=5, unpriced_calls=0)
        await transcript.append_custom(SESSION_SPEND_CUSTOM_TYPE, new_spend.to_details())
        await transcript.append_message(
            Message(
                role="assistant",
                content=[TextContent(text="final")],
                usage=Usage(
                    input_tokens=3000,
                    output_tokens=400,
                    provider="test",
                    model_id="mock",
                ),
            )
        )
        expected_title = "Extended Companion"
        expected_cost = 4.2
    else:
        # No companion at all; checkpoint is >9 MiB before EOF so read_cold_tail
        # returns decline("below_tail_presence") and deep checkpoint recovery wins.
        await _seed_rich_journal(
            tmp_path,
            sid,
            padding_after_checkpoint_bytes=9 * 1024 * 1024,
            title="Deep Checkpoint",
            spend_micro=3_750_000,
        )
        expected_title = "Deep Checkpoint"
        expected_cost = 3.75

    # Ensure cold_replay/<sid>.json is absent before the deferred open.
    meta_path = cold_metadata.cold_metadata_path(tmp_path, sid)
    if meta_path.exists():
        meta_path.unlink()

    async def forbid_eager_history(self: Any, *_a: Any, **_kw: Any) -> None:
        raise AssertionError("deferred_history=True fell back to eager _load_history()")

    monkeypatch.setattr(AttachedSession, "_load_history", forbid_eager_history)

    facade = await AttachedSession.cold(
        sid,
        config_dir=tmp_path,
        cwd=str(tmp_path),
        takeover_factory=_never_take_over,
        deferred_history=True,
    )
    try:
        assert facade._deferred_history is not None
        assert facade.frontend_state.conversation_title == expected_title
        assert facade.frontend_state.cumulative_parent_cost == pytest.approx(expected_cost)
        assert meta_path.exists(), "recovery must file cold_replay/<sid>.json for subsequent hits"
    finally:
        await facade.dispose()


# ---------------------------------------------------------------------------
# C. Broadened _frontend offload + pre-encoded SSE, AttachClient FIFO, prewarm & LRU
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["job_trajectory_appends", "live_events", "asks", "todos"],
)
async def test_frontend_broadened_offload_and_preencoded_sse_byte_equivalence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    bridge = DesktopSessionBridge(tmp_path, "sess-p8", str(tmp_path))
    bridge._trajectory_watches["job-1"] = 1

    sub_full = DesktopSubscription(
        inline_ui=True, inline_ui_provider_login=True, inline_ui_image_grid=True
    )
    sub_no_ui = DesktopSubscription(
        inline_ui=False, inline_ui_provider_login=False, inline_ui_image_grid=False
    )
    sub_no_pl = DesktopSubscription(
        inline_ui=True, inline_ui_provider_login=False, inline_ui_image_grid=False
    )
    for sub in (sub_full, sub_no_ui, sub_no_pl):
        bridge.subscribers[sub.id] = sub

    main_tid = threading.get_ident()
    build_tids: list[int] = []
    real_build = bridge._build_frontend_payload

    def spy_build(update: FrontendUpdate, **kwargs: Any) -> dict[str, Any]:
        build_tids.append(threading.get_ident())
        return real_build(update, **kwargs)

    monkeypatch.setattr(bridge, "_build_frontend_payload", spy_build)

    # Track any large dict serialized by row_clip.wire_json on MainThread.
    main_dict_encodes: list[Any] = []
    real_wire_json = row_clip.wire_json

    def spy_wire_json(value: Any) -> str:
        if threading.get_ident() == main_tid and isinstance(value, dict):
            main_dict_encodes.append(value)
        return real_wire_json(value)

    monkeypatch.setattr(row_clip, "wire_json", spy_wire_json)

    if case == "job_trajectory_appends":
        update = FrontendUpdate(
            epoch="e1",
            sequence=1,
            changes={},
            job_trajectory_appends={
                "job-1": [{"seq": i, "text": f"step-{i}-🚀-Привет"} for i in range(20)]
            },
        )
    elif case == "live_events":
        # Include an inline_ui placement (provider_login + image_grid) to exercise
        # every PreEncodedFrame variant path.
        events: list[dict[str, Any]] = [
            {"id": f"ev-{i}", "type": "message_update", "text": f"chunk-{i}-日本語"}
            for i in range(18)
        ]
        events.append(
            {
                "id": "ev-ui",
                "type": "message_end",
                "inline_ui": {
                    "version": 1,
                    "messages": {
                        "m-1": {
                            "version": 1,
                            "widgets": [
                                {
                                    "offset": 0,
                                    "payload": {
                                        "type": "provider-login",
                                        "target": {"kind": "model_provider", "id": "openai"},
                                    },
                                },
                                {
                                    "offset": 10,
                                    "span": 4,
                                    "payload": {
                                        "type": "image_grid",
                                        "title": "Gallery",
                                        "columns": 2,
                                        "images": [{"src": "/tmp/a.png"}],
                                    },
                                },
                            ],
                        }
                    },
                },
            }
        )
        update = FrontendUpdate(epoch="e1", sequence=1, changes={"live_events": events})
    elif case == "asks":
        update = FrontendUpdate(
            epoch="e1",
            sequence=1,
            changes={
                "asks": [{"id": f"ask-{i}", "question": f"Q{i}?"} for i in range(18)],
            },
        )
    else:
        update = FrontendUpdate(
            epoch="e1",
            sequence=1,
            changes={
                "todos": [
                    {"id": f"t-{i}", "content": f"item {i}", "status": "pending"} for i in range(18)
                ]
            },
        )

    bridge._frontend(update)
    drain = bridge._frontend_drain_task
    assert drain is not None, f"{case} must trigger off-loop drain"
    await asyncio.wait_for(drain, timeout=5.0)

    assert build_tids and build_tids[0] != main_tid
    assert main_dict_encodes == [], "MainThread must not wire_json-encode offloaded payload dicts"

    # Verify exact byte-for-byte parity on every subscriber variant!
    sub_frames: dict[str, PreEncodedFrame] = {}
    for name, sub in (("full", sub_full), ("no_ui", sub_no_ui), ("no_pl", sub_no_pl)):
        queued = sub.queue.get_nowait()
        assert queued is not None
        frame, size = queued
        assert isinstance(frame, PreEncodedFrame)
        sub_frames[name] = frame
        expected = PreEncodedFrame(dict(frame))
        assert frame.sse_chunk == expected.sse_chunk
        assert frame.byte_len == expected.byte_len == size
        assert frame.with_provider_login(False).sse_chunk == (
            expected.with_provider_login(False).sse_chunk
        )
        assert frame.with_provider_login(True).sse_chunk == (
            expected.with_provider_login(True).sse_chunk
        )
        assert frame.without_inline_ui().sse_chunk == expected.without_inline_ui().sse_chunk
        for pl_cap in (False, True):
            for ig_cap in (False, True):
                assert (
                    frame.for_inline_ui(provider_login=pl_cap, image_grid=ig_cap).sse_chunk
                    == expected.for_inline_ui(provider_login=pl_cap, image_grid=ig_cap).sse_chunk
                )
    if case == "live_events":
        # Verify the valid envelope produced all 4 genuinely distinct inline_ui variants.
        full_frame = sub_frames["full"]
        variant_chunks = {
            full_frame.for_inline_ui(provider_login=pl_cap, image_grid=ig_cap).sse_chunk
            for pl_cap in (False, True)
            for ig_cap in (False, True)
        }
        assert len(variant_chunks) == 4
        assert sub_frames["no_ui"].sse_chunk != full_frame.sse_chunk
        assert sub_frames["no_pl"].sse_chunk != full_frame.sse_chunk


@pytest.mark.asyncio
async def test_attach_client_pump_offloads_large_frames_and_preserves_strict_fifo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reader = asyncio.StreamReader(limit=2 * 1024 * 1024)
    received: list[int] = []
    client = AttachClient(
        lambda _p: None,
        lambda _reason: None,
        on_event=lambda data: received.append(int(data["n"])),
    )
    client._reader = reader
    client._connected = True

    offloaded_sizes: list[int] = []
    real_to_thread = asyncio.to_thread

    async def spy_to_thread(fn: Any, *args: Any, **kwargs: Any) -> Any:
        if fn is attach_client._decode_frame_line:
            line = args[0]
            offloaded_sizes.append(len(line))
            # Delay first large decode to verify subsequent small frames wait in FIFO.
            if len(offloaded_sizes) == 1:
                await asyncio.sleep(0.05)
        return await real_to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(attach_client.asyncio, "to_thread", spy_to_thread)

    big_pad = "A" * (attach_client._LARGE_FRAME_JSON_OFFLOAD_BYTES + 2048)
    frames = [
        {"op": "event", "data": {"n": 1, "pad": "small"}},
        {"op": "event", "data": {"n": 2, "pad": big_pad}},
        {"op": "event", "data": {"n": 3, "pad": "small-after-big"}},
        {"op": "event", "data": {"n": 4, "pad": big_pad}},
        {"op": "event", "data": {"n": 5, "pad": "tail-small"}},
    ]
    for frame in frames:
        reader.feed_data((json.dumps(frame) + "\n").encode("utf-8"))
    reader.feed_eof()

    await asyncio.wait_for(client._pump(), timeout=5.0)

    assert received == [1, 2, 3, 4, 5], f"FIFO broken: {received}"
    assert len(offloaded_sizes) == 2
    assert all(sz > attach_client._LARGE_FRAME_JSON_OFFLOAD_BYTES for sz in offloaded_sizes)


@pytest.mark.asyncio
async def test_warm_replay_cache_skips_oversized_and_large_valid_record_journals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(index_prewarm, "free_bytes", lambda _root=None: 1 << 40)
    monkeypatch.setattr(index_prewarm, "load_per_cpu", lambda: 0.0)
    replay_cache.replay_cache().clear()

    # 1. Oversized journal (> _WARM_REPLAY_MAX_RAW_BYTES) is skipped unconditionally.
    big_dir = tmp_path / "sessions" / "oversized001"
    big_dir.mkdir(parents=True)
    big_journal = big_dir / "transcript.jsonl"
    big_journal.write_text(
        json.dumps(
            {
                "id": "u1",
                "ts": 1.0,
                "type": "message",
                "payload": {
                    "kind": "message",
                    "role": "user",
                    "content": [{"type": "text", "text": "x" * 6000}],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(index_prewarm, "_WARM_REPLAY_MAX_RAW_BYTES", 4096)

    builds: list[str] = []
    real_build = index_prewarm.build_cold_replay

    def spy_build(directory: Path, **kwargs: Any) -> Any:
        builds.append(Path(directory).name)
        return real_build(directory, **kwargs)

    monkeypatch.setattr(index_prewarm, "build_cold_replay", spy_build)
    assert index_prewarm.sessions_needing_replay(tmp_path) == []
    assert await index_prewarm.warm_replay_cache(tmp_path) == 0
    assert builds == []

    # Oversized journals MUST still be included in _newest_journals() and
    # warm_model_metadata() (model metadata does not replay messages into RAM).
    assert "oversized001" in index_prewarm._newest_journals(tmp_path, limit=4)
    resolved_models: list[str] = []
    monkeypatch.setattr(
        index_prewarm,
        "_resolve_model",
        lambda _root, sid: (resolved_models.append(sid) or True),
    )
    assert await index_prewarm.warm_model_metadata(tmp_path) == 1
    assert resolved_models == ["oversized001"]

    # 2. Journal within raw cap, larger than valid-record cap: first boot files
    # cold_replay/<sid>.json; second boot (empty RAM cache) skips re-parsing!
    monkeypatch.setattr(index_prewarm, "_WARM_REPLAY_MAX_RAW_BYTES", 24 * 1024 * 1024)
    monkeypatch.setattr(index_prewarm, "_WARM_REPLAY_VALID_RECORD_MAX_BYTES", 1024)
    med_dir = tmp_path / "sessions" / "medium000001"
    med_dir.mkdir(parents=True)
    med_journal = med_dir / "transcript.jsonl"
    med_journal.write_text(
        json.dumps(
            {
                "id": "u1",
                "ts": 10.0,
                "type": "message",
                "payload": {
                    "kind": "message",
                    "role": "user",
                    "content": [{"type": "text", "text": "y" * 2048}],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    # Remove the oversized fixture so only medium000001 is present.
    big_journal.unlink()
    big_dir.rmdir()

    assert await index_prewarm.warm_replay_cache(tmp_path) == 1
    assert builds == ["medium000001"]
    assert cold_metadata.cold_metadata_path(tmp_path, "medium000001").exists()

    # Next boot: RAM cache cleared, on-disk witness still valid, > 1 KiB -> 0 parses!
    replay_cache.replay_cache().clear()
    builds.clear()
    assert await index_prewarm.warm_replay_cache(tmp_path) == 0
    assert builds == []


def test_no_anchor_needed_and_library_indexer_cwd_cache_lru_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # _NO_ANCHOR_NEEDED LRU bound (OrderedDict).
    monkeypatch.setattr(index_prewarm, "_NO_ANCHOR_NEEDED_MAX", 4)
    monkeypatch.setattr(index_prewarm, "_NO_ANCHOR_NEEDED", OrderedDict())
    for i in range(4):
        index_prewarm._record_no_anchor_needed(f"dir-{i}", (i, i * 10))
    # Touch dir-0 so dir-1 becomes LRU victim.
    index_prewarm._record_no_anchor_needed("dir-0", (0, 0))
    index_prewarm._record_no_anchor_needed("dir-4", (4, 40))
    index_prewarm._record_no_anchor_needed("dir-5", (5, 50))
    assert len(index_prewarm._NO_ANCHOR_NEEDED) == 4
    assert "dir-0" in index_prewarm._NO_ANCHOR_NEEDED
    assert "dir-1" not in index_prewarm._NO_ANCHOR_NEEDED
    assert "dir-2" not in index_prewarm._NO_ANCHOR_NEEDED

    # Plain dict monkeypatch compatibility (mirrors test_index_prewarm.py:367).
    monkeypatch.setattr(index_prewarm, "_NO_ANCHOR_NEEDED", {})
    for i in range(6):
        index_prewarm._record_no_anchor_needed(f"plain-{i}", (i, i))
    assert len(index_prewarm._NO_ANCHOR_NEEDED) == 4

    # LibraryIndexer._cwd_cache LRU bound.
    idx = LibraryIndexer(tmp_path, home=str(tmp_path))
    monkeypatch.setattr(LibraryIndexer, "_CWD_CACHE_MAX_ENTRIES", 4)
    monkeypatch.setattr(
        "local_operator.library.indexer.files_service.session_cwd",
        lambda _cfg, sid, _sdir: f"/tmp/{sid}",
    )
    for i in range(4):
        assert idx._cwd(f"s{i}", tmp_path / "sessions" / f"s{i}") == f"/tmp/s{i}"
    # Refresh s0 via cache hit so s1 is evicted next.
    assert idx._cwd("s0", tmp_path / "sessions" / "s0") == "/tmp/s0"
    assert idx._cwd("s4", tmp_path / "sessions" / "s4") == "/tmp/s4"
    assert idx._cwd("s5", tmp_path / "sessions" / "s5") == "/tmp/s5"
    assert len(idx._cwd_cache) == 4
    assert "s0" in idx._cwd_cache
    assert "s1" not in idx._cwd_cache
    assert "s2" not in idx._cwd_cache


@pytest.mark.asyncio
@pytest.mark.parametrize("with_order_ids", [True, False])
async def test_order_only_building_on_resident_bridge_emits_journal_order_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_order_ids: bool
) -> None:
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from local_operator.config import ConfigManager
    from local_operator.session.runtime.types import JOURNAL_ORDER_EVENT

    token = "synthetic-order-only-phase8-token"
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    transcript_index._reset_for_tests()
    index_read_model.reset_for_tests()

    sid = "abcdef000088" if with_order_ids else "abcdef000089"
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True)
    (sdir / "desktop.json").write_text(
        json.dumps({"version": 1, "cwd": str(tmp_path)}), encoding="utf-8"
    )
    rows = [
        {
            "id": "u-0",
            "ts": 1_700_000_000.0,
            "type": "message",
            "payload": {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        },
        {
            "id": "a-0",
            "ts": 1_700_000_001.0,
            "type": "message",
            "payload": {"role": "assistant", "content": [{"type": "text", "text": "hello"}]},
        },
    ]
    (sdir / "transcript.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows),
        encoding="utf-8",
    )

    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    app.state.serve_retiring = False
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(routes_mod.router)

    # Mount a resident bridge with a live journal_order subscriber.
    bridge = DesktopSessionBridge(tmp_path, sid, str(tmp_path))
    sub = bridge.subscribe(journal_order=True)
    pool.bridges[sid] = bridge

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://localhost",
            headers={"Authorization": f"Bearer {token}"},
        ) as client:
            params: dict[str, Any] = {"journal_order": "1", "order_only": "1"}
            if with_order_ids:
                params["order_ids"] = ["u-0"]
            resp = await client.get(f"/v1/desktop/sessions/{sid}", params=params)
            assert resp.status_code == 200, resp.text
            history = resp.json()["result"]["payload"]["history"]
            assert history["journal_order_state"] == "building"

        # Resident bridge must have armed _order_correction and emitted journal_order_ready.
        correction = bridge._order_correction
        assert correction is not None, "order_only=1 building must arm bridge._order_correction"
        await asyncio.wait_for(correction, timeout=10.0)

        events: list[dict[str, Any]] = []
        while not sub.queue.empty():
            item = sub.queue.get_nowait()
            if item is not None:
                frame, _size = item
                if (
                    frame.get("type") == "event"
                    and frame.get("payload", {}).get("type") == JOURNAL_ORDER_EVENT
                ):
                    events.append(frame["payload"])
        assert events, "resident SSE subscriber never received journal_order_ready"
        assert events[0]["journal_generation"]
        if with_order_ids:
            assert any(
                row.get("id") == "u-0" and row.get("journal_seq") == 0
                for row in events[0].get("rows", [])
            )
        else:
            assert events[0]["rows"] == []
    finally:
        await pool.close()
        transcript_index._reset_for_tests()
        index_read_model.reset_for_tests()


@pytest.mark.asyncio
async def test_corrupt_tail_after_companion_declines_without_index_extended(
    tmp_path: Path,
) -> None:
    """Corrupt line after a published companion must decline to eager, not index_extended."""
    from local_operator.session.attached import _cold_record_or_tail_proof

    (tmp_path / "config.yml").write_text(
        "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n",
        encoding="utf-8",
    )
    sid = "badtail00001"
    index_read_model.reset_for_tests()
    transcript_index._reset_for_tests()
    replay_cache.replay_cache().clear()

    sdir = await _seed_rich_journal(tmp_path, sid, title="Corrupt Tail Test")
    idx = transcript_index.refresh_index(tmp_path, sid)
    assert idx is not None
    assert index_read_model.publish(tmp_path, sid, idx) is not None

    # Append a 17-byte corrupt line (no cold_meta keywords, starts with '{', ends with '}').
    with (sdir / "transcript.jsonl").open("ab") as handle:
        handle.write(b'{"corrupt": bad}\n')

    meta_path = cold_metadata.cold_metadata_path(tmp_path, sid)
    if meta_path.exists():
        meta_path.unlink()

    witness = replay_cache.replay_key(
        sdir,
        through_id=None,
        strict_cut=False,
        checkpoint_types=(FRONTEND_CHECKPOINT_CUSTOM_TYPE,),
        opportunistic_types=(SESSION_SPEND_CUSTOM_TYPE,),
    )
    assert witness is not None
    stats: dict[str, Any] = {}
    record, hit = _cold_record_or_tail_proof(witness, meta_path, stats)
    assert record is None and hit is False
    assert stats.get("decline_reason") == "malformed_tail"
    assert stats.get("proof_mode") == "declined"
    assert not meta_path.exists()

    # Full cold open with deferred_history=True falls back cleanly to eager replay.
    facade = await AttachedSession.cold(
        sid,
        config_dir=tmp_path,
        cwd=str(tmp_path),
        takeover_factory=_never_take_over,
        deferred_history=True,
    )
    try:
        assert facade._deferred_history is None
        assert facade.frontend_state.conversation_title == "Corrupt Tail Test"
    finally:
        await facade.dispose()
