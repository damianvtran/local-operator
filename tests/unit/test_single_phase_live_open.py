"""Regression tests for single-phase live session open (<300 ms, PR B)."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from collections.abc import MutableMapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from urllib.parse import urlencode

import pytest
from fastapi import FastAPI

from local_operator import procstate
from local_operator.harness.types import (
    AgentStartEvent,
    Message,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    NoticeEvent,
)
from local_operator.mobile import attach_client
from local_operator.mobile.types import SessionRecord
from local_operator.server.routes import desktop_sessions as routes_mod
from local_operator.server.utils import desktop_sessions as utils_mod
from local_operator.session import prefix_cache, transcript_index
from local_operator.session.attached import READ_FIRST_FRAME_GRACE_S, AttachedSession
from local_operator.session.frontend_state import (
    FRONTEND_CHECKPOINT_CUSTOM_TYPE,
    FrontendModelSpec,
    FrontendSessionState,
    FrontendStateStore,
    FrontendSync,
)
from local_operator.session.runtime import registry
from local_operator.session.transcript import (
    Transcript,
    _page_source_signature,
    flush_pending_prefix_saves,
    read_appended_entries_since,
    read_appended_messages_since,
)


def _no_takeover() -> Any:
    raise RuntimeError("takeover disabled in test")


def _write_jsonl_row(fh: Any, row: dict[str, Any]) -> None:
    fh.write((json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8"))


def _seed_journal(root: Path, sid: str, turns: int = 3) -> Path:
    sdir = root / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    jpath = sdir / "transcript.jsonl"
    ts = 1760000000.0
    with jpath.open("wb") as fh:
        for i in range(turns):
            _write_jsonl_row(
                fh,
                {
                    "id": f"u-{i}",
                    "ts": ts + i * 2,
                    "type": "message",
                    "payload": {
                        "role": "user",
                        "content": [{"type": "text", "text": f"prompt {i}"}],
                    },
                },
            )
            _write_jsonl_row(
                fh,
                {
                    "id": f"a-{i}",
                    "ts": ts + i * 2 + 1,
                    "type": "message",
                    "payload": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": f"reply {i}"}],
                    },
                },
            )
    return jpath


def _make_sync(
    sid: str,
    *,
    epoch: str = "live-epoch-1",
    live_cursor: str | None = None,
    streaming: bool = False,
    generation: int = 1,
    live_events: list[dict[str, Any]] | None = None,
) -> FrontendSync:
    model = FrontendModelSpec(provider="openai", model_id="gpt-5")
    snap = FrontendSessionState(
        session_id=sid,
        epoch=epoch,
        sequence=1,
        cwd="/tmp",
        selected_model=model,
        effective_model=model,
        history_cursor=live_cursor,
        streaming=streaming,
        generation=generation,
        live_events=list(live_events or []),
    )
    return FrontendSync(
        epoch=epoch,
        sequence=1,
        live_cursor=live_cursor,
        snapshot=snap,
    )


def _record(
    pid: int,
    sid: str,
    *,
    port: int = 43210,
    protocol: int = 2,
    busy: bool = False,
    heartbeat_at: float | None = None,
) -> SessionRecord:
    return SessionRecord(
        pid=pid,
        kind="tui",
        session_id=sid,
        conversation_name="test",
        cwd="/tmp",
        model_label="gpt-5",
        control_port=port,
        control_key="k" * 32,
        protocol=protocol,
        busy=busy,
        heartbeat_at=time.time() if heartbeat_at is None else heartbeat_at,
    )


def _write_pid_marker(root: Path, sid: str, pid: int) -> None:
    sdir = root / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / ".session.pid").write_text(str(pid), encoding="utf-8")


# ---------------------------------------------------------------------------
# Fix 1: skip dual full transcript replay + close [cold_snapshot, bind] gap
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_skip_local_history_replay_skips_both_bof_reads_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "skipreplay01"
    _seed_journal(tmp_path, sid, turns=4)

    viewer = await AttachedSession.cold(
        sid,
        config_dir=tmp_path,
        cwd=str(tmp_path),
        takeover_factory=_no_takeover,
        surface="desktop",
        deferred_history=True,
        skip_local_history_replay=True,
    )
    hydrate_calls = 0
    load_calls = 0

    async def boom_hydrate() -> None:
        nonlocal hydrate_calls
        hydrate_calls += 1
        raise AssertionError("hydrate_deferred_history must not run")

    async def boom_load(*args: Any, **kwargs: Any) -> None:
        nonlocal load_calls
        load_calls += 1
        raise AssertionError("_load_history must not run during local desktop bind")

    real_load = viewer._load_history
    monkeypatch.setattr(viewer, "hydrate_deferred_history", boom_hydrate)
    monkeypatch.setattr(viewer, "_load_history", boom_load)

    sync = _make_sync(sid, live_cursor="a-3", streaming=True, generation=7)
    viewer._install_frontend(sync.snapshot, publish=False)
    await viewer._load_frontend_history(sync)
    assert hydrate_calls == 0
    assert load_calls == 0
    assert "a-3" in viewer._durable_seed_ids

    # Synchronous history() stays fail-closed rather than lying with [].
    with pytest.raises(RuntimeError, match="not hydrated"):
        viewer.history()

    # Explicit materialize_history() can still hydrate on demand.
    monkeypatch.setattr(viewer, "_load_history", real_load)
    monkeypatch.setattr(
        viewer, "hydrate_deferred_history", AttachedSession.hydrate_deferred_history.__get__(viewer)
    )
    rows = await viewer.materialize_history()
    assert [m.id for m in rows][-2:] == ["u-3", "a-3"]
    await viewer.dispose()


@pytest.mark.asyncio
async def test_default_skip_local_history_replay_false_preserves_legacy_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "legacyrep001"
    _seed_journal(tmp_path, sid, turns=2)
    viewer = await AttachedSession.cold(
        sid,
        config_dir=tmp_path,
        cwd=str(tmp_path),
        takeover_factory=_no_takeover,
        surface="terminal",
    )
    assert viewer._skip_local_history_replay is False
    load_calls: list[str | None] = []
    real_load = viewer._load_history

    async def spy_load(live_cursor: str | None, **kwargs: Any) -> None:
        load_calls.append(live_cursor)
        await real_load(live_cursor, **kwargs)

    monkeypatch.setattr(viewer, "_load_history", spy_load)
    sync = _make_sync(sid, live_cursor="a-1")
    viewer._install_frontend(sync.snapshot, publish=False)
    await viewer._load_frontend_history(sync)
    assert load_calls == ["a-1"]
    assert [m.id for m in viewer.history()] == ["u-0", "a-0", "u-1", "a-1"]
    await viewer.dispose()


@pytest.mark.asyncio
async def test_warm_bridge_snapshot_owns_prefix_through_its_event_watermark(tmp_path: Path) -> None:
    sid = "c01d9a000002"
    _seed_journal(tmp_path, sid, turns=1)
    pool = utils_mod.DesktopSessions(tmp_path)
    try:
        async with pool.session(sid, read=True) as bridge:
            remote = bridge.remote
            assert remote is not None
            remote._ready_for_events = False  # _dial freezes the raw event lane
            remote._note_wire_answer()
            message = Message.assistant()
            prefix = Message.assistant("Go ", id=message.id)
            sync = _make_sync(
                sid,
                streaming=True,
                live_cursor="a-0",
                live_events=[
                    MessageStartEvent(message=message).model_dump(mode="json"),
                    MessageUpdateEvent(message=prefix).model_dump(mode="json"),
                ],
            )
            remote._install_frontend(sync.snapshot, publish=False)
            await remote._load_frontend_history(sync)

            def append(text: str) -> None:
                update = MessageUpdateEvent(message=message, delta=text)
                remote._on_wire_event(update.model_dump(mode="json"))

            append("go ")  # buffered behind the owner's sync
            remote._finish_sync()
            append("go ")  # a real repeated token, not a replay
            sub = bridge.subscribe(frontend_replace=True)
            frame = await bridge.snapshot(open_frame=True, on_capture=lambda _: append("!"))
            events = frame["payload"]["frontend"]["snapshot"]["live_events"]
            assert [e["type"] for e in events] == ["message_start", "message_update"]
            assert events[-1]["message"]["content"] == [{"type": "text", "text": "Go go go "}]
            assert events[-1]["delta"] == ""
            assert [
                f["payload"]["delta"]
                for f, _ in bridge.replay
                if f["seq"] > frame["seq"] and f["type"] == "event"
            ] == ["!"]
            assert (
                bridge.state()["snapshot"]["live_events"][-1]["message"]["content"][0]["text"]
                == "Go go go !"
            )
            settled = Message.assistant("Go go go !", id=message.id)
            remote._on_wire_event(MessageEndEvent(message=settled).model_dump(mode="json"))
            # The live-seed fold runs on the facade's serial applier; drain it
            # before reading the store synchronously.
            remote._flush_frontend_applies()
            assert not bridge.state()["snapshot"]["live_events"]

            # New generation on a warm connection, without another sync.
            message = Message.assistant()
            remote._on_wire_event(MessageStartEvent(message=message).model_dump(mode="json"))
            append("new")
            append(" text")
            remote._flush_frontend_applies()
            live = bridge.state()["snapshot"]["live_events"]
            assert live[-1]["message"]["content"][0]["text"] == "new text"
            bridge.subscribers.pop(sub.id, None)
    finally:
        await pool.close()


def _streaming_sync(sid: str, message: Message, text: str) -> FrontendSync:
    return _make_sync(
        sid,
        streaming=True,
        live_events=[
            MessageStartEvent(message=message).model_dump(mode="json"),
            MessageUpdateEvent(message=Message.assistant(text, id=message.id)).model_dump(
                mode="json"
            ),
        ],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("lifecycle", [False, True])
async def test_rejected_desktop_bind_cannot_replay_its_suffix_after_redial(
    tmp_path: Path, lifecycle: bool
) -> None:
    sid = "c01d9a000005"
    _seed_journal(tmp_path, sid, turns=1)
    pool = utils_mod.DesktopSessions(tmp_path)
    try:
        async with pool.session(sid, read=True) as bridge:
            remote = bridge.remote
            assert remote is not None
            message = Message.assistant()

            remote._ready_for_events = False
            remote._install_frontend(_streaming_sync(sid, message, "A").snapshot, publish=False)
            delivered: list[Any] = []
            observed: list[Any] = []
            remote.subscribe(delivered.append)
            remote._observe_events(observed.append)
            # A journal gap and a notice still need delivery, even when the
            # first dial is cancelled during the history read after sync.
            gap = remote._history_delta([Message.assistant("earlier")])
            remote._emit_or_buffer(gap)
            notice = NoticeEvent(text="keep", kind="info")
            remote._on_wire_event(notice.model_dump(mode="json"))
            if lifecycle:
                remote._on_wire_event(AgentStartEvent(generation=7).model_dump(mode="json"))
            remote._on_wire_event(
                MessageUpdateEvent(message=message, delta="B").model_dump(mode="json")
            )
            remote._discard_rejected_client()
            assert remote._pending_observer_ids <= set(map(id, remote._buffered_events))
            remote._install_frontend(_streaming_sync(sid, message, "ABC").snapshot, publish=False)
            remote._finish_sync()
            live = bridge.state()["snapshot"]["live_events"]
            assert live[-1]["message"]["content"] == [{"type": "text", "text": "ABC"}]
            for events in (delivered, observed):
                assert gap in events and notice in events
                assert [e.delta for e in events if e.type == "message_update"] == [""]
                assert [e.generation for e in events if e.type == "agent_start"] == [1]
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_same_socket_refresh_does_not_reappend_text_covered_by_its_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "c01d9a000004"
    _seed_journal(tmp_path, sid, turns=1)
    pool = utils_mod.DesktopSessions(tmp_path)
    try:
        async with pool.session(sid, read=True) as bridge:
            remote = bridge.remote
            assert remote is not None
            message = Message.assistant()

            remote._install_frontend(_streaming_sync(sid, message, "A").snapshot, publish=False)
            remote._finish_sync()
            before = bridge.sequence

            async def refresh() -> dict[str, Any]:
                # The existing event lane stays subscribed while the read-only
                # RPC runs. Its first B is also in the newer RPC snapshot.
                for _ in range(2):
                    remote._on_wire_event(
                        MessageUpdateEvent(message=message, delta="B").model_dump(mode="json")
                    )
                return _streaming_sync(sid, message, "AB").model_dump(mode="json")

            with monkeypatch.context() as patch:
                patch.setattr(
                    remote, "_client", SimpleNamespace(connected=True, frontend_sync=refresh)
                )
                await remote._refresh_display_history()
            live = bridge.state()["snapshot"]["live_events"]
            assert live[-1]["message"]["content"][0]["text"] == "ABB"
            assert [
                f["payload"]["delta"]
                for f, _ in bridge.replay
                if f["seq"] > before
                and f["type"] == "event"
                and f["payload"]["type"] == "message_update"
            ] == ["B", "B"]
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_legacy_delta_only_seed_cannot_prove_a_prefix_on_the_next_open(
    tmp_path: Path,
) -> None:
    sid = "c01d9a000003"
    _seed_journal(tmp_path, sid, turns=1)
    pool = utils_mod.DesktopSessions(tmp_path)
    try:
        async with pool.session(sid, read=True) as bridge:
            remote = bridge.remote
            assert remote is not None
            message = Message.assistant()
            sync = _make_sync(
                sid,
                streaming=True,
                live_events=[
                    MessageStartEvent(message=message).model_dump(mode="json"),
                    MessageUpdateEvent(message=message, delta="tail").model_dump(mode="json"),
                ],
            )
            remote._install_frontend(sync.snapshot, publish=False)
            remote._finish_sync()
            for text in ("go ", "go "):
                update = MessageUpdateEvent(message=message, delta=text)
                remote._on_wire_event(update.model_dump(mode="json"))
            # The live-seed fold runs on the facade's serial applier; drain it
            # before reading the store synchronously.
            remote._flush_frontend_applies()
            live = bridge.state()["snapshot"]["live_events"]
            assert not live[-1]["message"]["content"]
            assert live[-1]["delta"] == "go "
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_cold_snapshot_to_bind_gap_emits_delta_once_without_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "c01d9a000001"
    jpath = _seed_journal(tmp_path, sid, turns=2)
    monkeypatch.setattr(utils_mod, "RECONNECT_DWELL_S", 0)
    pool = utils_mod.DesktopSessions(tmp_path)
    try:
        async with pool.session(sid, read=True) as bridge:
            remote = bridge.remote
            assert remote is not None and remote.is_cold
            assert remote._skip_local_history_replay is True
            sub = bridge.subscribe(frontend_replace=True)

            # Serve cold snapshot while journal only has u-0..a-1.
            snap = await bridge.snapshot(open_frame=True)
            assert snap["payload"]["cold"] is True
            assert [e["id"] for e in snap["payload"]["history"]["entries"]] == [
                "u-0",
                "a-0",
                "u-1",
                "a-1",
            ]
            assert bridge._cold_snapshot_cut is not None

            # Runtime writes durable rows DURING [cold_snapshot, bind].
            with jpath.open("ab") as fh:
                _write_jsonl_row(
                    fh,
                    {
                        "id": "gap-u",
                        "ts": 1760000100.0,
                        "type": "message",
                        "payload": {
                            "role": "user",
                            "content": [{"type": "text", "text": "missed user"}],
                        },
                    },
                )
                _write_jsonl_row(
                    fh,
                    {
                        "id": "gap-a",
                        "ts": 1760000101.0,
                        "type": "message",
                        "payload": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "missed reply"}],
                        },
                    },
                )

            # Simulate live bind completing (late rollover: cold true -> false).
            monkeypatch.setattr(
                remote, "_client", SimpleNamespace(connected=True, features=frozenset())
            )
            remote._note_wire_answer()
            sync = _make_sync(sid, live_cursor="gap-a")
            remote._install_frontend(sync.snapshot, publish=False)
            await remote._load_frontend_history(sync)
            remote._finish_sync()
            assert not remote.is_cold
            assert remote._frontend_store is not None
            remote._publish_read_rollover(remote._frontend_store)

            # Await off-loop settle task.
            task = bridge._settle_publish_task
            assert task is not None
            await asyncio.wait_for(task, timeout=5.0)

            deltas = [
                frame
                for frame, _ in bridge.replay
                if frame["type"] == "event" and frame["payload"].get("type") == "history_delta"
            ]
            assert len(deltas) == 1
            emitted_ids = [m["id"] for m in deltas[0]["payload"]["messages"]]
            assert emitted_ids == ["gap-u", "gap-a"]
            # Cold-painted rows were NOT duplicated, and gap ids are now claimed.
            assert {"u-0", "a-0", "u-1", "a-1", "gap-u", "gap-a"} <= remote._message_events
            assert bridge._cold_snapshot_cut is None
            # Triggering another settle emits no duplicate delta.
            bridge._schedule_settle_publish(remote, emit_replace=False)
            if bridge._settle_publish_task is not None:
                await asyncio.wait_for(bridge._settle_publish_task, timeout=5.0)
            deltas_after = [
                frame
                for frame, _ in bridge.replay
                if frame["type"] == "event" and frame["payload"].get("type") == "history_delta"
            ]
            assert len(deltas_after) == 1
            assert sub.id in bridge.subscribers
            bridge.subscribers.pop(sub.id, None)
            monkeypatch.setattr(remote, "_client", None)
    finally:
        await pool.close()


# ---------------------------------------------------------------------------
# Fix 2: generation without deep clone, skip fresh cold withdraw, off-loop replace
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_finish_sync_reads_generation_without_deep_cloning_frontend_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "gennoclone01"
    viewer = await AttachedSession.cold(
        sid,
        config_dir=tmp_path,
        cwd=str(tmp_path),
        takeover_factory=_no_takeover,
        surface="desktop",
        skip_local_history_replay=True,
    )
    sync = _make_sync(sid, streaming=True, generation=42)
    viewer._install_frontend(sync.snapshot, publish=False)
    assert viewer._frontend_store is not None

    # Fail loudly if whole-state deep clone is invoked during _finish_sync.
    monkeypatch.setattr(
        FrontendStateStore,
        "state",
        property(lambda _self: (_ for _ in ()).throw(AssertionError("deep clone called"))),
    )
    seen: list[Any] = []
    viewer.subscribe(seen.append)
    viewer._finish_sync()
    starts = [ev for ev in seen if isinstance(ev, AgentStartEvent)]
    assert len(starts) == 1
    assert starts[0].generation == 42
    await viewer.dispose()


@pytest.mark.asyncio
async def test_dial_skips_withdraw_on_fresh_cold_facade_but_replays_when_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "f0e5d1a10001"

    class _StubClient:
        connected = True
        features: frozenset[str] = frozenset()

        def close(self) -> None:
            pass

    async def fake_connect(client: Any, record: Any, *, deadline: Any = None) -> None:
        return None

    def _wire_stub(viewer: AttachedSession) -> list[Any]:
        calls: list[Any] = []
        monkeypatch.setattr(viewer._owner, "make_client", lambda *a, **kw: _StubClient())
        monkeypatch.setattr(viewer, "_connect_client", fake_connect)
        monkeypatch.setattr(
            viewer,
            "withdraw_desktop_watch",
            lambda **kw: asyncio.sleep(0, result=calls.append(kw)),
        )
        return calls

    viewer_fresh = AttachedSession(
        config_dir=tmp_path,
        session_id=sid,
        takeover_factory=_no_takeover,
        surface="desktop",
    )
    withdraw_fresh = _wire_stub(viewer_fresh)
    await viewer_fresh._dial(_record(os.getpid(), sid))
    assert withdraw_fresh == [], "fresh cold facade must not pay serial withdraw RPC"

    # Explicit withdrawal MUST still replay on dial.
    viewer_withdrawn = AttachedSession(
        config_dir=tmp_path,
        session_id=sid,
        takeover_factory=_no_takeover,
        surface="desktop",
    )
    await viewer_withdrawn.withdraw_desktop_watch()
    withdraw_recorded = _wire_stub(viewer_withdrawn)
    await viewer_withdrawn._dial(_record(os.getpid(), sid))
    assert len(withdraw_recorded) == 1

    # Lapsed recorded lease (_desktop_seen > 0) MUST still replay withdrawal.
    viewer_lapsed = AttachedSession(
        config_dir=tmp_path,
        session_id=sid,
        takeover_factory=_no_takeover,
        surface="desktop",
    )
    viewer_lapsed._desktop_seen = max(0.001, time.monotonic() - 999.0)
    withdraw_lapsed = _wire_stub(viewer_lapsed)
    await viewer_lapsed._dial(_record(os.getpid(), sid))
    assert len(withdraw_lapsed) == 1


@pytest.mark.asyncio
async def test_read_attach_settled_builds_frontend_replace_off_loop_and_skips_when_unnegotiated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(utils_mod, "RECONNECT_DWELL_S", 0)
    pool = utils_mod.DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    try:
        async with pool.session(sid, read=True) as bridge:
            remote = bridge.remote
            assert remote is not None
            monkeypatch.setattr(
                remote, "_client", SimpleNamespace(connected=True, features=frozenset())
            )
            remote._note_wire_answer()
            assert not remote.is_cold

            # Fail loudly if synchronous bridge.state() is called on the event loop.
            monkeypatch.setattr(
                bridge,
                "state",
                lambda: (_ for _ in ()).throw(AssertionError("sync state() called on loop")),
            )

            # 1) Legacy subscriber (frontend_replace=False): no redundant replace published.
            sub_legacy = bridge.subscribe(frontend_replace=False)
            done_task = asyncio.create_task(asyncio.sleep(0, result=True))
            await done_task
            bridge.read_attach_outran.add(done_task)
            bridge._read_attach_settled(remote, done_task)
            if bridge._settle_publish_task is not None:
                await asyncio.wait_for(bridge._settle_publish_task, timeout=5.0)
            replaces = [f for f, _ in bridge.replay if f["type"] == "frontend.replace"]
            assert replaces == []
            bridge.subscribers.pop(sub_legacy.id, None)

            # 2) Negotiated subscriber (frontend_replace=True): published OFF-LOOP.
            sub_modern = bridge.subscribe(frontend_replace=True)
            off_loop_calls = 0
            real_off_loop = bridge._wire_state_off_loop

            async def spy_off_loop(capture: Any) -> dict[str, Any]:
                nonlocal off_loop_calls
                off_loop_calls += 1
                return await real_off_loop(capture)

            monkeypatch.setattr(bridge, "_wire_state_off_loop", spy_off_loop)
            done_task2 = asyncio.create_task(asyncio.sleep(0, result=True))
            await done_task2
            bridge.read_attach_outran.add(done_task2)
            bridge._read_attach_settled(remote, done_task2)
            assert bridge._settle_publish_task is not None
            await asyncio.wait_for(bridge._settle_publish_task, timeout=5.0)
            assert off_loop_calls == 1
            replaces = [f for f, _ in bridge.replay if f["type"] == "frontend.replace"]
            assert len(replaces) == 1
            assert replaces[0]["payload"]["cold"] is False
            bridge.subscribers.pop(sub_modern.id, None)
            monkeypatch.setattr(remote, "_client", None)
    finally:
        await pool.close()


# ---------------------------------------------------------------------------
# Fix 3: O(1) find_runtime_record without ps fork or directory glob
# ---------------------------------------------------------------------------


def test_find_runtime_record_o1_fast_path_skips_ps_and_glob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "fastrec00001"
    pid = os.getpid()
    _write_pid_marker(tmp_path, sid, pid)
    rec = _record(pid, sid, port=41234, protocol=2, busy=True)
    registry.publish(rec, root=tmp_path)

    # Extra unrelated records in run/mobile/ must never be read on fast path.
    for other_pid in range(900001, 900020):
        (registry.run_dir(tmp_path) / f"{other_pid}.json").write_text("{broken", encoding="utf-8")

    monkeypatch.setattr(
        registry,
        "is_zombie",
        lambda _pid: (_ for _ in ()).throw(AssertionError("ps/is_zombie must not run")),
    )
    monkeypatch.setattr(
        registry,
        "process_samples",
        lambda _pids: (_ for _ in ()).throw(AssertionError("ps/process_samples must not run")),
    )
    monkeypatch.setattr(
        procstate,
        "is_zombie",
        lambda _pid: (_ for _ in ()).throw(AssertionError("ps/is_zombie must not run")),
    )
    monkeypatch.setattr(
        procstate,
        "zombie_states",
        lambda _pids: (_ for _ in ()).throw(AssertionError("ps/zombie_states must not run")),
    )
    orig_glob = Path.glob

    def no_mobile_glob(self: Path, pattern: str) -> Any:
        if self == registry.run_dir(tmp_path):
            raise AssertionError("directory glob must not run on O(1) hit")
        return orig_glob(self, pattern)

    monkeypatch.setattr(Path, "glob", no_mobile_glob)

    found, owner = attach_client.find_runtime_record(tmp_path, sid)
    assert found is not None
    assert owner == pid
    assert found.session_id == sid
    assert found.control_port == 41234
    assert found.busy is True

    # Protocol v1 gate still enforced on O(1) hit.
    rec.protocol = 1
    registry.publish(rec, root=tmp_path)
    found_v1, owner_v1 = attach_client.find_runtime_record(tmp_path, sid)
    assert found_v1 is None
    assert owner_v1 == pid


def test_find_runtime_record_falls_back_on_mismatch_or_stale_heartbeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "fallrec00001"
    pid = os.getpid()
    _write_pid_marker(tmp_path, sid, pid)
    # Publish record stamped with a stale heartbeat -> must probe zombie/scan.
    stale = _record(pid, sid, port=41235, protocol=2)
    path = registry.publish(stale, root=tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["heartbeat_at"] = time.time() - 999.0
    path.write_text(json.dumps(data), encoding="utf-8")

    zombie_checked: list[int] = []
    batch_checked: list[int] = []
    monkeypatch.setattr(registry, "is_zombie", lambda p: (zombie_checked.append(p) or False))
    monkeypatch.setattr(
        registry,
        "process_samples",
        lambda pids: (
            batch_checked.extend(pids)
            or {p: procstate.ProcessSample(zombie=False, birth=None) for p in pids}
        ),
    )
    monkeypatch.setattr(procstate, "is_zombie", lambda p: (zombie_checked.append(p) or False))
    monkeypatch.setattr(
        procstate,
        "zombie_states",
        lambda pids: (batch_checked.extend(pids) or {p: False for p in pids}),
    )

    found, owner = attach_client.find_runtime_record(tmp_path, sid)
    assert found is None
    assert owner == pid
    assert pid in zombie_checked or pid in batch_checked


# ---------------------------------------------------------------------------
# Fix 4: passive live bridge residency past 20 s without holding watch lease
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_passive_live_residency_keeps_epoch_drops_watch_lease_and_is_evictable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 2000.0
    monkeypatch.setattr(utils_mod, "time", SimpleNamespace(monotonic=lambda: now, time=time.time))
    monkeypatch.setattr(utils_mod, "DWELL_TICK_S", 0.01)
    monkeypatch.setattr(utils_mod, "RECONNECT_DWELL_S", 20.0)
    monkeypatch.setattr(utils_mod, "PASSIVE_LIVE_DWELL_S", 300.0)

    pool = utils_mod.DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    watch_updates: list[tuple[bool, bool]] = []
    withdraw_calls: list[int] = []
    try:
        async with pool.session(sid, read=True) as bridge:
            remote = bridge.remote
            assert remote is not None
            monkeypatch.setattr(
                remote, "_client", SimpleNamespace(connected=True, features=frozenset())
            )
            remote._note_wire_answer()
            assert not remote.is_cold

            async def spy_watch(*, visible: bool, can_notify: bool, timeout: Any = None) -> None:
                watch_updates.append((visible, can_notify))

            async def spy_withdraw(*, timeout: Any = None) -> None:
                withdraw_calls.append(1)

            monkeypatch.setattr(remote, "update_desktop_watch", spy_watch)
            monkeypatch.setattr(remote, "withdraw_desktop_watch", spy_withdraw)
            epoch = bridge.epoch
            sub = bridge.subscribe()
            # Unexpired 45 s watch lease: drops can_notify=False without premature withdraw.
            sub.expires = now + 45.0
            stream = bridge.events(sub, epoch=epoch, after_seq=0)
            await anext(stream)  # open
            await anext(stream)  # snapshot
            bridge.note_stream_ended(sub)
            await stream.aclose()

        # Inside 20 s: active dwell holds subscription and is not evictable.
        assert bridge.dwelling is True
        assert pool._evictable(bridge) is False

        # Advance past RECONNECT_DWELL_S (20 s), still inside PASSIVE_LIVE_DWELL_S (300 s).
        now += 25.0
        for _ in range(100):
            if not bridge.dwelling:
                break
            await asyncio.sleep(0.01)

        assert bridge.dwelling is False
        assert not bridge.subscribers
        # Live bridge + epoch stay warm passively, WITHOUT holding watch lease!
        assert bridge.remote is not None
        assert bridge.epoch == epoch
        assert bridge._passive_dwell_task is not None and not bridge._passive_dwell_task.done()
        assert watch_updates and watch_updates[-1] == (False, False)
        assert withdraw_calls == []
        assert pool._evictable(bridge) is True, "passive bridge must be evictable under LRU"

        # Advance past PASSIVE_LIVE_DWELL_S (300 s): bridge detaches cleanly.
        now += 300.0
        for _ in range(100):
            if bridge.remote is None:
                break
            await asyncio.sleep(0.01)
        assert bridge.remote is None
        assert bridge._passive_dwell_task is None
    finally:
        await pool.close()


# ---------------------------------------------------------------------------
# Fix 5: append-safe _OpeningHistoryCut + cold _is_tail_live busy check
# ---------------------------------------------------------------------------


def test_opening_history_cut_allows_same_inode_append_but_invalidates_truncate_or_swap(
    tmp_path: Path,
) -> None:
    sid = "cuttest00001"
    jpath = _seed_journal(tmp_path, sid, turns=2)
    sdir = jpath.parent
    st0 = jpath.stat()
    cut = utils_mod._OpeningHistoryCut(
        signature=_page_source_signature(st0),
        source_is_plain=True,
        attempted=True,
    )

    # Identical -> valid, no appended_size.
    assert cut.invalidated(sdir) is False
    assert cut.appended_size is None

    # Same-inode append -> NOT invalidated, appended_size captured.
    with jpath.open("ab") as fh:
        _write_jsonl_row(
            fh,
            {
                "id": "u-app",
                "ts": 1760000200.0,
                "type": "message",
                "payload": {"role": "user", "content": [{"type": "text", "text": "appended"}]},
            },
        )
    st1 = jpath.stat()
    assert st1.st_ino == st0.st_ino and st1.st_size > st0.st_size
    assert cut.invalidated(sdir) is False
    assert cut.appended_size == st1.st_size

    # Bounded append reader returns only the appended entry.
    read_res = read_appended_entries_since(sdir, expected_ino=st0.st_ino, offset=st0.st_size)
    assert read_res is not None
    entries, ino, new_off = read_res
    assert ino == st0.st_ino and new_off == st1.st_size
    assert [e.id for e in entries] == ["u-app"]

    # Exceeding max_bytes returns None (bounded).
    assert (
        read_appended_messages_since(sdir, expected_ino=st0.st_ino, offset=st0.st_size, max_bytes=4)
        is None
    )

    # Truncation -> invalidated!
    with jpath.open("r+b") as fh:
        fh.truncate(st0.st_size - 10)
    assert cut.invalidated(sdir) is True

    # Same-size, same-mtime inode swap -> invalidated!
    raw = jpath.read_bytes()
    st_trunc = jpath.stat()
    cut2 = utils_mod._OpeningHistoryCut(
        signature=_page_source_signature(st_trunc),
        source_is_plain=True,
        attempted=True,
    )
    swapped = sdir / "swap.tmp"
    swapped.write_bytes(raw)
    os.utime(swapped, ns=(st_trunc.st_atime_ns, st_trunc.st_mtime_ns))
    swapped.replace(jpath)
    assert jpath.stat().st_ino != st_trunc.st_ino
    assert cut2.invalidated(sdir) is True


@pytest.mark.asyncio
async def test_is_tail_live_checks_runtime_record_busy_while_cold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid = os.getpid()
    monkeypatch.setattr(utils_mod, "RECONNECT_DWELL_S", 0)
    pool = utils_mod.DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    _write_pid_marker(tmp_path, sid, pid)
    try:
        async with pool.session(sid, read=True) as bridge:
            assert bridge.remote is not None and bridge.remote.is_cold
            registry.publish(_record(pid, sid, busy=False), root=tmp_path)
            assert bridge._is_tail_live() is False
            registry.publish(_record(pid, sid, busy=True), root=tmp_path)
            assert bridge._is_tail_live() is True
    finally:
        await pool.close()


# ---------------------------------------------------------------------------
# Fix 6: cold approval_mode, READ_FIRST_FRAME_GRACE_S, SNAPSHOT_BUILD_WORKERS
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cold_approval_mode_restored_from_checkpoint_and_tuning_constants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    assert READ_FIRST_FRAME_GRACE_S == pytest.approx(0.05)
    assert utils_mod.SNAPSHOT_BUILD_WORKERS == 4

    sid = "coldappr0001"
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    model = FrontendModelSpec(provider="openai", model_id="gpt-5")
    checkpoint = FrontendSessionState(
        session_id=sid,
        epoch="prev-epoch",
        cwd=str(tmp_path),
        selected_model=model,
        effective_model=model,
        approval_mode="auto",
        conversation_title="Saved Title",
    )
    tr = Transcript(sdir)
    try:
        await tr.append_custom(
            FRONTEND_CHECKPOINT_CUSTOM_TYPE,
            {"checkpoint_id": "cp-1", "state": checkpoint.model_dump(mode="json")},
        )
    finally:
        tr.close()

    viewer = await AttachedSession.cold(
        sid,
        config_dir=tmp_path,
        cwd=str(tmp_path),
        takeover_factory=_no_takeover,
        surface="desktop",
    )
    try:
        assert viewer.frontend_state.approval_mode == "auto"
        assert viewer.frontend_state.conversation_title == "Saved Title"
    finally:
        await viewer.dispose()


# ---------------------------------------------------------------------------
# Fix 7: opt-in delta_resume=1 skips cut_snapshot and releases paint holds
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_delta_resume_skips_snapshot_when_in_ring_and_falls_back_on_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(utils_mod, "RECONNECT_DWELL_S", 20.0)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    pool = utils_mod.DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    _seed_journal(tmp_path, sid, turns=2)
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    app.state.desktop_sessions = pool
    app.dependency_overrides[routes_mod.require_desktop] = lambda: None
    app.include_router(routes_mod.router)
    status_codes: list[int] = []

    async def _read_sse_frames(
        query: dict[str, Any], count: int | None = None, *, until_type: str | None = None
    ) -> list[dict[str, Any]]:
        frames: list[dict[str, Any]] = []
        disconnect = asyncio.Event()
        sent_req = False

        async def receive() -> dict[str, Any]:
            nonlocal sent_req
            if not sent_req:
                sent_req = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(msg: MutableMapping[str, Any]) -> None:
            if msg["type"] == "http.response.start":
                status_codes.append(int(msg["status"]))
            elif msg["type"] == "http.response.body":
                for line in msg.get("body", b"").splitlines():
                    if line.startswith(b"data: "):
                        frame = json.loads(line[6:])
                        frames.append(frame)
                        if (count is not None and len(frames) >= count) or (
                            until_type is not None and frame.get("type") == until_type
                        ):
                            disconnect.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": f"/v1/desktop/sessions/{sid}/events",
            "query_string": urlencode(query).encode(),
            "headers": [],
        }
        await asyncio.wait_for(app(scope, receive, cast(Any, send)), timeout=5.0)
        assert status_codes[-1] == 200, f"unexpected HTTP status: {status_codes[-1]}"
        return frames

    try:
        # Initial full open to get epoch + seq.
        initial = await _read_sse_frames({"open_frame": 1}, 2)
        assert [f["type"] for f in initial] == ["open", "snapshot"]
        assert "delta_resumed" not in initial[0]["payload"]
        epoch = initial[0]["epoch"]
        cursor = initial[0]["seq"]

        bridge = pool.bridges[sid]
        assert bridge.remote is not None
        bridge.publish("event", {"type": "custom_tick", "n": 1})
        bridge.publish("event", {"type": "custom_tick", "n": 2})

        real_snapshot = bridge.snapshot
        snapshot_calls = 0

        async def spy_snapshot(*args: Any, **kwargs: Any) -> dict[str, Any]:
            nonlocal snapshot_calls
            snapshot_calls += 1
            return await real_snapshot(*args, **kwargs)

        monkeypatch.setattr(bridge, "snapshot", spy_snapshot)

        # M3: While bridge is COLD (or unverified), delta_resume=1 MUST fall back to snapshot!
        cold_frames = await _read_sse_frames(
            {"epoch": epoch, "after_seq": cursor, "delta_resume": 1, "open_frame": 1},
            until_type="snapshot",
        )
        assert snapshot_calls == 1
        assert cold_frames[-1]["type"] == "snapshot"
        assert "delta_resumed" not in cold_frames[0]["payload"]

        # Connected client but verified_at is still None (unverified/attaching) -> snapshot!
        monkeypatch.setattr(
            bridge.remote, "_client", SimpleNamespace(connected=True, features=frozenset())
        )
        assert bridge.remote.verified_at is None
        unverified_frames = await _read_sse_frames(
            {"epoch": epoch, "after_seq": cursor, "delta_resume": 1, "open_frame": 1},
            until_type="snapshot",
        )
        assert snapshot_calls == 2
        assert unverified_frames[-1]["type"] == "snapshot"
        assert "delta_resumed" not in unverified_frames[0]["payload"]

        # Once live AND round-trip verified, delta_resume=1 skips snapshot()!
        bridge.remote._note_wire_answer()
        resumed = await _read_sse_frames(
            {"epoch": epoch, "after_seq": cursor, "delta_resume": 1, "open_frame": 1}, 3
        )
        assert snapshot_calls == 2, "delta_resume=1 with live verified gap=False must skip snapshot"
        assert resumed[0]["type"] == "open"
        assert resumed[0]["payload"]["gap"] is False
        assert resumed[0]["payload"]["delta_resumed"] is True
        assert [f["payload"]["n"] for f in resumed[1:3]] == [1, 2]
        # Paint hold and interactive-open hold must be released cleanly.
        assert transcript_index.refresh_paused_for_paint(tmp_path, sid) is False
        assert pool._interactive_opens == 0

        # Mismatched epoch (gap=True) falls back to full snapshot without delta_resumed.
        gapped = await _read_sse_frames(
            {"epoch": "wrong-epoch", "after_seq": cursor, "delta_resume": 1},
            until_type="snapshot",
        )
        assert snapshot_calls == 3
        assert [f["type"] for f in gapped if f["type"] != "attention"] == ["open", "snapshot"]
        assert gapped[0]["payload"]["gap"] is True
        assert "delta_resumed" not in gapped[0]["payload"]

        # Default (delta_resume omitted) still returns snapshot + replay as before.
        default_frames = await _read_sse_frames(
            {"epoch": epoch, "after_seq": cursor}, until_type="snapshot"
        )
        assert snapshot_calls == 4
        assert [f["type"] for f in default_frames if f["type"] != "attention"] == [
            "open",
            "event",
            "event",
            "snapshot",
        ]
        assert "delta_resumed" not in default_frames[0]["payload"]

        # Omitting after_seq even with delta_resume=1 falls back to full snapshot.
        no_seq_frames = await _read_sse_frames(
            {"epoch": epoch, "delta_resume": 1}, until_type="snapshot"
        )
        assert snapshot_calls == 5
        assert no_seq_frames[-1]["type"] == "snapshot"
        assert "delta_resumed" not in no_seq_frames[0]["payload"]

        # Direct Python call to routes.events keeps delta_resume default False
        # (never a truthy fastapi.params.Query sentinel).
        resp = await routes_mod.events(
            sid, SimpleNamespace(app=app), epoch=epoch, after_seq=cursor  # type: ignore[arg-type]
        )
        direct_frames: list[dict[str, Any]] = []
        async for chunk in resp.body_iterator:
            text_chunk = chunk.decode("utf-8") if isinstance(chunk, bytes) else str(chunk)
            for line in text_chunk.splitlines():
                if line.startswith("data: "):
                    direct_frames.append(json.loads(line[6:]))
            if direct_frames and direct_frames[-1].get("type") == "snapshot":
                break
        await resp.body_iterator.aclose()  # type: ignore[union-attr]
        assert snapshot_calls == 6
        assert direct_frames[-1]["type"] == "snapshot"
        assert "delta_resumed" not in direct_frames[0]["payload"]

        # m5: Direct Python call without query_params and after_seq=None does not delta-resume.
        resp_none = await routes_mod.events(
            sid,
            SimpleNamespace(app=app),  # type: ignore[arg-type]
            epoch=epoch,
            after_seq=None,  # type: ignore[arg-type]
            delta_resume=True,
        )
        none_frames: list[dict[str, Any]] = []
        async for chunk in resp_none.body_iterator:
            text_chunk = chunk.decode("utf-8") if isinstance(chunk, bytes) else str(chunk)
            for line in text_chunk.splitlines():
                if line.startswith("data: "):
                    none_frames.append(json.loads(line[6:]))
            if none_frames and none_frames[-1].get("type") == "snapshot":
                break
        await resp_none.body_iterator.aclose()  # type: ignore[union-attr]
        assert snapshot_calls == 7
        assert none_frames[-1]["type"] == "snapshot"
        assert "delta_resumed" not in none_frames[0]["payload"]
    finally:
        bridge_ref = pool.bridges.get(sid)
        if bridge_ref is not None and bridge_ref.remote is not None:
            bridge_ref.remote._client = None
        await pool.close()


# ---------------------------------------------------------------------------
# Fix 8: deferred prefix_cache.save_prefix_cache off Transcript.__init__
# ---------------------------------------------------------------------------


def test_transcript_defers_prefix_cache_save_off_init_single_flight_no_thread_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "defpfx000001"
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    jpath = sdir / "transcript.jsonl"
    with jpath.open("wb") as fh:
        for i in range(6):
            _write_jsonl_row(
                fh,
                {
                    "id": f"m{i}",
                    "ts": 1760000000.0 + i,
                    "type": "message",
                    "payload": {
                        "role": "assistant" if i % 2 else "user",
                        "content": [{"type": "text", "text": f"row {i}"}],
                        **(
                            {"usage": {"input_tokens": 50, "context_tokens": 500}} if i == 1 else {}
                        ),
                    },
                },
            )
        _write_jsonl_row(
            fh,
            {
                "id": "cmp0",
                "ts": 1760000010.0,
                "type": "compaction",
                "payload": {"summary": "sum", "first_kept_entry_id": "m4"},
            },
        )
        _write_jsonl_row(
            fh,
            {
                "id": "m_tail",
                "ts": 1760000011.0,
                "type": "message",
                "payload": {"role": "user", "content": [{"type": "text", "text": "tail"}]},
            },
        )

    started = threading.Event()
    release = threading.Event()
    save_calls = 0
    real_save = prefix_cache.save_prefix_cache

    def slow_save(*args: Any, **kwargs: Any) -> bool:
        nonlocal save_calls
        save_calls += 1
        started.set()
        release.wait(timeout=5.0)
        return real_save(*args, **kwargs)

    monkeypatch.setattr(prefix_cache, "save_prefix_cache", slow_save)

    t0 = time.monotonic()
    tr1 = Transcript(sdir)
    init_ms = (time.monotonic() - t0) * 1000.0
    # Transcript.__init__ returns without waiting for the blocked save_prefix_cache.
    assert init_ms < 250.0
    assert started.wait(timeout=2.0), "deferred save worker did not start"

    # A second concurrent cold open of the same path single-flights (no 2nd worker).
    tr2 = Transcript(sdir, read_only=True)
    release.set()
    tr1.close()
    tr2.close()
    assert flush_pending_prefix_saves(timeout_s=5.0) is True
    assert save_calls == 1

    cpath = prefix_cache.cache_path_for_session_dir(sdir)
    assert cpath is not None and cpath.is_file()
    assert cpath.read_bytes()[:8] == b"LOPPFX01"
    # Warm open validates the background-written sidecar cleanly.
    before_mm = prefix_cache.mismatch_count
    tr_warm = Transcript(sdir)
    try:
        assert prefix_cache.mismatch_count == before_mm
        assert tr_warm.first_context_tokens() == 500
    finally:
        tr_warm.close()

    # No stray lop-prefix-save threads left alive.
    stray = [t.name for t in threading.enumerate() if t.name.startswith("lop-prefix-save-")]
    assert stray == []


# ---------------------------------------------------------------------------
# Wave 1 remediation regression tests (B1, B2, M1-M6, m1-m4)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_b1_recover_runtime_skipped_replay_emits_only_bounded_suffix_not_full_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B1: socket reconnect on skip_local_history_replay=True must emit only new rows."""
    from local_operator.harness.types import HistoryDeltaEvent

    sid = "b1recov00001"
    jpath = _seed_journal(tmp_path, sid, turns=10)  # 20 rows (u-0..a-9)
    viewer = await AttachedSession.cold(
        sid,
        config_dir=tmp_path,
        cwd=str(tmp_path),
        takeover_factory=_no_takeover,
        surface="desktop",
        deferred_history=True,
        skip_local_history_replay=True,
    )
    resyncs: list[int] = []
    viewer._set_history_resync_callback(lambda: resyncs.append(1))
    try:
        # Initial live bind captures plain watermark at end of the 20 existing rows.
        sync1 = _make_sync(sid, live_cursor="a-9")
        viewer._install_frontend(sync1.snapshot, publish=False)
        await viewer._load_frontend_history(sync1)
        viewer._finish_sync()
        assert viewer._local_replay_watermark is not None

        # Append 1 row during simulated disconnect.
        with jpath.open("ab") as fh:
            _write_jsonl_row(
                fh,
                {
                    "id": "u-10",
                    "ts": 1760000500.0,
                    "type": "message",
                    "payload": {
                        "role": "user",
                        "content": [{"type": "text", "text": "after drop"}],
                    },
                },
            )

        # Ensure full-journal _read_transcript is NEVER called during reconnect recovery.
        monkeypatch.setattr(
            viewer,
            "_read_transcript",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("_read_transcript called")),
        )
        sync2 = _make_sync(sid, epoch="live-epoch-2", live_cursor="u-10")
        viewer._ready_for_events = False
        viewer._install_frontend(sync2.snapshot, publish=False)
        await viewer._recover_local_skipped_history(sync2)
        deltas = [ev for ev in viewer._buffered_events if isinstance(ev, HistoryDeltaEvent)]
        assert len(deltas) == 1
        assert [m.id for m in deltas[0].messages] == ["u-10"]
        assert resyncs == []

        # On inode swap, recover signals resync callback instead of replaying BOF.
        raw = jpath.read_bytes()
        swapped = jpath.with_suffix(".swap")
        swapped.write_bytes(raw)
        swapped.replace(jpath)
        viewer._buffered_events.clear()
        await viewer._recover_local_skipped_history(sync2)
        assert resyncs == [1]
        assert not [ev for ev in viewer._buffered_events if isinstance(ev, HistoryDeltaEvent)]
    finally:
        await viewer.dispose()


@pytest.mark.asyncio
async def test_m4_seed_skipped_replay_durable_ids_covers_multi_step_live_events(
    tmp_path: Path,
) -> None:
    """m4: message_end IDs at or before live_cursor inside live_events are seeded durable."""
    sid = "a4seed000001"
    _seed_journal(tmp_path, sid, turns=1)
    viewer = await AttachedSession.cold(
        sid,
        config_dir=tmp_path,
        cwd=str(tmp_path),
        takeover_factory=_no_takeover,
        surface="desktop",
        skip_local_history_replay=True,
    )
    try:
        live_events = [
            {"type": "message_end", "message": {"id": "step-1"}},
            {"type": "message_end", "message": {"id": "step-2"}},
            {"type": "message_end", "message": {"id": "step-3-uncommitted"}},
        ]
        sync = _make_sync(sid, live_cursor="step-2", live_events=live_events)
        viewer._install_frontend(sync.snapshot, publish=False)
        await viewer._load_frontend_history(sync)
        assert {"step-1", "step-2"} <= viewer._durable_seed_ids
        assert "step-3-uncommitted" not in viewer._durable_seed_ids
    finally:
        await viewer.dispose()


@pytest.mark.asyncio
async def test_b2_opening_cut_splice_filters_and_merges_inline_ui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B2: fail closed on >4 MiB, enforce strip/condensed/hide_cross, merge inline_ui."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(utils_mod, "RECONNECT_DWELL_S", 0)
    pool = utils_mod.DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    jpath = _seed_journal(tmp_path, sid, turns=1)
    try:
        async with pool.session(sid, read=True) as bridge:
            base_history: dict[str, Any] = {
                "entries": [
                    {
                        "id": "u-0",
                        "ts": 1.0,
                        "ts_source": "entry",
                        "type": "message",
                        "payload": {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                    },
                    {
                        "id": "a-0",
                        "ts": 2.0,
                        "ts_source": "entry",
                        "type": "message",
                        "payload": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "prior"}],
                        },
                    },
                ],
                "has_more": False,
                "cursor_missing": False,
                "journal_order_state": "ready",
                "journal_ordinals": {"u-0": 0, "a-0": 1},
            }

            from local_operator.session.runtime.inline_ui_egress import (
                attach_journal_inline_ui,
            )
            from local_operator.session.transcript import TranscriptEntry

            widget_old = (
                'Old chart.\n\n```lop-ui\n{"type":"bar","title":"Old","data":[["A",1]]}\n```\nDone.'
            )
            widget_new = (
                'New chart.\n\n```lop-ui\n{"type":"bar","title":"New","data":[["B",2]]}\n```\nEnd.'
            )
            prior_entry = TranscriptEntry(
                id="a-0",
                ts=2.0,
                type="message",
                payload={"role": "assistant", "content": [{"type": "text", "text": "prior"}]},
                inline_ui_source_version=1,
                inline_ui_source_blocks=((0, widget_old),),
            )
            attach_journal_inline_ui(base_history, [prior_entry])
            assert set(base_history["inline_ui"]) == {"version", "messages"}
            assert set(base_history["inline_ui"]["messages"]) == {"a-0"}

            # (b1) open_frame with supplements=False drops supplement_v1 custom rows.
            supp_entry = TranscriptEntry(
                id="supp-1",
                ts=3.0,
                type="custom",
                payload={"custom_type": "supplement_v1", "details": {"kind": "graph"}},
            )
            plain_entry = TranscriptEntry(
                id="a-1",
                ts=4.0,
                type="message",
                payload={"role": "assistant", "content": [{"type": "text", "text": "next"}]},
                inline_ui_source_version=1,
                inline_ui_source_blocks=((0, widget_new),),
            )
            spliced = bridge._splice_appended_snapshot_entries(
                base_history,
                [supp_entry, plain_entry],
                open_frame=True,
                condensed=False,
                hide_cross_session=False,
                supplements=False,
                diff_bindings=False,
                inline_ui=True,
                inline_ui_provider_login=False,
            )
            assert spliced is not None
            assert [r["id"] for r in spliced["entries"]] == ["u-0", "a-0", "a-1"]
            assert spliced["journal_order_state"] == "building"
            # (c) real inline_ui {"version": 1, "messages": {...}} merges a-1 alongside a-0!
            assert set(spliced["inline_ui"]) == {"version", "messages"}
            assert spliced["inline_ui"]["version"] == 1
            assert set(spliced["inline_ui"]["messages"]) == {"a-0", "a-1"}
            assert (
                spliced["inline_ui"]["messages"]["a-0"]
                == base_history["inline_ui"]["messages"]["a-0"]
            )
            assert spliced["inline_ui"]["messages"]["a-1"]["widgets"]

            # (c2) merged sidecar exceeding _MAX_SIDECAR_BYTES fails closed (None).
            with monkeypatch.context() as mp:
                mp.setattr(utils_mod, "_MAX_INLINE_UI_SIDECAR_BYTES", 64)
                assert (
                    bridge._splice_appended_snapshot_entries(
                        base_history,
                        [plain_entry],
                        open_frame=True,
                        condensed=False,
                        hide_cross_session=False,
                        supplements=False,
                        diff_bindings=False,
                        inline_ui=True,
                        inline_ui_provider_login=False,
                    )
                    is None
                )

            # (b2) condensed + tool_call (e.g. cross-session send) fails closed (None).
            tc_entry = TranscriptEntry(
                id="a-tc",
                ts=5.0,
                type="message",
                payload={
                    "role": "assistant",
                    "content": [],
                    "tool_calls": [{"id": "c1", "name": "send", "arguments": {}}],
                },
            )
            assert (
                bridge._splice_appended_snapshot_entries(
                    base_history,
                    [tc_entry],
                    open_frame=True,
                    condensed=True,
                    hide_cross_session=True,
                    supplements=False,
                    diff_bindings=False,
                    inline_ui=False,
                    inline_ui_provider_login=False,
                )
                is None
            )

            # (b3) compaction/prune structural entry fails closed.
            cmp_entry = TranscriptEntry(
                id="cmp-1",
                ts=6.0,
                type="compaction",
                payload={"summary": "s", "first_kept_entry_id": "a-0"},
            )
            assert (
                bridge._splice_appended_snapshot_entries(
                    base_history,
                    [cmp_entry],
                    open_frame=True,
                    condensed=False,
                    hide_cross_session=False,
                    supplements=False,
                    diff_bindings=False,
                    inline_ui=False,
                    inline_ui_provider_login=False,
                )
                is None
            )

            # (a) > COLD_GAP_MAX_BYTES append during snapshot() returns cursor_missing=True
            # and does NOT advance _cold_snapshot_cut.offset past the unread bytes!
            monkeypatch.setattr(utils_mod, "COLD_GAP_MAX_BYTES", 64)
            real_history = bridge.history

            async def append_over_cap(**kwargs: Any) -> dict[str, Any]:
                page = await real_history(**kwargs)
                with jpath.open("ab") as fh:
                    _write_jsonl_row(
                        fh,
                        {
                            "id": "m-huge",
                            "ts": 1760000900.0,
                            "type": "message",
                            "payload": {
                                "role": "assistant",
                                "content": [{"type": "text", "text": "H" * 256}],
                            },
                        },
                    )
                return page

            monkeypatch.setattr(bridge, "history", append_over_cap)
            snap = await bridge.snapshot(open_frame=True)
            assert snap["payload"]["history"] == {
                "entries": [],
                "has_more": False,
                "cursor_missing": True,
            }
            assert bridge._cold_snapshot_cut is None
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_b2_opening_cut_splice_serves_provider_cards_only_to_capable_viewers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cold-open tail splice applies the SAME base/provider partition as a fresh read.

    A spliced row must hold a provider card only for a viewer that negotiated base inline UI AND
    the provider opt-in AND whose owner advertised it; every other viewer keeps the deterministic
    Settings guidance and the sibling widget at its offset. Optional provider bytes may never
    force a re-read: only a BASE sidecar over the bound fails closed (``None``).
    """
    from local_operator.session.transcript import TranscriptEntry

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(utils_mod, "RECONNECT_DWELL_S", 0)
    pool = utils_mod.DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    _seed_journal(tmp_path, sid, turns=1)
    card = '```lop-ui\n{"type":"provider-login","target":{"kind":"mcp_plugin","id":"notion"}}\n```'
    bar = '```lop-ui\n{"type":"bar","title":"B","data":[["B",2]]}\n```'
    source = f"Sign in first.\n\n{card}\nThen continue.\n\n{bar}\nEnd."
    entry = TranscriptEntry(
        id="a-1",
        ts=4.0,
        type="message",
        payload={"role": "assistant", "content": [{"type": "text", "text": "next"}]},
        inline_ui_source_version=1,
        inline_ui_source_blocks=((0, source),),
    )
    base_history: dict[str, Any] = {
        "entries": [
            {
                "id": "u-0",
                "ts": 1.0,
                "ts_source": "entry",
                "type": "message",
                "payload": {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            }
        ],
        "has_more": False,
        "cursor_missing": False,
    }
    try:
        async with pool.session(sid, read=True) as bridge:

            def splice(*, inline_ui: bool, provider_login: bool) -> dict[str, Any] | None:
                return bridge._splice_appended_snapshot_entries(
                    base_history,
                    [entry],
                    open_frame=True,
                    condensed=False,
                    hide_cross_session=False,
                    supplements=False,
                    diff_bindings=False,
                    inline_ui=inline_ui,
                    inline_ui_provider_login=provider_login,
                )

            def kinds(spliced: dict[str, Any] | None) -> list[str]:
                assert spliced is not None
                row = spliced["inline_ui"]["messages"]["a-1"]
                return [widget["payload"]["type"] for widget in row["widgets"]]

            capable = splice(inline_ui=True, provider_login=True)
            old = splice(inline_ui=True, provider_login=False)
            assert kinds(capable) == ["provider-login", "bar"]
            assert kinds(old) == ["bar"]
            # No sidecar at all for a viewer that never negotiated inline UI.
            legacy = splice(inline_ui=False, provider_login=False)
            assert legacy is not None and "inline_ui" not in legacy
            assert old is not None and capable is not None
            # Guidance is identical prose for both viewers; only the card differs.
            capable_row = capable["inline_ui"]["messages"]["a-1"]
            old_row = old["inline_ui"]["messages"]["a-1"]
            assert capable_row["text"] == old_row["text"]
            assert "Open Settings" in old_row["text"]
            assert capable_row["widgets"][1] == old_row["widgets"][0]

            # The provider placement yields first: with the bound exactly on the BASE
            # sidecar the capable viewer still splices, just without the card...
            base_size = len(json.dumps(old["inline_ui"], separators=(",", ":")))
            assert len(json.dumps(capable["inline_ui"], separators=(",", ":"))) > base_size
            with monkeypatch.context() as mp:
                mp.setattr(utils_mod, "_MAX_INLINE_UI_SIDECAR_BYTES", base_size)
                at_bound = splice(inline_ui=True, provider_login=True)
                assert at_bound is not None
                assert at_bound["inline_ui"] == old["inline_ui"]
                # ...and one byte less is the BASE failing, which is the only re-read cause.
                mp.setattr(utils_mod, "_MAX_INLINE_UI_SIDECAR_BYTES", base_size - 1)
                assert splice(inline_ui=True, provider_login=True) is None
                assert splice(inline_ui=True, provider_login=False) is None

            # Provider-only entry over budget never emits a synthetic durable None tombstone.
            provider_only_entry = TranscriptEntry(
                id="a-provider-only",
                ts=5.0,
                type="message",
                payload={"role": "assistant", "content": [{"type": "text", "text": "sign in"}]},
                inline_ui_source_version=1,
                inline_ui_source_blocks=((0, f"Sign in first.\n\n{card}\nEnd."),),
            )
            with monkeypatch.context() as mp:
                mp.setattr(utils_mod, "_MAX_INLINE_UI_SIDECAR_BYTES", 32)
                over_only = bridge._splice_appended_snapshot_entries(
                    base_history,
                    [provider_only_entry],
                    open_frame=True,
                    condensed=False,
                    hide_cross_session=False,
                    supplements=False,
                    diff_bindings=False,
                    inline_ui=True,
                    inline_ui_provider_login=True,
                )
                assert over_only is not None
                assert "inline_ui" not in over_only
    finally:
        await pool.close()


def test_m1_find_runtime_record_preserves_zombie_and_birth_token_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M1: check_zombie=True rejects zombies and mismatched .execution-lease birth tokens."""
    from local_operator import resume as resume_mod

    sid = "m1check00001"
    pid = os.getpid()
    _write_pid_marker(tmp_path, sid, pid)
    registry.publish(_record(pid, sid, port=41299, protocol=2), root=tmp_path)

    # 1) Zombie sample with FRESH heartbeat -> rejected under check_zombie=True.
    zombie_sample = SimpleNamespace(zombie=True, is_birth=lambda _s, _t: True)
    monkeypatch.setattr(resume_mod, "process_sample", lambda _p: zombie_sample)
    assert attach_client.find_runtime_record(tmp_path, sid, check_zombie=True) == (None, None)

    # Explicit check_zombie=False still uses the O(1) direct read fast path.
    found_fast, owner_fast = attach_client.find_runtime_record(tmp_path, sid, check_zombie=False)
    assert found_fast is not None and owner_fast == pid

    # 2) Mismatched birth token with FRESH heartbeat -> rejected under check_zombie=True.
    recycled_sample = SimpleNamespace(zombie=False, is_birth=lambda _s, _t: False)
    monkeypatch.setattr(resume_mod, "process_sample", lambda _p: recycled_sample)
    monkeypatch.setattr(
        resume_mod,
        "_mirror_identity",
        lambda _dir, _pid: ("ps-lstart-c-v1", "Wed Jan  1 00:00:00 2020"),
    )
    assert attach_client.find_runtime_record(tmp_path, sid, check_zombie=True) == (None, None)


@pytest.mark.asyncio
async def test_m2_run_settle_publish_drops_stale_cold_replace_after_live_rollover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M2: delayed off-loop cold:True frontend.replace must not overwrite a live update."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(utils_mod, "RECONNECT_DWELL_S", 0)
    pool = utils_mod.DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    try:
        async with pool.session(sid, read=True) as bridge:
            remote = bridge.remote
            assert remote is not None and remote.is_cold
            entered = asyncio.Event()
            release = asyncio.Event()
            real_off_loop = bridge._wire_state_off_loop

            async def delayed_off_loop(capture: Any) -> dict[str, Any]:
                entered.set()
                await release.wait()
                return await real_off_loop(capture)

            monkeypatch.setattr(bridge, "_wire_state_off_loop", delayed_off_loop)
            bridge.subscribe(frontend_replace=True)
            bridge._schedule_settle_publish(remote, emit_replace=True)
            await asyncio.wait_for(entered.wait(), timeout=2.0)

            # Concurrent live rollover lands at a newer bridge seq before build completes.
            monkeypatch.setattr(
                remote, "_client", SimpleNamespace(connected=True, features=frozenset())
            )
            remote._note_wire_answer()
            bridge.publish("frontend.update", {"changes": {}, **bridge._cold_fields()})
            live_seq = bridge.sequence
            release.set()
            assert bridge._settle_publish_task is not None
            await asyncio.wait_for(bridge._settle_publish_task, timeout=2.0)

            assert bridge.sequence == live_seq
            last_frame = bridge.replay[-1][0]
            assert last_frame["type"] == "frontend.update"
            assert last_frame["payload"]["cold"] is False
            monkeypatch.setattr(remote, "_client", None)

            # R2-m1: an unrelated attention bump while STILL cold retries and
            # still publishes the honest cold-classified frontend.replace.
            assert remote.is_cold
            attempts = 0
            entered2 = asyncio.Event()
            release2 = asyncio.Event()

            async def delayed_once(capture: Any) -> dict[str, Any]:
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    entered2.set()
                    await release2.wait()
                return await real_off_loop(capture)

            monkeypatch.setattr(bridge, "_wire_state_off_loop", delayed_once)
            bridge._schedule_settle_publish(remote, emit_replace=True)
            await asyncio.wait_for(entered2.wait(), timeout=2.0)
            bridge.publish("attention", {"kind": "background"})
            release2.set()
            assert bridge._settle_publish_task is not None
            await asyncio.wait_for(bridge._settle_publish_task, timeout=2.0)
            assert attempts == 2
            final_frame = bridge.replay[-1][0]
            assert final_frame["type"] == "frontend.replace"
            assert final_frame["payload"]["cold"] is True
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_m4_on_runtime_retired_does_not_spawn_warm_for_passive_bridge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M4: retiring a passively retained bridge publishes cold replace but does not spawn."""
    from local_operator.mobile.attach_client import RETIRING_REASON

    now = 3000.0
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(utils_mod, "time", SimpleNamespace(monotonic=lambda: now, time=time.time))
    monkeypatch.setattr(utils_mod, "DWELL_TICK_S", 0.01)
    monkeypatch.setattr(utils_mod, "RECONNECT_DWELL_S", 20.0)
    monkeypatch.setattr(utils_mod, "PASSIVE_LIVE_DWELL_S", 300.0)

    pool = utils_mod.DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    warm_calls: list[int] = []
    withdrawn: list[int] = []
    try:
        async with pool.session(sid, read=True) as bridge:
            remote = bridge.remote
            assert remote is not None
            monkeypatch.setattr(
                remote, "_client", SimpleNamespace(connected=True, features=frozenset())
            )
            remote._note_wire_answer()

            async def spy_withdraw(*, timeout: Any = None) -> None:
                withdrawn.append(1)

            monkeypatch.setattr(remote, "withdraw_desktop_watch", spy_withdraw)
            monkeypatch.setattr(bridge, "_schedule_warm", lambda: warm_calls.append(1))
            sub = bridge.subscribe()
            # m2: sub.expires == 0.0 (no /watch beat) -> withdraws on entering passive dwell.
            stream = bridge.events(sub, epoch=bridge.epoch, after_seq=0)
            await anext(stream)
            await anext(stream)
            bridge.note_stream_ended(sub)
            await stream.aclose()

        now += 25.0
        for _ in range(100):
            if not bridge.dwelling:
                break
            await asyncio.sleep(0.01)
        assert bridge._passive_dwell_task is not None
        assert withdrawn == [1], "m2: passive dwell without active /watch must withdraw"

        remote._on_disconnected(RETIRING_REASON)
        assert warm_calls == [], "passive bridge retirement must never call _schedule_warm"
        for _ in range(100):
            if bridge.remote is None:
                break
            await asyncio.sleep(0.01)
        assert bridge.remote is None
    finally:
        await pool.close()


def test_m5_read_appended_entries_since_fails_closed_on_torn_line_offset(
    tmp_path: Path,
) -> None:
    """M5: offset captured mid-line (byte offset-1 != '\\n') returns None instead of dropping."""
    sid = "m5torn000001"
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    jpath = sdir / "transcript.jsonl"
    row1 = (
        json.dumps(
            {
                "id": "m-ok",
                "ts": 1.0,
                "type": "message",
                "payload": {"role": "user", "content": [{"type": "text", "text": "ok"}]},
            },
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    row2 = (
        json.dumps(
            {
                "id": "m-torn",
                "ts": 2.0,
                "type": "message",
                "payload": {"role": "assistant", "content": [{"type": "text", "text": "torn"}]},
            },
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    row3 = (
        json.dumps(
            {
                "id": "m-after",
                "ts": 3.0,
                "type": "message",
                "payload": {"role": "user", "content": [{"type": "text", "text": "after"}]},
            },
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")

    # Write row1 + partial row2; capture mid-line offset.
    split = len(row2) // 2
    jpath.write_bytes(row1 + row2[:split])
    st_mid = jpath.stat()
    assert st_mid.st_size == len(row1) + split

    # Writer finishes row2 and appends row3.
    with jpath.open("ab") as fh:
        fh.write(row2[split:] + row3)

    # Reading from mid-line offset MUST fail closed (None), never silently skip m-torn!
    assert (
        read_appended_entries_since(sdir, expected_ino=st_mid.st_ino, offset=st_mid.st_size) is None
    )
    assert (
        read_appended_messages_since(sdir, expected_ino=st_mid.st_ino, offset=st_mid.st_size)
        is None
    )
    # Reading from the clean newline offset after row1 reads BOTH m-torn and m-after.
    clean = read_appended_entries_since(sdir, expected_ino=st_mid.st_ino, offset=len(row1))
    assert clean is not None
    assert [e.id for e in clean[0]] == ["m-torn", "m-after"]


@pytest.mark.asyncio
async def test_m6_multi_viewer_cold_snapshot_cut_does_not_hide_m2_from_viewer1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M6: Viewer 2's snapshot {m1, m2} must not hide m2 from Viewer 1's gap delta."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(utils_mod, "RECONNECT_DWELL_S", 0)
    pool = utils_mod.DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    sdir = tmp_path / "sessions" / sid
    jpath = sdir / "transcript.jsonl"
    with jpath.open("wb") as fh:
        _write_jsonl_row(
            fh,
            {
                "id": "m1",
                "ts": 1.0,
                "type": "message",
                "payload": {"role": "user", "content": [{"type": "text", "text": "one"}]},
            },
        )
    try:
        async with pool.session(sid, read=True) as bridge:
            remote = bridge.remote
            assert remote is not None and remote.is_cold
            sub1 = bridge.subscribe(frontend_replace=True)
            sub1.opened = True

            # Viewer 1 receives cold snapshot containing only {m1}.
            snap1 = await bridge.snapshot(open_frame=True)
            assert [e["id"] for e in snap1["payload"]["history"]["entries"]] == ["m1"]

            # m2 lands on disk before Viewer 2's cold snapshot.
            with jpath.open("ab") as fh:
                _write_jsonl_row(
                    fh,
                    {
                        "id": "m2",
                        "ts": 2.0,
                        "type": "message",
                        "payload": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "two"}],
                        },
                    },
                )
            snap2 = await bridge.snapshot(open_frame=True)
            assert [e["id"] for e in snap2["payload"]["history"]["entries"]] == ["m1", "m2"]
            # m2 MUST NOT be seeded into remote._message_events yet!
            assert "m2" not in remote._message_events

            # Live bind completes -> HistoryDeltaEvent MUST include m2 for Viewer 1.
            monkeypatch.setattr(
                remote, "_client", SimpleNamespace(connected=True, features=frozenset())
            )
            remote._note_wire_answer()
            sync = _make_sync(sid, live_cursor="m2")
            remote._install_frontend(sync.snapshot, publish=False)
            await remote._load_frontend_history(sync)
            remote._finish_sync()
            bridge._schedule_settle_publish(remote, emit_replace=False)
            assert bridge._settle_publish_task is not None
            await asyncio.wait_for(bridge._settle_publish_task, timeout=5.0)

            deltas = [
                f
                for f, _ in bridge.replay
                if f["type"] == "event" and f["payload"].get("type") == "history_delta"
            ]
            assert len(deltas) == 1
            assert [m["id"] for m in deltas[0]["payload"]["messages"]] == ["m2"]
            monkeypatch.setattr(remote, "_client", None)
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_m1_minor_cold_runtime_is_busy_ignores_stale_cached_runtime_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m1: stale remote._runtime_record(busy=True) after _go_cold must not report tail live."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(utils_mod, "RECONNECT_DWELL_S", 0)
    pool = utils_mod.DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    try:
        async with pool.session(sid, read=True) as bridge:
            assert bridge.remote is not None and bridge.remote.is_cold
            bridge.remote._runtime_record = _record(999999, sid, busy=True)
            assert bridge._is_tail_live() is False
    finally:
        await pool.close()


def test_m3_minor_sync_prefix_save_joins_in_flight_deferred_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m3: _save_prefix_cache_from_path joins any pending deferred save before writing."""
    sid = "a3join000001"
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    jpath = sdir / "transcript.jsonl"
    with jpath.open("wb") as fh:
        for i in range(4):
            _write_jsonl_row(
                fh,
                {
                    "id": f"m{i}",
                    "ts": float(i + 1),
                    "type": "message",
                    "payload": {"role": "user", "content": [{"type": "text", "text": f"t{i}"}]},
                },
            )
        _write_jsonl_row(
            fh,
            {
                "id": "cmp0",
                "ts": 5.0,
                "type": "compaction",
                "payload": {"summary": "s", "first_kept_entry_id": "m2"},
            },
        )
        _write_jsonl_row(
            fh,
            {
                "id": "m_end",
                "ts": 6.0,
                "type": "message",
                "payload": {"role": "user", "content": [{"type": "text", "text": "end"}]},
            },
        )

    order: list[str] = []
    started = threading.Event()
    real_save = prefix_cache.save_prefix_cache

    def ordered_save(*args: Any, **kwargs: Any) -> bool:
        if threading.current_thread().name.startswith("lop-prefix-save-"):
            order.append("deferred_start")
            started.set()
            time.sleep(0.05)
            res = real_save(*args, **kwargs)
            order.append("deferred_end")
            return res
        order.append("sync_start")
        res = real_save(*args, **kwargs)
        order.append("sync_end")
        return res

    monkeypatch.setattr(prefix_cache, "save_prefix_cache", ordered_save)
    tr = Transcript(sdir)
    try:
        assert started.wait(timeout=2.0)
        tr._save_prefix_cache_from_path()
        assert order == ["deferred_start", "deferred_end", "sync_start", "sync_end"]
    finally:
        tr.close()


def test_splice_appended_snapshot_entries_fails_closed_on_pending_and_straddling_job_results(
    tmp_path: Path,
) -> None:
    """Snapshot splice fails closed when a trailing ``attention_started`` stays
    unconsumed or a batched ``job_result`` straddles cached and appended rows."""
    from local_operator.server.utils.desktop_sessions import DesktopSessionBridge
    from local_operator.session.transcript import TranscriptEntry

    bridge = DesktopSessionBridge(root=tmp_path, session_id="s-splice-inv", cwd=str(tmp_path))

    base_history: dict[str, Any] = {
        "entries": [
            {
                "id": "u-0",
                "ts": 1.0,
                "ts_source": "entry",
                "type": "message",
                "payload": {"role": "user", "content": [{"type": "text", "text": "watch"}]},
            },
            {
                "id": "jr-1",
                "ts": 2.0,
                "ts_source": "entry",
                "type": "message",
                "payload": {
                    "kind": "custom",
                    "custom_type": "job_result",
                    "details": {"text": "Job 1 done"},
                },
            },
        ],
        "has_more": False,
        "cursor_missing": False,
    }

    att_solo = TranscriptEntry(
        id="att-solo",
        ts=10.0,
        type="custom",
        payload={"custom_type": "attention_started", "details": {"token": "t1", "opener": "wake"}},
    )
    ac_only = TranscriptEntry(
        id="ac-only",
        ts=11.0,
        type="message",
        payload={
            "role": "assistant",
            "content": [],
            "tool_calls": [{"id": "c-1", "name": "bash", "arguments": {"cmd": "ls"}}],
        },
    )

    splice_kwargs = dict(
        open_frame=True,
        condensed=False,
        hide_cross_session=False,
        supplements=False,
        diff_bindings=False,
        inline_ui=False,
        inline_ui_provider_login=False,
    )

    # (2a) Solo trailing attention_started fails closed (None) so cut offset cannot advance past it.
    assert (
        bridge._splice_appended_snapshot_entries(base_history, [att_solo], **splice_kwargs) is None
    )
    # (2a) attention_started + empty tool-call-only assistant shell leaves pending armed -> None.
    assert (
        bridge._splice_appended_snapshot_entries(base_history, [att_solo, ac_only], **splice_kwargs)
        is None
    )

    # (2b) Batched job_result (input_count=2) straddling cached jr-1 and appended jr-2 fails closed!
    jr_2 = TranscriptEntry(
        id="jr-2",
        ts=12.0,
        type="message",
        payload={
            "kind": "custom",
            "custom_type": "job_result",
            "details": {"text": "Job 2 done"},
        },
    )
    att_jr_batch = TranscriptEntry(
        id="att-jr-batch",
        ts=12.5,
        type="custom",
        payload={
            "custom_type": "attention_started",
            "details": {"token": "t-jr", "opener": "job_result", "input_count": 2},
        },
    )
    assert (
        bridge._splice_appended_snapshot_entries(
            base_history, [jr_2, att_jr_batch], **splice_kwargs
        )
        is None
    )

    # Non-contiguous control: intervening assistant between jr-1 and jr-2 stays self-contained.
    a_between = TranscriptEntry(
        id="a-between",
        ts=11.5,
        type="message",
        payload={"role": "assistant", "content": [{"type": "text", "text": "between"}]},
    )
    spliced_non_contig = bridge._splice_appended_snapshot_entries(
        base_history, [a_between, jr_2, att_jr_batch], **splice_kwargs
    )
    assert spliced_non_contig is not None
    by_id = {row["id"]: row for row in spliced_non_contig["entries"]}
    assert by_id["jr-2"].get("invocation_start") is True
    assert "invocation_start" not in by_id["jr-1"]
