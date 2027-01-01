"""The first-frame read-attach grace overlaps the snapshot's parallel reads.

Live evidence on v0.135.20: warm ``/events`` opens logged ``attach_ms`` at a
near-constant ~151 ms (the full ``READ_FIRST_FRAME_GRACE_S``) BEFORE the
snapshot build started, while the owner runtime's own ``frontend bind``
routinely lands after the 150 ms grace under load (runtime.log: "missed the
100 ms on-loop grace" measured 118-552 ms). The bounded wait is still owed so
a healthy owner's attach lands in the first frame, so it is no longer awaited
serially ahead of the snapshot: ``acquire(read=True, open_timing=...)`` starts
the wait as the bridge's first-frame gate (``_await_open_attach_gate``) and
``snapshot`` joins it INSIDE its parallel-read gather. Same bounded grace,
same single-flight attempt, same first-frame live/cold outcome; only the
ordering changes.

Pinned here:

* a warm open's acquire returns without spending the grace serially, and the
  snapshot's history read starts while the gate is still pending;
* the first snapshot still waits out the same grace (cold frame when the
  attach did not land inside it), and an attach that lands inside the grace
  still yields a live first frame;
* the owner-claim local grace, the peer grace, and the cold-built no-mirror
  skip carry their unchanged values (the skip still starts no gate).
"""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.asks import store as asks_store
from local_operator.server.utils import desktop_sessions as module
from local_operator.session.attached import AttachedSession
from local_operator.session.frontend_state import FrontendSessionState

pytestmark = pytest.mark.asyncio

SID = "s-overlap"


async def _noop(*args: Any, **kwargs: Any) -> Any:
    return None


async def _wire_stub(capture: Any, *, timing: Any = None) -> dict[str, Any]:
    return {"snapshot": {}, "conversation_title": ""}


def _bridge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
    """A bridge over a real cold ``AttachedSession`` with an owner claim mirror."""
    bridge = module.DesktopSessionBridge(tmp_path, SID, str(tmp_path))
    remote = AttachedSession(
        config_dir=tmp_path,
        session_id=SID,
        takeover_factory=module._no_takeover,
        surface="desktop",
    )
    remote._install_frontend(FrontendSessionState(session_id=SID, epoch="e", cwd=str(tmp_path)))
    bridge.remote = remote
    marker = tmp_path / "sessions" / SID / ".session.pid"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(str(os.getpid()))
    (tmp_path / asks_store.SESSIONS_DIRNAME / SID).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(bridge, "_shared_attention_refresh", _noop)
    monkeypatch.setattr(bridge, "_cold_ask_rows", _noop)
    monkeypatch.setattr(bridge, "_stored_title_fallback", _noop)
    monkeypatch.setattr(bridge, "_wire_state_off_loop", _wire_stub)
    monkeypatch.setattr(type(bridge), "dwelling", property(lambda self: True))
    return bridge, remote


def _page(**_: Any) -> dict[str, Any]:
    return {"entries": [], "has_more": False, "cursor_missing": False}


async def test_warm_open_overlaps_the_grace_with_the_snapshot_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bridge, remote = _bridge(tmp_path, monkeypatch)
    bridge.attention_task = asyncio.current_task()
    grace = 0.4
    monkeypatch.setattr(module, "READ_FIRST_FRAME_GRACE_S", grace)
    release_attach = asyncio.Event()

    async def attach(**_: Any) -> bool:
        await release_attach.wait()
        return False

    monkeypatch.setattr(remote, "attach_existing", attach)
    history_started = asyncio.Event()
    release_history = asyncio.Event()

    async def history(**_: Any) -> dict[str, Any]:
        history_started.set()
        await release_history.wait()
        return _page()

    monkeypatch.setattr(bridge, "history", history)
    timing = module.OpenFrameTiming(time.monotonic())

    acquire_started = time.monotonic()
    acquired = await asyncio.wait_for(bridge.acquire(read=True, open_timing=timing), timeout=2.0)
    acquire_elapsed = time.monotonic() - acquire_started
    assert acquired is remote
    assert acquire_elapsed < grace / 2, "acquire waited the grace serially"
    gate = bridge._open_attach_gates[timing]
    assert not gate.done()
    assert timing.attach_s is None

    snapshot_started = time.monotonic()
    snap_task = asyncio.create_task(bridge.snapshot(open_frame=True, open_timing=timing))
    await asyncio.wait_for(history_started.wait(), timeout=1.0)
    assert not gate.done(), "history read did not begin until the grace finished"
    assert not snap_task.done(), "snapshot returned while the gate/read were pending"

    await asyncio.wait_for(gate, timeout=1.0)
    assert not snap_task.done(), "snapshot returned before its pending history read"
    # The history read that began DURING the grace finishes now; serialising
    # would have spent grace + history, overlap spends max(grace, history).
    release_history.set()
    frame = await asyncio.wait_for(snap_task, timeout=1.0)
    snapshot_elapsed = time.monotonic() - snapshot_started
    assert snapshot_elapsed < grace * 1.5, "snapshot spent grace and history serially"
    assert frame["payload"]["cold"] is True
    assert timing.attach_s is not None and timing.attach_s >= grace * 0.9
    # The grace split: the wait was the whole grace and the task never landed;
    # the snapshot gather joined the gate near its completion.
    assert timing.gate_delay_s is not None and timing.gate_delay_s >= 0.0
    assert timing.gate_wait_s is not None and timing.gate_wait_s >= grace * 0.9
    assert timing.attach_landed is False
    assert timing.gate_join_s is not None and timing.gate_join_s >= grace * 0.8
    assert timing.attach_s == pytest.approx(timing.gate_delay_s + timing.gate_wait_s, abs=0.01)
    task = bridge.read_attach_task
    assert task is not None and task in bridge.read_attach_outran
    release_attach.set()
    await bridge.release()


async def test_attach_landing_inside_the_grace_is_still_in_the_first_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bridge, remote = _bridge(tmp_path, monkeypatch)
    bridge.attention_task = asyncio.current_task()
    monkeypatch.setattr(module, "READ_FIRST_FRAME_GRACE_S", 0.4)
    land = asyncio.Event()

    def go_live() -> None:
        remote._client = SimpleNamespace(connected=True)
        remote._ready_for_events = True
        remote._verified_at = time.time()
        remote._socketed_unsynced = False
        remote._read_cold_reason = None

    async def attach(**_: Any) -> bool:
        await land.wait()
        go_live()
        return True

    monkeypatch.setattr(remote, "attach_existing", attach)
    monkeypatch.setattr(bridge, "history", lambda **_: asyncio.sleep(0, result=_page()))
    timing = module.OpenFrameTiming(time.monotonic())
    await bridge.acquire(read=True, open_timing=timing)
    gate = bridge._open_attach_gates[timing]
    snap_task = asyncio.create_task(bridge.snapshot(open_frame=True, open_timing=timing))
    for _ in range(5):
        await asyncio.sleep(0)
    assert not snap_task.done(), "frame did not wait for the grace gate"
    assert not gate.done()
    land.set()
    frame = await asyncio.wait_for(snap_task, timeout=1.0)
    assert frame["payload"]["cold"] is False
    assert frame["payload"]["cold_reason"] is None
    assert timing.attach_s is not None and timing.attach_s < 0.3
    # The wait ended because the attach task completed, not on the timeout.
    assert timing.attach_landed is True
    assert timing.gate_wait_s is not None and 0.0 <= timing.gate_wait_s < 0.3
    assert timing.gate_delay_s is not None and timing.gate_delay_s >= 0.0
    task = bridge.read_attach_task
    assert task is not None and task not in bridge.read_attach_outran
    await bridge.release()


def _go_live(remote: Any) -> None:
    remote._client = SimpleNamespace(connected=True)
    remote._ready_for_events = True
    remote._verified_at = time.time()
    remote._socketed_unsynced = False
    remote._read_cold_reason = None


async def test_an_owner_answering_in_30_ms_is_live_at_the_50_ms_local_grace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 30 ms owner answer still lands in Frame 1 under the 50 ms grace."""
    bridge, remote = _bridge(tmp_path, monkeypatch)
    bridge.attention_task = asyncio.current_task()
    grace = module.READ_FIRST_FRAME_GRACE_S
    assert grace == pytest.approx(0.05)

    async def attach(**_: Any) -> bool:
        await asyncio.sleep(0.03)
        _go_live(remote)
        return True

    monkeypatch.setattr(remote, "attach_existing", attach)
    monkeypatch.setattr(bridge, "history", lambda **_: asyncio.sleep(0, result=_page()))
    timing = module.OpenFrameTiming(time.monotonic())
    await bridge.acquire(read=True, open_timing=timing)
    frame = await asyncio.wait_for(
        bridge.snapshot(open_frame=True, open_timing=timing), timeout=2.0
    )
    assert frame["payload"]["cold"] is False
    assert frame["payload"]["cold_reason"] is None
    assert timing.attach_landed is True
    assert timing.attach_s is not None and timing.attach_s < grace
    task = bridge.read_attach_task
    assert task is not None and task not in bridge.read_attach_outran
    await bridge.release()


async def test_an_owner_answering_after_the_50_ms_grace_paints_cold_and_replaces_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An owner slower than 50 ms yields a cold first frame, then one replace.

    The old 150 ms grace held the first paint for an answer that nearly never
    landed inside it; at 50 ms the cold frame is served at the grace and the
    late landing still publishes exactly one ``frontend.replace`` on settle.
    """
    bridge, remote = _bridge(tmp_path, monkeypatch)
    bridge.attention_task = asyncio.current_task()
    grace = module.READ_FIRST_FRAME_GRACE_S
    gate = asyncio.Event()
    published: list[int] = []
    monkeypatch.setattr(bridge, "publish_frontend_replace", lambda: published.append(1))

    async def attach(**_: Any) -> bool:
        await gate.wait()
        _go_live(remote)
        return True

    monkeypatch.setattr(remote, "attach_existing", attach)
    monkeypatch.setattr(bridge, "history", lambda **_: asyncio.sleep(0, result=_page()))
    timing = module.OpenFrameTiming(time.monotonic())
    await bridge.acquire(read=True, open_timing=timing)
    frame = await asyncio.wait_for(
        bridge.snapshot(open_frame=True, open_timing=timing), timeout=2.0
    )
    assert frame["payload"]["cold"] is True
    assert timing.attach_landed is False
    assert timing.gate_wait_s is not None and timing.gate_wait_s >= grace * 0.8
    assert timing.gate_wait_s < grace * 5
    assert timing.attach_s is not None and timing.attach_s < grace * 5
    task = bridge.read_attach_task
    assert task is not None and task in bridge.read_attach_outran
    assert published == [], "a replace was published before the attach settled"

    gate.set()
    assert await asyncio.wait_for(task, timeout=2.0) is True
    for _ in range(10):
        await asyncio.sleep(0)
    assert published == [1], "the late landing did not publish exactly one replace"
    await asyncio.sleep(0.02)
    assert published == [1], "the settle published more than one replace"
    await bridge.release()


@pytest.mark.parametrize("peer", [False, True])
async def test_grace_values_are_unchanged_for_owner_and_peer_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, peer: bool
) -> None:
    bridge, remote = _bridge(tmp_path, monkeypatch)
    bridge.attention_task = asyncio.current_task()
    if peer:
        bridge.remote_row = {"session_id": SID}
    gate_event = asyncio.Event()

    async def attach(**_: Any) -> bool:
        await gate_event.wait()
        return False

    monkeypatch.setattr(remote, "attach_existing", attach)
    seen: list[float] = []
    real_wait = asyncio.wait

    class _AsyncioProxy:
        def __getattr__(self, name: str) -> Any:
            return getattr(asyncio, name)

        async def wait(self, tasks: Any, *, timeout: float) -> Any:
            seen.append(timeout)
            return await real_wait(tasks, timeout=0)

    monkeypatch.setattr(module, "asyncio", _AsyncioProxy())
    timing = module.OpenFrameTiming(time.monotonic())
    acquired = await asyncio.wait_for(bridge.acquire(read=True, open_timing=timing), timeout=2.0)
    assert acquired is remote
    gate = bridge._open_attach_gates[timing]
    await asyncio.wait_for(gate, timeout=2.0)
    expected = module.REMOTE_READ_FIRST_FRAME_GRACE_S if peer else module.READ_FIRST_FRAME_GRACE_S
    assert seen == [expected]
    assert timing.attach_s is not None
    await bridge.release()


async def test_gate_delay_and_wait_split_under_loop_starvation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``gate_delay_s`` is the wait's late start, not grace spent."""
    bridge, remote = _bridge(tmp_path, monkeypatch)
    bridge.attention_task = asyncio.current_task()
    grace = module.READ_FIRST_FRAME_GRACE_S
    release_attach = asyncio.Event()

    async def attach(**_: Any) -> bool:
        await release_attach.wait()
        return False

    monkeypatch.setattr(remote, "attach_existing", attach)
    monkeypatch.setattr(bridge, "history", lambda **_: asyncio.sleep(0, result=_page()))
    timing = module.OpenFrameTiming(time.monotonic())
    await bridge.acquire(read=True, open_timing=timing)
    gate = bridge._open_attach_gates[timing]
    assert not gate.done()
    # Block the loop the way starvation does: the gate task has been created
    # but cannot begin its wait until this synchronous sleep returns.
    starve_s = max(0.08, grace + 0.03)
    time.sleep(starve_s)
    snap_task = asyncio.create_task(bridge.snapshot(open_frame=True, open_timing=timing))
    frame = await asyncio.wait_for(snap_task, timeout=2.0)
    assert frame["payload"]["cold"] is True
    assert timing.gate_delay_s is not None and timing.gate_delay_s >= 0.06
    assert timing.gate_wait_s is not None and timing.gate_wait_s >= grace * 0.8
    assert timing.gate_wait_s < grace * 5
    assert timing.attach_landed is False
    assert timing.attach_s is not None
    assert timing.attach_s == pytest.approx(timing.gate_delay_s + timing.gate_wait_s, abs=0.01)
    assert timing.gate_join_s is not None and timing.gate_join_s >= grace * 0.8
    release_attach.set()
    await bridge.release()


async def test_traced_open_keeps_its_inline_wait_and_records_the_gate_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bridge, remote = _bridge(tmp_path, monkeypatch)
    bridge.attention_task = asyncio.current_task()
    monkeypatch.setattr(module.open_trace, "enabled", lambda: True)
    monkeypatch.setattr(module.open_trace, "mark", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(module, "READ_FIRST_FRAME_GRACE_S", 0.2)
    release_attach = asyncio.Event()

    async def attach(**_: Any) -> bool:
        await release_attach.wait()
        return False

    monkeypatch.setattr(remote, "attach_existing", attach)
    timing = module.OpenFrameTiming(time.monotonic())
    await asyncio.wait_for(bridge.acquire(read=True, open_timing=timing), timeout=2.0)
    assert bridge._open_attach_gates == {}, "traced open kept the deferred gate"
    assert timing.attach_landed is False
    assert timing.gate_delay_s is not None and timing.gate_delay_s >= 0.0
    assert timing.gate_wait_s is not None and timing.gate_wait_s >= 0.18
    assert timing.attach_s is not None
    assert timing.attach_s == pytest.approx(timing.gate_delay_s + timing.gate_wait_s, abs=0.01)
    assert timing.gate_join_s is None
    release_attach.set()
    await bridge.release()


async def test_cold_built_no_mirror_skip_still_starts_no_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "s-skip"
    remote = SimpleNamespace(
        is_cold=True,
        cold_reason="no-runtime",
        attaching=False,
        verified_at=None,
        attach_existing=lambda **_: asyncio.sleep(0, result=False),
        set_refresh_callback=lambda callback: None,
        set_local_cwd_callback=lambda callback: None,
        subscribe=lambda callback: lambda: None,
        subscribe_frontend=lambda callback: SimpleNamespace(unsubscribe=lambda: None),
    )

    async def cold(*args: Any, **kwargs: Any) -> Any:
        return remote

    monkeypatch.setattr(module, "run_open_meta", _noop)
    monkeypatch.setattr(module.AttachedSession, "cold", cold)
    bridge = module.DesktopSessionBridge(tmp_path, sid, str(tmp_path))
    bridge.attention_task = asyncio.current_task()
    monkeypatch.setattr(type(bridge), "dwelling", property(lambda self: True))
    waits: list[float] = []

    class _AsyncioProxy:
        def __getattr__(self, name: str) -> Any:
            return getattr(asyncio, name)

        async def wait(self, tasks: Any, *, timeout: float) -> Any:
            waits.append(timeout)
            return await asyncio.wait(tasks, timeout=timeout)

    monkeypatch.setattr(module, "asyncio", _AsyncioProxy())
    timing = module.OpenFrameTiming(time.monotonic())
    acquired = await asyncio.wait_for(bridge.acquire(read=True, open_timing=timing), timeout=2.0)
    assert acquired is remote
    assert waits == [], "cold-built no-mirror skip awaited a grace"
    assert bridge._open_attach_gates == {}
    assert timing.attach_s is not None and timing.attach_s < 0.1
    # No grace wait ran, so the gate split stays at its unrun default.
    assert timing.gate_delay_s is None
    assert timing.gate_wait_s is None
    assert timing.attach_landed is None
    assert timing.gate_join_s is None
    task = bridge.read_attach_task
    assert task is not None and task in bridge.read_attach_outran
    assert bridge._read_attach_ownerless_task is task
    await bridge.release()
