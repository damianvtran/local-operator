"""GIL-convoy deferrals behind interactive open activity.

WHY (2026-12-31 receipt): live ``desktop-interactions`` rows show the
warm-switch history stage spending 10-30x its own CPU in WALL time inside
``lop serve`` (``history_select_ms`` 169/742/515 against ``history_select_cpu_ms``
10/70/42), and an injected spike read the same condensed page in 10-30 ms in a
quiet process versus 350-2 000 ms beside same-process JSON-burning threads. Any
interactive open stamps ``transcript_index``'s process-wide activity window;
GIL-heavy background work that no first frame waits on defers behind it,
bounded so nonstop clicking never starves it.

These cells pin the desktop-side contract:

* a GENUINELY BACKGROUND wire-state build (``_WireCapture`` without
  ``awaited``, no timing carrier) defers behind the window -- on the LOOP,
  before it is submitted, so it holds no slot of the 4-worker snapshot pool
  (review M3);
* a frame a viewer or first frame awaits (``capture.awaited``: every snapshot,
  the settle ``frontend.replace``, the held-back viewer correction) never
  defers -- the paint-open snapshot route has no timing carrier and must not
  wait out the window its own request started (review M2 / m1);
* ``AttachedSession.cold`` awaits the async deferral with its own session id
  (the clicked conversation's own build is exempt, proven in
  ``test_transcript_index``).
"""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.asks import store as asks_store
from local_operator.server.utils import desktop_sessions as module
from local_operator.session import transcript_index as ti
from local_operator.session.attached import AttachedSession
from local_operator.session.frontend_state import FrontendSessionState

SID = "synthetic-interactive-defer"


@pytest.fixture(autouse=True)
def _clean_state():
    ti._reset_for_tests()
    yield
    ti._reset_for_tests()


async def _noop(*args: Any, **kwargs: Any) -> Any:
    return None


def _stub_wire_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "_wire_state_of", lambda capture: {"snapshot": {}})


def _bridge_with_cold_facade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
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
    monkeypatch.setattr(type(bridge), "dwelling", property(lambda self: True))
    return bridge, remote


@pytest.mark.asyncio
async def test_background_wire_build_defers_on_the_loop_and_awaited_frames_do_not(
    tmp_path, monkeypatch
) -> None:
    """A background capture defers BEFORE submit; awaited/timed frames never defer."""
    deferred: list[float] = []

    async def spy(*_args: Any, **_kwargs: Any) -> float:
        deferred.append(1.0)
        return 1.0

    monkeypatch.setattr(ti, "defer_to_interactive_open_async", spy)
    _stub_wire_state(monkeypatch)
    bridge = module.DesktopSessionBridge(tmp_path, SID, str(tmp_path))
    bridge.attention_task = asyncio.current_task()
    monkeypatch.setattr(type(bridge), "dwelling", property(lambda self: True))
    ti.note_interactive_open(SID)
    try:
        # Background capture (no awaited marker, no timing): gives way.
        await bridge._wire_state_off_loop(module._WireCapture(reference=object(), attention={}))
        assert deferred == [1.0], "a background wire build did not defer"
        # A viewer-awaited capture (the snapshot route / settle correction):
        # never defers, even with the window fresh.
        await bridge._wire_state_off_loop(
            module._WireCapture(reference=object(), attention={}, awaited=True)
        )
        assert deferred == [1.0], "an awaited frame deferred behind its own window"
        # A timing carrier (the /events open's snapshot) is awaited too.
        timing = module.OpenFrameTiming(time.monotonic())
        await bridge._wire_state_off_loop(
            module._WireCapture(reference=object(), attention={}), timing=timing
        )
        assert deferred == [1.0], "a timed snapshot build deferred"
    finally:
        bridge.attention_task = None
        module.shutdown_snapshot_pool()


@pytest.mark.asyncio
async def test_deferred_background_builds_hold_no_pool_slot_for_an_awaited_build(
    tmp_path, monkeypatch
) -> None:
    """Review M3: four deferred background builds must not starve the awaited build.

    SNAPSHOT_BUILD_WORKERS is 4. A deferral that sleeps on a pool worker fills
    every slot for the whole window and the interactive build queues behind it
    (249 ms measured vs 0.3 ms). Waiting on the loop holds no slot.
    """
    monkeypatch.setattr(ti, "_INTERACTIVE_WINDOW_S", 0.25)
    monkeypatch.setattr(ti, "_YIELD_SLICE_S", 0.005)
    _stub_wire_state(monkeypatch)
    bridge = module.DesktopSessionBridge(tmp_path, SID, str(tmp_path))
    bridge.attention_task = asyncio.current_task()
    monkeypatch.setattr(type(bridge), "dwelling", property(lambda self: True))
    ti.note_interactive_open(SID)
    background: list[asyncio.Task[dict[str, Any]]] = []
    try:
        for _ in range(4):
            background.append(
                asyncio.create_task(
                    bridge._wire_state_off_loop(
                        module._WireCapture(reference=object(), attention={})
                    )
                )
            )
        for _ in range(10):
            await asyncio.sleep(0)
        assert all(not task.done() for task in background), "background builds did not defer"

        started = time.monotonic()
        frame = await bridge._wire_state_off_loop(
            module._WireCapture(reference=object(), attention={}, awaited=True)
        )
        awaited_elapsed = time.monotonic() - started
        assert frame == {"snapshot": {}}
        assert (
            awaited_elapsed < 0.08
        ), f"awaited build queued behind deferred background builds ({awaited_elapsed:.3f}s)"
        # The background builds are still waiting out the window (no starve of
        # the window itself) and complete once it passes.
        assert all(not task.done() for task in background)
        results = await asyncio.wait_for(asyncio.gather(*background), timeout=2.0)
        assert all(result == {"snapshot": {}} for result in results)
    finally:
        for task in background:
            if not task.done():
                task.cancel()
        bridge.attention_task = None
        module.shutdown_snapshot_pool()


@pytest.mark.asyncio
async def test_a_snapshot_frame_never_waits_out_the_interactive_window(
    tmp_path, monkeypatch
) -> None:
    """Review M2: a snapshot without a timing carrier (the open-frame route) is awaited."""
    monkeypatch.setattr(ti, "_INTERACTIVE_WINDOW_S", 0.25)
    _stub_wire_state(monkeypatch)
    bridge, remote = _bridge_with_cold_facade(tmp_path, monkeypatch)
    bridge.attention_task = asyncio.current_task()

    async def _page(**_: Any) -> dict[str, Any]:
        return {"entries": [], "has_more": False, "cursor_missing": False}

    monkeypatch.setattr(bridge, "history", _page)
    ti.note_interactive_open(SID)
    try:
        started = time.monotonic()
        frame = await asyncio.wait_for(bridge.snapshot(open_frame=True), timeout=2.0)
        elapsed = time.monotonic() - started
        assert frame["payload"]["frontend"] == {"snapshot": {}}
        assert elapsed < 0.1, f"a snapshot frame waited out its own interactive window ({elapsed}s)"
    finally:
        bridge.attention_task = None
        module.shutdown_snapshot_pool()


@pytest.mark.asyncio
async def test_a_settle_correction_frame_never_defers(tmp_path, monkeypatch) -> None:
    """Review m1: the settle ``frontend.replace`` a viewer is owed does not defer."""
    deferred: list[float] = []

    async def spy(*_args: Any, **_kwargs: Any) -> float:
        deferred.append(1.0)
        return 1.0

    monkeypatch.setattr(ti, "defer_to_interactive_open_async", spy)
    _stub_wire_state(monkeypatch)
    bridge, remote = _bridge_with_cold_facade(tmp_path, monkeypatch)
    bridge.attention_task = asyncio.current_task()
    ti.note_interactive_open(SID)
    try:
        bridge._schedule_settle_publish(remote, emit_replace=True)
        task = bridge._settle_publish_task
        assert task is not None
        await asyncio.wait_for(task, timeout=2.0)
        assert deferred == [], "a settle correction frame deferred behind the window"
    finally:
        bridge.attention_task = None
        module.shutdown_snapshot_pool()


@pytest.mark.asyncio
async def test_a_cold_facade_build_awaits_the_interactive_open_window(
    tmp_path, monkeypatch
) -> None:
    """``AttachedSession.cold`` calls the async deferral with its own session id."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions").mkdir(parents=True, exist_ok=True)

    calls: list[tuple[str | None, dict[str, Any]]] = []
    real = ti.defer_to_interactive_open_async

    async def spy(session_id: str | None = None, **kwargs: Any) -> float:
        calls.append((session_id, kwargs))
        return await real(session_id=session_id, **kwargs)

    monkeypatch.setattr(ti, "defer_to_interactive_open_async", spy)

    async def _never() -> None:
        raise AssertionError("takeover was not expected")

    ti.note_interactive_open("some-other-session")
    viewer = await AttachedSession.cold(
        SID, config_dir=tmp_path, cwd=str(tmp_path), takeover_factory=_never
    )
    try:
        assert calls and calls[0][0] == SID, "cold() did not await the deferral"
    finally:
        await viewer.dispose()
