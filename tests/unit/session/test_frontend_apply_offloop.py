"""The viewer's canonical frontend apply runs off the loop, serially, in order.

WHY. Serve event-loop stall samples (pid 48478, 0.136.22) put the uvicorn loop
thread inside ``AttachedSession._on_frontend_update`` -> ``apply_update_view``
-> ``_apply_update`` -> ``_install`` for 12-17 s episodes while a desktop
switch waited behind it. ``_FrontendApplyPump`` now applies
``resolve_frame_attachments`` + ``FrontendUpdate.model_validate`` + the store
reduce/install on one serial worker per viewer, and keeps only the loop-affine
half (fan-out, facades, degraded resync, history invalidation) on the loop.

These tests pin the contract that makes the move safe: parity with the inline
path, strict sequence order under a burst, the shared single writer for
``_fold_live_event``, the failure/backlog teardown reason, pending-bind replay,
and that ``_on_frontend_update`` itself no longer blocks the loop on the
reduce.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from local_operator.harness.types import Message, MessageStartEvent, MessageUpdateEvent
from local_operator.session.attached import (
    AttachedSession,
    _FrontendApplyPump,
    _FrontendApplyWork,
)
from local_operator.session.frontend_state import (
    FrontendModelSpec,
    FrontendSessionState,
    FrontendStateStore,
    FrontendUpdate,
    JobState,
)


def _state(jobs: int = 3) -> FrontendSessionState:
    return FrontendSessionState(
        session_id="view-parent",
        epoch="owner",
        selected_model=FrontendModelSpec(provider="anthropic", model_id="m-1"),
        jobs=[
            JobState(id=f"child-{index}", type="task", status="running") for index in range(jobs)
        ],
    )


def _viewer(tmp_path: Path, *, jobs: int = 3, surface: str = "terminal") -> AttachedSession:
    async def never() -> None:
        raise AssertionError("no takeover expected")

    viewer = AttachedSession(
        config_dir=tmp_path,
        session_id="view-parent",
        takeover_factory=never,
        surface=surface,
    )
    viewer._install_frontend(_state(jobs))
    return viewer


class _FakeClient:
    """The client surface the applier touches: identity, ``close()``, closure.

    ``close()`` reports the closure the way ``AttachClient._pump``'s finally
    does — through the session's disconnect handler with the pump's generic
    reason — so the reason-substitution path is exercised end to end.
    """

    def __init__(self, viewer: AttachedSession, reason: str = "owner exited") -> None:
        self.viewer = viewer
        self.reason = reason
        self.closed: list[str] = []

    @property
    def connected(self) -> bool:
        return not self.closed

    def close(self) -> None:
        self.closed.append("closed")
        self.viewer._on_disconnected(self.reason)


async def _no_recovery() -> None:
    return None


# -- the separable publish step ----------------------------------------------


def test_apply_update_for_publish_defers_only_the_fan_out() -> None:
    store = FrontendStateStore(_state())
    seen: list[int] = []
    store.subscribe_updates(lambda update: seen.append(update.sequence))
    update = FrontendUpdate(epoch="owner", sequence=1, changes={"conversation_title": "split"})
    view, pending = store.apply_update_for_publish(update)
    assert store.state.sequence == 1
    assert store.state.conversation_title == "split"
    assert view.conversation_title == "split"
    assert seen == [], "the fan-out waits for the caller's publish()"
    pending.publish()
    assert seen == [1]


# -- parity with the inline path ---------------------------------------------


def test_same_frames_produce_the_same_state_frames_and_facades_as_inline(tmp_path: Path) -> None:
    viewer = _viewer(tmp_path, jobs=3)
    store = viewer._frontend_store
    assert store is not None
    inline = FrontendStateStore(_state(3))
    seen_off: list[tuple[int, dict[str, Any]]] = []
    seen_inline: list[tuple[int, dict[str, Any]]] = []
    store.subscribe_updates(lambda u: seen_off.append((u.sequence, dict(u.changes))))
    inline.subscribe_updates(lambda u: seen_inline.append((u.sequence, dict(u.changes))))
    upserted = JobState(id="child-1", type="task", status="completed").model_dump(mode="json")
    frames = [
        {
            "epoch": "owner",
            "sequence": 1,
            "changes": {"activity_phase": "responding", "conversation_title": "first"},
        },
        {
            "epoch": "owner",
            "sequence": 2,
            "changes": {},
            "job_deltas": {"upserted": [upserted]},
        },
        {
            "epoch": "owner",
            "sequence": 3,
            "changes": {
                "streaming": True,
                "selected_model": {
                    "provider": "openai",
                    "model_id": "m-2",
                },
            },
        },
    ]
    for frame in frames:
        inline.apply_update_view(FrontendUpdate.model_validate(frame))
        viewer._on_frontend_update(frame)
    viewer._flush_frontend_applies()

    assert seen_off == seen_inline, "subscribers see the same frames in the same order"
    assert store.state.model_dump() == inline.state.model_dump()
    assert viewer._streaming == inline.state.streaming
    assert viewer._model == inline.state.selected_model
    assert [(job.id, job.status) for job in viewer.jobs.list()] == [
        (job.id, job.status) for job in inline.state.jobs
    ]


def test_a_burst_is_applied_and_delivered_in_strict_sequence_order(tmp_path: Path) -> None:
    viewer = _viewer(tmp_path)
    store = viewer._frontend_store
    assert store is not None
    seen: list[int] = []
    store.subscribe_updates(lambda update: seen.append(update.sequence))
    for sequence in range(1, 51):
        viewer._on_frontend_update(
            {
                "epoch": "owner",
                "sequence": sequence,
                "changes": {"conversation_title": f"title-{sequence}"},
            }
        )
    viewer._flush_frontend_applies()
    assert seen == list(range(1, 51))
    assert store.state.sequence == 50
    assert store.state.conversation_title == "title-50"


# -- the shared single writer: _fold_live_event + updates --------------------


def test_live_fold_and_updates_share_one_writer_and_lose_nothing(tmp_path: Path) -> None:
    viewer = _viewer(tmp_path, surface="desktop")
    store = viewer._frontend_store
    assert store is not None
    seen: list[int] = []
    store.subscribe_updates(lambda update: seen.append(update.sequence))
    message = Message.assistant()
    message._inline_ui_source_version = 1
    viewer._on_frontend_update(
        {"epoch": "owner", "sequence": 1, "changes": {"conversation_title": "before-fold"}}
    )
    viewer._fold_desktop_message(MessageStartEvent(message=message))
    viewer._on_frontend_update(
        {"epoch": "owner", "sequence": 2, "changes": {"activity_phase": "responding"}}
    )
    viewer._fold_desktop_message(MessageUpdateEvent(message=message, delta="hello"))
    viewer._on_frontend_update(
        {"epoch": "owner", "sequence": 3, "changes": {"conversation_title": "after-fold"}}
    )
    viewer._flush_frontend_applies()
    state = store.state
    assert state.sequence == 3
    assert state.conversation_title == "after-fold"
    assert state.activity_phase == "responding"
    assert [item["type"] for item in state.live_events] == ["message_start", "message_update"]
    assert seen == [1, 2, 3]


# -- pending-bind / refresh buffering ----------------------------------------


def test_pending_frames_buffer_raw_and_replay_over_the_installed_snapshot(
    tmp_path: Path,
) -> None:
    viewer = _viewer(tmp_path)
    store = viewer._frontend_store
    assert store is not None
    seen: list[int] = []
    store.subscribe_updates(lambda update: seen.append(update.sequence))
    viewer._pending_frontend_updates = []
    frames = [
        {"epoch": "owner", "sequence": 1, "changes": {"conversation_title": "a"}},
        {"epoch": "owner", "sequence": 2, "changes": {"conversation_title": "b"}},
        {"epoch": "owner", "sequence": 3, "changes": {"conversation_title": "c"}},
    ]
    for frame in frames:
        viewer._on_frontend_update(frame)
    assert store.state.sequence == 0, "buffered frames must not apply while a sync is in flight"
    assert viewer._pending_frontend_updates == frames
    # The snapshot already carries sequence 1: only the suffix is replayed.
    snapshot = _state(3).model_copy(update={"sequence": 1, "conversation_title": "a"})
    viewer._install_frontend(snapshot)
    viewer._flush_frontend_applies()
    assert viewer._pending_frontend_updates is None
    assert store.state.sequence == 3
    assert store.state.conversation_title == "c"
    assert seen == [2, 3]


# -- degraded delta -> resync ------------------------------------------------


def test_degraded_delta_advances_sequence_and_triggers_resync(tmp_path: Path) -> None:
    viewer = _viewer(tmp_path)
    store = viewer._frontend_store
    assert store is not None
    resyncs: list[str] = []
    with (
        patch.object(
            viewer, "_resync_after_degraded_delta", side_effect=lambda: resyncs.append("r")
        ),
        patch.object(
            viewer, "_invalidate_display_history", side_effect=AssertionError("no invalidation")
        ),
    ):
        viewer._on_frontend_update(
            {
                "epoch": "owner",
                "sequence": 1,
                "degraded": True,
                "degraded_reason": "too big",
            }
        )
        viewer._flush_frontend_applies()
    assert store.state.sequence == 1
    assert resyncs == ["r"]


# -- failure / backlog contract ----------------------------------------------


@pytest.mark.asyncio
async def test_a_sequence_gap_closes_the_client_with_the_same_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    viewer = _viewer(tmp_path, surface="desktop")
    store = viewer._frontend_store
    assert store is not None
    client = _FakeClient(viewer)
    viewer._client = client  # type: ignore[assignment]
    monkeypatch.setattr(viewer, "_recover_runtime", _no_recovery)
    caplog.set_level(logging.INFO, logger="local_operator.session.attached")
    viewer._on_frontend_update(
        {"epoch": "owner", "sequence": 5, "changes": {"conversation_title": "gap"}}
    )
    viewer._flush_frontend_applies()
    assert client.closed == ["closed"]
    assert (
        "owner frame could not be applied: frontend update is not the next state sequence"
        in caplog.text
    )
    assert viewer._frontend_apply_disconnect_reason is None
    assert store.state.sequence == 0
    assert store.state.conversation_title != "gap"


@pytest.mark.asyncio
async def test_a_worker_validation_error_takes_the_same_disconnect_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    viewer = _viewer(tmp_path, surface="desktop")
    client = _FakeClient(viewer)
    viewer._client = client  # type: ignore[assignment]
    monkeypatch.setattr(viewer, "_recover_runtime", _no_recovery)
    caplog.set_level(logging.INFO, logger="local_operator.session.attached")
    # A non-degraded frame without ``changes`` fails FrontendUpdate validation.
    viewer._on_frontend_update({"epoch": "owner", "sequence": 1})
    viewer._flush_frontend_applies()
    assert client.closed == ["closed"]
    assert "owner frame could not be applied:" in caplog.text


def test_backlog_refusal_counts_queued_frames_not_the_one_in_flight() -> None:
    """One slow in-flight apply must not refuse the next frame on an empty queue."""
    pump = _FrontendApplyPump("refusal-test", on_ready=lambda: None, max_age_s=2.0)
    store = FrontendStateStore(_state())
    inflight = _FrontendApplyWork("fold", store, None)
    queued = _FrontendApplyWork("fold", store, None)
    pump._busy = True  # one frame is being applied right now
    inflight.enqueued_at = time.monotonic() - 60.0
    assert (
        pump._backlog_refusal(time.monotonic()) is None
    ), "an in-flight item is not a backlog, however long its wall apply runs"
    queued.enqueued_at = time.monotonic() - 5.0
    pump._queue.append(queued)
    refusal = pump._backlog_refusal(time.monotonic())
    assert refusal is not None and "oldest queued frame waited" in refusal


@pytest.mark.asyncio
async def test_backlog_bound_closes_the_client_instead_of_growing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    viewer = _viewer(tmp_path, surface="desktop")
    store = viewer._frontend_store
    assert store is not None
    client = _FakeClient(viewer)
    viewer._client = client  # type: ignore[assignment]
    monkeypatch.setattr(viewer, "_recover_runtime", _no_recovery)
    pump = _FrontendApplyPump(
        "test-applier", on_ready=viewer._run_frontend_completions, max_frames=2
    )
    viewer._frontend_apply_pump = pump
    entered = threading.Event()
    release = threading.Event()
    original = FrontendStateStore.apply_update_for_publish

    def slow_apply(self: FrontendStateStore, update: FrontendUpdate) -> Any:
        entered.set()
        assert release.wait(10), "the test never released the blocked worker"
        return original(self, update)

    monkeypatch.setattr(FrontendStateStore, "apply_update_for_publish", slow_apply)
    caplog.set_level(logging.INFO, logger="local_operator.session.attached")
    viewer._on_frontend_update(
        {"epoch": "owner", "sequence": 1, "changes": {"conversation_title": "one"}}
    )
    assert await asyncio.to_thread(entered.wait, 5), "the worker never picked up the frame"
    thread = pump._thread
    assert thread is not None
    viewer._on_frontend_update(
        {"epoch": "owner", "sequence": 2, "changes": {"conversation_title": "two"}}
    )
    viewer._on_frontend_update(
        {"epoch": "owner", "sequence": 3, "changes": {"conversation_title": "three"}}
    )
    assert client.closed == [], "two queued frames fit under the bound"
    viewer._on_frontend_update(
        {"epoch": "owner", "sequence": 4, "changes": {"conversation_title": "four"}}
    )
    assert client.closed == ["closed"]
    assert "frontend update backlog exceeded" in caplog.text
    release.set()
    await asyncio.to_thread(thread.join, 5)
    assert not thread.is_alive()


# -- the loop is not held by the apply ---------------------------------------


@pytest.mark.asyncio
async def test_on_frontend_update_does_not_run_the_reduce_on_the_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    viewer = _viewer(tmp_path)
    store = viewer._frontend_store
    assert store is not None
    entered = threading.Event()
    release = threading.Event()
    original = FrontendStateStore.apply_update_for_publish

    def slow_apply(self: FrontendStateStore, update: FrontendUpdate) -> Any:
        entered.set()
        assert release.wait(10), "the test never released the blocked worker"
        return original(self, update)

    monkeypatch.setattr(FrontendStateStore, "apply_update_for_publish", slow_apply)
    viewer._on_frontend_update(
        {"epoch": "owner", "sequence": 1, "changes": {"conversation_title": "off-loop"}}
    )
    assert await asyncio.to_thread(entered.wait, 5), "the worker never picked up the frame"
    # The worker is BLOCKED inside the reduce; the loop still runs its own work.
    ticks: list[str] = []
    asyncio.get_running_loop().call_soon(ticks.append, "tick")
    await asyncio.sleep(0)
    assert ticks == ["tick"]
    assert store.state.sequence == 0, "the reduce must not have run on the loop"
    release.set()
    for _ in range(500):
        if store.state.sequence == 1:
            break
        await asyncio.sleep(0.01)
    assert store.state.sequence == 1
    viewer._flush_frontend_applies()
    assert store.state.conversation_title == "off-loop"
