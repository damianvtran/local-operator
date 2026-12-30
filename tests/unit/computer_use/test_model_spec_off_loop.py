"""The reflex lane and the vision adapter must resolve model metadata OFF the loop.

``TierTarget.to_model_spec()`` / ``System1VisualAdapter._vision_model_spec()``
reach ``resolve_model_info``, which is synchronous and fetches the provider
listing and the price catalogues when the registry cannot answer (measured
0.85 s warm-cache and 2.6 s cold on this host). Both used to run that inline in
async code that executes beside a live turn's admission: the Option+Space
turn's metadata log lines for the openai tier candidates landed between
``attention_started`` and the user row, 1.7 s apart, while the event loop was
blocked in that call. These tests pin the worker-thread hop so a regression is
a red test rather than a slower turn.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from local_operator.computer_use.dual_process import (
    FrontmostContextSnapshot,
    invoke_reflex_model,
)
from local_operator.computer_use.system1 import System1VisualAdapter
from local_operator.harness.types import (
    AbortSignal,
    ChatRequest,
    StreamEndEvent,
    StreamStartEvent,
    StreamTextDelta,
)
from local_operator.providers.model_tiers import TierTarget


def _snapshot() -> FrontmostContextSnapshot:
    return FrontmostContextSnapshot(
        captured_at_ms=0,
        focus_epoch=1,
        app_id="com.apple.Notes",
        app_name="Notes",
        window_title=None,
        secure_input=False,
        running_apps=(),
        active_worker_id=None,
        active_worker_goal=None,
        aida_name=None,
    )


async def _ticker(stop: asyncio.Event, gap: list[float]) -> None:
    """Record the largest gap between 10 ms sleeps: an event-loop stall meter."""
    last = time.perf_counter()
    while not stop.is_set():
        await asyncio.sleep(0.01)
        now = time.perf_counter()
        gap.append(now - last)
        last = now


@pytest.mark.asyncio()
async def test_invoke_reflex_model_resolves_spec_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A slow ``to_model_spec()`` (metadata fetch) must not freeze the loop."""
    requested: list[ChatRequest] = []

    async def _fake_stream(request: ChatRequest, signal: AbortSignal) -> Any:
        del signal
        requested.append(request)
        yield StreamStartEvent()
        yield StreamTextDelta(
            delta=(
                '{"intent_class":"instant_answer","action_kind":"hud_answer",'
                '"confidence":0.9,"needs_system2":false,"hud_step":"Quick",'
                '"hud_text":"42"}'
            )
        )
        yield StreamEndEvent(stop_reason="stop")

    # Built BEFORE the patch: the real ``to_model_spec`` resolves metadata and
    # that is what the slow stand-in replaces.
    spec = TierTarget("openai", "gpt-4o-mini", None).to_model_spec()

    def _slow_spec(self: TierTarget) -> Any:
        # 0.4 s of BLOCKING work, what a cold metadata fetch costs.
        time.sleep(0.4)
        return spec

    monkeypatch.setattr(TierTarget, "to_model_spec", _slow_spec)

    stop = asyncio.Event()
    gaps: list[float] = []
    meter = asyncio.create_task(_ticker(stop, gaps))
    await asyncio.sleep(0.03)  # let the meter tick once before the call starts
    try:
        decision = await invoke_reflex_model(
            _fake_stream,
            tier=TierTarget("openai", "gpt-4o-mini", None),
            utterance="what is 6*7?",
            snapshot=_snapshot(),
            abort=AbortSignal(),
        )
    finally:
        stop.set()
        await meter

    assert decision is not None and decision.hud_text == "42"
    assert len(requested) == 1
    # The spec was still built and attached to the request.
    assert requested[0].model.model_id == "gpt-4o-mini"
    # While the spec was being built (0.4 s) the loop kept ticking at ~10 ms:
    # an inline call shows up as a single >=0.35 s gap (or no tick at all).
    assert gaps, "the ticker never ran: the loop was blocked for the whole call"
    assert max(gaps) < 0.2, f"event loop stalled for {max(gaps):.2f}s during spec resolution"


@pytest.mark.asyncio()
async def test_vision_model_spec_async_resolves_off_loop_and_serialises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_vision_model_spec_async`` hops to a worker and never hands out None mid-flight."""
    adapter = System1VisualAdapter()
    spec = TierTarget("openai", "gpt-4o-mini", None).to_model_spec()
    cold_resolutions: list[int] = []

    def _slow_vision_spec(self: System1VisualAdapter) -> Any:
        # Mirrors the real method's "resolved marks on entry" contract: the
        # second concurrent caller sees the cached value only if the first
        # finished under the lock.
        if self._model_spec_resolved:
            return self._model_spec_cache
        self._model_spec_resolved = True
        cold_resolutions.append(1)
        time.sleep(0.4)
        self._model_spec_cache = spec
        return spec

    monkeypatch.setattr(System1VisualAdapter, "_vision_model_spec", _slow_vision_spec)

    stop = asyncio.Event()
    gaps: list[float] = []
    meter = asyncio.create_task(_ticker(stop, gaps))
    await asyncio.sleep(0.03)  # let the meter tick once before the call starts
    try:
        first, second, status = await asyncio.gather(
            adapter._vision_model_spec_async(),
            adapter._vision_model_spec_async(),
            adapter.route_status(),
        )
    finally:
        stop.set()
        await meter

    assert status["system1_available"] is True
    assert first is not None and second is not None
    assert first.model_id == "gpt-4o-mini" and second.model_id == "gpt-4o-mini"
    assert len(cold_resolutions) == 1, "serialised: one cold resolution, not two"
    assert gaps, "the ticker never ran: the loop was blocked for the whole call"
    assert max(gaps) < 0.2, f"event loop stalled for {max(gaps):.2f}s during spec resolution"
