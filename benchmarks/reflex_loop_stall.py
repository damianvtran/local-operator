"""Event-loop stall meter for the reflex lane's model-metadata resolution.

Run:  PYTHONPATH=<worktree> python benchmarks/reflex_loop_stall.py

``invoke_reflex_model`` builds its ``ChatRequest`` from
``TierTarget.to_model_spec()``, which calls ``resolve_model_info`` — a
SYNCHRONOUS resolver that can fetch the provider listing and the price
catalogues (measured 0.85 s warm-cache, 2.6 s cold on the operator's host). The
reflex lane is a task running BESIDE a live turn's admission, so doing that on
the event loop froze every other task for the whole fetch: the Option+Space
turn of 2026-12-27 03:08Z spent 1.7 s between ``attention_started`` and its
user row with the openai tier candidates' metadata log lines interleaved.

This script replaces the metadata fetch with a fixed 1.0 s blocking sleep (the
shape of the call, without a network dependency) and reports the largest gap
between 10 ms loop ticks while ``invoke_reflex_model`` runs:

  * before the fix: one gap ~= the whole sleep (the loop is blocked);
  * after the fix:  gaps stay ~10-20 ms (the fetch moved to a worker thread).

Deterministic and network-free, so the before/after numbers are comparable.
"""

from __future__ import annotations

import asyncio
import sys
import time
from typing import Any

from local_operator.computer_use.dual_process import (
    FrontmostContextSnapshot,
    invoke_reflex_model,
)
from local_operator.harness.types import (
    AbortSignal,
    ChatRequest,
    StreamEndEvent,
    StreamStartEvent,
    StreamTextDelta,
)
from local_operator.providers.model_tiers import TierTarget

RESOLVE_SECONDS = 1.0


async def _fake_stream(request: ChatRequest, signal: AbortSignal) -> Any:
    del request, signal
    yield StreamStartEvent()
    yield StreamTextDelta(
        delta=(
            '{"intent_class":"instant_answer","action_kind":"hud_answer",'
            '"confidence":0.9,"needs_system2":false,"hud_step":"Quick","hud_text":"42"}'
        )
    )
    yield StreamEndEvent(stop_reason="stop")


async def _run() -> tuple[float, float, int]:
    spec = TierTarget("openai", "gpt-4o-mini", None).to_model_spec()

    def _slow_spec(self: TierTarget) -> Any:
        time.sleep(RESOLVE_SECONDS)
        return spec

    original = TierTarget.to_model_spec
    TierTarget.to_model_spec = _slow_spec  # type: ignore[method-assign]
    snapshot = FrontmostContextSnapshot(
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
    gaps: list[float] = []
    stop = asyncio.Event()

    async def _ticker() -> None:
        last = time.perf_counter()
        while not stop.is_set():
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    meter = asyncio.create_task(_ticker())
    # Let the meter take its first tick BEFORE the call starts: without this
    # yield the ticker itself is the task the inline call starves, and its
    # first measurement would only begin after the stall ended.
    await asyncio.sleep(0.05)
    try:
        started = time.perf_counter()
        await invoke_reflex_model(
            _fake_stream,
            tier=TierTarget("openai", "gpt-4o-mini", None),
            utterance="Go to Slack",
            snapshot=snapshot,
            abort=AbortSignal(),
        )
        elapsed = time.perf_counter() - started
        await asyncio.sleep(0.05)
    finally:
        stop.set()
        await meter
        TierTarget.to_model_spec = original  # type: ignore[method-assign]
    return elapsed, max(gaps), len(gaps)


def main() -> int:
    elapsed, worst, ticks = asyncio.run(_run())
    print(f"invoke_reflex_model elapsed        : {elapsed:.3f} s")
    print(f"largest event-loop gap             : {worst:.3f} s")
    print(f"loop ticks observed in the window  : {ticks}")
    print(f"(stub metadata resolution sleep    : {RESOLVE_SECONDS:.3f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
