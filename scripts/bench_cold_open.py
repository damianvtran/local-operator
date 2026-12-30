#!/usr/bin/env python3
"""Deterministic isolated bench for the desktop COLD first-open stages.

WHY. After a serve move the first open of a conversation paid a cold
``locate_ms`` (226-506 ms live, ~0.6 ms actual work) and a cold
``history_read_ms`` (331-461 ms live) ON TOP OF the cold facade build, because
the locate flight was an off-loop hop that queued behind the fresh process's
boot contention and the open-frame history read started only AFTER the bridge
had acquired. This harness drives the REAL pool/session/snapshot path on an
isolated synthetic session (~725K-char page, no provider calls, no user data)
and reports the stage breakdown for two cases:

* ``contended-locate`` -- every open-metadata worker is busy for
  ``--block-ms`` (the post-move boot window). Before: ``locate_ms`` waits the
  whole block (the cold lookup is a thread-pool hop). After: a marker-present
  session answers synchronously in ~0.1 ms and never touches the lane.
* ``cold-open`` -- a cold open with the route's desktop first-paint shape. The
  after tree prefetches the history page beside the acquire (overlap) and the
  prewarm warms it for handoff sessions; before, history ran after the bridge
  existed.
* ``warm-history`` -- ``pool.warm_open_history`` (facade prewarm follow-up)
  then a cold open: the painted page is a cache hit.

USAGE (isolated HOME, source tree on PYTHONPATH -- A/B by pointing PYTHONPATH
at a base worktree; run one scenario per process for a cold interpreter):

    PYTHONPATH=<tree> python scripts/bench_cold_open.py --scenario cold-open
    PYTHONPATH=<base-tree> python scripts/bench_cold_open.py --scenario cold-open
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

SID = "c01d00000001"
SHAPE: dict[str, Any] = {
    "open_frame": True,
    "condensed": True,
    "display_mode": "by-turn",
    "journal_order": True,
    "supplements": True,
    "diff_bindings": True,
    "inline_ui": True,
}


def _ms(value: float | None) -> float | None:
    return None if value is None else round(value * 1000.0, 1)


async def _build(root: Path) -> None:
    import bench_history_worker as fixture
    from local_operator.session import index_read_model
    from local_operator.session import transcript_index as ti

    directory = fixture.build_session(root, SID, "725k", "cold")
    (directory / "desktop.json").write_text(
        json.dumps({"version": 1, "cwd": str(root)})
    )
    # Publish the transcript index the way a used store already has it on disk
    # after a serve move (lazy index caches are cleared below so the process
    # still starts cold).
    index = ti.refresh_index(root, SID)
    assert index is not None
    assert index_read_model.publish(root, SID, index)
    ti._reset_for_tests()
    index_read_model.reset_for_tests()


async def _open(pool: Any, timing: Any, *, prefetch: bool) -> dict[str, Any]:
    if prefetch and hasattr(pool, "prefetch_cold_open_history"):
        pool.prefetch_cold_open_history(SID, timing, **SHAPE)
    async with pool.session(
        SID, read=True, allow_draft=True, interactive_open=True, timing=timing
    ) as bridge:
        frame = await bridge.snapshot(open_timing=timing, **SHAPE)
    open_ms = (time.monotonic() - timing.route_at) * 1000.0
    return {
        "open_ms": round(open_ms, 1),
        "locate_ms": _ms(timing.locate_s),
        "facade_ms": _ms(timing.facade_s),
        "history_ms": _ms(timing.history_s),
        "history_read_ms": _ms(timing.history_read_s),
        "history_worker_ms": _ms(timing.history_worker_s),
        "entries": len(frame["payload"]["history"]["entries"]),
        "frame_chars": len(json.dumps(frame, separators=(",", ":"))),
        "load": round(os.getloadavg()[0], 1),
    }


async def scenario_contended(root: Path, block_ms: float) -> dict[str, Any]:
    from local_operator.server.utils.desktop_sessions import DesktopSessions, OpenFrameTiming
    from local_operator.server.utils.executors import ServerExecutors

    executors = ServerExecutors()
    pool = DesktopSessions(root, executors=executors)
    try:
        blockers = [
            executors.meta.submit(time.sleep, block_ms / 1000.0)
            for _ in range(executors.meta._max_workers)  # noqa: SLF001
        ]
        timing = OpenFrameTiming(time.monotonic())
        started = time.perf_counter()
        async with pool.session(
            SID, read=True, allow_draft=True, interactive_open=True, timing=timing
        ) as bridge:
            assert bridge.remote is not None
        wall_ms = (time.perf_counter() - started) * 1000.0
        for future in blockers:
            future.result()
        return {
            "locate_ms": _ms(timing.locate_s),
            "facade_ms": _ms(timing.facade_s),
            "session_enter_ms": round(wall_ms, 1),
            "meta_blocked_ms": block_ms,
        }
    finally:
        await pool.close()
        executors.shutdown()


async def scenario_cold_open(root: Path, *, prefetch: bool) -> dict[str, Any]:
    from local_operator.server.utils.desktop_sessions import DesktopSessions, OpenFrameTiming
    from local_operator.server.utils.executors import ServerExecutors

    executors = ServerExecutors()
    pool = DesktopSessions(root, executors=executors)
    try:
        timing = OpenFrameTiming(time.monotonic())
        return await _open(pool, timing, prefetch=prefetch)
    finally:
        await pool.close()
        executors.shutdown()


async def scenario_warm_history(root: Path) -> dict[str, Any]:
    from local_operator.server.utils.desktop_sessions import DesktopSessions, OpenFrameTiming
    from local_operator.server.utils.executors import ServerExecutors

    executors = ServerExecutors()
    pool = DesktopSessions(root, executors=executors)
    try:
        if not hasattr(pool, "warm_open_history"):
            return {"supported": False}
        pool.warm_open_history(SID)
        tasks = list(getattr(pool, "_history_warm_tasks", ()))
        if tasks:
            await asyncio.gather(*tasks)
        timing = OpenFrameTiming(time.monotonic())
        row = await _open(pool, timing, prefetch=False)
        row["supported"] = True
        return row
    finally:
        await pool.close()
        executors.shutdown()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--scenario",
        default="cold-open",
        choices=["contended-locate", "cold-open", "warm-history"],
    )
    ap.add_argument("--block-ms", type=float, default=450.0)
    ap.add_argument("--root", type=Path, help="reuse an isolated root (skips building)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    root = args.root or Path(tempfile.mkdtemp(prefix="lop-cold-open-bench-"))
    try:
        if not (root / "sessions" / SID / "transcript.jsonl").exists():
            asyncio.run(_build(root))
        if args.scenario == "contended-locate":
            row = asyncio.run(scenario_contended(root, args.block_ms))
        elif args.scenario == "cold-open":
            row = asyncio.run(scenario_cold_open(root, prefetch=True))
        else:
            row = asyncio.run(scenario_warm_history(root))
        print(json.dumps({"scenario": args.scenario, "root": str(root), **row}, indent=1))
    finally:
        if not args.keep and args.root is None:
            shutil.rmtree(root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
