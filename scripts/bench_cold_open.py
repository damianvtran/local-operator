#!/usr/bin/env python3
"""Deterministic isolated bench for the desktop cold first-open stages.

WHY. After a serve move the first open of a conversation paid a cold
``locate_ms`` stage (226-506 ms live, ~0.6 ms of marker/stat work) and a cold
``history_read_ms`` (331-461 ms live). This harness builds one synthetic
725K-char session in an isolated root (no provider calls, no user data) and
measures the same ``OpenFrameTiming`` stages the live ``[open-slow]`` log
reports:

* ``cold-open``: one process opens with no prewarm. Reference for the
  synchronous locate fast path (idle: both trees' locate work is sub-ms).
* ``handoff-open``: the serve-move handoff path schedules the facade prewarm
  (``schedule_facade_prewarm``) and only then opens. The fixed tree also warms
  the session's first-paint page from that same prewarm, so the click's history
  stage is a cache hit instead of a journal read.
* ``gil-load-open``: one CPU-bound JSON-parse thread runs during the open,
  emulating the GIL pressure a fresh process's boot prewarms put on the loop.
  It reports honest stage numbers only: locate's scheduling delay drops, while
  total open remains dominated by the GIL-bound facade build and history read.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
import tempfile
import threading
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
    (directory / "desktop.json").write_text(json.dumps({"version": 1, "cwd": str(root)}))
    # Publish the transcript index the way a used store already has it on disk
    # after a serve move (lazy index caches are cleared below so the process
    # still starts cold).
    index = ti.refresh_index(root, SID)
    assert index is not None
    assert index_read_model.publish(root, SID, index)
    ti._reset_for_tests()
    index_read_model.reset_for_tests()


async def _open(pool: Any, timing: Any) -> dict[str, Any]:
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


async def scenario_cold_open(root: Path) -> dict[str, Any]:
    from local_operator.server.utils.desktop_sessions import (
        DesktopSessions,
        OpenFrameTiming,
    )
    from local_operator.server.utils.executors import ServerExecutors

    executors = ServerExecutors()
    pool = DesktopSessions(root, executors=executors)
    try:
        timing = OpenFrameTiming(time.monotonic())
        return await _open(pool, timing)
    finally:
        await pool.close()
        executors.shutdown()


async def scenario_handoff_open(root: Path) -> dict[str, Any]:
    from local_operator.server.utils.desktop_sessions import (
        DesktopSessions,
        OpenFrameTiming,
    )
    from local_operator.server.utils.executors import ServerExecutors

    executors = ServerExecutors()
    pool = DesktopSessions(root, executors=executors)
    try:
        pool.schedule_facade_prewarm([SID], delay_s=0.0, focus=True, reason="bench")
        for _ in range(300):
            if getattr(pool, "_prewarm_task", None) is not None:
                break
            await asyncio.sleep(0.01)
        prewarm_task = getattr(pool, "_prewarm_task", None)
        if prewarm_task is not None:
            await prewarm_task
        warm_tasks = list(getattr(pool, "_history_warm_tasks", ()))
        if warm_tasks:
            await asyncio.gather(*warm_tasks, return_exceptions=True)
        await asyncio.sleep(0)
        timing = OpenFrameTiming(time.monotonic())
        row = await _open(pool, timing)
        row["warmed"] = bool(getattr(pool, "warm_open_history", None))
        return row
    finally:
        await pool.close()
        executors.shutdown()


async def scenario_gil_load(root: Path, gil_threads: int) -> dict[str, Any]:
    from local_operator.server.utils.desktop_sessions import (
        DesktopSessions,
        OpenFrameTiming,
    )
    from local_operator.server.utils.executors import ServerExecutors

    blob = json.dumps({"rows": [{"id": "x" * 64, "payload": "y" * 200}] * 3000})
    stop = threading.Event()

    def hog() -> None:
        while not stop.is_set():
            json.loads(blob)

    threads = [threading.Thread(target=hog, daemon=True) for _ in range(gil_threads)]
    for thread in threads:
        thread.start()
    await asyncio.sleep(0.05)
    executors = ServerExecutors()
    pool = DesktopSessions(root, executors=executors)
    try:
        timing = OpenFrameTiming(time.monotonic())
        row = await _open(pool, timing)
        row["gil_threads"] = gil_threads
        return row
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=2)
        await pool.close()
        executors.shutdown()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--scenario",
        default="cold-open",
        choices=["cold-open", "handoff-open", "gil-load-open"],
    )
    ap.add_argument("--root", type=Path, help="reuse an isolated root (skips building)")
    ap.add_argument("--gil-threads", type=int, default=1)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    root = args.root or Path(tempfile.mkdtemp(prefix="lop-cold-open-bench-"))
    try:
        if not (root / "sessions" / SID / "transcript.jsonl").exists():
            asyncio.run(_build(root))
        if args.scenario == "cold-open":
            row = asyncio.run(scenario_cold_open(root))
        elif args.scenario == "handoff-open":
            row = asyncio.run(scenario_handoff_open(root))
        else:
            row = asyncio.run(scenario_gil_load(root, args.gil_threads))
        print(json.dumps({"scenario": args.scenario, "root": str(root), **row}, indent=1))
    finally:
        if not args.keep and args.root is None:
            shutil.rmtree(root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
