#!/usr/bin/env python3
"""Isolated bench: queue wait for N concurrent IDENTICAL condensed open reads.

WHY. The desktop conversation open stalled up to 30 s on 2026-12-30 while the
host was CPU-starved: one 754K-char session's open logged ``open_ms`` 32138
with ``offload_queue_ms`` 30372.7 before its 525 ms history worker read --
31 HTTP 499 (client-aborted) switches against 38 answered ones in 20 minutes,
each retry queueing another identical page read on the bounded open lane.

This harness builds one synthetic 725K-char session in an isolated temp root
(no provider calls, no user data), publishes its transcript index, then opens
the SAME condensed page from ``--opens`` concurrent callers through the real
``DesktopSessionBridge.history`` path on a snapshot lane of ``--workers``
workers:

* ``before`` -- plain ``offload`` per caller (the pre-coalescing path; a
  pass-through shim replaces ``open_io.offload_coalesced``).
* ``after``  -- single-flight coalescing (``open_io.offload_coalesced``).

It reports how many real worker reads ran, the per-open ``OpenFrameTiming``
stage numbers (``offload_queue_ms``, ``history_worker_ms``, ``history_s``) and
the wall time until every caller had its page.

USAGE (source tree on PYTHONPATH, isolated root auto-removed):

    PYTHONPATH=. python scripts/bench_open_coalesce.py
    PYTHONPATH=. python scripts/bench_open_coalesce.py --opens 8 --workers 2 --json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

SID = "c01d0000c0a1"
READ_KWARGS: dict[str, Any] = {
    "limit": None,
    "entry_times": False,
    "open_frame": True,
    "condensed": True,
    "display_mode": "by-turn",
    "hide_cross_session": False,
    "snapshot_budget": True,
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
    index = ti.refresh_index(root, SID)
    assert index is not None
    assert index_read_model.publish(root, SID, index)
    ti._reset_for_tests()
    index_read_model.reset_for_tests()


async def _run(root: Path, *, opens: int, workers: int, mode: str) -> dict[str, Any]:
    from local_operator.server.utils import desktop_sessions as module
    from local_operator.server.utils.desktop_sessions import (
        DesktopSessionBridge,
        OpenFrameTiming,
    )
    from local_operator.server.utils.executors import ServerExecutors
    from local_operator.session import (
        condensed_page_cache,
        index_read_model,
        open_io,
    )
    from local_operator.session import transcript_index as ti

    # Bench isolation: never spawn background index/order writers.
    ti.arm_refresh = lambda *_a, **_k: None  # type: ignore[assignment]
    saved_coalesced = open_io.offload_coalesced
    if mode == "before":

        async def _uncoalesced(key: Any, fn: Any, /, *args: Any, **kwargs: Any) -> Any:
            return await open_io.offload(fn, *args, **kwargs)

        open_io.offload_coalesced = _uncoalesced  # type: ignore[assignment]

    condensed_page_cache.reset_condensed_page_cache()
    ti._reset_for_tests()
    index_read_model.reset_for_tests()

    reads: list[int] = []
    real = module.read_condensed_page

    def counting(*args: Any, **kwargs: Any) -> Any:
        reads.append(1)
        return real(*args, **kwargs)

    module.read_condensed_page = counting
    executors = ServerExecutors(snapshot_workers=workers)
    bridge = DesktopSessionBridge(root, SID, str(root), executors=executors)
    timings = [OpenFrameTiming(time.monotonic()) for _ in range(opens)]

    async def one(timing: OpenFrameTiming) -> tuple[float, dict[str, Any]]:
        entered_at = time.monotonic()
        page = await bridge.history(**READ_KWARGS, open_timing=timing)
        return (time.monotonic() - entered_at) * 1000.0, page

    try:
        started = time.monotonic()
        opened = await asyncio.gather(*(one(timing) for timing in timings))
        wall_ms = (time.monotonic() - started) * 1000.0
    finally:
        module.read_condensed_page = real
        open_io.offload_coalesced = saved_coalesced
        executors.shutdown()

    queue = [timing.offload_queue_s for timing in timings if timing.offload_queue_s is not None]
    worker = [timing.history_worker_s for timing in timings if timing.history_worker_s is not None]
    opened_ms = [elapsed for elapsed, _page in opened]
    pages = [page for _elapsed, page in opened]
    states = sorted({page.get("condensed_state", "?") for page in pages})
    entry_counts = sorted({len(page.get("entries", [])) for page in pages})
    return {
        "mode": mode,
        "opens": opens,
        "workers": workers,
        "worker_reads": len(reads),
        "condensed_states": states,
        "entry_counts": entry_counts,
        "wall_ms": round(wall_ms, 1),
        "open_ms_median": round(statistics.median(opened_ms), 1) if opened_ms else None,
        "open_ms_max": round(max(opened_ms), 1) if opened_ms else None,
        "offload_queue_ms_median": _ms(statistics.median(queue)) if queue else None,
        "offload_queue_ms_max": _ms(max(queue)) if queue else None,
        "history_worker_ms_median": _ms(statistics.median(worker)) if worker else None,
        "history_worker_ms_max": _ms(max(worker)) if worker else None,
        "load": round(os.getloadavg()[0], 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="both", choices=["before", "after", "both"])
    ap.add_argument("--opens", type=int, default=6)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--root", type=Path, help="reuse an isolated root (skips building)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    root = args.root or Path(tempfile.mkdtemp(prefix="lop-open-coalesce-bench-"))
    try:
        if not (root / "sessions" / SID / "transcript.jsonl").exists():
            asyncio.run(_build(root))
        modes = ["before", "after"] if args.mode == "both" else [args.mode]
        rows = [
            asyncio.run(_run(root, opens=args.opens, workers=args.workers, mode=mode))
            for mode in modes
        ]
        if args.json:
            print(json.dumps({"root": str(root), "results": rows}, indent=1))
        else:
            for row in rows:
                print(json.dumps(row))
    finally:
        if not args.keep and args.root is None:
            shutil.rmtree(root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
