#!/usr/bin/env python3
"""Deterministic local benchmark for the desktop open's ATTENTION stage.

WHY. The first-paint ``/events`` open of a conversation runs
``DesktopSessionBridge.snapshot`` whose parallel gather includes the attention
read (``_shared_attention_refresh`` -> ``AttentionStore.state``). Live
``desktop-interactions.log`` rows attribute a fixed ~50 ms stage to it:
``attention_ms`` p50 51.5 at the ``ATTENTION_SNAPSHOT_WAIT_S`` cap, with the
frame served stale and an ``attention`` frame published later. This harness
drives the REAL snapshot with the REAL attention path -- coordinator push,
bridge poll task, the bounded wait -- on a ~500K-char session, and reports:

* ``attention_ms`` (the snapshot's own stage measurement) and ``open_ms``
  (snapshot build + SSE encode = the first frame the client paints);
* ``stale`` -- whether the frame went out with ``attention_served_stale``;
* ``confirmed`` -- whether the first frame carries the store's attention value
  (its ``completion_token``), i.e. the confirmation landed IN the first frame;
* ``attention_frames`` -- how many ``attention`` frames the bridge published
  for that open (a late confirming frame is the extra round trip the cap costs).

The journal/state shape is the shared ``bench_history_worker`` fixture (a
heavy, cold condensed page read in the same gather, so the attention read
competes with it exactly as in production) padded to the logged snapshot size.

USAGE (isolated run, source tree on PYTHONPATH -- A/B by pointing PYTHONPATH
at a base worktree for the "before" numbers, same harness and fixture):

    PYTHONPATH=<worktree> python scripts/bench_attention_open.py --runs 5
    PYTHONPATH=<base-tree> python scripts/bench_attention_open.py --runs 5 \
        --json before.json

``--load N`` adds N other conversations opening concurrently in the same
process (each appending a row to its journal so its own condensed page read is
a real cold read), which is the contention that makes the attention read miss
its bounded wait. Host load is reported with every row.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_history_worker as history_bench  # noqa: E402

#: The logged snapshot size the harness matches (~480-500K chars rows).
SNAPSHOT_CHARS = 500_000

#: The shared history fixture's journal shape (cold condensed page read).
JOURNAL_PROFILE = "725k"


class _BenchBridge:
    """A real bridge on the isolated root, wired like the pool wires one.

    The attention path is NOT stubbed: the bridge gets the server executors and
    an ``AttentionCoordinator`` over the fixture's ``attention.db``, and its
    poll task runs the same coordinated loop a desktop bridge runs. Only the
    non-attention reads (wire build, cold asks, stored title) are replaced so
    one stage can be priced by itself -- the real history read still runs.
    """

    def __init__(self, root: Path, sid: str, padding: int = 0) -> None:
        from local_operator.asks import store as asks_store
        from local_operator.server.utils import desktop_sessions as module
        from local_operator.server.utils.attention_coordinator import (
            AttentionCoordinator,
        )
        from local_operator.server.utils.executors import ServerExecutors
        from local_operator.session.attached import AttachedSession
        from local_operator.session.attention import AttentionStore
        from local_operator.session.frontend_state import FrontendSessionState

        self.root, self.sid, self.module = root, sid, module
        self.executors = ServerExecutors()
        self.store = AttentionStore(root / "attention.db")
        self.coordinator = AttentionCoordinator(self.store, executors=self.executors)
        self.bridge = module.DesktopSessionBridge(
            root,
            sid,
            str(root),
            executors=self.executors,
            attention_coordinator=self.coordinator,
        )
        remote = AttachedSession(
            config_dir=root,
            session_id=sid,
            takeover_factory=module._no_takeover,
            surface="desktop",
        )
        remote._install_frontend(
            FrontendSessionState(session_id=sid, epoch="e-bench", cwd=str(root))
        )
        self.bridge.remote = remote
        marker = root / "sessions" / sid / ".session.pid"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(str(os.getpid()))
        (root / asks_store.SESSIONS_DIRNAME / sid).mkdir(parents=True, exist_ok=True)

        async def _noop(*_a: Any, **_k: Any) -> Any:
            return None

        state: dict[str, Any] = {"snapshot": {"padding": "x" * padding}, "conversation_title": "B"}

        async def _wire_stub(capture: Any, *, timing: Any = None) -> dict[str, Any]:
            # Carry the captured attention into the stub's state the way
            # ``_wire_state_of`` carries ``capture.attention`` into the real one.
            return {**state, "attention": capture.attention}

        setattr(self.bridge, "_is_tail_live", lambda: True)
        setattr(self.bridge, "_cold_ask_rows", _noop)
        setattr(self.bridge, "_stored_title_fallback", _noop)
        setattr(self.bridge, "_wire_state_off_loop", _wire_stub)
        setattr(self.bridge, "_schedule_order_correction", lambda *_a, **_k: False)
        setattr(type(self.bridge), "dwelling", property(lambda self: True))
        self._state = state

    async def start_attention(self) -> None:
        """Start the bridge's poll task and wait for its coordinator baseline."""
        self.bridge.attention_task = asyncio.create_task(self.bridge._poll_attention())
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if self.bridge.attention and self.bridge.attention_poll_key is not None:
                return
            await asyncio.sleep(0.01)
        raise SystemExit("attention baseline never landed")

    def set_padding(self, padding: int) -> None:
        self._state["snapshot"] = {"padding": "x" * padding}

    async def snapshot_open(self) -> tuple[dict[str, Any], Any, float, float]:
        from local_operator.server.routes.desktop_sessions import _sse_data

        timing = self.module.OpenFrameTiming(time.monotonic())
        started = time.perf_counter()
        frame = await self.bridge.snapshot(
            open_frame=True,
            condensed=True,
            display_mode="by-turn",
            journal_order=True,
            supplements=True,
            diff_bindings=True,
            inline_ui=True,
            open_timing=timing,
        )
        snap_wall = (time.perf_counter() - started) * 1000.0
        enc_started = time.perf_counter()
        _sse_data(frame)
        encode_ms = (time.perf_counter() - enc_started) * 1000.0
        return frame, timing, snap_wall, encode_ms

    async def close(self) -> None:
        task = self.bridge.attention_task
        self.bridge.attention_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        await self.bridge.release()
        await self.coordinator.close()
        self.executors.shutdown(wait=False)


def _seed_attention(root: Path, sid: str) -> str:
    """An attention store with the bench conversation's completion + noise rows."""
    from local_operator.session.attention import AttentionStore

    store = AttentionStore(root / "attention.db")
    for i in range(100):
        store.publish(f"session/{i:012x}", str(uuid.uuid4()), f"anchor-{i}", "complete")
    token = str(uuid.uuid4())
    store.publish(f"session/{sid}", token, "anchor-open", "complete")
    return token


async def _calibrate_padding(root: Path, sid: str) -> int:
    """Padding for the wire-state stub so the frame is the logged snapshot size."""
    from local_operator.session import index_read_model
    from local_operator.session import transcript_index as ti
    from local_operator.session.condensed_page_cache import reset_condensed_page_cache

    harness = _BenchBridge(root, sid, padding=0)
    try:
        await harness.start_attention()
        reset_condensed_page_cache()
        ti._reset_for_tests()
        index_read_model.reset_for_tests()
        frame, _timing, _wall, _enc = await harness.snapshot_open()
        base_len = len(json.dumps(frame, separators=(",", ":"))) + len("data: \n\n")
        return max(0, SNAPSHOT_CHARS - base_len)
    finally:
        await harness.close()


async def _load_loop(root: Path, sid: str, padding: int, stop: asyncio.Event) -> None:
    """Another conversation being appended to and opened in the same process.

    Models the desktop's concurrent load on the serving loop and its executor
    pools (what the attention read competes with under load): each iteration
    appends a row to the load conversation's journal -- so its next condensed
    page read is a real cold read whose JSON decode holds the GIL -- and
    builds + encodes a snapshot of the same size as the measured one. It
    touches no process-wide cache, so the measured open's own caches stand.
    """
    from local_operator.session.transcript import TRANSCRIPT_FILENAME

    harness = _BenchBridge(root, sid, padding=padding)
    try:
        await harness.start_attention()
        journal = root / "sessions" / sid / TRANSCRIPT_FILENAME
        seq = 0
        while not stop.is_set():
            seq += 1
            with journal.open("ab") as handle:
                handle.write(
                    history_bench._line(
                        f"load-{seq:06d}",
                        time.time(),
                        "message",
                        history_bench._text_row("assistant", f"load row {seq}"),
                    )
                )
            await harness.snapshot_open()
            await asyncio.sleep(0)
    finally:
        await harness.close()


async def _settle_refresh(bridge: Any) -> None:
    """Wait for the bridge's in-flight shielded attention refresh, if any."""
    task = bridge.attention_refresh
    if task is not None and not task.done():
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
        except (TimeoutError, Exception):
            pass


async def measure_case(runs: int, *, warm: bool, load: int = 0) -> dict[str, Any]:
    attention_ms: list[float] = []
    open_ms: list[float] = []
    chars: list[int] = []
    stale: list[bool] = []
    confirmed: list[bool] = []
    frames: list[int] = []
    with tempfile.TemporaryDirectory(prefix="lop-attn-bench-") as tmp:
        root = Path(tmp)
        sid = uuid.uuid4().hex[:12]
        history_bench.build_session(root, sid, JOURNAL_PROFILE, "cold")
        token = _seed_attention(root, sid)
        padding = await _calibrate_padding(root, sid)
        stop = asyncio.Event()
        loaders: list[asyncio.Task[None]] = []
        for _ in range(load):
            load_sid = uuid.uuid4().hex[:12]
            history_bench.build_session(root, load_sid, JOURNAL_PROFILE, "cold")
            _seed_attention(root, load_sid)
            loaders.append(asyncio.create_task(_load_loop(root, load_sid, padding, stop)))
        try:
            await _measure_runs(
                root,
                sid,
                token,
                padding,
                runs,
                warm=warm,
                attention_ms=attention_ms,
                open_ms=open_ms,
                chars=chars,
                stale=stale,
                confirmed=confirmed,
                frames=frames,
            )
        finally:
            stop.set()
            for task in loaders:
                task.cancel()
            for task in loaders:
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass

    def med(vals: list[float]) -> float:
        return round(statistics.median(vals), 1) if vals else -1.0

    return {
        "runs": runs,
        "warm": warm,
        "load": load,
        "host_load": round(os.getloadavg()[0], 1),
        "attention_ms": med(attention_ms),
        "attention_ms_all": [round(v, 1) for v in attention_ms],
        "open_ms": med(open_ms),
        "open_ms_all": [round(v, 1) for v in open_ms],
        "snapshot_chars": chars[0] if chars else 0,
        "stale": sum(1 for value in stale if value),
        "confirmed_in_first_frame": sum(1 for value in confirmed if value),
        "attention_frames": sum(frames),
    }


async def _measure_runs(
    root: Path,
    sid: str,
    token: str,
    padding: int,
    runs: int,
    *,
    warm: bool,
    attention_ms: list[float],
    open_ms: list[float],
    chars: list[int],
    stale: list[bool],
    confirmed: list[bool],
    frames: list[int],
) -> None:
    from local_operator.session import index_read_model
    from local_operator.session import transcript_index as ti
    from local_operator.session.condensed_page_cache import reset_condensed_page_cache

    for _ in range(runs):
        reset_condensed_page_cache()
        ti._reset_for_tests()
        index_read_model.reset_for_tests()
        harness = _BenchBridge(root, sid, padding=padding)
        try:
            await harness.start_attention()
            if warm:
                # First open warms the page cache (a re-open), and any late
                # refresh it left in flight is settled before the measure.
                await harness.snapshot_open()
                await _settle_refresh(harness.bridge)
            seq_before = harness.bridge.sequence
            frame, timing, snap_wall, encode_ms = await harness.snapshot_open()
            stale_now = harness.bridge.attention_served_stale
            attention = frame.get("payload", {}).get("frontend", {}).get("attention", {}) or {}
            # Let a late confirming refresh land so its frame is counted.
            await _settle_refresh(harness.bridge)
            await asyncio.sleep(0)
            published = sum(
                1
                for entry, _size in harness.bridge.replay
                if entry.get("type") == "attention" and entry.get("seq", 0) > seq_before
            )
        finally:
            await harness.close()
        attention_ms.append((timing.attention_s or 0.0) * 1000.0)
        open_ms.append(snap_wall + encode_ms)
        chars.append(len(json.dumps(frame, separators=(",", ":"))) + len("data: \n\n"))
        stale.append(bool(stale_now))
        confirmed.append(attention.get("completion_token") == token)
        frames.append(published)


async def main_async(args: argparse.Namespace) -> list[dict[str, Any]]:
    from local_operator.session import transcript_index as ti

    # Bench isolation: never spawn background index/order writers.
    ti.arm_refresh = lambda *_a, **_k: None  # type: ignore[assignment]

    rows: list[dict[str, Any]] = []
    for warm in (False, True):
        row = await measure_case(args.runs, warm=warm, load=args.load)
        rows.append(row)
        print(
            f"{'warm' if warm else 'cold'} runs={row['runs']} load={row['load']} "
            f"host_load={row['host_load']} "
            f"attention_ms={row['attention_ms']} (all {row['attention_ms_all']}) "
            f"open_ms={row['open_ms']} stale={row['stale']}/{row['runs']} "
            f"confirmed_in_first_frame={row['confirmed_in_first_frame']}/{row['runs']} "
            f"attention_frames={row['attention_frames']} chars={row['snapshot_chars']}",
            flush=True,
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "bench").splitlines()[0])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument(
        "--load",
        type=int,
        default=0,
        help="concurrent other conversations opening in-process (host+GIL load)",
    )
    parser.add_argument("--json", default="")
    args = parser.parse_args()
    rows = asyncio.run(main_async(args))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2))
    print("\nJSON:", json.dumps(rows))


if __name__ == "__main__":
    main()
