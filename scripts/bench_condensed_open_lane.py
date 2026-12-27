"""Bounded repro: event-loop lag while several condensed transcript reads run.

WHY. ``local_operator.session.open_io.offload`` used to hand a read whose caller
bound no worker to ``asyncio.to_thread`` -- the loop's default executor, up to
32 threads shared with every other ``to_thread`` in the process. A condensed
page read is a full ``json.loads`` of the journal, and ``json``'s C scanner
holds the GIL for the whole document, so N concurrent opens queued the event
loop behind all N parses (the serve-stall dumps sampled 7-13 ``asyncio_N``
threads inside ``condensed_reader`` -> ``transcript.from_json``). ``offload``
now falls back to its own two-worker ``lop-io-open`` lane; the browser routes
(``/history``, ``/history/span``, ``/history/row``) lend the server's snapshot
lane instead.

WHAT IT DOES. Writes synthetic journals with big tool payloads, publishes each
one's read-model companion index (so the read takes the indexed pread path the
dumps show), then runs N concurrent ``open_io.offload(read_condensed_page, ...)``
calls with no worker bound while a heartbeat task measures event-loop lag and a
sampler thread records which threads sit inside the transcript parser.

USAGE (isolated HOME, worktree on PYTHONPATH):

    python scripts/bench_condensed_open_lane.py --fixture /tmp/open-lane-bench
    git stash && python scripts/bench_condensed_open_lane.py --fixture /tmp/open-lane-bench
    git stash pop

Measured 2026-12-27 on an 8-session / 44 MB-journal fixture (fanout 3, 24
reads): base code ran 8-18 ``asyncio_N`` parse threads with a 565-655 ms worst
loop lag; with the bounded lane only ``lop-io-open_0/1`` parsed and the worst
lag was 44-240 ms.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any


def build_fixture(root: Path, sessions: int, turns: int, pad: int) -> None:
    from local_operator.session import index_read_model
    from local_operator.session import transcript_index as ti
    from local_operator.session.transcript import TRANSCRIPT_FILENAME, TranscriptEntry

    def line(eid: str, ts: float, etype: str, payload: dict[str, Any]) -> bytes:
        return (
            TranscriptEntry(id=eid, ts=ts, type=etype, payload=payload).to_json().encode() + b"\n"
        )

    for s in range(sessions):
        sid = f"bench-{s:02d}"
        sdir = root / "sessions" / sid
        sdir.mkdir(parents=True, exist_ok=True)
        journal = sdir / TRANSCRIPT_FILENAME
        if journal.exists() and journal.stat().st_size > 1_000_000:
            continue
        out: list[bytes] = []
        for i in range(turns):
            t = 1_700_000_000.0 + i * 100.0
            out.append(
                line(
                    f"u-{i}",
                    t,
                    "message",
                    {"role": "user", "content": [{"type": "text", "text": f"Task {i}"}]},
                )
            )
            for k in range(3):
                cid = f"call-{i}-{k}"
                out.append(
                    line(
                        f"acall-{i}-{k}",
                        t + 1.0 + k * 2.0,
                        "message",
                        {
                            "role": "assistant",
                            "content": [],
                            "tool_calls": [
                                {"id": cid, "name": "bash", "arguments": {"cmd": f"echo {k}"}}
                            ],
                        },
                    )
                )
                blob = (f"output {i}-{k} " * (pad // 12))[:pad]
                out.append(
                    line(
                        f"tres-{i}-{k}",
                        t + 2.0 + k * 2.0,
                        "message",
                        {
                            "role": "tool",
                            "tool_call_id": cid,
                            "tool_name": "bash",
                            "content": [{"type": "text", "text": blob}],
                            "is_error": False,
                        },
                    )
                )
            out.append(
                line(
                    f"ans-{i}",
                    t + 60.0,
                    "message",
                    {"role": "assistant", "content": [{"type": "text", "text": f"Final {i}"}]},
                )
            )
        journal.write_bytes(b"".join(out))
        idx = ti.refresh_index(root, sid)
        assert idx is not None, sid
        assert index_read_model.publish(root, sid, idx), sid
        print(f"built {sid}: {journal.stat().st_size / 1e6:.1f} MB", file=sys.stderr, flush=True)
    ti._reset_for_tests()
    index_read_model.reset_for_tests()


def measure(root: Path, sessions: int, limit_turns: int, fanout: int) -> dict[str, Any]:
    from local_operator.session import condensed_reader, index_read_model, open_io
    from local_operator.session import transcript_index as ti

    # Drop the resident index so every read takes the indexed pread path.
    ti._reset_for_tests()
    index_read_model.reset_for_tests()

    sids = [f"bench-{s:02d}" for s in range(sessions)] * max(1, fanout)
    parse_threads: set[str] = set()
    stop = threading.Event()

    def sampler() -> None:
        while not stop.is_set():
            frames = sys._current_frames()
            for th in threading.enumerate():
                ident = th.ident
                if ident is None or not (
                    th.name.startswith("asyncio_") or th.name.startswith("lop-io")
                ):
                    continue
                frame = frames.get(ident)
                while frame is not None:
                    name = frame.f_code.co_filename
                    if "condensed_reader" in name or name.endswith("session/transcript.py"):
                        parse_threads.add(th.name)
                        break
                    frame = frame.f_back
            time.sleep(0.005)

    async def main() -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        lags: list[float] = []
        done = asyncio.Event()

        async def heartbeat() -> None:
            while not done.is_set():
                t0 = loop.time()
                await asyncio.sleep(0.01)
                lags.append(loop.time() - t0 - 0.01)

        beat = asyncio.create_task(heartbeat())
        await asyncio.sleep(0.05)
        lags.clear()
        started = time.monotonic()
        results = await asyncio.gather(
            *(
                open_io.offload(
                    condensed_reader.read_condensed_page,
                    root / "sessions" / sid,
                    limit_turns=limit_turns,
                    session_id=sid,
                )
                for sid in sids
            ),
            return_exceptions=True,
        )
        wall = time.monotonic() - started
        done.set()
        await beat
        lags.sort()
        late = [lag for lag in lags if lag > 0.05]
        return {
            "reads": len(sids),
            "wall_s": round(wall, 2),
            "lag_max_ms": round(max(lags) * 1000, 1),
            "lag_p95_ms": round(lags[int(len(lags) * 0.95) - 1] * 1000, 1),
            "lag_median_ms": round(statistics.median(lags) * 1000, 1),
            "beats_over_50ms": len(late),
            "errors": [repr(r) for r in results if isinstance(r, BaseException)][:3],
            "states": sorted({getattr(r, "condensed_state", "error") for r in results}),
        }

    watcher = threading.Thread(target=sampler, name="bench-sampler", daemon=True)
    watcher.start()
    try:
        report = asyncio.run(main())
    finally:
        stop.set()
        watcher.join(timeout=2)
    report["parse_threads"] = sorted(parse_threads)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--fixture", type=Path, help="fixture root (default: a fresh temp dir)")
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--turns", type=int, default=8)
    parser.add_argument("--pad", type=int, default=2_000_000, help="bytes per tool result")
    parser.add_argument("--limit-turns", type=int, default=0, help="turns per read (0 = all)")
    parser.add_argument("--fanout", type=int, default=1, help="concurrent reads per session")
    args = parser.parse_args()
    root = args.fixture or Path(tempfile.mkdtemp(prefix="lop-open-lane-bench-"))
    build_fixture(root, args.sessions, args.turns, args.pad)
    limit = args.limit_turns or args.turns
    print(json.dumps(measure(root, args.sessions, limit, args.fanout), indent=1))


if __name__ == "__main__":
    main()
