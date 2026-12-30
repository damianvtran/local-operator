#!/usr/bin/env python3
"""Deterministic local benchmark for the desktop open's HISTORY WORKER stage.

WHY. The first-paint open of a conversation runs a condensed-page read on the
open I/O lane (``_condensed_history`` -> ``read_condensed_page`` + page-cache
sizing). Live ``desktop-interactions.log`` rows attribute the open's dominant
stage to it: ``history_worker_ms`` measured 277 ms on a 302K-char active
session and 541-1381 ms on 725K-char active sessions (v0.135.28). This harness
builds realistic synthetic sessions with that shape -- an actively streaming
tail (``live=True``) served as raw rows, a condensed first-paint page at the
256 KiB compact wire budget, bookkeeping rows between tool rows -- and times
the REAL worker path on both code trees:

* ``bridge.history(..., open_frame=True, condensed=True, snapshot_budget=True)``
  with the desktop's negotiated flags, timed through ``OpenFrameTiming``
  (``history_worker_ms`` / ``history_read_ms`` / ``history_size_ms``);
* ``bridge.snapshot(...)`` sized so its encoded SSE frame length equals the
  logged snapshot ``chars`` for that profile (state payload padded to the
  logged snapshot length; 302,456 for the 300K profile and 725,075 for the
  725K one), giving an ``open_ms`` first-frame proxy including the encode.

PROFILES (synthetic, generated deterministically from a fixed seed):

* ``300k``  -- one long active run (~68 tool-call pairs + bookkeeping), served
  page ~256 KiB, journal ~0.4-0.9 MiB (the ee91adbbc1b0 row).
* ``725k``  -- 24 older settled turns plus a long active run, stale companion
  variants included; served page ~256 KiB, snapshot padded to the logged
  ``chars`` (the a8664a916899 rows).

SCENARIOS:

* ``cold``          -- no published companion (new session / index still
  building): the streaming fallback is the worker path.
* ``stale-extend``  -- companion published mid-active-run, then rows appended
  into the same unsettled run (append-prefix extension).
* ``stale-bailout`` -- companion's last run is settled and longer than the
  append re-projection bound, then a new active turn is appended: the
  append-prefix bailout lands on the streaming path.

USAGE (isolated run, source tree on PYTHONPATH -- A/B by pointing PYTHONPATH
at a base worktree for the "before" numbers, same harness and fixtures):

    PYTHONPATH=<worktree> python scripts/bench_history_worker.py --runs 5
    PYTHONPATH=<base-tree> python scripts/bench_history_worker.py --runs 5 \
        --json before.json
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

SNAPSHOT_CHARS = {"300k": 302_456, "725k": 725_075}


def _line(entry_id: str, ts: float, etype: str, payload: dict[str, Any]) -> bytes:
    from local_operator.session.transcript import TranscriptEntry

    return (
        TranscriptEntry(id=entry_id, ts=ts, type=etype, payload=payload).to_json().encode() + b"\n"
    )


def _text_row(role: str, text: str, **extra: Any) -> dict[str, Any]:
    return {"role": role, "content": [{"type": "text", "text": text}], **extra}


def _tool_pair(seq: int, ts: float, payload_chars: int) -> list[bytes]:
    cid = f"call-{seq:05d}"
    blob = (f"result {seq} " * (payload_chars // 10 + 1))[:payload_chars]
    return [
        _line(
            f"ac-{seq:05d}",
            ts,
            "message",
            {
                "role": "assistant",
                "content": [{"type": "text", "text": f"Step {seq}"}],
                "tool_calls": [{"id": cid, "name": "bash", "arguments": {"cmd": f"rg {seq}"}}],
            },
        ),
        _line(
            f"tr-{seq:05d}",
            ts + 0.5,
            "message",
            {
                "role": "tool",
                "tool_call_id": cid,
                "tool_name": "bash",
                "content": [{"type": "text", "text": blob}],
                "is_error": False,
                "provider_payload": {"duration_s": 1.25},
            },
        ),
    ]


def _bookkeeping(seq: int, ts: float) -> list[bytes]:
    """Skippable custom rows intermixed like the real active journals."""
    out = [
        _line(
            f"sp-{seq:05d}",
            ts + 0.1,
            "custom",
            {
                "custom_type": "session_spend.v1",
                "details": {"prompt_tokens": 1200 + seq, "completion_tokens": 80 + seq},
            },
        )
    ]
    if seq % 3 == 0:
        out.append(
            _line(
                f"fp-{seq:05d}",
                ts + 0.2,
                "custom",
                {"custom_type": "file_provenance_native_v1", "details": {"path": f"src/m{seq}.py"}},
            )
        )
    return out


def _active_turn(seq_start: int, ts: float, pairs: int, payload_chars: int) -> list[bytes]:
    out: list[bytes] = [
        _line(f"u-{seq_start:05d}", ts, "message", _text_row("user", f"Continue task {seq_start}"))
    ]
    seq = seq_start
    for k in range(pairs):
        out.extend(_tool_pair(seq, ts + 1.0 + k * 2.0, payload_chars))
        out.extend(_bookkeeping(seq, ts + 1.5 + k * 2.0))
        seq += 1
    return out


def _settled_turn(seq_start: int, ts: float, pairs: int, payload_chars: int) -> list[bytes]:
    out = _active_turn(seq_start, ts, pairs, payload_chars)
    out.append(
        _line(
            f"ans-{seq_start:05d}",
            ts + pairs * 2.0 + 2.0,
            "message",
            _text_row("assistant", f"Done turn {seq_start}."),
        )
    )
    out.append(
        _line(
            f"ca-{seq_start:05d}",
            ts + pairs * 2.0 + 2.5,
            "custom",
            {
                "custom_type": "completion_attention",
                "details": {"anchor": f"ans-{seq_start:05d}", "kind": "closed"},
            },
        )
    )
    return out


def _profile_params(profile: str) -> dict[str, int]:
    if profile == "300k":
        # ~0.86 MiB journal / ~300 rows, ~180 visible rows, like ee91adbbc1b0.
        return {
            "older_turns": 0,
            "older_pairs": 0,
            "older_payload": 0,
            "pairs": 90,
            "payload": 8200,
        }
    if profile == "725k":
        # ~8-9 MiB journal with many long settled turns ahead of a long active
        # run, like the 77 MiB a8664a916899 row's tail shape (the walk is
        # capped at 8 MiB / 12 runs, so this reaches the same scan class).
        return {
            "older_turns": 14,
            "older_pairs": 55,
            "older_payload": 5200,
            "pairs": 70,
            "payload": 3900,
        }
    raise SystemExit(f"unknown profile {profile}")


def build_session(
    root: Path,
    sid: str,
    profile: str,
    scenario: str,
    *,
    publish_at: int | None = None,
) -> Path:
    """Write a synthetic session journal (and optionally a companion prefix)."""
    from local_operator.session import index_read_model
    from local_operator.session import transcript_index as ti
    from local_operator.session.transcript import TRANSCRIPT_FILENAME

    params = _profile_params(profile)
    sdir = root / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    journal = sdir / TRANSCRIPT_FILENAME
    ts = 1_760_000_000.0
    seq = 0
    lines: list[bytes] = []
    for t in range(params["older_turns"]):
        lines.extend(
            _settled_turn(seq, ts + t * 500.0, params["older_pairs"], params["older_payload"])
        )
        seq += params["older_pairs"] + 1

    if scenario == "cold":
        lines.extend(_active_turn(seq, ts + 90_000.0, params["pairs"], params["payload"]))
        journal.write_bytes(b"".join(lines))
        return sdir

    if scenario == "stale-extend":
        # Publish a companion in the MIDDLE of the active run (the companion
        # marks that run unsettled), then append the rest of the run.
        head_pairs = max(4, params["pairs"] // 2)
        prefix = lines + _active_turn(seq, ts + 90_000.0, head_pairs, params["payload"])
        journal.write_bytes(b"".join(prefix))
        idx = ti.refresh_index(root, sid)
        assert idx is not None
        assert index_read_model.publish(root, sid, idx)
        ti._reset_for_tests()
        index_read_model.reset_for_tests()
        # Continue the same turn (same user run): no new user boundary.
        tail: list[bytes] = []
        base = ts + 90_000.0
        for k in range(head_pairs, params["pairs"]):
            tail.extend(_tool_pair(seq + k, base + 1.0 + k * 2.0, params["payload"]))
            tail.extend(_bookkeeping(seq + k, base + 1.5 + k * 2.0))
        with journal.open("ab") as handle:
            handle.write(b"".join(tail))
        return sdir

    if scenario == "stale-bailout":
        # Compile a companion whose last run is SETTLED and longer than the
        # append re-projection row bound (256), then append a new active turn.
        long_pairs = 140
        lines.extend(_settled_turn(seq, ts + 80_000.0, long_pairs, 180))
        seq += long_pairs + 1
        journal.write_bytes(b"".join(lines))
        idx = ti.refresh_index(root, sid)
        assert idx is not None
        assert index_read_model.publish(root, sid, idx)
        ti._reset_for_tests()
        index_read_model.reset_for_tests()
        tail = _active_turn(seq, ts + 95_000.0, params["pairs"], params["payload"])
        with journal.open("ab") as handle:
            handle.write(b"".join(tail))
        return sdir

    raise SystemExit(f"unknown scenario {scenario}")


class _BenchBridge:
    """Minimal harness around the real DesktopSessionBridge snapshot/history."""

    def __init__(self, root: Path, sid: str, padding: int = 0) -> None:
        from types import SimpleNamespace

        from local_operator.asks import store as asks_store
        from local_operator.server.utils import desktop_sessions as module
        from local_operator.session.attached import AttachedSession
        from local_operator.session.frontend_state import FrontendSessionState

        self.root = root
        self.sid = sid
        self.module = module
        self.bridge = module.DesktopSessionBridge(root, sid, str(root))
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

        state = {"snapshot": {"padding": "x" * padding}, "conversation_title": "Bench"}

        async def _wire_stub(capture: Any, *, timing: Any = None) -> dict[str, Any]:
            return state

        # Stub the bridge's background readers with async no-ops; setattr keeps
        # the test double decoupled from the bridge's concrete attribute types.
        setattr(self.bridge, "_is_tail_live", lambda: True)  # active tail shape
        setattr(self.bridge, "_shared_attention_refresh", _noop)
        setattr(self.bridge, "_cold_ask_rows", _noop)
        setattr(self.bridge, "_stored_title_fallback", _noop)
        setattr(self.bridge, "_wire_state_off_loop", _wire_stub)
        setattr(self.bridge, "_schedule_order_correction", lambda *_a, **_k: False)
        setattr(type(self.bridge), "dwelling", property(lambda self: True))
        self._state = state
        self._SimpleNamespace = SimpleNamespace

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
        await self.bridge.release()


async def _calibrate_padding(root: Path, sid: str, profile: str, scenario: str) -> int:
    """Padding for the wire-state stub so the frame is the logged snapshot size."""
    target = SNAPSHOT_CHARS[profile]
    from local_operator.session import index_read_model
    from local_operator.session import transcript_index as ti
    from local_operator.session.condensed_page_cache import reset_condensed_page_cache

    harness = _BenchBridge(root, sid, padding=0)
    try:
        reset_condensed_page_cache()
        ti._reset_for_tests()
        index_read_model.reset_for_tests()
        frame, _timing, _wall, _enc = await harness.snapshot_open()
        base_len = len(json.dumps(frame, separators=(",", ":"))) + len("data: \n\n")
        # JSON-encoded padding string adds roughly its own length (plus quotes).
        return max(0, target - base_len)
    finally:
        await harness.close()


async def measure_case(
    profile: str,
    scenario: str,
    runs: int,
    *,
    warm: bool,
) -> dict[str, Any]:
    from local_operator.session import index_read_model
    from local_operator.session import transcript_index as ti
    from local_operator.session.condensed_page_cache import reset_condensed_page_cache

    worker_ms: list[float] = []
    read_ms: list[float] = []
    size_ms: list[float] = []
    history_ms: list[float] = []
    open_ms: list[float] = []
    chars: list[int] = []
    digest = ""
    entries: list[int] = []
    states: list[str] = []
    with tempfile.TemporaryDirectory(prefix="lop-history-bench-") as tmp:
        root = Path(tmp)
        sid = f"bench{profile}{scenario}".replace("-", "")[:12]
        sdir = build_session(root, sid, profile, scenario)
        _ = sdir
        padding = await _calibrate_padding(root, sid, profile, scenario)
        for i in range(runs):
            if scenario != "cold":
                # Rebuild the companion prefix so every run starts stale/warmless.
                import shutil

                shutil.rmtree(root / "sessions" / sid, ignore_errors=True)
                idx_dir = root / "cache" / "transcript_index"
                if idx_dir.exists():
                    shutil.rmtree(idx_dir, ignore_errors=True)
                build_session(root, sid, profile, scenario)
            reset_condensed_page_cache()
            ti._reset_for_tests()
            index_read_model.reset_for_tests()
            harness = _BenchBridge(root, sid, padding=padding)
            try:
                if warm:
                    # First open warms the page cache; the measured repeat has the
                    # same unchanged witness and must be a dict lookup.
                    await harness.snapshot_open()
                    # Do not reset the page cache: only the module index caches.
                    ti._reset_for_tests()
                    index_read_model.reset_for_tests()
                frame, timing, snap_wall, encode_ms = await harness.snapshot_open()
            finally:
                await harness.close()
            worker_s = timing.history_worker_s
            worker_ms.append(-1.0 if worker_s is None else worker_s * 1000.0)
            read_s = getattr(timing, "history_read_s", None)
            read_ms.append(-1.0 if read_s is None else read_s * 1000.0)
            size_s = getattr(timing, "history_size_s", None)
            size_ms.append(-1.0 if size_s is None else size_s * 1000.0)
            history_ms.append(-1.0 if timing.history_s is None else timing.history_s * 1000.0)
            open_ms.append(snap_wall + encode_ms)
            hist = frame["payload"]["history"]
            states.append(hist["condensed_state"])
            entries.append(len(hist["entries"]))
            # Parity digest: drop the per-build random ``journal_generation`` so
            # the same fixture digests equal across code trees and rebuilds.
            stable = {k: v for k, v in hist.items() if k != "journal_generation"}
            text = json.dumps(stable, sort_keys=True, separators=(",", ":"))
            digest = hashlib.sha256(text.encode()).hexdigest()[:16]
            chars.append(len(json.dumps(frame, separators=(",", ":"))) + len("data: \n\n"))

    def med(vals: list[float]) -> float:
        return round(statistics.median(vals), 1) if vals else -1.0

    return {
        "profile": profile,
        "scenario": scenario,
        "runs": runs,
        "history_worker_ms": med(worker_ms),
        "history_worker_ms_all": [round(v, 1) for v in worker_ms],
        "history_read_ms": med(read_ms),
        "history_size_ms": med(size_ms),
        "history_ms": med(history_ms),
        "open_ms": med(open_ms),
        "open_ms_all": [round(v, 1) for v in open_ms],
        "snapshot_chars": chars[0] if chars else 0,
        "entries": entries[0] if entries else 0,
        "condensed_state": states[0] if states else "",
        "history_digest": digest,
    }


async def main_async(args: argparse.Namespace) -> list[dict[str, Any]]:
    from local_operator.session import transcript_index as ti

    # Bench isolation: never spawn background index/order writers.
    ti.arm_refresh = lambda *_a, **_k: None  # type: ignore[assignment]

    cases = [
        ("300k", "cold"),
        ("300k", "stale-extend"),
        ("725k", "cold"),
        ("725k", "stale-bailout"),
    ]
    if args.cases:
        wanted = {c.strip() for c in args.cases.split(",")}
        cases = [c for c in cases if f"{c[0]}:{c[1]}" in wanted]

    results: list[dict[str, Any]] = []
    for profile, scenario in cases:
        for warm in (False, True):
            row = await measure_case(profile, scenario, args.runs, warm=warm)
            row["warm"] = warm
            results.append(row)
            print(
                f"{profile:5s} {scenario:14s} {'warm' if warm else 'cold'} "
                f"worker={row['history_worker_ms']:7.1f}ms "
                f"(read={row['history_read_ms']:6.1f} size={row['history_size_ms']:5.1f}) "
                f"history={row['history_ms']:6.1f} open={row['open_ms']:6.1f}ms "
                f"chars={row['snapshot_chars']} entries={row['entries']} "
                f"state={row['condensed_state']} digest={row['history_digest']}",
                flush=True,
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "bench").splitlines()[0])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--cases", default="", help="csv of profile:scenario subsets")
    parser.add_argument("--json", default="")
    args = parser.parse_args()
    rows = asyncio.run(main_async(args))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2))
    print("\nJSON:", json.dumps(rows))


if __name__ == "__main__":
    main()
