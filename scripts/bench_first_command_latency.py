"""Timing receipt for the first-command path: what the owner-ACK waits on.

WHY THIS EXISTS
===============
Measured live 2026-12-27 12:07 (first live-voice Option+Space command of the
day; host load 41-78 on 14 cores):

    22.613  desktop voice_flow "verifying" (speech end)
    24.761  "voice live: admission 2.04s ... status=queued"  <- 2.0 s owner-ACK budget expired
    24.766  working_applied ; 24.831 first_hud               <- first visible reaction, 2.2 s after speech end
    27.458  runtime transcript attention_started + user row <- the owner's durable ACK, 4.8 s after dispatch
    31.368  first assistant text

``desktop_voice._admit_live`` sends ``transcript.admitted`` — the frame the
desktop paints the HUD's first visible reaction from — only after ``_admit``
returns, and ``_admit`` waits for the owner's durable append whose future is
resolved inside ``Session._run_turn``. Anything ``_run_turn_pipeline`` awaited
AHEAD of that append sits on the visible-reaction path.

WHAT THIS REPORTS
=================
``--mode both`` runs the same owner-ACK measurement twice through a real
``ServingSessionHandle`` + ``Session`` (completion verification on, workspace
cwd, warm imports):

* ``after``  — the shipped ordering: the completion-verification turn-start
  baseline is armed in ``_run_turn_pipeline`` and captured in ``_run_turn``
  right after ``admitted.set_result(None)``.
* ``before`` — the shipped capture re-run in its old place, awaited ahead of
  the append (the two ``to_thread`` hops the pipeline used to pay).

The delta is the work this slice took off the owner-ACK path on this host.
The script also prints the two bounds that decide the visible reaction:
``desktop_voice._LIVE_OWNER_ACK_TIMEOUT_S`` and
``process.LIVE_INBOX_POLL_S``.

Read-only against the cwd (a bounded stat walk); every write goes to a temp
config dir removed on exit.

    PYTHONPATH=. .venv/bin/python scripts/bench_first_command_latency.py --cwd ~ --mode both
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


def _workspace_tool() -> Any:
    from local_operator.harness.types import AgentTool

    async def execute(tool_call_id, args, signal, on_update, context):  # noqa: ANN001
        raise AssertionError("bench: no tool call expected")

    # A built-in workspace tool name: ``Session.has_workspace_tools()`` is what
    # arms completion verification on a cwd session.
    return AgentTool(name="bash", parameters={"type": "object", "properties": {}}, execute=execute)


async def _measure_ack_latency(
    config_dir: Path, cwd: Path, probes: int, *, before: bool
) -> list[float]:
    """``ServingSessionHandle.prompt`` -> the owner's durable-append ACK.

    That round trip is what ``desktop_voice._admit_live`` hands to the
    live-voice owner-ACK budget: the handle resolves ``admitted`` at the
    durable user-row append and only then answers.
    """
    from local_operator.session.runtime.serving import ServingSessionHandle
    from local_operator.session.session import Session
    from tests.e2e.harness import ScriptedStream, build_session, text_turn

    stream = ScriptedStream([text_turn(f"reply {i}") for i in range(probes * 4)])
    session = build_session(
        config_dir / ("before" if before else "after") / "sess",
        stream,
        tools=[_workspace_tool()],
        cwd=cwd,
    )
    session.set_completion_verification("on")
    if before:
        # Emulate the pre-slice ordering: the baseline capture (two thread
        # hops) awaited at the top of _run_turn_pipeline, ahead of the
        # durable append; the deferred capture is then a no-op.
        pipeline = session._run_turn_pipeline

        async def before_pipeline(*args: Any, **kwargs: Any) -> Any:
            await asyncio.to_thread(
                Session._capture_turn_start_workspace_snapshot_sync, str(cwd), None
            )
            await asyncio.to_thread(session._allow_passive_workspace_discovery_sync)
            return await pipeline(*args, **kwargs)

        async def noop_capture(initial: Any) -> None:
            return None

        session._run_turn_pipeline = before_pipeline  # type: ignore[method-assign]
        session._capture_turn_start_verification_baseline = noop_capture  # type: ignore[method-assign]

    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(config_dir))
    latencies: list[float] = []
    try:
        for i in range(probes):
            t0 = time.perf_counter()
            await asyncio.wait_for(
                handle.prompt(f"probe {i}", command_id=f"bench-{before}-{i}"), 120
            )
            latencies.append(_ms(t0))
            while handle.is_busy() or session.is_streaming:
                await asyncio.sleep(0.01)
    finally:
        await handle.dispose()
    return latencies


def _summary(values: list[float]) -> dict[str, Any]:
    return {
        "probes": len(values),
        "median_ms": round(statistics.median(values), 1),
        "max_ms": round(max(values), 1),
        "all_ms": [round(v, 1) for v in values],
    }


async def _amain(args: argparse.Namespace) -> int:
    from local_operator.server.routes import desktop_voice
    from local_operator.session.runtime import process as child_mod

    # Warm the process the way a long-lived runtime already is: the first
    # prompt of a FRESH interpreter would otherwise include one-time imports
    # (``local_operator.guard.work_friction`` measured 1.2 s) that have nothing
    # to do with the ordering under test.
    import local_operator.guard.work_friction  # noqa: F401
    import local_operator.harness.rows  # noqa: F401

    cwd = Path(args.cwd).expanduser().resolve()
    report: dict[str, Any] = {
        "cwd": str(cwd),
        "bounds": {
            "live_owner_ack_timeout_s": desktop_voice._LIVE_OWNER_ACK_TIMEOUT_S,
            "live_inbox_poll_s": child_mod.LIVE_INBOX_POLL_S,
        },
    }
    with tempfile.TemporaryDirectory(prefix="lop-first-command-bench-") as raw:
        config_dir = Path(raw)
        if args.mode in ("after", "both"):
            report["owner_ack_after_shipped_order"] = _summary(
                await _measure_ack_latency(config_dir, cwd, args.probes, before=False)
            )
        if args.mode in ("before", "both"):
            report["owner_ack_before_shipped_order"] = _summary(
                await _measure_ack_latency(config_dir, cwd, args.probes, before=True)
            )
    if "owner_ack_after_shipped_order" in report and "owner_ack_before_shipped_order" in report:
        report["removed_from_ack_path_ms"] = round(
            report["owner_ack_before_shipped_order"]["median_ms"]
            - report["owner_ack_after_shipped_order"]["median_ms"],
            1,
        )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--cwd", default=str(Path.home()), help="workspace cwd for the baseline walk")
    parser.add_argument("--probes", type=int, default=3)
    parser.add_argument("--mode", choices=("after", "before", "both"), default="both")
    return asyncio.run(_amain(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
