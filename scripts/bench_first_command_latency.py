"""Timing receipt for the first-command path: what the owner-ACK waits on.

WHY THIS EXISTS
===============
Measured live 2026-12-27 12:07 (first live-voice Option+Space command of the
day; host load 41-78 on 14 cores):

    22.613  desktop voice_flow "verifying" (speech end)
    24.761  "voice live: admission 2.04s ... status=queued"  <- 2.0 s budget expired
    24.766  working_applied ; 24.831 first_hud         <- first reaction, 2.2 s after speech end
    27.458  attention_started + user row              <- owner's durable ACK, 4.8 s late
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
It also measures the next leg the same way: ``handle.prompt`` -> admitted ACK
-> the turn's first provider request (``purpose="turn"``), before and after
round 5, which runs the armed completion-verification baseline capture as a
task beside that request instead of awaiting it in front of it.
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

        async def noop_capture(initial: Any, *, generation: int | None = None) -> None:
            return None

        session._run_turn_pipeline = before_pipeline  # type: ignore[method-assign]
        session._capture_turn_start_verification_baseline = (  # type: ignore[method-assign]
            noop_capture
        )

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


class _FirstRequestStream:
    """ScriptedStream wrapper recording when the turn's first provider request goes out.

    Only the ``purpose="turn"`` request counts: a session's own errands
    (``naming``, classification) ride the same ``stream_fn`` and are not the
    first command's request.
    """

    def __init__(self, inner: Any, clock: Any) -> None:
        self.inner = inner
        self.clock = clock
        self.first_request_at: float | None = None

    def __call__(self, request: Any, signal: Any = None) -> Any:
        if getattr(request, "purpose", "") == "turn" and self.first_request_at is None:
            self.first_request_at = self.clock()
        return self.inner(request, signal)


async def _measure_first_request_latency(
    config_dir: Path, cwd: Path, probes: int, *, before: bool
) -> dict[str, Any]:
    """``ServingSessionHandle.prompt`` -> admitted ACK -> first provider request.

    ``before`` emulates the pre-round-5 ordering: ``_run_turn`` awaited the
    completion-verification baseline capture (two ``to_thread`` hops: the
    bounded workspace stat walk + the passive-discovery exclusivity scan)
    before the turn's first provider request. The delta on the
    ``after_admission_ms`` column is what this slice took off the path from
    the owner's durable ACK to the first request.
    """
    from local_operator.harness.types import AgentMessage
    from local_operator.session.runtime.serving import ServingSessionHandle
    from tests.e2e.harness import ScriptedStream, build_session, text_turn

    clock = time.perf_counter
    stream = _FirstRequestStream(
        ScriptedStream([text_turn(f"reply {i}") for i in range(probes * 4)]), clock
    )
    session = build_session(
        config_dir / ("first-before" if before else "first-after") / "sess",
        stream,
        tools=[_workspace_tool()],
        cwd=cwd,
    )
    session.set_completion_verification("on")
    if before:
        # Emulate the pre-round-5 ordering: join the capture at the first
        # await after it is started (``_hydrate_deferred_images`` is the first
        # statement after the start site in ``_run_turn``) — i.e. ahead of the
        # rest of the turn and its first provider request. The wrapper mirrors
        # the real method's signature so the swap stays type-clean.
        original_hydrate = session._hydrate_deferred_images

        async def hydrate_with_join(messages: list[AgentMessage], *, strict: bool = False) -> None:
            await session._join_turn_start_verification_baseline()
            await original_hydrate(messages, strict=strict)

        setattr(session, "_hydrate_deferred_images", hydrate_with_join)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(config_dir))
    admitted: list[float] = []
    after_admission: list[float] = []
    try:
        for i in range(probes):
            stream.first_request_at = None
            t0 = clock()
            await asyncio.wait_for(
                handle.prompt(f"probe {i}", command_id=f"first-{before}-{i}"), 120
            )
            admitted_at = clock()
            admitted.append((admitted_at - t0) * 1000.0)
            deadline = clock() + 120.0
            while (handle.is_busy() or session.is_streaming) and clock() < deadline:
                await asyncio.sleep(0.005)
            assert stream.first_request_at is not None, "the turn issued no provider request"
            after_admission.append((stream.first_request_at - admitted_at) * 1000.0)
    finally:
        await handle.dispose()
    return {
        "admission_ms": _summary(admitted),
        "first_request_after_admission_ms": _summary(after_admission),
    }


def _summary(values: list[float]) -> dict[str, Any]:
    return {
        "probes": len(values),
        "median_ms": round(statistics.median(values), 1),
        "max_ms": round(max(values), 1),
        "all_ms": [round(v, 1) for v in values],
    }


async def _amain(args: argparse.Namespace) -> int:
    # Warm the process the way a long-lived runtime already is: the first
    # prompt of a FRESH interpreter would otherwise include one-time imports
    # (``local_operator.guard.work_friction`` measured 1.2 s) that have nothing
    # to do with the ordering under test.
    import local_operator.guard.work_friction  # noqa: F401
    import local_operator.harness.rows  # noqa: F401
    from local_operator.server.routes import desktop_voice
    from local_operator.session.runtime import process as child_mod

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
        if args.mode in ("after", "both"):
            report["first_request_after_shipped_order"] = await _measure_first_request_latency(
                config_dir, cwd, args.probes, before=False
            )
        if args.mode in ("before", "both"):
            report["first_request_before_shipped_order"] = await _measure_first_request_latency(
                config_dir, cwd, args.probes, before=True
            )
    if "first_request_after_shipped_order" in report and (
        "first_request_before_shipped_order" in report
    ):
        report["removed_from_first_request_path_ms"] = round(
            report["first_request_before_shipped_order"]["first_request_after_admission_ms"][
                "median_ms"
            ]
            - report["first_request_after_shipped_order"]["first_request_after_admission_ms"][
                "median_ms"
            ],
            1,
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
    parser.add_argument(
        "--cwd", default=str(Path.home()), help="workspace cwd for the baseline walk"
    )
    parser.add_argument("--probes", type=int, default=3)
    parser.add_argument("--mode", choices=("after", "before", "both"), default="both")
    return asyncio.run(_amain(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
