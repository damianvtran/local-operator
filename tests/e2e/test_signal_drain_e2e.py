"""A signal that arrives mid-turn must not destroy the turn (2026-09-14).

THE INCIDENT, measured: the install went 0.54.46 → .47 → .48 and at
19:32:27.853-28.526 twenty-one live session runtimes were SIGTERM'd in one pass
(twenty in ``~/Library/Logs/local-operator/runtime.log``, one in
``~/.local-operator/logs/runtime.log`` — ``log_dir()`` resolves under
``<config>/logs`` only when ``LOCAL_OPERATOR_CONFIG_DIR`` is set, which is why
this first read as a single kill). Twenty-three daemon-owned sessions went
live→closed together with 32 turns cut off, each recorded ``kind=error,
cause=runtime-shutdown``.

The mechanism was an ASYMMETRY, not a bug in either half: the reaper consults
the work predicate and refuses to exit under a live turn (there is a passing
project test for the graceful path), while ``amain``'s signal handler set the
stop event outright. So the same event the runtime had just decided not to be
disturbed by was fatal when it arrived as a signal — and the sender of a sweep
is unnamed and cannot be taught manners, which is why the fix is receiver-side.

What these cells prove on the REAL surface — production ``process.py`` booted in
a subprocess, a real turn parked in the real ``bash`` tool via the mock
provider's ``[bash:N]`` marker, the production ``AttachedSession`` attached, and
for the rotation cells the production rotation path dialled over the real
control socket:

* a BROADCAST SIGTERM mid-turn is survived: every turn completes, nothing is
  recorded as cut off, and each runtime leaves at its own boundary instead;
* a signalled runtime's pending exit is READABLE (record, ``/info`` row and the
  frame's own phrase), and the refusal it hands an admission names the SIGNAL
  rather than the build handover whose sentence it used to inherit;
* a signal with nothing in flight is still immediate (the fast branch);
* a DELIBERATE stop is still prompt mid-turn — via ``lop stop``'s own ladder and
  via ``stop_all`` — and no signal is sent for it;
* a frozen, silent runtime with a turn in flight is SKIPPED rather than
  signalled, and its work survives;
* a frozen runtime that never answers still dies — at the ladder's bound, and
  demonstrably NOT inside the receiver's drain window;
* ``lop refresh`` moves a stale idle runtime and reports a stale busy one as a
  move queued for the end of its turn, instead of killing anything.

Isolation: the ``headless_tui_env`` fixture redirects the config dir and the
root conftest redirects ``HOME``; the child environment is rebuilt from the
cut-off suite's helper, which removes EVERY ``CMUX_*`` / ``LOP_MOBILE_CHILD_*``
/ ``LOP_RUNTIME_*`` variable, because a runtime that inherited a workspace id
could address the operator's live window (#648). Nothing here signals a process
this file did not spawn, and nothing dials an ambient config root.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator import siginfo
from local_operator.session.runtime import control, journal, registry
from local_operator.session.runtime.process import SIGNAL_DRAIN_S
from tests.e2e.harness import NO_NOTIFY_ENV
from tests.e2e.signal_shutdown_diagnostics import CapturedChild
from tests.e2e.test_cut_off_turns_e2e import (
    _attach,
    _child_env,
    _incidents,
    _park_a_turn,
    _reap,
    _seed,
    _successor_boot,
)
from tests.e2e.watchdog import bounded

pytestmark = pytest.mark.e2e

#: How long the harness parks a real ``bash`` tool call via the mock provider's
#: ``[bash:N]`` marker (which caps N at 60 s in ``_mock_bash_sleep``). Sized at
#: 12 s rather than the 60 s cap: still >18× the ~0.65 s unguarded-handler kill
#: latency and 4× the 3.0 s injected drain bound in the crossover cell, while
#: avoiding ~50 s of pure sleep on each of the four parked-turn e2e cells.
PARK_S = 12

#: The reply the mock streams AFTER a tool result — the observable that says the
#: turn reached its end instead of being cut off mid-tool. It is the same string
#: ``test_cut_off_turns_e2e`` asserts the ABSENCE of when a runtime dies, so the
#: two suites read the same evidence from opposite directions.
TURN_COMPLETED = "from the mock provider"


def _spawn(config_dir: Path, session_id: str, **extra: str) -> CapturedChild:
    """The cut-off suite's spawn, with per-cell environment additions.

    Reusing ``_child_env`` wholesale is deliberate: that helper is where the
    three inherited variable families are stripped and where
    ``LOP_SESSION_GRACE_S`` is raised out of the way, and a second copy here
    would be a second place to forget one of them.
    """
    env = _child_env(config_dir, session_id)
    env.update(extra)
    return CapturedChild(
        [sys.executable, "-m", "local_operator.session.runtime.process"],
        config=config_dir,
        env=env,
    )


def _runtime_log(config_dir: Path) -> str:
    """The runtimes' own log for this redirected config root.

    Every child of one test shares it, so a cell that reads it takes a byte
    OFFSET before acting and looks only at what was appended after.
    """
    path = config_dir / "logs" / "runtime.log"
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def _record_for(config_dir: Path, session_id: str) -> Any:
    for record, _state in registry.scan(config_dir):
        if getattr(record, "session_id", "") == session_id:
            return record
    return None


def _stage_sanction(config_dir: Path, session_id: str, directory: Path) -> None:
    """Stage the DELIBERATE stop marker a sanctioned sender writes before its signal.

    Keyed to the run the runtime PUBLISHED (pid + ``started_at``) through the
    production payload builder, because that is the run key the victim pairs on —
    a marker invented here could pass while the real ladder's failed to.

    ``deliberate`` rather than involuntary on purpose: a deliberate marker arms no
    cut-off cause, so the cells that assert "no cut-off was recorded" keep measuring
    the drain rather than the marker's own classification. The involuntary shape is
    exercised by ``test_a_ladder_stop_still_ends_a_running_turn`` and by
    ``tests/unit/wakes/test_owned_runtimes.py``.
    """
    record = _record_for(config_dir, session_id)
    assert record is not None, f"{session_id}: no published record to key a sanction on"
    registry.write_stop_marker(
        directory,
        control._stop_marker_payload(record, "sigterm", command="e2e sanctioned stop"),
    )


# session id -> monotonic time ``_wait_record`` last returned for it (diagnostics only).
_RECORD_SEEN_AT: dict[str, float] = {}


async def _wait_record(
    config_dir: Path, session_id: str, *, busy: bool = False, timeout: float = 45.0
) -> Any:
    """Wait for the published record, optionally for it to report a live turn.

    The record is the product's own statement about itself, and for the cells
    that turn on "is a turn in flight" it is the right thing to wait on: the
    ladder reads exactly this field, so waiting on something else would test a
    different question from the one the code asks.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        record = _record_for(config_dir, session_id)
        if record is not None and (record.busy or not busy):
            # Stamped HERE, at the instant the wait returns, so the record->SIGTERM
            # delta in the timeout evidence is real rather than "now - now".
            _RECORD_SEEN_AT[session_id] = time.monotonic()
            return record
        await asyncio.sleep(0.05)
    raise AssertionError(f"no {'busy ' if busy else ''}record for {session_id} within {timeout}s")


def _transcript(directory: Path) -> str:
    return (directory / "transcript.jsonl").read_text(encoding="utf-8", errors="replace")


def _cut_off_causes(directory: Path) -> list[str]:
    """Every cut-off cause this session's transcript carries, if any.

    Read through the product's own incident rows rather than a string scan, so
    the assertion is about what a reader of this session would be told.
    """
    causes: list[str] = []
    for entry in _incidents(directory):
        details = entry.payload.get("details") or {}
        if isinstance(details, dict) and details.get("cause"):
            causes.append(str(details["cause"]))
    return causes


class _Rig:
    """One cell's children and viewers, disposed together however it ends."""

    def __init__(self, config: Path) -> None:
        self.config = config
        self.children: dict[str, CapturedChild] = {}
        self.viewers: dict[str, Any] = {}
        self.directories: dict[str, Path] = {}

    def seed_and_spawn(self, session_id: str, **extra: str) -> Path:
        self.directories[session_id] = _seed(self.config, session_id)
        self.children[session_id] = _spawn(self.config, session_id, **extra)
        return self.directories[session_id]

    async def park(self, session_id: str, seconds: int = PARK_S) -> Any:
        """Attach the production viewer and park a real turn in the real tool."""
        viewer = await _attach(self.config, session_id)
        self.viewers[session_id] = viewer
        await _park_a_turn(viewer, self.directories[session_id], seconds)
        return viewer

    async def aclose(self) -> None:
        for viewer in self.viewers.values():
            try:
                await viewer.dispose()
            except Exception:  # noqa: BLE001 — teardown of a process we may have frozen
                pass
        for session_id, child in self.children.items():
            # A recycled pid must not inherit a previous child's timing (evidence is
            # keyed by pid); clear whether or not the child needed a reap.
            _SIGTERM_TIMING.pop(child.pid, None)
            _RECORD_SEEN_AT.pop(session_id, None)
            if child.poll() is None:
                # SIGCONT first: a cell that ends mid-assertion may have left a
                # child stopped, and a stopped child ignores the reap.
                try:
                    os.kill(child.pid, signal.SIGCONT)
                except ProcessLookupError:
                    pass
                _reap(child, self.config)
            evidence = child.shutdown_evidence()
            if evidence:
                print(evidence)
        for record, _state in registry.scan(self.config):
            try:
                os.kill(record.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


# ---------------------------------------------------------------------------
# The acceptance cell
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_unsanctioned_broadcast_sigterm_is_refused_and_every_turn_finishes(
    headless_tui_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """THE ACCEPTANCE CELL: one unstaged pass of SIGTERM over three busy runtimes.

    SINCE SLICE 1 THE UNSTAGED PASS ENDS NOTHING. This is the incident's own shape —
    one loop, three victims, no marker staged anywhere — and the rule it now proves is
    the victim-side sanction gate: every arrival is REFUSED (recorded in the receipt's
    ``refusals`` list, never in ``signals``), every runtime keeps serving, and every
    turn finishes. The second half of the cell then stops each runtime the way a
    sanctioned sender does — marker first — so the drain behaviour the rest of this
    file measures is still proved end to end on the same three processes.

    The sweep SHAPE is evidence rather than decoration: the incident delivered
    SIGTERM to every live runtime within ~6 ms, and a sequential ladder cannot
    produce that. Three sessions are parked in a real 60 s tool and signalled in
    one loop; all three must finish the turn they were in the middle of.

    Per session: the process exited 0, it did NOT leave in the fraction of a
    second the old handler took, the transcript carries the mock's follow-up
    reply, no cut-off incident was recorded, and the runtime's own log shows it
    DRAINED — the bound-expiry warning must not appear, which is the assertion
    that distinguishes "left at its boundary" from "left because the bound ran
    out" even on a loaded machine.
    """
    config = headless_tui_env
    session_ids = ("drainsig01", "drainsig02", "drainsig03")
    rig = _Rig(config)
    try:
        with bounded(420, "signal drain: broadcast SIGTERM mid-turn"):
            for session_id in session_ids:
                rig.seed_and_spawn(session_id)
            # Park all three turns concurrently so their bash sleeps overlap on
            # the same wall clock (keeping every victim's latency well above
            # ``PARK_S * 0.6`` without serialising 3 × park startup).
            await asyncio.gather(*(rig.park(session_id) for session_id in session_ids))
            for session_id in session_ids:
                record = await _wait_record(config, session_id, busy=True)
                assert record.busy is True, f"{session_id}: no turn in flight"
                assert record.pid == rig.children[session_id].pid

            log_before = len(_runtime_log(config))

            # ONE pass, exactly as the sweep arrived: nothing staged for any of them.
            started = time.monotonic()
            for session_id in session_ids:
                os.kill(rig.children[session_id].pid, signal.SIGTERM)

            # THE REFUSAL, per victim: the receipt records the arrival in
            # ``refusals`` — never in ``signals`` — and the run keeps serving.
            for session_id in session_ids:
                refusals = await _wait_refusals(
                    rig.directories[session_id],
                    child=rig.children[session_id],
                    config=config,
                )
                assert refusals["refusals"][0]["disposition"] == "refused", refusals["refusals"]
                assert (
                    registry.read_signal_receipt(rig.directories[session_id]) is None
                ), f"{session_id}: a refused arrival wrote a signal receipt"
                assert (
                    rig.children[session_id].poll() is None
                ), f"{session_id}: an unsanctioned SIGTERM ended the runtime"

            # THEN the ladder's own stop for each, which stages its marker first.
            for session_id in session_ids:
                _stage_sanction(config, session_id, rig.directories[session_id])
                os.kill(rig.children[session_id].pid, signal.SIGTERM)

            exits: dict[str, tuple[int, float]] = {}
            for session_id in session_ids:
                code = rig.children[session_id].wait(timeout=180)
                exits[session_id] = (int(code), round(time.monotonic() - started, 2))

            appended = _runtime_log(config)[log_before:]
            report = {"exit_code_and_latency_s": exits, "log": appended[-4000:]}
            # Printed rather than merely asserted: these numbers ARE the
            # evidence for the incident this file exists for, and a reviewer
            # (or a future investigator) should not have to re-run the cell to
            # read the exit latency of each of the three broadcasts.
            with capsys.disabled():
                print(f"\n=== broadcast SIGTERM mid-turn (parked {PARK_S}s) ===")
                print(json.dumps(report["exit_code_and_latency_s"], indent=2))
                for session_id in session_ids:
                    directory = rig.directories[session_id]
                    print(
                        f"{session_id}: "
                        f"completed={TURN_COMPLETED in _transcript(directory)} "
                        f"cut_offs={_cut_off_causes(directory)}"
                    )
            # 1. Every receiver survived the unstaged sweep, and the SANCTIONED
            #    signal that followed ended it cleanly.
            assert all(code == 0 for code, _latency in exits.values()), report
            # 2. NOBODY was killed on arrival. The old handler was gone in
            #    ~0.65 s; a turn parked for PARK_S cannot be, and this is the
            #    single assertion the whole incident turns on.
            assert all(latency > PARK_S * 0.6 for _code, latency in exits.values()), report
            # 3. The drain is what ended the wait, not the bound: the warning
            #    fires exactly once per expiry and never on a boundary exit.
            assert "drain bound" not in appended, report
            assert appended.count("arrived with work in flight") == len(session_ids), report

            for session_id in session_ids:
                directory = rig.directories[session_id]
                text = _transcript(directory)
                # 4. The turn COMPLETED: the mock answers text after a tool
                #    result, and that reply is only ever written by a turn that
                #    reached its end.
                assert TURN_COMPLETED in text, f"{session_id}: the turn never finished"
                # 5. And nothing was classified as cut off — the durable record
                #    the incident's 32 turns carried.
                assert _cut_off_causes(directory) == [], f"{session_id}: a cut-off was recorded"

                session = await _successor_boot(directory)
                try:
                    from local_operator.session.attention import (
                        AttentionStore,
                        conversation_identity,
                    )

                    state = AttentionStore().state(conversation_identity(directory))
                    assert state.get("cause") != "runtime-shutdown", (session_id, state)
                finally:
                    await session.dispose()
    finally:
        await rig.aclose()


# ---------------------------------------------------------------------------
# The fast branch: nothing in flight behaves exactly as it always did
# ---------------------------------------------------------------------------


def _idle_sigterm_timeout_evidence(child: subprocess.Popen[bytes], config: Path) -> str:
    """Observe this rig's child BEFORE teardown destroys the CI failure evidence.

    Isolated and predecessor-cluster replays did not reproduce the macOS CI
    timeout (#3222). Keep the original exception/bound: this is evidence, not a
    retry or a product fix. The exception note travels into pytest's failure and
    the JUnit XML CI already uploads. Never discover or signal other processes.
    Each diagnostic is bounded separately so a failed sampler cannot hide the
    original timeout or prevent the rig's existing exact-child cleanup.
    """
    sections = [f"idle SIGTERM timeout: owned child pid={child.pid}"]
    try:
        sections.append("=== isolated runtime.log ===\n" + _runtime_log(config))
    except OSError as error:
        sections.append(f"runtime.log unavailable: {error!r}")
    commands = [
        (
            "process identity",
            ["ps", "-p", str(child.pid), "-o", "pid,ppid,pgid,state,etime,command"],
        ),
    ]
    if sys.platform == "darwin":
        # -file keeps sample's report in the isolated config instead of its
        # default /tmp location; inline it below for the existing JUnit upload.
        stack = config / "idle-sigterm-timeout-sample.txt"
        commands.append(
            ("Darwin stack", ["/usr/bin/sample", str(child.pid), "1", "1", "-file", str(stack)])
        )
    for label, argv in commands:
        try:
            result = subprocess.run(argv, capture_output=True, text=True, timeout=8)
            sections.append(
                f"=== {label} (rc={result.returncode}) ===\n{result.stdout}\n{result.stderr}"
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            sections.append(f"{label} unavailable: {error!r}")
    if sys.platform == "darwin":
        try:
            sections.append("=== sample report ===\n" + stack.read_text(errors="replace"))
        except OSError as error:
            sections.append(f"sample report unavailable: {error!r}")
    return "\n".join(sections)


# QUARANTINED on macOS only (Linux keeps running it): remove once the
# signal_drain/runtime-child native-crash family has a native backtrace and a fix.
@pytest.mark.skipif(
    sys.platform == "darwin",
    reason=(
        "QUARANTINED 2026-11-18 flaky-sweep ledger lopdev-E01 'signal_drain/runtime-child "
        "native-crash family (witnesses show no-refusal-record / sigterm-immediate "
        "assertions)': intermittent macOS tui-e2e shard 0 failure "
        "(#4189 gate job 134824931198, #4247 job 135275041501); owner: lopdev E01 "
        "signal_drain owner; real fix needs a native backtrace of the runtime child; "
        "remove once the family has a native backtrace and a fix"
    ),
)
@pytest.mark.asyncio
async def test_a_sigterm_with_nothing_in_flight_is_still_immediate(
    headless_tui_env: Path,
) -> None:
    """No added latency for the case that was never broken.

    A signal arriving at an idle runtime must not start a drain, wait for a
    tick, or add a frame of latency: the work predicate is read, it says no,
    and the event is set in the same synchronous step. Measured on the clock
    because that is the property (a drain would still eventually exit 0).
    """
    config = headless_tui_env
    rig = _Rig(config)
    try:
        with bounded(90, "signal drain: idle SIGTERM"):
            rig.seed_and_spawn("drainsigidle")
            await _wait_record(config, "drainsigidle")
            # A SANCTIONED idle signal: since slice 1 an arrival nothing staged is
            # refused (see the refusal cells below), so the latency property this
            # cell measures is about the ladder's own stop, which stages its marker
            # before every rung. Nothing about the drain changed.
            _stage_sanction(config, "drainsigidle", rig.directories["drainsigidle"])
            log_before = len(_runtime_log(config))

            started = time.monotonic()
            os.kill(rig.children["drainsigidle"].pid, signal.SIGTERM)
            try:
                code = rig.children["drainsigidle"].wait(timeout=30)
            except subprocess.TimeoutExpired as error:
                error.add_note(_idle_sigterm_timeout_evidence(rig.children["drainsigidle"], config))
                raise
            latency = time.monotonic() - started

            appended = _runtime_log(config)[log_before:]
            assert code == 0, (
                appended[-2000:] + "\n" + rig.children["drainsigidle"].shutdown_evidence()
            )
            assert latency < 10.0, f"an idle runtime took {latency:.2f}s to leave"
            assert "exiting (SIGTERM" in appended, appended[-2000:]
            assert "arrived with work in flight" not in appended
    finally:
        await rig.aclose()


# ---------------------------------------------------------------------------
# Our own senders: a deliberate stop is prompt, and says so
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stop_all_stops_the_idle_and_the_busy_session_promptly(
    headless_tui_env: Path,
) -> None:
    """A DELIBERATE stop still ends a busy session, immediately and by its socket.

    This is the behaviour the ladder exists for, and the change must not cost
    it: ``lop stop`` on a session mid-turn ends that session now. What the
    receiver's drain protects is a signal from OUTSIDE (an unnamed sweep), not
    the operator's own kill switch — the socket rung is the deliberate path and
    it stays prompt.

    Both sessions are in the same ``--all`` run so the receipts are compared: the
    idle one and the busy one are both ``socket``, and NO signal is sent for
    either. If the ladder had escalated, the runtime log would carry the
    signal-path exit line.
    """
    config = headless_tui_env
    rig = _Rig(config)
    try:
        with bounded(180, "signal drain: deliberate stop --all"):
            rig.seed_and_spawn("drainidle1")
            idle_directory = rig.directories["drainidle1"]
            rig.seed_and_spawn("drainbusy1")
            await _wait_record(config, "drainidle1")
            await rig.park("drainbusy1")
            await _wait_record(config, "drainbusy1", busy=True)
            # THE BOOT HALF OF THE PAIR (review round 2, MINOR-3): both live
            # runtimes wrote ``sessions/<id>/runtime-run.json`` at construction,
            # which is the key ``info.collect._stored_lines`` fences a stored row
            # on. Observed while they are live, so a missing boot write cannot
            # hide behind the clean exit that removes the marker below.
            for session_id in ("drainidle1", "drainbusy1"):
                assert journal.read_run_record(rig.directories[session_id]) is not None, session_id
            log_before = len(_runtime_log(config))

            started = time.monotonic()
            outcomes = await control.stop_all(timeout_s=10.0, own_pid=None, _root=config)
            elapsed = time.monotonic() - started

            by_session = {outcome.session_id: outcome for outcome in outcomes}
            report = {"outcomes": [(o.session_id, o.method, o.line) for o in outcomes]}
            assert set(by_session) == {"drainidle1", "drainbusy1"}, report
            assert by_session["drainidle1"].method == "socket", report
            assert by_session["drainbusy1"].method == "socket", report
            # Prompt: the graceful op acks and the process leaves; nothing here
            # may wait on a drain bound.
            assert elapsed < 30.0, f"a deliberate stop took {elapsed:.1f}s: {report}"
            appended = _runtime_log(config)[log_before:]
            assert "exiting (SIGTERM" not in appended, "the deliberate path must not signal"

            # The parked turn was ended deliberately, so it must NOT read as an
            # involuntary cut-off — the one misclassification the taxonomy calls
            # worse than the bug it fixes.
            causes = _cut_off_causes(rig.directories["drainbusy1"])
            assert causes == [], causes
            assert TURN_COMPLETED not in _transcript(rig.directories["drainbusy1"])
            assert idle_directory.exists()
            # AND THE amain HALF (review round 2, MINOR-3): the socket rung is
            # handled in the trigger loop, not in ``_clean_exit``, so the only
            # path that can prove the caller's ``requested=True`` and the marker
            # clear is a real ``lop stop``. Both sessions must carry an exit
            # record naming the socket stop as the user's own act, with no run
            # marker left beside it — the exact pair a listing reads.
            for session_id in ("drainidle1", "drainbusy1"):
                record = journal.read_exit_record(rig.directories[session_id])
                assert record is not None, session_id
                assert record.reason == "socket-stop", (session_id, record.reason)
                assert record.requested is True, (session_id, record)
                assert journal.read_run_record(rig.directories[session_id]) is None, session_id
    finally:
        await rig.aclose()


# ---------------------------------------------------------------------------
# A frozen runtime: skipped while it is mid-turn, killed if it never answers
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_frozen_runtime_mid_turn_is_reported_and_never_signalled(
    headless_tui_env: Path,
) -> None:
    """The skip, on the shape it exists for: alive, silent, mid-turn.

    A SIGSTOPped runtime cannot answer its socket, so rung 1 gets no ack and the
    ladder reaches its signal rungs — which is where the new work check runs. The
    record says a turn is in flight, so the ladder declines to signal and reports
    the skip instead. Asserted: the pid is untouched, the record is still
    published, and the runtime log carries no signal-path exit line for it.

    Then SIGCONT, and the one thing this cell deliberately does NOT claim: the
    frozen runtime stops anyway, because rung 1 had already ASKED it to (its stop
    frame was sitting in the socket buffer) and a deliberate stop request stays
    valid. What that half pins is the classification — the turn is ended as the
    user's own stop, never as an involuntary ``runtime-shutdown`` — because a
    skip that later fired a signal would have been recorded as a cut-off, and
    mislabelling a requested stop as an error is the mistake this taxonomy calls
    worse than the bug it fixes.
    """
    config = headless_tui_env
    rig = _Rig(config)
    try:
        with bounded(300, "signal drain: frozen runtime mid-turn"):
            rig.seed_and_spawn("drainfrozen")
            directory = rig.directories["drainfrozen"]
            await rig.park("drainfrozen")
            record = await _wait_record(config, "drainfrozen", busy=True)
            child = rig.children["drainfrozen"]
            log_before = len(_runtime_log(config))

            os.kill(child.pid, signal.SIGSTOP)
            try:
                outcome = await control.stop_session(
                    record, timeout_s=2.0, force=False, _root=config
                )
                assert outcome.method == "busy", outcome.line
                assert "turn is in flight" in outcome.line
                assert "--force" in outcome.line
                # Nothing was signalled, and nothing was resolved: the target is
                # exactly as it was. ``poll()`` rather than ``os.kill(pid, 0)``:
                # a child this test spawned stays a ZOMBIE after it exits, and a
                # zombie answers signal 0 forever — the probe would say "alive"
                # for a process that had long since gone.
                assert child.poll() is None, "a skipped target is left untouched"
                assert _record_for(config, "drainfrozen") is not None
                assert child.poll() is None
                appended = _runtime_log(config)[log_before:]
                assert "exiting (SIGTERM" not in appended, appended[-2000:]
            finally:
                os.kill(child.pid, signal.SIGCONT)

            # The request it was already given lands once it can run, and it is
            # classified as the deliberate stop it is.
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline and child.poll() is None:
                await asyncio.sleep(0.25)
            assert child.poll() is not None, "the deliberate request never landed"
            assert child.returncode == 0
            causes = _cut_off_causes(directory)
            assert causes == [], causes
            appended = _runtime_log(config)[log_before:]
            assert "exiting (SIGTERM" not in appended, "no signal may be sent for a skip"
            assert "exiting (socket-stop" in appended, appended[-2000:]
    finally:
        await rig.aclose()


@pytest.mark.asyncio
async def test_a_frozen_runtime_that_never_answers_still_dies_at_the_bound(
    headless_tui_env: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wedged runtime must not become unkillable — and the bound is honoured.

    Two facts in one cell, because they are two halves of the same invariant:

    * At the receiver's drain bound after the forced stop began, the process is
      STILL ALIVE. That is the observable form of the ladder's escalation being
      longer than the receiver's drain window: an escalating ladder cannot
      SIGKILL a runtime that is finishing a turn, because it does not fire
      inside that window at all.
    * It is gone by the grace's end, reported as ``sigkill``. A process that
      never answers still dies; the fix buys patience, not immortality.

    ``--force`` is required for this shape and is not a shortcut: a record whose
    heartbeat is still fresh cannot be identity-proven while its socket is
    silent (the ladder refuses, and that refusal is asserted first), so the
    operator's explicit opt-in is what admits the signal.

    TIMING SCALING: production constants (``SIGNAL_DRAIN_S = 120.0``,
    ``SIGTERM_GRACE_S = 150.0``) are pinned verbatim up front, and the live
    escalation test scales both bounds proportionally (3.0 s drain, 7.0 s
    grace) so CI exercises the exact same SIGSTOP -> refusal -> forced-SIGTERM
    -> post-drain SIGKILL sequence in ~10 s instead of sleeping 155 s.
    """
    # Pin production defaults before scaling the test-local bounds.
    assert SIGNAL_DRAIN_S == 120.0
    assert control.SIGTERM_GRACE_S == 150.0
    assert control.SIGTERM_GRACE_S > SIGNAL_DRAIN_S

    scaled_drain_s = 3.0
    scaled_grace_s = 7.0
    monkeypatch.setattr(control, "SIGTERM_GRACE_S", scaled_grace_s)

    config = headless_tui_env
    rig = _Rig(config)
    try:
        with bounded(120, "signal drain: wedged runtime dies at the bound"):
            # An IDLE frozen runtime: a busy one is skipped by design (the cell
            # above), and what this cell is about is a target that never answers.
            rig.directories["drainwedged"] = _seed(config, "drainwedged")
            rig.children["drainwedged"] = _spawn_with_drain_bound(
                config, "drainwedged", scaled_drain_s
            )
            record = await _wait_record(config, "drainwedged")
            child = rig.children["drainwedged"]

            os.kill(child.pid, signal.SIGSTOP)
            try:
                refused = await control.stop_session(
                    record, timeout_s=2.0, force=False, _root=config
                )
                assert refused.method == "refused", refused.line
                assert "not answering its socket" in refused.line

                started = time.monotonic()
                task = asyncio.ensure_future(
                    control.stop_session(record, timeout_s=2.0, force=True, _root=config)
                )
                # The escalation must not land inside the receiver's drain
                # window. Sampled slightly after it, so the assertion cannot be
                # satisfied by a ladder that fired a moment too early.
                await asyncio.sleep(scaled_drain_s + 1.0)
                assert (
                    child.poll() is None
                ), "the ladder escalated inside the receiver's drain bound"

                outcome = await asyncio.wait_for(task, timeout=60)
                elapsed = time.monotonic() - started
            finally:
                os.kill(child.pid, signal.SIGCONT)

            with capsys.disabled():
                print(
                    "\n=== wedged runtime: the ladder's bound ==="
                    f"\nscaled_drain_s={scaled_drain_s}s "
                    f"SIGTERM_GRACE_S={control.SIGTERM_GRACE_S}s"
                    f"\nelapsed to SIGKILL={elapsed:.1f}s method={outcome.method}"
                    f"\nlive at the drain bound: {scaled_drain_s}s"
                )
            assert outcome.method == "sigkill", outcome.line
            # ``poll()`` reaps and answers; it is what turns "the pid is gone"
            # into a fact rather than a zombie the OS is still holding.
            assert child.poll() is not None, "a wedged runtime must still die"
            assert elapsed >= scaled_drain_s, f"killed after {elapsed:.1f}s: {outcome.line}"
            assert elapsed <= control.SIGTERM_GRACE_S + 25.0, outcome.line
    finally:
        await rig.aclose()


# ---------------------------------------------------------------------------
# The rotation path: a new build at the next boundary, not a kill
# ---------------------------------------------------------------------------


def _install_marker(prefix: Path, ref: str, version: str) -> None:
    """One ``.lop-source`` marker, the shape ``lop-update`` writes last."""
    (prefix / ".lop-source").write_text(f"{ref} {version}\n", encoding="utf-8")


#: A child that lowers ``SIGNAL_DRAIN_S`` before running the production entry
#: point, so one cell can cross the bound inside the harness's budget.
#:
#: ``SIGNAL_DRAIN_S`` is read by the runtime when the drain starts, so patching
#: the module attribute before ``main()`` is enough — and it keeps the knob in
#: the TEST, where it belongs, rather than adding an env override to shipped
#: code for the convenience of one cell.
#:
#: WHY IT IS NEEDED: the mock provider caps a turn at 60 s (``_mock_bash_sleep``)
#: and the shipped bound is 120 s, so the crossover — a turn that outlives the
#: bound — could only be established by READING the constant rather than by
#: running it (Q2, PR #1141). A 3 s bound against a 60 s turn runs the same
#: crossover for real, and the 2026-10-01 fix is what flipped its meaning: the
#: old code disposed at 3 s, and the progress gate must keep the turn to its
#: own end (``test_a_turn_that_outlives_the_bound_rides_through``).
_DRAIN_BOUND_DRIVER = """
import sys

from local_operator.session.runtime import process

process.SIGNAL_DRAIN_S = float(sys.argv[1])
raise SystemExit(process.main())
"""


def _spawn_with_drain_bound(config_dir: Path, session_id: str, bound_s: float) -> CapturedChild:
    """``_spawn``'s environment, a driver instead of ``-m``, and a short bound.

    A ``CapturedChild`` like every other runtime here, so a failing drain-bound
    child leaves the same bounded stderr evidence and ``_Rig.children`` stays
    honestly typed; ``_Rig.aclose`` stops its capture via ``shutdown_evidence``.
    """
    return CapturedChild(
        [sys.executable, "-c", _DRAIN_BOUND_DRIVER, str(bound_s)],
        config=config_dir,
        env=_child_env(config_dir, session_id),
    )


def _leaving_of(config_dir: Path, session_id: str) -> str:
    """What the operator's OWN listing says this session is doing.

    Through ``info.collect.session_rows`` — the builder behind both
    ``lop sessions --json`` and the human table — rather than through the record
    directly: the record is the source, and the claim under test is that the
    fact REACHES the surface a person reads (U2, PR #1141).
    """
    from local_operator.info.collect import session_rows

    for row in session_rows(config_dir):
        if row["session_id"] == session_id:
            return str(row.get("leaving") or "")
    return ""


@pytest.mark.asyncio
async def test_refresh_moves_the_idle_stale_runtime_and_queues_the_busy_one(
    headless_tui_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``lop refresh``: what moved, and what is still busy — end to end.

    Both runtimes boot on OLD; the marker is flipped to NEW while they are
    running (what ``lop-update`` does last). The idle one is asked and leaves at
    once; the busy one is asked, answers ``busy``, and keeps working — its turn
    completes, and it retires by itself afterwards because the reaper's own
    refresh branch fires the moment it is idle. Nothing is signalled at any
    point, which is asserted from the runtime log (the signal path writes its
    own exit line).

    ``LOP_BUILD_STAGGER_S`` is raised so the idle runtime's OWN reaper cannot
    retire it inside the assertion window before the ask lands: this cell is
    about the command's path, and the reaper's has its own e2e file
    (``test_runtime_refresh_e2e``).
    """
    config = headless_tui_env
    prefix = tmp_path / "prefix"
    prefix.mkdir()
    _install_marker(prefix, "46a4e9b1234567", "v0.54.46")
    env = {
        "LOP_BUILD_PREFIX": str(prefix),
        "LOP_BUILD_SETTLE_S": "0.5",
        # Wide enough that the idle runtime's own reaper does not beat the
        # explicit ``refresh_all`` ask at t=1.0 s, yet bounded so the busy
        # runtime retires promptly after its turn finishes.
        "LOP_BUILD_STAGGER_S": "20",
    }
    # The rig spawns real runtime children on the ``test``/mock hosting and ends
    # their turns; gated so a completion cannot banner from this cell (the
    # shared constant, so this file cannot disagree with the other builders
    # about which switches it means).
    env.update(NO_NOTIFY_ENV)
    rig = _Rig(config)
    try:
        with bounded(300, "signal drain: refresh reports moved and busy"):
            rig.seed_and_spawn("drainrotidle", **env)
            rig.seed_and_spawn("drainrotbusy", **env)
            await _wait_record(config, "drainrotidle")
            await rig.park("drainrotbusy")
            await _wait_record(config, "drainrotbusy", busy=True)

            log_before = len(_runtime_log(config))
            # The flip: this is what "the build on disk has moved" means.
            _install_marker(prefix, "f4a70b991234567", "v0.54.49")
            await asyncio.sleep(1.0)  # past BUILD_SETTLE_S: the move is whole

            outcomes = await control.refresh_all(timeout_s=10.0, own_pid=None, _root=config)
            by_session = {outcome.session_id: outcome for outcome in outcomes}
            report = {"outcomes": [(o.session_id, o.method, o.line) for o in outcomes]}
            assert by_session["drainrotidle"].method == "moved", report
            assert by_session["drainrotbusy"].method == "busy", report
            assert "turn in flight" in by_session["drainrotbusy"].line
            # Every method here is settled for the caller: one is leaving, the
            # other will leave by itself. Neither is the partial case.
            assert all(
                outcome.method in control.REFRESH_SETTLED_METHODS for outcome in outcomes
            ), report
            summary = control.summarize_refresh(outcomes)
            # Singular count, singular possessive (D3, PR #1141): this line read
            # "1 will move when their turn ends" before this round.
            assert "1 retiring now" in summary and "1 will move when its turn ends" in summary

            # The idle one really left, at its own boundary, without a signal.
            idle = rig.children["drainrotidle"]
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and idle.poll() is None:
                await asyncio.sleep(0.1)
            assert idle.poll() is not None, "the idle stale runtime was asked and did not leave"
            assert idle.returncode == 0

            # The busy one kept working: its turn completed and it was never
            # signalled.
            busy_directory = rig.directories["drainrotbusy"]
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if TURN_COMPLETED in _transcript(busy_directory):
                    break
                await asyncio.sleep(0.25)
            assert TURN_COMPLETED in _transcript(
                busy_directory
            ), "a queued move must not cost the turn that queued it"
            assert _cut_off_causes(busy_directory) == []
            appended = _runtime_log(config)[log_before:]
            assert "exiting (SIGTERM" not in appended, appended[-2000:]
            assert "retiring" in appended, "the rotation announces; it does not just exit"

            # And the busy one retires on its own once it is idle — the queued
            # move lands (its own stagger is up to 30 s).
            busy = rig.children["drainrotbusy"]
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline and busy.poll() is None:
                await asyncio.sleep(0.25)
            assert busy.poll() is not None, "a queued move never landed"
            assert busy.returncode == 0
    finally:
        await rig.aclose()


# ---------------------------------------------------------------------------
# The drain is visible, and the operator's stop respects it (U1 + U2)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_signalled_runtime_publishes_its_pending_exit_and_keeps_its_turn(
    headless_tui_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """U1 and U2 on the real surface: the drain is readable, and a stop honour
    it.

    THE GAP THIS CLOSES, end to end. Between the signal and the exit a runtime
    works on for up to ``SIGNAL_DRAIN_S``, and before this change nothing said
    so: the listing called it ``live``, ``lop refresh`` called it "a turn in
    flight", and the only witness was ``runtime.log``. An operator who then
    reached for the deliberate stop cut the very turn the signal had asked the
    runtime to finish — a destructive remedy that looked safe precisely because
    the state was invisible (U1/U2, PR #1141).

    Asserted in order, on one real runtime: signing it publishes its pending
    exit on the RECORD and in the operator's ROW within a second; a plain
    ``stop_session`` against it REFUSES (and is the reason the turn survives);
    the turn then completes on its own and the runtime leaves at its boundary
    with nothing cut off.
    """
    from local_operator.info.collect import session_rows
    from local_operator.session.runtime.types import LEAVING_ON_SIGNAL

    config = headless_tui_env
    rig = _Rig(config)
    try:
        with bounded(300, "signal drain: the pending exit is visible and a stop respects it"):
            rig.seed_and_spawn("drainvis01")
            directory = rig.directories["drainvis01"]
            await rig.park("drainvis01")
            record = await _wait_record(config, "drainvis01", busy=True)
            # BEFORE the signal the field says nothing: it is about the pending
            # exit, not about work — an ordinary busy runtime must not be
            # relabelled.
            assert record.leaving == "", record.leaving
            assert _leaving_of(config, "drainvis01") == ""
            assert all(row["leaving"] == "" for row in session_rows(config)), session_rows(config)
            log_before = len(_runtime_log(config))

            # THE FRAME THE APP PAINTS FROM, heard on the real wire (D6): the
            # trigger's own words travel WITH the drain, because the app's notice
            # is a sentence about the trigger and ``draining`` alone cannot say
            # which one committed it — which is how a SIGTERM mid-turn came to be
            # told it was switching to a newer build. Registered before the
            # signal, on the production viewer the cell already parked.
            heard: list[str] = []
            rig.viewers["drainvis01"].set_drain_callback(heard.append)

            # A sanctioned arrival: the marker the ladder stages, written here because
            # this cell drives the signal directly instead of going through it.
            _stage_sanction(config, "drainvis01", directory)

            started = time.monotonic()
            os.kill(rig.children["drainvis01"].pid, signal.SIGTERM)

            # THE VISIBILITY: the record the fleet row is built from, and the
            # row itself, carry it while the turn is still running.
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and _leaving_of(config, "drainvis01") == "":
                await asyncio.sleep(0.1)
            published = _leaving_of(config, "drainvis01")
            assert published == LEAVING_ON_SIGNAL, published
            assert rig.children["drainvis01"].poll() is None, "the drain is a wait, not a death"

            # The same words reached the viewer's frame, which is the half the
            # app's sentence is chosen from (D6).
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and not heard:
                await asyncio.sleep(0.1)
            assert heard == [LEAVING_ON_SIGNAL], heard

            # MAJOR-2 (agent review round 4; design round 4, D10): the refusal a
            # SIGNALLED runtime hands an admission must not be the build story.
            # ``prompt`` refuses for the whole of any drain and ``begin_drain``
            # latches from the signal arm too, so the gate is reachable while this
            # runtime is still alive and still finishing its turn — by any
            # admission that does not ride the running turn. ``prompt_and_wait``
            # is that op: a loop, a second viewer, a supervisor or a CLI caller
            # uses it, and an interactive composer's mid-turn text does not (it
            # steers). Asserted against the RECORD read one line above, so the two
            # surfaces of this one drain are compared in the same breath.
            from local_operator.session.errors import RuntimeRetiring

            with pytest.raises(RuntimeRetiring) as refused:
                await asyncio.wait_for(
                    rig.viewers["drainvis01"].prompt_and_wait("a message sent mid-drain"),
                    timeout=30,
                )
            refusal = refused.value
            with capsys.disabled():
                print(
                    f"\n=== the refusal this signalled runtime hands an admission ===\n"
                    f"record:  {published}\n"
                    f"refusal: {refusal}"
                )
            assert refusal.HEAD == RuntimeRetiring.HEAD_SIGNALLED, refusal.HEAD
            assert "newer build" not in str(refusal), str(refusal)
            # AND THE TAIL IS THE CARRIED ONE, not the plain "send it again once
            # the session is running again". A signalled runtime spools an
            # owner's prompt exactly as a build drain does (the spool is not
            # build-specific — only the sentence about the DEPARTURE is), so
            # ``prompt_and_wait`` sees the spool receipt and answers with the
            # deferral it established: the message is on the spool and runs when
            # this session next runs. Asking for a re-send here would invite the
            # duplicate the admission identity exists to prevent. The assertion
            # this cell was written for — that a SIGNALLED runtime is never
            # handed the build story — is the line above.
            # ...and on a SIGNALLED departure the queued tail is the conditional
            # one: the spool row is durable, but no successor is owed, so the
            # sentence may not promise a future this departure does not establish
            # (agent review round 2, NIT-1).
            assert refusal.TAIL == RuntimeRetiring.TAIL_QUEUED_OTHER, refusal.TAIL
            # And nothing was cut by the refusal: the turn is still the one the
            # signal asked this runtime to finish.
            assert rig.children["drainvis01"].poll() is None, "a refusal signals nothing"

            # THE OPERATOR'S NEXT MOVE: a plain stop must refuse and say what
            # insisting would cost, rather than cut the turn.
            target = _record_for(config, "drainvis01")
            assert target is not None
            assert target.leaving == LEAVING_ON_SIGNAL, "the record carries it too"
            outcome = await control.stop_session(target, timeout_s=3.0, _root=config)
            with capsys.disabled():
                print(
                    f"\n=== stop against a draining runtime ===\n{outcome.method}: {outcome.line}"
                )
            assert outcome.method == "draining", outcome.line
            # The refusal quotes the RECORD's own phrase rather than composing a
            # trigger-specific sentence: a build-replaced drain reaches this same
            # branch, and "was signalled" would be false for it (PR #1108
            # reconciliation, U8/U9).
            assert target.leaving in outcome.line and "--force" in outcome.line
            assert outcome.method in control.LEFT_ALONE_METHODS
            assert rig.children["drainvis01"].poll() is None, "a refusal signals nothing"

            # THE TURN SURVIVES the whole thing and the runtime leaves by its
            # own boundary: this is the property the refusal exists to protect,
            # and it is the exact opposite of the U1 repro (which recorded
            # ``interrupted``/``user-stop`` and no completion).
            code = rig.children["drainvis01"].wait(timeout=PARK_S + 90)
            elapsed = time.monotonic() - started
            appended = _runtime_log(config)[log_before:]
            with capsys.disabled():
                print(
                    f"exit={code} after {elapsed:.1f}s (parked {PARK_S}s)\n"
                    f"completed={TURN_COMPLETED in _transcript(directory)} "
                    f"cut_offs={_cut_off_causes(directory)}"
                )
            assert code == 0
            assert TURN_COMPLETED in _transcript(directory), "the turn did not survive"
            assert _cut_off_causes(directory) == []
            # ONE signal and no second one: the ladder under test signalled
            # nobody (the refusal is what happened), so the drain's own line
            # appears exactly once. A repeat signal logs its own line.
            assert appended.count("arrived with work in flight") == 1, appended[-3000:]
            assert "drain bound" not in appended, "the turn had to be waited out, not cut"
    finally:
        await rig.aclose()


# ---------------------------------------------------------------------------
# The bound is CROSSED: a working turn outlives it, and rides through
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_turn_that_outlives_the_bound_rides_through(
    headless_tui_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The wave-C regression, BY EXECUTION: crossing the bound no longer cuts.

    Wave C (2026-10-01): an install-adjacent SIGTERM reached unattached fleet
    sessions holding long turns, and ``SIGNAL_DRAIN_S`` — a WALL-CLOCK bound on
    the whole wait — disposed each one mid-turn ~120 s after the signal (the
    gap between the signal and the ``disposed`` rows IS the bound). The fix
    makes the bound a bound on SILENCE: a turn that keeps making progress is
    never cut by it, however far past it the turn runs, and it leaves at its
    own boundary. This cell crosses the bound for real — a 3 s bound under a
    real 60 s turn parked in the real tool, one signal, the viewer detached
    (the wave-C shape) — and asserts the turn COMPLETES, the runtime leaves
    cleanly after it, and the reaping exit's own line never appears.

    The reap half of the new rule — nothing moving and no step executing —
    cannot be reached from THIS park shape: a batch open in the real tool is
    exactly the state the fix spares. It is pinned two ways elsewhere: at unit
    level, by
    ``test_signal_drain.py::test_a_turn_with_no_progress_and_no_step_is_reaped_at_the_bound``
    — and end to end by the journal suite's SIGTERM cell, whose turn hangs on
    the mock's ``[hang]`` parent request, the one shape the bound still
    disposes.
    """
    config = headless_tui_env
    bound_s = 3.0
    rig = _Rig(config)
    try:
        with bounded(240, "signal drain: a turn outliving the bound rides through"):
            session_id = "drainbound01"
            rig.directories[session_id] = _seed(config, session_id)
            rig.children[session_id] = _spawn_with_drain_bound(config, session_id, bound_s)
            directory = rig.directories[session_id]
            viewer = await rig.park(session_id)
            record = await _wait_record(config, session_id, busy=True)
            assert record.busy is True
            # THE WAVE-C SHAPE: the turn runs UNATTACHED. A viewer leaving does
            # not touch the turn — that is the survival rule this lane exists
            # for — and the drain must not need one watching.
            rig.viewers.pop(session_id, None)
            await viewer.dispose()
            # A sanctioned arrival, so what this cell measures is the BOUND rather
            # than the gate (an unstaged signal is refused and starts no drain).
            _stage_sanction(config, session_id, directory)
            log_before = len(_runtime_log(config))

            started = time.monotonic()
            os.kill(rig.children[session_id].pid, signal.SIGTERM)
            code = rig.children[session_id].wait(timeout=PARK_S + 90)
            elapsed = time.monotonic() - started
            appended = _runtime_log(config)[log_before:]

            with capsys.disabled():
                print(
                    "\n=== the drain bound, injected ===\n"
                    f"bound={bound_s}s park={PARK_S}s exit={code} elapsed={elapsed:.1f}s\n"
                    f"completed={TURN_COMPLETED in _transcript(directory)} "
                    f"cut_offs={_cut_off_causes(directory)}\n"
                    f"{appended[-1200:]}"
                )
            # THE SIGNAL TOOK THE DRAIN PATH, not the idle fast branch: the
            # commit line is what proves the turn was waited on.
            assert "arrived with work in flight" in appended, appended[-3000:]
            # THE TURN DECIDED, not the bound: it ran to its end well past the
            # injected 3 s, and the runtime left by itself afterwards.
            assert (
                elapsed >= PARK_S * 0.8
            ), f"the runtime left after {elapsed:.1f}s — the bound cut a working turn"
            assert code == 0, appended[-2000:]
            assert TURN_COMPLETED in _transcript(directory), "the turn did not survive"
            assert _cut_off_causes(directory) == [], "a cut-off was journaled for a saved turn"
            # The reap's own sentence must not appear for a turn that kept
            # progressing — the same assertion the pending-exit cell makes.
            assert "drain bound" not in appended, appended[-3000:]

    finally:
        await rig.aclose()


# ---------------------------------------------------------------------------
# Stop attribution: the receipt a REAL runtime writes at signal arrival
# ---------------------------------------------------------------------------
#
# The 2026-09-30 18:14 and 20:00 waves left victims with no record of the signal
# that took them. These cells deliver a real SIGTERM to a real runtime and read the
# artifact it leaves (``runtime-signal.json``): the signal's name and number, that no
# stop was staged for it, who sent it (named on Darwin, where
# ``local_operator.siginfo`` arms its sensor; unavailable elsewhere), and the run
# key. No cell signals a process this file did not spawn.


def _receipt(directory: Path) -> dict[str, Any] | None:
    return registry.read_signal_receipt(directory)


# pid -> (monotonic at which the run record was seen, monotonic at which SIGTERM was
# sent). Written by ``_send_sigterm_noted`` and read ONLY by the timeout evidence: it
# answers "was the signal sent in a boot window right after the record appeared?"
# without touching any assertion. Keyed by pid because the evidence formatter already
# receives the child.
_SIGTERM_TIMING: dict[int, tuple[float, float]] = {}


def _send_sigterm_noted(child: subprocess.Popen[bytes], session_id: str) -> None:
    """``os.kill(child.pid, SIGTERM)`` plus a monotonic note for the evidence.

    The record-seen stamp comes from ``_wait_record`` (when it returned), not from
    this call site; with no stamp the send time stands in so the delta reads 0.
    """
    sent = time.monotonic()
    _SIGTERM_TIMING[child.pid] = (_RECORD_SEEN_AT.get(session_id, sent), sent)
    os.kill(child.pid, signal.SIGTERM)


def _decode_sigmask(raw: str, signum: int) -> str:
    """yes/no for ``signum`` in a hex signal mask as printed by ps or /proc."""
    try:
        return "yes" if (int(raw.strip(), 16) >> (signum - 1)) & 1 else "no"
    except ValueError:
        return f"unparseable({raw!r})"


def _run_ps(columns: str, pid: int) -> tuple[list[str] | None, str]:
    """``ps -o <columns> -p pid`` -> (whitespace fields, "") or (None, reason)."""
    try:
        out = subprocess.run(
            ["ps", "-o", columns, "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=3,
        )
    except Exception as error:  # noqa: BLE001 - diagnostics must never mask the timeout
        return None, f"ps failed: {error!r}"
    fields = out.stdout.split()
    if out.returncode == 0 and fields:
        return fields, ""
    return None, f"ps rc={out.returncode} out={out.stdout.strip()!r} err={out.stderr.strip()!r}"


def _signal_disposition(pid: int, signum: int = signal.SIGTERM) -> str:
    """The child's pending/blocked(/ignored/caught) state for ``signum``; never raises.

    macOS ``/bin/ps`` has ``pending`` and ``blocked`` but NO ``ignored``/``caught``
    keywords (asking for them exits rc=1), so there it reports the two it has and says
    so. Linux reads /proc/<pid>/status (SigPnd/SigBlk/SigIgn/SigCgt). Every probe is
    bounded to 3 s. Anything else yields ``unavailable: <reason>``.
    """
    reasons: list[str] = []
    if sys.platform == "darwin":
        fields, why = _run_ps("pid=,pending=,blocked=", pid)
        if fields is not None and len(fields) >= 3:
            # Measured on macOS: ps reports 0 for both even for a child that blocked
            # SIGTERM with pthread_sigmask and had it raised at itself (the fields are
            # process-level, the mask is per-thread). A nonzero value is evidence; a
            # zero is NOT, and the line says so rather than asserting "no".
            def cell(raw: str) -> str:
                verdict = _decode_sigmask(raw, signum)
                return (
                    verdict
                    if verdict != "no"
                    else "no (ps shows 0 even when blocked: not evidence)"
                )

            return (
                f"ps masks pending={fields[1]} blocked={fields[2]}; SIGTERM: "
                f"pending={cell(fields[1])}, blocked={cell(fields[2])}; "
                "ignored/caught: not exposed by macOS ps"
            )
        reasons.append(why or f"ps gave {fields!r}")
    else:
        try:
            lines = Path(f"/proc/{pid}/status").read_text().splitlines()
            keys = {
                "SigPnd": "pending",
                "SigBlk": "blocked",
                "SigIgn": "ignored",
                "SigCgt": "caught",
            }
            found = {
                keys[k]: v.strip() for k, _, v in (ln.partition(":") for ln in lines) if k in keys
            }
            if len(found) == 4:
                return f"/proc masks {found}; SIGTERM: " + ", ".join(
                    f"{n}={_decode_sigmask(found[n], signum)}" for n in keys.values()
                )
            reasons.append(f"/proc/{pid}/status lacked Sig* lines")
        except Exception as error:  # noqa: BLE001
            reasons.append(f"/proc failed: {error!r}")
    return "unavailable: " + "; ".join(reasons)


def _cpu_samples(pid: int, gap: float = 0.5) -> str:
    """State letter + cumulative CPU time, sampled twice ``gap`` s apart; never raises.

    Rising CPU in state R is a spinning loop; flat CPU in S is an idle one. Total
    cost is ~gap + two bounded ps calls (<= 3 s each, well inside the 5 s budget
    because a healthy ps returns in milliseconds).
    """
    samples: list[str] = []
    for index in range(2):
        if index:
            time.sleep(gap)
        fields, why = _run_ps("stat=,time=", pid)
        samples.append(" ".join(fields) if fields else f"unavailable ({why})")
    return f"ps stat/time t0={samples[0]!r} t+{gap}s={samples[1]!r}"


def _receipt_timeout_evidence(
    what: str,
    directory: Path,
    child: subprocess.Popen[bytes] | None,
    config: Path | None,
) -> str:
    """Name WHICH of three indistinguishable causes a receipt/refusal timeout was.

    WHY: ``test_an_idle_runtime_leaves_a_receipt_for_an_unsanctioned_sigterm``
    failed once on hosted CI only (tui-e2e macos-latest shard 0, run 41713767368)
    with a bare "no refusal record appeared"; it passed 20/20 on a dev machine
    (10 serial, 10 under CPU hogs), so the cause is UNKNOWN. The refusal is
    written on the runtime's loop thread by ``signal_receipt._write``, which never
    raises (it logs "refusal receipt logged only" when the dir is missing, or warns
    on a write error), so a stalled loop, a silent write failure and a child that
    exited without writing all produced the same message.

    This runs ONLY on the timeout path, so the passing path is unchanged, and it
    never raises (every probe is bounded and caught): evidence must not mask the
    timeout. It is diagnostics, not a fix. The runtime's own ``logs/runtime.log``
    (shared by the config's runtimes) is reported here; rig teardown separately
    preserves the bounded stderr and stall-file tails of an abnormal child exit.
    """

    def listing(path: Path) -> str:
        try:
            names = sorted(os.listdir(path))
        except OSError as error:
            return f"  {path}: unreadable: {error!r}"
        rows = [f"  {path} ({len(names)} entries)"]
        for name in names[:30]:
            try:
                st = os.lstat(path / name)
                rows.append(f"    {name}  size={st.st_size}  mtime={st.st_mtime:.3f}")
            except OSError as error:
                rows.append(f"    {name}  lstat failed: {error!r}")
        if len(names) > 30:
            rows.append(f"    ... {len(names) - 30} more")
        return "\n".join(rows)

    sections = [f"{what} timed out; diagnostics follow (cause unknown, not a fix)"]
    try:
        if child is None:
            sections.append("child: not supplied")
        else:
            code = child.poll()
            if code is None:
                state = "alive (stayed up and wrote no record)"
            elif code < 0:
                # A negative code is death BY that signal: SIGTERM here means the
                # default action ran, i.e. no handler had taken the signal.
                try:
                    state = f"killed by signal {signal.Signals(-code).name} (returncode={code})"
                except ValueError:
                    state = f"killed by signal {-code} (returncode={code})"
            else:
                state = f"exited returncode={code} (left on its own without a record)"
            sections.append(f"child pid={child.pid}: {state}")
            if code is None:
                sections.append(f"signal disposition: {_signal_disposition(child.pid)}")
                sections.append(f"child cpu: {_cpu_samples(child.pid)}")
            # Stdio is DEVNULL for every rig child (see ``_spawn``), so there is no
            # child stderr/stdout to tail; runtime.log below is the only log.
            sections.append("child stdout/stderr: not captured (DEVNULL); see runtime.log tail")
            timing = _SIGTERM_TIMING.get(child.pid)
            if timing is None:
                sections.append("signal timing: not recorded for this child")
            else:
                sections.append(
                    f"signal timing: SIGTERM sent {timing[1] - timing[0]:.3f}s after the "
                    f"run record was seen; {time.monotonic() - timing[1]:.3f}s ago"
                )
    except Exception as error:  # noqa: BLE001 - diagnostics must never mask the timeout
        sections.append(f"child state unavailable: {error!r}")
    try:
        sections.append("=== directory listings ===\n" + listing(directory))
        sections.append(listing(directory.parent))
        for name in sorted(os.listdir(directory))[:30]:
            if "signal" in name or "refusal" in name or "receipt" in name:
                body = (directory / name).read_text(encoding="utf-8", errors="replace")
                sections.append(f"=== {name} (first 4000 chars) ===\n{body[:4000]}")
    except Exception as error:  # noqa: BLE001
        sections.append(f"signal files unavailable: {error!r}")
    if config is None:
        sections.append("runtime log: config not supplied")
    else:
        try:
            tail = "\n".join(_runtime_log(config).splitlines()[-40:])
            sections.append("=== runtime.log tail (40 lines, 8000 chars) ===\n" + tail[-8000:])
        except Exception as error:  # noqa: BLE001
            sections.append(f"runtime.log unavailable: {error!r}")
    return "\n".join(sections)


async def _wait_receipt(
    directory: Path,
    timeout: float = 90.0,
    child: subprocess.Popen[bytes] | None = None,
    config: Path | None = None,
    *,
    min_count: int = 1,
) -> dict[str, Any]:
    """Wait until a real runtime's receipt records at least ``min_count`` arrivals.

    GENEROUS BY CONSTRUCTION (QA round 1, Q2): the arrival is one small staged
    write on the runtime's own loop, but that loop may be seconds behind under
    fleet load, and a bound that is tighter than the work it waits on turns a
    correct product into a red cell. Measured flake at load >20 with a 30 s bound.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        found = _receipt(directory)
        if found is not None and found["count"] >= min_count:
            return found
        await asyncio.sleep(0.05)
    raise AssertionError(
        f"signal receipt did not reach count {min_count} in {directory}\n"
        + _receipt_timeout_evidence("signal receipt wait", directory, child, config)
    )


async def _wait_refusals(
    directory: Path,
    timeout: float = 30.0,
    child: subprocess.Popen[bytes] | None = None,
    config: Path | None = None,
) -> dict[str, Any]:
    """Wait for the refusal record a real runtime writes at an unsanctioned arrival.

    Its own file (``registry.SIGNAL_REFUSALS_NAME``), deliberately not the receipt:
    see R-9 in the design and ``registry``'s note on the terminal
    ``unclassified/receipt-no-signals`` state a signals-less receipt creates.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        found = registry.read_signal_refusals(directory)
        if found is not None:
            return found
        await asyncio.sleep(0.05)
    raise AssertionError(
        f"no refusal record appeared in {directory}\n"
        + _receipt_timeout_evidence("refusal wait", directory, child, config)
    )


# QUARANTINED on macOS only (Linux keeps running it): remove once the
# signal_drain/runtime-child native-crash family has a native backtrace and a fix.
@pytest.mark.skipif(
    sys.platform == "darwin",
    reason=(
        "QUARANTINED 2026-11-18 flaky-sweep ledger lopdev-E01 'signal_drain/runtime-child "
        "native-crash family (witnesses show no-refusal-record / sigterm-immediate "
        "assertions)': macOS tui-e2e shard 0 `no refusal record "
        "appeared` (#4235 gate job 135253225875); owner: lopdev E01 signal_drain "
        "owner; real fix needs a native backtrace of the runtime child; remove once "
        "the family has a native backtrace and a fix"
    ),
)
@pytest.mark.asyncio
async def test_an_idle_runtime_leaves_a_receipt_for_an_unsanctioned_sigterm(
    headless_tui_env: Path,
) -> None:
    config = headless_tui_env
    rig = _Rig(config)
    try:
        with bounded(90, "signal receipt: idle SIGTERM"):
            directory = rig.seed_and_spawn("rcptidle01")
            record = await _wait_record(config, "rcptidle01")
            _send_sigterm_noted(rig.children["rcptidle01"], "rcptidle01")
            refusal_doc = await _wait_refusals(
                directory, child=rig.children["rcptidle01"], config=config
            )
            refusal = refusal_doc["refusals"][0]
            assert refusal["disposition"] == "refused", refusal
            assert (refusal["name"], refusal["number"]) == ("SIGTERM", 15)
            assert refusal["sanction"] == "none"
            # THE SENDER IS STILL NAMED ON A REFUSAL (#3214 x the sanction gate): who TRIED
            # is the whole value of the siginfo sensor, and a refusal is the one place
            # nothing else (no marker, no ladder) says. ``process.amain`` arms the sensor
            # and the only process that signalled this runtime is THIS test, so the
            # refusal row must name our pid and uid. Where the sensor is not armed the
            # old, unnamed shape is the whole truth and is asserted byte-for-byte.
            sender = refusal["sender"]
            if siginfo.supported():
                assert sender["state"] == "known", sender
                assert sender["pid"] == os.getpid(), sender
                assert sender["uid"] == os.getuid(), sender
            else:
                assert sender == {
                    "state": "unavailable",
                    "reason": "no-siginfo",
                    "could_be": "same-uid-or-root",
                }, sender
            assert (refusal_doc["kind"], refusal_doc["session_id"]) == ("runtime", "rcptidle01")
            assert refusal_doc["pid"] == record.pid
            # THE SEPARATION IS THE CONTRACT: the REFUSAL has its own file, and the
            # signal receipt is not written at all — "a receipt exists" keeps meaning
            # "a signal reached this run", which is what the rescue lane reads (a
            # signals-less receipt would be terminal there: R-9).
            assert registry.read_signal_receipt(directory) is None
            # AND THE RUN IS STILL UP — the whole point of refusing.
            await asyncio.sleep(1.0)
            assert (
                rig.children["rcptidle01"].poll() is None
            ), "an unsanctioned SIGTERM ended an idle runtime"
            assert registry.read_stop_marker(directory) is None, "nothing staged a stop"
            # ... while the sanctioned stop still ends it, so nothing is stuck.
            _stage_sanction(config, "rcptidle01", directory)
            os.kill(rig.children["rcptidle01"].pid, signal.SIGTERM)
            assert rig.children["rcptidle01"].wait(timeout=30) == 0
    finally:
        await rig.aclose()


@pytest.mark.asyncio
async def test_a_runtime_signalled_mid_turn_writes_its_receipt_before_the_drain_ends(
    headless_tui_env: Path,
) -> None:
    """The receipt lands AT ARRIVAL: while the turn is still in flight, not at exit."""
    config = headless_tui_env
    rig = _Rig(config)
    try:
        with bounded(150, "signal receipt: SIGTERM mid-turn"):
            directory = rig.seed_and_spawn("rcptbusy01")
            await _wait_record(config, "rcptbusy01")
            await rig.park("rcptbusy01")
            await _wait_record(config, "rcptbusy01", busy=True)
            _stage_sanction(config, "rcptbusy01", directory)
            os.kill(rig.children["rcptbusy01"].pid, signal.SIGTERM)
            receipt = await _wait_receipt(
                directory, child=rig.children["rcptbusy01"], config=config
            )
            entry = receipt["signals"][0]
            assert entry["action"] == "drain" and entry["in_flight"] is True
            assert entry["sanction"] == "marker"
            assert rig.children["rcptbusy01"].poll() is None, "the drain must still be running"
            os.kill(rig.children["rcptbusy01"].pid, signal.SIGTERM)  # a repeat
            # The first receipt already exists; wait for the repeat to be published.
            again = await _wait_receipt(
                directory, child=rig.children["rcptbusy01"], config=config, min_count=2
            )
            assert again["count"] == 2
            assert again["signals"][-1]["action"] == "repeat-absorbed"
            # Capture is one-shot: never attribute a repeat to the first sender.
            if siginfo.supported():
                sender = again["signals"][0]["sender"]
                assert sender["state"] == "known", sender
                assert sender["pid"] == os.getpid(), sender
                assert sender["uid"] == os.getuid(), sender
            assert again["signals"][-1]["sender"] == {
                "state": "unavailable",
                "reason": "no-siginfo",
                "could_be": "same-uid-or-root",
            }
    finally:
        await rig.aclose()


@pytest.mark.asyncio
async def test_stop_all_leaves_one_sweep_and_markers_that_name_it(
    headless_tui_env: Path,
) -> None:
    from local_operator.session.runtime import stop_ledger

    config = headless_tui_env
    rig = _Rig(config)
    try:
        with bounded(120, "stop sweep ledger: stop_all"):
            for session_id in ("sweepe2e01", "sweepe2e02", "sweepe2e03"):
                rig.seed_and_spawn(session_id)
            for session_id in ("sweepe2e01", "sweepe2e02", "sweepe2e03"):
                await _wait_record(config, session_id)
            outcomes = await control.stop_all(
                timeout_s=10.0, own_pid=None, _root=config, _command="lop stop --all"
            )
            assert {o.method for o in outcomes} == {"socket"}
            rows = stop_ledger.read_sweeps(config)
            assert [r["phase"] for r in rows] == ["begin", "end"], rows
            assert len(rows[0]["targets"]) == 3 and len(rows[1]["outcomes"]) == 3
            for session_id in ("sweepe2e01", "sweepe2e02", "sweepe2e03"):
                marker = registry.read_stop_marker(rig.directories[session_id])
                assert marker is not None and marker["sweep_id"] == rows[0]["sweep_id"]
    finally:
        await rig.aclose()


# ---------------------------------------------------------------------------
# The sanction gate's two remaining acceptance criteria, on real processes:
# the ladder still stops a runtime, and SIGKILL is unrefusable
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_ladder_stop_still_ends_a_runtime(headless_tui_env: Path) -> None:
    """The ONE person-shaped stop still works, driven through the REAL ladder.

    ``control.stop_session`` stages a marker before every rung — that ordering is the
    reason the gate's key is the marker rather than the sender's identity. This cell
    does not name the rung: whatever the ladder picks must land, and the runtime must
    be gone afterwards with exit 0. An idle runtime is used deliberately, so the cell
    measures the stop path rather than the deliberate cut of a live turn (which the
    broadcast cell's sanctioned half already covers).
    """
    config = headless_tui_env
    rig = _Rig(config)
    try:
        with bounded(180, "sanction gate: the ladder still stops a runtime"):
            rig.seed_and_spawn("ladders001")
            record = await _wait_record(config, "ladders001")

            outcome = await control.stop_session(record, _root=config, timeout_s=120)

            assert outcome.pid == record.pid, outcome
            assert outcome.method in {"socket", "sigterm"}, outcome
            assert rig.children["ladders001"].wait(timeout=60) == 0
    finally:
        await rig.aclose()


@pytest.mark.asyncio
async def test_sigkill_still_ends_a_runtime_that_refused_a_sigterm(
    headless_tui_env: Path,
) -> None:
    """SIGKILL is unrefusable — the gate must never weaken the escape hatch.

    A refused SIGTERM is inert; the same process dies on SIGKILL, which is every
    ladder's last rung and ``lop stop --force``. There is no handler to route it
    through and there must not be one.
    """
    config = headless_tui_env
    rig = _Rig(config)
    try:
        with bounded(120, "sanction gate: SIGKILL still ends it"):
            directory = rig.seed_and_spawn("hardkill01")
            await _wait_record(config, "hardkill01")

            _send_sigterm_noted(rig.children["hardkill01"], "hardkill01")
            refusals = await _wait_refusals(
                directory, child=rig.children["hardkill01"], config=config
            )
            assert refusals["refusals"][0]["disposition"] == "refused"
            assert rig.children["hardkill01"].poll() is None, "the refusal did not hold"

            os.kill(rig.children["hardkill01"].pid, signal.SIGKILL)
            assert rig.children["hardkill01"].wait(timeout=30) == -signal.SIGKILL
    finally:
        await rig.aclose()


#: Boot latency the real-process reclaim cell forces BEFORE the runtime starts, so the
#: precondition "``ps`` etime and the runtime's own start differ by more than the
#: victim's 1.0 s tolerance" holds by construction on any machine, rather than only
#: on one slow enough to boot in 1.2 s.
_FORCED_BOOT_LATENCY_S = 1.8


@pytest.mark.asyncio
async def test_reclaims_sigterm_is_honoured_by_a_runtime_that_booted_slowly(
    headless_tui_env: Path,
) -> None:
    """R-1/Q1, on a REAL runtime: reclaim's own marker path must be covered.

    The first cut staged ``started_at = now - ps etime``. ``etime`` counts from
    ``exec`` while the runtime stamps its record after interpreter boot, imports and
    session construction (1.2-3 s), and the victim pairs only inside 1.0 s, so the
    sweep's SIGTERM was REFUSED and the orphan it exists to end stayed up (review
    measured 0 of 10, QA 0 of 21 live runtimes inside the tolerance).

    HOW THE PRECONDITION IS FORCED: the child is started through a wrapper that sleeps
    ``_FORCED_BOOT_LATENCY_S`` before running the production module, so exec -> record
    exceeds the tolerance whatever the host's speed. The cell then PROVES the old
    derivation would have missed (so it is discriminating, not decorative), stages the
    marker through reclaim's REAL ``_attestation_record`` + ``_attest_before_signal``
    from the real fleet read, sends the SIGTERM, and asserts the runtime honoured it:
    exit 0, a receipt with ``sanction: marker``, and no refusal on disk.
    """
    from local_operator.session.runtime import reclaim

    config = headless_tui_env
    session_id = "reclaimslow01"
    directory = _seed(config, session_id)
    env = _child_env(config, session_id)
    wrapper = (
        "import runpy, time; "
        f"time.sleep({_FORCED_BOOT_LATENCY_S}); "
        "runpy.run_module('local_operator.session.runtime.process', "
        "run_name='__main__', alter_sys=True)"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", wrapper],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        with bounded(150, "reclaim: marker from the published record is honoured"):
            record = await _wait_record(config, session_id)
            assert record.pid == child.pid

            etime = subprocess.run(
                ["ps", "-o", "etime=", "-p", str(child.pid)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            age_s = reclaim.etime_seconds(etime)
            old_key = time.time() - age_s
            assert abs(old_key - record.started_at) >= 1.0, (
                "precondition failed: the retired etime derivation would have been "
                f"covered anyway (delta {old_key - record.started_at:+.2f}s), so this "
                "cell would not discriminate"
            )

            item = reclaim.Verdict(
                process=reclaim.RuntimeProcess(
                    pid=child.pid,
                    parent_pid=os.getpid(),
                    age_s=float(age_s),
                    cpu_s=0.0,
                    command=f"{sys.executable} -m {reclaim.RUNTIME_MODULE}",
                ),
                config_root=str(config),
                session_id=session_id,
            )
            attestation = reclaim._attestation_record(item, reclaim.read_fleet(config))
            assert attestation is not None
            assert attestation.started_at == record.started_at, "the key was not the published one"
            reclaim._attest_before_signal(item, attestation)

            os.kill(child.pid, signal.SIGTERM)
            assert await asyncio.to_thread(child.wait, 120) == 0, "the sweep's SIGTERM was refused"
            assert registry.read_signal_refusals(directory) is None, "a sanctioned stop was refused"
            receipt = _receipt(directory)
            assert receipt is not None and receipt["signals"][0]["sanction"] == "marker", receipt
    finally:
        if child.poll() is None:
            _reap(child, config)


class _FakeChild:
    """Stands in for ``CapturedChild`` where only its pid and lifecycle matter.

    Mirrors the slice of ``CapturedChild``'s interface ``_Rig.aclose`` reads —
    ``poll`` and ``shutdown_evidence`` — so a fake child can pass through
    teardown. It owns no stderr pipe, so like a cleanly exited real child it has
    no evidence to report; calls are counted so a test can prove teardown asked.
    """

    pid = 424242

    def __init__(self) -> None:
        self.evidence_calls = 0

    def poll(self) -> int | None:
        return None

    def shutdown_evidence(self, artifacts: Path | None = None) -> str:
        self.evidence_calls += 1
        return ""


def _fake_ps(monkeypatch: pytest.MonkeyPatch, answers: dict[str, list[Any]]) -> None:
    """Fake ``subprocess.run`` keyed by the ``-o`` column list; each call pops one answer.

    An answer is stdout text (rc 0), an ``int`` return code (rc!=0, no output) or an
    exception instance to raise.
    """

    def fake_run(*args: Any, **kwargs: Any) -> Any:
        columns = args[0][2]
        answer = answers[columns].pop(0)
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, int):
            return subprocess.CompletedProcess(args[0], answer, stdout="", stderr="bad keyword")
        return subprocess.CompletedProcess(args[0], 0, stdout=answer, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)


def test_receipt_timeout_evidence_renders_macos_ps_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """macOS: pending/blocked from the 3-column ps, ignored/caught flagged as not exposed.

    The ps lines are copied from a real ``ps -o pid=,pending=,blocked= -p $$`` and
    ``ps -o stat=,time=`` on macOS; ``blocked`` = 0x4000 is SIGTERM blocked.
    """
    directory = tmp_path / "session"
    directory.mkdir()
    child: Any = _FakeChild()
    now = time.monotonic()
    _SIGTERM_TIMING[child.pid] = (now - 0.25, now)
    monkeypatch.setattr(sys, "platform", "darwin")
    _fake_ps(
        monkeypatch,
        {
            "pid=,pending=,blocked=": ["424242        0     4000\n"],
            "stat=,time=": ["Rs     0:00.03\n", "Rs     0:00.91\n"],
        },
    )
    text = _receipt_timeout_evidence("refusal wait", directory, child, tmp_path)
    assert "alive (stayed up and wrote no record)" in text
    assert "pending=no (ps shows 0 even when blocked: not evidence), blocked=yes;" in text
    assert "ignored/caught: not exposed by macOS ps" in text
    assert "t0='Rs 0:00.03'" in text and "'Rs 0:00.91'" in text
    assert "child stdout/stderr: not captured (DEVNULL)" in text
    assert "SIGTERM sent 0.250s after the run record was seen" in text
    _SIGTERM_TIMING.pop(child.pid, None)


def test_signal_disposition_linux_reads_proc_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Linux: all four masks come from /proc/<pid>/status (0x4000 = SIGTERM caught)."""
    status = (
        "Name:\tx\nSigPnd:\t0000000000000000\nSigBlk:\t0000000000000000\n"
        "SigIgn:\t0000000000000000\nSigCgt:\t0000000000004000\n"
    )
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: status)
    assert "SIGTERM: pending=no, blocked=no, ignored=no, caught=yes" in _signal_disposition(1)


def test_receipt_timeout_evidence_degrades_on_partial_and_total_probe_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing probe becomes ``unavailable`` text per field; nothing raises."""
    directory = tmp_path / "session"
    directory.mkdir()
    child: Any = _FakeChild()
    monkeypatch.setattr(sys, "platform", "darwin")
    # Partial: disposition ps works, first cpu sample fails (rc=1), second works.
    _fake_ps(
        monkeypatch,
        {
            "pid=,pending=,blocked=": ["424242        0        0\n"],
            "stat=,time=": [1, "S      0:00.03\n"],
        },
    )
    text = _receipt_timeout_evidence("refusal wait", directory, child, tmp_path)
    assert "pending=no (ps shows 0" in text
    assert 't0="unavailable (ps rc=1' in text and "'S 0:00.03'" in text
    assert "signal timing: not recorded for this child" in text
    # Total: every ps raises.
    _fake_ps(
        monkeypatch,
        {
            "pid=,pending=,blocked=": [subprocess.TimeoutExpired("ps", 3)],
            "stat=,time=": [OSError("x"), OSError("y")],
        },
    )
    degraded = _receipt_timeout_evidence("refusal wait", directory, child, None)
    assert "signal disposition: unavailable: ps failed" in degraded
    assert "unavailable (ps failed" in degraded


def test_sigterm_timing_uses_record_seen_stamp_and_is_cleared_for_reused_pids(
    tmp_path: Path,
) -> None:
    """record->send delta comes from ``_wait_record``'s stamp; a reaped pid's entry goes."""
    sent: list[int] = []
    real_kill = os.kill
    try:
        os.kill = lambda pid, sig: sent.append(pid)  # type: ignore[assignment]
        child: Any = _FakeChild()
        child.poll = lambda: 0  # already exited: aclose must not try to reap a fake
        _RECORD_SEEN_AT["sess"] = time.monotonic() - 2.0
        _send_sigterm_noted(child, "sess")
    finally:
        os.kill = real_kill
    seen, at = _SIGTERM_TIMING[child.pid]
    assert sent == [child.pid] and 1.9 < at - seen < 2.5

    async def run() -> None:
        rig = _Rig.__new__(_Rig)
        rig.viewers, rig.children, rig.config = {}, {"sess": child}, tmp_path
        await rig.aclose()

    asyncio.run(run())
    assert child.pid not in _SIGTERM_TIMING and "sess" not in _RECORD_SEEN_AT
    # Teardown consulted the child's shutdown witness exactly once.
    assert child.evidence_calls == 1
