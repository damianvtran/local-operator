"""The drain's progress bound: bound the hold by the WORK MOVING, not by time.

``_drain_for`` is right that a build drain must not be bounded by a clock of
its own — it promises that the turn in flight FINISHES, and a bound on time
would cut a turn merely for being long. That promise is only as good as the
work's willingness to finish, and ``is_busy()`` counts two things that can hold
for hours: a gate parked on a user's answer and a lane parked behind a child
process. Measured on the reporting host (2026-09-18, pid 70950, session
8c13a003dc6d, 0.59.7): a stale-build drain latched at 20:32:29 and two hours
later the session still refused every prompt, reporting ``state=wedged`` with
three subagent lanes stalled behind a bash child that had been running 23
minutes. The runtime holds the transcript lease for the whole of that hold, so
no successor can be engaged: not a slow handover, no handover.

What is pinned here is the backstop that ends that state, and — at least as
importantly — what it must NOT do:

* it fires only after ``BUILD_DRAIN_PROGRESS_S`` with no movement at ANY of the
  layers ``_work_motion`` reads (turn footprint, subagent roster generation, job
  rows, spool) — and, since the operator's own eight-hour incident, also after
  ``BUILD_DRAIN_DWELL_S`` of HOLDING whatever the work reports, because a lane
  that keeps stepping resets the movement clock forever and the drain then holds
  for the runtime's whole life. The two bounds are ordered and asserted apart: a
  moving hold past the staleness bound is still held (up to the dwell), and the
  dwell is what ends it;
* the clock is reset by WORK, never by liveness: a viewer attached, a
  ``is_streaming`` flag held True or a reaper tick that keeps ticking is not
  movement, and the incident's runtime reported all three for the two hours it
  was stuck;
* the bound does NOT end the runtime: it abandons the handover, releases the
  latch so the session takes work again, re-admits whatever the departure queued,
  and keeps serving the work in flight — a build move never cuts a turn (the
  operator's rule, and the behaviour this file was rewritten for). It publishes NO
  FAILURE (operator ask, 2026-10-15): the departure stays committed and lands at
  the first idle instant, so the runtime is healthy and an error-like notice here
  was the false alarm busy sessions showed. The window arm keeps publishing
  (``test_update_window.py``), which is the split;

Fakes in the style of ``test_process_build_bound.py``, with the four motion
signals on the session double so each can be moved on its own.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from local_operator import buildwatch
from local_operator import update as update_mod
from local_operator.session.runtime import process as child_mod
from local_operator.session.runtime.process import _Drain, _drain_for, _reaper
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.session.runtime.types import (
    BUILD_DRAIN_DWELL_S,
    BUILD_DRAIN_PROGRESS_S,
    LEAVING_FOR_BUILD,
)
from local_operator.tools import builtin
from local_operator.update import BuildStamp

BOUND = BUILD_DRAIN_PROGRESS_S

#: The dwell (``types.BUILD_DRAIN_DWELL_S``): the bound that ends a handover whose
#: work KEEPS reporting. Imported rather than re-typed, so the tests below move with
#: the constant the runtime reads.
DWELL = BUILD_DRAIN_DWELL_S

#: The pair the reporting host's install spanned, as ``test_process_build_bound``
#: uses: a runtime that booted on OLD while the install on disk is NEW.
OLD = BuildStamp(version="0.59.7", source_ref="7fe8b1005")
NEW = BuildStamp(version="0.59.8", source_ref="dec7933a6")

#: The clock's start instant. Arbitrary and far from zero, so a bug that mixed
#: the injected clock up with ``time.monotonic`` would show as a held drain
#: rather than as a coincidence.
T0 = 1000.0


class FakeEntry:
    def __init__(self, entry_id: str) -> None:
        self.id = entry_id
        self.ts = 1.0


class FakeTranscript:
    """The two reads ``_work_motion`` makes: the newest row per kind, and where
    the spool lives."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._latest: dict[str, FakeEntry] = {}

    def latest_entry(self, entry_type: str) -> FakeEntry | None:
        return self._latest.get(entry_type)

    def land(self, entry_type: str, entry_id: str) -> None:
        self._latest[entry_type] = FakeEntry(entry_id)


class FakeJob:
    """A job row, with the two fields that separate a working job from a live id.

    ``output_seq``/``latest_details`` are the real ``AsyncJob`` fields
    (``harness/jobs.py``): the first is the live-output offset ``append_output``
    counts up, the second carries the child relay's activity string. A double that
    omitted them would make every job look silent and quietly delete the signal
    this file exists to pin.
    """

    def __init__(self, job_id: str, status: str = "running") -> None:
        self.id = job_id
        self.status = status
        self.output_seq = 0
        self.latest_details: dict[str, Any] = {}


class FakeJobs:
    def __init__(self) -> None:
        self.rows: list[FakeJob] = []

    def list(self) -> list[FakeJob]:
        return list(self.rows)


class FakeSession:
    """The four motion signals, mute until a test moves one of them."""

    def __init__(self, directory: Path) -> None:
        self.transcript = FakeTranscript(directory)
        self.jobs = FakeJobs()
        self._subagent_roster_generation = 0
        #: Held True by the incident's own shape: the session reported
        #: ``is_streaming`` for two hours with its work stopped.
        self.is_streaming = True
        self.session_id = "0" * 12
        self.handed_wakes = 0

    async def hand_wakes_to_successor(self) -> int:
        self.handed_wakes += 1
        return 0


class FakeJournal:
    def __init__(self) -> None:
        self.exits: list[str] = []

    def note_exit(self, cause: str) -> None:
        self.exits.append(cause)


class FakeHandle:
    def __init__(self, session: FakeSession, *, busy: bool = True, viewers: int = 0) -> None:
        self._session = session
        self._busy = busy
        self._viewers = viewers
        self._turn_journal = FakeJournal()
        self.disposed = False
        self.denials = 0
        self.drains = 0
        self.releases = 0
        # THE LATCH IS THE PRODUCTION HANDLE'S, under the names it writes itself
        # (``_draining`` and the retiring cause it latches), because
        # ``begin_drain``/``end_drain`` below call that handle's own methods.
        self._draining = False
        self._retiring_cause = ""
        self._retiring_detail = ""
        self._disposing = False
        self.update_failed = ""
        self.drain_cause = ""
        self.retired = False
        self.retire_cause = ""
        self.retire_detail = ""

    def is_busy(self) -> bool:
        return self._busy

    def next_wake_due_at(self) -> int | None:
        return None

    def may_refresh(self) -> str:
        return "busy" if self._busy else ""

    def attach_clients(self) -> int:
        return self._viewers

    def begin_drain(self, cause: str, detail: str = "") -> bool:
        """The PRODUCTION latch, called through, with this rig's own counters beside it.

        ``ServingSessionHandle.begin_drain`` is what decides whether the latch closes
        (``_disposing``, and the wake divert) and the only thing that writes the state
        the arm consults, so it is CALLED rather than modelled: a double that
        re-implemented it would keep these cells green while the production handle
        stopped latching at all. ``drains`` and ``drain_cause`` are this rig's
        bookkeeping, for cells that assert how many times the latch moved.
        """
        latched = ServingSessionHandle.begin_drain(
            cast("ServingSessionHandle", self), cause, detail
        )
        if latched:
            self.drains += 1
            self.drain_cause = cause
        return latched

    def end_drain(self) -> bool:
        """The PRODUCTION release, for :meth:`begin_drain`'s own reason — called, not
        modelled, so ``releases`` counts productions releases rather than this
        double's idea of one.
        """
        released = ServingSessionHandle.end_drain(cast("ServingSessionHandle", self))
        if released:
            self.releases += 1
        return released

    @property
    def draining(self) -> bool:
        """The production latch's own field, under the name this file's cells read."""
        return self._draining

    def note_update_failed(self, pair: str, bound: float = 0.0) -> None:
        self.update_failed = pair

    def begin_retire(self, cause: str, detail: str = "") -> bool:
        if self.may_refresh():
            return False
        self.retired = True
        self.retire_cause = cause
        self.retire_detail = detail
        return True

    def _deny_pending_gates(self) -> None:
        self.denials += 1

    async def dispose(self) -> None:
        self.disposed = True


class FakeRuntime:
    def __init__(self, *, boot: BuildStamp | None = None) -> None:
        self._boot_build = boot
        self.closed = False
        self.retiring: list[tuple[str, str, bool, str]] = []
        self.failures: list[tuple[str, float]] = []

    async def announce_retiring(
        self, reason: str, *, to: str = "", draining: bool = False, leaving: str = ""
    ) -> None:
        self.retiring.append((reason, to, draining, leaving))

    async def note_update_failed(self, pair: str, bound: float = 0.0) -> None:
        self.failures.append((pair, bound))

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def rig(tmp_path: Path) -> SimpleNamespace:
    """One latched build drain over a handle whose work never moves by itself."""
    session = FakeSession(tmp_path)
    (tmp_path / "inbox.jsonl").write_text("", encoding="utf-8")
    handle = FakeHandle(session)
    runtime = FakeRuntime(boot=OLD)
    drain = _Drain(
        detail="the runtime declined to hand over 3x (0.59.7 -> 0.59.8)",
        to=NEW.label(),
        reason="retiring for " + NEW.label(),
        stagger_until=0.0,
        boot=OLD,
    )
    return SimpleNamespace(
        session=session,
        handle=handle,
        runtime=runtime,
        drain=drain,
        stop=asyncio.Event(),
        dir=tmp_path,
    )


def _land_a_tool_boundary(rig: SimpleNamespace, n: int = 1) -> None:
    rig.session.transcript.land("message", f"row-{n}")


def _bump_the_roster(rig: SimpleNamespace) -> None:
    rig.session._subagent_roster_generation += 1


def _settle_a_job(rig: SimpleNamespace) -> None:
    rig.session.jobs.rows.append(FakeJob(f"job-{len(rig.session.jobs.rows)}"))


def _print_from_a_job(rig: SimpleNamespace, chunk: int = 64) -> None:
    """A job's live output growing: what ``append_output`` does as chunks arrive.

    The LAST row, because a test that settles a job first then prints is modelling
    the ordinary shape — a job that has started WORKING, not one that has just been
    admitted.
    """
    if not rig.session.jobs.rows:
        _settle_a_job(rig)
    rig.session.jobs.rows[-1].output_seq += chunk


def _report_from_a_lane(rig: SimpleNamespace, progress: str = "responding") -> None:
    """A lane's activity string moving: written by the child's own relay."""
    if not rig.session.jobs.rows:
        _settle_a_job(rig)
    rig.session.jobs.rows[-1].latest_details = {"progress": progress}


def _spool_a_message(rig: SimpleNamespace) -> None:
    with (rig.dir / "inbox.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"text": "hello"}\n')


async def _tick(rig: SimpleNamespace, at: float) -> bool:
    return await _drain_for(rig.drain, rig.handle, rig.runtime, rig.stop, now=at)


async def _wait_for(predicate: Any, timeout: float = 5.0) -> bool:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return False


@pytest.fixture
def disk(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Control the build stamp on disk, as ``test_process_build_bound`` does."""
    state: dict[str, Any] = {"build": NEW, "age": 999.0}
    monkeypatch.setattr(update_mod, "installed_build", lambda *_a, **_k: state["build"])
    monkeypatch.setattr(update_mod, "disk_build", lambda *_a, **_k: state["build"])
    monkeypatch.setattr(update_mod, "build_marker_age_s", lambda *_a, **_k: state["age"])
    for name in ("LOP_BUILD_SETTLE_S", "LOP_BUILD_STAGGER_S", "LOP_SESSION_GRACE_S"):
        monkeypatch.delenv(name, raising=False)
    return state


# -- the backstop -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_drain_whose_work_stops_moving_ABANDONS_the_move(
    rig, caplog: pytest.LogCaptureFixture
) -> None:
    """THE PINNING TEST, and its subject is the operator's rule about build moves.

    A busy runtime whose work reports nothing for the bound used to be released BY
    FORCE: the parked gates denied, the wakes handed to a successor, the record
    re-published and the process gone with ``runtime-overdue`` as the cause — a turn
    the operator was still running, cut so that a build could land. That is the
    behaviour this cell now forbids, and every assertion below is one of its parts,
    inverted deliberately:

    * the tick does NOT retire (False), and nothing is disposed or stopped;
    * the gate is NOT denied and the wakes are NOT handed over: the turn keeps its
      tools and a successor is not coming;
    * the LATCH IS RELEASED, so a runtime that keeps serving can take work again —
      the property that makes "abandon" different from "hold forever";
    * NOTHING IS PUBLISHED AS A FAILURE, and this is the operator's ask of 2026-10-15
      superseding the earlier requirement that this arm report one: the departure is
      still committed (the drain object stays, so it lands at the first idle instant)
      and the runtime is healthy, so an error-like notice was a FALSE ALARM. The
      record's ordinary build phrase is the whole account;
    * the phrase the record carries stays the ordinary build one, because a departure
      that did not happen may not wear a departure's words.

    The bound is still honoured, which is the half that must NOT change: one second
    short of it the drain is still holding.
    """
    # The rig builds the drain object directly, so the production latch is taken here
    # instead (``_commit_to_leaving`` does it): the abandon's subject is a LATCHED
    # drain, and without this the release would have nothing to release.
    rig.handle.begin_drain(rig.drain.cause, rig.drain.detail)
    assert await _tick(rig, T0) is False, "a fresh drain holds: its work may still be finishing"
    assert rig.runtime.retiring == []
    assert (
        await _tick(rig, T0 + BOUND - 1) is False
    ), "one second short of the bound is not the bound"
    assert not rig.stop.is_set() and not rig.handle.disposed

    with caplog.at_level(logging.WARNING, logger="local_operator.session.runtime.process"):
        assert (
            await _tick(rig, T0 + BOUND) is False
        ), "the bound retired a runtime whose turn was still in flight"
    # THE ARM THAT FIRES FIRST CARRIES THE PID TOO (QA round 1, Q-5): the dwell line got
    # it in round 1's fix, and a pid-filtered scan of a shared, rotated runtime log
    # returned nothing for THIS arm — the one an operator meets most often, since it is
    # the bound 15 minutes of silence reaches.
    assert "no movement" in caplog.text and "ABANDONING the handover" in caplog.text, caplog.text
    assert str(os.getpid()) in caplog.text, (
        "the staleness abandon line has to name the process, like every other latch and "
        "exit line in this module: " + caplog.text
    )
    assert rig.handle.releases == 1, "the drain latch was never released"
    assert rig.handle.draining is False, "the handle still believes it is leaving"
    assert not rig.stop.is_set(), "the process must keep serving, not stop"
    assert rig.handle.disposed is False, "a runtime that keeps its build is never disposed"
    assert rig.handle.denials == 0, "nothing is denied: the parked gate keeps its turn"
    assert rig.session.handed_wakes == 0, "the wakes belong to no successor here"
    assert rig.handle._turn_journal.exits == [], "no exit was journalled"
    assert rig.drain.progress is not None and rig.drain.progress.abandoned is True
    # THE OPERATOR'S ASK (2026-10-15), and the assertion that used to stand here is
    # its inverse — `failures[0][0] == NEW.label()` and `failures[0][1] == BOUND` —
    # which the drain rung no longer satisfies: a departure this arm abandons keeps
    # its commitment (`LEAVING_FOR_BUILD` stays, the departure lands at the first
    # idle instant), so the runtime is healthy and publishing a failure here is the
    # false alarm busy sessions showed. The window arm is the negative control
    # (`test_update_window.py`), and the discriminator lives in
    # `test_drain_progress_bound.py`.
    assert rig.runtime.failures == [], (
        "the drain rung published a failure for a runtime that is healthy and still "
        "committed to the newer build: operator ask, 2026-10-15"
    )
    assert rig.handle.update_failed == "", (
        "the handle remembered the pair, which is the WINDOW rung's memo for not burning "
        "its bound twice — here it would stop the retry the drain rung owes"
    )
    assert [
        leaving for _r, _t, _d, leaving in rig.runtime.retiring
    ] == [], "an abandoned handover announced a departure it did not take"


@pytest.mark.asyncio
async def test_a_landed_tool_boundary_resets_the_clock(rig) -> None:
    """A turn that is DOING something lands a transcript row per completed
    boundary — the same event the drain's own prompt queue subscribes to."""
    assert await _tick(rig, T0) is False
    _land_a_tool_boundary(rig, 2)
    assert await _tick(rig, T0 + BOUND - 1) is False
    assert rig.runtime.retiring == []
    # THE DISCRIMINATING ASSERTION (agent review round 1, MAJOR-1). A return value
    # cannot carry this claim any more: without a reset the drain ABANDONS at the
    # later tick just as surely as with one, so `is False` + `abandoned is True`
    # there is satisfied by a clock that never moved. What this cell is about is the
    # clock itself, so it asserts the clock: the movement was OBSERVED at this tick,
    # i.e. this is the instant the bound is now measured from. Delete the reset and
    # ``moved_at`` stays at the latch's ``T0`` and this fails.
    assert rig.drain.progress is not None and rig.drain.progress.moved_at == pytest.approx(
        T0 + BOUND - 1
    ), (
        "the movement was never observed, so the bound is being measured from the latch: "
        "this cell would pass with a drain clock that never advances"
    )
    assert (
        rig.drain.progress.abandoned is False
    ), "the bound expired before the movement was observed, so nothing was reset"
    assert await _tick(rig, T0 + BOUND - 1 + BOUND) is False
    assert (
        rig.drain.progress is not None and rig.drain.progress.abandoned is True
    ), "the bound was never reached, so this cell says nothing about what resets it"


@pytest.mark.asyncio
async def test_a_lane_step_resets_the_clock(rig) -> None:
    """The roster generation is the one LANE-level signal that reaches the
    parent: a lane's every completed assistant message bumps it, while its
    parent's own transcript stays frozen for the whole lane."""
    assert await _tick(rig, T0) is False
    _bump_the_roster(rig)
    assert await _tick(rig, T0 + BOUND - 1) is False
    assert rig.runtime.retiring == []
    # THE DISCRIMINATING ASSERTION (agent review round 1, MAJOR-1). A return value
    # cannot carry this claim any more: without a reset the drain ABANDONS at the
    # later tick just as surely as with one, so `is False` + `abandoned is True`
    # there is satisfied by a clock that never moved. What this cell is about is the
    # clock itself, so it asserts the clock: the movement was OBSERVED at this tick,
    # i.e. this is the instant the bound is now measured from. Delete the reset and
    # ``moved_at`` stays at the latch's ``T0`` and this fails.
    assert rig.drain.progress is not None and rig.drain.progress.moved_at == pytest.approx(
        T0 + BOUND - 1
    ), (
        "the movement was never observed, so the bound is being measured from the latch: "
        "this cell would pass with a drain clock that never advances"
    )
    assert (
        rig.drain.progress.abandoned is False
    ), "the bound expired before the movement was observed, so nothing was reset"
    assert await _tick(rig, T0 + BOUND - 1 + BOUND) is False
    assert (
        rig.drain.progress is not None and rig.drain.progress.abandoned is True
    ), "the bound was never reached, so this cell says nothing about what resets it"


@pytest.mark.asyncio
async def test_a_settling_job_resets_the_clock(rig) -> None:
    """A job row changing — a bash job settling, a queued one admitted, a lane
    opening or closing. Read as rows rather than as a count, so one lane ending
    as another starts is visible."""
    assert await _tick(rig, T0) is False
    _settle_a_job(rig)
    assert await _tick(rig, T0 + BOUND - 1) is False
    assert rig.runtime.retiring == []
    # THE DISCRIMINATING ASSERTION (agent review round 1, MAJOR-1). A return value
    # cannot carry this claim any more: without a reset the drain ABANDONS at the
    # later tick just as surely as with one, so `is False` + `abandoned is True`
    # there is satisfied by a clock that never moved. What this cell is about is the
    # clock itself, so it asserts the clock: the movement was OBSERVED at this tick,
    # i.e. this is the instant the bound is now measured from. Delete the reset and
    # ``moved_at`` stays at the latch's ``T0`` and this fails.
    assert rig.drain.progress is not None and rig.drain.progress.moved_at == pytest.approx(
        T0 + BOUND - 1
    ), (
        "the movement was never observed, so the bound is being measured from the latch: "
        "this cell would pass with a drain clock that never advances"
    )
    assert (
        rig.drain.progress.abandoned is False
    ), "the bound expired before the movement was observed, so nothing was reset"
    assert await _tick(rig, T0 + BOUND - 1 + BOUND) is False
    assert (
        rig.drain.progress is not None and rig.drain.progress.abandoned is True
    ), "the bound was never reached, so this cell says nothing about what resets it"


@pytest.mark.asyncio
async def test_a_job_that_is_printing_resets_the_clock(rig) -> None:
    """A job whose child is WRITING OUTPUT is work, and it moves the clock (R1).

    ``append_output`` advances the job's live-output offset as chunks arrive from
    the pipe reader, so a background build or a mirrored bash child that keeps
    printing separates from a child that is alive at 0.1% CPU having said nothing
    for the whole bound. The first cut of this backstop could not tell those two
    apart and force-cut both, which is the finding this signal answers.
    """
    assert await _tick(rig, T0) is False
    _settle_a_job(rig)
    assert await _tick(rig, T0 + 1) is False, "the row is seen here; the clock starts at it"

    _print_from_a_job(rig)
    # Observed at the NEXT tick, and measured from THERE: a hold longer than the
    # bound survives on printing alone, one tick at a time.
    assert await _tick(rig, T0 + BOUND - 1) is False
    assert rig.runtime.retiring == []
    # THE DISCRIMINATING ASSERTION (agent review round 1, MAJOR-1). A return value
    # cannot carry this claim any more: without a reset the drain ABANDONS at the
    # later tick just as surely as with one, so `is False` + `abandoned is True`
    # there is satisfied by a clock that never moved. What this cell is about is the
    # clock itself, so it asserts the clock: the movement was OBSERVED at this tick,
    # i.e. this is the instant the bound is now measured from. Delete the reset and
    # ``moved_at`` stays at the latch's ``T0`` and this fails.
    assert rig.drain.progress is not None and rig.drain.progress.moved_at == pytest.approx(
        T0 + BOUND - 1
    ), (
        "the movement was never observed, so the bound is being measured from the latch: "
        "this cell would pass with a drain clock that never advances"
    )
    assert (
        rig.drain.progress.abandoned is False
    ), "the bound expired before the movement was observed, so nothing was reset"
    assert await _tick(rig, T0 + BOUND - 1 + BOUND) is False
    assert (
        rig.drain.progress is not None and rig.drain.progress.abandoned is True
    ), "the bound was never reached, so this cell says nothing about what resets it"


@pytest.mark.asyncio
async def test_a_lane_reporting_activity_resets_the_clock(rig) -> None:
    """A lane's activity string is written by the CHILD's own event stream.

    ``report_progress`` -> ``latest_details[\"progress\"]`` is coarse next to a step
    boundary, but it is not a tick: it changes when the lane's relay sees its model
    call or message move, so a lane parked inside a silent tool is distinguishable
    from one that is responding.
    """
    assert await _tick(rig, T0) is False
    _settle_a_job(rig)
    assert await _tick(rig, T0 + 1) is False, "the row is seen here; the clock starts at it"

    _report_from_a_lane(rig)
    assert await _tick(rig, T0 + BOUND - 1) is False
    assert rig.runtime.retiring == []
    # THE DISCRIMINATING ASSERTION (agent review round 1, MAJOR-1). A return value
    # cannot carry this claim any more: without a reset the drain ABANDONS at the
    # later tick just as surely as with one, so `is False` + `abandoned is True`
    # there is satisfied by a clock that never moved. What this cell is about is the
    # clock itself, so it asserts the clock: the movement was OBSERVED at this tick,
    # i.e. this is the instant the bound is now measured from. Delete the reset and
    # ``moved_at`` stays at the latch's ``T0`` and this fails.
    assert rig.drain.progress is not None and rig.drain.progress.moved_at == pytest.approx(
        T0 + BOUND - 1
    ), (
        "the movement was never observed, so the bound is being measured from the latch: "
        "this cell would pass with a drain clock that never advances"
    )
    assert (
        rig.drain.progress.abandoned is False
    ), "the bound expired before the movement was observed, so nothing was reset"
    assert await _tick(rig, T0 + BOUND - 1 + BOUND) is False
    assert (
        rig.drain.progress is not None and rig.drain.progress.abandoned is True
    ), "the bound was never reached, so this cell says nothing about what resets it"


@pytest.mark.asyncio
async def test_a_job_row_that_never_changes_cannot_hold_the_drain_open(rig) -> None:
    """The other half of the same signal, and the half that must not be silent.

    A row is not movement; only a CHANGE to one is. A child that has died leaves
    its row's status, output offset and activity frozen, so a drain held behind it
    still reaches the bound and is released — the failure was the drain waiting for
    a predicate that never clears, and no new signal may reintroduce it by
    reporting a constant as if it were a heartbeat.
    """
    assert await _tick(rig, T0) is False
    _settle_a_job(rig)
    _print_from_a_job(rig)
    _report_from_a_lane(rig)
    assert await _tick(rig, T0 + 1) is False, "the whole footprint is seen here"
    # THE DISCRIMINATING ASSERTION (agent review round 1, MAJOR-1). A return value
    # cannot carry this claim any more: without a reset the drain ABANDONS at the
    # later tick just as surely as with one, so `is False` + `abandoned is True`
    # there is satisfied by a clock that never moved. What this cell is about is the
    # clock itself, so it asserts the clock: the movement was OBSERVED at this tick,
    # i.e. this is the instant the bound is now measured from. Delete the reset and
    # ``moved_at`` stays at the latch's ``T0`` and this fails.
    assert rig.drain.progress is not None and rig.drain.progress.moved_at == pytest.approx(
        T0 + 1
    ), (
        "the footprint change was never observed, so the bound is being measured from the "
        "latch: this cell would pass with a drain clock that never advances"
    )
    assert rig.drain.progress.abandoned is False

    assert await _tick(rig, T0 + 1 + BOUND) is False
    assert (
        rig.drain.progress is not None and rig.drain.progress.abandoned is True
    ), "a frozen job row held the drain past its bound"
    assert rig.handle.denials == 0, "a frozen row is no reason to deny anyone's tool"


@pytest.mark.asyncio
async def test_every_probe_reads_a_field_the_real_classes_still_have() -> None:
    """R4's second half: the doubles must not be the ONLY source of these shapes.

    Every signal ``_work_motion`` reads is read through ``getattr(..., default)`` so
    that an unreadable probe cannot stop a drain — which means a RENAME on the real
    class freezes that probe for ever while every test in this file stays green: the
    doubles carry the old name, and the clock silently loses a signal. The pin is
    therefore against the REAL classes: model fields by name, methods and properties
    by ``hasattr``, and ``Session``'s own instance attributes by parsing its source
    for ``self.<name> =`` — a plain ``hasattr(Session, name)`` excludes exactly the
    names whose absence caused this class of bug, which is why
    ``tests/unit/session/test_remote_registries.py`` parses the source for the same
    reason.
    """
    import inspect
    import re

    from local_operator.harness.jobs import AsyncJob, AsyncJobManager
    from local_operator.session.session import Session
    from local_operator.session.transcript import Transcript

    job_fields = set(getattr(AsyncJob, "__fields__", {}))
    assert {
        "id",
        "status",
        "output_seq",
        "latest_details",
    } <= job_fields, (
        f"_job_footprint reads fields AsyncJob no longer declares: {sorted(job_fields)}"
    )
    assert hasattr(AsyncJobManager, "list"), "the job-row probe would report no jobs at all"
    assert hasattr(Transcript, "latest_entry"), "the transcript probe would freeze"
    assert hasattr(Session, "transcript"), "the transcript probe would report nothing"
    assigned = set(
        re.findall(r"^\s+self\.([a-z_][a-z_0-9]*)\s*(?:[:=])", inspect.getsource(Session), re.M)
    )
    assert {
        "jobs",
        "_subagent_roster_generation",
    } <= assigned, "Session no longer assigns the two attributes the job and lane probes read"


@pytest.mark.asyncio
async def test_the_abandon_publishes_no_failure_and_brands_no_cut_off(rig) -> None:
    """What a successor and a reader can learn about a handover that did not happen.

    THIS CELL USED TO PIN THE EXIT'S PROVENANCE (a journal row carrying
    ``BUILD_DRAIN_OVERDUE_CAUSE`` and a cut-off note carrying the why-now re-read at
    the exit). Both are gone with the cut they described, and their absence is now
    the assertion: a runtime that keeps serving must not hand a successor a cut-off
    note for a turn nobody cut, and must not journal an exit it did not take.

    IT ALSO USED TO PIN THE PUBLISHED FAILURE — the pair and the bound under
    ``UPDATE_FAILED_CAUSE`` — and THAT inverse is now the assertion (operator ask,
    2026-10-15): this arm's departure stays committed (the drain object remains, so it
    lands at the first idle instant), which makes the runtime healthy and a published
    failure a false alarm. What a reader gets instead is the ``LEAVING_FOR_BUILD``
    phrase the record keeps, asserted on the abandon cells above.
    """
    rig.handle.begin_drain(rig.drain.cause, rig.drain.detail)
    assert await _tick(rig, T0) is False
    assert await _tick(rig, T0 + BOUND) is False
    assert rig.runtime.failures == [], (
        "the drain rung published a failure for a departure it still commits to: "
        "operator ask, 2026-10-15"
    )
    assert rig.handle._turn_journal.exits == [], "a runtime that kept serving journalled an exit"
    assert (
        getattr(rig.handle, "_retiring_cause", "") == ""
    ), "a cut-off note was branded for a turn that was never cut"


@pytest.mark.asyncio
async def test_a_spooled_message_resets_the_clock(rig) -> None:
    """The one reset an OUTSIDE actor can drive: a peer message or a fired wake
    reaching the draining runtime and being preserved for its successor."""
    assert await _tick(rig, T0) is False
    _spool_a_message(rig)
    assert await _tick(rig, T0 + BOUND - 1) is False
    assert rig.runtime.retiring == []
    # THE DISCRIMINATING ASSERTION (agent review round 1, MAJOR-1). A return value
    # cannot carry this claim any more: without a reset the drain ABANDONS at the
    # later tick just as surely as with one, so `is False` + `abandoned is True`
    # there is satisfied by a clock that never moved. What this cell is about is the
    # clock itself, so it asserts the clock: the movement was OBSERVED at this tick,
    # i.e. this is the instant the bound is now measured from. Delete the reset and
    # ``moved_at`` stays at the latch's ``T0`` and this fails.
    assert rig.drain.progress is not None and rig.drain.progress.moved_at == pytest.approx(
        T0 + BOUND - 1
    ), (
        "the movement was never observed, so the bound is being measured from the latch: "
        "this cell would pass with a drain clock that never advances"
    )
    assert (
        rig.drain.progress.abandoned is False
    ), "the bound expired before the movement was observed, so nothing was reset"
    assert await _tick(rig, T0 + BOUND - 1 + BOUND) is False
    assert (
        rig.drain.progress is not None and rig.drain.progress.abandoned is True
    ), "the bound was never reached, so this cell says nothing about what resets it"


@pytest.mark.asyncio
async def test_a_raising_readmission_still_releases_the_latch(
    rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WHAT THE DRAIN ARM STILL OWES once the re-admission raises.

    ``_keep_loaded_build`` used to publish the failure BEFORE the spooled work came
    back in (QA round 1, Q-2), and this cell pinned that ORDER: the reaper can exit a
    tick after a re-admission that ran real turns, so a publish written after it could
    be lost with the record.

    THE DRAIN ARM NO LONGER PUBLISHES ANYTHING (operator ask, 2026-10-15), so the order
    is not a property IT has any more. THE ORDER IS STILL PINNED, on the WINDOW arm —
    the only publisher left — by
    ``test_update_window.py::test_the_WINDOW_arm_publishes_BEFORE_the_re_admission``,
    which raises the re-admission and asserts the publish landed anyway. What this cell
    keeps is the shape the drain arm genuinely still has: the latch is released BEFORE
    either step, so an abandoned drain admits work again even when the re-admission
    itself fails, and a step-level raise from the re-admission still reaches the caller,
    so a later change that swallows it fails here rather than quietly hiding a lost spool.
    """
    rig.handle.begin_drain(rig.drain.cause, rig.drain.detail)
    assert await _tick(rig, T0) is False, "the drain takes its clock here"

    async def _raise_on_readmission(_handle: object) -> int:
        raise RuntimeError("the spooled work could not be brought back in")

    monkeypatch.setattr(child_mod, "_drain_inbox_into", _raise_on_readmission)

    with pytest.raises(RuntimeError):
        await _tick(rig, T0 + BOUND)

    assert (
        rig.drain.progress is not None and rig.drain.progress.abandoned is True
    ), "the staleness arm never ran, so this cell measured nothing"
    # The drain rung publishes NOTHING, raise or no raise: the inverse of this
    # assertion is what this cell pinned before the operator's ask of 2026-10-15.
    assert rig.runtime.failures == [], (
        "the drain rung published a failure although its departure is still committed "
        "and nothing failed: operator ask, 2026-10-15"
    )
    assert rig.handle.draining is False, (
        "the latch is released before either step runs, which is what makes this arm "
        "admit work again rather than the state it was abandoned from"
    )


@pytest.mark.asyncio
async def test_a_lane_stepping_holds_the_drain_past_the_staleness_bound(rig) -> None:
    """A hold that KEEPS MOVING is not cut by the STALENESS clock, however long it runs.

    Twenty-eight minutes of holding with one lane step every two minutes, which is the
    shape of a long subagent lane whose parent's own transcript never changes for the
    whole of it. That is past ``BOUND`` — a clock that never advanced would have given
    up at ``T0+900`` — and comfortably inside ``DWELL``, which is the bound that DOES
    end a moving hold and has its own cell one down from here.

    THE CLAIM IS NARROWER THAN IT USED TO BE, and splitting it is what the dwell
    forced: "never cut, however long it runs" stopped being true when the hold itself
    got a bound, and asserting both here would have blurred which clock fired.
    """
    at = T0
    for step in range(14):
        at += 120.0
        _bump_the_roster(rig)
        assert await _tick(rig, at) is False, f"cut a moving hold at step {step}"
    assert at - T0 > BOUND, "the hold has to outlast the staleness bound to disprove it"
    assert at - T0 < DWELL, "...and stay inside the dwell, which is a different bound"
    assert rig.runtime.retiring == []
    assert not rig.stop.is_set() and not rig.handle.disposed
    assert rig.drain.progress is not None and rig.drain.progress.abandoned is False


@pytest.mark.asyncio
async def test_a_lane_that_keeps_stepping_is_abandoned_at_the_dwell(
    rig, caplog: pytest.LogCaptureFixture
) -> None:
    """THE OPERATOR'S OWN SHAPE: a drain held by work that keeps moving ends at DWELL.

    The reproduction, at the clock. A lane steps every five minutes; the movement
    clock is reset by every one of those steps and never expires — asserted on
    ``moved_at`` and on a ``stalled_s`` of ZERO at the firing tick, so nothing here
    is the staleness arm firing late — and before this bound the runtime held the
    drain, and with it the session, for as long as the lane kept stepping (measured:
    eight hours on the reporting host, until the lanes finally stopped).

    What the dwell asserts is the whole arm: the latch is RELEASED (the double CALLS
    the production ``end_drain`` — see ``FakeHandle`` — so a tree that kept refusing
    admissions fails here), NOTHING IS PUBLISHED AS A FAILURE (operator ask, 2026-10-15:
    the departure stays committed — the drain object remains and the handover lands at
    the first idle instant — so the runtime is healthy and the earlier requirement that
    this arm report one was the false alarm busy sessions showed), the turn in flight is
    NOT cut and the process is NOT ended, and the departure still happens at the first
    idle instant afterwards — an abandoned handover is a handover retried, never one
    given up for good.

    The WARNING is asserted too, because it is the only account of WHICH bound fired
    that a production log carries: it has to name the dwell, the build pair, and that
    the work is still in flight and still being served.
    """
    # The latch is taken by hand, as the other cells in this file that assert the
    # release do: this file drives ``_drain_for`` directly rather than through the
    # reaper, so nothing has called ``begin_drain`` on the handle yet — and the
    # ANNOUNCE is modelled too, because "the abandon wears the same phrase" is only
    # assertion at all if the latch's own frame is on the wire already.
    await rig.runtime.announce_retiring(
        rig.drain.reason, to=rig.drain.to, draining=True, leaving=LEAVING_FOR_BUILD
    )
    rig.handle.begin_drain(rig.drain.cause, rig.drain.detail)
    at = T0
    assert await _tick(rig, at) is False, "the drain takes its clock here"
    for _ in range(5):
        at += 300.0
        _bump_the_roster(rig)
        assert await _tick(rig, at) is False, "the dwell fired before it was due"
    assert rig.drain.progress is not None
    assert rig.drain.progress.abandoned is False
    assert rig.drain.progress.moved_at == pytest.approx(
        at
    ), "the premise is a clock the lane steps keep resetting, and it is not being reset"

    at += 300.0
    _bump_the_roster(rig)
    with caplog.at_level(logging.WARNING, logger="local_operator.session.runtime.process"):
        assert await _tick(rig, at) is False

    assert rig.drain.progress.abandoned is True, "the dwell was never reached"
    # THE DISCRIMINATOR, read off the same tick that abandoned: the movement clock was
    # reset by the step this tick carried (``_drain_for`` samples before it decides),
    # so stalled_s is zero AT the firing instant and the staleness arm cannot be what
    # fired. Without this the cell would pass on a tree that only had the old bound.
    assert rig.drain.progress.stalled_s(at) == pytest.approx(0.0), (
        "the movement clock has to be quiet-fresh at the firing tick, or this cell is "
        "the staleness arm wearing the dwell's name"
    )
    assert rig.handle.draining is False, "the latch was counted but never taken off"
    assert rig.handle.releases == 1
    # THE OPERATOR'S ASK (2026-10-15) superseded what stood here: an assertion that
    # `failures[0][1] == DWELL`, i.e. that this arm published the bound it ran out of.
    # The drain rung publishes nothing now — a committed departure on a healthy runtime
    # is a deferral, not a failure — so the discriminating evidence is the ABSENCE, and
    # the dwell/staleness discriminator is read off the log line and the progress clock
    # below rather than off an incident row.
    assert rig.runtime.failures == [], (
        "the dwell arm published a failure for a runtime that is healthy and still "
        "committed to the newer build: operator ask, 2026-10-15"
    )
    assert rig.handle.update_failed == "", (
        "the handle remembered the pair, which is the WINDOW rung's memo for not "
        "burning its bound twice — here it would be the opposite of correct, because "
        "the drain rung keeps asking"
    )
    assert (
        not rig.stop.is_set() and not rig.handle.disposed
    ), "an abandoned handover keeps serving; it never ends the process or its turn"
    assert rig.handle.retired is False, "the moving hold is abandoned, not quietly retired"
    assert [leaving for _reason, _to, _draining, leaving in rig.runtime.retiring] == [
        LEAVING_FOR_BUILD
    ], "the abandoned handover wears a phrase for a departure it did not take"
    assert rig.handle.drains == 1, "the drain was latched a second time"
    assert "dwell bound" in caplog.text and "ABANDONING the handover" in caplog.text, caplog.text
    assert str(os.getpid()) in caplog.text, (
        "the dwell line has to carry the pid like every other latch and exit line in "
        "this module: it is the line an operator greps for in a shared, rotated runtime "
        "log, where the session id alone does not identify the process (QA round 1, Q-3)"
    )
    assert NEW.label() in caplog.text, (
        "the warning has to name the build pair the abandoned handover was for, or a "
        "reader cannot match it to the update that did not happen"
    )

    # THE COMMITMENT SURVIVES THE ABANDON, which is the half a released latch makes
    # easy to lose: the drain object stays, so the departure still happens at the
    # first idle instant — the newer build is asked about again, not forgotten.
    rig.handle._busy = False
    assert await _tick(rig, at + 1.0) is True, (
        "the work finished and the runtime never left, so the abandonment turned a "
        "moving handover into a permanent one"
    )


@pytest.mark.asyncio
async def test_the_bound_is_measured_from_the_last_movement_not_from_the_latch(rig) -> None:
    """Movement at minute ten buys the hold a full bound from THEN, not from the latch:
    the clock is a staleness clock, not a deadline.

    THE CELL NEEDED ITS FIRST TICK AT ``T0`` TO SAY THAT (agent review round 2,
    MAJOR-1 — the eighth item of round 1's list, which the first remediation pass
    missed). Without it the drain's clock was CREATED at ``T0+600``, so "the latch" and
    "the last movement" were the same instant and no assertion here could tell the two
    apart: under a clock that never advances the give-up landed one tick after the
    latch's own bound had expired, which is every assertion the first draft made. The
    latch is now taken at ``T0``, the movement is observed at ``T0+600``, and the
    discriminating tick is the one ONE SECOND SHORT of the reset bound — a clock still
    measured from the latch has already given up by then.
    """
    assert await _tick(rig, T0) is False, "the drain latches here, on a clock of its own"
    _land_a_tool_boundary(rig)
    assert await _tick(rig, T0 + 600) is False
    assert rig.drain.progress is not None and rig.drain.progress.moved_at == pytest.approx(
        T0 + 600
    ), (
        "the movement at minute ten was never observed, so the bound is still being "
        "measured from the latch"
    )
    assert (
        rig.drain.progress.abandoned is False
    ), "the latch's own bound had already expired, so nothing here is about the movement"

    assert await _tick(rig, T0 + 600 + BOUND - 1) is False, "one second short is not the bound"
    assert rig.drain.progress.abandoned is False, (
        "the bound was measured from the LATCH: its own bound expired at T0+BOUND, long "
        "before this tick, so a clock that never advances has already given up here"
    )
    assert await _tick(rig, T0 + 600 + BOUND) is False
    assert rig.drain.progress.abandoned is True, "the reset bound was never reached"


@pytest.mark.asyncio
async def test_a_streaming_session_is_not_movement(rig) -> None:
    """``is_streaming`` is the flag the incident's runtime held True while its
    work was stopped, and ``is_busy`` reads it for the same reason. It is NOT a
    motion signal: a provider that stopped answering keeps the flag set, so a
    clock that read it would never expire on exactly the wedged session this
    bound exists for."""
    assert rig.session.is_streaming is True
    assert await _tick(rig, T0) is False
    assert await _tick(rig, T0 + BOUND) is False
    assert rig.drain.progress is not None and rig.drain.progress.abandoned is True


# -- what must NOT change ----------------------------------------------------------


@pytest.mark.asyncio
async def test_the_drain_never_waits_for_a_viewer(rig, disk) -> None:
    """Design §4.6's one property a helpful-looking change would break: the exit
    happens at the first idle instant, with an interactive viewer attached."""
    rig.handle._viewers = 3
    rig.handle._busy = False
    assert await _tick(rig, T0) is True, "a viewer may not hold the exit"
    assert rig.handle.retired and rig.handle.disposed and rig.stop.is_set()
    assert rig.runtime.retiring == [], "the frame went out at the latch; the exit adds nothing"


@pytest.mark.asyncio
async def test_a_stuck_exit_read_neither_blocks_the_loop_nor_names_a_pair(
    rig, disk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review round 1, M1: the drain's exit re-reads the build pair
    (``_drain_detail_at_exit`` -> ``handover_build`` -> ``importlib.metadata``), and
    that read used to run ON the loop at the moment the runtime leaves.

    Off the loop now: a sibling coroutine keeps ticking while the read is stuck,
    the runtime still leaves on the latch's reasons, and the exit detail carries
    no build pair it could not read (rather than raising, or waiting it out).
    """
    gate = threading.Event()
    calls: list[int] = []

    def stuck(*_a: object, **_k: object) -> BuildStamp:
        calls.append(1)
        gate.wait(10.0)
        return NEW

    monkeypatch.setattr(buildwatch, "BUILD_READ_TIMEOUT_S", 0.05)
    monkeypatch.setattr(update_mod, "disk_build", stuck)
    details: list[str] = []
    real_exit = child_mod._clean_exit

    async def recording_exit(handle: Any, runtime: Any, *, reason: str, detail: str = "") -> None:
        details.append(detail)
        await real_exit(handle, runtime, reason=reason, detail=detail)

    monkeypatch.setattr(child_mod, "_clean_exit", recording_exit)
    rig.drain.reasons = ("the runtime declined to hand over 3x",)
    rig.handle._busy = False
    # Latency, not a tick count (review round 2, R2-1): counting 5 ms ticks inside
    # a ~50 ms read bound is load-sensitive (Mac load ~80 gave 2 ticks on a correct
    # build). The gate is released only after the work returns, so an exit read
    # run ON the loop would freeze it for ~10 s on ``gate.wait(10.0)``; off the
    # loop the largest gap between wakeups is scheduler jitter.
    loop = asyncio.get_running_loop()
    last = loop.time()
    max_gap = 0.0

    async def tick() -> None:
        nonlocal last, max_gap
        while True:
            await asyncio.sleep(0.005)
            now = loop.time()
            max_gap = max(max_gap, now - last)
            last = now

    ticker = asyncio.ensure_future(tick())
    started = loop.time()
    try:
        exited = await asyncio.wait_for(_tick(rig, T0), 5.0)
    finally:
        ticker.cancel()
        gate.set()
    done = loop.time()
    # The last gap (to completion) counts: a read blocking to the end leaves no wakeup.
    max_gap = max(max_gap, done - last)
    assert max_gap < 2.0, f"the loop went dark for {max_gap:.2f}s while the exit read was stuck"
    assert done - started < 5.0, f"the stuck exit read held the exit for {done - started:.2f}s"
    assert exited is True and rig.handle.retired and rig.stop.is_set()
    # The pair is DROPPED, not guessed: both readings of the exit (the latch's and
    # the durable record's) carry only the reasons.
    assert rig.handle.retire_detail == "the runtime declined to hand over 3x"
    assert details == ["the runtime declined to hand over 3x"]
    # One reader, one stuck thread: the second exit read found the first still in
    # flight and answered unknown at once instead of parking another thread.
    assert calls == [1]


@pytest.mark.asyncio
@pytest.mark.parametrize("standing", [None, buildwatch.READ_UNKNOWN, BuildStamp("0.60.0"), NEW])
async def test_hint_when_work_wins_the_exit_read_after_dwell(rig, monkeypatch, standing) -> None:
    monkeypatch.setattr(buildwatch, "session_upgrade", (OLD.version, NEW.version))
    rig.handle.begin_drain(rig.drain.cause, rig.drain.detail)
    assert not await _tick(rig, T0)
    _bump_the_roster(rig)
    assert not await _tick(rig, T0 + DWELL)
    assert rig.handle.releases == 1

    def admit_turn(boot):
        rig.handle._busy = True
        return standing

    monkeypatch.setattr(child_mod, "_handover_build", admit_turn)
    rig.handle._busy = False
    assert not await _tick(rig, T0 + DWELL + 1)
    assert rig.handle._busy and not rig.handle.retired
    result = await builtin.execute_glob("t", {"pattern": "x", "bogus": 1}, None, None, None)
    # An exit read can disprove a settled upgrade, never establish a new one.
    if standing == NEW:
        assert f"installed {NEW.version}" in result.text
    else:
        assert result.text == "invalid arguments:\n- bogus: Extra inputs are not permitted"


@pytest.mark.asyncio
async def test_a_latchless_handle_re_checks_idle_after_the_exit_read(
    rig, disk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review round 2, R2-2: the exit read awaits after the idle gate. A handle
    with ``begin_retire`` re-checks inside the latch; one without it must re-sample
    the gate itself, so a turn admitted during the read keeps the runtime."""

    def admits_a_turn(*_a: object, **_k: object) -> BuildStamp:
        rig.handle._busy = True
        return NEW

    monkeypatch.setattr(update_mod, "disk_build", admits_a_turn)
    rig.handle.begin_retire = None
    rig.handle._busy = False
    assert await _tick(rig, T0) is False, "work that arrived during the read keeps"
    assert not rig.handle.retired and not rig.handle.disposed and not rig.stop.is_set()


@pytest.mark.asyncio
async def test_a_viewer_resets_no_clock(rig) -> None:
    """The other half, and the one the backstop could reintroduce: a viewer's
    presence is not movement, so a stalled hold with viewers attached is still
    cut at the bound."""
    rig.handle._viewers = 3
    assert await _tick(rig, T0) is False
    assert await _tick(rig, T0 + BOUND - 1) is False
    assert await _tick(rig, T0 + BOUND) is False
    assert rig.drain.progress is not None and rig.drain.progress.abandoned is True


@pytest.mark.asyncio
async def test_an_idle_instant_still_wins_over_the_backstop(rig, disk) -> None:
    """The two rungs are ordered, and the order is load-bearing both ways.

    The stagger is the only thing that may hold a stalled drain past its bound
    (sixteen runtimes that went stale together must not spawn sixteen successors
    together), and the idle check comes BEFORE the backstop — so a work that
    finished while the bound was running out is handed over by the quiet rung,
    which aborts nothing, rather than cut by the forced one.
    """
    rig.drain.stagger_until = T0 + BOUND + 5
    assert await _tick(rig, T0 + BOUND + 1) is False, "the stagger does not sit above the backstop"
    assert rig.runtime.retiring == [] and not rig.handle.disposed

    rig.handle._busy = False  # the turn ended while the backstop was waiting
    assert await _tick(rig, T0 + BOUND + 6) is True
    assert rig.handle.retired, "the quiet retire rung is the one that should have run"
    assert rig.runtime.retiring == [], "a clean exit does not re-announce"
    assert rig.handle.denials == 0, "nothing was cut, so nothing needed denying"


@pytest.mark.asyncio
async def test_the_abandon_is_taken_once_per_drain(rig) -> None:
    """A later tick (the signal drain's loop can ask in principle) is answered
    without a second release, a second re-admission or a second announcement.

    The guard is what keeps a runtime that cannot reach idle from re-admitting the
    spooled work - and, before the operator's ask of 2026-10-15, from re-publishing
    its failure - on every ``REAP_CHECK_S`` tick, four times a minute, forever. The
    retry belongs to the WATCH, which re-commits a fresh drain on its own terms, not
    to the rung being re-entered.
    """
    rig.handle.begin_drain(rig.drain.cause, rig.drain.detail)
    assert await _tick(rig, T0) is False
    assert await _tick(rig, T0 + BOUND) is False
    assert await _tick(rig, T0 + BOUND + 1) is False
    assert (
        rig.runtime.failures == []
    ), "the drain rung published a failure for a deferral: operator ask, 2026-10-15"
    assert rig.handle.releases == 1, "the latch was released more than once"
    assert rig.runtime.retiring == [], "the abandon announced a departure it did not take"


@pytest.mark.asyncio
async def test_the_clock_runs_on_monotonic_time_when_no_clock_is_injected(
    rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The injected clock is for the tests above; production callers pass none,
    so this drives the real one over a shortened bound."""
    monkeypatch.setattr(child_mod, "BUILD_DRAIN_PROGRESS_S", 0.05)
    assert await _drain_for(rig.drain, rig.handle, rig.runtime, rig.stop) is False
    await asyncio.sleep(0.06)
    assert await _drain_for(rig.drain, rig.handle, rig.runtime, rig.stop) is False
    assert (
        rig.drain.progress is not None and rig.drain.progress.abandoned is True
    ), "the real clock never reached the bound, so this cell proves nothing about it"


# -- the ladder it lands on --------------------------------------------------------


@pytest.mark.asyncio
async def test_the_reaper_abandons_a_stalled_drain_and_retries_it(
    disk, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The whole ladder, on the REAL reaper, with the operator's rule applied.

    A permanently busy runtime declines a newer build, latches the drain, and its
    work reports nothing for the bound. What must happen then is the change this
    file is about: the handover is ABANDONED — the latch released, NOTHING
    PUBLISHED as a failure (operator ask, 2026-10-15: the departure stays committed,
    so this runtime is healthy and the record's ``LEAVING_FOR_BUILD`` phrase is the
    whole account), the process still serving — and the next check re-commits a fresh
    drain, so a build that cannot land while the work is stuck keeps being asked
    about instead of taking the turn with it.

    The two announcements are still the shape of the record: the FIRST is the
    latch's (``stale-build``, promising the turn finishes), and the assertion that
    there is no SECOND is what separates this from the cut it replaced.
    """
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.01)
    monkeypatch.setattr(child_mod, "BUILD_CHECK_S", 0.02)
    monkeypatch.setattr(child_mod, "BUILD_DRAIN_PROGRESS_S", 0.05)
    monkeypatch.setattr(child_mod.random, "uniform", lambda _a, _b: 0.0)
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "60")
    disk["build"] = NEW
    runtime = FakeRuntime(boot=OLD)
    handle = FakeHandle(FakeSession(tmp_path), busy=True)
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, runtime, stop))

    assert await _wait_for(lambda: handle.drains == 1), "the drain latch never engaged"
    assert runtime.retiring == [("stale-build", NEW.label(), True, LEAVING_FOR_BUILD)]
    assert not stop.is_set() and not handle.disposed, "in-flight work is not aborted on the latch"

    assert await _wait_for(lambda: handle.releases == 1), (
        "the stalled drain was never abandoned: releasing the latch is what lets this "
        "runtime take work again, and it is the observable step that precedes the "
        "re-admission the drain arm still owes"
    )
    assert (
        handle.releases == 1
    ), "the latch was never released, so this runtime cannot take work again"
    assert runtime.failures == [], (
        "the reaper published a failure for a drain that is a deferral: the departure "
        "stays committed and lands at the first idle instant, so nothing failed "
        "(operator ask, 2026-10-15)"
    )
    # THE COMMITMENT OUTLIVES THE ABANDON, and both halves are asserted because a
    # re-latch would break the first without failing the second: the drain object
    # stays (a second ``begin_drain`` re-runs ``Session.retire_wakes_to_inbox``,
    # which starts a fresh list of one-shot wakes and discards the ones this drain
    # already swallowed), and the departure still happens at the first idle instant.
    assert handle.drains == 1, "the handover was latched a second time"
    assert runtime.retiring == [
        ("stale-build", NEW.label(), True, LEAVING_FOR_BUILD)
    ], "the departure was announced a second time, so a viewer would go cold twice"
    handle._busy = False  # the work finally ends
    assert await _wait_for(lambda: handle.disposed), (
        "the work finished and the runtime never left: the abandonment turned a stalled "
        "handover into a permanent one"
    )
    assert stop.is_set(), "the clean idle exit is the one that ends this runtime"
    await task
