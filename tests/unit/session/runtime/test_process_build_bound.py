"""The bound on build staleness, and the files-gone probe (design §4 F1).

``_should_refresh`` acts only on an instant at which nothing would be lost, so a
session busy for hours never reaches one — while ``lop-update``'s ``uv tool
install --force`` replaces the install tree WHOLESALE underneath it. Measured on
the reporting host: eight runtimes still executing 0.54.33 and two on 0.54.35
while the install had moved to 0.54.39 across six generations, and no retire
line for the last replacement because those runtimes were never idle.

These tests pin the two ways that ends without ever aborting work:

* the bound — a newer stamp declined ``BUILD_MAX_STALE_GENERATIONS`` times, or
  for ``BUILD_MAX_STALENESS_S``, drains the runtime: it stops admitting work,
  ANNOUNCES while it is still busy, and leaves only once the work in flight is
  done;
* the probe — the module tree the process loaded having disappeared from disk
  drains it too, and an editable/worktree install is never retired by it (the
  negative control: a developer's checkout legitimately looks stale by mtime).

Fakes in the style of ``test_process_refresh.py``, with the two latches the real
handle grew (``begin_drain``, ``begin_retire``) so the reaper's branch can be
driven without a Session.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator import update as update_mod
from local_operator.session.runtime import process as child_mod
from local_operator.session.runtime.process import (
    _build_pair,
    _BuildWatch,
    _reaper,
    _should_refresh,
)
from local_operator.session.runtime.types import LEAVING_FOR_BUILD
from local_operator.update import BuildStamp

#: The two builds the reporting host's gap spanned, verbatim.
OLD = BuildStamp(version="0.54.33", source_ref="7fe8b1005")
NEW = BuildStamp(version="0.54.39", source_ref="dec7933a6")


class FakeRegistrant:
    def __init__(self, *, boot: BuildStamp | None = OLD) -> None:
        self.watch_supported = False
        self.phone_watchers = 0
        self._attaches = 0
        self.closed = False
        self._boot_build = boot
        #: ``(reason, to, draining, leaving)`` — the third term is the frame's
        #: own verdict that admissions are about to be refused, which is what a
        #: viewer's notice is gated on, and the fourth is the phrase the SAME
        #: call publishes on the record for the fleet surfaces (PR #1108's
        #: reconciliation: one commit, two renderings). Recorded here because
        #: the CALLER is what decides both: a double that dropped a keyword
        #: would make the announce fail into the caller's `except` and read as
        #: "not announced" rather than "announced without the fact" — which is
        #: exactly what this double did when `leaving` was introduced.
        self.retiring: list[tuple[str, str, bool, str]] = []

    def attach_clients(self) -> int:
        return self._attaches

    async def announce_retiring(
        self, reason: str, *, to: str = "", draining: bool = False, leaving: str = ""
    ) -> None:
        self.retiring.append((reason, to, draining, leaving))

    async def aclose(self) -> None:
        self.closed = True


class FakeHandle:
    #: Set by the handover test; the reaper reads it through ``getattr``.
    _session: Any = None
    """The real handle's shape: an idle gate plus the two retirement latches.

    ``begin_drain`` latches whatever the gate says; ``begin_retire`` refuses
    while work would be lost. The recording of WHICH one was used is the point —
    the whole bound is about the first being reachable while busy.
    """

    def __init__(self, *, busy: bool = False, next_wake_ms: int | None = None) -> None:
        self._busy = busy
        self._next_wake_ms = next_wake_ms
        self.disposed = False
        self.drained = False
        self.drain_cause = ""
        self.drain_detail = ""
        self.retired = False
        self.retire_cause = ""
        self.retire_detail = ""

    def is_busy(self) -> bool:
        return self._busy

    def next_wake_due_at(self) -> int | None:
        return self._next_wake_ms

    def may_refresh(self) -> str:
        if self.is_busy():
            return "busy"
        if child_mod._wake_within_window(self):
            return "wake due within the warm window"
        return ""

    def begin_drain(self, cause: str, detail: str = "") -> bool:
        self.drained = True
        self.drain_cause = cause
        self.drain_detail = detail
        return True

    def begin_retire(self, cause: str, detail: str = "") -> bool:
        if self.may_refresh():
            return False
        self.retired = True
        self.retire_cause = cause
        self.retire_detail = detail
        return True

    def _deny_pending_gates(self) -> None:
        pass

    async def dispose(self) -> None:
        self.disposed = True


@pytest.fixture
def disk(monkeypatch):
    """Control what the build stamp on disk reports, as ``test_process_refresh`` does."""
    state: dict[str, Any] = {"build": NEW, "age": 999.0}
    monkeypatch.setattr(update_mod, "installed_build", lambda *_a, **_k: state["build"])
    monkeypatch.setattr(update_mod, "disk_build", lambda *_a, **_k: state["build"])
    monkeypatch.setattr(update_mod, "build_marker_age_s", lambda *_a, **_k: state["age"])
    for name in (
        "LOP_BUILD_SETTLE_S",
        "LOP_BUILD_STAGGER_S",
        "LOP_BUILD_PREFIX",
        "LOP_SESSION_GRACE_S",
    ):
        monkeypatch.delenv(name, raising=False)
    return state


async def _run_until(stop: asyncio.Event, timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline and not stop.is_set():
        await asyncio.sleep(0.01)


async def _wait_for(predicate, timeout: float = 5.0) -> bool:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return False


# -- the bound ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_busy_runtime_drains_once_the_bound_trips(disk, monkeypatch) -> None:
    """THE pinning test (§4 F1): a permanently busy runtime declines a newer
    build, and past the bound it announces, refuses admissions and still does
    not exit until its work is done."""
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.01)
    monkeypatch.setattr(child_mod, "BUILD_CHECK_S", 0.02)
    monkeypatch.setattr(child_mod.random, "uniform", lambda _a, _b: 0.0)
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "60")
    disk["build"] = NEW  # the install has already moved on
    reg = FakeRegistrant(boot=OLD)
    handle = FakeHandle(busy=True)
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, reg, stop))

    assert await _wait_for(lambda: handle.drained), "the drain latch never engaged"
    assert reg.retiring == [
        ("stale-build", NEW.label(), True, LEAVING_FOR_BUILD)
    ], "announced once, at drain start, and the frame SAYS a refusal is in force"
    assert handle.drain_cause == "runtime-retired"
    assert "declined" in handle.drain_detail, handle.drain_detail
    assert not stop.is_set() and not handle.disposed, "in-flight work must never be aborted"
    assert not handle.retired, "the exit rung is not reached while busy"

    handle._busy = False  # the turn ends; NOW the drain may take the exit
    await _run_until(stop)
    assert stop.is_set() and handle.disposed and handle.retired
    assert reg.closed
    await task


@pytest.mark.asyncio
async def test_the_exit_names_the_pair_on_disk_NOW_not_the_one_the_latch_saw(
    disk, monkeypatch
) -> None:
    """A reason may only assert a transition the install still has.

    THE STALE-PAIR BUG, measured on the reporting host (2026-09-17): five
    latches at 01:58 named ``the runtime declined to hand over 3x (0.56.2 →
    0.56.6)``, those runtimes went on working, and the record that replayed one
    of them at 09:56 still named that pair — while 0.56.9 was what a next engage
    would have run. A why-now naming a build that has not been on disk for hours
    is a false report rather than a stale log.

    The REASONS half must survive the wait — this runtime really did decline
    three settled builds, and that is still why it is leaving — so both halves
    are pinned here on one exit.
    """
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.01)
    monkeypatch.setattr(child_mod, "BUILD_CHECK_S", 0.02)
    monkeypatch.setattr(child_mod.random, "uniform", lambda _a, _b: 0.0)
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "60")
    disk["build"] = NEW  # the install moved once, under a busy runtime
    reg = FakeRegistrant(boot=OLD)
    handle = FakeHandle(busy=True)
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, reg, stop))

    assert await _wait_for(lambda: handle.drained), "the drain latch never engaged"
    assert _build_pair(OLD, NEW) in handle.drain_detail, handle.drain_detail
    assert not handle.retired, "the exit rung is not reached while busy"

    # …and the install moves AGAIN while this runtime is still finishing its
    # turn, which is the hours-long gap the operator's host spent on 0.56.2.
    newest = BuildStamp(version="0.56.9", source_ref="b1e2f3a4c")
    disk["build"] = newest
    handle._busy = False
    await _run_until(stop)
    assert stop.is_set() and handle.retired
    assert handle.retire_cause == "runtime-retired"
    assert _build_pair(OLD, newest) in handle.retire_detail, handle.retire_detail
    assert _build_pair(OLD, NEW) not in handle.retire_detail, "the latch's pair was replayed"
    assert "declined" in handle.retire_detail, "the latch's reasons still hold"
    await task


@pytest.mark.asyncio
async def test_the_bound_is_not_reached_while_the_stamp_is_settling(disk, monkeypatch) -> None:
    """The unsettled window is not a decline: a marker written mid-install is
    not a build this runtime can be said to have refused."""
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.01)
    monkeypatch.setattr(child_mod, "BUILD_CHECK_S", 0.02)
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "60")
    disk["age"] = child_mod.BUILD_SETTLE_S / 2  # mid-install: torn tree
    reg = FakeRegistrant(boot=OLD)
    handle = FakeHandle(busy=True)
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, reg, stop))
    await asyncio.sleep(0.2)
    assert not handle.drained and reg.retiring == []
    assert not stop.is_set()
    stop.set()
    await task


@pytest.mark.asyncio
async def test_the_age_bound_catches_a_stamp_that_keeps_moving(disk, monkeypatch) -> None:
    """The count is per stamp, so a rebuild-per-check would reset it forever.
    The clock is the bound for that shape, and it is keyed on the FIRST decline."""
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.01)
    monkeypatch.setattr(child_mod, "BUILD_CHECK_S", 0.02)
    monkeypatch.setattr(child_mod, "BUILD_MAX_STALE_GENERATIONS", 10_000)
    monkeypatch.setattr(child_mod, "BUILD_MAX_STALENESS_S", 0.15)
    monkeypatch.setattr(child_mod.random, "uniform", lambda _a, _b: 0.0)
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "60")
    counter = {"n": 0}

    def moving(*_a: Any, **_k: Any) -> BuildStamp:
        counter["n"] += 1
        return BuildStamp(version=f"0.54.{40 + counter['n']}", source_ref=f"deadbee{counter['n']}")

    monkeypatch.setattr(update_mod, "installed_build", moving)
    monkeypatch.setattr(update_mod, "disk_build", moving)
    reg = FakeRegistrant(boot=OLD)
    handle = FakeHandle(busy=True)
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, reg, stop))

    assert await _wait_for(lambda: handle.drained), "the clock never tripped the bound"
    # The count never got past its first observation — every check saw a
    # DIFFERENT stamp, which is exactly what a per-stamp counter cannot bound —
    # and the clock tripped anyway. That is the shape the age bound exists for.
    # The phrase names its SUBJECT (design round 1, D2): "declined" beside a
    # build read as the build being refused, when the runtime is the party
    # declining to hand over.
    assert "the runtime declined to hand over 1x" in handle.drain_detail, handle.drain_detail
    assert counter["n"] >= 2, "the stamp really did keep moving under the counter"
    assert not stop.is_set() and not handle.disposed
    stop.set()
    await task


@pytest.mark.asyncio
async def test_the_age_bound_survives_the_settle_windows_of_its_own_installs(
    disk, monkeypatch
) -> None:
    """MINOR 1 pinned: the belt must not be reset by the event it bounds.

    Every install that moves the stamp also produces observations with NO
    settled stamp at all — ``build_changed`` answers ``None`` while
    ``.lop-source`` is younger than ``BUILD_SETTLE_S``, about two checks per
    install at the shipped cadence. Clearing the clock on those made it the age
    of the last uninterrupted run of declines and left the "stamp that keeps
    moving" shape to the per-stamp count, which a fresh stamp every settled
    check resets by construction. On the head this was found on: 40 checks, a
    fresh stamp every other one, one decline each, never hard-stale.
    """
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.01)
    monkeypatch.setattr(child_mod, "BUILD_CHECK_S", 0.02)
    monkeypatch.setattr(child_mod, "BUILD_MAX_STALE_GENERATIONS", 10_000)
    monkeypatch.setattr(child_mod, "BUILD_MAX_STALENESS_S", 0.15)
    monkeypatch.setattr(child_mod.random, "uniform", lambda _a, _b: 0.0)
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "60")
    counter = {"n": 0}

    def moving(*_a: Any, **_k: Any) -> BuildStamp:
        counter["n"] += 1
        return BuildStamp(version=f"0.54.{40 + counter['n']}", source_ref=f"deadbee{counter['n']}")

    def settling(*_a: Any, **_k: Any) -> float:
        # Every second check is INSIDE the settle window, which is what an
        # install in progress looks like: a stamp on disk, nothing this runtime
        # can be said to have refused yet.
        return 999.0 if counter["n"] % 2 else child_mod.BUILD_SETTLE_S / 2

    monkeypatch.setattr(update_mod, "installed_build", moving)
    monkeypatch.setattr(update_mod, "disk_build", moving)
    monkeypatch.setattr(update_mod, "build_marker_age_s", settling)
    reg = FakeRegistrant(boot=OLD)
    handle = FakeHandle(busy=True)
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, reg, stop))

    assert await _wait_for(lambda: handle.drained), "the belt never tripped across settle windows"
    # The count cannot be what tripped it: every decline was a DIFFERENT stamp,
    # so it never got past one.
    # The phrase names its SUBJECT (design round 1, D2): "declined" beside a
    # build read as the build being refused, when the runtime is the party
    # declining to hand over.
    assert "the runtime declined to hand over 1x" in handle.drain_detail, handle.drain_detail
    assert counter["n"] >= 4, "the install really did keep moving under the counter"
    assert not stop.is_set() and not handle.disposed, "in-flight work must never be aborted"
    stop.set()
    await task


@pytest.mark.asyncio
async def test_a_latched_drain_wins_over_the_soft_rung_at_the_exit(disk, monkeypatch) -> None:
    """MINOR 2 pinned: a latched drain is consulted BEFORE ``refreshable()``.

    The drain latches while the runtime is BUSY by construction, so the first
    build check after the work ends finds it idle-and-newer. Taking the soft
    rung there draws a SECOND ``BUILD_STAGGER_S`` slice at the exit — the delay
    the drain draws its own stagger to avoid — and announces ``retiring`` twice
    for one departure.
    """
    # A build check due on EVERY tick, so "which branch runs first" is decided
    # by the code rather than by the tick that happens to land first: the soft
    # rung is only ever taken inside ``refresh_check``, which the loop runs
    # before its own drain branch.
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.05)
    monkeypatch.setattr(child_mod, "BUILD_CHECK_S", 0.001)
    draws: list[tuple[float, float]] = []
    monkeypatch.setattr(child_mod.random, "uniform", lambda a, b: draws.append((a, b)) or 0.0)
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "60")
    disk["build"] = NEW
    reg = FakeRegistrant(boot=OLD)
    handle = FakeHandle(busy=True)
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, reg, stop))

    assert await _wait_for(lambda: handle.drained), "the drain latch never engaged"
    handle._busy = False  # the turn ends and the exit path opens up
    assert await _wait_for(lambda: stop.is_set()), "the drain never took the exit"
    assert draws == [(0, child_mod.BUILD_STAGGER_S)], "exactly one stagger, drawn at drain start"
    assert reg.retiring == [
        ("stale-build", NEW.label(), True, LEAVING_FOR_BUILD)
    ], "one departure, one announce, and the fleet half of the same commit"
    await task


@pytest.mark.asyncio
async def test_an_idle_runtime_keeps_todays_soft_refresh(disk, monkeypatch) -> None:
    """The negative control's other half: nothing changed for a runtime with
    nothing to lose — it retires on the FIRST observation through the soft rung,
    and the drain latch is never engaged."""
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.01)
    monkeypatch.setattr(child_mod, "BUILD_CHECK_S", 0.02)
    monkeypatch.setenv("LOP_BUILD_STAGGER_S", "0.05")
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "60")
    disk["build"] = NEW
    reg = FakeRegistrant(boot=OLD)
    handle = FakeHandle()
    stop = asyncio.Event()
    await asyncio.wait_for(_reaper(handle, reg, stop), timeout=5)
    assert stop.is_set() and handle.disposed
    assert not handle.drained, "an idle runtime never needs the hard-stale latch"
    assert reg.retiring == [
        ("stale-build", NEW.label(), False, "")
    ], "an idle refresh refuses nothing, so the frame must not say it does"


@pytest.mark.asyncio
async def test_a_stop_that_already_landed_keeps_the_frame_and_the_latch(disk, monkeypatch) -> None:
    """Review round 5, MINOR 2: the pre-announce re-check, driven.

    It is one line and nothing failed if it were reverted. With ``stop`` already
    set, ``_begin_drain`` must neither send the ``draining`` frame — which tells
    the operator admissions are closing — nor take the latch, because the stop
    path owns the exit and this runtime is refusing nothing. The claim the code
    makes is the COMMONEST of the two latch denials, not the class: a
    ``_disposing`` flip inside ``begin_drain`` still leaves the frame sent,
    which the announce-first ordering makes structurally unavoidable.
    """
    poll = child_mod._BuildPoll(
        newer=NEW, idle=False, hard_stale=True, files_gone=False, declines=3
    )
    reg = FakeRegistrant()
    handle = FakeHandle(busy=True)
    stop = asyncio.Event()
    stop.set()

    drain = await child_mod._begin_drain(poll, handle, reg, stop)

    assert drain is None, "a stop that already landed must keep the exit"
    assert reg.retiring == [], "the frame promised refusals that cannot come"
    assert not handle.drained, "the latch must not be taken once the stop owns the exit"


@pytest.mark.asyncio
async def test_a_handle_without_the_drain_latch_keeps_serving(disk, monkeypatch) -> None:
    """An older host cannot refuse admissions, so it must not pretend to leave:
    the bound keeps its old behaviour rather than walking away mid-stream."""
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.01)
    monkeypatch.setattr(child_mod, "BUILD_CHECK_S", 0.02)
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "60")
    disk["build"] = NEW

    class Bare(FakeHandle):
        begin_drain = None  # type: ignore[assignment]

    reg = FakeRegistrant(boot=OLD)
    handle = Bare(busy=True)
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, reg, stop))
    await asyncio.sleep(0.3)
    assert reg.retiring == [], "no announcement a handle cannot honour"
    assert not stop.is_set() and not handle.disposed
    stop.set()
    await task


# -- the files-gone probe -------------------------------------------------------


def test_the_probe_is_disarmed_for_an_editable_tree(tmp_path: Path, monkeypatch) -> None:
    """THE negative control, through the REAL probe (review round 1, NIT 1).

    The earlier form injected ``armed=False``, which proved only that the flag
    gates the probe — never that an editable install answers False, which is the
    half every development worktree depends on. A worktree's files legitimately
    move under a running session (an editor's atomic save, a branch switch) and
    its stamp is constant, so retiring on either signal would kill a session for
    being edited.
    """
    from local_operator.update import InstallKind

    gone = tmp_path / "local_operator" / "session" / "runtime" / "process.py"
    monkeypatch.setattr(update_mod, "install_kind", lambda **_k: InstallKind.EDITABLE)
    monkeypatch.setattr(child_mod, "_build_prefix", lambda: None)
    assert child_mod._tree_is_replaceable() is False, "an editable tree must not arm the probe"

    # And the verdict the runtime acts on is the PROBE's, not the file's
    # absence: this deleted path is real and the watch still says nothing.
    watch = _BuildWatch(OLD, paths=(gone,), armed=child_mod._tree_is_replaceable())
    handle = FakeHandle(busy=True)
    now = time.monotonic()
    assert watch.poll(handle, now=now).files_gone is False
    assert watch.poll(handle, now=now + 10_000).files_gone is False


def test_the_probe_is_disarmed_for_an_unknown_layout(tmp_path: Path, monkeypatch) -> None:
    """An install kind no updater owns keeps today's behaviour (no probe),
    which is also why the e2e stage's fake prefix cannot trip it."""
    from local_operator.update import InstallKind

    monkeypatch.setattr(update_mod, "install_kind", lambda **_k: InstallKind.UNKNOWN)
    monkeypatch.setattr(child_mod, "_build_prefix", lambda: None)
    assert child_mod._tree_is_replaceable() is False
    monkeypatch.setattr(update_mod, "install_kind", lambda **_k: InstallKind.UV_TOOL)
    assert child_mod._tree_is_replaceable() is True


def test_a_present_tree_is_never_gone(tmp_path: Path) -> None:
    present = tmp_path / "process.py"
    present.write_text("x", encoding="utf-8")
    watch = _BuildWatch(OLD, paths=(present,), armed=True)
    assert watch.poll(FakeHandle(busy=True), now=time.monotonic()).files_gone is False


def test_the_probe_waits_out_the_install_settle(tmp_path: Path, monkeypatch) -> None:
    """One missing observation is the shape of a NORMAL in-place upgrade (the
    installer rewrites site-packages over several seconds), so the probe needs
    the absence to persist: a runtime that retired inside that window would send
    its viewer to spawn against a half-written tree."""
    monkeypatch.setenv("LOP_BUILD_SETTLE_S", "5")
    gone = tmp_path / "local_operator" / "__init__.py"
    watch = _BuildWatch(OLD, paths=(gone,), armed=True)
    handle = FakeHandle(busy=True)
    first = time.monotonic()
    assert watch.poll(handle, now=first).files_gone is False, "first sighting is not a verdict"
    assert watch.poll(handle, now=first + 1).files_gone is False, "inside the settle"
    assert watch.poll(handle, now=first + 6).files_gone is True, "sustained past the settle"
    # And a tree that comes back clears the clock rather than poisoning it.
    gone.parent.mkdir(parents=True, exist_ok=True)
    gone.write_text("x", encoding="utf-8")
    assert watch.poll(handle, now=first + 7).files_gone is False


@pytest.mark.asyncio
async def test_files_gone_drains_even_with_no_newer_stamp(disk, monkeypatch, tmp_path) -> None:
    """The case no stamp comparison can see: the tree is gone, so the stamp
    read degrades to \"nothing to do\" forever. The probe is the only signal,
    and it must drain a BUSY runtime — that runtime is the one that never
    reaches an idle instant on its own."""
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.01)
    monkeypatch.setattr(child_mod, "BUILD_CHECK_S", 0.02)
    monkeypatch.setattr(child_mod.random, "uniform", lambda _a, _b: 0.0)
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "60")
    monkeypatch.setenv("LOP_BUILD_SETTLE_S", "0.02")
    disk["build"] = OLD  # the stamp reads exactly what this process loaded
    monkeypatch.setattr(child_mod, "_successor_install_ready", lambda: True)
    monkeypatch.setattr(child_mod, "_tree_is_replaceable", lambda: True)
    monkeypatch.setattr(
        child_mod,
        "_loaded_tree_paths",
        lambda: (tmp_path / "site-packages" / "local_operator" / "__init__.py",),
    )
    reg = FakeRegistrant(boot=OLD)
    handle = FakeHandle(busy=True)
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, reg, stop))

    assert await _wait_for(lambda: handle.drained), "the probe never drained the runtime"
    assert "gone" in handle.drain_detail, handle.drain_detail
    assert not stop.is_set() and not handle.disposed, "still no abort of in-flight work"
    handle._busy = False
    await _run_until(stop)
    assert stop.is_set() and handle.disposed
    await task


class _WorkingSession:
    """A session with a live turn that never reaches a step boundary."""

    turn_owed_to_successor = False
    graceful_cancel_requested = False
    cause = ""

    def disposal_cuts_a_turn(self) -> bool:
        return True

    def note_cut_off(self, cause: str) -> None:
        self.cause = cause

    def request_graceful_cancel(self, _reason: str) -> None:
        self.graceful_cancel_requested = True


def _latched(handle: FakeHandle, *, files_gone: bool) -> Any:
    handle.drained = True
    return child_mod._Drain(
        detail="", to="", reason="retiring", stagger_until=0.0, files_gone=files_gone
    )


@pytest.mark.asyncio
async def test_a_lost_install_is_never_abandoned(monkeypatch) -> None:
    """A runtime with no files has nothing to go back to serving.

    The same busy session on both sides: an ordinary build handover past its dwell
    still gives up and keeps the build it loaded, while one whose install is gone asks
    the turn to stop at its boundary, waits its own bound, then leaves with the rest
    of the work queued.
    """
    abandoned: list[Any] = []

    async def abandon(drain: Any, *_a: Any, **_k: Any) -> None:
        abandoned.append(drain)

    monkeypatch.setattr(child_mod, "_abandon_move", abandon)
    monkeypatch.setattr(child_mod, "_successor_install_ready", lambda: True)
    begun = 1_000.0
    past_every_bound = begun + 10 * child_mod.BUILD_DRAIN_DWELL_S

    kept = FakeHandle(busy=True)
    ordinary = _latched(kept, files_gone=False)
    stop = asyncio.Event()
    for at in (begun, past_every_bound):
        assert not await child_mod._drain_for(ordinary, kept, FakeRegistrant(), stop, now=at)
    assert abandoned == [ordinary] and not stop.is_set() and not kept.disposed

    abandoned.clear()
    queued: list[bool] = []

    class Leaving(FakeHandle):
        async def queue_interrupted_work(self) -> None:
            queued.append(self.disposed)

    handle = Leaving(busy=True)
    handle._session = _WorkingSession()
    lost = _latched(handle, files_gone=True)
    inside = begun + child_mod.GONE_INSTALL_DRAIN_S - 1
    for at in (begun, inside):
        assert not await child_mod._drain_for(lost, handle, FakeRegistrant(), stop, now=at)
    assert handle._session.graceful_cancel_requested
    assert handle._session.cause == "runtime-retired", "or the end reads as the user's own stop"
    assert await child_mod._drain_for(lost, handle, FakeRegistrant(), stop, now=past_every_bound)
    assert stop.is_set() and handle.disposed
    assert queued == [False], "queued exactly once, and before the disposal"
    assert abandoned == []


@pytest.mark.asyncio
async def test_a_lost_install_queues_no_resume_when_no_live_turn_was_cut(monkeypatch) -> None:
    """F1 (review round 1): ``is_busy()`` is not the question; a cut live turn is.

    A runtime busy only with work that has no live turn (a background bash job, a
    subagent, a parked wake) used to get DEFAULT_RESUME_MESSAGE with wake=True at the
    bound; the successor then opened an unrequested "continue" turn after disposal
    destroyed work that was not a turn at all. Only ``disposal_cuts_a_turn()`` (or a
    turn already ended owing the successor) may queue a resume.
    """
    monkeypatch.setattr(child_mod, "_successor_install_ready", lambda: True)
    begun = 1_000.0
    bound = begun + child_mod.GONE_INSTALL_DRAIN_S

    class Leaving(FakeHandle):
        async def queue_interrupted_work(self) -> None:
            queued.append(self.disposed)

    class BackgroundOnlySession:
        turn_owed_to_successor = False
        graceful_cancel_requested = False

        def disposal_cuts_a_turn(self) -> bool:
            return False

    queued: list[bool] = []
    handle = Leaving(busy=True)
    handle._session = BackgroundOnlySession()
    lost = _latched(handle, files_gone=True)
    stop = asyncio.Event()
    assert not await child_mod._drain_for(lost, handle, FakeRegistrant(), stop, now=begun)
    assert await child_mod._drain_for(lost, handle, FakeRegistrant(), stop, now=bound + 1)
    assert stop.is_set() and handle.disposed
    assert queued == [], "no turn was cut, so no resume is owed"

    class OwingSession(BackgroundOnlySession):
        turn_owed_to_successor = True

    queued.clear()
    owed = Leaving(busy=True)
    owed._session = OwingSession()
    owed_lost = _latched(owed, files_gone=True)
    stop = asyncio.Event()
    assert not await child_mod._drain_for(owed_lost, owed, FakeRegistrant(), stop, now=begun)
    assert await child_mod._drain_for(owed_lost, owed, FakeRegistrant(), stop, now=bound + 1)
    assert queued == [False], "a turn that already ended owing a successor is still queued once"


@pytest.mark.asyncio
async def test_a_latched_gone_install_says_why_it_keeps_refusing(monkeypatch, caplog) -> None:
    """F7 (review round 1): the latched path used to refuse silently.

    The reaper's "reinstall Local Operator" line is gated on ``drain is None or not
    drain.files_gone``, so once the gone-install drain had latched and the successor
    install then disappeared, every tick returned False with nothing logged.
    """
    handle = FakeHandle(busy=True)
    handle._session = _WorkingSession()
    lost = _latched(handle, files_gone=True)
    stop = asyncio.Event()
    monkeypatch.setattr(child_mod, "_successor_install_ready", lambda: False)
    for at in (1_000.0, 1_001.0, 1_002.0):
        assert not await child_mod._drain_for(lost, handle, FakeRegistrant(), stop, now=at)
    said = [r for r in caplog.records if "reinstall Local Operator" in r.getMessage()]
    assert len(said) == 1, "one line per loss, not one per tick"
    assert said[0].levelname == "ERROR"
    assert not stop.is_set() and not handle.disposed


@pytest.mark.asyncio
async def test_a_lost_install_waits_for_somewhere_to_go(
    disk, monkeypatch, tmp_path, caplog
) -> None:
    """No current install: say so once, start no departure, and move when one appears."""
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.01)
    monkeypatch.setattr(child_mod, "BUILD_CHECK_S", 0.02)
    monkeypatch.setattr(child_mod.random, "uniform", lambda _a, _b: 0.0)
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "60")
    monkeypatch.setenv("LOP_BUILD_SETTLE_S", "0.02")
    disk["build"] = OLD
    monkeypatch.setattr(child_mod, "_tree_is_replaceable", lambda: True)
    monkeypatch.setattr(child_mod, "_loaded_tree_paths", lambda: (tmp_path / "gone.py",))
    asked: list[bool] = []
    ready = False

    def successor() -> bool:
        asked.append(ready)
        return ready

    monkeypatch.setattr(child_mod, "_successor_install_ready", successor)
    handle = FakeHandle()
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, FakeRegistrant(boot=OLD), stop))
    assert await _wait_for(lambda: len(asked) >= 5), "it stopped asking"
    assert not handle.drained and not handle.disposed
    said = [r for r in caplog.records if "reinstall Local Operator" in r.getMessage()]
    assert len(said) == 1

    ready = True
    await _run_until(stop)
    assert stop.is_set() and handle.drained and handle.disposed
    await task


def test_should_refresh_still_refuses_a_busy_runtime(disk) -> None:
    """The soft rung is unchanged: the bound lives beside it, not in it."""
    assert _should_refresh(FakeHandle(busy=True), OLD) is None


# -- the inbox handover (the successor's half of the drain) ---------------------


@pytest.mark.asyncio
async def test_the_exit_hands_the_drains_wakes_to_a_successor(disk, monkeypatch) -> None:
    """The WIRING, not just the pieces: ``_drain_for`` calls the session's
    handover on the way out, after the commit and while the session is still
    alive to write it.

    A wake whose fire retired its schedule has no other route to a successor —
    nothing raises an errand for a schedule that has already fired (MINOR 3) —
    so a drain that exited without this call would leave the occurrence in the
    log and nowhere else.
    """
    monkeypatch.setattr(child_mod, "REAP_CHECK_S", 0.01)
    monkeypatch.setattr(child_mod, "BUILD_CHECK_S", 0.02)
    monkeypatch.setattr(child_mod.random, "uniform", lambda _a, _b: 0.0)
    monkeypatch.setenv("LOP_SESSION_GRACE_S", "60")
    disk["build"] = NEW
    handed: list[str] = []

    class StubSession:
        async def hand_wakes_to_successor(self) -> int:
            handed.append("disposed=%s" % handle.disposed)
            return 1

    reg = FakeRegistrant(boot=OLD)
    handle = FakeHandle(busy=True)
    handle._session = StubSession()
    stop = asyncio.Event()
    task = asyncio.ensure_future(_reaper(handle, reg, stop))

    assert await _wait_for(lambda: handle.drained), "the drain latch never engaged"
    handle._busy = False
    assert await _wait_for(lambda: stop.is_set()), "the drain never took the exit"
    assert handed == ["disposed=False"], "handed over once, before the dispose"
    await task


@pytest.mark.asyncio
async def test_the_boot_drain_runs_a_spooled_wake(tmp_path: Path) -> None:
    """MINOR 3, the sender's half: a wake row is RUN by the successor, not read.

    ``send --wake`` asked for a turn, and a row spooled by a runtime that was
    leaving a replaced build carries that ask. The boot drain used to hardcode
    ``wake=False``, so the field was written and then ignored and every spooled
    wake could only ever be read. A row with no wake stays the quiet note it
    always was.
    """
    from local_operator.session.runtime.inbox import InboxLine, append_inbox

    append_inbox(tmp_path, InboxLine(text="run the report", sender={}, mode="mailbox", wake=True))
    append_inbox(tmp_path, InboxLine(text="fyi", sender={}, mode="mailbox", wake=False))
    # The session this spool belongs to has run a turn, which is what makes it a
    # recipient at boot at all: an unengaged session keeps its spool for the
    # first turn instead (see tests/unit/session/runtime/test_inbox.py).
    (tmp_path / "transcript.jsonl").write_text(
        '{"id":"h1","ts":1,"type":"message","payload":{"kind":"message",'
        '"role":"user","content":[]}}\n',
        encoding="utf-8",
    )
    seen: list[tuple[str, str, bool]] = []

    class Handle:
        _session = SimpleNamespace(transcript=SimpleNamespace(directory=tmp_path))

        async def receive_peer_message(self, text, *, mode="mailbox", wake=False, sender=None):
            seen.append((text, mode, wake))
            return "recorded"

    assert await child_mod._drain_inbox_into(Handle()) == 2
    assert seen == [("run the report", "mailbox", True), ("fyi", "mailbox", False)]


@pytest.mark.asyncio
async def test_the_boot_drain_runs_a_spooled_owner_prompt_as_the_users_own(
    tmp_path: Path,
) -> None:
    """The successor's half of the handover, for the OWNER's message.

    A draining runtime spools the user's prompt rather than refusing it
    (``serving.ServingSessionHandle.prompt``); this is where the successor makes
    good on that. It is delivered by ``handle.prompt`` — the ordinary admission,
    on the build that took over — and NOT by ``receive_peer_message``, because
    the peer path wraps the text in a ``<peer-session-message>`` envelope for the
    model and paints a ``peer`` card for a message the user typed in this very
    session (``inbox.SOURCE_USER`` documents the split). The command id rides
    along so the viewer that painted a row under it has that row matched rather
    than duplicated.

    The row that is already in the transcript is NOT run again: the same message
    can be spooled twice (a retried op, a crash between the append and the
    receipt) and the durability that protects a retried wire prompt is the
    transcript's append-only index, asked here through the same accessor
    ``server._already_admitted`` uses.
    """
    from local_operator.session.runtime.inbox import (
        SOURCE_USER,
        InboxLine,
        append_inbox,
    )

    append_inbox(
        tmp_path,
        InboxLine(
            text="deploy the fix",
            sender={},
            mode="mailbox",
            wake=True,
            source=SOURCE_USER,
            command_id="p" * 8,
        ),
    )
    append_inbox(tmp_path, InboxLine(text="fyi from a peer", sender={}, mode="mailbox", wake=True))
    # A spooled message belongs to a session that has run a turn; without one the
    # drain keeps the file for the first turn instead (see test_inbox.py).
    (tmp_path / "transcript.jsonl").write_text(
        '{"id":"h1","ts":1,"type":"message","payload":{"kind":"message",'
        '"role":"user","content":[]}}\n',
        encoding="utf-8",
    )
    prompts: list[tuple[str, str]] = []
    peers: list[tuple[str, str, bool]] = []

    class Handle:
        _session = SimpleNamespace(
            transcript=SimpleNamespace(directory=tmp_path),
            session_id="s1",
        )

        def has_admitted_command(self, command_id: str) -> bool:
            return False

        async def prompt(self, text, images=None, command_id=None, **kwargs):
            prompts.append((text, command_id or ""))
            return "prompt admitted"

        async def receive_peer_message(self, text, *, mode="mailbox", wake=False, sender=None):
            peers.append((text, mode, wake))
            return "recorded"

    assert await child_mod._drain_inbox_into(Handle()) == 2
    assert prompts == [("deploy the fix", "p" * 8)], "the owner's row did not run as a prompt"
    assert peers == [("fyi from a peer", "mailbox", True)], "the peer row changed shape"


@pytest.mark.asyncio
async def test_an_owner_row_behind_a_wake_row_is_delivered_not_swallowed(tmp_path: Path) -> None:
    """The drain's write order makes a mid-turn owner row ORDINARY (QA round 1, Q-1).

    The rows are delivered in the order they were written, and a peer
    ``mailbox``+``wake`` row DRIVES A TURN — so an owner row spooled after one
    lands while the session is streaming, where ``Session.prompt`` rejects
    outright. Measured live before the fix: the receipt had already told the user
    their message would run, the boot counted the row as delivered, and the
    message was in NO transcript — destroyed, not deferred.

    The real guard's own wording is what the double raises, because that is the
    string the delivery path matches on.
    """
    from local_operator.session.runtime.inbox import (
        SOURCE_USER,
        InboxLine,
        append_inbox,
    )

    append_inbox(tmp_path, InboxLine(text="fyi from a peer", sender={}, mode="mailbox", wake=True))
    append_inbox(
        tmp_path,
        InboxLine(
            text="deploy the fix",
            sender={},
            mode="mailbox",
            wake=True,
            source=SOURCE_USER,
            command_id="p" * 8,
        ),
    )
    (tmp_path / "transcript.jsonl").write_text(
        '{"id":"h1","ts":1,"type":"message","payload":{"kind":"message",'
        '"role":"user","content":[]}}\n',
        encoding="utf-8",
    )
    prompts: list[str] = []
    steers: list[tuple[str, str]] = []

    class Handle:
        _session = SimpleNamespace(transcript=SimpleNamespace(directory=tmp_path), session_id="s1")

        def has_admitted_command(self, command_id: str) -> bool:
            return False

        async def prompt(self, text, images=None, command_id=None, **kwargs):
            # The peer row's wake turn is running by the time the owner row is
            # read; this is the guard `Session.prompt` raises into.
            raise RuntimeError("session is already streaming; use steer() to inject mid-turn")

        async def steer(self, text, *, command_id=None, **kwargs):
            steers.append((text, command_id or ""))
            return "steering queued"

        async def receive_peer_message(self, text, *, mode="mailbox", wake=False, sender=None):
            return "recorded"

    assert (
        await child_mod._drain_inbox_into(Handle()) == 2
    ), "a row that did not reach the session must not be counted as delivered"
    assert prompts == []
    assert steers == [
        ("deploy the fix", "p" * 8)
    ], "the owner's words must join the turn in flight, carrying their own id: " + repr(steers)


@pytest.mark.asyncio
async def test_a_swallowed_owner_row_is_loud_and_never_counted(tmp_path: Path, caplog) -> None:
    """A failure of the user's own message is news, not a debug line (QA round 1, Q-1).

    The receipt already told the user it would run and the spool is the only
    place the message exists, so a row that cannot be delivered must be counted
    as NOT delivered and named by its own id — the boot log used to claim
    ``delivered 2`` while the operator's message was in no transcript.
    """
    import logging as _logging

    from local_operator.session.runtime.inbox import (
        SOURCE_USER,
        InboxLine,
        append_inbox,
    )

    append_inbox(
        tmp_path,
        InboxLine(
            text="deploy the fix",
            sender={},
            mode="mailbox",
            wake=True,
            source=SOURCE_USER,
            command_id="q" * 8,
        ),
    )
    (tmp_path / "transcript.jsonl").write_text(
        '{"id":"h1","ts":1,"type":"message","payload":{"kind":"message",'
        '"role":"user","content":[]}}\n',
        encoding="utf-8",
    )

    class Handle:
        _session = SimpleNamespace(transcript=SimpleNamespace(directory=tmp_path), session_id="s1")

        async def prompt(self, text, images=None, command_id=None, **kwargs):
            raise RuntimeError("the provider lane died")

    with caplog.at_level(_logging.ERROR):
        delivered = await child_mod._drain_inbox_into(Handle())

    assert delivered == 0, "a message that never ran must not be counted as delivered"
    assert any("q" * 8 in record.getMessage() for record in caplog.records), [
        record.getMessage() for record in caplog.records
    ]


@pytest.mark.asyncio
async def test_a_twice_spooled_owner_prompt_runs_once(tmp_path: Path) -> None:
    """The durable index is what dedupes a handover, not the spool file.

    ``drain_inbox`` empties the file, but the same message legitimately reaches
    it twice: an attach client retries the refused op under the SAME
    ``command_id`` (``send_command`` keeps one identity across reconnects), and
    the successor's own boot drain can be preceded by a first-turn drain in
    another lifetime. Both rows carry the append-only identity, so the answer is
    the same one a retried wire prompt gets — skip the second.
    """
    from local_operator.session.runtime.inbox import (
        SOURCE_USER,
        InboxLine,
        append_inbox,
    )

    for _ in range(2):
        append_inbox(
            tmp_path,
            InboxLine(
                text="deploy the fix",
                sender={},
                mode="mailbox",
                wake=True,
                source=SOURCE_USER,
                command_id="p" * 8,
            ),
        )
    (tmp_path / "transcript.jsonl").write_text(
        '{"id":"h1","ts":1,"type":"message","payload":{"kind":"message",'
        '"role":"user","content":[]}}\n',
        encoding="utf-8",
    )
    prompts: list[str] = []
    admitted: dict[str, bool] = {"p" * 8: False}

    class Handle:
        _session = SimpleNamespace(transcript=SimpleNamespace(directory=tmp_path))

        def has_admitted_command(self, command_id: str) -> bool:
            # The FIRST delivery is what durably admits it; the second row is
            # answered from the index, which is the whole point.
            return admitted.get(command_id, False)

        async def prompt(self, text, images=None, command_id="", **kwargs):
            prompts.append(text)
            admitted[command_id] = True
            return "prompt admitted"

    assert await child_mod._drain_inbox_into(Handle()) == 2
    assert prompts == ["deploy the fix"], f"the message ran {len(prompts)} times"


@pytest.mark.asyncio
async def test_a_retried_owner_row_still_runs_after_a_failed_first_attempt(tmp_path: Path) -> None:
    """The batch's repeat is the RETRY the at-least-once contract promises.

    ``drain_inbox`` documents an at-least-once crash contract, so two rows
    carrying one id in a single batch are the shape a crash between the read and
    its receipt produces — and the second exists precisely to cover a FIRST that
    did not land. Recording the id before the attempt instead of after it turned
    that into at-most-once for the batch: the first raised, the second was
    skipped as a repeat, and the user's message was gone (agent review round 2,
    MINOR-2).
    """
    from local_operator.session.runtime.inbox import (
        SOURCE_USER,
        InboxLine,
        append_inbox,
    )

    for _ in range(2):
        append_inbox(
            tmp_path,
            InboxLine(
                text="deploy the fix",
                sender={},
                mode="mailbox",
                wake=True,
                source=SOURCE_USER,
                command_id="r" * 8,
            ),
        )
    (tmp_path / "transcript.jsonl").write_text(
        '{"id":"h1","ts":1,"type":"message","payload":{"kind":"message",'
        '"role":"user","content":[]}}\n',
        encoding="utf-8",
    )
    attempts: list[str] = []
    delivered: list[str] = []

    class Handle:
        _session = SimpleNamespace(transcript=SimpleNamespace(directory=tmp_path), session_id="s1")

        async def prompt(self, text, images=None, command_id=None, **kwargs):
            # The provider lane fails on the FIRST attempt only, which is the
            # half of the pair the batch's second row is there for.
            attempts.append(command_id or "")
            if len(attempts) == 1:
                raise RuntimeError("the provider lane died")
            delivered.append(text)
            return "prompt admitted"

    total = await child_mod._drain_inbox_into(Handle())

    assert attempts == ["r" * 8, "r" * 8], attempts
    assert delivered == ["deploy the fix"], delivered
    assert total == 1, "only the row that actually ran may be counted as delivered"
