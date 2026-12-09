"""The refresh DEADLINE, not a fixed count, bounds census->census->sample cycles.

Incident C560: a HEALTHY ``pytest -n3`` run under ``scripts/run_bounded.py
--contract=cleanup-required`` was refused with exit 126 ("census member sample
unreadable"). Its record shows cycles 0 and 1 each discarded for ONE member
listed by census 2 that died before its sample, and cycle 2 holding three
census-1-only ENOENT members (which `_departed` would amnesty) plus one member
listed by census 2 --
`_departed` is all-or-nothing, so nothing was amnestied and the third and last
cycle refused while most of the 3 s refresh deadline was still unspent.

The fix keeps `_departed`, `_rerunnable` and the amnesty rule unchanged; it lets
another cycle start whenever the rerun rule holds and one more cycle fits the
deadline, with `_SAMPLE_CYCLES` reduced to a termination cap for a stalled
clock. These tests pin: the measured shape converges (synthetic and with real
fork churn), and every refusal that should survive still does -- a persistent
trigger at the deadline, the cap under a stalled clock, a non-ENOENT failure
with no retry, and the census-2-then-ENOENT shape never amnestied.
"""

from __future__ import annotations

import errno
import io
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from local_operator import owned_process_group as owned
from tests.unit.scripts.test_owned_process_group_departed import (
    LEADER,
    World,
    assert_refused,
    gone,
    in_both,
)
from tests.unit.scripts.test_run_bounded import memory_wrapper  # noqa: F401

#: Long-lived members, like C560's xdist workers (1270110/113/116).
WORKERS = [LEADER, 11, 12, 13]


#: C560's three discarded cycles, two censuses each (see `c560`).
C560_CENSUSES = (
    [*WORKERS, 71, 72, 73],
    [*WORKERS, 80, 81, 82, 83],
    [*WORKERS, 90, 91],
    [*WORKERS, 96, 98],
    [*WORKERS, 102, 103, 104],
    [*WORKERS, 112, 114],
)
#: Gone (ENOENT) by their sample, and the short-lived members still alive.
C560_DEAD = (71, 72, 73, 80, 90, 91, 96, 102, 103, 104, 112)
C560_LIVE = (81, 82, 83, 98, 114)


def c560(monkeypatch, *, decided=(WORKERS, WORKERS)):
    """C560's three recorded cycles, then ``decided`` (pids renumbered small).

    Cycle 0: 71-73 census-1-only and gone, 80 listed by census 2 and gone.
    Cycle 1: 90-91 census-1-only and gone, 96 listed by census 2 and gone.
    Cycle 2: 102-104 census-1-only and gone, 112 listed by census 2 and gone.
    (As in C560, where the rerun pids 1284380/1284396/1284412 were listed by
    census 2 only, never by both censuses.)
    """
    return World(
        monkeypatch,
        list(decided[0]),
        list(decided[1]),
        errors={pid: gone(pid) for pid in C560_DEAD},
        live=(11, 12, 13, *C560_LIVE),
        script=[*C560_CENSUSES, *decided],
    )


# The measured shape ---------------------------------------------------------


def test_c560_shape_converges_on_the_fourth_cycle(monkeypatch):
    # FAILS on the three-cycle loop: cycle 2 is the last one there and refuses
    # with unresolved [102, 103, 104, 112] -- exactly the C560 record.
    world = c560(monkeypatch)
    verdict = world.refresh()
    assert verdict.status == "VERIFIED", (verdict, world.cap.probe.get("sample_failure"))
    assert verdict.members == tuple(WORKERS)
    assert world.calls == 8
    cycles = world.cap.probe["sample_cycles"]
    assert (cycles["used"], cycles["retries"], cycles["cap"]) == (4, 3, owned._SAMPLE_CYCLES)
    assert 0 < cycles["remaining_s"] < 5
    assert [row["rerun"] for row in world.cap.probe["sample_retries"]] == [[80], [96], [112]]
    # One cycle's evidence: cycle 2's census-1-only departures were never pruned
    # (all-or-nothing), and the deciding cycle departed nobody.
    assert "vanished" not in world.cap.probe
    assert world.cap.probe["members"] == WORKERS


def test_a_success_without_retries_records_one_cycle(monkeypatch):
    world = World(monkeypatch, WORKERS, WORKERS, live=(11, 12, 13))
    assert world.refresh().status == "VERIFIED"
    cycles = world.cap.probe["sample_cycles"]
    assert (cycles["used"], cycles["retries"]) == (1, 0)
    assert 0 < cycles["remaining_s"] < 5
    assert "sample_retries" not in world.cap.probe


# Negative controls ----------------------------------------------------------


def test_i_a_trigger_persisting_through_the_deadline_still_refuses(monkeypatch):
    # Each census costs 0.1 s of a 5 s deadline: the DEADLINE ends the loop long
    # before the cap, and only when one more cycle no longer fits.
    world = in_both(monkeypatch)
    census = world.census

    def paced(pgid, deadline):
        world.kernel.now += 0.1
        return census(pgid, deadline)

    world.cap.census = paced
    verdict = world.refresh()
    assert_refused(world, verdict)
    used = world.cap.probe["sample_cycles"]["used"]
    assert world.calls == 2 * used
    assert 3 < used < owned._SAMPLE_CYCLES
    failure = world.cap.probe["sample_failure"]
    assert failure["sample_cycles"] == world.cap.probe["sample_cycles"]
    assert failure["sample_cycles"]["retries"] == used - 1
    # "Another cycle must fit": refused only once fewer than two cycle costs
    # (~0.2 s each) remained, never with most of the deadline unspent.
    assert 0 <= failure["sample_cycles"]["remaining_s"] < 2 * 0.25


def test_ii_the_cap_still_refuses_under_a_stalled_clock(monkeypatch):
    world = in_both(monkeypatch)
    world.cap.clock = lambda: 0.0
    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "read_text", lambda path, *a, **k: world.read(path))
        verdict = world.cap.refresh(deadline=5.0)
    assert_refused(world, verdict)
    assert world.calls == 2 * owned._SAMPLE_CYCLES
    assert world.cap.probe["sample_cycles"] == {
        "used": owned._SAMPLE_CYCLES,
        "retries": owned._SAMPLE_CYCLES - 1,
        "cap": owned._SAMPLE_CYCLES,
        "remaining_s": 5.0,
    }


def test_iii_a_non_enoent_member_after_a_retry_refuses_at_once(monkeypatch):
    # Cycle 0 is a legitimate retry; in cycle 1 the member is EACCES -- existing
    # but unreadable. That refuses in cycle 1, with no further retry.
    world = in_both(monkeypatch)
    census = world.census

    def turn(pgid, deadline):
        if world.calls == 2:
            world.errors[21] = PermissionError(errno.EACCES, "synthetic")
        return census(pgid, deadline)

    world.cap.census = turn
    verdict = world.refresh()
    assert_refused(world, verdict)
    assert world.calls == 4
    assert world.cap.probe["sample_cycles"]["used"] == 2
    unresolved = world.cap.probe["sample_failure"]["unresolved"]
    assert [(row["pid"], row["errno"]) for row in unresolved] == [(21, errno.EACCES)]


def test_iv_census_two_then_enoent_is_never_amnestied(monkeypatch):
    # C560's cycle-2 shape persisting every cycle: census-1-only 20 would qualify
    # for amnesty, 21 is in census 2 then ENOENT (the late-fork shape). However
    # many cycles run, nothing is pruned and both stay declined.
    world = World(
        monkeypatch,
        [LEADER, 20, 21, 22],
        [LEADER, 21, 22],
        errors={20: gone(20), 21: gone(21)},
        live=(22,),
    )
    verdict = world.refresh()
    assert_refused(world, verdict)
    assert world.calls == 2 * owned._SAMPLE_CYCLES
    assert verdict.members == (LEADER, 20, 21, 22)
    assert [row["pid"] for row in world.cap.probe["residuals"]] == [LEADER, 20, 21, 22]


# The record -----------------------------------------------------------------


def test_the_refusal_detail_stays_inside_the_stderr_byte_bound(request, monkeypatch):
    # 15 seven-digit members dying in both censuses every cycle until the cap:
    # with every discarded row kept, CI's stderr line would be truncated to
    # {"diagnostic_truncated": true} and lose the refusal's own evidence.
    pids = list(range(1284400, 1284415))
    world = World(
        monkeypatch,
        [LEADER, *pids],
        [LEADER, *pids],
        errors={pid: gone(pid) for pid in pids},
    )
    assert_refused(world, world.refresh())
    runner = request.getfixturevalue("memory_wrapper")
    detail = runner._probe_detail(world.cap, "sample_failure")
    assert "diagnostic_truncated" not in detail
    assert len(detail["sample_retries"]) == owned._SAMPLE_RETRY_ROWS
    assert detail["sample_cycles"]["retries"] == owned._SAMPLE_CYCLES - 1


def test_the_cycle_record_never_leaks_into_a_revoked_refresh(monkeypatch):
    world = World(monkeypatch, WORKERS, WORKERS, live=(11, 12, 13))
    assert world.refresh().status == "VERIFIED"
    assert "sample_cycles" in world.cap.probe
    world.cap.revoke()
    assert world.refresh().status == "REFUSED"
    assert "sample_cycles" not in world.cap.probe


def _record(runner, world, phase, verdict, tmp_path, monkeypatch):
    """Write ``world``'s run record through run_bounded's own `_record_run`."""
    monkeypatch.setenv("LOCAL_OPERATOR_SCRATCHPAD", str(tmp_path))
    path = runner._record_run(
        world.cap, io.StringIO(), "peak", phase, command="x", verdict=verdict, exit_code=0
    )
    return json.loads(Path(path).read_text())


def test_the_exit_record_keeps_the_runs_peak_cycles(request, monkeypatch, tmp_path):
    # Review F2: a PASSING mid-run refresh that needed 4 cycles, then a later
    # 1-cycle refresh. `sample_cycles` is per-refresh, so before the peak the
    # exit record said `used 1` and the near miss was invisible without a rerun.
    world = c560(monkeypatch)
    mid_run = world.cap._refreshes + 1
    assert world.refresh().status == "VERIFIED"
    assert world.refresh().status == "VERIFIED"
    assert world.cap.probe["sample_cycles"]["used"] == 1
    runner = request.getfixturevalue("memory_wrapper")
    record = _record(runner, world, "exit", world.cap.last, tmp_path, monkeypatch)
    believed = record["believed"]
    assert believed["sample_cycles"]["used"] == 1
    peak = believed["sample_cycles_peak"]
    assert peak["refresh"] == mid_run, peak
    cycles = peak["cycles"]
    assert (cycles["used"], cycles["retries"], cycles["cap"]) == (4, 3, owned._SAMPLE_CYCLES)
    # The deadline left when THAT refresh decided, not the later refresh's.
    assert 0 < cycles["remaining_s"] < 5


def test_the_refusal_record_keeps_the_peak_and_a_tie_keeps_the_first(
    request, monkeypatch, tmp_path
):
    world = c560(monkeypatch)
    first = world.cap._refreshes + 1
    assert world.refresh().status == "VERIFIED"
    peak = world.cap.probe["sample_cycles_peak"]
    # A later refresh with as many cycles (4: three discarded for a member
    # listed by census 2) does not displace the earlier peak.
    world.script = [[*WORKERS, 80], [*WORKERS, 80]] * 3 + [WORKERS, WORKERS]
    world.calls = 0
    world.errors[80] = gone(80)
    assert world.refresh().status == "VERIFIED"
    assert world.cap.probe["sample_cycles"]["used"] == 4
    assert world.cap.probe["sample_cycles_peak"] is peak
    # A refusal in its first cycle (EACCES: no retry) is what the record is for.
    world.script, world.calls = [], 0
    world.errors[11] = PermissionError(errno.EACCES, "synthetic")
    verdict = world.refresh()
    assert_refused(world, verdict)
    runner = request.getfixturevalue("memory_wrapper")
    record = _record(runner, world, "required-refresh", verdict, tmp_path, monkeypatch)
    believed = record["believed"]
    assert believed["sample_failure"]["sample_cycles"]["used"] == 1
    assert believed["sample_cycles_peak"]["refresh"] == first
    assert believed["sample_cycles_peak"]["cycles"]["used"] == 4
    # Run-level: even an irreversibly revoked refresh keeps it on the record.
    world.cap.revoke()
    assert world.refresh().status == "REFUSED"
    assert world.cap.probe["sample_cycles_peak"]["refresh"] == first


def test_a_later_refresh_with_more_cycles_takes_the_peak(monkeypatch):
    world = World(monkeypatch, WORKERS, WORKERS, live=(11, 12, 13))
    assert world.refresh().status == "VERIFIED"
    assert world.cap.probe["sample_cycles_peak"]["cycles"]["used"] == 1
    world.script, world.calls = [*C560_CENSUSES, WORKERS, WORKERS], 0
    world.errors.update({pid: gone(pid) for pid in C560_DEAD})
    for pid in C560_LIVE:
        world.kernel.rows[pid] = (LEADER, LEADER, LEADER, "200")
    second = world.cap._refreshes + 1
    assert world.refresh().status == "VERIFIED"
    peak = world.cap.probe["sample_cycles_peak"]
    assert (peak["refresh"], peak["cycles"]["used"]) == (second, 4), peak


def test_remaining_is_json_safe_for_an_unbounded_deadline():
    assert owned._remaining(float("inf"), 1.0) is None
    assert owned._remaining(3.5, 1.0) == 2.5
    json.dumps({"remaining_s": owned._remaining(float("inf"), 1.0)}, allow_nan=False)


# Real fork churn (Linux): real children racing the real census -------------

#: Four long-lived workers, each forking a 10 ms child and reaping it at once,
#: so ENOENT/ESRCH are the kernel's own answers (no zombie lingers).
CHURN = r"""
import os, sys, time
life, duration = float(sys.argv[1]), float(sys.argv[2])
def worker():
    end = time.monotonic() + duration
    while time.monotonic() < end:
        pid = os.fork()
        if pid == 0:
            time.sleep(life)
            os._exit(0)
        os.waitpid(pid, 0)
    os._exit(0)
workers = []
for _ in range(4):
    pid = os.fork()
    if pid == 0:
        worker()
    workers.append(pid)
for pid in workers:
    os.waitpid(pid, 0)
"""

#: Window opened between census 2 and the sample: 25x the child lifetime, so a
#: child listed by census 2 has died and been reaped before it is sampled.
WINDOW = 0.25


def _churning_group():
    proc = subprocess.Popen(
        [sys.executable, "-S", "-c", CHURN, "0.01", "30"], start_new_session=True
    )
    cap = owned.OwnedGroup.capture(proc.pid, deadline=time.monotonic() + 3.0)
    return proc, cap


def _reap(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=10)


def _widened(cap, *, until_retries):
    """Real `strict_census`, but census 2 is followed by ``WINDOW`` of sleep
    while fewer than ``until_retries`` cycles have been discarded."""
    calls = [0]

    def census(pgid, deadline):
        calls[0] += 1
        result = owned.strict_census(pgid, deadline)
        # The exact count: `sample_retries` keeps only the newest
        # `_SAMPLE_RETRY_ROWS` rows, so its length stops growing (review S2).
        retries = cap.probe.get("sample_cycles", {}).get("retries", 0)
        if calls[0] % 2 == 0 and retries < until_retries:
            time.sleep(WINDOW)
        return result

    cap.census = census
    return calls


real = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="real /proc fork-churn race is Linux-only"
)


@real
def test_real_churn_repeated_census_two_deaths_converge():
    # Four consecutive cycles each lose a member listed by census 2 to a real
    # exit before its sample; the three-cycle loop refused this (rc 126) at cycle 2.
    proc, cap = _churning_group()
    try:
        assert cap.last.status in ("ACQUIRED_POSITIVE", "VERIFIED"), cap.last
        time.sleep(0.2)
        _widened(cap, until_retries=owned._SAMPLE_RETRY_ROWS)
        started = time.monotonic()
        verdict = cap.refresh(deadline=started + 3.0)
        elapsed = time.monotonic() - started
    finally:
        _reap(proc)
    assert verdict.status == "VERIFIED", (verdict, cap.probe.get("sample_failure"))
    cycles = cap.probe["sample_cycles"]
    assert cycles["retries"] >= 4 and cycles["used"] == cycles["retries"] + 1, cycles
    assert all(row.get("rerun") for row in cap.probe["sample_retries"])
    assert elapsed < 3.0
    assert 0 < cycles["remaining_s"] < 3.0


@real
def test_real_churn_persisting_to_the_deadline_still_refuses():
    # Negative control (i) on real processes: the window never closes, so the
    # trigger persists; the deadline -- not the cap -- ends it, with a refusal.
    proc, cap = _churning_group()
    try:
        time.sleep(0.2)
        _widened(cap, until_retries=owned._SAMPLE_CYCLES)
        started = time.monotonic()
        verdict = cap.refresh(deadline=started + 1.5)
        elapsed = time.monotonic() - started
    finally:
        _reap(proc)
    assert verdict.status == "REFUSED", verdict
    assert verdict.reason == "Unknown:census member sample unreadable", verdict
    cycles = cap.probe["sample_failure"]["sample_cycles"]
    assert 1 < cycles["used"] < owned._SAMPLE_CYCLES, cycles
    # One more ~0.27 s cycle no longer fit, and the deadline was never overrun.
    assert 0 <= cycles["remaining_s"] < 2 * (WINDOW + 0.2), cycles
    assert elapsed < 1.5 + 0.1
