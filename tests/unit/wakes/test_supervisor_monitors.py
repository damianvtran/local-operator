"""The wake supervisor's MONITORS pass: an armed monitor re-engages its session.

Before this pass the supervisor read only the wakes index, so a session whose
runtime had idle-exited ticked none of its monitors until the operator opened
it again — measured at 260 minutes for the reply a watch was armed to catch
(docs/design/monitor-tool.md §10.4, reversed). These tests pin the decisions:
which monitor rows are due (COUNTERS first, not the index row), which are never
due (held, disabled, expired, ghost), that there is no staleness bound, that a
monitor alone keeps the supervisor up and sizes its sleep, and that a live
runtime is left alone with nothing written to the wake ledger.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.monitors import state as monitor_state
from local_operator.monitors import store as monitor_store
from local_operator.wakes import supervisor as sup
from local_operator.wakes.supervisor import (
    _due_sessions,
    _has_fireable_wakes,
    _load_and_reconcile_state,
    _next_wake_ms,
    fire_due_wakes,
)

NOW_MS = 1_800_000_000_000
DAY_MS = 86_400_000


def _make_session(config_dir: Path, session_id: str) -> None:
    from local_operator.resume import TRANSCRIPT_NAME

    directory = config_dir / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / TRANSCRIPT_NAME).write_text("", encoding="utf-8")


def _row(
    monitor_id: str = "m1",
    *,
    due: int | None,
    disabled: bool = False,
    until_at: int | None = None,
) -> dict[str, Any]:
    return {
        "id": monitor_id,
        "name": "watch",
        "tool": "bash",
        "arguments": {"command": "date -u"},
        "every_ms": 60_000,
        "until_at": until_at,
        "created_at": 1,
        "next_due_at": due,
        "disabled": disabled,
    }


def _arm(
    config_dir: Path,
    session_id: str,
    *,
    index_due: int | None,
    counters_due: int | None | str = "absent",
    disabled: bool = False,
    until_at: int | None = None,
    held: bool = False,
    ghost: bool = False,
) -> None:
    """Lay down one monitor entry (and optionally its counters file)."""
    if not ghost:
        _make_session(config_dir, session_id)
    monitor_store.write_entry(
        config_dir,
        session_id,
        cwd=str(config_dir),
        monitors=[_row(due=index_due, disabled=disabled, until_at=until_at)],
        preserve={"stopped_at": NOW_MS - 1} if held else None,
    )
    if counters_due != "absent":
        counters = {"schema": 1, "monitor_id": "m1", "next_due_at": counters_due}
        monitor_state.write_counters(config_dir, session_id, "m1", counters)


async def _no_live_owner(_config_dir: Path, _session_id: str) -> bool:
    return False


async def _not_quiet(config_dir, session_id, cwd=""):  # noqa: ANN001, ANN202
    """The probe's "engage" answer, for tests about the ENGAGEMENT after it.

    Every runtime-less monitor row is probed first now (wake boot economy); a
    real probe subprocess would read the wall clock, not these tests' NOW_MS.
    """
    return False


def _state(config_dir: Path) -> tuple[Any, ...]:
    return _load_and_reconcile_state(config_dir)


def _due(config_dir: Path, now_ms: int = NOW_MS) -> list[tuple[str, str, int]]:
    index, deliveries, spooled, triggers, monitors = _state(config_dir)
    return _due_sessions(
        index,
        now_ms,
        config_dir=config_dir,
        deliveries=deliveries,
        spooled=spooled,
        triggers=triggers,
        monitors=monitors,
    )


def _fireable(config_dir: Path, now_ms: int = NOW_MS) -> bool:
    index, deliveries, spooled, triggers, monitors = _state(config_dir)
    return _has_fireable_wakes(
        index,
        config_dir=config_dir,
        now_ms=now_ms,
        deliveries=deliveries,
        spooled=spooled,
        triggers=triggers,
        monitors=monitors,
    )


@pytest.fixture(autouse=True)
def _fresh_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """The backoff is module state; each test starts with none.

    ``raising=False`` so the fail-before run against a tree without the pass
    fails on the behaviour under test rather than erroring in setup.
    """
    backoff_cls = getattr(sup, "_MonitorBackoff", None)
    if backoff_cls is not None:
        monkeypatch.setattr(sup, "_monitor_backoff", backoff_cls(), raising=False)


# (a) ---------------------------------------------------------------------


def test_a_monitor_only_session_due_by_its_counters_is_due(tmp_path: Path) -> None:
    _arm(tmp_path, "monitoronly1", index_due=NOW_MS + DAY_MS, counters_due=NOW_MS - 1_000)
    assert _due(tmp_path) == [("monitoronly1", str(tmp_path), NOW_MS - 1_000)]


def test_a_row_with_no_counters_file_falls_back_to_the_index(tmp_path: Path) -> None:
    _arm(tmp_path, "freshlyarmed", index_due=NOW_MS - 500)
    assert _due(tmp_path) == [("freshlyarmed", str(tmp_path), NOW_MS - 500)]


# (b) ---------------------------------------------------------------------


def test_index_due_in_the_past_but_counters_in_the_future_is_not_due(tmp_path: Path) -> None:
    """The index is not rewritten on quiet ticks; trusting it would re-engage
    a healthy session on every slice."""
    _arm(tmp_path, "quietticker", index_due=NOW_MS - DAY_MS, counters_due=NOW_MS + 60_000)
    assert _due(tmp_path) == []


# (c) ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape",
    [
        {"held": True},
        {"disabled": True},
        {"until_at": NOW_MS - 1},
        {"ghost": True},
    ],
    ids=["held", "disabled", "expired", "ghost"],
)
def test_unfireable_monitors_are_neither_due_nor_holding_the_supervisor(
    tmp_path: Path, shape: dict[str, Any]
) -> None:
    _arm(tmp_path, "cannotfire01", index_due=NOW_MS - 1_000, counters_due=NOW_MS - 1_000, **shape)
    assert _due(tmp_path) == []
    assert _fireable(tmp_path) is False


def test_a_counters_disable_wins_over_an_enabled_index_row(tmp_path: Path) -> None:
    _arm(tmp_path, "disabledlate", index_due=NOW_MS - 1_000)
    monitor_state.write_counters(
        tmp_path,
        "disabledlate",
        "m1",
        {"schema": 1, "monitor_id": "m1", "next_due_at": None, "disabled": True},
    )
    assert _due(tmp_path) == []
    assert _fireable(tmp_path) is False


# (d) ---------------------------------------------------------------------


def test_a_monitor_overdue_by_more_than_seven_days_is_still_due(tmp_path: Path) -> None:
    """No staleness bound: a durable watch dark for days owes its check."""
    overdue = NOW_MS - 9 * DAY_MS
    _arm(tmp_path, "longdormant1", index_due=overdue, counters_due=overdue)
    assert _due(tmp_path) == [("longdormant1", str(tmp_path), overdue)]
    assert _fireable(tmp_path) is True


# (e) ---------------------------------------------------------------------


def test_an_armed_monitor_alone_keeps_the_supervisor_and_sizes_its_sleep(tmp_path: Path) -> None:
    due = NOW_MS + 30 * 60_000
    _arm(tmp_path, "onlymonitor1", index_due=NOW_MS - DAY_MS, counters_due=due)
    index, _deliveries, _spooled, _triggers, monitors = _state(tmp_path)
    assert index == {}
    assert _fireable(tmp_path) is True
    assert _next_wake_ms(index, monitors=monitors) == due


# (f) ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_live_runtime_is_not_engaged_and_nothing_is_ledgered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    async def fake_engage(session_id, cwd, work, **_kwargs):  # noqa: ANN001, ANN202
        calls.append(session_id)

    async def live(config_dir, session_id):  # noqa: ANN001, ANN202
        return True

    monkeypatch.setattr("local_operator.session.runtime.launch.engage_runtime", fake_engage)
    monkeypatch.setattr(sup, "_has_live_runtime", live)
    # Overdue past LIVE_STALL_WARN_S: the wake path would write an owed-fire
    # record here; a monitor must not.
    overdue = NOW_MS - 2 * DAY_MS
    _arm(tmp_path, "livesession1", index_due=overdue, counters_due=overdue)
    # The row IS due (so the no-engage below is the live rule, not a miss)...
    assert [row[0] for row in _due(tmp_path)] == ["livesession1"]

    # ...and the live runtime owns it: no engage, no ledger record.
    assert await fire_due_wakes(tmp_path, now_ms=NOW_MS) == 0
    assert calls == []
    from local_operator.wakes.deliveries import read_deliveries

    assert read_deliveries(tmp_path) == {}


@pytest.mark.asyncio
async def test_a_cold_monitor_session_is_engaged_with_a_monitor_schedule_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    works: list[Any] = []

    async def fake_engage(session_id, cwd, work, **_kwargs):  # noqa: ANN001, ANN202
        works.append((session_id, work))

    async def cold(config_dir, session_id):  # noqa: ANN001, ANN202
        return False

    monkeypatch.setattr("local_operator.session.runtime.launch.engage_runtime", fake_engage)
    monkeypatch.setattr(sup, "_has_live_runtime", cold)
    monkeypatch.setattr(sup, "_parked_monitors_quiet", _not_quiet)
    _arm(tmp_path, "coldmonitor1", index_due=NOW_MS - 1_000, counters_due=NOW_MS - 1_000)

    assert await fire_due_wakes(tmp_path, now_ms=NOW_MS) == 1
    assert [(sid, work.schedule_id) for sid, work in works] == [("coldmonitor1", "monitor:m1")]
    from local_operator.wakes.deliveries import read_deliveries

    assert read_deliveries(tmp_path) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("frozen_ms", [None, NOW_MS], ids=["resident", "diagnostic"])
async def test_a_failed_monitor_engage_backs_off_in_memory(
    frozen_ms: int | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[str] = []
    wall = NOW_MS / 1000
    monkeypatch.setattr(
        sup, "time", SimpleNamespace(time=lambda: wall, monotonic=sup.time.monotonic)
    )

    async def failing(session_id, cwd, work, **_kwargs):  # noqa: ANN001, ANN202
        nonlocal wall
        attempts.append(session_id)
        wall += 180  # A slow launch must not consume its own retry delay.
        raise RuntimeError(f"could not start a runtime for session {session_id}: boom")

    async def cold(config_dir, session_id):  # noqa: ANN001, ANN202
        return False

    monkeypatch.setattr("local_operator.session.runtime.launch.engage_runtime", failing)
    monkeypatch.setattr(sup, "_has_live_runtime", cold)
    monkeypatch.setattr(sup, "_parked_monitors_quiet", _not_quiet)
    _arm(tmp_path, "failingmon01", index_due=NOW_MS - 1_000, counters_due=NOW_MS - 1_000)

    await fire_due_wakes(tmp_path, now_ms=frozen_ms)
    assert attempts == ["failingmon01"]
    # Only the diagnostic clock stays frozen while the launch is in flight.
    outcome_ms = int(wall * 1000) if frozen_ms is None else frozen_ms
    retry_ms = outcome_ms + int(sup.MONITOR_ENGAGE_BACKOFF_S * 1000)
    assert _due(tmp_path, retry_ms - 1) == []
    assert [row[0] for row in _due(tmp_path, retry_ms)] == ["failingmon01"]
    from local_operator.wakes.deliveries import read_deliveries

    assert read_deliveries(tmp_path) == {}


def test_the_monitor_backoff_doubles_to_a_fifteen_minute_cap() -> None:
    backoff = sup._MonitorBackoff()
    delays = []
    for _ in range(10):
        backoff.note("s", "failed", now_ms=0)
        delays.append(backoff._delay_s["s"])
    assert delays[0] == sup.SLICE_S
    assert delays[1] == 2 * sup.SLICE_S
    assert max(delays) == 900.0
    backoff.note("s", "started", now_ms=0)
    assert not backoff.holds("s", 0)


def test_a_session_due_both_ways_is_engaged_once(tmp_path: Path) -> None:
    from local_operator.wakes.store import write_entry as write_wake_entry

    _arm(tmp_path, "bothways0001", index_due=NOW_MS - 1_000, counters_due=NOW_MS - 1_000)
    write_wake_entry(
        tmp_path,
        "bothways0001",
        cwd=str(tmp_path),
        schedules=[{"id": "w1", "message": "x", "next_due_at": NOW_MS - 2_000, "created_at": 1}],
    )
    assert [row[0] for row in _due(tmp_path)] == ["bothways0001"]


def test_an_orphaned_overdue_monitor_does_not_pin_the_sleep(tmp_path: Path) -> None:
    """MINOR-2: a ghost entry (no transcript) is never engaged, so its overdue
    due time must not size the sleep — it would hold the loop at one 10 s slice
    forever beside a real watch due an hour out."""
    real_due = NOW_MS + 3_600_000
    _arm(tmp_path, "realwatch001", index_due=real_due, counters_due=real_due)
    _arm(
        tmp_path,
        "orphanmon001",
        index_due=NOW_MS - DAY_MS,
        counters_due=NOW_MS - DAY_MS,
        ghost=True,
    )
    index, _deliveries, _spooled, _triggers, monitors = _state(tmp_path)
    assert _next_wake_ms(index, monitors=monitors, config_dir=tmp_path) == real_due


# ---------------------------------------------------------------------------
# PARKED sessions (2026-11-12): armed, not held, and probed before a reopen
# ---------------------------------------------------------------------------


def _park(config_dir: Path, session_id: str) -> None:
    entry = monitor_store.read_entry(config_dir, session_id)
    assert entry is not None
    monitor_store.write_entry(
        config_dir,
        session_id,
        cwd=entry["cwd"],
        monitors=entry["monitors"],
        preserve={**entry, "parked_at": NOW_MS - 5_000},
    )


def test_a_parked_monitor_session_stays_due_unlike_a_stopped_one(tmp_path: Path) -> None:
    _arm(tmp_path, "parkedmon001", index_due=NOW_MS - 1_000, counters_due=NOW_MS - 1_000)
    _park(tmp_path, "parkedmon001")
    _arm(tmp_path, "stoppedmon01", index_due=NOW_MS - 1_000, held=True)
    assert [row[0] for row in _due(tmp_path)] == ["parkedmon001"]


def test_a_parked_wake_entry_is_fired(tmp_path: Path) -> None:
    from local_operator.wakes import store as wake_store

    _make_session(tmp_path, "parkedwake01")
    wake_store.write_entry(
        tmp_path,
        "parkedwake01",
        cwd=str(tmp_path),
        schedules=[{"id": "w1", "message": "prod window", "next_due_at": NOW_MS - 1_000}],
        preserve={"parked_at": NOW_MS - 60_000},
    )
    assert [row[0] for row in _due(tmp_path)] == ["parkedwake01"]


@pytest.mark.asyncio
@pytest.mark.parametrize("quiet", [True, False])
async def test_a_parked_monitor_is_probed_first_and_engaged_only_when_not_quiet(
    quiet: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    works: list[Any] = []
    probed: list[str] = []
    cwds: list[str] = []

    async def fake_engage(session_id, cwd, work, **_kwargs):  # noqa: ANN001, ANN202
        works.append((session_id, work))

    async def cold(config_dir, session_id):  # noqa: ANN001, ANN202
        return False

    async def probe(config_dir, session_id, cwd=""):  # noqa: ANN001, ANN202
        probed.append(session_id)
        cwds.append(cwd)
        return quiet

    monkeypatch.setattr("local_operator.session.runtime.launch.engage_runtime", fake_engage)
    monkeypatch.setattr(sup, "_has_live_runtime", cold)
    monkeypatch.setattr(sup, "_parked_monitors_quiet", probe)
    _arm(tmp_path, "parkedmon002", index_due=NOW_MS - 1_000, counters_due=NOW_MS - 1_000)
    _park(tmp_path, "parkedmon002")

    await fire_due_wakes(tmp_path, now_ms=NOW_MS)
    assert probed == ["parkedmon002"]
    # The SESSION's cwd reaches the probe: MCP configs are discovered per cwd.
    assert cwds and cwds[0], "the probe must be told the session's cwd"
    assert [sid for sid, _work in works] == ([] if quiet else ["parkedmon002"])


@pytest.mark.asyncio
@pytest.mark.parametrize("quiet", [True, False])
async def test_an_unparked_cold_monitor_is_probed_and_booted_only_when_not_quiet(
    quiet: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wake boot economy: an idle-exited (NOT parked) session is probed first too.

    Before, only a park routed through the probe and every other runtime-less
    session was cold-booted to run its check (36.1% of all cold boots found
    nothing). Quiet: zero engagements. Not quiet: exactly one.
    """
    works: list[Any] = []
    probed: list[str] = []

    async def fake_engage(session_id, cwd, work, **_kwargs):  # noqa: ANN001, ANN202
        works.append(session_id)

    async def cold(config_dir, session_id):  # noqa: ANN001, ANN202
        return False

    async def probe(config_dir, session_id, cwd=""):  # noqa: ANN001, ANN202
        probed.append(session_id)
        return quiet

    monkeypatch.setattr("local_operator.session.runtime.launch.engage_runtime", fake_engage)
    monkeypatch.setattr(sup, "_has_live_runtime", cold)
    monkeypatch.setattr(sup, "_parked_monitors_quiet", probe)
    _arm(tmp_path, "coldmonitor2", index_due=NOW_MS - 1_000, counters_due=NOW_MS - 1_000)
    assert await fire_due_wakes(tmp_path, now_ms=NOW_MS) == (0 if quiet else 1)
    assert probed == ["coldmonitor2"]
    assert works == ([] if quiet else ["coldmonitor2"])


@pytest.mark.asyncio
async def test_monitor_sweeps_coalesce_queued_and_running_checks_until_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "changing-due"
    sweeper = sup._Sweeper(now_ms=NOW_MS)
    sweeper._semaphore = asyncio.Semaphore(0)
    calls: list[str] = []
    running: list[tuple[int, int]] = []

    def sweep() -> int:
        return sweeper.sweep(tmp_path, {}, NOW_MS, monitors=sup._read_monitor_index(tmp_path))

    async def probe(_root: Path, session_id: str, _cwd: str) -> bool:
        calls.append(session_id)
        if len(calls) == 1:
            # A sibling can become the oldest due row during the same probe.
            monitor_store.write_entry(
                tmp_path, sid, cwd=str(tmp_path), monitors=[_row("m2", due=NOW_MS - 1)]
            )
            running.append((sweep(), sweeper.in_flight))
        return True

    monkeypatch.setattr(sup, "_has_live_runtime", _no_live_owner)
    monkeypatch.setattr(sup, "_parked_monitors_quiet", probe)
    _arm(tmp_path, sid, index_due=NOW_MS - 3)
    try:
        assert sweep() == 1
        await asyncio.sleep(0)  # Waiting for a permit, not yet probing.
        _arm(tmp_path, sid, index_due=NOW_MS - 2)
        queued = sweep()
        sweeper._semaphore.release()
        await sweeper.drain()
        assert queued == 0
        assert running == [(0, 1)]
        assert calls == [sid]
        # A row missed by the probe's snapshot is still owed on the next pass.
        assert sweep() == 1
        await sweeper.drain()
        assert calls == [sid, sid]
    finally:
        await sweeper.shutdown()


@pytest.mark.asyncio
async def test_monitor_cancelled_before_start_releases_only_its_own_slot(tmp_path: Path) -> None:
    sweeper = sup._Sweeper()

    def queue(schedule: str, due: int = NOW_MS) -> bool:
        return sweeper.engage(tmp_path, "owner", "", due, NOW_MS, schedule_id=schedule)

    try:
        assert queue("monitor:m1")
        (task,) = sweeper._in_flight.values()
        task.cancel()  # The coroutine's own finally will never run.
        with pytest.raises(asyncio.CancelledError):
            await task
        assert sweeper.in_flight == 0
        assert queue("monitor:m1")
        assert not queue("")  # Same occurrence still dedupes across kinds.
        assert queue("", NOW_MS + 1)
        assert not queue("", NOW_MS + 1)
        # Two ACTIVE engagements fill the dispatcher.  A third row is retryable
        # later; it is not a pending task waiting on the semaphore.
        assert not queue("goal", NOW_MS + 2)
        assert ("owner", NOW_MS + 2) not in sweeper._in_flight
    finally:
        await sweeper.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["advanced", "held", "cancelled", "wedged", "live", "sibling"])
async def test_monitor_admission_rechecks_before_spending_a_probe(
    state: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "stale-admission"
    _arm(tmp_path, sid, index_due=NOW_MS - 1)
    sweeper = sup._Sweeper(now_ms=NOW_MS)
    probes: list[str] = []

    async def spawn(*args: str, **_kwargs: Any) -> Any:
        probes.append(args[args.index("--session") + 1])

        async def communicate() -> tuple[bytes, bytes]:
            return b'{"verdict":"quiet"}', b""

        return SimpleNamespace(pid=123, returncode=0, communicate=communicate)

    async def live(*_args: Any) -> bool:
        return state == "live"

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(sup, "_sweep_probe_group", lambda *_: None)
    monkeypatch.setattr(sup, "_has_live_runtime", live)
    monkeypatch.setattr(
        sup, "wedged_runtime", lambda *_: (123, 60.0) if state == "wedged" else None
    )
    assert sweeper.sweep(tmp_path, {}, NOW_MS, monitors=sup._read_monitor_index(tmp_path)) == 1
    # Invalidate the admission snapshot before yielding to the queued task.
    if state == "advanced":
        _arm(tmp_path, sid, index_due=NOW_MS - 1, counters_due=NOW_MS + 60_000)
    elif state == "held":
        _arm(tmp_path, sid, index_due=NOW_MS - 1, held=True)
    elif state == "cancelled":
        assert monitor_store.remove_entry(tmp_path, sid)
    elif state == "sibling":
        monitor_store.write_entry(
            tmp_path, sid, cwd=str(tmp_path), monitors=[_row("m2", due=NOW_MS)]
        )
    assert await sweeper.drain() == 0
    assert probes == ([sid] if state == "sibling" else [])
    assert sup._monitor_backoff.holds(sid, NOW_MS) == (state == "wedged")


@pytest.mark.asyncio
@pytest.mark.parametrize("verdict", ["changed", "failed", "quiet", "cancel"])
async def test_monitor_probe_hands_its_slot_to_engage_or_releases_it(
    verdict: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Two probes fill ACTIVE capacity; a retry enters only a released slot."""
    due = NOW_MS - 15_500
    wall, monotonic = NOW_MS / 1000, 0.0
    monkeypatch.setattr(
        sup, "time", SimpleNamespace(time=lambda: wall, monotonic=lambda: monotonic)
    )
    caplog.set_level("INFO", logger=sup.__name__)
    events: list[str] = []
    active: set[str] = set()
    peak = 0
    both_probing = asyncio.Event()
    verdict_ready = asyncio.Event()
    next_stage = asyncio.Event()
    finish = asyncio.Event()

    def enter(stage: str) -> None:
        nonlocal peak
        events.append(stage)
        active.add(stage)
        peak = max(peak, len(active))

    async def create_probe(*args: str, **_kwargs: Any) -> Any:
        session_id = args[args.index("--session") + 1]
        stage = f"{session_id}:probe"
        enter(stage)
        if len(events) == 2:
            both_probing.set()
        if session_id == "bystander":
            next_stage.set()
        if session_id == "target" and verdict == "failed":
            try:
                await verdict_ready.wait()
                raise OSError("synthetic probe start failure")
            finally:
                active.remove(stage)

        async def communicate() -> tuple[bytes, bytes]:
            try:
                if session_id == "target":
                    await verdict_ready.wait()
                    if verdict == "changed":
                        return b'{"verdict":"engage","why":"m1: changed"}', b""
                else:
                    await finish.wait()
                return b'{"verdict":"quiet"}', b""
            finally:
                active.remove(stage)

        return SimpleNamespace(pid=123, returncode=0, communicate=communicate)

    async def engage(session_id: str, _cwd: str, work: Any, **_kwargs: Any) -> None:
        nonlocal monotonic
        assert work.schedule_id == "monitor:m1"
        stage = f"{session_id}:engage"
        enter(stage)
        next_stage.set()
        try:
            await finish.wait()
            monotonic += 3.25
        finally:
            active.remove(stage)

    async def reap_probe(_proc: Any) -> None:
        events.append("probe:reaped")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_probe)
    monkeypatch.setattr(sup, "_sweep_probe_group", lambda _pid: None)
    monkeypatch.setattr(sup, "_reap_probe", reap_probe)
    # This test is about permit ownership, not registry startup or disk reads.
    # The post-probe matrix below exercises those ownership and store decisions.
    monkeypatch.setattr(sup, "_has_live_runtime", _no_live_owner)
    monkeypatch.setattr(sup, "wedged_runtime", lambda *_args: None)
    monkeypatch.setattr(sup, "_monitor_entry_is_parked", lambda *_args: False)
    monkeypatch.setattr(sup, "_session_exists", lambda *_args: True)
    monkeypatch.setattr(sup, "_monitor_still_due", lambda *_args: True)
    # Resolve _engage_one's lazy launch import before starting the event waits.
    monkeypatch.setattr("local_operator.session.runtime.launch.engage_runtime", engage)
    sweeper = sup._Sweeper()

    def queue(session_id: str) -> bool:
        return sweeper.engage(
            tmp_path,
            session_id,
            str(tmp_path),
            due,
            NOW_MS,
            schedule_id="monitor:m1",
            probe_first=True,
        )

    try:
        assert queue("target")
        assert queue("resident")
        await asyncio.wait_for(both_probing.wait(), 5)
        assert not queue("bystander")
        assert ("bystander", due) not in sweeper._in_flight
        assert set(events) == {"target:probe", "resident:probe"}
        wall = (due + 2_500_000) / 1000
        monotonic = 40.0  # Time spent before launch is not startup time.
        if verdict == "cancel":
            target = sweeper._in_flight["target", due]
            target.cancel()
            with pytest.raises(asyncio.CancelledError):
                await target
            assert "probe:reaped" in events
        else:
            verdict_ready.set()
        if verdict in {"changed", "failed"}:
            await asyncio.wait_for(next_stage.wait(), 5)
            assert events[-1] == "target:engage", events
            assert "bystander:probe" not in events
        finish.set()
        # Reap the initial ACTIVE pair, then retry the deferred row through the
        # same public engage seam.  No waiter was accumulated while full.
        assert await asyncio.wait_for(sweeper.drain(), 5) == int(verdict in {"changed", "failed"})
        next_stage.clear()
        assert queue("bystander")
        await asyncio.wait_for(next_stage.wait(), 5)
        assert events[-1] == "bystander:probe", events
        assert await asyncio.wait_for(sweeper.drain(), 5) == int(verdict in {"changed", "failed"})
        assert peak == 2
        assert sweeper.in_flight == 0
        if verdict in {"changed", "failed"}:
            engaging = next(m for m in caplog.messages if m.startswith("engaging target:"))
            started = next(
                m for m in caplog.messages if m.startswith("started a runtime for target ")
            )
            assert "2500.0s overdue" in engaging
            assert "2500.0s overdue, took 3.2s" in started
    finally:
        await sweeper.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "after_probe",
    ["live", "ghost", "wedged", "stopped", "cancelled", "disabled", "advanced", "sibling"],
)
async def test_nonquiet_probe_still_needs_current_monitor_work_and_no_owner(
    after_probe: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from local_operator.resume import TRANSCRIPT_NAME
    from local_operator.wakes.deliveries import read_deliveries

    session_id = "probe-race"
    due = NOW_MS - 15_500
    _arm(tmp_path, session_id, index_due=due)
    probing, release = asyncio.Event(), asyncio.Event()
    launched: list[str] = []
    caplog.set_level("INFO", logger=sup.__name__)

    async def probe(*_args: Any) -> bool:
        probing.set()
        await release.wait()
        return False

    async def live(*_args: Any) -> bool:
        return release.is_set() and after_probe == "live"

    def wedge(*_args: Any) -> tuple[int, float] | None:
        return (123, 60.0) if release.is_set() and after_probe == "wedged" else None

    async def launch(sid: str, *_args: Any, **_kwargs: Any) -> None:
        launched.append(sid)

    monkeypatch.setattr(sup, "_parked_monitors_quiet", probe)
    monkeypatch.setattr(sup, "_has_live_runtime", live)
    monkeypatch.setattr(sup, "wedged_runtime", wedge)
    monkeypatch.setattr("local_operator.session.runtime.launch.engage_runtime", launch)
    task = asyncio.create_task(fire_due_wakes(tmp_path, now_ms=NOW_MS))
    try:
        await asyncio.wait_for(probing.wait(), 5)
        if after_probe == "ghost":
            (tmp_path / "sessions" / session_id / TRANSCRIPT_NAME).unlink()
        elif after_probe == "stopped":
            _arm(tmp_path, session_id, index_due=due, held=True)
        elif after_probe == "cancelled":
            assert monitor_store.remove_entry(tmp_path, session_id)
        elif after_probe == "disabled":
            _arm(tmp_path, session_id, index_due=due, disabled=True)
        elif after_probe == "advanced":
            _arm(tmp_path, session_id, index_due=due, counters_due=NOW_MS + 60_000)
        elif after_probe == "sibling":
            # The originally selected row is gone but the probe was for the
            # whole session. Its remaining armed row can still need the boot.
            monitor_store.write_entry(
                tmp_path, session_id, cwd=str(tmp_path), monitors=[_row("m2", due=due + 1)]
            )
        release.set()
        assert await asyncio.wait_for(task, 5) == int(after_probe == "sibling")
        assert launched == ([session_id] if after_probe == "sibling" else [])
        if after_probe in {"live", "ghost", "wedged", "sibling"}:
            # Explicit diagnostic time stays frozen even while the probe yields.
            assert any("15.5s overdue" in msg for msg in caplog.messages)
        assert read_deliveries(tmp_path) == {}
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("advance_on", "frozen_ms", "expected_starts"),
    [
        pytest.param("handoff", None, 0, id="live-clock-crosses-expiry-at-handoff"),
        pytest.param("store-read", None, 0, id="live-clock-crosses-expiry-during-read"),
        pytest.param("handoff", NOW_MS, 1, id="frozen-clock-ignores-wall-time"),
    ],
)
async def test_monitor_boot_rechecks_expiry_after_the_worker_reads_current_rows(
    advance_on: str,
    frozen_ms: int | None,
    expected_starts: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = "expiring-monitor"
    due = NOW_MS - 1
    _arm(tmp_path, session_id, index_due=due, counters_due=due, until_at=NOW_MS + 1_000)
    wall = NOW_MS / 1000
    probed = rechecking = False
    rechecked_at: list[float] = []
    launched: list[str] = []
    real_to_thread = asyncio.to_thread
    real_read_counters = monitor_state.read_counters

    def read_counters(config_dir: Path, sid: str, monitor_id: str) -> dict[str, Any] | None:
        nonlocal wall
        counters = real_read_counters(config_dir, sid, monitor_id)
        if rechecking:
            # Counter I/O happens during iteration, not when effective_rows is called.
            if advance_on == "store-read":
                wall += 10
            rechecked_at.append(wall)
        return counters

    async def probe(*_args: Any) -> bool:
        nonlocal probed
        probed = True
        return False

    async def to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        nonlocal rechecking, wall
        if probed and func is sup._monitor_still_due:
            # Call arguments are already evaluated. Advance at this boundary
            # without sleeping or relying on actual thread-pool latency.
            assert wall == NOW_MS / 1000
            rechecking = True
            if advance_on == "handoff":
                wall += 10
        return await real_to_thread(func, *args, **kwargs)

    async def launch(sid: str, *_args: Any, **_kwargs: Any) -> None:
        launched.append(sid)

    monkeypatch.setattr(
        sup, "time", SimpleNamespace(time=lambda: wall, monotonic=sup.time.monotonic)
    )
    monkeypatch.setattr(sup, "_parked_monitors_quiet", probe)
    monkeypatch.setattr(sup, "_has_live_runtime", _no_live_owner)
    monkeypatch.setattr(sup, "wedged_runtime", lambda *_args: None)
    monkeypatch.setattr(monitor_state, "read_counters", read_counters)
    monkeypatch.setattr(asyncio, "to_thread", to_thread)
    monkeypatch.setattr("local_operator.session.runtime.launch.engage_runtime", launch)

    assert await fire_due_wakes(tmp_path, now_ms=frozen_ms) == expected_starts
    assert rechecked_at == [NOW_MS / 1000 + 10]
    assert launched == ([session_id] if expected_starts else [])


@pytest.mark.asyncio
async def test_a_wake_row_is_never_routed_through_the_monitor_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Negative control: the probe is for monitor rows; a due WAKE engages as before."""
    from local_operator.wakes.store import write_entry as write_wake

    works: list[str] = []

    async def fake_engage(session_id, cwd, work, **_kwargs):  # noqa: ANN001, ANN202
        works.append(session_id)

    async def cold(config_dir, session_id):  # noqa: ANN001, ANN202
        return False

    async def probe(config_dir, session_id, cwd=""):  # noqa: ANN001, ANN202
        raise AssertionError("a wake row must not be probed")

    monkeypatch.setattr("local_operator.session.runtime.launch.engage_runtime", fake_engage)
    monkeypatch.setattr(sup, "_has_live_runtime", cold)
    monkeypatch.setattr(sup, "_parked_monitors_quiet", probe)
    _make_session(tmp_path, "wakeonly0001")
    write_wake(
        tmp_path,
        "wakeonly0001",
        cwd=str(tmp_path),
        schedules=[{"id": "w1", "message": "m", "next_due_at": NOW_MS - 1_000, "created_at": 1}],
    )
    assert await fire_due_wakes(tmp_path, now_ms=NOW_MS) == 1
    assert works == ["wakeonly0001"]


@pytest.mark.asyncio
async def test_a_cancelled_parked_probe_is_reaped_and_the_cancellation_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-5: shutdown mid-probe kills the probe's group and never engages the session."""
    import os
    import signal
    import sys

    async def cold(config_dir, session_id):  # noqa: ANN001, ANN202
        return False

    real_exec = asyncio.create_subprocess_exec
    started: list[Any] = []

    async def slow_probe(*_args: Any, **kwargs: Any) -> Any:
        # A real child in its own session, standing in for a check that hangs.
        proc = await real_exec(sys.executable, "-c", "import time; time.sleep(60)", **kwargs)
        started.append(proc)
        return proc

    monkeypatch.setattr(sup, "_has_live_runtime", cold)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", slow_probe)
    task = asyncio.ensure_future(sup._parked_monitors_quiet(tmp_path, "cancelme0001"))
    for _ in range(200):
        if started:
            break
        await asyncio.sleep(0.01)
    assert started, "probe subprocess never started"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    proc = started[0]
    assert proc.returncode == -signal.SIGKILL
    with pytest.raises(ProcessLookupError):
        os.kill(proc.pid, 0)


def test_the_parked_probe_env_is_rerooted_and_carries_no_owner_stamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hash parity needs the probe on the probed root; an owner stamp would let
    the supervisor's ownership sweep treat a probe (or its stdio MCP server) as
    one of its runtimes."""
    from local_operator.paths import CONFIG_DIR_ENV
    from local_operator.wakes.owned_runtimes import OWNER_ENV, SUPERVISOR_PID_ENV

    monkeypatch.setenv(OWNER_ENV, "tok")
    monkeypatch.setenv(SUPERVISOR_PID_ENV, "1")
    monkeypatch.setenv(CONFIG_DIR_ENV, "/elsewhere")
    env = sup._parked_probe_env(tmp_path)
    assert env[CONFIG_DIR_ENV] == str(tmp_path)
    assert OWNER_ENV not in env and SUPERVISOR_PID_ENV not in env
