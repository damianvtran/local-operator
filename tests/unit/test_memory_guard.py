"""Unit tests for the per-command memory guard.

Everything here drives the guard through its INJECTABLE seams (``runner`` and
``footprint_probe``) exactly as ``mobile/resources.py``'s tests do — no test
forks a real ``ps`` or spawns a real memory hog. The one integration seam that
does spawn real processes (``execute_bash``) is exercised separately; this file
pins the arithmetic and the DECISION, which is where the guard can be wrong in a
way no live process would reveal.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from local_operator import memory_guard as mg


def _fake_runner(*, vm_stat: str = "", swapusage: str = "", ps: str = "") -> mg.Runner:
    """A runner that answers the three probes the guard makes, by argv[0]/[1].

    A keyed fake rather than a sequence: a guard tick can call ``ps`` twice (fast
    arm then fidelity arm) and a positional fake would desynchronise the moment
    the call order changed — which is exactly the sort of brittleness that would
    make a green test hide a broken tick.
    """

    def run(argv: list[str]) -> tuple[int, str]:
        if argv[:1] == ["vm_stat"]:
            return (0, vm_stat) if vm_stat else (1, "")
        if argv[:1] == ["sysctl"]:
            return (0, swapusage) if swapusage else (1, "")
        if argv[:1] == ["ps"]:
            return (0, ps) if ps else (1, "")
        return 1, ""

    return run


# ---------------------------------------------------------------------------
# Budget arithmetic
# ---------------------------------------------------------------------------

#: A 36 GiB host with ~6.5 GiB available, matching the contract's worked numbers
#: and this host's measured state on 2026-09-21.
_VM_STAT_36G = "\n".join(
    [
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)",
        "Pages free:                              180000.",
        "Pages speculative:                        40000.",
        "File-backed pages:                       235000.",
    ]
)


def _pin_host(
    monkeypatch: pytest.MonkeyPatch,
    *,
    available_mb: int | None,
    total_mb: int | None,
    free_swap_mb: int | None = None,
) -> None:
    """Pin the three host probes so the arithmetic is platform-independent.

    ``compute_budget`` resolves ``_total_memory_mb``/``_available_memory_mb``/
    ``_free_swap_mb`` by GLOBAL NAME at call time, and the available/swap arms
    branch on ``sys.platform`` internally — so feeding a fake ``runner`` pins the
    parsing on macOS but does nothing on Linux, where the arm reads
    ``/proc/meminfo`` and ignores the runner. A test that wants to assert the
    ARITHMETIC (not the parsing) must therefore pin these functions, or it passes
    on this 36 GiB macOS host and fails on the 16 GiB Linux CI runner — which is
    exactly what happened in CI round 1. The parsing itself is covered separately,
    below, with ``sys.platform`` pinned to darwin.
    """
    monkeypatch.setattr(mg, "_total_memory_mb", lambda: total_mb)
    monkeypatch.setattr(mg, "_available_memory_mb", lambda runner: available_mb)
    monkeypatch.setattr(mg, "_free_swap_mb", lambda runner: free_swap_mb)


def test_budget_on_a_36gib_host_exceeds_the_command_floor_at_sampled_pressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """3,675 MB available yields a dynamic 2,651 MB limit, not a fixed cap."""
    _pin_host(monkeypatch, available_mb=3675, total_mb=36864, free_swap_mb=1192)
    budget = mg.compute_budget()
    assert budget.source == "auto"
    assert budget.total_mb == 36864
    assert budget.available_mb == 3675
    assert budget.reserve_mb == 1024
    assert budget.ceiling_mb == 2651
    assert budget.ceiling_mb > 1100
    assert budget.soft_mb == int(2651 * mg._SOFT_FRACTION)
    assert "0.75 x 3675 MB available" in budget.reason


def test_budget_on_a_small_host_tracks_pressure_but_keeps_command_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An 8 GiB host preserves the 64 MB minimum for ordinary commands."""
    _pin_host(monkeypatch, available_mb=1050, total_mb=8192, free_swap_mb=800)
    budget = mg.compute_budget()
    assert budget.reserve_mb == 512
    assert budget.ceiling_mb == 538  # min(787, 1050-512, 2048)

    _pin_host(monkeypatch, available_mb=500, total_mb=8192, free_swap_mb=400)
    pressured = mg.compute_budget()
    assert pressured.reserve_mb == 512
    assert pressured.ceiling_mb == mg._MIN_CEILING_MB
    assert "64 MB floor" in pressured.reason

    # Even a consumer-specific floor cannot defeat the physical host bound.
    capped_floor = mg.compute_budget(floor_mb=4096)
    assert capped_floor.ceiling_mb == 2048
    assert "requested floor 4096 MB limited by physical cap" in capped_floor.reason


def test_budget_on_a_roomy_host_stops_at_physical_memory_fraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A very idle 36 GiB host still limits one command to 25% of physical RAM."""
    _pin_host(monkeypatch, available_mb=36864, total_mb=36864, free_swap_mb=1192)
    budget = mg.compute_budget()
    assert budget.reserve_mb == 1024
    assert budget.ceiling_mb == 9216
    assert "0.25 x 36864 MB physical cap" in budget.reason


def test_the_darwin_available_arm_counts_free_speculative_and_file_backed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The macOS parsing itself: ``free + speculative + file-backed``, and NOT
    ``inactive``.

    ``_platform`` is pinned to darwin so this exercises the vm_stat parse on
    any host without mutating the shared ``sys`` module (review round 1, n2).
    Counting ``inactive`` reported 8,137 MB of headroom at a moment the host had
    452 MB genuinely free, so a probe answer carrying a huge inactive line must
    NOT raise the number.
    """
    monkeypatch.setattr(mg, "_platform", lambda: "darwin")
    vm_inactive = "\n".join(
        [
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)",
            "Pages free:                               30000.",
            "Pages speculative:                        10000.",
            "File-backed pages:                        10000.",
            "Pages inactive:                          500000.",  # must be ignored
        ]
    )
    available = mg._available_memory_mb(_fake_runner(vm_stat=vm_inactive))
    # 50000 pages x 16 KiB = 800,000,000 B -> 781 MB (floored), NOT ~8 GB.
    assert available == 781


def test_the_darwin_available_arm_reads_the_header_page_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The page size comes from ``vm_stat``'s header, never a hardcoded 4096.

    This host uses 16 KiB pages, so a fixed 4096 would under-report by 4x.
    ``_platform`` is pinned so the parse runs on any host without touching the
    shared ``sys`` module (review round 1, n2).
    """
    monkeypatch.setattr(mg, "_platform", lambda: "darwin")
    vm_4k = "\n".join(
        [
            "Mach Virtual Memory Statistics: (page size of 4096 bytes)",
            "Pages free:                               30000.",
            "Pages speculative:                        10000.",
            "File-backed pages:                        10000.",
        ]
    )
    assert mg._available_memory_mb(_fake_runner(vm_stat=vm_4k)) == 195  # 50000x4096 B


def test_swap_free_is_a_pressure_floor_never_spendable_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Low free swap LOWERS the ceiling; it is never added to it (§3.3)."""
    _pin_host(monkeypatch, available_mb=7109, total_mb=36864, free_swap_mb=1192)
    healthy = mg.compute_budget()
    _pin_host(monkeypatch, available_mb=7109, total_mb=36864, free_swap_mb=64)
    pressured = mg.compute_budget()
    assert pressured.ceiling_mb < healthy.ceiling_mb
    # Free swap is a FLOOR on the effective available, not an addition: the
    # effective arm is min(available, free_swap + the 256 MB floor).
    assert pressured.available_mb == 7109  # reported arm unchanged


def _fake_meminfo(
    monkeypatch: pytest.MonkeyPatch, *, available_mb: int, swap_total_mb: int, swap_free_mb: int
) -> None:
    """Serve a synthetic ``/proc/meminfo`` to the Linux probe arms.

    The Linux arms read the file directly (no runner seam), so the module-global
    ``open`` is shadowed for that ONE path; every other path falls through to the
    real builtin. ``_platform`` is pinned to linux so the parse runs on macOS too.
    """
    import builtins

    text = (
        "MemTotal:       16081288 kB\n"
        f"MemAvailable:   {available_mb * 1024} kB\n"
        f"SwapTotal:      {swap_total_mb * 1024} kB\n"
        f"SwapFree:       {swap_free_mb * 1024} kB\n"
    )
    real_open = builtins.open

    def fake_open(path, *args, **kwargs):  # type: ignore[no-untyped-def]
        if path == "/proc/meminfo":
            import io

            return io.StringIO(text)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(mg, "_platform", lambda: "linux")
    monkeypatch.setattr(mg, "open", fake_open, raising=False)


def test_a_swapless_linux_host_is_not_swap_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``SwapTotal: 0`` is "no swap", not "swap ran out" (lop-remote-node-2).

    Measured 2026-10-28 on a 16 GB node with 13.5 GB MemAvailable and no swap:
    the probe read ``SwapFree: 0`` as exhaustion, the pressure floor cut the
    effective available to 256 MB, and every bash command was capped at the 64 MB
    floor, which killed ``lop network credentials`` (~92 MB peak). Only the
    physical arms may bind on such a host.
    """
    _fake_meminfo(monkeypatch, available_mb=13493, swap_total_mb=0, swap_free_mb=0)
    monkeypatch.setattr(mg, "_total_memory_mb", lambda: 15704)
    assert mg._free_swap_mb(_fake_runner()) is None
    budget = mg.compute_budget()
    assert budget.available_mb == 13493
    assert "swap-pressure floor" not in budget.reason
    # 0.25 x 15704 MB physical cap binds, not the 64 MB command floor.
    assert budget.ceiling_mb == 3926


def test_a_linux_host_whose_swap_ran_dry_is_still_floored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The protected case survives: swap exists (total > 0) and is ~exhausted."""
    _fake_meminfo(monkeypatch, available_mb=13493, swap_total_mb=4096, swap_free_mb=0)
    monkeypatch.setattr(mg, "_total_memory_mb", lambda: 15704)
    assert mg._free_swap_mb(_fake_runner()) == 0
    budget = mg.compute_budget()
    assert "swap-pressure floor (free swap 0 MB)" in budget.reason
    assert budget.ceiling_mb == mg._MIN_CEILING_MB


def test_the_darwin_swap_arm_reads_no_swap_file_as_no_swap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """macOS before ``dynamic_pager`` creates a swap file reports ``total = 0``;
    that is no pool, not an exhausted one. A real pool still reports its free."""
    monkeypatch.setattr(mg, "_platform", lambda: "darwin")
    no_file = "total = 0.00M  used = 0.00M  free = 0.00M  (encrypted)"
    assert mg._free_swap_mb(_fake_runner(swapusage=no_file)) is None
    dry = "total = 5120.00M  used = 5108.00M  free = 12.00M  (encrypted)"
    assert mg._free_swap_mb(_fake_runner(swapusage=dry)) == 12
    gib = "total = 2.00G  used = 1.50G  free = 0.50G  (encrypted)"
    assert mg._free_swap_mb(_fake_runner(swapusage=gib)) == 512


def test_admission_on_a_swapless_host_reports_no_swap_rather_than_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Admission shares the probe: a swapless host says "no measurable swap"
    instead of "0 MB of free swap", and its headroom is MemAvailable alone."""
    _fake_meminfo(monkeypatch, available_mb=200, swap_total_mb=0, swap_free_mb=0)
    decision = mg.admission_check("a session runtime", floor_mb=384)
    assert not decision.admitted
    assert decision.swap_free_mb is None
    assert "no measurable swap" in decision.reason


def test_small_device_floor_keeps_ordinary_commands_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An 8 GiB host at ~1 GiB available resolves below the floor; the floor
    keeps it usable (§10's small-device risk)."""
    # available 500 MB, total 8192 MB -> reserve 512, so available - reserve is
    # negative and the 64 MB floor keeps an ordinary command alive.
    _pin_host(monkeypatch, available_mb=500, total_mb=8192, free_swap_mb=400)
    budget = mg.compute_budget()
    assert budget.ceiling_mb == mg._MIN_CEILING_MB
    assert "floor" in budget.reason
    assert str(mg._MIN_CEILING_MB) in budget.reason


def test_the_floor_is_the_callers_judgement_not_a_constant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller whose command is not an ordinary one names its own floor.

    The build path is the case in the tree (``mobile.install._STEP_MEMORY_FLOOR_MB``):
    a package-manager child costs ~121 MB before it does anything measurable, so
    the bash tool's 64 MB floor would kill a legitimate build step on a pressured
    host — and report it with a remedy its reader cannot action. The floor is a
    PARAMETER rather than a second calculation so that the reserve arithmetic keeps
    ONE owner; this pins that the arithmetic itself is untouched and that only the
    bar it may not fall below moves.
    """
    _pin_host(monkeypatch, available_mb=500, total_mb=8192, free_swap_mb=400)
    default = mg.compute_budget()
    assert default.ceiling_mb == mg._MIN_CEILING_MB
    raised = mg.compute_budget(floor_mb=256)
    assert raised.ceiling_mb == 256
    assert "256 MB floor" in raised.reason
    # Same host, same reserve: the floor is the ONLY term that moved.
    assert (raised.total_mb, raised.reserve_mb, raised.available_mb) == (
        default.total_mb,
        default.reserve_mb,
        default.available_mb,
    )
    # And a floor above the computed ceiling does not fire where the ceiling is
    # already higher than it: the floor is a minimum, never a target.
    _pin_host(monkeypatch, available_mb=7109, total_mb=36864)
    assert mg.compute_budget(floor_mb=256).ceiling_mb == mg.compute_budget().ceiling_mb


# ---------------------------------------------------------------------------
# Resolution order: override / manual / disabled / unmeasurable
# ---------------------------------------------------------------------------


def test_per_call_override_wins_and_needs_no_host_probe() -> None:
    budget = mg.compute_budget(override_mb=512, runner=_fake_runner())
    assert budget.source == "override"
    assert budget.ceiling_mb == 512


def test_per_call_zero_disables_for_that_command_only() -> None:
    budget = mg.compute_budget(override_mb=0, runner=_fake_runner())
    assert budget.source == "disabled"
    assert budget.ceiling_mb == 0


def test_the_override_and_manual_arms_spend_no_host_probe() -> None:
    """An explicit ceiling must not fork ``vm_stat``/read ``/proc`` (m4).

    The arms that already know the number do not need the host's memory, so a
    probe that RAISES proves the arms never reach it.
    """

    def exploding_runner(argv: list[str]) -> tuple[int, str]:
        raise AssertionError(f"host probe must not run for an explicit ceiling: {argv}")

    override = mg.compute_budget(override_mb=512, runner=exploding_runner)
    assert override.source == "override" and override.ceiling_mb == 512
    assert override.available_mb is None  # cosmetic field honestly unset
    manual = mg.compute_budget(mode="manual", limit_mb=256, runner=exploding_runner)
    assert manual.source == "manual" and manual.ceiling_mb == 256
    assert manual.available_mb is None


def test_enabled_false_disables_the_guard() -> None:
    budget = mg.compute_budget(enabled=False, runner=_fake_runner())
    assert budget.source == "disabled"


def test_the_off_switch_beats_a_positive_per_call_override() -> None:
    """``enabled=False`` + a positive ``memory_mb`` is DISABLED (QA round 1, Q1).

    ``enabled`` is the machine-wide MASTER SWITCH (contract §6/§7), checked
    before a positive override, so a per-call ceiling cannot overrule it. This
    pins the precedence the docstring now states, so the two cannot drift back
    apart.
    """
    budget = mg.compute_budget(enabled=False, override_mb=64, runner=_fake_runner())
    assert budget.source == "disabled"
    assert budget.ceiling_mb == 0
    # `memory_mb=0` against a positive config is the OTHER direction and is
    # covered above; here the config switch wins over the per-call number.


def test_manual_mode_uses_limit_mb() -> None:
    budget = mg.compute_budget(mode="manual", limit_mb=1234, runner=_fake_runner())
    assert budget.source == "manual"
    assert budget.ceiling_mb == 1234


def test_manual_mode_with_zero_limit_falls_through_to_auto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`limit_mb=0` means "use the auto ceiling", never "zero"."""
    _pin_host(monkeypatch, available_mb=7109, total_mb=36864, free_swap_mb=1192)
    budget = mg.compute_budget(mode="manual", limit_mb=0)
    assert budget.source == "auto"


def test_unmeasurable_host_degrades_to_disabled_never_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F8/F11: no probe answers -> disabled, not a guessed ceiling."""
    _pin_host(monkeypatch, available_mb=None, total_mb=None, free_swap_mb=None)
    budget = mg.compute_budget()
    assert budget.source == "disabled"
    assert budget.ceiling_mb == 0


# ---------------------------------------------------------------------------
# group_rss_bytes: membership, unknowns, fail-closed
# ---------------------------------------------------------------------------

_PS_TABLE = "\n".join(
    [
        "  100   100   10240",  # group leader, 10 MiB
        "  101   100   20480",  # same group, 20 MiB
        "  102   102  999999",  # another group — must NOT be counted
    ]
)


def test_group_rss_sums_only_the_named_group() -> None:
    total = mg.group_rss_bytes(100, runner=_fake_runner(ps=_PS_TABLE))
    assert total == (10240 + 20480) * 1024


def test_group_rss_returns_none_when_the_group_is_gone() -> None:
    """A vanished group is GONE, not zero and not huge."""
    table = "  102   102  999999"
    assert mg.group_rss_bytes(100, runner=_fake_runner(ps=table)) is None


def test_group_rss_returns_none_on_a_failed_probe() -> None:
    assert mg.group_rss_bytes(100, runner=_fake_runner()) is None


# ---------------------------------------------------------------------------
# The kill decision: measured-over kills, unknown NEVER kills
# ---------------------------------------------------------------------------


def _guard(ceiling_mb: int = 100, ps: str = "") -> mg.Guard:
    budget = mg.Budget(
        ceiling_mb=ceiling_mb,
        soft_mb=int(ceiling_mb * 0.8),
        available_mb=4096,
        total_mb=16384,
        reserve_mb=2048,
        source="auto",
        reason="test",
    )
    return mg.Guard(
        100,
        budget,
        runner=_fake_runner(ps=ps),
        footprint_probe=lambda pid: None,
        group_probe=lambda pgid: None,
    )


@pytest.mark.asyncio
async def test_over_budget_reading_kills() -> None:
    # 200 MiB in the group against a 100 MB ceiling.
    ps = "  100   100   204800"
    guard = _guard(100, ps=ps)
    sample = await guard.sample()
    assert sample.bytes_used == 204800 * 1024
    assert guard.should_kill(sample) is True


def test_sample_sync_is_the_same_read_for_a_caller_with_no_event_loop() -> None:
    """``sample_sync`` is the reading the build path takes, and it is the SAME one.

    ``mobile.install``'s step wait is synchronous — there is no loop for
    ``asyncio.to_thread`` to be scheduled on — so the async face cannot be the only
    one. Equality with the async reading is the property that matters: a sync arm
    that drifted from the guarded-bash arm would be a second guard, not a reuse.
    """
    ps = "  100   100   204800"
    guard = _guard(100, ps=ps)
    sample = guard.sample_sync()
    assert sample.bytes_used == 204800 * 1024
    assert sample.pgid == guard.pgid
    assert sample.bytes_hard == guard.hard_bytes
    assert guard.should_kill(sample) is True
    assert guard.peak_bytes == 204800 * 1024


def test_sample_sync_never_raises_on_an_unmeasurable_group() -> None:
    """The sync face keeps the never-kill-on-doubt contract (F6).

    The build path calls this from inside an install, so a probe that cannot answer
    must be an ordinary ``None`` reading rather than an exception out of the step.
    """
    guard = _guard(100, ps="")  # the group is absent from the table -> None
    sample = guard.sample_sync()
    assert sample.bytes_used is None
    assert guard.should_kill(sample) is False


@pytest.mark.asyncio
async def test_unknown_reading_never_kills() -> None:
    """F6: a failed read must not kill. `ps` returning nothing is a no-op."""
    guard = _guard(100, ps="")  # the group is absent -> None
    sample = await guard.sample()
    assert sample.bytes_used is None
    assert guard.should_kill(sample) is False


@pytest.mark.asyncio
async def test_under_budget_reading_does_not_kill() -> None:
    guard = _guard(100, ps="  100   100   10240")
    sample = await guard.sample()
    assert guard.should_kill(sample) is False


@pytest.mark.asyncio
async def test_soft_notice_latches_once() -> None:
    """The advisory is one-shot per guard, so a group over the soft line does not
    spam the stream."""
    ps = "  100   100   92160"  # 90 MiB, over the 80 MB soft line, under 100 hard
    guard = _guard(100, ps=ps)
    sample = await guard.sample()
    first = guard.soft_notice(sample)
    assert first is not None and "approaching the command budget" in first
    assert guard.soft_notice(sample) is None


@pytest.mark.asyncio
async def test_the_guard_reads_only_the_pgid_it_was_handed() -> None:
    """F5: a tick sums a group id it holds; it never discovers one.

    The ps table carries a DECOY group holding far more; only the guarded pgid's
    bytes are ever charged.
    """
    ps = "\n".join(["  100   100   10240", "  999   999  99999999"])
    guard = _guard(100, ps=ps)
    sample = await guard.sample()
    assert sample.bytes_used == 10240 * 1024


# ---------------------------------------------------------------------------
# Footprint, not RSS (2026-09-30 incident class)
#
# `ps` RSS is the resident subset of an owned set the kernel may have compressed or
# swapped: a 4 GB hold read 37 MB of RSS and 4,113 MB of ri_phys_footprint on the
# same pid, and the incident process read ~1.4 GB against ~198 GB. These pin that
# the decision keys on the larger of the two and survives a dead `ps`.
# ---------------------------------------------------------------------------

_MIB = 1024 * 1024


def _fp_guard(
    ceiling_mb: int,
    *,
    footprints: dict[int, int | None],
    ps: str = "",
    pgid: int = 100,
    group_probe: mg.GroupProbe | None = None,
) -> mg.Guard:
    budget = mg.Budget(
        ceiling_mb=ceiling_mb,
        soft_mb=int(ceiling_mb * 0.8),
        available_mb=4096,
        total_mb=16384,
        reserve_mb=2048,
        source="auto",
        reason="test",
    )
    return mg.Guard(
        pgid,
        budget,
        runner=_fake_runner(ps=ps),
        footprint_probe=lambda pid: footprints.get(pid),
        group_probe=group_probe or (lambda pgid: None),
    )


def test_a_footprint_only_runaway_is_killed_while_rss_stays_small() -> None:
    """(a) RSS 30 MB, footprint 400 MB, ceiling 100 MB: the shipped guard read only
    the RSS (8/8 ticks over the ceiling, 0 kills — EVIDENCE E2)."""
    guard = _fp_guard(100, footprints={100: 400 * _MIB}, ps="  100   100   30720")
    sample = guard.sample_sync()
    # A breach by the fork-free read is final: ``ps`` is not even spent on it.
    assert sample.rss_bytes is None
    assert sample.footprint_bytes == 400 * _MIB
    assert sample.bytes_used == 400 * _MIB
    assert guard.should_kill(sample) is True
    assert "MEMORY LIMIT EXCEEDED" in guard.over_budget_message(sample)
    assert "0.4 GB" in guard.over_budget_message(sample)


def test_the_larger_of_rss_and_footprint_is_the_charge() -> None:
    """Both instruments present and under the ceiling: the decision number is the
    max, so a footprint that out-reads RSS is never hidden by it."""
    guard = _fp_guard(100, footprints={100: 90 * _MIB}, ps="  100   100   30720")
    sample = guard.sample_sync()
    assert sample.rss_bytes == 30720 * 1024
    assert sample.footprint_bytes == 90 * _MIB
    assert sample.bytes_used == 90 * _MIB
    assert sample.over_hard is False


def test_the_footprint_of_every_member_is_summed() -> None:
    ps = "\n".join(["  100   100   1024", "  101   100   1024"])
    guard = _fp_guard(100, footprints={100: 60 * _MIB, 101: 60 * _MIB}, ps=ps)
    sample = guard.sample_sync()
    assert sample.bytes_used == 120 * _MIB
    assert guard.should_kill(sample) is True


def test_rss_alone_still_kills_where_no_footprint_reader_answers() -> None:
    """A host with no fork-free reader (probe says None for every pid) keeps the
    RSS decision it always had; the footprint arm only ever ADDS evidence."""
    guard = _fp_guard(100, footprints={}, ps="  100   100   204800")
    sample = guard.sample_sync()
    assert sample.footprint_bytes is None
    assert guard.should_kill(sample) is True


def test_the_leader_alone_is_enough_when_ps_cannot_be_read() -> None:
    """(b) The membership read failing used to mean NO reading and so no kill — the
    kill path died under exactly the pressure it exists for (EVIDENCE E2/E5). The
    group we spawned is ours: its leader's own fork-free footprint decides."""
    guard = _fp_guard(100, footprints={100: 400 * _MIB}, ps="")  # ps -> (1, "")
    sample = guard.sample_sync()
    assert sample.membership == "leader"
    assert sample.rss_bytes is None
    assert guard.should_kill(sample) is True


def test_a_leader_under_the_ceiling_with_ps_dead_is_not_killed() -> None:
    guard = _fp_guard(100, footprints={100: 10 * _MIB}, ps="")
    sample = guard.sample_sync()
    assert sample.bytes_used == 10 * _MIB
    assert guard.should_kill(sample) is False


def test_nothing_measurable_never_kills() -> None:
    """(c) ps dead AND no footprint reader: unknown, and unknown never kills."""
    guard = _fp_guard(100, footprints={100: None}, ps="")
    sample = guard.sample_sync()
    assert sample.bytes_used is None
    assert sample.membership == "none"
    assert guard.should_kill(sample) is False


def test_a_raising_footprint_probe_is_unknown_not_a_crash() -> None:
    budget = mg.Budget(100, 80, 4096, 16384, 2048, "auto", "test")

    def boom(pid: int) -> int | None:
        raise OSError("libproc went away")

    guard = mg.Guard(
        100, budget, runner=_fake_runner(), footprint_probe=boom, group_probe=lambda g: None
    )
    sample = guard.sample_sync()
    assert sample.bytes_used is None
    assert guard.should_kill(sample) is False


def test_the_advisory_fires_on_footprint() -> None:
    """(d) 90 MB of footprint behind 1 MB of RSS crosses the 80 MB soft line."""
    guard = _fp_guard(100, footprints={100: 90 * _MIB}, ps="  100   100   1024")
    sample = guard.sample_sync()
    assert sample.over_soft is True and sample.over_hard is False
    notice = guard.soft_notice(sample)
    assert notice is not None and "approaching the command budget" in notice
    assert guard.soft_notice(sample) is None


def test_a_cached_member_is_charged_only_while_it_is_still_in_our_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When ``ps`` fails the guard reuses the last membership, but a pid the kernel
    has recycled to a stranger answers a different pgid and must not be charged."""
    import os

    ps = "\n".join(["  100   100   1024", "  101   100   1024"])
    guard = _fp_guard(10_000, footprints={100: 10 * _MIB, 101: 10 * _MIB}, ps=ps)
    assert guard.sample_sync().bytes_used == 20 * _MIB
    guard._ps_next_at = 0.0  # make the next tick re-read ps...
    guard.runner = _fake_runner(ps="")  # ...and have it fail

    groups = {101: 100}
    monkeypatch.setattr(os, "getpgid", lambda pid: groups[pid])
    assert guard.sample_sync().bytes_used == 20 * _MIB  # still ours: cached, charged
    groups[101] = 555  # recycled into another group
    assert guard.sample_sync().bytes_used == 10 * _MIB


def test_ps_is_read_at_most_once_per_refresh_while_footprints_answer() -> None:
    """The fork is the probe that fails first, so a tick that can read footprints
    without it does not pay it every 250 ms."""
    calls: list[list[str]] = []
    inner = _fake_runner(ps="  100   100   1024")

    def counting(argv: list[str]) -> tuple[int, str]:
        calls.append(argv)
        return inner(argv)

    budget = mg.Budget(100, 80, 4096, 16384, 2048, "auto", "test")
    guard = mg.Guard(
        100,
        budget,
        runner=counting,
        footprint_probe=lambda pid: 10 * _MIB,
        group_probe=lambda g: None,
    )
    for _ in range(5):
        guard.sample_sync()
    assert [argv[0] for argv in calls].count("ps") == 1


def test_a_failed_ps_is_retried_within_the_tick() -> None:
    attempts: list[int] = []

    def flaky(argv: list[str]) -> tuple[int, str]:
        attempts.append(1)
        return (1, "") if len(attempts) == 1 else (0, "  100   100   204800")

    budget = mg.Budget(100, 80, 4096, 16384, 2048, "auto", "test")
    guard = mg.Guard(
        100, budget, runner=flaky, footprint_probe=lambda pid: None, group_probe=lambda g: None
    )
    sample = guard.sample_sync()
    assert len(attempts) == 2
    assert sample.rss_bytes == 204800 * 1024
    assert guard.should_kill(sample) is True


# ---------------------------------------------------------------------------
# Review/QA round 1 (Q1, R3): descendants with `ps` dead, and a dead `ps` is not
# hammered and never slows the kill clock.
# ---------------------------------------------------------------------------


def _group_guard(
    ceiling_mb: int, *, footprints: dict[int, int], group: list[int] | None, ps: str = ""
) -> mg.Guard:
    budget = mg.Budget(ceiling_mb, int(ceiling_mb * 0.8), 4096, 16384, 2048, "auto", "test")
    return mg.Guard(
        100,
        budget,
        runner=_fake_runner(ps=ps),
        footprint_probe=lambda pid: footprints.get(pid),
        group_probe=lambda pgid: group,
    )


def test_a_descendant_allocator_is_killed_with_ps_dead() -> None:
    """Q1: `timeout 900 python alloc.py` — the leader is a thin wrapper, the
    allocator is its child, and `ps` is dead from tick 0. The shipped guard (and the
    first revision of this one) measured ~0 and let it finish. The fork-free group
    listing sees the child, so the breach is decided without `ps`."""
    guard = _group_guard(100, footprints={100: 2 * _MIB, 101: 400 * _MIB}, group=[100, 101])
    sample = guard.sample_sync()
    assert sample.membership == "group"
    assert sample.rss_bytes is None  # ps was never needed
    assert sample.bytes_used == 402 * _MIB
    assert guard.should_kill(sample) is True


def test_a_late_spawned_allocator_is_seen_the_tick_it_appears() -> None:
    """Q1's third shape: `sleep 4; ( python alloc.py )` — nothing was in the group
    when `ps` first failed. The listing is re-read every tick, so the allocator is
    charged on the tick it exists, with `ps` still dead."""
    group = [100]
    footprints = {100: 2 * _MIB}
    guard = _group_guard(100, footprints=footprints, group=None)
    guard.group_probe = lambda pgid: list(group)
    assert guard.should_kill(guard.sample_sync()) is False
    group.append(101)
    footprints[101] = 400 * _MIB
    assert guard.should_kill(guard.sample_sync()) is True


def test_an_empty_group_listing_is_the_command_ending_not_a_reading() -> None:
    """``[]`` is an ANSWER (nothing left to charge) and ``None`` is not: an empty
    listing must not fall back to the leader's stale footprint, and must not kill."""
    guard = _group_guard(100, footprints={100: 400 * _MIB}, group=[])
    sample = guard.sample_sync()
    assert sample.bytes_used is None and guard.should_kill(sample) is False


def test_an_unanswerable_listing_falls_back_to_the_leader_and_cached_members() -> None:
    guard = _group_guard(100, footprints={100: 400 * _MIB}, group=None)
    sample = guard.sample_sync()
    assert sample.membership == "leader" and guard.should_kill(sample) is True


def test_a_failing_ps_is_not_hammered() -> None:
    """R3: `_members_at` used to be stamped only on success, so a failing `ps` was
    re-forked every tick — measured 40 forks in 5 s. The attempt is now stamped on
    failure too, with a backoff, and single-flight."""
    import time

    calls: list[int] = []

    def failing(argv: list[str]) -> tuple[int, str]:
        calls.append(1)
        return 1, ""

    budget = mg.Budget(100, 80, 4096, 16384, 2048, "auto", "test")
    guard = mg.Guard(
        100,
        budget,
        runner=failing,
        footprint_probe=lambda pid: None,  # no fork-free reader either: ps is the only source
        group_probe=lambda pgid: None,
    )
    guard._ps_next_at = 0.0
    start = time.monotonic()
    for _ in range(20):
        guard.sample_sync()
        time.sleep(0.05)
    assert time.monotonic() - start < 4.0
    # 2 attempts per read, and a 2 s backoff between reads: at most 2 reads in 1 s+.
    assert len(calls) <= 2 * 2, calls


def test_a_hung_ps_never_slows_the_breach_check() -> None:
    """R3: with `ps` hung, every tick used to block for the whole 12 s budget, so
    the fork-free breach check ran once per 12 s instead of per tick. The `ps` read
    now runs on its own thread; the tick waits at most the grace period for it."""
    import threading
    import time

    release = threading.Event()

    def hung(argv: list[str]) -> tuple[int, str]:
        release.wait(30)
        return 1, ""

    budget = mg.Budget(100, 80, 4096, 16384, 2048, "auto", "test")
    guard = mg.Guard(
        100,
        budget,
        runner=hung,
        footprint_probe=lambda pid: 10 * _MIB,
        group_probe=lambda pgid: None,  # listing unavailable, so ps discovery is wanted
    )
    try:
        slowest = 0.0
        for _ in range(8):
            t0 = time.monotonic()
            guard.sample_sync()
            slowest = max(slowest, time.monotonic() - t0)
        assert slowest < 1.0, f"a tick waited {slowest:.2f}s on a hung ps"
    finally:
        release.set()
        if guard._ps_thread is not None:
            guard._ps_thread.join(5)


def test_a_breach_is_decided_without_consulting_ps_at_all() -> None:
    calls: list[int] = []

    def counting(argv: list[str]) -> tuple[int, str]:
        calls.append(1)
        return 0, "  100   100   1024"

    budget = mg.Budget(100, 80, 4096, 16384, 2048, "auto", "test")
    guard = mg.Guard(
        100,
        budget,
        runner=counting,
        footprint_probe=lambda pid: 400 * _MIB,
        group_probe=lambda pgid: None,
    )
    assert guard.should_kill(guard.sample_sync()) is True
    assert calls == []


def test_should_kill_is_pure_over_a_none_usage() -> None:
    guard = _guard(100)
    sample = mg.Sample(
        pgid=100,
        bytes_used=None,
        bytes_soft=80 * 1024 * 1024,
        bytes_hard=100 * 1024 * 1024,
        over_soft=False,
        over_hard=True,  # even if a caller sets this, a None usage must not kill
    )
    assert guard.should_kill(sample) is False


# ---------------------------------------------------------------------------
# The tool-result wording (§5)
# ---------------------------------------------------------------------------


def test_over_budget_message_is_plain_text_and_names_the_numbers() -> None:
    guard = _guard(100, ps="  100   100   204800")
    sample = mg.Sample(
        pgid=100,
        bytes_used=204800 * 1024,
        bytes_soft=80 * 1024 * 1024,
        bytes_hard=100 * 1024 * 1024,
        over_soft=True,
        over_hard=True,
    )
    message = guard.over_budget_message(sample)
    assert message.startswith("MEMORY LIMIT EXCEEDED:")
    assert "`" not in message  # the tool card paints Text; backticks land literally
    assert "was killed; the session is fine" in message
    assert "memory_mb" in message  # names the escape hatch
    assert "bash.memory.limit_mb" in message
    # ONE paragraph, no internal newline (design review D3/D6): the card claims
    # only the first result line for its wrapping reason block, so a second line
    # fell into captured output and was cropped.
    assert "\n" not in message
    # AND the whole sentence must fit the reason block's CELL budget, not merely
    # be one line. The card drops a sentence's TAIL behind a marker once it
    # passes REASON_MAX_CELLS, and the tail is the escape hatch — so "one line"
    # is not enough to prove it survives, which is why the earlier assertion
    # passed while the card still cropped (design review D6). Measured with the
    # same counter the card uses (`rich.cells.cell_len`), against the card's own
    # bound, so a device clause that grows the sentence fails HERE instead of
    # cropping in a frame.
    from rich.cells import cell_len

    from local_operator.tui.widgets.tool_card import REASON_MAX_CELLS

    assert cell_len(message) <= REASON_MAX_CELLS, (
        f"the settled message is {cell_len(message)} cells, over the card's "
        f"REASON_MAX_CELLS={REASON_MAX_CELLS}; its tail (the escape hatch) will "
        f"crop behind a marker"
    )


def _over_sample() -> mg.Sample:
    return mg.Sample(
        pgid=100,
        bytes_used=71 * 1024 * 1024,
        bytes_soft=51 * 1024 * 1024,
        bytes_hard=64 * 1024 * 1024,
        over_soft=True,
        over_hard=True,
    )


def test_bash_tool_over_budget_message_is_byte_identical() -> None:
    """run_bounded's MiB/--memory-mb wording (design D2.1) is an opt-in
    parameter; the bash tool's default text must not move by one byte."""
    assert _guard(64).over_budget_message(_over_sample()) == (
        "MEMORY LIMIT EXCEEDED: this command's process group reached 0.1 GB, over "
        "the 0.1 GB budget for one command (on a 16 GB host). The command was "
        "killed; the session is fine. Reduce peak memory and retry: stream instead "
        "of loading all rows, lower the batch size, or process the input in "
        "chunks. To allow a deliberately large command, pass memory_mb on the bash "
        "call or raise bash.memory.limit_mb in settings."
    )


def test_caller_unit_and_escape_render_mib_and_the_callers_knob() -> None:
    message = _guard(64).over_budget_message(
        _over_sample(), unit="MiB", escape="raise --memory-mb (up to the inherited 128 MiB)"
    )
    assert "reached 71 MiB, over the 64 MiB budget" in message
    assert message.endswith("command, raise --memory-mb (up to the inherited 128 MiB).")
    assert "bash.memory.limit_mb" not in message


def test_the_over_budget_message_fits_the_card_at_large_device_sizes() -> None:
    """The message must not grow past the reason block as the HOST grows.

    Design review D6: the old `(N GB total, M GB available)` clause made the
    sentence 433 cells on a 36 GB host and 434 on a 128 GB host — over the 432
    bound, so it cropped at every width AND cropped SOONER the more RAM the host
    had. This pins the two measured sizes so a regression is caught at the
    largest total the clause can print.
    """
    from rich.cells import cell_len

    from local_operator.tui.widgets.tool_card import REASON_MAX_CELLS

    sample = mg.Sample(
        pgid=100,
        bytes_used=int(3.4 * 1024**3),
        bytes_soft=2640 * 1024 * 1024,
        bytes_hard=3300 * 1024 * 1024,
        over_soft=True,
        over_hard=True,
    )
    for total_mb in (36864, 131072):
        budget = mg.Budget(3300, 2640, 6600, total_mb, 2048, "auto", "test")
        guard = mg.Guard(
            100,
            budget,
            runner=_fake_runner(),
            footprint_probe=lambda pid: None,
            group_probe=lambda g: None,
        )
        message = guard.over_budget_message(sample)
        assert cell_len(message) <= REASON_MAX_CELLS, (total_mb, cell_len(message))


# ---------------------------------------------------------------------------
# Real processes (§8.2). Marked `slow` and kept IN the default run, like the
# other subprocess-boundary tests: these are the only coverage that the guard
# actually reads a REAL group and that the kill path really ends it.
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.asyncio
async def test_real_group_is_killed_at_the_ceiling_and_the_runtime_survives() -> None:
    """A real command group that allocates past a small ceiling is killed; THIS
    process (the runtime stand-in) is untouched.

    Driven through the guard + ``terminate_process_tree`` — the exact pair
    ``execute_bash``'s ``_kill()`` uses — so the test exercises the real kill
    primitive, not a mock of it.
    """
    import asyncio
    import os
    import subprocess
    import time

    from local_operator import procstate

    proc = subprocess.Popen(  # noqa: S603 — the test's own command
        ["python3", "-c", "import time; b=bytearray(400*1024*1024); time.sleep(30)"],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    pgid = proc.pid
    try:
        pgid = os.getpgid(proc.pid)
        budget = mg.Budget(
            ceiling_mb=100,
            soft_mb=80,
            available_mb=4096,
            total_mb=16384,
            reserve_mb=2048,
            source="auto",
            reason="test",
        )
        guard = mg.Guard(pgid, budget)
        killed = False
        for _ in range(40):  # up to ~10 s for the allocation to land
            sample = await guard.sample()
            if guard.should_kill(sample):
                killed = True
                procstate.terminate_process_tree(pgid, force=True)
                break
            await asyncio.sleep(0.25)
        assert killed, "the guard never saw the group cross its ceiling"
        # The group is gone...
        deadline = time.time() + 5
        while time.time() < deadline and proc.poll() is None:
            await asyncio.sleep(0.05)
        assert proc.poll() is not None, "the killed group was not reaped"
        # ...and THIS process (the runtime) is very much alive.
        os.kill(os.getpid(), 0)
    finally:
        if proc.poll() is None:
            procstate.terminate_process_tree(pgid, force=True)


def _has_fork_free_footprint_reader() -> bool:
    """macOS (``proc_pid_rusage``) or a Linux with ``smaps_rollup`` (Pss)."""
    import os

    return sys.platform == "darwin" or (
        sys.platform.startswith("linux") and os.path.exists("/proc/self/smaps_rollup")
    )


@pytest.mark.slow
@pytest.mark.skipif(
    not _has_fork_free_footprint_reader(), reason="needs a fork-free footprint reader"
)
@pytest.mark.parametrize("shape", ["small_rss", "ps_dead", "ps_dead_descendant"])
def test_a_real_footprint_runaway_is_flagged_for_kill_by_the_real_readers(shape: str) -> None:
    """The incident shapes against a REAL child, the REAL footprint reader and the REAL
    fork-free group listing. What this proves, and no more: **the guard's decision**
    — ``should_kill`` is True within 2 ticks and the message is right. It does not
    kill: the group is reaped in ``finally`` by the test, because the kill primitive
    is covered by ``test_real_group_is_killed_at_the_ceiling_and_the_runtime_survives``
    and by ``execute_bash``'s own path.

    ``ps`` is the one thing faked, and faked to what the incident saw: a table row
    of 37 MB RSS (the reading beside a 4 GB hold, EVIDENCE E1), or a ``ps`` that
    cannot answer at all (E5). ``ps_dead_descendant`` is QA's Q1: the group leader is
    a thin wrapper (a shell) and the allocator is its CHILD, so a leader-only
    fallback measures ~0 — only the group listing sees it. A genuine
    RSS-below-footprint state cannot be forced on demand (it needs the compressor to take
    the pages), so the RSS side is injected and the footprint side, the one the fix
    depends on, is the kernel's own.
    """
    import os
    import subprocess
    import time

    from local_operator import procstate

    hold = (
        "import time; b = bytearray(b'\\x01') * (600 * 1024 * 1024); "
        "print('ready', flush=True); time.sleep(60)"
    )
    if shape == "ps_dead_descendant":
        argv = ["sh", "-c", f'{sys.executable} -c "{hold}"; echo done']
    else:
        argv = [sys.executable, "-c", hold]
    proc = subprocess.Popen(  # noqa: S603 — the test's own command
        argv,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    pgid = proc.pid
    try:
        assert proc.stdout is not None and proc.stdout.readline().strip() == "ready"
        pgid = os.getpgid(proc.pid)
        table = f"  {pgid}   {pgid}   37888"  # 37 MB of RSS, as measured beside a 4 GB hold

        def ps_runner(argv: list[str]) -> tuple[int, str]:
            if shape != "small_rss" or argv[:1] != ["ps"]:
                return 1, ""
            return 0, table

        budget = mg.Budget(300, 240, 4096, 16384, 2048, "auto", "test")
        guard = mg.Guard(pgid, budget, runner=ps_runner)  # default readers: the real ones
        flagged_at = None
        sample = None
        for tick in range(20):
            sample = guard.sample_sync()
            if guard.should_kill(sample):
                flagged_at = tick
                break
            time.sleep(0.1)
        assert flagged_at is not None and flagged_at <= 2, f"not flagged promptly: {sample}"
        assert sample is not None and sample.footprint_bytes is not None
        assert sample.footprint_bytes >= 300 * _MIB
        assert sample.rss_bytes is None or sample.rss_bytes < 100 * _MIB
        if shape == "ps_dead_descendant":
            assert sample.membership == "group"  # the descendant was found without ps
        message = guard.over_budget_message(sample)
        assert message.startswith("MEMORY LIMIT EXCEEDED: this command's process group reached ")
        assert "GB, over the 0.3 GB budget" in message
    finally:
        if proc.poll() is None:
            procstate.terminate_process_tree(os.getpgid(proc.pid), force=True)
            proc.wait(timeout=5)
        if proc.stdout is not None:
            proc.stdout.close()


@pytest.mark.slow
@pytest.mark.asyncio
async def test_execute_bash_reports_memory_limit_exceeded_as_an_error() -> None:
    """The tool result contract: `is_error=True`, the line at index 0, plain Text.

    A per-call ``memory_mb`` override is the smallest ceiling that is still
    deterministic — no dependence on this host's real available memory.
    """
    from local_operator.tools.builtin import execute_bash

    result = await execute_bash(
        "mem-1",
        {
            "command": "python3 -c 'import time; b=bytearray(400*1024*1024); time.sleep(30)'",
            "memory_mb": 64,
        },
        None,
        None,
        None,
    )
    assert result.is_error is True
    first = result.text.splitlines()[0]
    assert first.startswith("MEMORY LIMIT EXCEEDED:")
    assert "`" not in first
    assert result.details and result.details.get("memory_exceeded") is True


@pytest.mark.slow
@pytest.mark.asyncio
async def test_execute_bash_runs_small_commands_unguarded() -> None:
    """A command well under the ceiling runs normally — the guard is silent."""
    from local_operator.tools.builtin import execute_bash

    result = await execute_bash("mem-2", {"command": "echo alive"}, None, None, None)
    assert result.is_error is False
    assert "alive" in result.text


def test_a_config_edit_is_read_on_the_next_command(tmp_path: object) -> None:
    """The keys are LIVE: ``_configured_memory_budget`` reads a FRESH
    ``ConfigManager`` per call, so a write lands on the very next command with no
    session rebuild.

    This is the live-apply proof the ``memory_guard`` section is exempted from the
    session fanout for (it is host-owned, read in the tool layer): the reader is
    exercised directly against a written config, and the resolved ceiling moves.
    """
    from pathlib import Path

    from local_operator import settings_io
    from local_operator.config import ConfigManager
    from local_operator.tools.builtin import _configured_memory_budget

    config_dir = Path(str(tmp_path))
    manager = ConfigManager(config_dir)
    settings_io.write_setting(manager, settings_io.BY_KEY["bash.memory.mode"], "manual")
    settings_io.write_setting(manager, settings_io.BY_KEY["bash.memory.limit_mb"], 777)

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
        budget = _configured_memory_budget(None)
        assert budget.source == "manual"
        assert budget.ceiling_mb == 777
        assert budget.soft_mb == int(777 * 0.8)
        # A per-call override still wins over the stored manual ceiling.
        override = _configured_memory_budget(123)
        assert override.source == "override"
        assert override.ceiling_mb == 123


@pytest.mark.parametrize("mode,configured", [("manual", 777), ("auto", 2651)])
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("override", [None, 0, 64])
def test_configured_cap_preserves_the_master_switch_contract(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: str,
    configured: int,
    enabled: bool,
    override: int | None,
) -> None:
    """Exercise the config reader with fixed inputs, never a real host or file."""
    from local_operator.tools import builtin

    values: dict[tuple[str, ...], object] = {
        mg.BASH_MEMORY_MODE_PATH: mode,
        mg.BASH_MEMORY_LIMIT_MB_PATH: 777,
        mg.BASH_MEMORY_ENABLED_PATH: enabled,
    }

    class FixedConfig:
        def get_nested_value(self, path: tuple[str, ...], default: object) -> object:
            return values.get(path, default)

    monkeypatch.setattr(builtin, "ConfigManager", lambda _root: FixedConfig())
    monkeypatch.setattr(builtin, "config_dir", lambda: tmp_path)
    _pin_host(monkeypatch, available_mb=3675, total_mb=36864, free_swap_mb=1192)
    budget = builtin._configured_memory_budget(override)
    if not enabled or override == 0:
        expected_source, expected_ceiling = "disabled", 0
    elif override is not None:
        expected_source, expected_ceiling = "override", override
    else:
        expected_source, expected_ceiling = mode, configured
    assert (budget.source, budget.ceiling_mb) == (expected_source, expected_ceiling)


@pytest.mark.parametrize(
    "override,source,ceiling", [(None, "auto", 2651), (0, "disabled", 0), (64, "override", 64)]
)
def test_cap_constructor_failure_uses_enabled_defaults_without_dropping_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    override: int | None,
    source: str,
    ceiling: int,
) -> None:
    from local_operator.tools import builtin

    def unavailable(_root: Path) -> None:
        raise OSError("synthetic constructor failure")

    monkeypatch.setattr(builtin, "ConfigManager", unavailable)
    monkeypatch.setattr(builtin, "config_dir", lambda: tmp_path)
    _pin_host(monkeypatch, available_mb=3675, total_mb=36864, free_swap_mb=1192)
    budget = builtin._configured_memory_budget(override)
    assert (budget.source, budget.ceiling_mb) == (source, ceiling)


def test_cap_getter_failure_preserves_fields_read_before_the_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The existing reader is sequential, not an atomic all-default fallback."""
    from local_operator.tools import builtin

    seen: list[tuple[str, ...]] = []
    values: dict[tuple[str, ...], object] = {
        mg.BASH_MEMORY_MODE_PATH: "manual",
        mg.BASH_MEMORY_LIMIT_MB_PATH: 777,
    }

    class PartialConfig:
        def get_nested_value(self, path: tuple[str, ...], default: object) -> object:
            seen.append(path)
            if path == mg.BASH_MEMORY_SOFT_FRACTION_PATH:
                raise OSError("synthetic later getter failure")
            return values.get(path, default)

    monkeypatch.setattr(builtin, "ConfigManager", lambda _root: PartialConfig())
    monkeypatch.setattr(builtin, "config_dir", lambda: tmp_path)
    _pin_host(monkeypatch, available_mb=3675, total_mb=36864, free_swap_mb=1192)
    budget = builtin._configured_memory_budget(None)
    assert seen == [
        mg.BASH_MEMORY_MODE_PATH,
        mg.BASH_MEMORY_LIMIT_MB_PATH,
        mg.BASH_MEMORY_SOFT_FRACTION_PATH,
    ]
    assert (budget.source, budget.ceiling_mb) == ("manual", 777)
    assert budget.soft_mb == int(777 * mg.BASH_MEMORY_SOFT_FRACTION_DEFAULT)


def test_published_bash_cap_schema_states_the_master_switch_condition() -> None:
    from local_operator.tools.builtin import BashParams, build_bash_tool

    # Inspect the actual advertised tool, not a second hand-written schema.
    field = build_bash_tool().parameters["properties"]["memory_mb"]
    assert field == BashParams.model_json_schema()["properties"]["memory_mb"]
    description = field["description"]
    assert "Process-group RAM ceiling in MB" in description
    assert "Omit for configured budget" in description
    assert "0 disables this call's limit" in description
    assert "Positive overrides the budget only when bash.memory.enabled=true" in description
    assert "Exceeding the limit kills the group" in description
    assert field["default"] is None


# ---------------------------------------------------------------------------
# The machine (aggregate) budget
# ---------------------------------------------------------------------------


def _rows(*specs: tuple[int, int, int]) -> list[mg.ProcessNode]:
    return [mg.ProcessNode(pid, ppid, mb) for pid, ppid, mb in specs]


def test_machine_verdict_boundaries_are_inclusive() -> None:
    """At a line is over it, matching ``over_hard``'s ``>= ceiling``."""
    verdict = mg.machine_verdict(149, total_mb=200)
    assert verdict.state == "ok"
    assert (verdict.warn_mb, verdict.act_mb) == (150, 170)
    assert mg.machine_verdict(150, total_mb=200).state == "warn"
    assert mg.machine_verdict(169, total_mb=200).state == "warn"
    assert mg.machine_verdict(170, total_mb=200).state == "act"


def test_machine_verdict_unknown_host_is_never_judged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mg, "_total_memory_mb", lambda: None)
    verdict = mg.machine_verdict(9999)
    assert verdict.state == "unknown"
    assert verdict.warn_mb == 0 and verdict.act_mb == 0
    assert "could not be measured" in verdict.reason


def test_machine_verdict_names_what_it_could_not_measure() -> None:
    verdict = mg.machine_verdict(10, total_mb=1000, unmeasured=3)
    assert verdict.state == "ok"
    assert "3 of the fleet's processes could not be measured" in verdict.reason


def test_fragments_rank_subtrees_largest_first_and_exclude_roots() -> None:
    rows = _rows(
        (1, 0, 10),  # the runtime root: never a candidate
        (2, 1, 500),  # root's child, itself a parent
        (3, 2, 300),  # under 2
        (4, 1, 100),  # root's other child
        (5, 4, 900),  # under 4
    )
    ranked = mg.fragments_ranked(rows, roots=[1])
    assert [(fragment.pid, fragment.mb) for fragment in ranked] == [
        (4, 1000),
        (5, 900),
        (2, 800),
        (3, 300),
    ]


def test_fragments_survive_a_pid_recycle_cycle() -> None:
    rows = _rows((7, 8, 50), (8, 7, 60), (9, 9, 10))
    ranked = mg.fragments_ranked(rows, roots=())
    assert {fragment.pid for fragment in ranked} == {7, 8, 9}
    # The walk terminates and no fragment is negative; the numbers are whatever
    # a cycle can honestly derive, and honesty here means "finite", not "right".
    assert all(fragment.mb >= 0 for fragment in ranked)


def test_fragments_are_root_aware_and_never_walk_past_a_runtime() -> None:
    """A nested runtime is neither summed, nor listed, nor walked past.

    This is the property that makes the NUMBER and the STOP agree: what the
    ranking credits is exactly what the reaper may end.
    """
    rows = _rows(
        (1, 0, 10),  # the runtime root
        (2, 1, 500),  # a command under it
        (3, 2, 400),  # a NESTED live runtime (a root)
        (4, 3, 300),  # reachable only THROUGH the nested runtime
    )
    ranked = mg.fragments_ranked(rows, roots=[1, 3])
    assert [(fragment.pid, fragment.mb, fragment.pids) for fragment in ranked] == [
        (2, 500, (2,)),
        (4, 300, (4,)),
    ]


def test_fragments_tie_break_deterministically_by_pid() -> None:
    rows = _rows((50, 1, 400), (40, 1, 400))
    ranked = mg.fragments_ranked(rows, roots=[1])
    assert [fragment.pid for fragment in ranked] == [40, 50]


def test_dedicated_vm_physical_cap_fraction_raises_idle_ceiling_but_keeps_pressure_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dedicated single-task VMs can raise ``physical_cap_fraction`` to 0.75 so
    a 31 GB VM with >24 GB free does not falsely kill an 8.1 GB video render at
    7.7 GB (25%), while remaining strictly pressure-sensitive under tight RAM or
    exhausted swap."""
    # Idle 31 GB VM (24 GB available): default 0.25 caps at ~7.7 GB; 0.75 yields 18 GB.
    _pin_host(monkeypatch, available_mb=24576, total_mb=31744, free_swap_mb=4096)
    shared = mg.compute_budget()
    dedicated = mg.compute_budget(physical_cap_fraction=0.75)
    assert shared.ceiling_mb == 7936
    assert dedicated.ceiling_mb == 18432
    assert "0.75 x 31744 MB physical cap" in dedicated.reason

    # Under memory pressure (4 GB available), available share still bounds it.
    _pin_host(monkeypatch, available_mb=4096, total_mb=31744, free_swap_mb=4096)
    pressured = mg.compute_budget(physical_cap_fraction=0.75)
    assert pressured.ceiling_mb == 3072

    # Exhausted swap still trips the swap-pressure floor even with 0.75 physical cap.
    _pin_host(monkeypatch, available_mb=24576, total_mb=31744, free_swap_mb=0)
    swapped = mg.compute_budget(physical_cap_fraction=0.75)
    assert swapped.ceiling_mb == mg._MIN_CEILING_MB
    assert "swap-pressure floor" in swapped.reason


@pytest.mark.parametrize("bad", [0.0, -0.5, float("nan"), float("inf"), True])
def test_invalid_physical_cap_fraction_falls_back_to_shared_default(
    monkeypatch: pytest.MonkeyPatch, bad: object
) -> None:
    _pin_host(monkeypatch, available_mb=36864, total_mb=36864, free_swap_mb=1192)
    budget = mg.compute_budget(physical_cap_fraction=bad)  # type: ignore[arg-type]
    assert budget.ceiling_mb == 9216
    assert "0.25 x 36864 MB physical cap" in budget.reason

    # Values > 1.0 clamp cleanly to 1.0 (still bounded by 0.75 x available / reserve).
    clamped = mg.compute_budget(physical_cap_fraction=2.5)
    assert clamped.ceiling_mb == int(36864 * mg._MEMORY_SHARE)
    assert "1 x 36864 MB physical cap" in clamped.reason


def test_configured_memory_budget_reads_physical_cap_fraction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from local_operator.tools import builtin

    values: dict[tuple[str, ...], object] = {
        mg.BASH_MEMORY_PHYSICAL_CAP_FRACTION_PATH: 0.75,
    }

    class FixedConfig:
        def get_nested_value(self, path: tuple[str, ...], default: object) -> object:
            return values.get(path, default)

    monkeypatch.setattr(builtin, "ConfigManager", lambda _root: FixedConfig())
    monkeypatch.setattr(builtin, "config_dir", lambda: tmp_path)
    _pin_host(monkeypatch, available_mb=24576, total_mb=31744, free_swap_mb=4096)
    budget = builtin._configured_memory_budget(None)
    assert budget.source == "auto"
    assert budget.ceiling_mb == 18432


# --------------------------------------------------------------------------- #
# macOS: the host probes start no program
# --------------------------------------------------------------------------- #

_COUNTERS: dict[str, tuple[int, ...]] = {
    "vm.page_free_count": (6000,),
    "vm.page_free_cpu_count": (400,),
    "vm.page_speculative_count": (1000,),
    "vm.page_pageable_external_count": (120000,),
    "vm.page_cpu_pageable_external_count": (600,),
    # total, free, used bytes, then the packed page size and encrypted flag.
    "vm.swapusage": (8192 << 20, (1273 << 20) + (830 << 10), 6918 << 20, 1 << 32 | 16384),
}


def _native_host(monkeypatch: pytest.MonkeyPatch, counters: dict[str, tuple[int, ...]]) -> None:
    monkeypatch.setattr(mg, "_platform", lambda: "darwin")
    monkeypatch.setattr(mg.sys, "platform", "darwin")
    monkeypatch.setattr(mg, "_total_memory_mb", lambda: 36864)
    monkeypatch.setattr(mg, "_kernel_page_size", lambda: 16384, raising=False)
    monkeypatch.setattr(mg.procstate, "sysctl_uints", counters.get, raising=False)


def test_a_macos_budget_and_admission_start_no_program(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two program starts per bash command were ~0.5 s of every command (2026-12-22)."""
    started: list[object] = []
    monkeypatch.setattr(mg, "_run_probe", lambda argv, timeout_s: started.append(argv) or (1, ""))
    _native_host(monkeypatch, _COUNTERS)
    budget = mg.compute_budget()
    assert budget.available_mb == (6000 + 400 + 1000 + 120000 + 600) * 16384 // (1 << 20) == 2000
    assert mg._free_swap_mb(mg._default_runner) == 1273
    assert mg.admission_check("a test").admitted
    assert started == []


@pytest.mark.parametrize("missing", sorted(set(_COUNTERS)))
def test_a_counter_this_macos_lacks_sends_the_reading_to_the_program(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    """Never a partial sum: the real program answers, and if it cannot, unknown stays
    unknown."""
    started: list[list[str]] = []
    monkeypatch.setattr(mg, "_run_probe", lambda argv, timeout_s: started.append(argv) or (1, ""))
    _native_host(monkeypatch, {k: v for k, v in _COUNTERS.items() if k != missing})
    swap = missing == "vm.swapusage"
    probe = mg._free_swap_mb if swap else mg._available_memory_mb
    assert probe(mg._default_runner) is None
    assert started == [["sysctl", "-n", "vm.swapusage"] if swap else ["vm_stat"]]


@pytest.mark.parametrize("wrapped", [(1 << 64) - 3, (1 << 32) - 3])
def test_a_wrapped_page_counter_is_not_read_as_free_memory(
    monkeypatch: pytest.MonkeyPatch, wrapped: int
) -> None:
    """A per-CPU counter caught below zero must not admit everything."""
    started: list[object] = []
    monkeypatch.setattr(mg, "_run_probe", lambda argv, timeout_s: started.append(argv) or (1, ""))
    _native_host(monkeypatch, {**_COUNTERS, "vm.page_free_cpu_count": (wrapped,)})
    assert mg._available_memory_mb(mg._default_runner) is None
    assert started == [["vm_stat"]]


def test_every_macos_reading_is_taken_afresh(monkeypatch: pytest.MonkeyPatch) -> None:
    """An admission decides on memory as it is now, never on an earlier reading."""
    counters = dict(_COUNTERS)
    _native_host(monkeypatch, counters)
    before = mg._available_memory_mb(mg._default_runner)
    counters["vm.page_free_count"] = (6000 + 64 * 10,)
    after = mg._available_memory_mb(mg._default_runner)
    assert before is not None and after == before + 10


def test_an_injected_runner_is_still_the_only_source(monkeypatch: pytest.MonkeyPatch) -> None:
    _native_host(monkeypatch, _COUNTERS)
    assert mg._available_memory_mb(lambda argv: (1, "")) is None


@pytest.mark.skipif(sys.platform != "darwin", reason="reads the macOS kernel")
def test_the_macos_swap_reading_has_the_programs_exact_shape() -> None:
    native = mg._native_host_probe(["sysctl", "-n", "vm.swapusage"])
    assert native is not None
    assert re.fullmatch(r"total = [\d.]+M  used = [\d.]+M  free = [\d.]+M\n", native)
