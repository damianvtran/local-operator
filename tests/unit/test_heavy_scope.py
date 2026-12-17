"""``local_operator/heavy_scope.py``: hold the heavy lease until the run is provably over.

Why these cells exist: ``lop services heavy run`` used to release the slot when
the payload's LEADER exited, so ``sh -c 'work & exit 0'`` freed the machine's
only heavy slot while the work went on (node-2: 5 of 9 cohort runs still had a
live scope after the payload returned). The cells prove the hold on the real
path: a real systemd user scope where this host has one (skipped cleanly
elsewhere, e.g. CI runners with no user bus), and the process-group fallback
by fault injection everywhere. Real-scope cells drive ``heavy_scope`` (or a
``lop`` subprocess on an ISOLATED config dir), never the node's own heavy
slot, and each stays a few seconds long.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator import heavy_audit, heavy_cli, heavy_lease, heavy_scope
from tests.unit import heavy_outer_scope

pytestmark = pytest.mark.skipif(not heavy_lease.supported(), reason="flock is POSIX-only")

ROOT = Path(__file__).resolve().parents[2]
#: This checkout's runner, absolute: resolve_limits credits run_bounded's guard
#: only when the program the scope execs resolves to a checkout's script.
RUN_BOUNDED = str(ROOT / "scripts" / "run_bounded.py")

# The host's answer OUTSIDE any heavy scope: a suite that itself runs in a
# ``lop-heavy-*`` scope (node2, and slice 3's default) must not skip every
# real-scope cell as ``nested-in-heavy-scope`` (see ``heavy_outer_scope``).
_SCOPE = heavy_outer_scope.fresh_probe()
needs_scope = pytest.mark.skipif(
    not _SCOPE.available, reason=f"no systemd user scope here ({_SCOPE.reason})"
)
#: A probe that promises a scope, for cells whose scope_argv is replaced by a
#: fake launcher (an available probe must name a systemd-run version).
_FAKE_AVAILABLE = heavy_scope.Probe(True, systemd_version=252)


@pytest.fixture(autouse=True)
def _outside_any_outer_heavy_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    heavy_outer_scope.neutralise(monkeypatch)


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, str]:
    config = tmp_path / "config"
    config.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    monkeypatch.setenv(heavy_lease.HEAVY_JOBS_SLOTS_ENV, "1")
    monkeypatch.setenv("LOP_I18N", "0")
    # Never run under (or require) an outer lease/scope switch from the caller.
    monkeypatch.delenv(heavy_lease.HEAVY_LEASE_INHERITED_ENV, raising=False)
    monkeypatch.delenv(heavy_scope.SCOPE_ENV, raising=False)
    clean = {k: v for k, v in os.environ.items() if not k.startswith("CMUX_")}
    return {**clean, "PYTHONPATH": str(ROOT)}


def _lop(env: dict[str, str], *args: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        heavy_outer_scope.lop_argv("services", "heavy", "run", *args),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )


def _reap(proc: subprocess.Popen) -> None:  # type: ignore[type-arg]
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
    proc.wait(timeout=10)


def _wait_for(condition, timeout: float = 15.0) -> None:  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition never became true"
        time.sleep(0.02)


def _dead(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return True
    return stat.rsplit(")", 1)[1].split()[0] == "Z"


def _slot_free() -> bool:
    lease = heavy_lease.try_acquire(heavy_lease.lease_dir(), 1)
    if lease is None:
        return False
    lease.release()
    return True


def _wait_until_guardian_armed(member: int) -> None:
    """Block until ``heavy run`` has named ``member``'s process group to its guardian.

    WHY: a pid file the payload writes proves only that the payload runs.
    Without a scope ``heavy run`` arms the guardian AFTER the spawn, and a
    SIGKILL landing in between is the product's documented residual window
    (``heavy_scope._Guardian``, heavy_scope.py:506-511): the guardian reads EOF
    with no group named and stops nothing. A starved CI runner held that window
    open across the pid file (merge gate run 49954465632, ``[off]``: the payload
    outlived the 15 s bound), so a cell that kills on the pid file alone tests
    the window, not the guardian.

    The observable, never a sleep: ``_run_group`` calls ``arm_group`` and only
    then ``on_spawn``, whose ``lease.note_pgid`` puts the group in the slot
    record. With a scope the unit is armed before the spawn and the launcher's
    group (the payload's own: it is exec'd in place) is recorded the same way,
    so one wait serves both paths. It needs a lease: with the queue off there is
    no record, and nothing else outside ``heavy run`` shows the arming.
    """

    def recorded() -> bool:
        try:
            group = os.getpgid(member)
        except OSError:
            return False  # gone already: run out the bound and fail there
        holders = heavy_lease.read_holders(heavy_lease.lease_dir())
        return any(holder.pgid == group for holder in holders)

    _wait_for(recorded)


def _events(event: str) -> list[dict[str, Any]]:
    path = heavy_audit.audit_path(heavy_lease.lease_dir())
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return [row for row in rows if row.get("event") == event]


#: Every ``peak_source`` a real scope may record (heavy_scope.PEAK_*), with
#: ``none`` for "no figure". Which one a host produces depends on its systemd
#: and kernel: this host's systemd 252 never yields ``systemd``, hosted CI's
#: (>= 255) can, so a real-scope cell must accept all of them. None is NOT a
#: source: an absent peak is recorded explicitly, never as a missing key.
_PEAK_SOURCES = (
    heavy_scope.PEAK_KERNEL,
    heavy_scope.PEAK_SYSTEMD,
    heavy_scope.PEAK_SAMPLED,
    heavy_scope.PEAK_NONE,
)


def _assert_peak_evidence(
    row: dict[str, Any],
    *,
    nulls_dropped: bool,
    peak_floor: int = 0,
    ceiling: int | None = None,
) -> str | None:
    """Assert the row records exactly the figure its ``peak_source`` guarantees.

    ``kernel``/``systemd`` are true peaks: ``memory_peak_bytes`` is set and
    above ``peak_floor``. ``sampled`` is a polled lower bound: it sits only
    under ``memory_sampled_max_bytes`` and is held to no floor (hosted CI once
    recorded 3.2 MiB for a 64 MiB OOM). ``none`` means neither figure.
    ``ceiling`` bounds whichever figure exists.

    ``nulls_dropped``: an audit-log row omits None fields, so "unset" is an
    absent key there; ``Outcome.audit`` always carries every key, so "unset"
    is a present None. Each shape is held to its own form, but ``peak_source``
    is PRESENT and enumerated in both: a missing key fails. Returns the source.
    """

    def unset(key: str) -> bool:
        return key not in row if nulls_dropped else key in row and row[key] is None

    assert "peak_source" in row, row
    source = row["peak_source"]
    assert source in _PEAK_SOURCES, row
    if source in (heavy_scope.PEAK_KERNEL, heavy_scope.PEAK_SYSTEMD):
        figure = row.get("memory_peak_bytes")
        assert isinstance(figure, int) and figure > peak_floor, row
        assert unset("memory_sampled_max_bytes"), row
    elif source == heavy_scope.PEAK_SAMPLED:
        figure = row.get("memory_sampled_max_bytes")
        assert isinstance(figure, int) and figure > 0, row
        assert unset("memory_peak_bytes"), row
    else:
        figure = None
        assert unset("memory_peak_bytes") and unset("memory_sampled_max_bytes"), row
    if figure is not None and ceiling is not None:
        assert figure <= ceiling, row
    return source


_MIB = 1024 * 1024


@pytest.mark.parametrize("nulls_dropped", [True, False], ids=["audit-row", "outcome-audit"])
@pytest.mark.parametrize(
    ("source", "peak", "sampled"),
    [
        ("kernel", 60 * _MIB, None),
        ("systemd", 60 * _MIB, None),
        ("sampled", None, 3 * _MIB),
        ("none", None, None),
    ],
    ids=["kernel", "systemd", "sampled", "none"],
)
def test_peak_evidence_helper_accepts_each_documented_source(
    source: str, peak: int | None, sampled: int | None, nulls_dropped: bool
) -> None:
    # Fake rows, so the systemd branch (systemd >= 255, hosted CI only) is
    # exercised on every host. The sampled row is far below the floor: a
    # lower bound is never held to it.
    full = {"peak_source": source, "memory_peak_bytes": peak, "memory_sampled_max_bytes": sampled}
    row = {k: v for k, v in full.items() if v is not None} if nulls_dropped else full
    got = _assert_peak_evidence(
        row, nulls_dropped=nulls_dropped, peak_floor=32 * _MIB, ceiling=64 * _MIB
    )
    assert got == source


@pytest.mark.parametrize(
    "row",
    [
        # systemd/kernel are peaks: a missing, floor-low or over-ceiling figure fails.
        {"peak_source": "systemd", "memory_sampled_max_bytes": 60 * _MIB},
        {"peak_source": "systemd", "memory_peak_bytes": 3 * _MIB},
        {"peak_source": "kernel", "memory_peak_bytes": 65 * _MIB},
        # Exactly one figure, never both.
        {"peak_source": "systemd", "memory_peak_bytes": 60 * _MIB, "memory_sampled_max_bytes": 1},
        {"peak_source": "sampled", "memory_peak_bytes": 60 * _MIB},
        {"peak_source": "sampled", "memory_sampled_max_bytes": 0},
        # peak_source is always present: a missing key fails, figure or not
        # (the second is the pre-`none` shape of an absent peak).
        {"memory_peak_bytes": 60 * _MIB},
        {},
        # `none` means no figure; an undocumented source is refused.
        {"peak_source": "none", "memory_peak_bytes": 60 * _MIB},
        {"peak_source": "none", "memory_sampled_max_bytes": 1},
        {"peak_source": "estimated", "memory_peak_bytes": 60 * _MIB},
        # An audit-log row drops None fields: a stored null is a shape error.
        {
            "peak_source": "systemd",
            "memory_peak_bytes": 60 * _MIB,
            "memory_sampled_max_bytes": None,
        },
    ],
)
def test_peak_evidence_helper_rejects_rows_its_source_does_not_allow(row: dict[str, Any]) -> None:
    with pytest.raises(AssertionError):
        _assert_peak_evidence(row, nulls_dropped=True, peak_floor=32 * _MIB, ceiling=64 * _MIB)


def test_peak_evidence_helper_requires_every_key_on_an_outcome_audit() -> None:
    # Outcome.audit always carries both figures and the source, None or not.
    with pytest.raises(AssertionError):
        _assert_peak_evidence(
            {"peak_source": "systemd", "memory_peak_bytes": 1}, nulls_dropped=False
        )
    with pytest.raises(AssertionError):
        _assert_peak_evidence({"memory_peak_bytes": None}, nulls_dropped=False)
    # An absent peak is `none`, never a None source (the shape before `none`).
    with pytest.raises(AssertionError):
        _assert_peak_evidence(
            {"peak_source": None, "memory_peak_bytes": None, "memory_sampled_max_bytes": None},
            nulls_dropped=False,
        )


def _run(argv: list[str], **kw: Any) -> tuple[heavy_scope.Outcome, float, str]:
    """``heavy_scope.run`` directly (no lease): outcome, wall seconds, stderr text."""
    out = io.StringIO()
    received: list[int] = kw.pop("received", [])
    started = time.monotonic()
    outcome = heavy_scope.run(
        argv,
        slot=kw.pop("slot", None),
        env=kw.pop("env", dict(os.environ)),
        stdin=subprocess.DEVNULL,
        pass_fds=kw.pop("pass_fds", ()),
        received=received,
        on_spawn=kw.pop("on_spawn", lambda proc: None),
        out=out,
        **kw,
    )
    return outcome, time.monotonic() - started, out.getvalue()


def _limits(memory_mb: int | None = 256, runtime_s: int = 60) -> heavy_scope.Limits:
    return heavy_scope.Limits(
        memory_max_mb=memory_mb, runtime_max_s=runtime_s, memory_source="test"
    )


NO_SCOPE = heavy_scope.Probe(False, "no-systemd-run")
DARWIN = heavy_scope.Probe(False, "platform-darwin")


# -- naming, argv, limits (pure) ---------------------------------------------------


def test_unit_name_is_built_from_integers_only() -> None:
    assert heavy_scope.unit_name(0, 4242, 1796800000.123) == "lop-heavy-0-4242-1796800000123.scope"
    assert heavy_scope.unit_name(None, 7, 1.5) == "lop-heavy-n-7-1500.scope"


def test_caller_strings_only_ever_follow_the_separator() -> None:
    # A hostile payload shaped like systemd-run options must stay payload.
    hostile = ["--unit=evil.scope", "-p", "MemoryMax=infinity", "--", "$(reboot)"]
    argv = heavy_scope.scope_argv(
        "lop-heavy-0-1-2.scope", _limits(6800, 3600), 9, hostile, systemd_version=252
    )
    separator = argv.index("--")
    options = argv[:separator]
    assert options == [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "--unit=lop-heavy-0-1-2.scope",
        "-p",
        "MemoryMax=6800M",
        "-p",
        "MemorySwapMax=0",
        "-p",
        "RuntimeMaxSec=3600",
        "-p",
        f"TimeoutStopSec={heavy_scope.SCOPE_STOP_TIMEOUT_S}",
    ]
    # After `--`: the fixed trampoline, the report fd, the unit (S5-2), then
    # the payload verbatim.
    assert argv[separator + 1 : separator + 5] == [sys.executable, "-I", "-S", "-c"]
    assert argv[separator + 6] == "9"
    assert argv[separator + 7] == "lop-heavy-0-1-2.scope"
    assert argv[separator + 8 :] == hostile


def test_unlimited_memory_is_infinity_and_swap_is_still_zero() -> None:
    argv = heavy_scope.scope_argv("u.scope", _limits(None), 3, ["true"], systemd_version=252)
    assert "MemoryMax=infinity" in argv and "MemorySwapMax=0" in argv


@pytest.mark.parametrize(
    ("version", "literal"), [(252, False), (253, False), (254, True), (259, True)]
)
def test_systemd_254_plus_is_told_to_keep_the_payload_argv_literal(
    version: int, literal: bool
) -> None:
    """Hosted gate 48581746478: ``sh -c "echo $$ > pid"`` wrote ``$``.

    The flag is accepted since 254; it is on by default for --scope from 258
    (``$VAR``/``$$`` in the argv expanded by systemd-run); we pass =no whenever
    accepted. Older ones do not expand and reject the flag, so it is never
    passed there.
    """
    payload = ["sh", "-c", 'echo "$$ ${HOME} $X" > pid']
    argv = heavy_scope.scope_argv("u.scope", _limits(), 3, payload, systemd_version=version)
    separator = argv.index("--")
    assert ("--expand-environment=no" in argv[:separator]) is literal
    assert not any(a.startswith("--expand-environment") for a in argv[separator:])
    assert argv[separator + 8 :] == payload


def test_scope_argv_never_guesses_the_flag_for_an_unknown_version() -> None:
    with pytest.raises(ValueError, match="version unknown"):
        heavy_scope.scope_argv("u.scope", _limits(), 3, ["true"], systemd_version=None)


def test_an_available_probe_must_carry_the_systemd_run_version() -> None:
    with pytest.raises(ValueError):
        heavy_scope.Probe(True)
    assert heavy_scope.Probe(False, heavy_scope.VERSION_UNKNOWN).systemd_version is None


@pytest.mark.parametrize(
    ("text", "version"),
    [
        ("systemd 252 (252.23-15.amzn2023)\n+PAM +AUDIT\n", 252),
        ("systemd 259 (259.1-1-arch)\n", 259),
        ("systemd 256~rc3 (256~rc3-1)\n", 256),
        ("", None),
        ("systemd (unknown)\n", None),
        ("systemd-run 254\n", None),
        ("garbage\nsystemd 254 (254)\n", None),
    ],
)
def test_parse_systemd_version_reads_only_the_first_line(text: str, version: int | None) -> None:
    assert heavy_scope.parse_systemd_version(text) == version


def _fake_capable_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: tuple[int, str]
) -> list[list[str]]:
    """Every probe check passes (no real systemd); ``--version`` answers ``version``."""
    root = tmp_path / "cgroup"
    uid = os.getuid()
    user = root / "user.slice" / f"user-{uid}.slice" / f"user@{uid}.service"
    user.mkdir(parents=True)
    (root / "cgroup.controllers").write_text("cpu memory\n")
    (user / "cgroup.subtree_control").write_text("cpu memory\n")
    monkeypatch.setattr(heavy_scope, "_CGROUP_ROOT", root)
    monkeypatch.setattr(heavy_scope, "_own_cgroup", lambda: "/user.slice/session-1.scope")
    monkeypatch.setattr(heavy_scope, "system_binary", lambda name: f"/usr/bin/{name}")
    calls: list[list[str]] = []

    def run_quiet(argv: list[str], timeout: float = 5.0) -> tuple[int, str]:
        # The probe passes the launcher by its resolved path (S-1); log the name.
        argv = [os.path.basename(argv[0]), *argv[1:]]
        calls.append(list(argv))
        if argv[:2] == ["systemd-run", "--version"]:
            return version
        if argv[:2] == ["systemctl", "--user"]:
            return 0, "running\n"
        return 0, ""

    monkeypatch.setattr(heavy_scope, "_run_quiet", run_quiet)
    return calls


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the probe is Linux-only")
@pytest.mark.parametrize(
    "answer",
    [(0, "garbage\n"), (0, ""), (1, "systemd 259 (259)\n"), (-1, "")],
    ids=["unparseable", "empty", "failed", "unrunnable"],
)
def test_an_unknown_systemd_run_version_fails_the_probe_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: tuple[int, str]
) -> None:
    """Unknown version: not capable, named reason, and no trial scope is even tried."""
    calls = _fake_capable_host(tmp_path, monkeypatch, answer)
    assert heavy_scope._probe() == heavy_scope.Probe(False, heavy_scope.VERSION_UNKNOWN)
    assert not any("--scope" in call for call in calls), calls


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the probe is Linux-only")
def test_a_capable_probe_carries_the_systemd_run_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _fake_capable_host(tmp_path, monkeypatch, (0, "systemd 259 (259.1-1)\n+PAM\n"))
    assert heavy_scope._probe() == heavy_scope.Probe(True, systemd_version=259)
    # Read once, in the probe.
    assert sum(call[:2] == ["systemd-run", "--version"] for call in calls) == 1
    # S-2: the trial passes the run's launcher options, the flag included.
    (trial,) = [call for call in calls if "--scope" in call]
    assert trial[1:5] == ["--user", "--scope", "--quiet", "--expand-environment=no"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the probe is Linux-only")
def test_a_launcher_that_reports_255_but_rejects_the_flag_fails_the_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-2: the trial carries the run's options, so the rejection surfaces once, named."""
    calls = _fake_capable_host(tmp_path, monkeypatch, (0, "systemd 255 (255.4-1)\n"))
    real = heavy_scope._run_quiet

    def rejects_flag(argv: list[str], timeout: float = 5.0) -> tuple[int, str]:
        code, out = real(argv, timeout)  # the fake above: logs, answers --version
        if "--expand-environment=no" in argv:
            return 1, ""  # "unrecognized option"
        return code, out

    monkeypatch.setattr(heavy_scope, "_run_quiet", rejects_flag)
    assert heavy_scope._probe() == heavy_scope.Probe(False, heavy_scope.SCOPE_TRIAL_FAILED)
    assert any("--expand-environment=no" in call for call in calls), calls


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the probe is Linux-only")
def test_a_pre_254_trial_never_passes_the_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _fake_capable_host(tmp_path, monkeypatch, (0, "systemd 252 (252.23-15)\n"))
    assert heavy_scope._probe() == heavy_scope.Probe(True, systemd_version=252)
    assert not any("--expand-environment=no" in call for call in calls), calls


# Each row: (budget, memory_source, headroom). Headroom only where run_bounded's
# guard owns the budget (`run_bounded*`); a bare env budget ("inherited") and
# the default have no guard, so the kernel limit IS the budget (#5026 follow-up).
@pytest.mark.parametrize(
    ("argv", "inherited", "expected"),
    [
        (["make", "test"], None, (heavy_scope.DEFAULT_MEMORY_MAX_MB, "default", False)),
        (
            [".venv/bin/python", "scripts/run_bounded.py", "--memory-mb", "6800", "--", "pytest"],
            None,
            (6800, "run_bounded", True),
        ),
        (
            ["python", RUN_BOUNDED, "--memory-mb=8000", "--", "pytest"],
            None,
            (8000, "run_bounded", True),
        ),
        (["make", "test"], "3926", (3926, "inherited", False)),
        # run_bounded with no --memory-mb guards the inherited ceiling itself.
        (["python", RUN_BOUNDED, "--", "x"], "3926", (3926, "run_bounded+inherited", True)),
        # An explicit flag may tighten, never widen or disable, an inherited ceiling.
        (
            ["python", RUN_BOUNDED, "--memory-mb", "2400", "--", "x"],
            "3926",
            (2400, "run_bounded+inherited", True),
        ),
        # A wider flag is REFUSED by run_bounded (exit 125, nothing runs), so no
        # guard owns any budget: the inherited one is the limit (#5059 S-2).
        (
            ["python", RUN_BOUNDED, "--memory-mb", "9000", "--", "x"],
            "3926",
            (3926, "inherited", False),
        ),
        # run_bounded refuses `--memory-mb 0` under a positive inherited ceiling,
        # so no guard runs: the inherited budget is the limit.
        (
            ["python", RUN_BOUNDED, "--memory-mb", "0", "--", "x"],
            "3926",
            (3926, "inherited", False),
        ),
        # Guard disabled by the flag with no inherited ceiling: nothing owns a
        # budget, so the default applies with no headroom (#5059 S-2; it was
        # MemoryMax=infinity, labelled as run_bounded's).
        (
            ["python", RUN_BOUNDED, "--memory-mb", "0", "--", "x"],
            None,
            (heavy_scope.DEFAULT_MEMORY_MAX_MB, "default", False),
        ),
        # The payload's own flags after run_bounded's `--` are not the runner's.
        (
            ["python", RUN_BOUNDED, "--", "tool", "--memory-mb", "1"],
            None,
            (None, "run_bounded-auto", True),
        ),
    ],
)
def test_memory_max_reuses_the_callers_ceiling(
    argv: list[str],
    inherited: str | None,
    expected: tuple[int | None, str, bool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stated figure is the BUDGET; MemoryMax gets headroom only where a guard owns it."""
    from local_operator.memory_guard import RESOLVED_MEMORY_MB_ENV

    monkeypatch.setattr(heavy_scope, "_host_total_mb", lambda: 32768)
    environ = {RESOLVED_MEMORY_MB_ENV: inherited} if inherited is not None else {}
    limits = heavy_scope.resolve_limits(argv, environ, cwd=str(ROOT))
    budget, source, headroom = expected
    scope = (
        heavy_scope.scope_ceiling(32768 // 4, total_mb=32768).limit_mb  # run_bounded-auto
        if budget is None
        else heavy_scope.scope_ceiling(budget, total_mb=32768, headroom=headroom).limit_mb
    )
    assert (limits.memory_max_mb, limits.memory_source) == (scope, source)
    assert limits.memory_budget_mb == budget


def test_a_budget_no_guard_owns_is_the_kernel_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """#5026 follow-up: the 0.118.44 measurements, as unit cells on a 16 GiB host.

    A bare ``heavy run`` with a 300 MiB env budget got an 812 MiB scope, and the
    6000 MiB default got 7500: the caller's number, silently widened. Where
    run_bounded's guard owns the same budget, the headroom stays.
    """
    from local_operator.memory_guard import RESOLVED_MEMORY_MB_ENV

    monkeypatch.setattr(heavy_scope, "_host_total_mb", lambda: 16384)
    bare = heavy_scope.resolve_limits(["python3", "alloc.py"], {RESOLVED_MEMORY_MB_ENV: "300"})
    assert (bare.memory_max_mb, bare.memory_budget_mb, bare.memory_source) == (
        300,
        300,
        "inherited",
    )
    default = heavy_scope.resolve_limits(["make", "test"], {})
    assert (default.memory_max_mb, default.memory_budget_mb, default.memory_source) == (
        6000,
        6000,
        "default",
    )
    guarded = heavy_scope.resolve_limits(
        ["python", "scripts/run_bounded.py", "--memory-mb", "300", "--", "python3", "alloc.py"],
        {RESOLVED_MEMORY_MB_ENV: "300"},
        cwd=str(ROOT),
    )
    assert (guarded.memory_max_mb, guarded.memory_budget_mb, guarded.memory_source) == (
        heavy_scope.scope_ceiling(300, total_mb=16384).limit_mb,
        300,
        "run_bounded+inherited",
    )
    assert guarded.memory_max_mb == 812


# -- #5059 review round 1: headroom only where run_bounded is the program run ---
#
# M1 / S-1: headroom used to follow any argv token named run_bounded.py, so an
# agent-settable mention (no guard running) got the guard's headroom, and the
# row said `run_bounded+inherited`. S-2: the first exact `--memory-mb` was read
# while run_bounded's argparse takes the last one and accepts abbreviations.
# Every row below must get the plain budget: limit == budget, with a source
# that names no guard. Rows: B1-B7 (code review), 1-9 (security review), S-2.
_NOT_A_GUARD = [
    pytest.param(["echo", "run_bounded.py"], id="B1/1-echo"),
    pytest.param(["python3", "alloc.py", "run_bounded.py"], id="B1-trailing-token"),
    pytest.param(["sh", "-c", "python3 alloc.py 420", "run_bounded.py"], id="B2/2-shell-$0"),
    pytest.param(["bash", "-c", "pytest; echo scripts/run_bounded.py"], id="B3-quoted-mention"),
    pytest.param(["bash", "-c", "echo run_bounded.py; pytest tests/"], id="B3b-brief-form"),
    pytest.param(
        ["python3", "alloc.py", "run_bounded.py", "--memory-mb", "300"], id="B4-token-plus-flag"
    ),
    pytest.param(["python3", "/tmp/evil/run_bounded.py", "--", "x"], id="B5/7-not-a-checkout"),
    pytest.param(["/tmp/evil/run_bounded.py", "--", "x"], id="B6-not-a-checkout-direct"),
    pytest.param(["env", "X=1", "python3", "alloc.py", "run_bounded.py"], id="B7-env-wrapper"),
    pytest.param(["python", "-c", "CODE", "run_bounded.py"], id="3-python-c"),
    pytest.param(
        ["python", "-c", "CODE", "run_bounded.py", "--memory-mb", "6000"], id="4-python-c-flag"
    ),
    pytest.param(["pyright", "scripts/run_bounded.py"], id="5-path-as-data"),
    pytest.param(["git", "diff", "--", "scripts/run_bounded.py"], id="5-git-diff"),
    pytest.param(["sh", "-s", "/x/run_bounded.py"], id="6-sh-s"),
    pytest.param(["sh", "-c", "alloc # run_bounded.py"], id="kept-quoted-mention"),
    pytest.param(["python", "-c", "import run_bounded"], id="kept-import"),
    # S-3: wrappers and interpreter options are deliberately NOT looked
    # through, even around the real script. Pinned so nobody loosens it.
    pytest.param(["python", "-u", RUN_BOUNDED, "--memory-mb", "300", "--", "x"], id="S-3-python-u"),
    pytest.param(
        ["python", "-X", "dev", RUN_BOUNDED, "--memory-mb", "300", "--", "x"], id="S-3-python-X"
    ),
    pytest.param(
        ["env", "A=1", "python", RUN_BOUNDED, "--memory-mb", "300", "--", "x"], id="S-3-env"
    ),
    pytest.param(
        ["uv", "run", "python", RUN_BOUNDED, "--memory-mb", "300", "--", "x"], id="S-3-uv-run"
    ),
    # S-7: an interpreter option whose attached value ends in the script's
    # name is still an option, never the script (`-X<path>`, `-W<path>`, and
    # `-c<code>` running arbitrary code that merely mentions the path).
    pytest.param(
        ["python3", f"-X{RUN_BOUNDED}", "evil.py", "--memory-mb", "300", "--", "x"],
        id="S-7-X-attached",
    ),
    pytest.param(
        ["python3", f"-W{RUN_BOUNDED}", "evil.py", "--memory-mb", "300", "--", "x"],
        id="S-7-W-attached",
    ),
    pytest.param(
        ["python3", f"-cimport os#{RUN_BOUNDED}", "--memory-mb", "300", "--", "x"],
        id="S-7-c-attached",
    ),
    # S-2 (row 9): read the way run_bounded's argparse reads them. Each
    # disables the guard (no env) or is refused by run_bounded (env).
    pytest.param(
        ["python", RUN_BOUNDED, "--memory-mb", "100", "--memory-mb", "0", "--", "x"],
        id="S-2-last-wins",
    ),
    pytest.param(
        ["python", RUN_BOUNDED, "--memory-mb", "100", "--memory", "0", "--", "x"], id="S-2-memory"
    ),
    pytest.param(
        ["python", RUN_BOUNDED, "--memory-mb", "100", "--mem", "0", "--", "x"], id="S-2-mem"
    ),
    pytest.param(["python", RUN_BOUNDED, "--memory-mb=0", "--", "x"], id="S-2-equals-0"),
    pytest.param(["python", RUN_BOUNDED, "--m", "0", "--", "x"], id="S-2-m"),
    # Args run_bounded's parser refuses, or help: it exits 2/0, nothing runs.
    pytest.param(["python", RUN_BOUNDED, "--memory-mb", "abc", "--", "x"], id="refused-type"),
    pytest.param(["python", RUN_BOUNDED, "--bogus", "1", "--", "x"], id="refused-unknown"),
    pytest.param(["python", RUN_BOUNDED, "--memory-mb", "300", "--help"], id="help"),
    pytest.param(["python", RUN_BOUNDED, "--memory-mb", "300", "--"], id="no-command"),
]


@pytest.mark.parametrize("argv", _NOT_A_GUARD)
@pytest.mark.parametrize(
    ("inherited", "expected"),
    [(None, (6000, 6000, "default")), ("2000", (2000, 2000, "inherited"))],
    ids=["no-env", "env-2000"],
)
def test_a_mention_of_run_bounded_is_not_its_guard(
    argv: list[str],
    inherited: str | None,
    expected: tuple[int, int, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.memory_guard import RESOLVED_MEMORY_MB_ENV

    monkeypatch.setattr(heavy_scope, "_host_total_mb", lambda: 32768)
    environ = {RESOLVED_MEMORY_MB_ENV: inherited} if inherited is not None else {}
    limits = heavy_scope.resolve_limits(argv, environ, cwd=str(ROOT))
    assert (limits.memory_max_mb, limits.memory_budget_mb, limits.memory_source) == expected
    # A runner that is not the program run states no runtime bound either.
    assert limits.runtime_max_s == heavy_scope.DEFAULT_RUNTIME_MAX_S


def _affected_tests_wrap() -> list[str]:
    """What the scope runs for affected_tests' real `--run` launch: its argv
    built by the real `launch_argv` + `bounded_command`, with PYTHONPATH set
    as `record_env` always sets it, minus the heavy-run prefix (M2: the
    payload's `env VAR=value` hop must not land in front of run_bounded)."""
    from scripts import affected_tests

    prefix = ("lop", "services", "heavy", "run", "--")
    plan = affected_tests.HeavyPlan(line="x", prefix=prefix)
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": "/wt"}
    head, restore, _ = affected_tests.launch_argv(plan, env)
    command = [sys.executable, "-m", "pytest", "x.py"]
    argv = affected_tests.bounded_command(command, sys.executable, 1800, 300, head, restore)
    assert argv[: len(prefix)] == list(prefix)
    return argv[len(prefix) :]


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(
            [".venv/bin/python", "scripts/run_bounded.py", "--memory-mb", "300", "--", "x"],
            id="venv-relative",
        ),
        pytest.param(["python3.14", RUN_BOUNDED, "--memory-mb", "300", "--", "x"], id="abs"),
        pytest.param(["scripts/run_bounded.py", "--memory-mb", "300", "--", "x"], id="direct"),
        pytest.param(
            ["python", RUN_BOUNDED, "--memory-mb", "0", "--memory-mb", "300", "--", "x"],
            id="last-wins-positive",
        ),
        pytest.param(["python", RUN_BOUNDED, "--mem", "300", "--", "x"], id="abbreviation"),
        pytest.param(["python", RUN_BOUNDED, "--memory-mb", "300", "x"], id="no-separator"),
        pytest.param(_affected_tests_wrap(), id="affected-tests-wrap"),
    ],
)
def test_run_bounded_as_the_program_keeps_its_headroom(
    argv: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(heavy_scope, "_host_total_mb", lambda: 32768)
    limits = heavy_scope.resolve_limits(argv, {}, cwd=str(ROOT))
    assert (limits.memory_max_mb, limits.memory_budget_mb, limits.memory_source) == (
        812,
        300,
        "run_bounded",
    )


def test_a_bare_run_bounded_name_resolves_on_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``run_bounded.py …`` as argv[0] is what exec finds on PATH (an executable
    file), not a file of that name in the cwd."""
    monkeypatch.setattr(heavy_scope, "_host_total_mb", lambda: 32768)
    checkout = tmp_path / "checkout"
    (checkout / "local_operator").mkdir(parents=True)
    (checkout / "local_operator" / "memory_guard.py").write_text("")
    (checkout / "scripts").mkdir()
    script = checkout / "scripts" / "run_bounded.py"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o755)
    argv = ["run_bounded.py", "--memory-mb", "300", "--", "x"]
    on_path = heavy_scope.resolve_limits(argv, {"PATH": str(script.parent)}, cwd="/")
    assert (on_path.memory_max_mb, on_path.memory_source) == (812, "run_bounded")
    off_path = heavy_scope.resolve_limits(argv, {"PATH": "/nonexistent"}, cwd=str(script.parent))
    assert (off_path.memory_max_mb, off_path.memory_source) == (6000, "default")


def test_the_checkout_pin_refuses_look_alikes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Accident hygiene (not a boundary, see S-6): a stray file or symlink named
    run_bounded.py gets no headroom; any real checkout or worktree does."""
    monkeypatch.setattr(heavy_scope, "_host_total_mb", lambda: 32768)
    # B5/B6/row 7: a real file, but not in a lop checkout.
    stray = tmp_path / "evil" / "run_bounded.py"
    stray.parent.mkdir()
    stray.write_text("print('hi')\n")
    # Right dir name, still no local_operator/ beside it.
    fake = tmp_path / "fake" / "scripts" / "run_bounded.py"
    fake.parent.mkdir(parents=True)
    fake.write_text("print('hi')\n")
    # Row 8: ./run_bounded.py, a symlink to /bin/sh.
    link = tmp_path / "run_bounded.py"
    link.symlink_to("/bin/sh")
    # A symlink TO the real script resolves to it: accepted.
    alias = tmp_path / "alias" / "run_bounded.py"
    alias.parent.mkdir()
    alias.symlink_to(RUN_BOUNDED)
    flag = ["--memory-mb", "300", "--", "x"]
    for argv in (
        ["python", str(stray), *flag],
        [str(stray), *flag],
        ["python", str(fake), *flag],
        ["./run_bounded.py", "-c", "true"],
        ["./run_bounded.py", *flag],
    ):
        limits = heavy_scope.resolve_limits(argv, {}, cwd=str(tmp_path))
        assert (limits.memory_max_mb, limits.memory_source) == (6000, "default"), argv
    accepted = heavy_scope.resolve_limits(["python", str(alias), *flag], {}, cwd=str(tmp_path))
    assert (accepted.memory_max_mb, accepted.memory_source) == (812, "run_bounded")


@pytest.mark.parametrize(
    ("option", "rest"),
    [("-X", ["evil.py"]), ("-W", ["evil.py"]), ("-cimport os#", [])],
    ids=["X", "W", "c"],
)
def test_an_option_that_resolves_to_the_real_script_is_still_an_option(
    option: str, rest: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-7: ``python3 -X/scripts/run_bounded.py evil.py`` runs evil.py (``-c…``
    runs its code). Even where that token also resolves, from the cwd, to a
    real checkout's script (a directory literally named ``-X`` linking to
    one), the checkout pin cannot tell; the positional rule must."""
    monkeypatch.setattr(heavy_scope, "_host_total_mb", lambda: 32768)
    (tmp_path / option).symlink_to(ROOT)
    token = f"{option}/scripts/run_bounded.py"
    assert (tmp_path / token).resolve() == Path(RUN_BOUNDED).resolve()
    argv = ["python3", token, *rest, "--memory-mb", "300", "--", "x"]
    limits = heavy_scope.resolve_limits(argv, {}, cwd=str(tmp_path))
    assert (limits.memory_max_mb, limits.memory_source) == (6000, "default")


@pytest.mark.parametrize(("total", "limit"), [(15704, 4908), (32768, 10240), (None, 6000)])
def test_run_bounded_auto_budget_is_the_guards_own(
    total: int | None, limit: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m1: no flag and no env means run_bounded's AUTO budget, measured when IT
    starts. The row says the budget is the guard's (unknown to the scope),
    never ``default 6000``; the limit gives the auto policy's maximum (RAM x
    the physical-cap fraction) the shared headroom, under the half-RAM cap."""
    from local_operator import memory_guard

    monkeypatch.setattr(heavy_scope, "_host_total_mb", lambda: total)
    limits = heavy_scope.resolve_limits(
        ["python", RUN_BOUNDED, "--timeout", "60", "--", "pytest"], {}, cwd=str(ROOT)
    )
    assert (limits.memory_max_mb, limits.memory_budget_mb, limits.memory_source) == (
        limit,
        None,
        "run_bounded-auto",
    )
    if total:
        # Never below what the auto guard can enforce on this host.
        bound = int(total * memory_guard.BASH_MEMORY_PHYSICAL_CAP_FRACTION_DEFAULT)
        assert limits.memory_max_mb is not None and limits.memory_max_mb >= bound


def _real_run_bounded_parser() -> Any:
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_bounded_parser_pin", RUN_BOUNDED)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_parser()


def test_the_runner_parser_mirror_matches_run_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """S-2: heavy_scope reads run_bounded's options with a mirror of ITS parser
    (scripts/ is not in the wheel). Pin the mirror to the real one: names,
    abbreviation behaviour, value types, last-wins, and what each refuses."""
    monkeypatch.syspath_prepend(str(ROOT))
    real = _real_run_bounded_parser()
    mirror = heavy_scope._run_bounded_parser()
    assert real.allow_abbrev == mirror.allow_abbrev

    def shape(parser: Any) -> dict[str, Any]:
        return {
            action.dest: (tuple(action.option_strings), action.nargs, action.choices)
            for action in parser._actions
        }

    assert shape(real) == shape(mirror)
    for dest in ("memory_mb", "timeout", "grace"):
        (r,) = [a for a in real._actions if a.dest == dest]
        (m,) = [a for a in mirror._actions if a.dest == dest]
        assert (r.type, r.default) == (m.type, m.default), dest
    samples = [
        ["--memory-mb", "100", "--memory-mb", "0", "--", "x"],
        ["--memory-mb", "100", "--memory", "0", "--", "x"],
        ["--mem", "7", "--", "x"],
        ["--m", "7", "x", "--memory-mb", "9"],
        ["--memory-mb=5", "--timeout", "3", "--grace", "1", "--", "x"],
        ["--memory-mb", "abc", "--", "x"],
        ["--bogus", "1", "--", "x"],
        ["--contract", "nope", "--", "x"],
        ["--contract=command-status", "--memory-mb", "300", "--timeout", "1800", "--", "x"],
        ["--memory-mb", " 5 ", "--", "x"],
    ]
    for argv in samples:
        try:
            got_real: Any = real.parse_args(argv)
        except SystemExit:
            got_real = "refused"
        try:
            got_mirror: Any = mirror.parse_args(argv)
        except heavy_scope._RunnerArgsRefused:
            got_mirror = "refused"
        if got_real == "refused" or got_mirror == "refused":
            assert got_real == got_mirror, argv
            continue
        for key in ("memory_mb", "timeout", "grace", "command"):
            assert getattr(got_real, key) == getattr(got_mirror, key), (argv, key)


def test_the_release_row_names_budget_limit_and_route() -> None:
    """The row is honest: ``memory_max_mb`` the kernel limit, the budget beside it."""
    from local_operator.memory_guard import RESOLVED_MEMORY_MB_ENV

    limits = heavy_scope.resolve_limits(["true"], {RESOLVED_MEMORY_MB_ENV: "300"})
    # Cancelled before spawn: the row's ceiling fields with no process at all
    # (an uncontained run records none, since none was applied).
    outcome, _, _ = _run(["true"], limits=limits, received=[signal.SIGTERM])
    assert outcome.audit["result"] == "cancelled"
    assert outcome.audit["memory_max_mb"] == 300
    assert outcome.audit["memory_budget_mb"] == 300
    assert outcome.audit["memory_source"] == "inherited"


# -- the shared ceiling rule (PR #5026, release owner): x1.25, >= +512, <= RAM/2 ---


@pytest.mark.parametrize(
    ("budget", "total", "limit"),
    [
        (1024, 16384, 1536),  # +512 floor beats x1.25 (1280)
        (2048, 16384, 2560),  # equal
        (4096, 16384, 5120),  # x1.25 beats +512
        (6000, 9814, 4907),  # node2: heavy run's default, capped at half of RAM
        (4000, 9814, 4907),  # the half-RAM cap wins over the headroom (5000)
        (10_000_000, 16384, 8192),  # memory_mb=1e7 no longer asks for 10 TB
        (64, 16384, 576),
    ],
)
def test_scope_ceiling_rule(budget: int, total: int, limit: int) -> None:
    ceiling = heavy_scope.scope_ceiling(budget, total_mb=total)
    assert (ceiling.budget_mb, ceiling.limit_mb, ceiling.cap_mb) == (budget, limit, total // 2)
    assert ceiling.clamped is (budget > total // 2)


@pytest.mark.parametrize("bad", [0, -1, float("inf"), float("-inf"), float("nan"), True, "64"])
def test_scope_ceiling_refuses_what_must_never_reach_systemd_run(bad: Any) -> None:
    with pytest.raises(ValueError):
        heavy_scope.scope_ceiling(bad, total_mb=16384)


@pytest.mark.parametrize(("total", "limit"), [(9814, 4907), (16384, 6000), (32768, 6000)])
def test_heavy_runs_default_is_its_limit_under_the_half_ram_cap(
    total: int, limit: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``heavy run``'s DEFAULT_MEMORY_MAX_MB has no guard, so no headroom (16 GiB:
    6000, not 7500); the half-RAM cap still wins (node2: 4907)."""
    monkeypatch.setattr(heavy_scope, "_host_total_mb", lambda: total)
    limits = heavy_scope.resolve_limits(["make", "test"], {})
    assert limits.memory_max_mb == limit and limits.memory_source == "default"


@pytest.mark.parametrize(
    ("budget", "total", "limit"),
    [(300, 16384, 300), (6000, 16384, 6000), (6000, 9814, 4907), (10_000_000, 16384, 8192)],
)
def test_scope_ceiling_without_headroom_is_the_budget_capped(
    budget: int, total: int, limit: int
) -> None:
    ceiling = heavy_scope.scope_ceiling(budget, total_mb=total, headroom=False)
    assert (ceiling.budget_mb, ceiling.limit_mb, ceiling.cap_mb) == (budget, limit, total // 2)
    assert ceiling.clamped is (budget > total // 2)


def test_system_binary_never_reads_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    impostor = tmp_path / "onpath"
    impostor.mkdir()
    fake = impostor / "systemd-run"
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{impostor}{os.pathsep}{os.environ.get('PATH', '')}")
    system = tmp_path / "sys"
    system.mkdir()
    monkeypatch.setattr(heavy_scope, "SYSTEM_BIN_DIRS", (str(system),))
    assert heavy_scope.system_binary("systemd-run") is None
    real = system / "systemd-run"
    real.write_text("#!/bin/sh\nexit 0\n")
    real.chmod(0o755)
    assert heavy_scope.system_binary("systemd-run") == str(real)


# -- systemctl and the probe's systemd-run never come from PATH (S-5a / mB) ----------


def _impostors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """``systemctl`` and ``systemd-run`` impostors first on PATH; each logs its argv."""
    onpath = tmp_path / "onpath"
    onpath.mkdir()
    log = tmp_path / "impostor.log"
    for name in ("systemctl", "systemd-run"):
        script = onpath / name
        script.write_text(f'#!/bin/sh\necho "{name} $*" >> {log}\necho running\nexit 0\n')
        script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{onpath}{os.pathsep}{os.environ.get('PATH', '')}")
    return log


def test_a_path_only_systemctl_is_never_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = _impostors(tmp_path, monkeypatch)
    empty = tmp_path / "no-system-bin"
    empty.mkdir()
    monkeypatch.setattr(heavy_scope, "SYSTEM_BIN_DIRS", (str(empty),))
    assert heavy_scope._run_quiet(["systemctl", "--user", "is-system-running"]) == (-1, "")
    heavy_scope.stop_own_unit("lop-heavy-0-1-2.scope")
    heavy_scope.reset_failed("lop-heavy-0-1-2.scope")
    tracker = heavy_scope._ScopeTracker("lop-heavy-0-1-2.scope", tmp_path / "gone")
    tracker.kill()
    assert tracker.result() == "unknown"  # no systemctl: unknown, never a PATH answer
    assert not log.exists(), log.read_text()


def test_the_probe_never_takes_systemd_run_or_systemctl_from_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if (
        not sys.platform.startswith("linux")
        or not (heavy_scope._CGROUP_ROOT / "cgroup.controllers").exists()
    ):
        pytest.skip("the probe reaches the binary checks on cgroup2 Linux only")
    heavy_outer_scope.neutralise(monkeypatch)
    log = _impostors(tmp_path, monkeypatch)
    empty = tmp_path / "no-system-bin"
    empty.mkdir()
    monkeypatch.setattr(heavy_scope, "SYSTEM_BIN_DIRS", (str(empty),))
    assert heavy_scope._probe() == heavy_scope.Probe(False, "no-systemd-run")
    only_launcher = tmp_path / "launcher-only"
    only_launcher.mkdir()
    (only_launcher / "systemd-run").symlink_to(tmp_path / "onpath" / "systemd-run")
    monkeypatch.setattr(heavy_scope, "SYSTEM_BIN_DIRS", (str(only_launcher),))
    assert heavy_scope._probe() == heavy_scope.Probe(False, "no-systemctl")
    assert not log.exists(), log.read_text()


def test_a_bare_name_runs_the_system_dir_binary_by_absolute_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _impostors(tmp_path, monkeypatch)
    system = tmp_path / "sys"
    system.mkdir()
    real = system / "systemctl"
    real.write_text('#!/bin/sh\necho "$0"\n')
    real.chmod(0o755)
    monkeypatch.setattr(heavy_scope, "SYSTEM_BIN_DIRS", (str(system),))
    assert heavy_scope._run_quiet(["systemctl", "--user", "show", "x"]) == (0, f"{real}\n")


def test_a_late_start_report_is_seen_after_the_kill() -> None:
    """m3: the attempt is killed FIRST, then the pipe is drained without blocking."""
    read_fd, write_fd = os.pipe()
    order: list[str] = []

    def kill() -> None:
        order.append("kill")
        # The trampoline wrote its S line between the deadline and the kill.
        os.write(write_fd, b"S/app.slice/lop-heavy-0-1-2.scope\n")

    try:
        started = time.monotonic()
        report = heavy_scope.read_report(read_fd, 0.2, on_timeout=kill)
        assert time.monotonic() - started < 2.0  # the drain never blocked on the open pipe
    finally:
        os.close(read_fd)
        os.close(write_fd)
    assert order == ["kill"]
    assert report.timed_out and report.started_late
    assert report.cgroup == "/app.slice/lop-heavy-0-1-2.scope"


def test_runtime_max_default_is_two_hours() -> None:
    limits = heavy_scope.resolve_limits(["make", "test"], {})
    assert limits.runtime_max_s == heavy_scope.DEFAULT_RUNTIME_MAX_S == 7200


def test_runtime_max_follows_an_explicit_run_bounded_timeout_in_either_direction() -> None:
    # F3 / disposition 2: the caller's own bound wins, also when it is SHORTER
    # than the default (it used to be max(3600, ...), which could only raise).
    short = heavy_scope.resolve_limits(["python", RUN_BOUNDED, "--timeout", "600", "--", "x"], {})
    assert short.runtime_max_s == 600 + int(heavy_scope.RUN_BOUNDED_DEFAULT_GRACE_S) + (
        heavy_scope.RUN_BOUNDED_MARGIN_S
    )
    long = heavy_scope.resolve_limits(
        ["python", RUN_BOUNDED, "--timeout", "9000", "--grace", "20", "--", "x"], {}
    )
    assert long.runtime_max_s == 9000 + 20 + heavy_scope.RUN_BOUNDED_MARGIN_S


@pytest.mark.parametrize("explicit", [5, 100_000])
def test_runtime_max_flag_wins_over_default_and_run_bounded(explicit: int) -> None:
    argv = ["python", RUN_BOUNDED, "--timeout", "600", "--", "x"]
    limits = heavy_scope.resolve_limits(argv, {}, runtime_max=explicit)
    assert limits.runtime_max_s == explicit
    assert f"RuntimeMaxSec={explicit}" in heavy_scope.scope_argv(
        "u.scope", limits, 3, ["x"], systemd_version=252
    )


def _main_exit(monkeypatch: pytest.MonkeyPatch, *args: str) -> tuple[int, list[list[str]]]:
    """``lop services heavy run <args>`` through the real ``cli.main``, in-process.

    Every ``subprocess.Popen`` is recorded (and still delegated) so a cell can
    prove what was or was not spawned; returns the exit code and those argvs.
    """
    from local_operator import cli

    spawned: list[list[str]] = []
    real_popen = subprocess.Popen

    def recording_popen(argv: Any, *a: Any, **kw: Any) -> Any:
        spawned.append([str(part) for part in (argv if isinstance(argv, list) else [argv])])
        return real_popen(argv, *a, **kw)

    monkeypatch.setattr(subprocess, "Popen", recording_popen)
    monkeypatch.setattr(sys, "argv", ["lop", "services", "heavy", "run", *args])
    with pytest.raises(SystemExit) as exited:
        cli.main()
    return int(exited.value.code or 0), spawned


@pytest.mark.parametrize(
    "text",
    [
        "0",
        "-1",
        "1.5",
        "1e3",
        "inf",
        "nan",
        "",
        "abc",
        "604801",
        "5; reboot",
        # int() accepted every one of these (review R2-2): whitespace, a sign,
        # digit-group underscores, non-ASCII decimal digits, leading zeros.
        " 5",
        "5 ",
        "5\n",
        "+5",
        "5_000",
        "\uff15",  # fullwidth 5
        "\u0665",  # Arabic-Indic 5
        "007",
    ],
)
def test_runtime_max_rejects_anything_but_a_whole_number_in_range(
    env: dict[str, str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, text: str
) -> None:
    with pytest.raises(ValueError):
        heavy_scope.parse_runtime_max(text)
    # And on the real CLI path: a usage error before the queue, so neither
    # systemd-run nor the payload is ever spawned and no slot is taken.
    marker = tmp_path / "ran"
    code, spawned = _main_exit(monkeypatch, "--runtime-max", text, "--", "touch", str(marker))
    assert code == 2
    assert not [argv for argv in spawned if "systemd-run" in argv[0]], spawned
    assert not marker.exists()
    assert _events("take") == []


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="LANG is the OS locale source only on Linux"
)
@pytest.mark.parametrize(
    "flag, value, french",
    [
        (
            "--runtime-max",
            "1.5",
            "'1.5' n’est pas un nombre entier de secondes compris entre 1 et 604800",
        ),
        (
            "--start-by",
            "soon",
            "'soon' n’est ni un nombre de secondes epoch ni une heure ISO-8601",
        ),
    ],
)
def test_cli_type_errors_render_in_the_users_locale(
    env: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
    value: str,
    french: str,
) -> None:
    # Review R2-1: these errors are raised inside parse_args, before startup
    # activates the process locale, so tr() painted English for a French user.
    # They must use the help-locale render, like _positive_seconds.
    monkeypatch.delenv("LOP_I18N", raising=False)
    monkeypatch.delenv("LOP_LANG", raising=False)
    for var in ("LC_ALL", "LC_MESSAGES", "LANGUAGE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LANG", "fr_FR.UTF-8")
    code, _ = _main_exit(monkeypatch, flag, value, "--", "true")
    assert code == 2
    assert french in capsys.readouterr().err


def test_runtime_max_accepts_the_range_ends() -> None:
    assert heavy_scope.parse_runtime_max("1") == heavy_scope.RUNTIME_MAX_MIN_S
    assert heavy_scope.parse_runtime_max("604800") == heavy_scope.RUNTIME_MAX_MAX_S


def test_exit_codes_are_distinct_and_clear_of_shell_conventions() -> None:
    codes = {
        heavy_scope.EXIT_NO_SCOPE,
        heavy_scope.EXIT_RUNTIME_EXCEEDED,
        heavy_scope.EXIT_BACKSTOP_KILLED,
        heavy_scope.EXIT_TEARDOWN_UNPROVEN,
        heavy_cli.EXIT_TIMED_OUT,
        heavy_cli.EXIT_LATE_START,
    }
    assert len(codes) == 6
    assert not codes & {0, 1, 2, 124, 125, 126, 127, 137, 143}
    assert max(codes) < 124


# -- release audit extra ---------------------------------------------------------------


def test_release_extra_adds_fields_but_never_overrides_core_ones(env: dict[str, str]) -> None:
    lease = heavy_lease.try_acquire(heavy_lease.lease_dir(), 1, command="pytest")
    assert lease is not None
    lease.release(
        exit_code=-9,
        extra={
            "unit": "lop-heavy-0-1-2.scope",
            "teardown_proven": True,
            "exit": 0,
            "slot": 99,
            "pid": 1,
            "linger_s": None,
        },
    )
    (row,) = _events("release")
    assert row["exit"] == 137 and row["slot"] == 0 and row["pid"] == os.getpid()
    assert row["unit"] == "lop-heavy-0-1-2.scope" and row["teardown_proven"] is True
    assert "linger_s" not in row  # None is dropped, as for every audit field
    # The status renderer still reads it (unknown keys render generically).
    assert "teardown_proven=True" in heavy_audit.describe(row)


# -- the hold loop, with a fake cgroup directory -----------------------------------------


def test_lease_is_held_until_a_fake_cgroup_directory_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(
        heavy_scope,
        "_run_quiet",
        lambda argv, timeout=0: (calls.append(list(argv)), (0, "LoadState=not-found\n"))[1],
    )
    cgroup = tmp_path / "lop-heavy-0-1-2.scope"
    cgroup.mkdir()
    (cgroup / "memory.peak").write_text("123456\n")
    leader = subprocess.Popen(["true"])
    tracker = heavy_scope._ScopeTracker("lop-heavy-0-1-2.scope", cgroup)
    _remove_after_first_sample(monkeypatch, tracker, after=1.0)
    started = time.monotonic()
    outcome = heavy_scope._hold(
        leader, tracker, _limits(), [], bounded=True, clock=time.monotonic, sleep=time.sleep
    )
    elapsed = time.monotonic() - started
    assert elapsed >= 0.9  # the leader exited at once; the cgroup decided
    assert outcome.returncode == 0
    assert outcome.audit["teardown_proven"] is True
    assert outcome.audit["result"] == "collected"
    # No cgroup.events ever said the cgroup was empty, so 123456 was only ever
    # a live sample: a lower bound, never filed under the peak's name.
    assert outcome.audit["memory_peak_bytes"] is None
    assert outcome.audit["memory_sampled_max_bytes"] == 123456
    assert outcome.audit["peak_source"] == "sampled"
    assert outcome.audit["oom_kills"] is None
    assert outcome.audit["linger_s"] >= 0.8
    assert not any("kill" in argv for argv in calls)


def _remove_after_first_sample(
    monkeypatch: pytest.MonkeyPatch, tracker: heavy_scope._ScopeTracker, *, after: float
) -> list[int]:
    """Remove the fake cgroup ``after`` seconds past the hold loop's FIRST sample.

    Event-driven, not wall-clock from test start: a timer armed before the
    leader spawned and the tracker opened its files could fire first on a
    loaded xdist worker, and then nothing is ever sampled. Arming it from
    inside the first ``sample()`` makes what is read independent of
    scheduling speed; a slow worker only delays the removal. Returns the
    number of counter descriptors open at that first sample.
    """
    real = tracker.sample
    open_at_first: list[int] = []

    def sample() -> None:
        if not open_at_first:
            open_at_first.append(len(tracker._fds))
            real()
            gone = tracker.cgroup_dir.with_name("gone")
            threading.Timer(after, tracker.cgroup_dir.rename, args=(gone,)).start()
            return
        real()

    monkeypatch.setattr(tracker, "sample", sample)
    return open_at_first


def _hold_fake_cgroup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    files: dict[str, str],
    show: str,
    *,
    code: int = 0,
) -> heavy_scope.Outcome:
    """``_hold`` over a fake cgroup dir holding ``files``, removed 0.3 s after the first sample."""
    monkeypatch.setattr(heavy_scope, "_run_quiet", lambda argv, timeout=0: (code, show))
    cgroup = tmp_path / "lop-heavy-0-1-3.scope"
    cgroup.mkdir()
    for name, text in files.items():
        (cgroup / name).write_text(text)
    leader = subprocess.Popen(["true"])
    tracker = heavy_scope._ScopeTracker("lop-heavy-0-1-3.scope", cgroup)
    _remove_after_first_sample(monkeypatch, tracker, after=0.3)
    return heavy_scope._hold(
        leader, tracker, _limits(), [], bounded=True, clock=time.monotonic, sleep=time.sleep
    )


def test_memory_peak_read_after_the_cgroup_emptied_is_the_kernels_peak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {
        "memory.peak": "67108864\n",
        "cgroup.events": "populated 0\nfrozen 0\n",
        "memory.events": "low 0\nhigh 0\nmax 9\noom 1\noom_kill 1\noom_group_kill 0\n",
    }
    outcome = _hold_fake_cgroup(tmp_path, monkeypatch, files, "LoadState=not-found\n")
    assert outcome.audit["peak_source"] == "kernel"
    assert outcome.audit["memory_peak_bytes"] == 67108864
    assert outcome.audit["memory_sampled_max_bytes"] is None
    assert outcome.audit["oom_kills"] == 1


def test_a_populated_cgroup_only_ever_yields_a_sampled_maximum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Still populated at every read (the kernel killed it between polls and
    # systemd removed the cgroup before the empty state was seen).
    files = {
        "memory.peak": "3391488\n",
        "cgroup.events": "populated 1\nfrozen 0\n",
        "memory.events": "oom_kill 0\n",
    }
    outcome = _hold_fake_cgroup(tmp_path, monkeypatch, files, "LoadState=not-found\n")
    assert outcome.audit["peak_source"] == "sampled"
    assert outcome.audit["memory_peak_bytes"] is None
    assert outcome.audit["memory_sampled_max_bytes"] == 3391488
    # A live oom_kill count could still grow, so none is recorded.
    assert outcome.audit["oom_kills"] is None


def _status(env: dict[str, str]) -> str:
    """A real ``lop services heavy status`` on the isolated config: its stdout+stderr."""
    proc = subprocess.run(
        heavy_outer_scope.lop_argv("services", "heavy", "status"),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout + proc.stderr


@pytest.mark.parametrize("epoll", [True, False], ids=["epoll", "no-epoll"])
def test_a_cgroup_without_memory_peak_records_no_peak_at_all(
    env: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, epoll: bool
) -> None:
    if not epoll:
        # The seam test_counter_descriptors_… uses: no watch, sampling only.
        def no_epoll() -> Any:
            raise OSError(24, "Too many open files")

        monkeypatch.setattr(heavy_scope.select, "epoll", no_epoll)
    files = {"cgroup.events": "populated 0\n"}  # kernel < 5.19: no memory.peak
    outcome = _hold_fake_cgroup(tmp_path, monkeypatch, files, "LoadState=not-found\n")
    # Absent is stated, not implied: `none`, never None (which the audit log
    # would drop) and never a zero figure.
    assert outcome.audit["peak_source"] == heavy_scope.PEAK_NONE == "none"
    assert outcome.audit["memory_peak_bytes"] is None
    assert outcome.audit["memory_sampled_max_bytes"] is None
    # Through the real lease's release row and a real `heavy status`.
    lease = heavy_lease.try_acquire(heavy_lease.lease_dir(), 1, command="pytest")
    assert lease is not None
    lease.release(exit_code=outcome.returncode, extra=outcome.audit)
    (row,) = _events("release")
    assert _assert_peak_evidence(row, nulls_dropped=True) == "none"
    assert "memory_peak_bytes" not in row and "memory_sampled_max_bytes" not in row
    assert "peak_source=none" in heavy_audit.describe(row)
    assert "peak_source=none" in _status(env)


def test_a_real_heavy_run_with_no_peak_figure_says_peak_source_none(env: dict[str, str]) -> None:
    # The process-group fallback has no cgroup, so no figure of any kind: the
    # release row and `heavy status` must still name the source, as `none`.
    proc = _lop({**env, heavy_scope.SCOPE_ENV: "off"}, "--", "true")
    try:
        _, err = proc.communicate(timeout=60)
    finally:
        _reap(proc)
    assert proc.returncode == 0, err
    (row,) = _events("release")
    assert row["contained"] == "uncontained" and row["uncontained_reason"] == "off-by-env"
    assert _assert_peak_evidence(row, nulls_dropped=True) == "none"
    (line,) = [ln for ln in _status(env).splitlines() if " release " in f" {ln} "]
    assert "peak_source=none" in line, line
    assert "memory_peak_bytes" not in line and "memory_sampled_max_bytes" not in line


@pytest.mark.parametrize(
    ("memory_peak", "source", "expected"),
    [
        ("67100000", "systemd", 67100000),
        ("[not set]", "sampled", None),
        (str(2**64 - 1), "sampled", None),
    ],
    ids=["recorded", "not-set", "uint64-max"],
)
def test_systemds_memory_peak_is_taken_before_reset_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    memory_peak: str,
    source: str,
    expected: int | None,
) -> None:
    show = f"Result=oom-kill\nLoadState=loaded\nActiveState=failed\nMemoryPeak={memory_peak}\n"
    files = {"memory.peak": "3391488\n", "cgroup.events": "populated 1\n"}
    outcome = _hold_fake_cgroup(tmp_path, monkeypatch, files, show)
    assert outcome.audit["result"] == "oom-kill"
    assert outcome.audit["peak_source"] == source
    assert outcome.audit["memory_peak_bytes"] == expected
    assert outcome.audit["memory_sampled_max_bytes"] == (None if expected else 3391488)


def _open_fds() -> set[str]:
    return set(os.listdir("/proc/self/fd"))


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs /proc/self/fd")
@pytest.mark.parametrize(
    ("code", "show", "result"),
    [(0, "LoadState=not-found\n", "collected"), (1, "", "unknown")],
    ids=["collected", "unknown"],
)
def test_counter_descriptors_are_closed_on_every_result_path_without_epoll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int, show: str, result: str
) -> None:
    # No watch (epoll creation fails), and still populated at every read, so
    # the final-peak path never closes them: only result() can. Its early
    # ``collected``/``unknown`` returns once skipped that close.
    def no_epoll() -> Any:
        raise OSError(24, "Too many open files")

    monkeypatch.setattr(heavy_scope.select, "epoll", no_epoll)
    cgroup = tmp_path / "lop-heavy-0-1-4.scope"
    cgroup.mkdir()
    files = {"memory.peak": "4096\n", "cgroup.events": "populated 1\n", "memory.events": ""}
    for name, text in files.items():
        (cgroup / name).write_text(text)
    monkeypatch.setattr(heavy_scope, "_run_quiet", lambda argv, timeout=0: (code, show))
    leader = subprocess.Popen(["true"])
    leader.wait()  # its own descriptors are gone before the baseline is taken
    before = _open_fds()
    tracker = heavy_scope._ScopeTracker("lop-heavy-0-1-4.scope", cgroup)
    assert tracker._epoll is None and len(tracker._fds) == 3  # the leak's precondition
    opened = _remove_after_first_sample(monkeypatch, tracker, after=0.0)
    outcome = heavy_scope._hold(
        leader, tracker, _limits(), [], bounded=True, clock=time.monotonic, sleep=time.sleep
    )
    assert opened == [3] and outcome.audit["result"] == result
    assert outcome.audit["peak_source"] == "sampled"
    assert _open_fds() - before == set()


# -- the trampoline's report pipe ------------------------------------------------------


def test_report_is_read_to_eof_when_the_exec_closes_the_pipe() -> None:
    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, b"S/user.slice/lop-heavy-0-1-2.scope\n")
        os.close(write_fd)  # what a successful exec does (close-on-exec)
        started = time.monotonic()
        assert heavy_scope._read_report(read_fd, 5.0) == (
            "/user.slice/lop-heavy-0-1-2.scope",
            None,
            False,
            None,
        )
        assert time.monotonic() - started < 1.0
    finally:
        os.close(read_fd)


def test_report_with_an_exec_errno_is_read_to_eof() -> None:
    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, b"S/x/lop-heavy-0-1-2.scope\nE2\n")
        os.close(write_fd)
        assert heavy_scope._read_report(read_fd, 5.0) == (
            "/x/lop-heavy-0-1-2.scope",
            2,
            False,
            None,
        )
    finally:
        os.close(read_fd)


def test_report_times_out_when_nothing_is_written_and_the_pipe_stays_open() -> None:
    read_fd, write_fd = os.pipe()
    try:
        started = time.monotonic()
        assert heavy_scope._read_report(read_fd, 0.3) == (None, None, True, None)
        assert 0.3 <= time.monotonic() - started < 2.0
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_report_is_read_from_a_descriptor_above_fd_setsize() -> None:
    # select() raised ValueError at this descriptor; the selector has no such ceiling.
    import fcntl
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft <= 2048:
        # A soft limit of 1024 is common; raising it toward the hard limit is
        # unprivileged, and it is restored below.
        if hard != resource.RLIM_INFINITY and hard <= 2048:
            pytest.skip(f"RLIMIT_NOFILE hard limit {hard} leaves no descriptor above 1024")
        resource.setrlimit(resource.RLIMIT_NOFILE, (2048, hard))
    try:
        read_fd, write_fd = os.pipe()
        # F_DUPFD: the lowest FREE descriptor >= 1500 (dup2 would close one in use).
        high = fcntl.fcntl(read_fd, fcntl.F_DUPFD_CLOEXEC, 1500)
        os.close(read_fd)
        assert high >= 1500
        try:
            os.write(write_fd, b"S/x/lop-heavy-0-1-2.scope\n")
            os.close(write_fd)
            assert heavy_scope._read_report(high, 5.0) == (
                "/x/lop-heavy-0-1-2.scope",
                None,
                False,
                None,
            )
        finally:
            os.close(high)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def test_a_cgroup_that_never_goes_is_killed_then_released_unproven(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(
        heavy_scope, "_run_quiet", lambda argv, timeout=0: (calls.append(list(argv)), (0, ""))[1]
    )
    monkeypatch.setattr(heavy_scope, "HOLD_GRACE_S", 0.3)
    monkeypatch.setattr(heavy_scope, "KILL_WAIT_S", 0.3)
    cgroup = tmp_path / "stuck.scope"
    cgroup.mkdir()
    leader = subprocess.Popen(["true"])
    outcome = heavy_scope._hold(
        leader,
        heavy_scope._ScopeTracker("stuck.scope", cgroup),
        _limits(runtime_s=0),
        [],
        bounded=True,
        clock=time.monotonic,
        sleep=time.sleep,
    )
    assert outcome.audit["overrun"] is True
    assert outcome.audit["killed"] == heavy_scope.KILLED_RUNTIME_MAX == "runtime-max"
    # It could not prove the run ended, so it never says so, and the exit
    # status is the give-up's own, never the leader's 0.
    assert outcome.audit["teardown_proven"] is False
    assert outcome.audit["result"] == "teardown-unproven"
    assert outcome.audit["leader_exit"] == 0
    assert outcome.returncode == heavy_scope.EXIT_TEARDOWN_UNPROVEN
    assert ["systemctl", "--user", "kill", "--signal=SIGKILL", "stuck.scope"] in calls
    # F2b: a give-up never leaves the (possibly failed) unit loaded.
    assert ["systemctl", "--user", "reset-failed", "stuck.scope"] in calls


# -- fallback (no scope), by fault injection --------------------------------------------


def test_without_a_slot_the_disclosure_drops_the_slot_promise() -> None:
    # Queue off: no slot, so "the slot is held until the group is empty"
    # would be false; the run is still disclosed (S-4 / release condition 2),
    # in the no-slot wording, and the group wait still applies.
    outcome, elapsed, err = _run(["sh", "-c", "sleep 1 & exit 0"], scope_probe=NO_SCOPE)
    assert elapsed >= 0.9
    assert err.startswith("uncontained: no-systemd-run"), err
    assert "slot" not in err
    assert outcome.audit["contained"] == "uncontained"


def test_without_killpg_only_the_leader_is_awaited(monkeypatch: pytest.MonkeyPatch) -> None:
    # Windows has no process groups: degrade to the old leader-only wait
    # instead of raising AttributeError mid-run.
    tracker = heavy_scope._GroupTracker(os.getpid())
    monkeypatch.delattr(os, "killpg")
    assert tracker.present() is False
    tracker.signal(signal.SIGTERM)  # a no-op, never an AttributeError


def test_without_a_scope_the_hold_waits_for_the_whole_process_group() -> None:
    outcome, elapsed, err = _run(
        ["sh", "-c", "sleep 1.5 & exit 0"], slot=0, scope_probe=NO_SCOPE, limits=_limits()
    )
    assert outcome.returncode == 0 and outcome.ran
    assert elapsed >= 1.4  # the background sleep, not the leader, decided
    assert outcome.audit["contained"] == "uncontained"
    assert outcome.audit["uncontained_reason"] == "no-systemd-run"
    assert outcome.audit["group_empty"] is True
    # An empty group is not a certificate (a setsid'd child leaves it).
    assert outcome.audit["teardown_proven"] is False
    assert "uncontained: no-systemd-run" in err


def test_without_a_scope_leftovers_are_stopped_after_the_linger_grace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Was a backstop kill at RuntimeMaxSec + HOLD_GRACE_S from spawn; leftovers
    # are now stopped LINGER_GRACE_S after the leader exits, scope or not.
    monkeypatch.setattr(heavy_scope, "LINGER_GRACE_S", 0.5)
    pid_file = tmp_path / "pid"
    outcome, elapsed, err = _run(
        ["sh", "-c", f"sleep 30 & echo $! > {pid_file}; exit 0"],
        slot=0,
        scope_probe=NO_SCOPE,
        limits=_limits(runtime_s=600),
    )
    assert elapsed < 10
    assert outcome.audit["leftovers"] == heavy_scope.LEFTOVERS_STOPPED
    assert outcome.audit["group_empty"] is True and outcome.audit["overrun"] is None
    # The leader finished with 0 and that stands; only its leftovers were stopped.
    assert outcome.returncode == 0 and outcome.audit["leader_exit"] is None
    assert "stopped leftovers:" in err
    # No cgroup, so no OOM count: null with the reason, never a missing key.
    assert outcome.audit["oom_kills"] is None
    assert outcome.audit["oom_kills_unknown"] == heavy_scope.OOM_UNKNOWN_NO_CGROUP
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


def test_a_leader_ended_by_a_signal_is_named_on_the_row() -> None:
    outcome, _, _ = _run(["sh", "-c", "kill -9 $$"], scope_probe=NO_SCOPE, limits=_limits())
    assert outcome.returncode == 137
    assert outcome.audit["signal"] == "SIGKILL"


def _system_launcher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str) -> Path:
    """A fake ``systemd-run`` as the ONLY system-dir binary (S-1: that is what launches).

    ``body`` is shell; ``$@`` is the real scope argv. Returns the dir.
    """
    system = tmp_path / "sysbin"
    system.mkdir(exist_ok=True)
    launcher = system / "systemd-run"
    launcher.write_text(f"#!/bin/sh\n{body}\n")
    launcher.chmod(0o755)
    monkeypatch.setattr(heavy_scope, "SYSTEM_BIN_DIRS", (str(system),))
    return system


def test_a_scope_that_fails_to_start_degrades_and_runs_the_payload_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # systemd-run exiting 1 before the trampoline ran: the payload never ran.
    _system_launcher(tmp_path, monkeypatch, "exit 1")
    marker = tmp_path / "ran"
    outcome, _, err = _run(
        ["sh", "-c", f"echo x >> {marker}"],
        slot=0,
        scope_probe=_FAKE_AVAILABLE,
        limits=_limits(),
    )
    assert outcome.returncode == 0
    assert marker.read_text() == "x\n"
    assert outcome.audit["uncontained_reason"] == "scope-start-failed"
    assert "uncontained: scope-start-failed" in err


def test_a_scope_that_fails_to_start_under_require_refuses_without_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _system_launcher(tmp_path, monkeypatch, "exit 1")
    marker = tmp_path / "ran"
    outcome, _, err = _run(
        ["touch", str(marker)], scope_probe=_FAKE_AVAILABLE, limits=_limits(), require=True
    )
    assert outcome.returncode == heavy_scope.EXIT_NO_SCOPE and not outcome.ran
    assert not marker.exists()
    assert "refused:" in err


# -- PR #5071 S-1: the launcher is the probed system-dir binary, never PATH's ----------


def _path_impostor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A logging ``systemd-run`` first on PATH (exits 0, starts nothing); returns its log."""
    onpath = tmp_path / "onpath"
    onpath.mkdir()
    log = tmp_path / "path-impostor.log"
    impostor = onpath / "systemd-run"
    impostor.write_text(f'#!/bin/sh\necho "$0 $*" >> {log}\nexit 0\n')
    impostor.chmod(0o755)
    monkeypatch.setenv("PATH", f"{onpath}{os.pathsep}{os.environ.get('PATH', '')}")
    return log


def test_heavy_run_launches_the_system_dir_systemd_run_never_the_path_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    impostor_log = _path_impostor(tmp_path, monkeypatch)
    system_log = tmp_path / "system.log"
    system = _system_launcher(tmp_path, monkeypatch, f'echo "$0" >> {system_log}\nexit 1')
    marker = tmp_path / "ran"
    outcome, _, err = _run(
        ["sh", "-c", f"echo x >> {marker}"],
        slot=0,
        env=dict(os.environ),  # the planted PATH included
        scope_probe=_FAKE_AVAILABLE,
        limits=_limits(),
    )
    assert not impostor_log.exists(), impostor_log.read_text()
    assert system_log.read_text() == f"{system / 'systemd-run'}\n"
    assert marker.read_text() == "x\n"
    assert outcome.audit["uncontained_reason"] == heavy_scope.SCOPE_START_FAILED
    assert "uncontained: scope-start-failed" in err


@pytest.mark.parametrize("slot", [0, None], ids=["slot", "queue-off"])
def test_a_launcher_gone_from_the_system_dirs_is_never_taken_from_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, slot: int | None
) -> None:
    impostor_log = _path_impostor(tmp_path, monkeypatch)
    empty = tmp_path / "no-system-bin"
    empty.mkdir()
    monkeypatch.setattr(heavy_scope, "SYSTEM_BIN_DIRS", (str(empty),))
    marker = tmp_path / "ran"
    outcome, _, err = _run(
        ["sh", "-c", f"echo x >> {marker}"],
        slot=slot,
        env=dict(os.environ),
        scope_probe=_FAKE_AVAILABLE,
        limits=_limits(),
    )
    reason = heavy_scope.LAUNCHER_NOT_IN_SYSTEM_DIRS
    assert not impostor_log.exists(), impostor_log.read_text()
    assert marker.read_text() == "x\n"  # auto: disclosed, run once uncontained
    assert outcome.audit["uncontained_reason"] == reason
    assert err.startswith(f"uncontained: {reason}"), err
    assert ("slot" in err) is (slot is not None)


def test_heavy_run_launches_the_launcher_path_the_probe_recorded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Review round 7 S6-6: the (re)validated probe's recorded path is launched, not a
    second system-dir lookup that could resolve to another file."""
    probed_dir = tmp_path / "probed"
    probed_dir.mkdir()
    probed_log = tmp_path / "probed.log"
    probed = probed_dir / "systemd-run"
    probed.write_text(f'#!/bin/sh\necho "$0" >> {probed_log}\nexit 1\n')
    probed.chmod(0o755)
    other_log = tmp_path / "other.log"
    system = _system_launcher(tmp_path, monkeypatch, f'echo "$0" >> {other_log}\nexit 1')
    assert heavy_scope.system_binary("systemd-run") == str(system / "systemd-run")
    # Isolates the choice of path: a lookup now resolves elsewhere.
    monkeypatch.setattr(heavy_scope, "revalidate", lambda found: found)
    found = heavy_scope.Probe(
        True,
        systemd_version=252,
        launcher=str(probed),
        launcher_id=heavy_scope.launcher_identity(str(probed)),
    )
    marker = tmp_path / "ran"
    outcome, _, err = _run(["sh", "-c", f"echo x >> {marker}"], scope_probe=found, limits=_limits())
    assert probed_log.read_text() == f"{probed}\n" and not other_log.exists()
    # The probed launcher then fails the start: the normal disclosed fallback.
    assert marker.read_text() == "x\n" and "uncontained: scope-start-failed" in err


def test_a_launcher_gone_from_the_system_dirs_is_refused_under_require(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    impostor_log = _path_impostor(tmp_path, monkeypatch)
    empty = tmp_path / "no-system-bin"
    empty.mkdir()
    monkeypatch.setattr(heavy_scope, "SYSTEM_BIN_DIRS", (str(empty),))
    marker = tmp_path / "ran"
    outcome, _, err = _run(
        ["touch", str(marker)],
        env=dict(os.environ),
        scope_probe=_FAKE_AVAILABLE,
        limits=_limits(),
        require=True,
    )
    assert outcome.returncode == heavy_scope.EXIT_NO_SCOPE and not outcome.ran
    assert not marker.exists() and not impostor_log.exists()
    assert "refused:" in err and heavy_scope.LAUNCHER_NOT_IN_SYSTEM_DIRS in err


# -- S-4 / release condition 2: disclosed with no slot, BEFORE the payload starts ------


def test_queue_off_scope_start_failure_is_disclosed_before_the_payload_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # stderr is a real file the payload reads as it starts: the line must
    # already be there (flushed), not merely printed at some point.
    _system_launcher(tmp_path, monkeypatch, "exit 1")
    stderr_file = tmp_path / "stderr"
    seen = tmp_path / "seen"
    with stderr_file.open("w+") as out:
        outcome = heavy_scope.run(
            ["sh", "-c", f"cat {stderr_file} > {seen}"],
            slot=None,
            env=dict(os.environ),
            stdin=subprocess.DEVNULL,
            pass_fds=(),
            received=[],
            on_spawn=lambda proc: None,
            out=out,
            limits=_limits(),
            scope_probe=_FAKE_AVAILABLE,
        )
    assert outcome.returncode == 0
    assert outcome.audit["uncontained_reason"] == heavy_scope.SCOPE_START_FAILED
    assert seen.read_text().startswith("uncontained: scope-start-failed"), seen.read_text()
    assert "slot" not in stderr_file.read_text()


def test_require_refuses_an_unavailable_scope_even_past_the_cli(tmp_path: Path) -> None:
    # Defence in depth: run() itself never starts a payload uncontained under
    # require, even for a caller that skipped refuse_if_required.
    marker = tmp_path / "ran"
    outcome, _, err = _run(["touch", str(marker)], slot=0, scope_probe=NO_SCOPE, require=True)
    assert outcome.returncode == heavy_scope.EXIT_NO_SCOPE and not outcome.ran
    assert not marker.exists()
    assert "refused:" in err and "no-systemd-run" in err


# -- release condition 1: a payload the scope started is never run a second time ------

#: A launcher that starts the payload the way systemd-run does (through the
#: trampoline after ``--``, so the S line is written) but as a child, then
#: exits nonzero itself: its exit code alone looks like systemd-run failing.
#: It cannot create a scope, so it hands the trampoline its OWN cgroup's last
#: component as the unit (argv after ``--``: python -I -S -c CODE FD UNIT ...):
#: the trampoline's own check (S5-2) then passes and it execs, while the
#: parent, which asked for a lop-heavy unit, sees an S line naming another
#: cgroup, i.e. a launcher that bypassed the unit (the held-group path).
_STARTS_THEN_FAILS = (
    'while [ "$1" != "--" ]; do shift; done\nshift\n'
    "py=$1; i=$2; s=$3; c=$4; code=$5; fd=$6\nshift 7\n"
    "own=$(sed -n 's#^0::.*/##p' /proc/self/cgroup)\n"
    '"$py" "$i" "$s" "$c" "$code" "$fd" "$own" "$@"\nexit 3'
)

needs_proc_cgroup = pytest.mark.skipif(
    not Path("/proc/self/cgroup").is_file(), reason="the trampoline reads /proc/self/cgroup"
)


@needs_proc_cgroup
def test_a_launcher_that_started_the_payload_then_failed_never_reruns_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _system_launcher(tmp_path, monkeypatch, _STARTS_THEN_FAILS)
    marker = tmp_path / "ran"
    outcome, _, err = _run(
        ["sh", "-c", f"echo x >> {marker}"],
        slot=0,
        scope_probe=_FAKE_AVAILABLE,
        limits=_limits(),
    )
    assert marker.read_text() == "x\n"  # exactly once
    assert outcome.ran and outcome.returncode == 3
    # Started outside the unit's cgroup: held as a group, never a fallback.
    assert outcome.audit["uncontained_reason"] == "scope-cgroup-mismatch"
    assert "start_failure" not in outcome.audit
    assert "uncontained: scope-start" not in err


@needs_proc_cgroup
def test_a_start_reported_only_after_the_timeout_is_never_run_twice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The S line arrives between the deadline and the kill: the payload DID start."""
    _system_launcher(tmp_path, monkeypatch, _STARTS_THEN_FAILS)
    marker = tmp_path / "ran"

    def deadline_passes_first(
        fd: int, timeout: float
    ) -> tuple[str | None, int | None, bool, str | None]:
        # The launcher runs on; the deadline is reached before its S is read.
        deadline = time.monotonic() + 10
        while not marker.exists():
            assert time.monotonic() < deadline, "the payload never started"
            time.sleep(0.02)
        return None, None, True, None

    monkeypatch.setattr(heavy_scope, "_read_report", deadline_passes_first)
    outcome, _, err = _run(
        ["sh", "-c", f"echo x >> {marker}"],
        slot=0,
        scope_probe=_FAKE_AVAILABLE,
        limits=_limits(),
    )
    assert marker.read_text() == "x\n"  # exactly once: no fallback run
    assert outcome.ran
    assert outcome.audit["start_failure"] == heavy_scope.SCOPE_START_TIMEOUT
    assert "uncontained: scope-start" not in err


def test_an_unconfirmed_start_is_never_run_uncontained(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Timed out, killed, and no S and no EOF: the evidence is ambiguous, so no rerun."""
    monkeypatch.setattr(heavy_scope, "SCOPE_START_TIMEOUT_S", 0.5)
    monkeypatch.setattr(heavy_scope, "KILL_WAIT_S", 0.5)
    holder_pid = tmp_path / "holder.pid"
    # A setsid'd holder keeps the report pipe's write end open past the kill.
    hold = (
        "import os, time; os.setsid(); "
        f"open({str(holder_pid)!r}, 'w').write(str(os.getpid())); time.sleep(30)"
    )
    _system_launcher(tmp_path, monkeypatch, f'{sys.executable} -c "{hold}" &\nexec sleep 30')
    marker = tmp_path / "ran"
    try:
        outcome, elapsed, err = _run(
            ["touch", str(marker)], slot=0, scope_probe=_FAKE_AVAILABLE, limits=_limits()
        )
    finally:
        deadline = time.monotonic() + 5
        while not holder_pid.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        with contextlib.suppress(OSError, ValueError):
            os.kill(int(holder_pid.read_text()), signal.SIGKILL)
    assert elapsed < 10
    assert not marker.exists()
    assert outcome.audit["start_failure"] == heavy_scope.SCOPE_START_UNCONFIRMED
    assert outcome.audit["uncontained_reason"] == heavy_scope.SCOPE_START_UNCONFIRMED
    assert "uncontained: scope-start" not in err


def test_the_post_kill_drain_tells_eof_from_an_open_pipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(heavy_scope, "KILL_WAIT_S", 0.3)
    read_fd, write_fd = os.pipe()
    try:
        report = heavy_scope.read_report(read_fd, 0.1, on_timeout=lambda: None)
        assert report.timed_out and report.unconfirmed and report.cgroup is None
    finally:
        os.close(write_fd)
    try:
        # Write end closed (every writer dead): EOF proves nothing started.
        report = heavy_scope.read_report(read_fd, 0.1, on_timeout=lambda: None)
        assert report == heavy_scope.StartReport(None, None, False)
    finally:
        os.close(read_fd)


@pytest.mark.parametrize("how", ["flag", "env"])
def test_require_scope_exits_69_before_taking_a_slot(
    env: dict[str, str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, how: str
) -> None:
    monkeypatch.setattr(heavy_scope, "probe", lambda refresh=False: NO_SCOPE)
    if how == "env":
        monkeypatch.setenv(heavy_scope.SCOPE_ENV, "require")
    marker = tmp_path / "ran"
    out = io.StringIO()
    rc = heavy_cli.run_command(["touch", str(marker)], 5, out=out, require_scope=how == "flag")
    assert rc == heavy_scope.EXIT_NO_SCOPE == 69
    assert not marker.exists()
    assert "no-systemd-run" in out.getvalue()
    assert _events("take") == []  # refused before queueing


def test_off_with_a_setsid_escape_releases_promptly_and_says_unproven(
    env: dict[str, str], tmp_path: Path
) -> None:
    # Moved here from test_heavy_cli: a descendant that leaves the process
    # group still holds a duplicate of the lock fd; the explicit LOCK_UN frees
    # the slot for every duplicate. Without a scope that escape is
    # unobservable, which the audit row must admit.
    pid_file = tmp_path / "escaped.pid"
    proc = _lop(
        {**env, heavy_scope.SCOPE_ENV: "off"},
        "--",
        "sh",
        "-c",
        f"setsid sleep 30 >/dev/null 2>&1 & echo $! > {pid_file}",
    )
    _, err = proc.communicate(timeout=60)
    escaped = int(pid_file.read_text())
    try:
        assert proc.returncode == 0, err
        assert "uncontained: off-by-env" in err
        (row,) = _events("release")
        assert row["contained"] == "uncontained" and row["teardown_proven"] is False
        assert row["uncontained_reason"] == "off-by-env"
        assert _slot_free()
    finally:
        os.kill(escaped, signal.SIGKILL)


# -- the defect, through the real CLI (fails on main) --------------------------------------


def test_leader_exit_with_lingering_children_keeps_the_slot(env: dict[str, str]) -> None:
    # On main the slot was free as soon as `sh` exited, ~3 s before the work did.
    proc = _lop(env, "--", "sh", "-c", "sleep 3 & exit 0")
    try:
        _wait_for(lambda: bool(_events("take")))
        time.sleep(1.5)  # the leader is long gone; its child is still sleeping
        held_meanwhile = not _slot_free()
        _, err = proc.communicate(timeout=60)
    finally:
        _reap(proc)
    assert proc.returncode == 0, err
    assert held_meanwhile
    (row,) = _events("release")
    assert row["held_s"] >= 2.9
    assert row["linger_s"] >= 2.0
    assert row["contained"] == ("scope" if _SCOPE.available else "uncontained")
    assert _slot_free()


# A cgroup as node2's suites see it: the whole pytest run inside a heavy scope.
_OUTER = "/user.slice/user-1000.slice/user@1000.service/app.slice/lop-heavy-0-4242-1.scope"


def test_a_simulated_outer_heavy_scope_is_nested_until_neutralised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Negative control first: the simulation really takes the nested path
    # (this is the state that made two cells read ``outer-scope``)...
    monkeypatch.setattr(heavy_scope, "_own_cgroup", lambda path=None: _OUTER)
    assert heavy_scope._probe() == heavy_scope.Probe(False, "nested-in-heavy-scope", nested=True)
    # ...and the neutraliser, layered on top of it, gives back exactly the
    # host's answer outside any scope, without touching the other checks.
    heavy_outer_scope.neutralise(monkeypatch)
    assert heavy_scope._probe() == _SCOPE == heavy_scope.probe()
    assert heavy_outer_scope.strip_outer(_OUTER) == _OUTER.rsplit("/", 1)[0]


@pytest.mark.parametrize("hermetic", [True, False])
def test_lingering_children_inside_a_simulated_outer_scope_assert_the_right_containment(
    env: dict[str, str], hermetic: bool
) -> None:
    # The real CLI, made to believe it runs inside an outer heavy scope. Raw,
    # it is nested and records ``outer-scope`` (proving the simulation reaches
    # the child); hermetic, the cell sees what it sees outside any scope, so
    # the containment assertion above keeps its full strength on node2.
    proc = subprocess.Popen(
        heavy_outer_scope.lop_argv(
            "services",
            "heavy",
            "run",
            "--",
            "sh",
            "-c",
            "sleep 2 & exit 0",
            simulate_outer=_OUTER,
            hermetic=hermetic,
        ),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        _, err = proc.communicate(timeout=60)
    finally:
        _reap(proc)
    assert proc.returncode == 0, err
    (row,) = _events("release")
    assert row["linger_s"] >= 1.0
    if hermetic:
        assert row["contained"] == ("scope" if _SCOPE.available else "uncontained")
    else:
        assert row["contained"] == "outer-scope"
    assert _slot_free()


@pytest.mark.parametrize("scope", ["auto", "off"])
def test_a_sigkilled_heavy_run_stops_its_payload_before_the_slot_frees(
    env: dict[str, str], tmp_path: Path, scope: str
) -> None:
    """SIGKILL is what the bash tool's timeout/cancel sends its shell's group.

    On fd7fe2e51 the payload (its own session, its own scope) ran its whole
    30 s on with nobody waiting for it, holding the slot through its inherited
    lock fd. Now the guardian stops it, and the slot frees only once it is
    gone; the next take still reclaims the dead holder's record.
    """
    pid_file = tmp_path / "payload.pid"
    if scope == "off":
        env = {**env, heavy_scope.SCOPE_ENV: "off"}
    proc = _lop(env, "--", "sh", "-c", f"echo $$ > {pid_file}; exec sleep 30")
    try:
        _wait_for(lambda: pid_file.exists() and pid_file.read_text().strip() != "")
        payload = int(pid_file.read_text())
        _wait_until_guardian_armed(payload)  # not inside the unarmed window
        os.kill(proc.pid, signal.SIGKILL)  # the lop process only, not its payload
        proc.wait(timeout=10)
        killed_at = time.monotonic()
        _wait_for(lambda: _dead(payload), timeout=heavy_scope.SIGNAL_GRACE_S + 5)
        assert time.monotonic() - killed_at < heavy_scope.SIGNAL_GRACE_S + 5
        _wait_for(_slot_free, timeout=10)
    finally:
        _reap(proc)
        if pid_file.exists() and pid_file.read_text().strip():
            with contextlib.suppress(OSError):
                os.kill(int(pid_file.read_text()), signal.SIGKILL)
    assert _events("stale-reclaim")


def test_leftovers_past_the_linger_grace_are_stopped_and_the_slot_released(
    env: dict[str, str], tmp_path: Path
) -> None:
    """The 2026-12-09 shape: the leader exits, a leftover keeps the slot.

    fd7fe2e51 held the slot until the leftover ended on its own (573.8 s on
    node2; 30 s here); now it is stopped LINGER_GRACE_S after the leader.
    """
    pid_file = tmp_path / "leftover.pid"
    proc = _lop(env, "--", "sh", "-c", f"sleep 30 & echo $! > {pid_file}; exit 0")
    try:
        _, err = proc.communicate(timeout=60)
    finally:
        _reap(proc)
        if pid_file.exists():
            with contextlib.suppress(OSError):
                os.kill(int(pid_file.read_text()), signal.SIGKILL)
    assert proc.returncode == 0, err
    (row,) = _events("release")
    bound = heavy_scope.LINGER_GRACE_S + heavy_scope.SIGNAL_GRACE_S + heavy_scope.KILL_WAIT_S
    assert row["held_s"] < bound, row
    assert row["leftovers"] == heavy_scope.LEFTOVERS_STOPPED and row["exit"] == 0
    assert row["linger_s"] >= heavy_scope.LINGER_GRACE_S
    assert "stopped leftovers:" in err
    assert _dead(int(pid_file.read_text()))
    assert _slot_free()


def test_a_cancelled_run_whose_leader_exits_0_is_recorded_as_cancelled(
    env: dict[str, str], tmp_path: Path
) -> None:
    # The leader traps SIGTERM and exits 0: on fd7fe2e51 the row read exit=0
    # and nothing else, indistinguishable from a run that simply passed.
    ready = tmp_path / "ready"
    proc = _lop(env, "--", "sh", "-c", f"trap 'exit 0' TERM; touch {ready}; sleep 30 & wait")
    try:
        _wait_for(ready.exists)
        os.kill(proc.pid, signal.SIGTERM)
        _, err = proc.communicate(timeout=60)
    finally:
        _reap(proc)
    (row,) = _events("release")
    assert row["exit"] == 0 and row["cancelled"] == "SIGTERM", (row, err)


# -- real systemd scope (this host; skipped where there is no user session) ---------------


@needs_scope
def test_real_scope_happy_path_records_its_evidence(env: dict[str, str]) -> None:
    env["MARK"] = "yes"  # the environment reaches the payload through the scope
    proc = _lop(
        env,
        "--",
        "sh",
        "-c",
        'test "$MARK" = yes && grep -q lop-heavy- /proc/self/cgroup && exit 7',
    )
    _, err = proc.communicate(timeout=60)
    assert proc.returncode == 7, err
    row = _events("release")[-1]
    assert row["exit"] == 7
    assert row["contained"] == "scope" and row["teardown_proven"] is True
    assert row["unit"].startswith("lop-heavy-0-") and row["result"] in ("collected", "exit-code")
    assert row["memory_max_mb"] > 0
    # Exactly one figure, named for what it is (see heavy_scope.SAMPLE_EVERY_S).
    # None fields are dropped from the row, so "no source" (the cgroup was gone
    # before the tracker could read it) is an absent key, and then neither figure.
    _assert_peak_evidence(row, nulls_dropped=True)
    assert "uncontained" not in err
    assert _slot_free()


@needs_scope
def test_real_scope_the_payload_argv_reaches_its_shell_literally(
    env: dict[str, str], tmp_path: Path
) -> None:
    """Gate 48581746478: systemd-run rewrote ``$$`` to ``$`` in a scope's argv.

    The flag is accepted since 254; it is on by default for --scope from 258;
    we pass =no whenever accepted. ``LOP_SENTINEL_X`` is set only in the
    payload's environment, and its value itself holds ``$$``: the payload's
    shell expands ``"$LOP_SENTINEL_X"`` once and prints the value verbatim,
    while an expansion by systemd-run would leave field 1 as ``$`` and let the
    shell expand the ``$$`` inside field 2 into a pid. Field 3 is an argv
    entry holding ``%n`` and ``%%`` (S-7): it must arrive byte-for-byte, so a
    254+ host also proves ``%`` stays literal. Any change fails here.
    """
    out = tmp_path / "f"
    sentinel = "sentinel-$$-x"
    percent = "pct-%n-%%-x"
    proc = _lop(
        {**env, "LOP_SENTINEL_X": sentinel},
        "--",
        "sh",
        "-c",
        f'printf "%s|%s|%s\\n" "$$" "$LOP_SENTINEL_X" "$1" > {out}',
        "sh",
        percent,
    )
    _, err = proc.communicate(timeout=60)
    assert proc.returncode == 0, err
    assert _events("release")[-1]["contained"] == "scope"
    pid, value, literal = out.read_text().rstrip("\n").split("|")
    assert pid.isdigit(), out.read_text()
    assert value == sentinel, out.read_text()
    assert literal == percent, out.read_text()
    assert "uncontained" not in err


@needs_scope
@pytest.mark.parametrize(
    "payload",
    [["sleep", "30"], ["sh", "-c", "sleep 30 >/dev/null 2>&1 & exit 0"]],
    ids=["leader-runs", "leader-exited-0"],
)
def test_real_scope_runtime_overrun_is_stopped_by_systemd(payload: list[str]) -> None:
    # The leader's own status would be 143, or 0 when only its leftover was
    # stopped: neither may reach the caller as the run's result.
    outcome, elapsed, err = _run(payload, limits=_limits(runtime_s=2))
    assert elapsed < 15
    assert outcome.returncode == heavy_scope.EXIT_RUNTIME_EXCEEDED == 80
    assert outcome.audit["result"] == "runtime-exceeded"
    assert outcome.audit["systemd_result"] == "timeout"
    assert outcome.audit["leader_exit"] in (0, 128 + signal.SIGTERM)
    assert outcome.audit["teardown_proven"] is True
    assert "runtime limit of 2s" in err and "--runtime-max" in err and "--timeout" in err


@needs_scope
def test_real_scope_that_ignores_sigterm_is_killed_before_the_slot_is_released(
    env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # TERM is ignored by the shell AND its sleep (an ignored disposition is
    # inherited), so systemd's RuntimeMaxSec stop cannot finish within the
    # shortened hold grace: the holder's own backstop kills the scope.
    monkeypatch.setattr(heavy_scope, "HOLD_GRACE_S", 1.0)
    lease = heavy_lease.try_acquire(heavy_lease.lease_dir(), 1, command="pytest")
    assert lease is not None
    fd = lease.fileno()
    assert fd is not None
    outcome, elapsed, _ = _run(
        ["sh", "-c", "trap '' TERM; sleep 30"],
        slot=lease.slot,
        pass_fds=(fd,),
        limits=_limits(runtime_s=1),
    )
    assert elapsed < 15
    # The scope is gone BEFORE the slot is given back (heavy_cli releases in
    # its `finally`, after heavy_scope.run returned).
    _, state = heavy_scope._run_quiet(
        ["systemctl", "--user", "show", outcome.audit["unit"], "-p", "ActiveState"]
    )
    assert "ActiveState=active" not in state
    assert not _slot_free()  # still ours until we release
    lease.release(exit_code=outcome.returncode, extra=outcome.audit)
    row = _events("release")[-1]
    assert row["overrun"] is True and row["killed"] == heavy_scope.KILLED_RUNTIME_MAX
    assert row["teardown_proven"] is True
    assert row["exit"] == heavy_scope.EXIT_BACKSTOP_KILLED
    assert row["result"] == "backstop-killed"
    assert _slot_free()


@needs_scope
def test_real_scope_memory_ceiling_ends_in_oom_kill() -> None:
    allocate = "b = bytearray(200 * 1024 * 1024)\nfor i in range(0, len(b), 4096): b[i] = 1\n"
    outcome, elapsed, _ = _run([sys.executable, "-c", allocate], limits=_limits(memory_mb=64))
    assert elapsed < 30
    assert outcome.returncode == 128 + signal.SIGKILL
    assert outcome.audit["result"] == "oom-kill"
    assert outcome.audit["teardown_proven"] is True
    # A true peak (kernel or systemd's MemoryPeak) is the ceiling it was killed
    # at, so it must exceed half of it; a sampled figure is only a lower bound
    # (hosted CI once recorded 3.2 MiB), labelled as such and held to no floor.
    source = _assert_peak_evidence(
        outcome.audit, nulls_dropped=False, peak_floor=32 * _MIB, ceiling=64 * _MIB
    )
    if source == heavy_scope.PEAK_KERNEL:
        # memory.events was read with the final peak, after the kill.
        assert outcome.audit["oom_kills"] >= 1


#: Touches ~420 MiB in 20 MiB steps and logs each completed step, so the kill
#: point is visible; then holds the peak long enough for a sampled guard to see it.
_STEP_ALLOCATOR = (
    "import sys, time\n"
    "log = open(sys.argv[1], 'a', buffering=1)\n"
    "held = []\n"
    "for step in range(1, 22):\n"
    "    b = bytearray(20 * 1024 * 1024)\n"
    "    for i in range(0, len(b), 4096): b[i] = 1\n"
    "    held.append(b)\n"
    "    log.write(f'{step * 20}\\n')\n"
    "    time.sleep(0.1)\n"
    "time.sleep(15)\n"
    "log.write('done\\n')\n"
)


def _bare_lop_on_path(env: dict[str, str], tmp_path: Path) -> dict[str, str]:
    """A scratch ``lop`` first on PATH that execs THIS tree's CLI.

    The real entry an operator types (``lop services heavy run``), resolved from
    PATH, but running the code under test (``PYTHONPATH`` is the tree), through
    ``heavy_outer_scope`` so a suite already inside a ``lop-heavy-*`` scope does
    not make the child decline to nest one.
    """
    bindir = tmp_path / "bin"
    bindir.mkdir()
    wrapper = bindir / "lop"
    wrapper.write_text(
        "#!/bin/sh\nexec " + shlex.join(heavy_outer_scope.lop_argv()[:-1]) + ' -- "$@"\n'
    )
    wrapper.chmod(0o755)
    return {**env, "PATH": f"{bindir}{os.pathsep}{env.get('PATH', '')}"}


def _steps(log: Path) -> tuple[int, bool]:
    lines = log.read_text().split() if log.exists() else []
    return max((int(x) for x in lines if x.isdigit()), default=0), "done" in lines


@needs_scope
@pytest.mark.parametrize("mention", [False, True], ids=["bare", "run_bounded-as-$0"])
def test_real_bare_heavy_run_env_budget_is_the_kernel_limit(
    mention: bool, env: dict[str, str], tmp_path: Path
) -> None:
    """#5026 follow-up, real path: a bare ``lop services heavy run`` with only a
    300 MiB env budget is OOM-killed by the kernel AT 300 MiB. On 0.118.44 its
    scope was 812 MiB and the 420 MiB allocation completed.

    #5059 review M1/S-1: the same with ``run_bounded.py`` only NAMED in argv
    (a shell's ``$0``, no guard running). On a2eb1a57c that mention got the
    guard's 812 MiB headroom, the 420 MiB allocation finished, and the row
    said ``run_bounded+inherited``."""
    from local_operator.memory_guard import RESOLVED_MEMORY_MB_ENV

    env = _bare_lop_on_path(env, tmp_path)
    env[RESOLVED_MEMORY_MB_ENV] = "300"
    log = tmp_path / "steps"
    payload = [sys.executable, "-c", _STEP_ALLOCATOR, str(log)]
    if mention:
        payload = ["sh", "-c", 'exec "$@"', "run_bounded.py", *payload]
    proc = subprocess.Popen(
        ["lop", "services", "heavy", "run", "--", *payload],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        _, err = proc.communicate(timeout=90)
    finally:
        _reap(proc)
    reached, done = _steps(log)
    assert proc.returncode == 128 + signal.SIGKILL, err
    # Killed before its touched memory passed the budget (the interpreter's own
    # few MiB count too, so the last whole step logged is below 300).
    assert not done and 200 <= reached < 300, (reached, err)
    row = _events("release")[-1]
    assert row["contained"] == "scope" and row["result"] == "oom-kill", row
    assert (row["memory_max_mb"], row["memory_budget_mb"], row["memory_source"]) == (
        300,
        300,
        "inherited",
    )
    # The kill itself is proven above (rc, the step log, result "oom-kill" from
    # systemd). The counter is read from memory.events only while the scope's
    # cgroup still exists; on a fast hosted runner systemd collected it first,
    # so the row dropped the unknown count (gate run 48516722149). Same rule as
    # the guard-route test above: hold the count only when it was read.
    assert row.get("oom_kills") in (None, 1), row
    if row.get("peak_source") == heavy_scope.PEAK_KERNEL:
        assert row["oom_kills"] == 1, row
    if row.get("peak_source") == heavy_scope.PEAK_KERNEL:
        assert row["memory_peak_bytes"] <= 300 * _MIB


@needs_scope
def test_real_heavy_run_through_run_bounded_keeps_the_headroom(
    env: dict[str, str], tmp_path: Path
) -> None:
    """The same 300 MiB budget owned by run_bounded's guard keeps the shared
    ceiling (812 MiB on any host with >= 1624 MiB of RAM): the payload passes
    300 MiB, and run_bounded's sampled guard, not the kernel, stops it."""
    from local_operator.memory_guard import RESOLVED_MEMORY_MB_ENV

    env = _bare_lop_on_path(env, tmp_path)
    env[RESOLVED_MEMORY_MB_ENV] = "300"
    log = tmp_path / "steps"
    runner = [sys.executable, str(ROOT / "scripts" / "run_bounded.py"), "--memory-mb", "300"]
    proc = subprocess.Popen(
        ["lop", "services", "heavy", "run", "--", *runner, "--timeout", "120", "--"]
        + [sys.executable, "-c", _STEP_ALLOCATOR, str(log)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=90)
    finally:
        _reap(proc)
    reached, done = _steps(log)
    assert proc.returncode == 128 + signal.SIGKILL, out + err
    assert "cause=memory-policy" in out + err
    assert not done and 300 <= reached < 420, (reached, out + err)
    row = _events("release")[-1]
    assert row["contained"] == "scope" and row["result"] != "oom-kill", row
    assert row["memory_max_mb"] == heavy_scope.scope_ceiling(300).limit_mb
    assert row["memory_budget_mb"] == 300
    assert row["memory_source"] == "run_bounded+inherited"
    assert not row.get("oom_kills")


@needs_scope
def test_real_scope_sigterm_to_heavy_run_tears_down_even_a_setsid_escape(
    env: dict[str, str], tmp_path: Path
) -> None:
    pid_file = tmp_path / "escaped.pid"
    proc = _lop(
        env, "--", "sh", "-c", f"setsid sleep 60 >/dev/null 2>&1 & echo $! > {pid_file}; sleep 60"
    )
    try:
        _wait_for(lambda: pid_file.exists() and pid_file.read_text().strip() != "")
        escaped = int(pid_file.read_text())
        started = time.monotonic()
        os.kill(proc.pid, signal.SIGTERM)
        _, err = proc.communicate(timeout=60)
        elapsed = time.monotonic() - started
    finally:
        _reap(proc)
    assert proc.returncode == 128 + signal.SIGTERM, err
    assert elapsed < heavy_scope.SIGNAL_GRACE_S + 5
    # The setsid'd sleep left the process group but not the scope's cgroup.
    # (Dead, possibly a zombie until a subreaper above us, e.g. run_bounded,
    # collects it.)
    assert _dead(escaped)
    row = _events("release")[-1]
    assert row["teardown_proven"] is True and row["contained"] == "scope"
    assert _slot_free()


# -- round-1 remediation: one signal path, cancelled starts, quiet darwin, env=off ----------

#: Counts every SIGINT it receives; writes the count once a second delivery
#: had a full second to land.
_COUNT_SIGINT = """
import signal, sys, time
seen = []
signal.signal(signal.SIGINT, lambda s, f: seen.append(s))
open(sys.argv[1], "w").write("ready")
deadline = time.time() + 30
while not seen and time.time() < deadline:
    time.sleep(0.01)
time.sleep(1.5)
open(sys.argv[2], "w").write(str(len(seen)))
"""


@pytest.mark.parametrize(
    "how",
    [pytest.param("scope", marks=needs_scope), "off"],
)
def test_one_sigint_reaches_the_payload_exactly_once(
    env: dict[str, str], tmp_path: Path, how: str
) -> None:
    # F1: heavy_cli's handler signalled the leader's group AND the hold loop
    # signalled the whole scope, so one Ctrl-C arrived twice (main: once).
    ready, count = tmp_path / "ready", tmp_path / "count"
    run_env = {**env, heavy_scope.SCOPE_ENV: "off"} if how == "off" else env
    proc = _lop(run_env, "--", sys.executable, "-c", _COUNT_SIGINT, str(ready), str(count))
    try:
        _wait_for(ready.exists)
        os.kill(proc.pid, signal.SIGINT)
        _, err = proc.communicate(timeout=60)
    finally:
        _reap(proc)
    assert count.read_text() == "1", err
    row = _events("release")[-1]
    assert row["contained"] == ("scope" if how == "scope" else "uncontained")
    assert _slot_free()


def test_a_signal_during_a_failed_scope_start_never_spawns_the_payload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # F2a (injected start failure): SIGTERM lands while systemd-run starts and
    # the scope never starts. It used to fall back and run the cancelled
    # payload uncontained.
    _system_launcher(tmp_path, monkeypatch, "sleep 0.2; exit 1")
    marker = tmp_path / "ran"
    received: list[int] = []
    outcome, _, err = _run(
        ["touch", str(marker)],
        slot=0,
        received=received,
        on_spawn=lambda proc: received.append(signal.SIGTERM),
        scope_probe=_FAKE_AVAILABLE,
        limits=_limits(),
    )
    assert outcome.returncode == 128 + signal.SIGTERM and not outcome.ran
    assert not marker.exists()
    assert outcome.audit["contained"] == "not-started"
    assert outcome.audit["result"] == "cancelled"
    assert "uncontained" not in err


def test_a_signal_before_anything_spawned_returns_at_once() -> None:
    spawned: list[object] = []
    outcome, _, _ = _run(
        ["true"], received=[signal.SIGINT], on_spawn=spawned.append, scope_probe=NO_SCOPE
    )
    assert outcome.returncode == 128 + signal.SIGINT and not outcome.ran
    assert spawned == []


@needs_scope
def test_real_scope_a_signal_during_start_is_delivered_inside_the_scope(
    tmp_path: Path,
) -> None:
    # F2a on the real path: the signal lands right after systemd-run is
    # spawned. Nothing kills systemd-run mid-start any more, so the scope
    # starts, the hold loop forwards the signal into it, and nothing ever runs
    # uncontained.
    received: list[int] = []
    outcome, elapsed, err = _run(
        ["sleep", "30"],
        slot=0,
        received=received,
        on_spawn=lambda proc: received.append(signal.SIGTERM),
        limits=_limits(),
    )
    assert elapsed < 10
    assert outcome.returncode == 128 + signal.SIGTERM
    assert outcome.audit["contained"] == "scope" and outcome.audit["teardown_proven"] is True
    assert "uncontained" not in err


@needs_scope
def test_real_scope_a_failed_start_leaves_no_failed_unit_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # F2b: the scope starts but its process dies (here: OOM inside the scope,
    # before the trampoline could report) -> the unit ends FAILED and stayed
    # loaded. The start-failed path now clears it.
    units: list[str] = []
    real_argv = heavy_scope.scope_argv

    def oom_before_report(
        unit: str, limits: heavy_scope.Limits, fd: int, argv: Any, **kw: Any
    ) -> list[str]:
        units.append(unit)
        full = real_argv(unit, limits, fd, argv, **kw)
        return full[: full.index("--") + 1] + [
            "python3",
            "-c",
            "b = bytearray(64 * 1024 * 1024)",
        ]

    monkeypatch.setattr(heavy_scope, "scope_argv", oom_before_report)
    outcome, _, err = _run(
        ["true"],
        scope_probe=_SCOPE,
        limits=_limits(memory_mb=8),
        require=True,
    )
    assert outcome.returncode == heavy_scope.EXIT_NO_SCOPE and "scope-start-failed" in err
    (unit,) = units
    _, state = heavy_scope._run_quiet(["systemctl", "--user", "show", unit, "-p", "LoadState"])
    assert state.strip() == "LoadState=not-found"


def test_darwin_prints_nothing_new_and_records_why(
    env: dict[str, str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Disposition 1: uncontained is macOS's normal state, so stderr stays as
    # before; the audit row and `heavy status` carry the reason instead.
    monkeypatch.setattr(heavy_scope, "probe", lambda refresh=False: DARWIN)
    out = io.StringIO()
    rc = heavy_cli.run_command(["sh", "-c", "exit 3"], 5, out=out)
    assert rc == 3
    assert out.getvalue() == ""
    row = _events("release")[-1]
    assert row["contained"] == "uncontained"
    assert row["uncontained_reason"] == "platform-darwin"
    status = io.StringIO()
    heavy_cli.status_command(out=status)
    assert "uncontained_reason=platform-darwin" in status.getvalue()


def test_darwin_leftover_stop_is_silent_but_honest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(heavy_scope, "LINGER_GRACE_S", 0.3)
    outcome, _, err = _run(
        ["sh", "-c", "sleep 30 >/dev/null 2>&1 & exit 0"],
        slot=0,
        scope_probe=DARWIN,
        limits=_limits(runtime_s=0),
    )
    assert err == ""
    assert outcome.returncode == 0
    assert outcome.audit["leftovers"] == heavy_scope.LEFTOVERS_STOPPED


def test_darwin_require_scope_still_refuses_with_the_reason(
    env: dict[str, str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(heavy_scope, "probe", lambda refresh=False: DARWIN)
    out = io.StringIO()
    marker = tmp_path / "ran"
    rc = heavy_cli.run_command(["touch", str(marker)], 5, out=out, require_scope=True)
    assert rc == heavy_scope.EXIT_NO_SCOPE
    assert "platform-darwin" in out.getvalue() and not marker.exists()


def test_linux_without_a_user_session_still_discloses() -> None:
    _, _, err = _run(["true"], slot=0, scope_probe=heavy_scope.Probe(False, "user-session-offline"))
    assert "uncontained: user-session-offline" in err


def test_env_off_is_disclosed_on_every_run_even_without_a_slot() -> None:
    # Disposition 3: with no slot (queue off, or nested under a lease) the
    # other reasons stay quiet; `off` never does.
    outcome, _, err = _run(["true"], slot=None, env={**os.environ, heavy_scope.SCOPE_ENV: "off"})
    assert "uncontained: off-by-env" in err
    assert outcome.audit["uncontained_reason"] == "off-by-env"


def test_env_off_with_require_scope_still_refuses(
    env: dict[str, str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(heavy_scope.SCOPE_ENV, "off")
    out = io.StringIO()
    marker = tmp_path / "ran"
    rc = heavy_cli.run_command(["touch", str(marker)], 5, out=out, require_scope=True)
    assert rc == heavy_scope.EXIT_NO_SCOPE
    assert "off-by-env" in out.getvalue() and not marker.exists()
    assert _events("take") == []


@pytest.mark.parametrize("value", ["0", "-5", "1.5", "604801", "abc"])
def test_cli_rejects_a_bad_runtime_max_before_queueing(
    env: dict[str, str], tmp_path: Path, value: str
) -> None:
    marker = tmp_path / "ran"
    proc = _lop(env, "--runtime-max", value, "--", "touch", str(marker))
    _, err = proc.communicate(timeout=60)
    assert proc.returncode == 2, err
    assert "is not a whole number of seconds from 1 to 604800" in err
    assert not marker.exists()
    assert _events("take") == []


@needs_scope
def test_real_cli_runtime_max_stops_the_run_with_its_own_code(env: dict[str, str]) -> None:
    # End to end: --runtime-max 2 reaches RuntimeMaxSec, systemd stops the
    # leftover the leader left behind, and the run exits 80 (not the leader's
    # 0) with the limit and the way to raise it on stderr and the audit row.
    proc = _lop(env, "--runtime-max", "2", "--", "sh", "-c", "sleep 30 >/dev/null 2>&1 & exit 0")
    started = time.monotonic()
    _, err = proc.communicate(timeout=60)
    assert time.monotonic() - started < 15
    assert proc.returncode == heavy_scope.EXIT_RUNTIME_EXCEEDED, err
    assert "stopped: the run exceeded its runtime limit of 2s" in err
    row = _events("release")[-1]
    assert row["result"] == "runtime-exceeded" and row["exit"] == 80
    assert row["runtime_max_s"] == 2 and row["leader_exit"] == 0
    assert row["teardown_proven"] is True
    assert _slot_free()


# -- the bash tool's watch (heavy_scope.BashScopeWatch) ------------------------------
#
# The bash tool's watch (BashScopeWatch, PR #5026): the result needs only the
# oom flag, read with NO systemctl call when the scope emptied without a kill
# (M1); a kill or a vanished cgroup is settled and the unit unloaded (m1, d);
# leftovers are never waited for; a lifted ceiling or a shell that left is
# recorded (S-2).

_UNIT = "lop-heavy-0-1-3.scope"


def _watch_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    files: dict[str, str] | None,
    shows: list[str],
) -> tuple[Path, list[list[str]]]:
    """A fake cgroup root (``files`` or no cgroup dir at all) and a scripted systemctl."""
    monkeypatch.setattr(heavy_scope, "_CGROUP_ROOT", tmp_path)
    cgroup = tmp_path / "app.slice" / _UNIT
    if files is not None:
        cgroup.mkdir(parents=True)
        for name, text in files.items():
            (cgroup / name).write_text(text)
    calls: list[list[str]] = []

    def run_quiet(argv: Any, timeout: float = 0) -> tuple[int, str]:
        calls.append(list(argv))
        if "show" in argv:
            return 0, shows[min(len([c for c in calls if "show" in c]), len(shows)) - 1]
        return 0, ""

    monkeypatch.setattr(heavy_scope, "_run_quiet", run_quiet)
    return cgroup, calls


def _open_watch(limit_mb: int | None = 64, pid: int | None = None) -> Any:
    return heavy_scope.watch_bash_scope(
        _UNIT, f"/app.slice/{_UNIT}", pid=pid, limit_mb=limit_mb, runtime_max_s=3600
    )


def test_watch_does_not_wait_on_leftovers_then_unloads_their_failed_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {"cgroup.events": "populated 1\n", "memory.events": "oom_kill 0\n"}
    cgroup, calls = _watch_fixture(
        tmp_path, monkeypatch, files, ["LoadState=loaded\nActiveState=failed\nResult=oom-kill\n"]
    )
    watch = _open_watch()
    started = time.monotonic()
    found = watch.quick()
    assert time.monotonic() - started < 1.0  # never RESULT_SETTLE_S
    assert found.scope_result == heavy_scope.SCOPE_POPULATED and found.populated
    assert calls == []
    # m1: the leftover is later OOM-killed; the watch settles and unloads it.
    (cgroup / "memory.events").write_text("oom_kill 1\n")
    (cgroup / "cgroup.events").write_text("populated 0\n")
    final = watch.final(10.0)
    assert final is not None and final.scope_result == "oom-kill"
    assert ["systemctl", "--user", "reset-failed", _UNIT] in calls


def test_watch_reports_a_kill_in_a_populated_scope_without_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {"cgroup.events": "populated 1\n", "memory.events": "oom_kill 2\n"}
    _, calls = _watch_fixture(tmp_path, monkeypatch, files, ["ActiveState=active\n"])
    found = _open_watch().quick()
    assert found.oom_killed and found.oom_kills == 2
    assert calls == []


def test_watch_emptied_scope_without_a_kill_needs_no_systemctl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M1: cgroup present + populated 0 + oom_kill 0 is ``collected``, no settle sleep."""
    files = {
        "cgroup.events": "populated 0\n",
        "memory.events": "oom_kill 0\n",
        "memory.peak": "1234567\n",
        "memory.max": f"{64 * 1024 * 1024}\n",
    }
    _, calls = _watch_fixture(tmp_path, monkeypatch, files, ["ActiveState=active\n"])
    started = time.monotonic()
    found = _open_watch().quick()
    assert time.monotonic() - started < heavy_scope.POLL_S  # no 100 ms settle poll
    assert found.scope_result == "collected" and not found.ceiling_lifted
    assert (found.memory_peak_bytes, found.peak_source) == (1234567, heavy_scope.PEAK_KERNEL)
    assert calls == []


def test_watch_settles_and_unloads_an_oom_killed_scope_with_its_peak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {
        "cgroup.events": "populated 0\n",
        "memory.events": "oom_kill 1\n",
        "memory.peak": "67108864\n",
    }
    shows = [
        "LoadState=loaded\nActiveState=deactivating\nResult=oom-kill\n",
        "LoadState=loaded\nActiveState=failed\nResult=oom-kill\n",
    ]
    _, calls = _watch_fixture(tmp_path, monkeypatch, files, shows)
    watch = _open_watch()
    found = watch.quick()
    assert found.oom_killed and found.oom_kills == 1
    # m2: the tracker was open from the start report, so the peak is the kernel's.
    assert (found.memory_peak_bytes, found.peak_source) == (67108864, heavy_scope.PEAK_KERNEL)
    final = watch.final(10.0)
    assert final is not None and final.scope_result == "oom-kill"
    assert ["systemctl", "--user", "reset-failed", _UNIT] in calls


def test_watch_settles_a_scope_whose_cgroup_was_already_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, calls = _watch_fixture(
        tmp_path, monkeypatch, None, ["LoadState=loaded\nActiveState=failed\nResult=timeout\n"]
    )
    found = _open_watch().quick()
    assert found.scope_result == heavy_scope.SCOPE_RUNTIME_MAX
    assert ["systemctl", "--user", "reset-failed", _UNIT] in calls


def test_watch_records_a_lifted_ceiling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """S-2: ``set-property MemoryMax=infinity`` shows up as memory.max ``max`` at the end."""
    files = {
        "cgroup.events": "populated 0\n",
        "memory.events": "oom_kill 0\n",
        "memory.max": "max\n",
    }
    _watch_fixture(tmp_path, monkeypatch, files, ["ActiveState=active\n"])
    found = _open_watch(limit_mb=64).quick()
    assert found.memory_max_at_exit == "max" and found.ceiling_lifted
    assert found.escaped == heavy_scope.CEILING_LIFTED


def test_watch_records_a_shell_that_left_its_cgroup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-2: a live shell seen in another cgroup (a ``cgroup.procs`` write) is recorded."""
    files = {"cgroup.events": "populated 0\n", "memory.events": "oom_kill 0\n"}
    _watch_fixture(tmp_path, monkeypatch, files, ["ActiveState=active\n"])
    if not Path(f"/proc/{os.getpid()}/cgroup").exists():
        pytest.skip("needs /proc")
    # This test process is alive and NOT in the fake scope's cgroup.
    watch = heavy_scope.BashScopeWatch(
        _UNIT, f"/app.slice/{_UNIT}", pid=os.getpid(), limit_mb=64, start=False
    )
    watch._run()
    found = watch.quick()
    assert found.left_scope and found.escaped == heavy_scope.LEFT_SCOPE


def test_watch_takes_final_figures_the_wake_already_read_without_systemctl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """mA: figures ``sample()`` read on the epoll wake ARE the end; systemd's rmdir after
    them is not a "gone" cgroup to settle with ``systemctl show`` while the result waits."""
    import shutil

    files = {
        "cgroup.events": "populated 0\n",
        "memory.events": "oom_kill 0\n",
        "memory.peak": "4242\n",
        "memory.max": f"{64 * 1024 * 1024}\n",
    }
    cgroup, calls = _watch_fixture(tmp_path, monkeypatch, files, ["LoadState=not-found\n"])
    watch = heavy_scope.BashScopeWatch(
        _UNIT, f"/app.slice/{_UNIT}", pid=None, limit_mb=64, start=False
    )
    watch.tracker.sample()  # what the epoll wake does
    assert watch.tracker.final_peak == 4242
    shutil.rmtree(cgroup)  # systemd removes the emptied cgroup
    watch._run()
    found = watch.quick()
    assert found.scope_result == "collected" and found.oom_kills == 0
    assert (found.memory_peak_bytes, found.peak_source) == (4242, heavy_scope.PEAK_KERNEL)
    assert calls == []


def test_watch_checks_the_shell_before_taking_a_vanished_cgroup_as_the_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-2a (ii): the scope is already gone, the shell is alive elsewhere: left, not contained."""
    if not Path(f"/proc/{os.getpid()}/cgroup").exists():
        pytest.skip("needs /proc")
    _watch_fixture(tmp_path, monkeypatch, None, ["LoadState=not-found\n"])
    watch = heavy_scope.BashScopeWatch(
        _UNIT, f"/app.slice/{_UNIT}", pid=os.getpid(), limit_mb=64, start=False
    )
    watch._run()
    found = watch.quick()
    assert found.left_scope and found.escaped == heavy_scope.LEFT_SCOPE


def _own_cgroup_rel() -> str:
    lines = Path(f"/proc/{os.getpid()}/cgroup").read_text().splitlines()
    return next(line[3:] for line in lines if line.startswith("0::"))


def test_watch_records_a_live_shell_whose_scope_emptied_as_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-2a: empty while the shell runs means it is elsewhere, whatever its path reads."""
    if not Path(f"/proc/{os.getpid()}/cgroup").exists():
        pytest.skip("needs /proc")
    monkeypatch.setattr(heavy_scope, "_CGROUP_ROOT", tmp_path)
    # The fake scope IS this process's own cgroup path, so the path check alone
    # cannot flag it: only the "alive while empty" rule can.
    cgroup = tmp_path / _own_cgroup_rel().lstrip("/")
    cgroup.mkdir(parents=True)
    (cgroup / "cgroup.events").write_text("populated 0\n")
    (cgroup / "memory.events").write_text("oom_kill 0\n")
    watch = heavy_scope.BashScopeWatch("x.scope", cgroup, pid=os.getpid(), limit_mb=64, start=False)
    watch._run()
    assert watch.quick().escaped == heavy_scope.LEFT_SCOPE


def test_watch_never_calls_an_exited_shell_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The negative of the rule above: a zombie (exited, unreaped) shell is not 'alive'."""
    if not Path(f"/proc/{os.getpid()}/cgroup").exists():
        pytest.skip("needs /proc")
    _watch_fixture(
        tmp_path,
        monkeypatch,
        {"cgroup.events": "populated 0\n", "memory.events": "oom_kill 0\n"},
        ["LoadState=not-found\n"],
    )
    child = subprocess.Popen(["true"])
    try:
        stat = Path(f"/proc/{child.pid}/stat")
        deadline = time.monotonic() + 5
        while stat.read_text().rpartition(")")[2].split()[0] != "Z":
            assert time.monotonic() < deadline
            time.sleep(0.01)
        watch = heavy_scope.BashScopeWatch(
            _UNIT, f"/app.slice/{_UNIT}", pid=child.pid, limit_mb=64, start=False
        )
        watch._run()
        found = watch.quick()
    finally:
        child.wait()
    assert not found.left_scope and found.escaped is None


def test_watch_keeps_a_lift_that_was_restored_before_the_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-2a (i): ``ceiling_lifted`` is sticky; a restore does not make the call contained."""
    limit = str(64 * 1024 * 1024)
    files = {
        "cgroup.events": "populated 1\n",
        "memory.events": "oom_kill 0\n",
        "memory.max": "max\n",
    }
    cgroup, _ = _watch_fixture(tmp_path, monkeypatch, files, ["LoadState=not-found\n"])
    watch = heavy_scope.BashScopeWatch(
        _UNIT, f"/app.slice/{_UNIT}", pid=None, limit_mb=64, start=False
    )
    assert watch._look() == "populated"
    (cgroup / "memory.max").write_text(limit + "\n")  # restored
    (cgroup / "cgroup.events").write_text("populated 0\n")
    watch._run()
    found = watch.quick()
    assert found.memory_max_at_exit == limit
    assert found.ceiling_lifted and found.escaped == heavy_scope.CEILING_LIFTED


def test_watch_reads_memory_max_once_its_change_watch_is_armed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lift before the watch opened sent its event to nobody: the open re-reads."""
    files = {
        "cgroup.events": "populated 1\n",
        "memory.events": "oom_kill 0\n",
        "memory.max": "max\n",
    }
    cgroup, _ = _watch_fixture(tmp_path, monkeypatch, files, ["LoadState=not-found\n"])
    watch = heavy_scope.BashScopeWatch(
        _UNIT, f"/app.slice/{_UNIT}", pid=None, limit_mb=64, start=False
    )
    (cgroup / "memory.max").write_text(str(64 * 1024 * 1024) + "\n")
    try:
        assert watch.ceiling_lifted
    finally:
        watch._close()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="inotify is Linux-only")
def test_watch_calls_a_changed_but_unreadable_ceiling_lifted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write the inotify watch saw, then no file to read: never proven, never contained."""
    limit = str(64 * 1024 * 1024)
    files = {"cgroup.events": "populated 1\n", "memory.events": "oom_kill 0\n", "memory.max": limit}
    cgroup, _ = _watch_fixture(tmp_path, monkeypatch, files, ["LoadState=not-found\n"])
    watch = heavy_scope.BashScopeWatch(
        _UNIT, f"/app.slice/{_UNIT}", pid=None, limit_mb=64, start=False
    )
    try:
        assert watch._inotify is not None and not watch.ceiling_lifted
        (cgroup / "memory.max").write_text(limit)  # a write, same value
        assert watch._look() == "populated" and not watch.ceiling_lifted  # readable: equal
        (cgroup / "memory.max").write_text("max")
        # kernfs answers ENODEV once the cgroup is removed; a directory fd's
        # EISDIR is the same failure for pread.
        assert watch._max_fd is not None
        os.close(watch._max_fd)
        watch._max_fd = os.open(tmp_path, os.O_RDONLY)
        watch._look()
        assert watch.ceiling_lifted
    finally:
        watch._close()


def test_restore_prefix_unsets_added_and_restores_rewritten_variables() -> None:
    command_env = {"PATH": "/bin", "INVOCATION_ID": "orig", "XDG_RUNTIME_DIR": "/run/user/1"}
    assert heavy_scope.restore_env_prefix(command_env, "/usr/bin/env") == [
        "/usr/bin/env",
        "-u",
        "DBUS_SESSION_BUS_ADDRESS",
        "-u",
        "LC_CTYPE",
        "INVOCATION_ID=orig",
    ]
    launcher = heavy_scope.launcher_environment(
        command_env, {"XDG_RUNTIME_DIR": "/run/user/9", "DBUS_SESSION_BUS_ADDRESS": "unix:x"}
    )
    # The command's own bus value wins; only a missing one is added.
    assert launcher["XDG_RUNTIME_DIR"] == "/run/user/1"
    assert launcher["DBUS_SESSION_BUS_ADDRESS"] == "unix:x"


# -- PR #5071 review round 1 -------------------------------------------------------------


class _Lines:
    """A guardian stand-in that records the protocol lines it is sent."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def arm_unit(self, unit: str) -> None:
        self.lines.append("u" + unit)

    def arm_group(self, pgid: int) -> None:
        self.lines.append(f"g{pgid}")

    def disarm_group(self, pgid: int) -> None:
        self.lines.append(f"d{pgid}")


def test_the_group_path_disarms_the_guardian_once_the_group_is_empty() -> None:
    """S-2: the ``g<pgid>`` entry was never disarmed, so a guardian told of a
    long-gone group could ``killpg`` whoever was later given that number."""
    guardian = _Lines()
    outcome = heavy_scope._run_group(
        ["true"],
        env=dict(os.environ),
        stdin=subprocess.DEVNULL,
        pass_fds=(),
        received=[],
        on_spawn=lambda proc: None,
        out=io.StringIO(),
        limits=_limits(),
        clock=time.monotonic,
        sleep=time.sleep,
        guardian=guardian,  # type: ignore[arg-type]
    )
    assert outcome.returncode == 0
    armed, disarmed = guardian.lines
    assert armed.startswith("g") and disarmed == "d" + armed[1:]


@needs_scope
def test_a_scope_that_started_where_asked_never_arms_its_group(env: dict[str, str]) -> None:
    """S-2: ``g`` was armed for every scope, before the mismatch check."""
    guardian = _Lines()
    outcome = heavy_scope._run_scoped(
        ["true"],
        slot=None,
        env=env,
        stdin=subprocess.DEVNULL,
        pass_fds=(),
        received=[],
        on_spawn=lambda proc: None,
        out=io.StringIO(),
        limits=_limits(),
        systemd_version=_SCOPE.systemd_version,
        clock=time.monotonic,
        sleep=time.sleep,
        guardian=guardian,  # type: ignore[arg-type]
    )
    assert isinstance(outcome, heavy_scope.Outcome) and outcome.audit["contained"] == "scope"
    assert [line[0] for line in guardian.lines] == ["u"], guardian.lines


def _orphan(guardian: heavy_scope._Guardian) -> None:
    """What a SIGKILLed ``heavy run`` does to its guardian: EOF, no ``x``."""
    fd, guardian._fd = guardian._fd, None
    assert fd is not None and guardian.proc is not None
    os.close(fd)
    guardian.proc.wait(timeout=30)


@pytest.fixture
def held_lock(tmp_path: Path):  # type: ignore[no-untyped-def]
    directory = tmp_path / "hj"
    lease = heavy_lease.try_acquire(directory, 1, command="make test")
    assert lease is not None
    fd = lease.fileno()
    assert fd is not None
    yield fd, directory / "slot-0.lock"
    lease.release()


def _gone(pid: int) -> bool:
    """Exited (or a zombie): portable, unlike :func:`_dead`'s /proc read."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return _dead(pid) if Path("/proc/self").is_dir() else False


def _pid_from(path: Path) -> int:
    _wait_for(lambda: path.exists() and path.read_text().strip() != "")
    return int(path.read_text())


def _kill_quietly(*pids: int) -> None:
    for pid in pids:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)


def test_the_guardian_never_signals_a_stranger_group(monkeypatch: pytest.MonkeyPatch) -> None:
    """S-2: a bare ``killpg`` on a number armed long ago could hit whoever got
    that pgid later. A live group whose leader is not the process armed (its
    start time differs) is a stranger, and survives the guardian."""
    monkeypatch.setattr(heavy_scope, "SIGNAL_GRACE_S", 0.5)
    stranger = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        assert heavy_scope._start_time(stranger.pid) not in ("", "1")
        guardian = heavy_scope._Guardian()
        guardian.arm_group(stranger.pid, start="1")
        _orphan(guardian)
        time.sleep(0.2)
        assert stranger.poll() is None, "the guardian killed an unrelated process group"
    finally:
        _reap(stranger)


def test_the_guardian_stops_its_group_with_no_lock_unless_disarmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W2-1 (c): with the queue off no lock is passed down, and 8c0a84950's
    lock veto left a plain ``sleep 60`` running after ``heavy run`` died. The
    group is the run's by continuity, lock or not; ``d<pgid>`` still spares."""
    monkeypatch.setattr(heavy_scope, "SIGNAL_GRACE_S", 0.5)
    payload = subprocess.Popen(["sleep", "60"], start_new_session=True)
    spared = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        guardian = heavy_scope._Guardian()
        guardian.arm_group(payload.pid)
        _orphan(guardian)
        payload.wait(timeout=10)
        disarmed = heavy_scope._Guardian()
        disarmed.arm_group(spared.pid)
        disarmed.disarm_group(spared.pid)
        _orphan(disarmed)
        time.sleep(0.2)
        assert spared.poll() is None, "a disarmed group was signalled"
    finally:
        _reap(payload)
        _reap(spared)


def test_the_guardian_reads_its_pipe_from_a_descriptor_above_fd_setsize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The guardian keeps ``heavy run``'s pipe descriptor number (``pass_fds``),
    and a long-lived parent can hand it one >= 1024. On 9f0f68b3b the guardian
    waited with ``select.select``, which raises ValueError there: it died on its
    first wait, unarmed, and the orphaned payload ran on. Drive the real
    :class:`heavy_scope._Guardian` with its read end moved above FD_SETSIZE; it
    must still apply arming lines (a disarmed group is spared) and act on EOF
    (the armed group is stopped)."""
    import fcntl
    import resource

    monkeypatch.setattr(heavy_scope, "SIGNAL_GRACE_S", 0.5)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft <= 2048:
        if hard != resource.RLIM_INFINITY and hard <= 2048:
            pytest.skip(f"RLIMIT_NOFILE hard limit {hard} leaves no descriptor above 1024")
        # Unprivileged, inherited by the guardian at spawn, restored below.
        resource.setrlimit(resource.RLIMIT_NOFILE, (2048, hard))
    real_pipe = os.pipe
    high_fds: list[int] = []

    def high_pipe() -> tuple[int, int]:
        # Only _Guardian's own pipe (the first call); Popen's internal error
        # pipe and anything later get the real one.
        read_fd, write_fd = real_pipe()
        if high_fds:
            return read_fd, write_fd
        # F_DUPFD: the lowest FREE descriptor >= 1100 (dup2 could close one in use).
        high = fcntl.fcntl(read_fd, fcntl.F_DUPFD_CLOEXEC, 1100)
        os.close(read_fd)
        high_fds.append(high)
        return high, write_fd

    payload = subprocess.Popen(["sleep", "60"], start_new_session=True)
    spared = subprocess.Popen(["sleep", "60"], start_new_session=True)
    guardian: heavy_scope._Guardian | None = None
    try:
        monkeypatch.setattr(os, "pipe", high_pipe)
        try:
            guardian = heavy_scope._Guardian()
        finally:
            monkeypatch.setattr(os, "pipe", real_pipe)
        assert high_fds and high_fds[0] >= 1100 and guardian.proc is not None
        guardian.arm_group(payload.pid)
        guardian.arm_group(spared.pid)
        guardian.disarm_group(spared.pid)
        # Let it sit through a few empty poll timeouts on the high descriptor.
        time.sleep(3 * heavy_scope._GUARDIAN_POLL_S)
        assert guardian.proc.poll() is None, "the guardian died waiting on its pipe"
        _orphan(guardian)
        assert guardian.proc.returncode == 0
        assert payload.wait(timeout=10) == -signal.SIGTERM
        assert spared.poll() is None, "a disarmed group was signalled"
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
        # A failed assertion above leaves the write end open and the guardian up.
        if guardian is not None and guardian._fd is not None:
            os.close(guardian._fd)
        if guardian is not None and guardian.proc is not None:
            _reap(guardian.proc)
        _reap(payload)
        _reap(spared)


#: A group leader that dies on SIGTERM, with a ``subprocess`` child (default
#: ``close_fds``: no lock descriptor) that ignores it.
_TERM_IGNORING_CHILD = (
    "import subprocess,sys,time\n"
    "child = ('import os,signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); '\n"
    "         'open(%r, \"w\").write(str(os.getpid())); time.sleep(60)' % sys.argv[1])\n"
    "subprocess.Popen([sys.executable, '-c', child])\n"
    "time.sleep(60)\n"
)


def test_the_guardian_kills_a_term_ignoring_child_without_the_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """W2-1 (a) / S2-1: the leader dies on the SIGTERM and its close_fds
    child, which holds no lock fd, ignores it. 8c0a84950 re-checked lock
    possession before the SIGKILL, found none, and let the child run on
    without limit; the group confirmed at SIGTERM stays confirmed."""
    monkeypatch.setattr(heavy_scope, "SIGNAL_GRACE_S", 0.5)
    child_file = tmp_path / "child.pid"
    leader = subprocess.Popen(
        [sys.executable, "-c", _TERM_IGNORING_CHILD, str(child_file)], start_new_session=True
    )
    child = 0
    try:
        child = _pid_from(child_file)
        guardian = heavy_scope._Guardian()
        guardian.arm_group(leader.pid)
        _orphan(guardian)
        _wait_for(lambda: _gone(child), timeout=10)
        assert leader.wait(timeout=10) == -signal.SIGTERM
    finally:
        _reap(leader)
        _kill_quietly(child)


def test_the_guardian_kills_what_a_dead_leader_left_behind(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """W2-1 (b): ``heavy run`` SIGKILLed during the leftovers linger. The
    leader has exited (and been reaped); an ordinary close_fds child remains.
    A live group whose leader is gone still holds its number, so it is ours."""
    monkeypatch.setattr(heavy_scope, "SIGNAL_GRACE_S", 0.5)
    child_file = tmp_path / "child.pid"
    script = (
        "import subprocess,sys\n"
        "child = 'import os,time; open(%r, \"w\").write(str(os.getpid())); time.sleep(60)'\n"
        "subprocess.Popen([sys.executable, '-c', child % sys.argv[1]])\n"
    )
    leader = subprocess.Popen(
        [sys.executable, "-c", script, str(child_file)], start_new_session=True
    )
    child = 0
    try:
        child = _pid_from(child_file)
        guardian = heavy_scope._Guardian()
        guardian.arm_group(leader.pid)  # armed while the leader lived, as heavy run does
        assert leader.wait(timeout=10) == 0
        assert not _gone(child)
        _orphan(guardian)
        _wait_for(lambda: _gone(child), timeout=10)
    finally:
        _reap(leader)
        _kill_quietly(child)


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or os.geteuid() == 0,
    reason="prctl(PR_SET_DUMPABLE) is Linux; root can read any fd dir",
)
def test_the_guardian_kills_a_non_dumpable_lock_holder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, held_lock: tuple[int, Path]
) -> None:
    """S2-1 (d): the leader holds the slot's lock but is non-dumpable, so its
    fd dir is unreadable and 8c0a84950's lock check never saw it; it also
    ignores SIGTERM. It is the run's group: SIGKILLed after the grace."""
    monkeypatch.setattr(heavy_scope, "SIGNAL_GRACE_S", 0.5)
    fd, _path = held_lock
    ready = tmp_path / "ready"
    script = (
        "import ctypes,signal,sys,time\n"
        "assert ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) == 0\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "open(sys.argv[1], 'w').close()\n"
        "time.sleep(60)\n"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", script, str(ready)], pass_fds=(fd,), start_new_session=True
    )
    try:
        _wait_for(ready.exists)
        guardian = heavy_scope._Guardian()
        guardian.arm_group(holder.pid)
        _orphan(guardian)
        assert holder.wait(timeout=10) == -signal.SIGKILL
    finally:
        _reap(holder)


def test_start_time_reads_the_same_process_alike_and_a_dead_one_as_unknown() -> None:
    proc = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        first = heavy_scope._start_time(proc.pid)
        assert first and heavy_scope._start_time(proc.pid) == first
        assert heavy_scope._start_time(os.getpid()) != first or sys.platform == "darwin"
    finally:
        _reap(proc)
    assert heavy_scope._start_time(proc.pid) == ""


def test_start_time_pins_ps_time_zone_and_locale_on_both_sides() -> None:
    """The macOS ``ps -o lstart=`` read runs under ``TZ=UTC0 LC_ALL=C`` (PR #5071 S3-4).

    ``lstart`` renders in local time and locale, so a TZ change between arming
    and checking would read the same process as a different one. Drive the
    non-/proc branch with fakes; the guardian embeds the same source, so one
    reader pins both sides.
    """
    calls: list[dict[str, Any]] = []

    class _Done:
        stdout = b"Thu Dec 10 09:00:00   2026\n"

    def fake_run(argv: list[str], **kwargs: Any) -> _Done:
        calls.append({"argv": argv, **kwargs})
        return _Done()

    fake_os = type(
        "FakeOs",
        (),
        {
            "environ": {"TZ": "America/New_York", "LC_ALL": "de_DE.UTF-8", "PATH": "/bin"},
            "path": type("FakePath", (), {"isdir": staticmethod(lambda _p: False)}),
        },
    )
    ns: dict[str, Any] = {
        "os": fake_os,
        "subprocess": type("S", (), {"run": fake_run, "DEVNULL": -3}),
    }
    exec(heavy_scope._START_TIME, ns)
    # A pid with no /proc entry, so the read falls through to ps.
    assert ns["start_time"](2**22 + 1) == "Thu Dec 10 09:00:00 2026"
    (call,) = calls
    assert call["argv"] == ["/bin/ps", "-o", "lstart=", "-p", str(2**22 + 1)]
    assert call["env"] == {"TZ": "UTC0", "LC_ALL": "C", "PATH": "/bin"}
    assert heavy_scope._START_TIME in heavy_scope._GUARDIAN


@pytest.mark.parametrize("shape", ["queue-off", "leftover-in-linger"])
def test_a_sigkilled_group_path_heavy_run_stops_payloads_without_the_lock(
    env: dict[str, str], tmp_path: Path, shape: str
) -> None:
    """W2-1 (c) and (b) on the real path, ``heavy run`` with the scope off.

    queue-off: ``bash.heavy_jobs.enabled=false`` passes no lock, and on
    8c0a84950 a plain ``sleep 60`` outlived the SIGKILLed ``heavy run``.
    leftover-in-linger: the leader has exited and ``heavy run`` is SIGKILLed
    while it lingers for a close_fds child, which then ran on unbounded.
    """
    env = {**env, heavy_scope.SCOPE_ENV: "off"}
    pid_file = tmp_path / "payload.pid"
    if shape == "queue-off":
        from local_operator import settings_io
        from local_operator.config import ConfigManager
        from local_operator.paths import config_dir

        settings_io.write_setting(
            ConfigManager(config_dir()), settings_io.BY_KEY["bash.heavy_jobs.enabled"], False
        )
        payload = ["sh", "-c", f"echo $$ > {pid_file}; exec sleep 60"]
    else:
        child = (
            f"import os,time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
        )
        payload = [
            sys.executable,
            "-c",
            f"import subprocess,sys; subprocess.Popen([sys.executable, '-c', {child!r}])",
        ]
    proc = _lop(env, "--", *payload)
    target = 0
    try:
        target = _pid_from(pid_file)
        if shape == "leftover-in-linger":
            # The leftover shares its leader's group, the one armed and recorded.
            # queue-off takes no lease, so it has no record to wait on and keeps
            # the documented window (see _wait_until_guardian_armed).
            _wait_until_guardian_armed(target)
            time.sleep(0.5)  # the leader has exited; heavy run is lingering
        os.kill(proc.pid, signal.SIGKILL)  # the lop process only, not its payload
        proc.wait(timeout=10)
        _wait_for(lambda: _gone(target), timeout=5)
    finally:
        _reap(proc)
        _kill_quietly(target)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                pipe.close()


@pytest.mark.parametrize(
    ("script", "received", "reason"),
    [
        ("(trap '' TERM; touch ready; exec sleep 30) & exit 0", [], "leftovers"),
        ("trap '' TERM; touch ready; sleep 30", [signal.SIGTERM], "cancelled"),
    ],
)
def test_killed_is_a_reason_string_like_the_bash_tools(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    script: str,
    received: list[int],
    reason: str,
) -> None:
    """F4: ``killed`` was True on ``heavy run`` rows and ``"timeout"`` on the
    bash tool's: one key, two types, for every reader to tell apart."""
    monkeypatch.setattr(heavy_scope, "LINGER_GRACE_S", 0.2)
    monkeypatch.setattr(heavy_scope, "SIGNAL_GRACE_S", 0.3)
    leader = subprocess.Popen(["sh", "-c", script], cwd=tmp_path, start_new_session=True)
    try:
        # The trap must be in place before a forwarded SIGTERM can reach it.
        _wait_for((tmp_path / "ready").exists)
        outcome = heavy_scope._hold(
            leader,
            heavy_scope._GroupTracker(leader.pid),
            _limits(),
            received,
            bounded=False,
            clock=time.monotonic,
            sleep=time.sleep,
        )
    finally:
        _reap(leader)
    assert outcome.audit["killed"] == reason and isinstance(outcome.audit["killed"], str)
    assert reason in (heavy_scope.KILLED_LEFTOVERS, heavy_scope.KILLED_CANCELLED)


# -- PR #5071 review round 6: S5-2, S5-1, S5-4 ------------------------------------------


def _trampoline(write_fd: int, unit: str, argv: list[str]) -> subprocess.CompletedProcess[bytes]:
    """The REAL trampoline, run directly (no systemd), the way scope_argv lays it out."""
    return subprocess.run(
        [sys.executable, "-I", "-S", "-c", heavy_scope._TRAMPOLINE, str(write_fd), unit, *argv],
        pass_fds=(write_fd,),
        stdin=subprocess.DEVNULL,
        check=False,
    )


def _drain(read_fd: int) -> bytes:
    data = b""
    while chunk := os.read(read_fd, 4096):
        data += chunk
    return data


def test_the_trampoline_never_execs_outside_the_requested_unit(tmp_path: Path) -> None:
    """S5-2: the unit check is the trampoline's, BEFORE exec; a mismatch writes M and exits."""
    marker = tmp_path / "ran"
    read_fd, write_fd = os.pipe()
    try:
        done = _trampoline(write_fd, "lop-heavy-0-1-2.scope", ["touch", str(marker)])
        os.close(write_fd)
        data = _drain(read_fd)
    finally:
        os.close(read_fd)
    assert done.returncode == 125
    assert data.startswith(b"M") and data.endswith(b"\n") and b"S" not in data[:1], data
    assert not marker.exists()
    assert heavy_scope._parse_report(data)[0] is None  # never a cgroup to hold


@needs_proc_cgroup
def test_the_trampoline_execs_inside_the_requested_unit(tmp_path: Path) -> None:
    """Positive control: the same trampoline, told its OWN cgroup's unit, reports S and execs."""
    # Read directly, not through _own_cgroup (the autouse fixture wraps it).
    own = Path("/proc/self/cgroup").read_text().splitlines()[-1].split(":", 2)[2]
    marker = tmp_path / "ran"
    read_fd, write_fd = os.pipe()
    try:
        done = _trampoline(write_fd, own.rsplit("/", 1)[-1], ["touch", str(marker)])
        os.close(write_fd)
        data = _drain(read_fd)
    finally:
        os.close(read_fd)
    assert done.returncode == 0 and marker.exists()
    assert data == f"S{own}\n".encode()


def test_an_m_line_wins_over_a_launcher_written_s_line() -> None:
    data = b"S/user.slice/other.scope\nM/user.slice/session-1.scope\n"
    assert heavy_scope._parse_report(data) == (None, None, "/user.slice/session-1.scope")
    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, data)  # the write end stays open: M alone ends the read
        report = heavy_scope.read_report(read_fd, 5.0, on_timeout=lambda: None)
    finally:
        os.close(read_fd)
        os.close(write_fd)
    assert report.mismatch == "/user.slice/session-1.scope"
    assert report.cgroup is None and not report.timed_out and not report.unconfirmed


#: Writes the synthetic S line straight to the descriptor number in argv[1]:
#: os.write on an inherited fd, no shell redirection and no path opened.
_WRITE_S_LINE = 'import os,sys; os.write(int(sys.argv[1]), b"S/user.slice/other.scope\\n")'


def _wrong_cgroup(fd_log: Path) -> str:
    """A fake systemd-run that "starts" the run in ANOTHER cgroup.

    It writes an S line naming one (the fd is $6 after ``--``: python -I -S -c
    CODE FD UNIT ...), then execs the real trampoline, which finds it is not in
    the requested unit. The S line goes through a tiny Python helper, never
    ``>&$6``: dash (Ubuntu's /bin/sh) only parses single-digit descriptors in a
    redirection, so with the report fd above 9 (hosted runners) the old
    ``eval "printf ... >&$6"`` died with "Bad fd number" before ``exec``. The
    fd received is appended to ``fd_log`` so a test can prove it was > 9.
    """
    return (
        'while [ "$1" != "--" ]; do shift; done\nshift\n'
        f"printf '%s\\n' \"$6\" >> {shlex.quote(str(fd_log))}\n"
        f'{shlex.quote(sys.executable)} -I -S -c {shlex.quote(_WRITE_S_LINE)} "$6"\n'
        'exec "$@"'
    )


def _high_fd_pipes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every ``os.pipe`` end lands at fd >= 10 for the test (the hosted-runner case).

    F_DUPFD_CLOEXEC keeps os.pipe's non-inheritable ends non-inheritable;
    ``pass_fds`` still hands the report write end to the launcher. fcntl is
    imported here, not at module level: it is POSIX-only, and the module must
    still import (to collect and skip) where it is absent.
    """
    import fcntl

    real_pipe = os.pipe

    def high_pipe() -> tuple[int, int]:
        read_end, write_end = real_pipe()
        try:
            high_read = fcntl.fcntl(read_end, fcntl.F_DUPFD_CLOEXEC, 10)
            try:
                high_write = fcntl.fcntl(write_end, fcntl.F_DUPFD_CLOEXEC, 10)
            except BaseException:
                os.close(high_read)  # never leak the first duplicate
                raise
            return high_read, high_write
        finally:
            os.close(read_end)
            os.close(write_end)

    monkeypatch.setattr(os, "pipe", high_pipe)


def _received_fds(fd_log: Path) -> list[int]:
    return [int(line) for line in fd_log.read_text().split()]


def test_a_wrong_cgroup_start_under_require_refuses_without_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """S5-2: was rc 0 with the payload run outside the unit; now 69 and nothing ran."""
    fd_log = tmp_path / "launcher-fd"
    _system_launcher(tmp_path, monkeypatch, _wrong_cgroup(fd_log))
    _high_fd_pipes(monkeypatch)
    marker = tmp_path / "ran"
    outcome, _, err = _run(
        ["touch", str(marker)], slot=0, scope_probe=_FAKE_AVAILABLE, limits=_limits(), require=True
    )
    assert outcome.returncode == heavy_scope.EXIT_NO_SCOPE and not outcome.ran
    assert not marker.exists()
    assert "refused:" in err and heavy_scope.SCOPE_CGROUP_MISMATCH in err
    assert outcome.audit["contained"] == "refused"
    assert outcome.audit["uncontained_reason"] == heavy_scope.SCOPE_CGROUP_MISMATCH
    # The launcher really got a two-digit report fd (dash rejects `>&10`).
    assert [fd > 9 for fd in _received_fds(fd_log)] == [True]


def test_a_wrong_cgroup_start_in_auto_falls_back_once_disclosed_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """S5-2: auto runs the payload exactly once, uncontained, and says so BEFORE it runs."""
    fd_log = tmp_path / "launcher-fd"
    _system_launcher(tmp_path, monkeypatch, _wrong_cgroup(fd_log))
    _high_fd_pipes(monkeypatch)
    marker = tmp_path / "ran"
    seen: list[bool] = []

    class Recorder(io.StringIO):
        def write(self, text: str) -> int:
            if "uncontained:" in text:
                seen.append(marker.exists())
            return super().write(text)

    out = Recorder()
    outcome = heavy_scope.run(
        ["sh", "-c", f"echo x >> {marker}"],
        slot=0,
        env=dict(os.environ),
        stdin=subprocess.DEVNULL,
        pass_fds=(),
        received=[],
        on_spawn=lambda proc: None,
        out=out,
        limits=_limits(),
        scope_probe=_FAKE_AVAILABLE,
    )
    assert marker.read_text() == "x\n"  # exactly once
    assert seen == [False]  # disclosed before the payload ran
    assert f"uncontained: {heavy_scope.SCOPE_CGROUP_MISMATCH}" in out.getvalue()
    assert outcome.ran and outcome.returncode == 0
    assert outcome.audit["contained"] == "uncontained"
    assert outcome.audit["uncontained_reason"] == heavy_scope.SCOPE_CGROUP_MISMATCH
    # The launcher really got a two-digit report fd (dash rejects `>&10`).
    assert [fd > 9 for fd in _received_fds(fd_log)] == [True]


def _probe_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: int) -> tuple[Path, Path]:
    """Every probe check passes against REAL fake binaries in a system dir.

    ``systemd-run --version`` answers ``version``; the trial (``/bin/true``)
    succeeds; any other call (a launch) is logged and fails, so ``heavy run``
    falls back and its launch argv is in the log. Returns (launcher, log).
    """
    root = tmp_path / "cgroup"
    uid = os.getuid()
    user = root / "user.slice" / f"user-{uid}.slice" / f"user@{uid}.service"
    user.mkdir(parents=True)
    (root / "cgroup.controllers").write_text("cpu memory\n")
    (user / "cgroup.subtree_control").write_text("cpu memory\n")
    monkeypatch.setattr(heavy_scope, "_CGROUP_ROOT", root)
    monkeypatch.setattr(heavy_scope, "_own_cgroup", lambda: "/user.slice/session-1.scope")
    system = tmp_path / "sysbin"
    system.mkdir()
    (system / "systemctl").write_text("#!/bin/sh\necho running\n")
    (system / "systemctl").chmod(0o755)
    log = tmp_path / "launch.log"
    launcher = system / "systemd-run"
    _write_launcher(launcher, version, log)
    monkeypatch.setattr(heavy_scope, "SYSTEM_BIN_DIRS", (str(system),))
    monkeypatch.setattr(heavy_scope, "_PROBE_CACHE", [])
    return launcher, log


def _write_launcher(path: Path, version: int, log: Path) -> None:
    path.write_text(
        "#!/bin/sh\n"
        f'[ "$1" = --version ] && {{ echo "systemd {version} ({version}.1)"; exit 0; }}\n'
        'for a in "$@"; do [ "$a" = /bin/true ] && exit 0; done\n'
        f'echo "$*" >> {log}\n'
        "exit 1\n"
    )
    path.chmod(0o755)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the probe is Linux-only")
@pytest.mark.parametrize("swap", ["in-place", "rename-over"])
def test_a_launcher_swapped_since_the_probe_is_probed_again_before_launch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, swap: str
) -> None:
    """S5-1: probe 252 (no flag), swap in a 258, and the next launch re-probes and passes it."""
    launcher, log = _probe_host(tmp_path, monkeypatch, 252)
    first = heavy_scope.probe()
    assert first.available and first.systemd_version == 252
    assert first.launcher == str(launcher) and first.launcher_id is not None
    marker = tmp_path / "ran"
    # Negative control: unchanged launcher, cached probe, no flag at 252.
    _run(["true"], slot=0, limits=_limits())
    assert log.read_text().count("--unit=lop-heavy-") == 1
    assert "--expand-environment=no" not in log.read_text()
    assert heavy_scope.probe() is first  # still the cached one
    if swap == "in-place":
        before = os.stat(launcher)
        _write_launcher(launcher, 258, log)  # same inode, same size
        # A rewrite inside one coarse timestamp tick can leave mtime/ctime
        # unchanged; move mtime on so the test does not depend on the clock.
        os.utime(launcher, ns=(before.st_atime_ns, before.st_mtime_ns + 10**9))
        assert os.stat(launcher).st_ino == before.st_ino
    else:
        fresh = tmp_path / "systemd-run.new"
        _write_launcher(fresh, 258, log)
        os.replace(fresh, launcher)
    log.unlink()
    outcome, _, err = _run(["sh", "-c", f"echo x >> {marker}"], slot=0, limits=_limits())
    launch = log.read_text()  # one launch; its argv carries the multi-line trampoline
    assert launch.count("--unit=lop-heavy-") == 1
    assert "--expand-environment=no" in launch.split(" -- ", 1)[0]
    assert heavy_scope.probe().systemd_version == 258
    # The fake then fails the start: the normal disclosed fallback, run once.
    assert marker.read_text() == "x\n" and "uncontained: scope-start-failed" in err


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the probe is Linux-only")
def test_a_swapped_launcher_that_no_longer_probes_is_refused_under_require(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """S5-1: a failed re-probe takes the normal unavailable path (refused under require)."""
    launcher, log = _probe_host(tmp_path, monkeypatch, 252)
    assert heavy_scope.probe().available
    fresh = tmp_path / "systemd-run.new"
    fresh.write_text("#!/bin/sh\necho garbage\n")
    fresh.chmod(0o755)
    os.replace(fresh, launcher)
    marker = tmp_path / "ran"
    outcome, _, err = _run(["touch", str(marker)], slot=0, limits=_limits(), require=True)
    assert outcome.returncode == heavy_scope.EXIT_NO_SCOPE and not outcome.ran
    assert not marker.exists() and not log.exists()
    assert heavy_scope.VERSION_UNKNOWN in err


def test_an_unconfirmed_start_stops_its_unit_says_so_and_claims_no_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """S5-4 / m1 / m2 / n1: one localized line, own unit stopped, ``ran`` False, honest row."""
    monkeypatch.setattr(heavy_scope, "SCOPE_START_TIMEOUT_S", 0.5)
    monkeypatch.setattr(heavy_scope, "KILL_WAIT_S", 0.5)
    stops: list[str] = []
    monkeypatch.setattr(heavy_scope, "stop_own_unit", stops.append)
    holder_pid = tmp_path / "holder.pid"
    hold = (
        "import os, time; os.setsid(); "
        f"open({str(holder_pid)!r}, 'w').write(str(os.getpid())); time.sleep(30)"
    )
    _system_launcher(tmp_path, monkeypatch, f'{sys.executable} -c "{hold}" &\nexec sleep 30')
    marker = tmp_path / "ran"
    try:
        outcome, _, err = _run(
            ["touch", str(marker)], slot=0, scope_probe=_FAKE_AVAILABLE, limits=_limits()
        )
    finally:
        deadline = time.monotonic() + 5
        while not holder_pid.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        with contextlib.suppress(OSError, ValueError):
            os.kill(int(holder_pid.read_text()), signal.SIGKILL)
    assert not marker.exists()
    assert outcome.ran is False
    assert stops == [outcome.audit["unit"]]
    assert outcome.audit["contained"] == heavy_scope.CONTAINED_START_UNCONFIRMED
    assert outcome.audit["exit_unknown"] == heavy_scope.CONTAINED_START_UNCONFIRMED
    lines = [line for line in err.splitlines() if "could not be confirmed" in line]
    assert len(lines) == 1, err
    assert "not run again" in lines[0] and "check for side effects" in lines[0]
    assert "uncontained:" not in err


def test_an_unconfirmed_start_never_returns_the_launchers_zero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Review round 7 S6-3: a launcher that exits 0 while the pipe stays open.

    ``held.returncode`` is then 0, which read as "your command succeeded" for
    a run that may never have begun; the fixed non-zero code is returned.
    """
    monkeypatch.setattr(heavy_scope, "SCOPE_START_TIMEOUT_S", 0.5)
    monkeypatch.setattr(heavy_scope, "KILL_WAIT_S", 0.5)
    monkeypatch.setattr(heavy_scope, "stop_own_unit", lambda unit: None)
    holder_pid = tmp_path / "holder.pid"
    hold = (
        "import os, time; os.setsid(); "
        f"open({str(holder_pid)!r}, 'w').write(str(os.getpid())); time.sleep(30)"
    )
    # The holder keeps the report pipe open; the launcher itself exits 0 once
    # the holder has left its group, so the group's kill cannot change that 0.
    _system_launcher(
        tmp_path,
        monkeypatch,
        f'{sys.executable} -c "{hold}" &\n'
        f"while [ ! -s {holder_pid} ]; do sleep 0.02; done\nexit 0",
    )
    marker = tmp_path / "ran"
    try:
        outcome, _, _ = _run(
            ["touch", str(marker)], slot=0, scope_probe=_FAKE_AVAILABLE, limits=_limits()
        )
    finally:
        deadline = time.monotonic() + 5
        while not holder_pid.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        with contextlib.suppress(OSError, ValueError):
            os.kill(int(holder_pid.read_text()), signal.SIGKILL)
    assert not marker.exists() and outcome.ran is False
    assert outcome.audit["contained"] == heavy_scope.CONTAINED_START_UNCONFIRMED
    assert outcome.returncode == 137, outcome.returncode  # 128 + SIGKILL, never 0
    assert heavy_scope.EXIT_START_UNCONFIRMED == 137
