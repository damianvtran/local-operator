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

import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator import heavy_audit, heavy_cli, heavy_lease, heavy_scope

pytestmark = pytest.mark.skipif(not heavy_lease.supported(), reason="flock is POSIX-only")

ROOT = Path(__file__).resolve().parents[2]

_SCOPE = heavy_scope.probe()
needs_scope = pytest.mark.skipif(
    not _SCOPE.available, reason=f"no systemd user scope here ({_SCOPE.reason})"
)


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
        [sys.executable, "-m", "local_operator.cli", "services", "heavy", "run", *args],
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


def _events(event: str) -> list[dict[str, Any]]:
    path = heavy_audit.audit_path(heavy_lease.lease_dir())
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return [row for row in rows if row.get("event") == event]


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


# -- naming, argv, limits (pure) ---------------------------------------------------


def test_unit_name_is_built_from_integers_only() -> None:
    assert heavy_scope.unit_name(0, 4242, 1796800000.123) == "lop-heavy-0-4242-1796800000123.scope"
    assert heavy_scope.unit_name(None, 7, 1.5) == "lop-heavy-n-7-1500.scope"


def test_caller_strings_only_ever_follow_the_separator() -> None:
    # A hostile payload shaped like systemd-run options must stay payload.
    hostile = ["--unit=evil.scope", "-p", "MemoryMax=infinity", "--", "$(reboot)"]
    argv = heavy_scope.scope_argv("lop-heavy-0-1-2.scope", _limits(6800, 3600), 9, hostile)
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
    # After `--`: the fixed trampoline, the report fd, then the payload verbatim.
    assert argv[separator + 1 : separator + 5] == [sys.executable, "-I", "-S", "-c"]
    assert argv[separator + 6] == "9"
    assert argv[separator + 7 :] == hostile


def test_unlimited_memory_is_infinity_and_swap_is_still_zero() -> None:
    argv = heavy_scope.scope_argv("u.scope", _limits(None), 3, ["true"])
    assert "MemoryMax=infinity" in argv and "MemorySwapMax=0" in argv


@pytest.mark.parametrize(
    ("argv", "inherited", "expected"),
    [
        (["make", "test"], None, (heavy_scope.DEFAULT_MEMORY_MAX_MB, "default")),
        (
            [".venv/bin/python", "scripts/run_bounded.py", "--memory-mb", "6800", "--", "pytest"],
            None,
            (6800, "run_bounded"),
        ),
        (
            ["python", "/x/run_bounded.py", "--memory-mb=8000", "--", "pytest"],
            None,
            (8000, "run_bounded"),
        ),
        (["make", "test"], "3926", (3926, "inherited")),
        # An explicit flag may tighten, never widen or disable, an inherited ceiling.
        (
            ["python", "run_bounded.py", "--memory-mb", "2400", "--", "x"],
            "3926",
            (2400, "run_bounded+inherited"),
        ),
        (
            ["python", "run_bounded.py", "--memory-mb", "9000", "--", "x"],
            "3926",
            (3926, "run_bounded+inherited"),
        ),
        (["python", "run_bounded.py", "--memory-mb", "0", "--", "x"], "3926", (3926, "inherited")),
        # Deliberately disabled with no inherited ceiling: no MemoryMax.
        (["python", "run_bounded.py", "--memory-mb", "0", "--", "x"], None, (None, "run_bounded")),
        # The payload's own flags after run_bounded's `--` are not the runner's.
        (
            ["python", "run_bounded.py", "--", "tool", "--memory-mb", "1"],
            None,
            (heavy_scope.DEFAULT_MEMORY_MAX_MB, "default"),
        ),
    ],
)
def test_memory_max_reuses_the_callers_ceiling(
    argv: list[str], inherited: str | None, expected: tuple[int | None, str]
) -> None:
    from local_operator.memory_guard import RESOLVED_MEMORY_MB_ENV

    environ = {RESOLVED_MEMORY_MB_ENV: inherited} if inherited is not None else {}
    limits = heavy_scope.resolve_limits(argv, environ)
    assert (limits.memory_max_mb, limits.memory_source) == expected


def test_runtime_max_never_undercuts_run_boundeds_own_timeout() -> None:
    short = heavy_scope.resolve_limits(
        ["python", "run_bounded.py", "--timeout", "600", "--", "x"], {}
    )
    assert short.runtime_max_s == heavy_scope.DEFAULT_RUNTIME_MAX_S
    long = heavy_scope.resolve_limits(
        ["python", "run_bounded.py", "--timeout", "5000", "--grace", "20", "--", "x"], {}
    )
    assert long.runtime_max_s == 5000 + 20 + heavy_scope.RUN_BOUNDED_MARGIN_S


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
    threading.Timer(1.0, cgroup.rename, args=(tmp_path / "gone",)).start()
    leader = subprocess.Popen(["true"])
    tracker = heavy_scope._ScopeTracker("lop-heavy-0-1-2.scope", cgroup)
    started = time.monotonic()
    outcome = heavy_scope._hold(
        leader, tracker, _limits(), [], bounded=True, clock=time.monotonic, sleep=time.sleep
    )
    elapsed = time.monotonic() - started
    assert elapsed >= 0.9  # the leader exited at once; the cgroup decided
    assert outcome.returncode == 0
    assert outcome.audit["teardown_proven"] is True
    assert outcome.audit["result"] == "collected"
    assert outcome.audit["memory_peak_bytes"] == 123456
    assert outcome.audit["linger_s"] >= 0.8
    assert not any("kill" in argv for argv in calls)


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
    assert outcome.audit["overrun"] is True and outcome.audit["killed"] is True
    # It could not prove the run ended, so it never says so.
    assert outcome.audit["teardown_proven"] is False
    assert outcome.audit["result"] == "still-present"
    assert ["systemctl", "--user", "kill", "--signal=SIGKILL", "stuck.scope"] in calls


# -- fallback (no scope), by fault injection --------------------------------------------


def test_no_disclosure_line_when_no_slot_is_held() -> None:
    # Queue off / unsupported platform: no slot, so "the slot is held until
    # the group is empty" would be false; the group wait still applies.
    outcome, elapsed, err = _run(["sh", "-c", "sleep 1 & exit 0"], scope_probe=NO_SCOPE)
    assert err == "" and elapsed >= 0.9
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


def test_without_a_scope_a_lingering_group_is_killed_past_its_bound(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(heavy_scope, "HOLD_GRACE_S", 0.5)
    pid_file = tmp_path / "pid"
    outcome, elapsed, _ = _run(
        ["sh", "-c", f"sleep 30 & echo $! > {pid_file}; exit 0"],
        scope_probe=NO_SCOPE,
        limits=_limits(runtime_s=0),
    )
    assert elapsed < 10
    assert outcome.audit["overrun"] is True and outcome.audit["group_empty"] is True
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


def test_a_scope_that_fails_to_start_degrades_and_runs_the_payload_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # systemd-run exiting 1 before the trampoline ran: the payload never ran.
    monkeypatch.setattr(heavy_scope, "scope_argv", lambda *a: ["sh", "-c", "exit 1"])
    marker = tmp_path / "ran"
    outcome, _, err = _run(
        ["sh", "-c", f"echo x >> {marker}"],
        slot=0,
        scope_probe=heavy_scope.Probe(True),
        limits=_limits(),
    )
    assert outcome.returncode == 0
    assert marker.read_text() == "x\n"
    assert outcome.audit["uncontained_reason"] == "scope-start-failed"
    assert "uncontained: scope-start-failed" in err


def test_a_scope_that_fails_to_start_under_require_refuses_without_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(heavy_scope, "scope_argv", lambda *a: ["sh", "-c", "exit 1"])
    marker = tmp_path / "ran"
    outcome, _, err = _run(
        ["touch", str(marker)], scope_probe=heavy_scope.Probe(True), limits=_limits(), require=True
    )
    assert outcome.returncode == heavy_scope.EXIT_NO_SCOPE and not outcome.ran
    assert not marker.exists()
    assert "refused:" in err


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
        assert "uncontained: disabled-by-env" in err
        (row,) = _events("release")
        assert row["contained"] == "uncontained" and row["teardown_proven"] is False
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
    assert row["contained"] in ("scope", "uncontained")
    assert _slot_free()


def test_a_killed_holder_never_leaks_the_slot(env: dict[str, str]) -> None:
    # The holder dies without running release(); the payload keeps the lock
    # fd, so the slot stays held exactly while the run lives, and the next
    # take reclaims the stale record (heavy_lease's existing stale path).
    proc = _lop(env, "--", "sleep", "3")
    try:
        _wait_for(lambda: any(h.pgid for h in heavy_lease.read_holders(heavy_lease.lease_dir())))
        os.kill(proc.pid, signal.SIGKILL)  # the lop process only, not its payload
        proc.wait(timeout=10)
        assert not _slot_free()
        _wait_for(_slot_free, timeout=20)
    finally:
        _reap(proc)
    assert _events("stale-reclaim")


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
    assert row["memory_peak_bytes"] > 0 and row["memory_max_mb"] > 0
    assert "uncontained" not in err
    assert _slot_free()


@needs_scope
def test_real_scope_runtime_overrun_is_stopped_by_systemd() -> None:
    outcome, elapsed, _ = _run(["sleep", "30"], limits=_limits(runtime_s=2))
    assert elapsed < 15
    assert outcome.returncode == 128 + signal.SIGTERM
    assert outcome.audit["result"] == "timeout"
    assert outcome.audit["teardown_proven"] is True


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
    assert row["overrun"] is True and row["killed"] is True
    assert row["teardown_proven"] is True
    assert row["exit"] == 128 + signal.SIGKILL
    assert _slot_free()


@needs_scope
def test_real_scope_memory_ceiling_ends_in_oom_kill() -> None:
    allocate = "b = bytearray(200 * 1024 * 1024)\nfor i in range(0, len(b), 4096): b[i] = 1\n"
    outcome, elapsed, _ = _run([sys.executable, "-c", allocate], limits=_limits(memory_mb=64))
    assert elapsed < 30
    assert outcome.returncode == 128 + signal.SIGKILL
    assert outcome.audit["result"] == "oom-kill"
    # Sampled every poll, so the ceiling it hit is on record (systemd 252 has
    # no MemoryPeak property; the cgroup's counter dies with the scope).
    assert 32 * 1024 * 1024 < outcome.audit["memory_peak_bytes"] <= 64 * 1024 * 1024
    assert outcome.audit["teardown_proven"] is True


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
