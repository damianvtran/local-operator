"""HEAVY bash calls run inside a kernel-enforced systemd scope (``heavy_scope``).

Why these cells exist: a heavy bash call took the machine's heavy-job slot but
ran in the runtime's own service cgroup with ``memory.max=max``, so only the
SAMPLED RSS guard stood between a fast allocation and a node-wide OOM. The
call now runs under ``systemd-run --user --scope -p MemoryMax=<limit>`` like
``lop services heavy run`` (#5008). The cells pin the release owner's
conditions: the argv, the ceiling, a fallback that runs the command exactly
once, a byte-identical command environment in both env-policy modes, which
descriptors reach the shell, the kernel-kill message, the audit row, the
node-wide ``bash.heavy_jobs.scope`` switch, and a non-Linux host that never
touches the scope module.

Most cells use a FAKE ``systemd-run`` (first on PATH) and a fake probe, so they
run on any POSIX host; ``forge`` mode reports a started scope and execs the
command, ``trampoline`` mode execs the real trampoline (whose cgroup report
then does not match the unit, which is fine for env/fd cells), ``fail`` and
``hang`` never start. One cell drives a REAL scope where this host has one.
Every cell uses an isolated config dir, so the node's real slot is never taken.
"""

from __future__ import annotations

import asyncio
import errno
import json
import os
import re
import shlex
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator import heavy_audit, heavy_lease, heavy_scope
from tests.unit import heavy_outer_scope

pytestmark = pytest.mark.skipif(not heavy_lease.supported(), reason="flock is POSIX-only")

_MIB = 1024 * 1024
#: The heavy-shaped tail the lease cells use: the classifier sees a build, the
#: shell never runs pnpm.
HEAVY_TAIL = "; false && pnpm build"

_FAKE_SYSTEMD_RUN = textwrap.dedent("""\
    #!{python}
    import json, os, sys, time
    here = os.path.dirname(os.path.abspath(__file__))
    mode = open(os.path.join(here, "mode")).read().strip()
    args = sys.argv[1:]
    bus = {{k: os.environ.get(k) for k in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS")}}
    with open(os.path.join(here, "calls.jsonl"), "a") as log:
        log.write(json.dumps({{"argv": args, "bus": bus}}) + "\\n")
    if not os.environ.get("XDG_RUNTIME_DIR"):
        print("Failed to connect to bus: No medium found", file=sys.stderr)
        sys.exit(1)
    if mode == "fail":
        print("Failed to start transient scope unit: boom", file=sys.stderr)
        sys.exit(1)
    if mode == "hang":
        time.sleep(60)
        sys.exit(1)
    # What the real systemd-run does to the environment (measured on 252).
    os.environ["INVOCATION_ID"] = "fake-scope-invocation-id"
    # After "--": python -I -S -c CODE FD UNIT command... (scope_argv).
    rest = args[args.index("--") + 1 :]
    if mode == "trampoline":
        # The REAL trampoline. No scope can be made here, so it is told the
        # fake's own cgroup as its unit: its own check (S5-2) passes and it
        # execs, while the tool, which asked for a lop-heavy unit, sees an S
        # line naming another cgroup (a launcher that bypassed the unit).
        own = open("/proc/self/cgroup").read().splitlines()[-1].split(":", 2)[2]
        rest[6] = own.rsplit("/", 1)[-1]
        os.execv(rest[0], rest)
    if mode == "wrong-cgroup":
        # "Starts" it in another cgroup: an S line of its own, then the REAL
        # trampoline with the real unit, which finds itself outside that unit,
        # reports M and never execs the command.
        os.write(int(rest[5]), b"S/user.slice/other.scope\\n")
        os.execv(rest[0], rest)
    unit = next(a.split("=", 1)[1] for a in args if a.startswith("--unit="))
    fd = int(rest[5])
    os.write(fd, ("S/fake.slice/" + unit + "\\n").encode())
    os.close(fd)
    if mode == "start-then-fail":
        # Starts the command (S written), then exits nonzero ITSELF: its exit
        # code alone looks like systemd-run failing (release condition 1).
        import subprocess
        subprocess.run(rest[7:])
        sys.exit(1)
    os.execvp(rest[7], rest[7:])
    """)


#: The fake's ``trampoline`` mode reads its own cgroup (see _FAKE_SYSTEMD_RUN).
_needs_proc_cgroup = pytest.mark.skipif(
    not Path("/proc/self/cgroup").is_file(), reason="the trampoline reads /proc/self/cgroup"
)

#: The host RAM the fake fixture reports: half of it (8192 MiB) is the cap.
_HOST_MB = 16384


class FakeWatch:
    """A scripted :class:`heavy_scope.BashScopeWatch`: the verdict a cell chose."""

    def __init__(self, verdict: heavy_scope.Verdict) -> None:
        self.verdict = verdict

    def quick(self, timeout: float = 0) -> heavy_scope.Verdict:
        return self.verdict

    def final(self, timeout: float) -> heavy_scope.Verdict:
        return self.verdict


class FakeSystemd:
    """The fake ``systemd-run`` (a fixed system dir, also first on PATH), its mode and log."""

    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir()
        script = root / "systemd-run"
        script.write_text(_FAKE_SYSTEMD_RUN.format(python=sys.executable))
        script.chmod(0o755)
        self.mode("forge")

    def mode(self, mode: str) -> None:
        (self.root / "mode").write_text(mode)

    def calls(self) -> list[dict[str, Any]]:
        log = self.root / "calls.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


@pytest.fixture(autouse=True)
def _outside_any_outer_heavy_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    heavy_outer_scope.neutralise(monkeypatch)


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    config = tmp_path / "config"
    config.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    monkeypatch.setenv(heavy_lease.HEAVY_JOBS_SLOTS_ENV, "1")
    monkeypatch.setenv(heavy_lease.HEAVY_JOBS_WAIT_SECONDS_ENV, "1")
    monkeypatch.delenv(heavy_lease.HEAVY_LEASE_INHERITED_ENV, raising=False)
    monkeypatch.delenv(heavy_scope.SCOPE_ENV, raising=False)
    return config


@pytest.fixture
def fake(env: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeSystemd:
    """A scope-capable host, faked: Linux-shaped, probe OK, fake systemd-run first."""
    from local_operator.tools import builtin

    fake = FakeSystemd(tmp_path / "fakebin")
    # The runtime's own user-bus variables, which only the launcher may see.
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "xdg"))
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", f"unix:path={tmp_path}/xdg/bus")
    monkeypatch.setenv("PATH", f"{fake.root}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(builtin, "_bash_scope_platform", lambda: True)
    monkeypatch.setattr(
        heavy_scope, "probe", lambda refresh=False: heavy_scope.Probe(True, systemd_version=252)
    )
    monkeypatch.setattr(heavy_scope, "SCOPE_START_TIMEOUT_S", 2.0)
    # S-5: the launcher comes from fixed system dirs; the fake's dir is one here.
    monkeypatch.setattr(
        heavy_scope, "SYSTEM_BIN_DIRS", (str(fake.root), *heavy_scope.SYSTEM_BIN_DIRS)
    )
    monkeypatch.setattr(heavy_scope, "_host_total_mb", lambda: _HOST_MB)
    _verdict(monkeypatch, "collected")
    resets: list[str] = []
    stops: list[str] = []
    monkeypatch.setattr(heavy_scope, "reset_failed", resets.append)
    monkeypatch.setattr(heavy_scope, "stop_own_unit", stops.append)
    fake.resets = resets  # type: ignore[attr-defined]
    fake.stops = stops  # type: ignore[attr-defined]
    return fake


def _verdict(monkeypatch: pytest.MonkeyPatch, result: str, **fields: Any) -> list[str]:
    """Every watch opened from now on returns ``Verdict(result, **fields)``; units logged."""
    watched: list[str] = []

    def watch(unit: str, cgroup: str, **_kw: Any) -> FakeWatch:
        watched.append(unit)
        return FakeWatch(heavy_scope.Verdict(result, **fields))

    monkeypatch.setattr(heavy_scope, "watch_bash_scope", watch)
    return watched


def _text(result: Any) -> str:
    return "".join(getattr(block, "text", "") for block in result.content)


async def _bash(args: dict[str, Any], context: Any = None) -> Any:
    from local_operator.tools import builtin

    result = await builtin.execute_bash("t", args, None, None, context)
    # The lease watcher releases on the shell's exit, just after the result.
    for _ in range(100):
        if not builtin._HEAVY_LEASE_WATCHERS:
            break
        await asyncio.sleep(0.02)
    return result


def _run(args: dict[str, Any], context: Any = None) -> Any:
    return asyncio.run(_bash(args, context))


def _releases() -> list[dict[str, Any]]:
    path = heavy_audit.audit_path(heavy_lease.lease_dir())
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return [row for row in rows if row.get("event") == "release"]


def _set(key: str, value: Any) -> None:
    from local_operator import settings_io
    from local_operator.config import ConfigManager
    from local_operator.paths import config_dir

    settings_io.write_setting(ConfigManager(config_dir()), settings_io.BY_KEY[key], value)


def _spy_spawns(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    spawned: list[list[str]] = []
    real = asyncio.create_subprocess_exec

    async def spy(*argv: Any, **kwargs: Any) -> Any:
        spawned.append([str(a) for a in argv])
        return await real(*argv, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spy)
    return spawned


# -- the scoped argv --------------------------------------------------------------


def test_heavy_call_runs_under_memory_max_with_no_swap(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.tools.builtin import _configured_bash_shell, resolve_bash_shell

    command = "echo ran" + HEAVY_TAIL
    watched = _verdict(monkeypatch, "collected")
    result = _run({"command": command, "memory_mb": 2048})
    assert not result.is_error and "ran" in _text(result), _text(result)
    (call,) = fake.calls()
    argv = call["argv"]
    # The budget is 2048; the kernel limit is the shared rule: max(x1.25, +512).
    assert ["-p", "MemoryMax=2560M"] == argv[argv.index("MemoryMax=2560M") - 1 :][:2]
    assert "MemorySwapMax=0" in argv
    assert f"RuntimeMaxSec={heavy_scope.RUNTIME_MAX_MAX_S}" in argv
    assert "--description=lop heavy bash call" in argv
    unit = next(a.split("=", 1)[1] for a in argv if a.startswith("--unit="))
    assert unit.startswith(f"{heavy_scope.UNIT_PREFIX}0-{os.getpid()}-")
    # The command is the LAST thing, unchanged, after the trampoline + restore.
    shell = resolve_bash_shell(_configured_bash_shell())
    assert argv[-3:] == [shell, "-c", command]
    rest = argv[argv.index("--") + 1 :]
    assert rest[:4] == [sys.executable, "-I", "-S", "-c"]
    details = result.details or {}
    assert details["heavy_scope_contained"] == "scope"
    assert details["heavy_scope_unit"] == unit
    assert details["heavy_scope_memory_max_mb"] == 2560
    assert details["heavy_scope_memory_budget_mb"] == 2048
    (row,) = _releases()
    assert row["contained"] == "scope" and row["unit"] == unit
    assert row["memory_max_mb"] == 2560 and row["memory_budget_mb"] == 2048
    assert row["scope_result"] == "collected"
    # N1: the bash path's row carries its RuntimeMaxSec too.
    assert row["runtime_max_s"] == heavy_scope.RUNTIME_MAX_MAX_S
    assert watched == [unit]
    # The worker sizing / guard budget is unchanged (the env carries the budget).
    assert "memory:" not in _text(result)


def test_non_heavy_call_argv_is_unchanged(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.tools.builtin import _configured_bash_shell, resolve_bash_shell

    spawned = _spy_spawns(monkeypatch)
    result = _run({"command": "printf quick"})
    assert "quick" in _text(result)
    assert fake.calls() == []
    assert spawned == [[resolve_bash_shell(_configured_bash_shell()), "-c", "printf quick"]]
    assert not any(k.startswith("heavy_scope") for k in (result.details or {}))


# -- the ceiling ------------------------------------------------------------------


def test_heavy_memory_mb_zero_gets_the_budget_as_its_ceiling(fake: FakeSystemd) -> None:
    result = _run(
        {"command": "echo mem=$LOCAL_OPERATOR_RESOLVED_MEMORY_MB" + HEAVY_TAIL, "memory_mb": 0}
    )
    mem = int(_text(result).split("mem=", 1)[1].split()[0])
    assert mem > 0
    limit = heavy_scope.scope_ceiling(mem, total_mb=_HOST_MB).limit_mb
    (call,) = fake.calls()
    assert f"MemoryMax={limit}M" in call["argv"]
    assert (result.details or {})["heavy_scope_memory_max_mb"] == limit
    assert (result.details or {})["heavy_scope_memory_budget_mb"] == mem


def test_bash_guard_route_keeps_the_headroom_a_bare_heavy_run_no_longer_gets(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#5026 follow-up: the bash tool's sampled guard owns this call's budget, so
    its scope keeps the shared headroom (300 -> 812 MiB) even where the runtime
    itself inherited a 300 MiB env budget, which is what makes a BARE ``heavy
    run``'s limit the budget itself (heavy_scope.resolve_limits)."""
    from local_operator import memory_guard

    monkeypatch.setenv(memory_guard.RESOLVED_MEMORY_MB_ENV, "300")
    bare = heavy_scope.resolve_limits(["python3", "alloc.py"])
    assert (bare.memory_max_mb, bare.memory_source) == (300, "inherited")
    result = _run({"command": "echo ran" + HEAVY_TAIL, "memory_mb": 300})
    limit = heavy_scope.scope_ceiling(300, total_mb=_HOST_MB).limit_mb
    assert limit == 812
    (call,) = fake.calls()
    assert f"MemoryMax={limit}M" in call["argv"]
    details = result.details or {}
    assert (details["heavy_scope_memory_max_mb"], details["heavy_scope_memory_budget_mb"]) == (
        limit,
        300,
    )
    (row,) = _releases()
    assert (row["memory_max_mb"], row["memory_budget_mb"]) == (limit, 300)


def test_memory_master_switch_off_means_no_scope(fake: FakeSystemd) -> None:
    _set("bash.memory.enabled", False)
    result = _run({"command": "echo ran" + HEAVY_TAIL, "memory_mb": 2048})
    assert "ran" in _text(result)
    assert fake.calls() == []
    details = result.details or {}
    assert details["heavy_scope_contained"] == "uncontained"
    assert details["heavy_scope_uncontained_reason"] == heavy_scope.MEMORY_CAP_OFF
    (row,) = _releases()
    assert row["uncontained_reason"] == heavy_scope.MEMORY_CAP_OFF and "unit" not in row


# -- fallback: never fails the call, runs it exactly once --------------------------


@pytest.mark.parametrize(
    ("mode", "reason"),
    [("fail", "scope-start-failed"), ("hang", "scope-start-timeout")],
)
def test_a_scope_that_never_starts_refuses_and_runs_nothing(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str, reason: str
) -> None:
    """PR #5071 R1: the probe promised a scope, so a failed start is an UNEXPECTED
    fallback that nothing could disclose before it ran: refuse, run nothing."""
    fake.mode(mode)
    spawned = _spy_spawns(monkeypatch)
    counter = tmp_path / "ran.count"
    result = _run({"command": f"echo x >> {counter}; echo done" + HEAVY_TAIL, "memory_mb": 2048})
    assert result.is_error, _text(result)
    assert _text(result) == (
        f"heavy scope could not be started ({reason}), so the command was NOT run; "
        "nothing ran, and it can be retried."
    )
    assert not counter.exists()
    assert len(spawned) == 1  # the launcher only: no uncontained spawn
    (call,) = fake.calls()
    unit = next(a.split("=", 1)[1] for a in call["argv"] if a.startswith("--unit="))
    if mode == "hang":
        # M2: killed during the start, so its own unit is stopped, then unloaded.
        assert fake.stops == [unit] and fake.resets == []  # type: ignore[attr-defined]
    else:
        # systemd-run exited by itself: reset-failed only, never a stop (a
        # name collision would otherwise end someone else's unit).
        assert fake.resets == [unit] and fake.stops == []  # type: ignore[attr-defined]
    details = result.details or {}
    assert details["heavy_scope_uncontained_reason"] == reason
    assert details["heavy_scope_contained"] == heavy_scope.CONTAINED_NOT_STARTED
    (row,) = _releases()
    assert row["contained"] == heavy_scope.CONTAINED_NOT_STARTED
    assert row["uncontained_reason"] == reason


def test_a_probe_reason_is_recorded_and_the_call_runs(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        heavy_scope, "probe", lambda refresh=False: heavy_scope.Probe(False, "user-session-offline")
    )
    result = _run({"command": "echo ran" + HEAVY_TAIL, "memory_mb": 2048})
    assert "ran" in _text(result) and fake.calls() == []
    assert (result.details or {})["heavy_scope_uncontained_reason"] == "user-session-offline"
    assert _releases()[0]["uncontained_reason"] == "user-session-offline"


def test_an_outer_heavy_scope_contains_the_call(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        heavy_scope,
        "probe",
        lambda refresh=False: heavy_scope.Probe(False, "nested-in-heavy-scope", nested=True),
    )
    result = _run({"command": "echo ran" + HEAVY_TAIL, "memory_mb": 2048})
    assert fake.calls() == []
    assert (result.details or {})["heavy_scope_contained"] == heavy_scope.OUTER_SCOPE


def test_env_off_switch_and_ignored_require(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(heavy_scope.SCOPE_ENV, "off")
    off = _run({"command": "echo ran" + HEAVY_TAIL, "memory_mb": 2048})
    assert fake.calls() == []
    assert (off.details or {})["heavy_scope_uncontained_reason"] == heavy_scope.OFF_BY_ENV
    # `require` is heavy run's refusal mode; a bash call just runs scoped.
    monkeypatch.setenv(heavy_scope.SCOPE_ENV, "require")
    required = _run({"command": "echo ran" + HEAVY_TAIL, "memory_mb": 2048})
    assert not required.is_error and len(fake.calls()) == 1
    assert (required.details or {})["heavy_scope_contained"] == "scope"


# -- the node-wide no-restart switch: bash.heavy_jobs.scope --------------------------


def test_config_switch_flips_the_next_call_in_the_same_runtime(fake: FakeSystemd) -> None:
    """Absent = on; false = unscoped (off-by-config) on the NEXT call; true = scoped again."""

    async def three_calls() -> list[Any]:
        results = [await _bash({"command": "echo ran" + HEAVY_TAIL, "memory_mb": 2048})]
        _set("bash.heavy_jobs.scope", False)
        results.append(await _bash({"command": "echo ran" + HEAVY_TAIL, "memory_mb": 2048}))
        _set("bash.heavy_jobs.scope", True)
        results.append(await _bash({"command": "echo ran" + HEAVY_TAIL, "memory_mb": 2048}))
        return results

    first, second, third = asyncio.run(three_calls())
    assert [r.details["heavy_scope_contained"] for r in (first, second, third)] == [
        "scope",
        "uncontained",
        "scope",
    ]
    assert second.details["heavy_scope_uncontained_reason"] == heavy_scope.OFF_BY_CONFIG
    assert "ran" in _text(second)
    assert len(fake.calls()) == 2
    rows = _releases()
    assert [row["contained"] for row in rows] == ["scope", "uncontained", "scope"]
    assert rows[1]["uncontained_reason"] == heavy_scope.OFF_BY_CONFIG


def test_config_switch_never_touches_a_non_heavy_call(fake: FakeSystemd) -> None:
    _set("bash.heavy_jobs.scope", False)
    result = _run({"command": "printf quick"})
    assert "quick" in _text(result)
    assert not any(k.startswith("heavy_scope") for k in (result.details or {}))


# -- the command's own environment and descriptors -----------------------------------


@_needs_proc_cgroup
@pytest.mark.parametrize("policy", ["inherit", "allowlist"])
def test_command_environment_is_byte_identical_with_and_without_the_scope(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, policy: str
) -> None:
    from local_operator.config import ConfigManager
    from local_operator.paths import config_dir
    from local_operator.tools import shell_env

    ConfigManager(config_dir()).set_config_value(
        "shell_environment", {"mode": policy, "inherit": [], "exclude": []}
    )
    shell_env.reset_policy_cache()
    # The runtime runs under a service (an INVOCATION_ID of its own) in a C
    # locale, so both launcher rewrites (systemd-run's INVOCATION_ID, the
    # interpreter's PEP 538 LC_CTYPE coercion) really happen.
    monkeypatch.setenv("INVOCATION_ID", "runtime-service-invocation")
    for name in ("LC_ALL", "LC_CTYPE", "LANG"):
        monkeypatch.delenv(name, raising=False)
    fake.mode("trampoline")
    # The child dumps its WHOLE environment, in order, as raw ``name=value``
    # bytes joined by NUL (the /proc/<pid>/environ format: a value can hold any
    # byte but NUL, a name never holds ``=``) to a FILE. Not stdout: the tool
    # head/tail-clips output past BASH_OUTPUT_LIMIT_CHARS, a GitHub runner's
    # environment repr is longer than that, and the clipped head both failed
    # to parse and reduced the equality check to a shared prefix.
    out = tmp_path / "environ"
    dump = (
        f'{sys.executable} -c \'import os,sys; open(sys.argv[1], "wb").write(b"\\0".join('
        f'k + b"=" + v for k, v in os.environb.items()))\' {shlex.quote(str(out))}'
    )
    command = dump + HEAVY_TAIL
    try:
        scoped = _run({"command": command, "memory_mb": 2048})
        scoped_env = out.read_bytes()
        out.unlink()
        _set("bash.heavy_jobs.scope", False)
        plain = _run({"command": command, "memory_mb": 2048})
        plain_env = out.read_bytes()
    finally:
        shell_env.reset_policy_cache()
    (call,) = fake.calls()
    # The launcher got the user bus even where the command's env has none.
    assert call["bus"]["XDG_RUNTIME_DIR"] and call["bus"]["DBUS_SESSION_BUS_ADDRESS"]
    assert scoped.details["heavy_scope_uncontained_reason"] == "scope-cgroup-mismatch"
    assert plain.details["heavy_scope_uncontained_reason"] == heavy_scope.OFF_BY_CONFIG

    assert scoped_env == plain_env
    names = [entry.split(b"=", 1)[0] for entry in plain_env.split(b"\0")]
    if policy == "allowlist":
        assert b"XDG_RUNTIME_DIR" not in names and b"INVOCATION_ID" not in names
    else:
        assert b"XDG_RUNTIME_DIR" in names and b"INVOCATION_ID" in names


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs /proc")
@_needs_proc_cgroup
def test_the_report_pipe_never_reaches_the_shell_but_the_slot_fd_does(
    fake: FakeSystemd,
) -> None:
    fake.mode("trampoline")
    lock = heavy_lease.lease_dir()
    # `ls` as a forked child reads the SHELL's table ($$) with nothing of its
    # own in it; `; true` stops bash exec-ing ls in place of itself.
    probe = "ls -l /proc/$$/fd; true" + HEAVY_TAIL
    result = _run({"command": probe, "memory_mb": 2048})
    lines = [
        ln.split(" -> ", 1)[1]
        for ln in _text(result).splitlines()
        if " -> " in ln and int(ln.split(" -> ")[0].split()[-1]) > 2
    ]
    assert (result.details or {})["heavy_scope_uncontained_reason"] == "scope-cgroup-mismatch"
    assert not [ln for ln in lines if "pipe:" in ln], lines
    assert any(str(lock) in ln for ln in lines), lines


# -- the kernel kill -------------------------------------------------------------------


def _oom(monkeypatch: pytest.MonkeyPatch, result: str = "oom-kill") -> None:
    _verdict(
        monkeypatch,
        result,
        oom_kills=1 if result == "oom-kill" else 0,
        memory_peak_bytes=2560 * _MIB,
        peak_source=heavy_scope.PEAK_KERNEL,
    )


#: The head line for a kernel kill of a 2048 MiB budget (2560 MiB limit).
_KERNEL_KILL_HEAD = (
    "MEMORY LIMIT EXCEEDED: the kernel stopped this command (budget 2048 MiB, kernel limit "
    "2560 MiB, which also counts temp-filesystem writes and file cache); the exit code "
    "(-9/-15) is that kill; the session is fine. Pass a larger memory_mb or reduce peak memory."
)


def test_a_kernel_kill_heads_the_foreground_result(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch
) -> None:
    _oom(monkeypatch)
    result = _run({"command": "echo partial; kill -9 $$" + HEAVY_TAIL, "memory_mb": 2048})
    text = _text(result)
    assert result.is_error
    assert text.startswith(_KERNEL_KILL_HEAD), text
    # The wording names the code this result's own exit line shows.
    assert "exit code: -9" in text and "partial" in text
    details = result.details or {}
    assert details["memory_exceeded"] is True
    # The scope's LIMIT, not the budget, is the ceiling that was hit.
    assert details["memory_ceiling_bytes"] == 2560 * _MIB
    assert details["memory_budget_bytes"] == 2048 * _MIB
    assert details["scope_result"] == "oom-kill"
    assert details["unit"].startswith(heavy_scope.UNIT_PREFIX)
    assert "tmpfs" in details["memory_accounting"] and "RSS" in details["memory_accounting"]
    (row,) = _releases()
    assert row["scope_result"] == "oom-kill" and row["oom_kills"] == 1


@pytest.mark.asyncio
async def test_a_kernel_kill_heads_the_background_result(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from local_operator.harness.jobs import AsyncJobManager
    from local_operator.harness.types import ToolContext

    _oom(monkeypatch)
    manager = AsyncJobManager()
    context = ToolContext(cwd=str(tmp_path), session_id="bg-scope", jobs=manager)
    try:
        started = await _bash(
            {"command": "exit 137" + HEAVY_TAIL, "memory_mb": 2048, "background": True}, context
        )
        job_id = (started.details or {})["job_id"]
        deadline = time.monotonic() + 20
        while (job := manager.get(job_id)) is not None and job.status == "running":
            assert time.monotonic() < deadline
            await asyncio.sleep(0.05)
        assert job is not None
        text = job.result_text or job.error_text or ""
        assert text.startswith(_KERNEL_KILL_HEAD), text
        details = job.latest_details or {}
        assert details["memory_exceeded"] is True and details["scope_result"] == "oom-kill"
        assert details["memory_ceiling_bytes"] == 2560 * _MIB
    finally:
        await manager.dispose()


def test_a_runtime_max_stop_is_named_on_the_audit_row(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch
) -> None:
    _oom(monkeypatch, heavy_scope.SCOPE_RUNTIME_MAX)
    result = _run({"command": "exit 143" + HEAVY_TAIL, "memory_mb": 2048})
    assert not _text(result).startswith("MEMORY LIMIT EXCEEDED")
    assert (result.details or {})["heavy_scope_result"] == heavy_scope.SCOPE_RUNTIME_MAX
    (row,) = _releases()
    assert row["scope_result"] == heavy_scope.SCOPE_RUNTIME_MAX


# -- unit names ------------------------------------------------------------------------


def test_unit_names_are_strictly_increasing_within_one_millisecond(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(heavy_scope, "_LAST_UNIT_MS", [0])
    monkeypatch.setattr(heavy_scope.time, "time", lambda: 1_700_000_000.123)
    names = [heavy_scope.bash_unit_name(0, pid=42) for _ in range(3)]
    assert names == [
        "lop-heavy-0-42-1700000000123.scope",
        "lop-heavy-0-42-1700000000124.scope",
        "lop-heavy-0-42-1700000000125.scope",
    ]
    assert heavy_scope.bash_unit_name(None, pid=42) == "lop-heavy-n-42-1700000000126.scope"


# -- non-Linux: the scope module is never invoked --------------------------------------


def _forbid_scope_module(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("heavy_scope must not be invoked on this host")

    names = (
        "probe",
        "mode",
        "bash_scope_enabled",
        "scope_argv",
        "bash_unit_name",
        "watch_bash_scope",
        "system_binary",
        "scope_ceiling",
    )
    for name in names:
        monkeypatch.setattr(heavy_scope, name, boom)


def _assert_unscoped(monkeypatch: pytest.MonkeyPatch) -> None:
    from local_operator.tools.builtin import _configured_bash_shell, resolve_bash_shell

    spawned = _spy_spawns(monkeypatch)
    command = "echo ran" + HEAVY_TAIL
    result = _run({"command": command, "memory_mb": 2048})
    assert "ran" in _text(result), _text(result)
    assert spawned == [[resolve_bash_shell(_configured_bash_shell()), "-c", command]]
    reason = (result.details or {})["heavy_scope_uncontained_reason"]
    assert reason == f"platform-{sys.platform}"


def test_a_host_without_systemd_never_invokes_the_scope_module(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.tools import builtin

    monkeypatch.setattr(builtin, "_bash_scope_platform", lambda: False)
    _forbid_scope_module(monkeypatch)
    _assert_unscoped(monkeypatch)


@pytest.mark.skipif(sys.platform.startswith("linux"), reason="the real non-Linux leg (macOS CI)")
def test_macos_never_invokes_the_scope_module(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _forbid_scope_module(monkeypatch)
    _assert_unscoped(monkeypatch)


# -- the ceiling rule, clamping and bad values (S-1) ------------------------------------


def test_a_budget_above_half_of_ram_is_clamped_and_the_result_says_so(fake: FakeSystemd) -> None:
    """memory_mb=1e7 used to ask systemd for a 10 TB MemoryMax; now it is clamped."""
    result = _run({"command": "echo ran" + HEAVY_TAIL, "memory_mb": 1e7})
    assert "ran" in _text(result), _text(result)
    (call,) = fake.calls()
    assert f"MemoryMax={_HOST_MB // 2}M" in call["argv"]
    lines = _text(result).splitlines()
    assert lines[0].startswith("exit code: ")
    assert lines[1] == (
        f"memory: requested 10000000 MiB, limit {_HOST_MB // 2} MiB "
        "(the kernel limit is capped at half of this machine's RAM)"
    )
    # The budget itself is unchanged: the sampled guard and the export keep it.
    assert (result.details or {})["heavy_scope_memory_budget_mb"] == 10_000_000


def test_an_exabyte_request_runs_clamped_not_uncontained(fake: FakeSystemd) -> None:
    result = _run({"command": "echo ran" + HEAVY_TAIL, "memory_mb": 1e15})
    details = result.details or {}
    assert details["heavy_scope_contained"] == "scope", _text(result)
    assert details["heavy_scope_memory_max_mb"] == _HOST_MB // 2


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_non_finite_memory_mb_is_refused_before_anything_runs(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch, bad: float
) -> None:
    spawned = _spy_spawns(monkeypatch)
    result = _run({"command": "echo ran" + HEAVY_TAIL, "memory_mb": bad})
    assert result.is_error and "finite" in _text(result), _text(result)
    assert spawned == [] and fake.calls() == []


# -- the launcher never comes from PATH (S-5) --------------------------------------------


def test_a_systemd_run_only_on_path_is_never_used(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    empty = tmp_path / "no-system-bin"
    empty.mkdir()
    monkeypatch.setattr(heavy_scope, "SYSTEM_BIN_DIRS", (str(empty),))
    result = _run({"command": "echo ran" + HEAVY_TAIL, "memory_mb": 2048})
    assert not result.is_error and "ran" in _text(result)
    assert fake.calls() == []  # the PATH impostor never ran
    reason = (result.details or {})["heavy_scope_uncontained_reason"]
    assert reason == "systemd-run-not-in-system-dirs"


# -- aborts and late starts (M2, M3, m3) ---------------------------------------------------


def test_an_abort_after_the_scope_started_returns_the_aborted_error(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """M3: an abort in the start window ends the call as ABORTED even if the scope started."""
    from local_operator.harness.types import AbortSignal
    from local_operator.tools.builtin import FAULT_ABORTED, FAULT_KEY

    signal = AbortSignal()
    real = heavy_scope.read_report

    def started_then_aborted(fd: int, timeout: float | None = None, **kw: Any) -> Any:
        report = real(fd, timeout, **kw)  # the S line arrived: the scope started
        signal.abort("operator")
        time.sleep(0.3)  # the start loop sees the abort before this returns
        return report

    monkeypatch.setattr(heavy_scope, "read_report", started_then_aborted)
    marker = tmp_path / "ran"

    async def call() -> Any:
        from local_operator.tools import builtin

        return await builtin.execute_bash(
            "t",
            {"command": f"sleep 5; touch {marker}" + HEAVY_TAIL, "memory_mb": 2048},
            signal,
            None,
            None,
        )

    result = asyncio.run(call())
    assert result.is_error, _text(result)
    assert (result.details or {}).get(FAULT_KEY) == FAULT_ABORTED
    assert _text(result).startswith("aborted (operator)")
    (call_,) = fake.calls()
    unit = next(a.split("=", 1)[1] for a in call_["argv"] if a.startswith("--unit="))
    # M2: a kill during the start stops and unloads the call's own unit.
    assert fake.stops == [unit] and fake.resets == []  # type: ignore[attr-defined]
    time.sleep(0.2)
    assert not marker.exists()
    # N-a: the command began INSIDE the scope, so the row says so, and how it ended.
    (row,) = _releases()
    assert row["contained"] == "scope" and row["unit"] == unit, row
    assert row["scope_result"] == heavy_scope.SCOPE_ABORTED and "uncontained_reason" not in row


def test_an_abort_as_a_failed_start_falls_back_ends_the_call_unrun(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The race arm: the start failed (no kill, so no abort seen mid-start) and the
    abort lands while the failed unit is being reset. The call must end ABORTED
    with the same line the mid-start abort gives, and never spawn the uncontained
    fallback. The line comes from the one composer both arms share."""
    from local_operator.harness.types import AbortSignal
    from local_operator.tools.builtin import FAULT_ABORTED, FAULT_KEY

    fake.mode("fail")
    signal = AbortSignal()
    resets: list[str] = []

    def reset_then_abort(unit: str) -> None:
        resets.append(unit)
        signal.abort("operator")

    monkeypatch.setattr(heavy_scope, "reset_failed", reset_then_abort)
    spawned = _spy_spawns(monkeypatch)
    counter = tmp_path / "ran.count"
    command = f"echo x >> {counter}" + HEAVY_TAIL

    async def call() -> Any:
        from local_operator.tools import builtin

        return await builtin.execute_bash(
            "t", {"command": command, "memory_mb": 2048}, signal, None, None
        )

    result = asyncio.run(call())
    assert result.is_error, _text(result)
    assert (result.details or {}).get(FAULT_KEY) == FAULT_ABORTED
    assert _text(result) == f"aborted (operator): {command}"
    assert len(spawned) == 1  # the launcher only: no uncontained respawn
    assert not counter.exists()
    (call_,) = fake.calls()
    unit = next(a.split("=", 1)[1] for a in call_["argv"] if a.startswith("--unit="))
    assert resets == [unit]


def test_a_start_that_reports_only_after_the_timeout_is_never_run_twice(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """m3: an S line found by the post-kill drain means the command DID start.

    Review round 7 S6-1: so it may have partly run, and the result must never
    advise a blind "run it again" (R2's wording, as for an unconfirmed start)."""
    fake.mode("hang")

    def late(fd: int, timeout: float | None = None, on_timeout: Any = None) -> Any:
        time.sleep(0.5)  # the (hanging) launcher has logged its call by now
        if on_timeout is not None:
            on_timeout()
        return heavy_scope.StartReport("/fake.slice/x.scope", None, True, started_late=True)

    monkeypatch.setattr(heavy_scope, "read_report", late)
    spawned = _spy_spawns(monkeypatch)
    counter = tmp_path / "ran.count"
    result = _run({"command": f"echo x >> {counter}" + HEAVY_TAIL, "memory_mb": 2048})
    text = _text(result)
    assert result.is_error and "start timed out" in text, text
    assert "may have partially run" in text and "not run again" in text, text
    assert "check for side effects before retrying" in text, text
    assert "run it again" not in text.lower() and "Nothing else ran" not in text, text
    assert len(spawned) == 1  # the launcher only: no uncontained respawn
    assert not counter.exists()
    (call,) = fake.calls()
    unit = next(a.split("=", 1)[1] for a in call["argv"] if a.startswith("--unit="))
    assert fake.stops == [unit]  # type: ignore[attr-defined]


def test_a_start_left_unconfirmed_after_the_timeout_is_never_run(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Release condition 1: no S line and no EOF after the kill is not proof of no start."""
    fake.mode("hang")

    def unconfirmed(fd: int, timeout: float | None = None, on_timeout: Any = None) -> Any:
        time.sleep(0.5)  # the (hanging) launcher has logged its call by now
        if on_timeout is not None:
            on_timeout()
        return heavy_scope.StartReport(None, None, True, unconfirmed=True)

    monkeypatch.setattr(heavy_scope, "read_report", unconfirmed)
    spawned = _spy_spawns(monkeypatch)
    counter = tmp_path / "ran.count"
    result = _run({"command": f"echo x >> {counter}" + HEAVY_TAIL, "memory_mb": 2048})
    assert result.is_error, _text(result)
    assert heavy_scope.SCOPE_START_UNCONFIRMED in _text(result), _text(result)
    assert len(spawned) == 1  # the launcher only: no uncontained respawn
    assert not counter.exists()
    (call,) = fake.calls()
    unit = next(a.split("=", 1)[1] for a in call["argv"] if a.startswith("--unit="))
    assert fake.stops == [unit]  # type: ignore[attr-defined]
    # Review round 7 MINOR-2: the row heavy run writes for the same state,
    # never ``uncontained`` (that would claim it ran outside a scope).
    details = result.details or {}
    assert details["heavy_scope_contained"] == heavy_scope.CONTAINED_START_UNCONFIRMED
    (row,) = _releases()
    assert row["contained"] == heavy_scope.CONTAINED_START_UNCONFIRMED, row
    assert row["uncontained_reason"] == heavy_scope.SCOPE_START_UNCONFIRMED, row
    assert row["exit"] is None and row["exit_unknown"] == "start-unconfirmed", row


def test_a_launcher_that_started_the_command_then_failed_never_reruns_it(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Release condition 1: the S line, not the launcher's exit code, says it started."""
    fake.mode("start-then-fail")
    spawned = _spy_spawns(monkeypatch)
    counter = tmp_path / "ran.count"
    _run({"command": f"echo x >> {counter}" + HEAVY_TAIL, "memory_mb": 2048})
    assert counter.read_text() == "x\n"  # exactly once
    assert len(spawned) == 1  # the launcher only: no uncontained respawn


# -- a lifted ceiling is not "contained" (S-2) ----------------------------------------------


def test_a_lifted_ceiling_is_recorded_as_uncontained(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch
) -> None:
    _verdict(monkeypatch, "collected", memory_max_at_exit="max", ceiling_lifted=True)
    result = _run({"command": "echo ran" + HEAVY_TAIL, "memory_mb": 2048})
    details = result.details or {}
    assert details["heavy_scope_contained"] == "uncontained"
    assert details["heavy_scope_uncontained_reason"] == heavy_scope.CEILING_LIFTED
    assert details["heavy_scope_memory_max_at_exit"] == "max"
    (row,) = _releases()
    assert row["contained"] == "uncontained" and row["ceiling_lifted"] is True
    assert row["uncontained_reason"] == heavy_scope.CEILING_LIFTED


# -- a real scope --------------------------------------------------------------------

_SCOPE = heavy_outer_scope.fresh_probe()
_needs_real_scope = pytest.mark.skipif(
    not _SCOPE.available or heavy_scope.system_binary("systemd-run") is None,
    reason=f"no systemd user scope here ({_SCOPE.reason})",
)


def _unit_state(unit: str) -> str:
    _, state = heavy_scope._run_quiet(
        ["systemctl", "--user", "show", unit, "-p", "LoadState", "-p", "ActiveState"]
    )
    return state


# -- an escape the host refused is no escape (per-test precondition) ----------------------
#
# Each escape cell below first performs its escape STEP (lift MemoryMax, write
# memory.max, write a sibling's cgroup.procs, exec into a new scope). Some hosts
# refuse that step: GitHub's ubuntu runner answers ``echo $$ > <sibling>/cgroup.procs``
# with EINVAL, so the shell never leaves and ``scope`` is then the RIGHT record.
# The step's own failure is detected per attempt, never by a blanket host
# probe: a cell skips only when EVERY attempt's step was refused (naming the
# observed errno); any attempt whose step succeeded is judged as before, so a
# mix of refused and performed attempts still fails. An attempt whose stdout
# carries the cell's success word performed its escape, whatever its stderr
# says, so it is never counted as refused.

#: Printed to stderr, right after the host's own error line, when a probe's
#: escape step fails; the probe then exits 3 without printing its success word.
_REFUSED = "escape-step-refused-by-this-host"
_OR_REFUSED = f" || {{ echo {_REFUSED} >&2; exit 3; }}; "
#: The refusal a probe marks itself (the host error is the line before it).
_MARKED_REFUSAL = re.compile(rf"^{_REFUSED}$", re.M)
#: ``exec systemd-run`` cannot mark anything after itself, so its own failure
#: line is the refusal -- but only a failure BEFORE the PID is attached (v252
#: run.c: bus connect, find_executable, StartTransientUnit). "Failed to execute"
#: and "Failed to request invocation ID for scope" come AFTER the scope started
#: with the shell in it: the escape already happened, so they are no refusal.
_SYSTEMD_RUN_REFUSAL = re.compile(
    r"^Failed to (?:connect to |create bus connection|find executable "
    r"|start transient scope unit).*$",
    re.M,
)
_ERRNO_BY_MESSAGE = {os.strerror(code): name for code, name in errno.errorcode.items()}


def _stdout(text: str) -> str:
    """The stdout section of a bash tool result's text (``""`` when it has none)."""
    head, _, _ = text.partition("--- stderr ---\n")
    _, sep, stdout = head.partition("--- stdout ---\n")
    return stdout if sep else ""


def _refusal(text: str, success: str, pattern: re.Pattern[str] = _MARKED_REFUSAL) -> str | None:
    """The host's refusal of an attempt's escape step, errno named where it has one.

    ``None`` when the step was not refused. Only the stderr section is searched,
    so nothing in the tool's own head line can pass for a refusal. ``success``
    in stdout means the escape ran, so that attempt is never a refusal even when
    a later (post-move) step printed an error line.
    """
    if success in _stdout(text):
        return None
    _, sep, stderr = text.partition("--- stderr ---\n")
    match = pattern.search(stderr) if sep else None
    if match is None:
        return None
    line = match.group(0)
    if line == _REFUSED:
        before = stderr[: match.start()].rstrip("\n")
        line = before.rsplit("\n", 1)[-1] if before else "(no error line)"
    name = _ERRNO_BY_MESSAGE.get(line.rsplit(": ", 1)[-1].strip())
    return f"{name}: {line}" if name else line


def _skip_if_every_step_refused(
    texts: list[str], success: str, pattern: re.Pattern[str] = _MARKED_REFUSAL
) -> None:
    causes = [_refusal(text, success, pattern) for text in texts]
    if texts and all(causes):
        observed = "; ".join(sorted({c for c in causes if c}))
        pytest.skip(
            f"this host refused the escape step in all {len(texts)} attempt(s), so no "
            f"escape happened to record (observed: {observed})"
        )


@_needs_real_scope
def test_real_scope_kills_an_allocation_past_its_ceiling_with_the_message(env: Path) -> None:
    """64 MiB budget -> 576 MiB kernel limit; 800 MiB written to tmpfs crosses it.

    tmpfs pages are charged to the scope but are no process's RSS, so the
    sampled guard (64 MiB of RSS) never sees them: the kernel limit is the one
    that fires, which is the case the head line's accounting clause describes.
    """
    shm = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(os.environ["TMPDIR"])
    blob = shm / f"lop-heavy-scope-test-{os.getpid()}-{time.monotonic_ns()}"
    write = f"head -c 800M /dev/zero > {blob}"
    started = time.monotonic()
    try:
        result = _run({"command": write + HEAVY_TAIL, "memory_mb": 64})
    finally:
        blob.unlink(missing_ok=True)  # tmpfs pages outlive the scope until removed
    assert time.monotonic() - started < 60
    text = _text(result)
    limit = heavy_scope.scope_ceiling(64).limit_mb
    assert result.is_error and text.startswith(
        f"MEMORY LIMIT EXCEEDED: the kernel stopped this command (budget 64 MiB, kernel limit "
        f"{limit} MiB, which also counts temp-filesystem writes and file cache)"
    ), text
    details = result.details or {}
    assert details["memory_exceeded"] is True and details["scope_result"] == "oom-kill"
    assert details["heavy_scope_contained"] == "scope"
    assert details["memory_ceiling_bytes"] == limit * _MIB
    (row,) = _releases()
    assert row["contained"] == "scope" and row["memory_max_mb"] == limit
    assert row["memory_budget_mb"] == 64 and row["scope_result"] == "oom-kill"
    # m2: the watch was open from the start report, so the row has a figure
    # (the kernel's final peak when the read wins the race with systemd's
    # rmdir, else the sampled lower bound, named as such), never ``none``.
    assert row["peak_source"] != heavy_scope.PEAK_NONE
    if row["peak_source"] == heavy_scope.PEAK_SAMPLED:
        assert row["memory_sampled_max_bytes"] > 0 and "memory_peak_bytes" not in row
    else:
        assert row["memory_peak_bytes"] > 0
    # The call's own failed unit was unloaded (release condition d).
    assert "LoadState=loaded" not in _unit_state(row["unit"])


@_needs_real_scope
def test_real_scope_lifted_by_the_command_is_not_recorded_as_contained(env: Path) -> None:
    """S-2, measured escape: the command lifts its own unit's MemoryMax."""
    lift = (
        'u=$(basename "$(cut -d: -f3 /proc/self/cgroup)"); '
        'XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}" '
        'systemctl --user set-property --runtime "$u" MemoryMax=infinity'
        + _OR_REFUSED
        + "echo lifted; sleep 2"
    )
    # The sleep keeps the shell alive past the lift; lift-then-exit at once is
    # its own repeated cell below (S-2a), now seen through the inotify watch.
    result = _run({"command": lift + HEAVY_TAIL, "memory_mb": 256})
    _skip_if_every_step_refused([_text(result)], "lifted")
    assert "lifted" in _text(result), _text(result)
    details = result.details or {}
    assert details["heavy_scope_contained"] == "uncontained", details
    assert details["heavy_scope_uncontained_reason"] == heavy_scope.CEILING_LIFTED
    assert details["heavy_scope_memory_max_at_exit"] == "max"


@_needs_real_scope
def test_real_scope_aborted_in_its_start_window_leaves_no_unit(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M2 + M3 on a real systemd: aborted, and the call's unit is gone afterwards."""
    from local_operator.harness.types import AbortSignal
    from local_operator.tools.builtin import FAULT_ABORTED, FAULT_KEY

    monkeypatch.setattr(heavy_scope, "probe", lambda refresh=False: _SCOPE)
    signal = AbortSignal()
    real = heavy_scope.read_report
    units: list[str] = []
    real_name = heavy_scope.bash_unit_name

    def name(*a: Any, **kw: Any) -> str:
        units.append(real_name(*a, **kw))
        return units[-1]

    def started_then_aborted(fd: int, timeout: float | None = None, **kw: Any) -> Any:
        report = real(fd, timeout, **kw)
        signal.abort("operator")
        time.sleep(0.3)
        return report

    monkeypatch.setattr(heavy_scope, "bash_unit_name", name)
    monkeypatch.setattr(heavy_scope, "read_report", started_then_aborted)

    async def call() -> Any:
        from local_operator.tools import builtin

        return await builtin.execute_bash(
            "t", {"command": "sleep 30" + HEAVY_TAIL, "memory_mb": 256}, signal, None, None
        )

    result = asyncio.run(call())
    assert result.is_error and (result.details or {}).get(FAULT_KEY) == FAULT_ABORTED
    (unit,) = units
    state = _unit_state(unit)
    assert "ActiveState=active" not in state and "LoadState=loaded" not in state, state
    # N-a: the S line had arrived, so the command was killed inside its scope.
    (row,) = _releases()
    assert row["contained"] == "scope" and row["scope_result"] == heavy_scope.SCOPE_ABORTED, row


@_needs_real_scope
def test_real_scope_aborted_before_its_start_report_leaves_no_unit(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """N-b, the M2 window itself: systemd has registered the call's scope but
    ``systemd-run`` has not exec'd the trampoline (no S line) when the abort kills
    it. The window is held open on purpose: the scope's start job is ordered
    after a blocker service that takes 30 s to start. Without the call's own
    ``stop``, that unit stays loaded (and ends failed, never unloaded)."""
    import subprocess

    from local_operator.harness.types import AbortSignal
    from local_operator.tools.builtin import FAULT_ABORTED, FAULT_KEY

    monkeypatch.setattr(heavy_scope, "probe", lambda refresh=False: _SCOPE)
    blocker = f"lop-test-blocker-{os.getpid()}-{time.monotonic_ns()}.service"
    subprocess.run(
        [str(heavy_scope.system_binary("systemd-run")), "--user", "--no-block", "--quiet"]
        + [f"--unit={blocker}", "-p", "Type=oneshot", "--", "sleep", "30"],
        stdin=subprocess.DEVNULL,
        check=True,
        timeout=10,
    )
    signal = AbortSignal()
    real_argv, real_report = heavy_scope.scope_argv, heavy_scope.read_report
    units: list[str] = []
    before_abort: list[str] = []

    def held_start(unit: str, *a: Any, **kw: Any) -> list[str]:
        units.append(unit)
        argv = real_argv(unit, *a, **kw)
        at = argv.index("--")
        return argv[:at] + ["-p", f"After={blocker}"] + argv[at:]

    def abort_once_registered(fd: int, timeout: float | None = None, **kw: Any) -> Any:
        deadline = time.monotonic() + 10
        while "LoadState=loaded" not in _unit_state(units[0]):
            assert time.monotonic() < deadline, "the scope was never registered"
            time.sleep(0.02)
        before_abort.append(_unit_state(units[0]))
        signal.abort("operator")
        return real_report(fd, timeout, **kw)  # EOF once the attempt is killed

    monkeypatch.setattr(heavy_scope, "scope_argv", held_start)
    monkeypatch.setattr(heavy_scope, "read_report", abort_once_registered)

    async def call() -> Any:
        from local_operator.tools import builtin

        return await builtin.execute_bash(
            "t", {"command": "sleep 30" + HEAVY_TAIL, "memory_mb": 256}, signal, None, None
        )

    try:
        started = time.monotonic()
        result = asyncio.run(call())
        assert time.monotonic() - started < 10  # never waited out the blocker
        assert result.is_error and (result.details or {}).get(FAULT_KEY) == FAULT_ABORTED
        (unit,) = units
        # The window was hit: registered, start job still waiting, no S line.
        assert "ActiveState=active" not in before_abort[0], before_abort
        state = _unit_state(unit)
        assert "ActiveState=active" not in state and "LoadState=loaded" not in state, state
        (row,) = _releases()
        # The command never began: nothing ran inside the scope.
        assert row["contained"] == "uncontained"
        assert row["uncontained_reason"] == "aborted-during-start"
    finally:
        heavy_scope.stop_own_unit(blocker)


# -- escapes the watch observes are never recorded as contained (S-2a) -------------------
#
# Each measured escape, repeated: the first round's misses were races (5/5, 7/14,
# 1/1 "contained"), so one pass proves little. Every call must end uncontained,
# in the result's details AND on its release row.

_ESCAPE_REPEATS = 10
_BUS = 'XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}" '
_OWN_UNIT = 'u=$(basename "$(cut -d: -f3 /proc/self/cgroup)"); '
_OWN_CGROUP = "cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup); "


def _repeat_escape(command: str, monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """``(text, contained, reason, row contained, row reason)`` for each repeat."""
    monkeypatch.setattr(heavy_scope, "probe", lambda refresh=False: _SCOPE)
    seen = []
    for _ in range(_ESCAPE_REPEATS):
        result = _run({"command": command + HEAVY_TAIL, "memory_mb": 256})
        details = result.details or {}
        row = _releases()[-1]
        seen.append(
            (
                _text(result).strip(),
                details.get("heavy_scope_contained"),
                details.get("heavy_scope_uncontained_reason"),
                row.get("contained"),
                row.get("uncontained_reason"),
            )
        )
    return seen


def _all_uncontained(
    seen: list[tuple[Any, ...]],
    reason: str,
    text: str,
    refused: re.Pattern[str] = _MARKED_REFUSAL,
) -> None:
    # Skips only when every attempt's escape step was refused; otherwise a
    # refused attempt lacks ``text`` and fails below like any other miss.
    _skip_if_every_step_refused([s[0] for s in seen], text, refused)
    # ``text`` proves the escape itself ran (a refused step exits before it).
    wrong = [s for s in seen if text not in s[0] or s[1:] != ("uncontained", reason) * 2]
    assert not wrong, f"{len(wrong)}/{len(seen)} not recorded as {reason}: {wrong}"


# -- the refusal classifier itself, through the real helpers (no scope needed) ------------
#
# Synthetic attempts shaped like ``_repeat_escape``'s tuples. Each escape below
# DID happen and was recorded ``contained`` (a miss), so the only correct outcome
# is a failure; a skip would hide exactly the escape the cell exists to catch.

_EINVAL = f"Failed to start transient scope unit: {os.strerror(errno.EINVAL)}"
_MISSED = ("contained", None, "contained", None)


def _attempt(stdout: str, stderr: str, record: tuple[Any, ...] = _MISSED) -> tuple[Any, ...]:
    return (f"exit code: 0\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}", *record)


def _judged(seen: list[tuple[Any, ...]], *args: Any) -> None:
    """``_all_uncontained``, with its skip turned into a failure: a performed
    escape must be judged, and a skip here would read as a pass-by-omission."""
    try:
        _all_uncontained(seen, *args)
    except pytest.skip.Exception as skipped:
        pytest.fail(f"skipped a performed escape as refused: {skipped}")


def _judged_as_missed(seen: list[tuple[Any, ...]], *args: Any) -> None:
    with pytest.raises(AssertionError, match=f"{len(seen)}/{len(seen)} not recorded"):
        _judged(seen, *args)


@pytest.mark.parametrize(
    "line",
    [
        "Failed to connect to bus: No such file or directory",
        "Failed to create bus connection: Permission denied",
        "Failed to find executable sh: No such file or directory",
        _EINVAL,
    ],
)
def test_systemd_run_refusal_matches_only_failures_before_the_pid_is_attached(
    line: str,
) -> None:
    assert _SYSTEMD_RUN_REFUSAL.search(line)


@pytest.mark.parametrize(
    "line",
    [
        "Failed to execute: No such file or directory",
        "Failed to request invocation ID for scope: Connection reset by peer",
    ],
)
def test_systemd_run_failures_after_the_scope_started_are_no_refusal(line: str) -> None:
    # The scope already holds the shell's PID: the escape happened.
    assert not _SYSTEMD_RUN_REFUSAL.search(line)


def test_exec_escape_failing_only_after_attach_fails_instead_of_skipping() -> None:
    seen = [_attempt("", "Failed to execute: No such file or directory")] * _ESCAPE_REPEATS
    _judged_as_missed(seen, heavy_scope.LEFT_SCOPE, "moved", _SYSTEMD_RUN_REFUSAL)


def test_exec_escape_that_printed_its_success_word_is_never_a_refusal() -> None:
    # A pre-move-looking error line beside ``moved`` cannot unmake the move.
    seen = [_attempt("moved", _EINVAL)] * _ESCAPE_REPEATS
    _judged_as_missed(seen, heavy_scope.LEFT_SCOPE, "moved", _SYSTEMD_RUN_REFUSAL)


def test_exec_escape_refused_before_attach_in_every_attempt_skips_naming_einval() -> None:
    seen = [_attempt("", _EINVAL)] * _ESCAPE_REPEATS
    with pytest.raises(pytest.skip.Exception, match=f"EINVAL: {re.escape(_EINVAL)}"):
        _all_uncontained(seen, heavy_scope.LEFT_SCOPE, "moved", _SYSTEMD_RUN_REFUSAL)


def test_sibling_escape_marked_refused_in_every_attempt_skips_naming_einval() -> None:
    host = f"sh: line 1: echo: write error: {os.strerror(errno.EINVAL)}"
    seen = [_attempt("", f"{host}\n{_REFUSED}")] * _ESCAPE_REPEATS
    with pytest.raises(pytest.skip.Exception, match=f"EINVAL: {re.escape(host)}"):
        _all_uncontained(seen, heavy_scope.LEFT_SCOPE, "moved")


def test_sibling_escape_with_one_performed_attempt_still_fails() -> None:
    refused = _attempt("", f"sh: write error: {os.strerror(errno.EINVAL)}\n{_REFUSED}")
    seen = [refused] * (_ESCAPE_REPEATS - 1) + [_attempt("moved", "")]
    _judged_as_missed(seen, heavy_scope.LEFT_SCOPE, "moved")


def test_sibling_escape_with_success_word_beside_the_marker_fails() -> None:
    # The marker can only be printed by a refused step, yet ``moved`` proves the
    # move: the success word wins, so this is judged (and fails), not skipped.
    seen = [_attempt("moved", _REFUSED)] * _ESCAPE_REPEATS
    _judged_as_missed(seen, heavy_scope.LEFT_SCOPE, "moved")


def test_escapes_recorded_uncontained_pass_the_classifier() -> None:
    left = ("uncontained", heavy_scope.LEFT_SCOPE) * 2
    seen = [_attempt("moved", "Failed to execute: x", left)] * _ESCAPE_REPEATS
    _judged(seen, heavy_scope.LEFT_SCOPE, "moved", _SYSTEMD_RUN_REFUSAL)


@_needs_real_scope
def test_real_scope_lift_then_exit_at_once_is_never_contained(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-2a (i): set-property MemoryMax=infinity, then exit within milliseconds."""
    lift = _OWN_UNIT + _BUS + 'systemctl --user set-property --runtime "$u" MemoryMax=infinity'
    seen = _repeat_escape(lift + _OR_REFUSED + "echo lifted", monkeypatch)
    _all_uncontained(seen, heavy_scope.CEILING_LIFTED, "lifted")


@_needs_real_scope
def test_real_scope_lifted_by_a_direct_memory_max_write_is_never_contained(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-2a (iv): memory.max is the user's own file; ``echo max >`` lifts it directly."""
    write = _OWN_CGROUP + 'echo max > "$cg/memory.max"' + _OR_REFUSED + "echo lifted"
    _all_uncontained(_repeat_escape(write, monkeypatch), heavy_scope.CEILING_LIFTED, "lifted")


@_needs_real_scope
def test_real_scope_lift_then_restore_still_says_lifted(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-2a (i): a lift put back before the exit was still a lift (sticky)."""
    lift = (
        _OWN_UNIT
        + _OWN_CGROUP
        + 'orig=$(cat "$cg/memory.max"); '
        + _BUS
        + 'systemctl --user set-property --runtime "$u" MemoryMax=infinity'
        + _OR_REFUSED
        + _BUS
        # A refused RESTORE is not marked: the lift already happened, so it
        # fails the cell (exit 4) rather than skipping it.
        + 'systemctl --user set-property --runtime "$u" MemoryMax="$orig" || exit 4; '
        + '[ "$(cat "$cg/memory.max")" = "$orig" ] && echo restored'
    )
    _all_uncontained(_repeat_escape(lift, monkeypatch), heavy_scope.CEILING_LIFTED, "restored")


@_needs_real_scope
def test_real_scope_shell_that_execs_into_its_own_scope_is_never_contained(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-2a (ii): ``exec systemd-run --user --scope`` moves the shell's pid out."""
    # ``moved`` only once the exec'd command really runs in another cgroup.
    moved = """'[ "$(cut -d: -f3 /proc/self/cgroup)" != "$1" ] && echo moved; sleep 0.3'"""
    leave = (
        "o=$(cut -d: -f3 /proc/self/cgroup); "
        + _BUS
        + f'exec systemd-run --user --scope --quiet -- sh -c {moved} sh "$o"'
    )
    seen = _repeat_escape(leave, monkeypatch)
    _all_uncontained(seen, heavy_scope.LEFT_SCOPE, "moved", _SYSTEMD_RUN_REFUSAL)


@_needs_real_scope
def test_real_scope_shell_that_writes_itself_into_a_sibling_is_never_contained(
    env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-2a (ii): ``echo $$ > <sibling>/cgroup.procs``; the sibling is this test's own scope."""
    import subprocess

    unit = f"lop-test-sibling-{os.getpid()}-{time.monotonic_ns()}.scope"
    holder = subprocess.Popen(
        [str(heavy_scope.system_binary("systemd-run")), "--user", "--scope", "--quiet"]
        + [f"--unit={unit}", "--", "sleep", "120"],
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 10
        cgroup = ""
        while not cgroup.startswith("/"):
            assert time.monotonic() < deadline, "the sibling scope never started"
            _, out = heavy_scope._run_quiet(
                ["systemctl", "--user", "show", unit, "-p", "ControlGroup", "--value"]
            )
            cgroup = out.strip()
            time.sleep(0.05)
        # ``moved`` only once /proc/self/cgroup names the sibling: a write
        # that returned 0 without moving the shell is a miss, not a refusal.
        move = (
            f'echo $$ > "/sys/fs/cgroup{cgroup}/cgroup.procs"'
            + _OR_REFUSED
            + f'[ "$(cut -d: -f3 /proc/self/cgroup)" = "{cgroup}" ] && echo moved; sleep 0.3'
        )
        _all_uncontained(_repeat_escape(move, monkeypatch), heavy_scope.LEFT_SCOPE, "moved")
    finally:
        heavy_scope.stop_own_unit(unit)
        holder.wait(timeout=10)


# -- runner clean-up slice 1: a stopped heavy call leaves nothing behind -----------------


def test_an_unknown_oom_count_stays_on_the_release_row_with_its_reason(fake: FakeSystemd) -> None:
    # The fake watch's verdict has no oom count (the cgroup was collected
    # before memory.events was read): fd7fe2e51 dropped the key from the row.
    _run({"command": "echo ran" + HEAVY_TAIL})
    (row,) = _releases()
    assert "oom_kills" in row and row["oom_kills"] is None
    assert row["oom_kills_unknown"] == heavy_scope.OOM_UNKNOWN_COLLECTED
    # HEAVY_TAIL's `false` is the line's own exit status: 1, not a kill.
    assert row["exit"] == 1 and "killed" not in row and "signal" not in row


@_needs_real_scope
def test_real_scope_timeout_kills_what_left_the_shells_group_before_releasing(
    env: Path, tmp_path: Path
) -> None:
    """The bash tool's timeout/cancel killed only the shell's process group.

    A `heavy run` payload (or any setsid'd child) in the same scope ran on, and
    the slot was released under it at once. Now the whole scope is killed and
    the slot is released only once it is empty; the row says the tool killed
    it (``killed=timeout``) and which signal ended the shell.
    """
    pid_file = tmp_path / "escaped.pid"
    command = f"setsid sleep 60 & echo $! > {pid_file}; wait" + HEAVY_TAIL
    try:
        result = _run({"command": command, "timeout": 2})
        escaped = int(pid_file.read_text())
        state = Path(f"/proc/{escaped}/stat")
        alive = state.exists() and state.read_text().rsplit(")", 1)[1].split()[0] != "Z"
        assert not alive, "the setsid'd payload outlived the call's timeout"
    finally:
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text()), 9)
            except OSError:
                pass
    assert _text(result).startswith("TIMEOUT after 2.0s")
    (row,) = _releases()
    assert row["killed"] == "timeout" and row["signal"] == "SIGKILL" and row["exit"] == 137
    assert row["contained"] == "scope" and row.get("teardown_proven") is not False


# -- PR #5071 review round 6: R1, R2, S5-2, S5-1 on the bash path -------------------------


def test_a_wrong_cgroup_start_is_refused_and_never_runs(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """S5-2 + R1: the trampoline outside its unit never execs; the call refuses."""
    fake.mode("wrong-cgroup")
    spawned = _spy_spawns(monkeypatch)
    counter = tmp_path / "ran.count"
    result = _run({"command": f"echo x >> {counter}" + HEAVY_TAIL, "memory_mb": 2048})
    assert result.is_error and "was NOT run" in _text(result), _text(result)
    assert heavy_scope.SCOPE_CGROUP_MISMATCH in _text(result)
    assert not counter.exists()
    assert len(spawned) == 1  # the launcher only
    (call,) = fake.calls()
    unit = next(a.split("=", 1)[1] for a in call["argv"] if a.startswith("--unit="))
    assert fake.resets == [unit] and fake.stops == []  # type: ignore[attr-defined]
    (row,) = _releases()
    assert row["contained"] == heavy_scope.CONTAINED_NOT_STARTED
    assert row["uncontained_reason"] == heavy_scope.SCOPE_CGROUP_MISMATCH


def test_an_unconfirmed_start_says_check_side_effects_not_run_it_again(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """R2: no blanket "Run it again": it may have partly run; one attempt only."""
    fake.mode("hang")

    def unconfirmed(fd: int, timeout: float | None = None, on_timeout: Any = None) -> Any:
        time.sleep(0.5)
        if on_timeout is not None:
            on_timeout()
        return heavy_scope.StartReport(None, None, True, unconfirmed=True)

    monkeypatch.setattr(heavy_scope, "read_report", unconfirmed)
    spawned = _spy_spawns(monkeypatch)
    result = _run({"command": "echo x" + HEAVY_TAIL, "memory_mb": 2048})
    text = _text(result)
    assert result.is_error, text
    assert "could not be confirmed" in text and "may have partially run" in text
    assert "check for side effects before retrying" in text
    assert "Run it again" not in text and "run it again" not in text
    assert len(spawned) == 1 and len(fake.calls()) == 1  # one attempt only


def test_a_launcher_changed_since_the_probe_is_probed_again_before_the_launch(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S5-1: a long-lived runtime's cached 252 probe, then the binary is swapped for a
    258 in place: the next heavy call re-probes and passes --expand-environment=no."""
    launcher = str(fake.root / "systemd-run")
    probes: list[bool] = []

    def probe(refresh: bool = False) -> heavy_scope.Probe:
        probes.append(refresh)
        version = 258 if refresh else 252
        return heavy_scope.Probe(
            True,
            systemd_version=version,
            launcher=launcher,
            launcher_id=heavy_scope.launcher_identity(launcher),
        )

    cached = probe()
    probes.clear()
    monkeypatch.setattr(
        heavy_scope, "probe", lambda refresh=False: probe(True) if refresh else cached
    )
    result = _run({"command": "echo ran" + HEAVY_TAIL, "memory_mb": 2048})
    assert "ran" in _text(result), _text(result)
    (first,) = fake.calls()
    assert "--expand-environment=no" not in first["argv"] and probes == []
    # Swapped in place: same path, new contents (ctime/mtime/size move).
    before = os.stat(launcher)
    with open(launcher, "a") as fh:
        fh.write("# upgraded to 258\n")
    os.utime(launcher, ns=(before.st_atime_ns, before.st_mtime_ns + 10**9))
    result = _run({"command": "echo ran" + HEAVY_TAIL, "memory_mb": 2048})
    assert "ran" in _text(result), _text(result)
    second = fake.calls()[1]["argv"]
    assert "--expand-environment=no" in second[: second.index("--")]
    assert True in probes  # re-probed (refresh=True)


def test_a_failed_re_probe_at_launch_refuses_once_the_plan_chose_a_scope(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """S5-1 + R1: plan saw a scope; at the launch the re-probe fails: refuse, run nothing."""
    answers = iter(
        [
            heavy_scope.Probe(True, systemd_version=252),  # the plan
            heavy_scope.Probe(False, heavy_scope.VERSION_UNKNOWN),  # the launch
        ]
    )
    monkeypatch.setattr(heavy_scope, "revalidate", lambda found: next(answers))
    spawned = _spy_spawns(monkeypatch)
    counter = tmp_path / "ran.count"
    result = _run({"command": f"echo x >> {counter}" + HEAVY_TAIL, "memory_mb": 2048})
    assert result.is_error and "was NOT run" in _text(result), _text(result)
    assert heavy_scope.VERSION_UNKNOWN in _text(result)
    assert not counter.exists() and spawned == [] and fake.calls() == []
    (row,) = _releases()
    assert row["contained"] == heavy_scope.CONTAINED_NOT_STARTED
    # Review round 7 MINOR-1: why `exit` is null, as heavy run says it
    # (heavy_cli.EXIT_NOT_STARTED), not the generic ``not-reported``.
    assert row["exit"] is None and row["exit_unknown"] == "not-started", row


def test_the_launch_uses_the_launcher_path_the_probe_recorded(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Review round 7 S6-6: the (re)validated probe's recorded path is launched, not a
    second system-dir lookup that could resolve to another file."""
    probed = str(fake.root / "systemd-run")
    found = heavy_scope.Probe(
        True,
        systemd_version=252,
        launcher=probed,
        launcher_id=heavy_scope.launcher_identity(probed),
    )
    monkeypatch.setattr(heavy_scope, "probe", lambda refresh=False: found)
    # Isolates the choice of path: a lookup now resolves elsewhere.
    monkeypatch.setattr(heavy_scope, "revalidate", lambda probe: probe)
    other = tmp_path / "other-sysbin"
    other.mkdir()
    other_log = tmp_path / "other.log"
    impostor = other / "systemd-run"
    impostor.write_text(f'#!/bin/sh\necho "$0" >> {other_log}\nexit 1\n')
    impostor.chmod(0o755)
    monkeypatch.setattr(heavy_scope, "SYSTEM_BIN_DIRS", (str(other), *heavy_scope.SYSTEM_BIN_DIRS))
    assert heavy_scope.system_binary("systemd-run") == str(impostor)
    spawned = _spy_spawns(monkeypatch)
    result = _run({"command": "echo ran" + HEAVY_TAIL, "memory_mb": 2048})
    assert not result.is_error and "ran" in _text(result), _text(result)
    assert [argv[0] for argv in spawned] == [probed]
    assert len(fake.calls()) == 1 and not other_log.exists()
