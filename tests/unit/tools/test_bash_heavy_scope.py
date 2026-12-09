"""HEAVY bash calls run inside a kernel-enforced systemd scope (``heavy_scope``).

Why these cells exist: a heavy bash call took the machine's heavy-job slot but
ran in the runtime's own service cgroup with ``memory.max=max``, so only the
SAMPLED RSS guard stood between a fast allocation and a node-wide OOM. The
call now runs under ``systemd-run --user --scope -p MemoryMax=<budget>`` like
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
import json
import os
import shutil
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
    rest = args[args.index("--") + 1 :]
    if mode == "trampoline":
        os.execv(rest[0], rest)
    unit = next(a.split("=", 1)[1] for a in args if a.startswith("--unit="))
    fd = int(rest[5])
    os.write(fd, ("S/fake.slice/" + unit + "\\n").encode())
    os.close(fd)
    os.execvp(rest[6], rest[6:])
    """)


class FakeSystemd:
    """The fake ``systemd-run`` on PATH, its mode switch and its call log."""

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
    monkeypatch.setattr(heavy_scope, "probe", lambda refresh=False: heavy_scope.Probe(True))
    monkeypatch.setattr(heavy_scope, "SCOPE_START_TIMEOUT_S", 2.0)
    verdicts: list[str] = []

    def verdict(unit: str, cgroup: str) -> heavy_scope.Verdict:
        verdicts.append(unit)
        return heavy_scope.Verdict("collected")

    monkeypatch.setattr(heavy_scope, "verdict", verdict)
    resets: list[str] = []
    monkeypatch.setattr(heavy_scope, "reset_failed", resets.append)
    fake.verdicts = verdicts  # type: ignore[attr-defined]
    fake.resets = resets  # type: ignore[attr-defined]
    return fake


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
    result = _run({"command": command, "memory_mb": 2048})
    assert not result.is_error and "ran" in _text(result), _text(result)
    (call,) = fake.calls()
    argv = call["argv"]
    assert ["-p", "MemoryMax=2048M"] == argv[argv.index("MemoryMax=2048M") - 1 :][:2]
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
    assert details["heavy_scope_memory_max_mb"] == 2048
    (row,) = _releases()
    assert row["contained"] == "scope" and row["unit"] == unit
    assert row["memory_max_mb"] == 2048 and row["scope_result"] == "collected"
    assert fake.verdicts == [unit]  # type: ignore[attr-defined]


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
    (call,) = fake.calls()
    assert f"MemoryMax={mem}M" in call["argv"]
    assert (result.details or {})["heavy_scope_memory_max_mb"] == mem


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
def test_a_scope_that_never_starts_runs_the_command_exactly_once(
    fake: FakeSystemd, tmp_path: Path, mode: str, reason: str
) -> None:
    fake.mode(mode)
    counter = tmp_path / "ran.count"
    result = _run({"command": f"echo x >> {counter}; echo done" + HEAVY_TAIL, "memory_mb": 2048})
    assert not result.is_error and "done" in _text(result), _text(result)
    assert counter.read_text() == "x\n"
    (call,) = fake.calls()
    unit = next(a.split("=", 1)[1] for a in call["argv"] if a.startswith("--unit="))
    assert fake.resets == [unit]  # type: ignore[attr-defined]
    details = result.details or {}
    assert details["heavy_scope_uncontained_reason"] == reason
    (row,) = _releases()
    assert row["contained"] == "uncontained" and row["uncontained_reason"] == reason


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


@pytest.mark.parametrize("policy", ["inherit", "allowlist"])
def test_command_environment_is_byte_identical_with_and_without_the_scope(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch, policy: str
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
    dump = f"{sys.executable} -c 'import os,sys; sys.stdout.write(repr(list(os.environb.items())))'"
    command = dump + HEAVY_TAIL
    try:
        scoped = _run({"command": command, "memory_mb": 2048})
        _set("bash.heavy_jobs.scope", False)
        plain = _run({"command": command, "memory_mb": 2048})
    finally:
        shell_env.reset_policy_cache()
    (call,) = fake.calls()
    # The launcher got the user bus even where the command's env has none.
    assert call["bus"]["XDG_RUNTIME_DIR"] and call["bus"]["DBUS_SESSION_BUS_ADDRESS"]
    assert scoped.details["heavy_scope_uncontained_reason"] == "scope-cgroup-mismatch"
    assert plain.details["heavy_scope_uncontained_reason"] == heavy_scope.OFF_BY_CONFIG

    def environ(result: Any) -> str:
        return _text(result).split("--- stdout ---\n", 1)[1].split("\n", 1)[0]

    assert environ(scoped) == environ(plain)
    names = [name for name, _ in eval(environ(plain))]  # noqa: S307 - our own repr
    if policy == "allowlist":
        assert b"XDG_RUNTIME_DIR" not in names and b"INVOCATION_ID" not in names
    else:
        assert b"XDG_RUNTIME_DIR" in names and b"INVOCATION_ID" in names


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs /proc")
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
    monkeypatch.setattr(
        heavy_scope,
        "verdict",
        lambda unit, cgroup: heavy_scope.Verdict(
            result, oom_kills=1 if result == "oom-kill" else 0, memory_peak_bytes=2048 * _MIB
        ),
    )


def test_a_kernel_kill_heads_the_foreground_result(
    fake: FakeSystemd, monkeypatch: pytest.MonkeyPatch
) -> None:
    _oom(monkeypatch)
    result = _run({"command": "echo partial; exit 137" + HEAVY_TAIL, "memory_mb": 2048})
    text = _text(result)
    assert result.is_error
    assert text.startswith(
        "MEMORY LIMIT EXCEEDED: the kernel stopped this command at its memory limit of "
        "2048 MiB; the exit code (137/143) is that kill; the session is fine. Pass a larger "
        "memory_mb or reduce peak memory."
    ), text
    assert "exit code: 137" in text and "partial" in text
    details = result.details or {}
    assert details["memory_exceeded"] is True
    assert details["memory_ceiling_bytes"] == 2048 * _MIB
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
        assert text.startswith("MEMORY LIMIT EXCEEDED: the kernel stopped this command"), text
        details = job.latest_details or {}
        assert details["memory_exceeded"] is True and details["scope_result"] == "oom-kill"
        assert details["memory_ceiling_bytes"] == 2048 * _MIB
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

    for name in ("probe", "mode", "bash_scope_enabled", "scope_argv", "bash_unit_name", "verdict"):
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


# -- a real scope --------------------------------------------------------------------

_SCOPE = heavy_outer_scope.fresh_probe()


@pytest.mark.skipif(
    not _SCOPE.available or shutil.which("systemd-run") is None,
    reason=f"no systemd user scope here ({_SCOPE.reason})",
)
def test_real_scope_kills_an_allocation_past_its_ceiling_with_the_message(env: Path) -> None:
    """64 MiB scope, 256 MiB allocation: the kernel (or, rarely, the guard) stops it."""
    allocate = (
        f"{sys.executable} -c 'b = bytearray(256 * 1024 * 1024)\n"
        "for i in range(0, len(b), 4096): b[i] = 1'"
    )
    started = time.monotonic()
    result = _run({"command": allocate + HEAVY_TAIL, "memory_mb": 64})
    assert time.monotonic() - started < 60
    text = _text(result)
    assert result.is_error and text.startswith("MEMORY LIMIT EXCEEDED"), text
    details = result.details or {}
    assert details["memory_exceeded"] is True
    assert details["heavy_scope_contained"] == "scope"
    if "scope_result" in details:  # the kernel, not the sampled guard, fired
        assert details["scope_result"] == "oom-kill"
        assert details["memory_ceiling_bytes"] == 64 * _MIB
        assert "the kernel stopped this command at its memory limit of 64 MiB" in text
    (row,) = _releases()
    assert row["contained"] == "scope" and row["memory_max_mb"] == 64
    # The call's own failed unit was unloaded at once (release condition d).
    _, state = heavy_scope._run_quiet(
        ["systemctl", "--user", "show", row["unit"], "-p", "LoadState"]
    )
    assert "LoadState=loaded" not in state, state
