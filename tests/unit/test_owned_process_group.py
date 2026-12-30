"""Tests for gentle POSIX scheduling priority (nice) on agent tool process groups."""

from __future__ import annotations

import asyncio
import errno
import logging
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator import owned_process_group
from local_operator.harness.jobs import AsyncJobManager, BashScopeReceipt
from local_operator.harness.types import ToolContext
from local_operator.tools import builtin, scoped_bash

_POSIX_ONLY = pytest.mark.skipif(
    os.name != "posix" or not hasattr(os, "setpriority") or not hasattr(os, "getpriority"),
    reason="POSIX setpriority/getpriority required",
)


class TestToolNiceValue:
    def test_defaults_to_5_when_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(owned_process_group.TOOL_NICE_ENV, raising=False)
        assert owned_process_group.tool_nice_value() == 5

    @pytest.mark.parametrize("raw", ["", "   ", "0", "-0", "off", "OFF", " False ", "no", "NO"])
    def test_disable_values_return_zero(self, monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
        monkeypatch.setenv(owned_process_group.TOOL_NICE_ENV, raw)
        assert owned_process_group.tool_nice_value() == 0

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("1", 1),
            ("5", 5),
            ("10", 10),
            ("+7", 7),
            (" 12 ", 12),
            ("19", 19),
            ("-1", 0),
            ("-15", 0),
            ("20", 19),
            ("99", 19),
        ],
    )
    def test_parses_and_clamps_integers(
        self, monkeypatch: pytest.MonkeyPatch, raw: str, expected: int
    ) -> None:
        monkeypatch.setenv(owned_process_group.TOOL_NICE_ENV, raw)
        assert owned_process_group.tool_nice_value() == expected

    @pytest.mark.parametrize("raw", ["abc", "5.5", "on", "yes"])
    def test_invalid_values_fall_back_to_default_with_debug_log(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        raw: str,
    ) -> None:
        monkeypatch.setenv(owned_process_group.TOOL_NICE_ENV, raw)
        with caplog.at_level(logging.DEBUG, logger=owned_process_group.__name__):
            assert owned_process_group.tool_nice_value() == owned_process_group.DEFAULT_TOOL_NICE
        assert any(owned_process_group.TOOL_NICE_ENV in rec.message for rec in caplog.records)


class TestApplyToolNiceUnit:
    def test_returns_false_on_non_posix(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[tuple[int, int, int]] = []
        fake_os = SimpleNamespace(
            name="nt",
            environ={},
            getpid=lambda: 1000,
            setpriority=lambda which, who, prio: calls.append((which, who, prio)),
            PRIO_PGRP=1,
            PRIO_PROCESS=0,
        )
        monkeypatch.setattr(owned_process_group, "os", fake_os)
        assert owned_process_group.apply_tool_nice(4242) is False
        assert calls == []

    def test_returns_false_when_setpriority_unavailable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_os = SimpleNamespace(name="posix", environ={}, getpid=lambda: 1000)
        monkeypatch.setattr(owned_process_group, "os", fake_os)
        assert owned_process_group.apply_tool_nice(4242) is False

    def test_disabled_env_is_noop(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[tuple[int, int, int]] = []
        fake_os = SimpleNamespace(
            name="posix",
            environ={owned_process_group.TOOL_NICE_ENV: "0"},
            getpid=lambda: 1000,
            getpgrp=lambda: 1000,
            setpriority=lambda which, who, prio: calls.append((which, who, prio)),
            PRIO_PGRP=1,
            PRIO_PROCESS=0,
        )
        monkeypatch.setattr(owned_process_group, "os", fake_os)
        assert owned_process_group.apply_tool_nice(4242) is False
        assert calls == []

    @pytest.mark.parametrize("bad_pid", [0, -1, -42, 1, False, True, 1000, 2000])
    def test_refuses_excluded_pids_and_self_group(
        self, monkeypatch: pytest.MonkeyPatch, bad_pid: int
    ) -> None:
        calls: list[tuple[int, int, int]] = []
        fake_os = SimpleNamespace(
            name="posix",
            environ={},
            getpid=lambda: 1000,
            getpgrp=lambda: 2000,
            setpriority=lambda which, who, prio: calls.append((which, who, prio)),
            PRIO_PGRP=1,
            PRIO_PROCESS=0,
        )
        monkeypatch.setattr(owned_process_group, "os", fake_os)
        assert owned_process_group.apply_tool_nice(bad_pid) is False
        assert calls == []

    def test_prefers_prio_pgrp(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[tuple[int, int, int]] = []
        fake_os = SimpleNamespace(
            name="posix",
            environ={owned_process_group.TOOL_NICE_ENV: "7"},
            getpid=lambda: 1000,
            getpgrp=lambda: 1000,
            setpriority=lambda which, who, prio: calls.append((which, who, prio)),
            PRIO_PGRP=1,
            PRIO_PROCESS=0,
        )
        monkeypatch.setattr(owned_process_group, "os", fake_os)
        assert owned_process_group.apply_tool_nice(4242) is True
        assert calls == [(1, 4242, 7)]

    @pytest.mark.parametrize(
        "first_error",
        [
            ProcessLookupError(errno.ESRCH, "no such process group"),
            PermissionError(errno.EPERM, "permission denied"),
            ProcessLookupError("no errno set"),
            PermissionError("no errno set"),
        ],
    )
    def test_falls_back_to_prio_process_on_esrch_or_eperm(
        self, monkeypatch: pytest.MonkeyPatch, first_error: OSError
    ) -> None:
        calls: list[tuple[int, int, int]] = []

        def fake_setpriority(which: int, who: int, prio: int) -> None:
            calls.append((which, who, prio))
            if which == 1:
                raise first_error

        fake_os = SimpleNamespace(
            name="posix",
            environ={},
            getpid=lambda: 1000,
            getpgrp=lambda: 1000,
            setpriority=fake_setpriority,
            PRIO_PGRP=1,
            PRIO_PROCESS=0,
        )
        monkeypatch.setattr(owned_process_group, "os", fake_os)
        assert owned_process_group.apply_tool_nice(4242) is True
        assert calls == [(1, 4242, 5), (0, 4242, 5)]

    @pytest.mark.parametrize(
        "err",
        [
            ProcessLookupError(errno.ESRCH, "gone"),
            PermissionError(errno.EPERM, "sandbox"),
        ],
    )
    def test_swallows_oserror_when_both_pgrp_and_process_fail(
        self, monkeypatch: pytest.MonkeyPatch, err: OSError
    ) -> None:
        calls: list[tuple[int, int, int]] = []

        def fake_setpriority(which: int, who: int, prio: int) -> None:
            calls.append((which, who, prio))
            raise err

        fake_os = SimpleNamespace(
            name="posix",
            environ={},
            getpid=lambda: 1000,
            getpgrp=lambda: 1000,
            setpriority=fake_setpriority,
            PRIO_PGRP=1,
            PRIO_PROCESS=0,
        )
        monkeypatch.setattr(owned_process_group, "os", fake_os)
        assert owned_process_group.apply_tool_nice(4242) is False
        assert calls == [(1, 4242, 5), (0, 4242, 5)]

    def test_non_esrch_eperm_oserror_does_not_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[int, int, int]] = []

        def fake_setpriority(which: int, who: int, prio: int) -> None:
            calls.append((which, who, prio))
            raise OSError(errno.EINVAL, "invalid")

        fake_os = SimpleNamespace(
            name="posix",
            environ={},
            getpid=lambda: 1000,
            getpgrp=lambda: 1000,
            setpriority=fake_setpriority,
            PRIO_PGRP=1,
            PRIO_PROCESS=0,
        )
        monkeypatch.setattr(owned_process_group, "os", fake_os)
        assert owned_process_group.apply_tool_nice(4242) is False
        assert calls == [(1, 4242, 5)]


@_POSIX_ONLY
class TestApplyToolNiceRealSubprocess:
    def test_sets_process_group_priority_and_grandchild_inherits(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base_nice = os.getpriority(os.PRIO_PROCESS, 0)
        target_nice = max(5, min(19, base_nice + 5)) if base_nice >= 5 else 5
        if target_nice == 5:
            monkeypatch.delenv(owned_process_group.TOOL_NICE_ENV, raising=False)
        else:
            monkeypatch.setenv(owned_process_group.TOOL_NICE_ENV, str(target_nice))

        child_code = (
            "import os, subprocess, sys\n"
            "sys.stdin.read(1)\n"
            "print(os.getpriority(os.PRIO_PROCESS, 0), flush=True)\n"
            "subprocess.run(\n"
            "    [sys.executable, '-c', 'import os; print(os.getpriority(os.PRIO_PROCESS, 0))'],\n"
            "    check=True,\n"
            ")\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", child_code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            applied = owned_process_group.apply_tool_nice(proc.pid)
            assert applied is True
            observed_from_parent = os.getpriority(os.PRIO_PROCESS, proc.pid)
            assert observed_from_parent >= target_nice
            out, err = proc.communicate("g\n", timeout=10)
            assert proc.returncode == 0, err
            lines = [int(line) for line in out.strip().splitlines()]
            assert len(lines) == 2
            child_nice, grandchild_nice = lines
            assert child_nice >= target_nice
            assert grandchild_nice >= target_nice
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    def test_disabled_env_leaves_child_priority_unchanged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base_nice = os.getpriority(os.PRIO_PROCESS, 0)
        monkeypatch.setenv(owned_process_group.TOOL_NICE_ENV, "0")
        proc = subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stdin.read(1)"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            assert owned_process_group.apply_tool_nice(proc.pid) is False
            assert os.getpriority(os.PRIO_PROCESS, proc.pid) == base_nice
            proc.communicate("x\n", timeout=10)
            assert proc.returncode == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    def test_exited_process_handles_real_esrch_gracefully(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(owned_process_group.TOOL_NICE_ENV, raising=False)
        proc = subprocess.Popen(
            [sys.executable, "-c", "pass"],
            start_new_session=True,
        )
        proc.wait(timeout=10)
        assert owned_process_group.apply_tool_nice(proc.pid) is False

    def test_python_minus_s_bootstrap_still_holds(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        result = subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                (
                    f"import sys; sys.path.insert(0, {str(repo_root)!r}); "
                    "import local_operator.owned_process_group as o; "
                    "print(o.tool_nice_value())"
                ),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            env={k: v for k, v in os.environ.items() if k != owned_process_group.TOOL_NICE_ENV},
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "5"


@_POSIX_ONLY
class TestBashToolAppliesNice:
    @pytest.mark.asyncio
    async def test_execute_bash_applies_nice_without_preexec_fn(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base_nice = os.getpriority(os.PRIO_PROCESS, 0)
        target_nice = max(5, min(19, base_nice + 5)) if base_nice >= 5 else 5
        if target_nice == 5:
            monkeypatch.delenv(owned_process_group.TOOL_NICE_ENV, raising=False)
        else:
            monkeypatch.setenv(owned_process_group.TOOL_NICE_ENV, str(target_nice))
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))

        applied_pids: list[int] = []
        seen_preexec_fn: list[object] = []
        real_apply = owned_process_group.apply_tool_nice
        real_create = asyncio.create_subprocess_exec

        def spy_apply(pid: int) -> bool:
            applied_pids.append(pid)
            return real_apply(pid)

        async def spy_create(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
            seen_preexec_fn.append(kwargs.get("preexec_fn"))
            return await real_create(*args, **kwargs)

        monkeypatch.setattr(owned_process_group, "apply_tool_nice", spy_apply)
        monkeypatch.setattr(asyncio, "create_subprocess_exec", spy_create)

        ctx = ToolContext(cwd=str(tmp_path), session_id="nice-test", jobs=AsyncJobManager())
        # Brief sleep lets parent-side apply_tool_nice land deterministically even
        # under heavy scheduling jitter, and verifies a grandchild inherits nice.
        py = shlex.quote(sys.executable)
        cmd = (
            f"sleep 0.05; {py} -c "
            "\"import os; print('NICE=' + str(os.getpriority(os.PRIO_PROCESS, 0)))\""
        )
        result = await builtin.execute_bash(
            "call-1", {"command": cmd, "memory_mb": 0}, None, None, ctx
        )
        assert not result.is_error, result.text
        assert len(applied_pids) == 1
        assert seen_preexec_fn == [None]
        assert f"NICE={target_nice}" in result.text or any(
            line.startswith("NICE=") and int(line.split("=", 1)[1]) >= target_nice
            for line in result.text.splitlines()
        )

    @pytest.mark.asyncio
    async def test_scoped_bash_lease_applies_nice_before_payload_launch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base_nice = os.getpriority(os.PRIO_PROCESS, 0)
        target_nice = max(5, min(19, base_nice + 5)) if base_nice >= 5 else 5
        if target_nice == 5:
            monkeypatch.delenv(owned_process_group.TOOL_NICE_ENV, raising=False)
        else:
            monkeypatch.setenv(owned_process_group.TOOL_NICE_ENV, str(target_nice))

        lease = scoped_bash.Lease(BashScopeReceipt("scoped-nice-test"))
        proc = await lease.spawn(str(tmp_path), {"start_new_session": True})
        try:
            assert os.getpriority(os.PRIO_PROCESS, proc.pid) >= target_nice
            out_file = tmp_path / "prio.txt"
            payload = [
                sys.executable,
                "-c",
                (
                    "import os, pathlib; "
                    f"pathlib.Path({str(out_file)!r}).write_text("
                    "str(os.getpriority(os.PRIO_PROCESS, 0)))"
                ),
            ]
            await lease.launch(payload, {}, ())
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                lease.poll()
                if lease.receipt.shell_exit is not None:
                    break
                await asyncio.sleep(0.02)
            assert lease.receipt.shell_exit == 0
            assert int(out_file.read_text().strip()) >= target_nice
        finally:
            lease.stop()
            await asyncio.wait_for(proc.wait(), timeout=5)
            lease.close(proc.returncode)
