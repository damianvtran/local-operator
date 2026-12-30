"""In-memory Windows + Task Scheduler model for schtasks restart tests.

Simulates the Windows process table, ``cmd.exe`` wrapper vs child Python daemon,
the ``>>`` log handle lock (the #6084 failure shape), ``taskkill``, and the two
PowerShell CIM probes ``supervisors.py`` uses. Everything runs in-process with a
fake clock so tests never sleep and never touch a real process or scheduler.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from local_operator import supervisors


class FakeClock:
    def __init__(self, start: float = 10_000.0) -> None:
        self.t = start

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += max(float(seconds), 0.01)


def _done(
    args: Sequence[str], code: int = 0, out: str = "", err: str = ""
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(list(args), code, out, err)


class FakeWindowsHost:
    """One Windows machine with one scheduled task and a mutable process table."""

    def __init__(
        self,
        *,
        module: str,
        task_name: str,
        port: int | None = None,
        config_dir: Path | None = None,
        log_path: str = r"C:\store\logs\daemon.log",
        uses_log: bool = True,
        windowless: bool = False,
    ) -> None:
        self.module = module
        self.task_name = task_name
        self.port = port
        self.config_dir = config_dir
        self.log_path = log_path
        self.uses_log = uses_log
        self.exe_name = "pythonw.exe" if windowless else "python.exe"

        self.clock = FakeClock()
        self.processes: dict[int, dict[str, Any]] = {}
        self.children_of: dict[int, list[int]] = {}
        self.log_holders: set[int] = set()
        self.tracked_old_pids: set[int] = set()
        self.old_alive_at_run: list[bool] = []

        self.task_registered = True
        self.task_running = False
        self.last_task_result = 0
        self.last_run_time_ms = 1_700_000_000_000
        self.status_word: str | None = None
        self.status_words: tuple[str, str] = ("Running", "Ready")
        self.state_lag_s = 0.0
        self._ended_at: float | None = None
        self.swallow_run = False
        self.swallow_once = False
        self.swallowed_runs = 0
        self.custom_spawn: list[tuple[str, str, bool]] | None = None
        self.last_spawned_worker_pids: list[int] = []
        self.run_mode = "healthy"  # healthy | exit_one | never_starts
        self.unkillable_pids: set[int] = set()
        self.exit_delay_s = 0.0
        self.exit_at: dict[int, float] = {}
        self.old_alive_at_delete: list[bool] = []
        self.end_error_when_idle: tuple[int, str] = (
            1,
            "FEHLER: Der Task wird zurzeit nicht ausgeführt.",
        )
        self.end_rc_override: int | None = None
        self.end_stderr_override = ""
        self.fail_task_info = False
        self.fail_process_query = False
        self.listener_pids: set[int] = set()
        self.listener_query_fails = False
        # Localized German netstat output (ABHÖREN instead of LISTENING).
        self.netstat_stdout = (
            "Aktive Verbindungen\n\n"
            "  Proto  Lokale Adresse         Remoteadresse          Status          PID\n"
            "  TCP    127.0.0.1:4098         0.0.0.0:0              ABHÖREN         500\n"
            "  TCP    127.0.0.1:4099         0.0.0.0:0              ABHÖREN         501\n"
        )

        self.next_pid = 2000
        self.schtasks_calls: list[tuple[str, ...]] = []
        self.taskkill_calls: list[list[str]] = []
        self.windows_commands: list[tuple[str, ...]] = []

    @property
    def schtasks_verbs(self) -> list[str]:
        return [call[0] for call in self.schtasks_calls]

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # raising=False so negative-control runs against pre-fix supervisors.py
        # (which has neither seam) still patch cleanly and exercise the real
        # pre-fix daemon functions against this model.
        monkeypatch.setattr(supervisors, "_on_windows", lambda: True, raising=False)
        monkeypatch.setattr(
            supervisors, "_run_windows_command", self.run_windows_command, raising=False
        )
        monkeypatch.setattr(supervisors, "schtasks", self.schtasks)
        monkeypatch.setattr(time, "sleep", self.clock.sleep)
        monkeypatch.setattr(time, "monotonic", self.clock.now)

    def daemon_cmdline(self, pid: int | None = None) -> str:
        parts = [rf'"C:\Python312\{self.exe_name}"', "-m", self.module]
        if self.port is not None:
            parts += ["--port", str(self.port)]
        if self.config_dir is not None:
            parts += ["--config-dir", f'"{self.config_dir}"']
        return " ".join(parts)

    def wrapper_cmdline(self) -> str:
        return (
            f'C:\\Windows\\System32\\cmd.exe /c set "LOCAL_OPERATOR_CONFIG_DIR=C:\\store" '
            f'&& {self.daemon_cmdline()} >> "{self.log_path}" 2>&1'
        )

    def add_process(
        self,
        pid: int,
        name: str,
        command_line: str,
        *,
        parent: int | None = None,
        holds_log: bool = False,
    ) -> None:
        self.processes[pid] = {
            "ProcessId": pid,
            "ParentProcessId": parent if parent is not None else 1,
            "Name": name,
            "CommandLine": command_line,
        }
        if holds_log:
            self.log_holders.add(pid)

    def add_running_daemon(
        self,
        pid: int = 500,
        cmd_pid: int = 490,
        *,
        session_child: int | None = None,
    ) -> int:
        self.add_process(
            pid,
            self.exe_name,
            self.daemon_cmdline(),
            parent=cmd_pid,
            holds_log=self.uses_log,
        )
        if cmd_pid:
            self.add_process(cmd_pid, "cmd.exe", self.wrapper_cmdline(), parent=4)
        if session_child is not None:
            self.add_process(
                session_child,
                "python.exe",
                r'"C:\Python312\python.exe" -m local_operator.session.runtime --session abc',
                parent=pid,
            )
            self.children_of.setdefault(pid, []).append(session_child)
        self.task_running = True
        self.last_task_result = 0x41301
        self.tracked_old_pids.add(pid)
        return pid

    def live_daemon_pids(self) -> list[int]:
        out = []
        for pid, row in self.processes.items():
            cmd = str(row["CommandLine"])
            name = str(row["Name"])
            if self.module not in cmd or name == "cmd.exe":
                continue
            if self.port is not None and f"--port {self.port}" not in cmd:
                continue
            if self.config_dir is not None and str(self.config_dir) not in cmd:
                continue
            out.append(pid)
        return sorted(out)

    def _reap_exited(self) -> None:
        now = self.clock.now()
        for pid, when in list(self.exit_at.items()):
            if now >= when:
                self.exit_at.pop(pid, None)
                self.processes.pop(pid, None)
                self.log_holders.discard(pid)

    def numeric_state(self) -> int:
        """TASK_STATE int32 (4=Running, 3=Ready), including post-/End lag."""
        if not self.task_registered:
            return 0
        if (
            self._ended_at is not None
            and self.state_lag_s > 0
            and self.clock.now() - self._ended_at < self.state_lag_s
        ):
            return 4
        return 4 if self.task_running else 3

    # -- schtasks seam ------------------------------------------------------

    def schtasks(self, *args: str, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        # When used as a unified `runner=`, non-switch args are full Windows
        # tool argv (PowerShell / taskkill), NOT schtasks switches.
        if args and not args[0].startswith("/"):
            return self.run_windows_command(list(args), timeout=float(kwargs.get("timeout", 20.0)))
        self._reap_exited()
        self.schtasks_calls.append(tuple(args))
        verb = args[0]
        if verb == "/Query":
            if not self.task_registered:
                return _done(
                    args, 1, "", "FEHLER: Die angegebene Datei kann nicht gefunden werden."
                )
            status = (
                self.status_word
                if self.status_word is not None
                else (self.status_words[0] if self.numeric_state() == 4 else self.status_words[1])
            )
            body = '"TaskName","Next Run Time","Status"\n'
            body += f'"\\{self.task_name}","N/A","{status}"\n'
            return _done(args, 0, body, "")
        if verb == "/End":
            if not self.task_registered:
                return _done(args, 1, "", "FEHLER: Die Aufgabe wurde nicht gefunden.")
            if self.end_rc_override is not None:
                return _done(args, self.end_rc_override, "", self.end_stderr_override)
            if not self.task_running:
                code, msg = self.end_error_when_idle
                return _done(args, code, "", msg)
            self.task_running = False
            self._ended_at = self.clock.now()
            # Real schtasks /End stops the tracked cmd.exe wrapper and sets
            # LastTaskResult=SCHED_S_TASK_TERMINATED (0x41306), leaving the
            # child python.exe orphaned and still holding mobile.log open.
            self.last_task_result = 0x41306
            for pid, row in list(self.processes.items()):
                if row["Name"] == "cmd.exe" and self.module in str(row["CommandLine"]):
                    del self.processes[pid]
            return _done(args, 0, "ERFOLGREICH: ... beendet.", "")
        if verb == "/Run":
            if not self.task_registered:
                return _done(args, 1, "", "FEHLER: Aufgabe nicht gefunden.")
            if self.swallow_once:
                self.swallow_once = False
                self.swallowed_runs += 1
                return _done(args, 0, "ERFOLGREICH (IgnoreNew)", "")
            if self.swallow_run or self.numeric_state() == 4:
                # IgnoreNew swallows /Run on a task still marked Running: rc=0,
                # LastRunTime and LastTaskResult unchanged, no process started.
                self.swallowed_runs += 1
                return _done(args, 0, "ERFOLGREICH (bereits ausgefuehrt)", "")
            self.old_alive_at_run.append(bool(self.tracked_old_pids & set(self.processes)))
            self.last_run_time_ms += 1_000
            self._ended_at = None
            if self.run_mode == "exit_one":
                self.last_task_result = 1
                self.task_running = False
                return _done(args, 0)
            if self.run_mode == "never_starts":
                self.task_running = False
                self.last_task_result = 0x41303
                return _done(args, 0)
            # healthy mode, but ONLY if the old child released the log handle:
            # cmd.exe's `>>` redirect fails with exit code 1 when mobile.log is
            # still open by the orphaned daemon (#6084).
            if self.uses_log and self.log_holders:
                self.last_task_result = 1
                self.task_running = False
                return _done(args, 0)
            self.last_spawned_worker_pids = []
            if self.custom_spawn is not None:
                for name, cmdline, holds_log in self.custom_spawn:
                    pid = self.next_pid
                    self.next_pid += 1
                    self.add_process(pid, name, cmdline, parent=4, holds_log=holds_log)
                    if name.lower() != "cmd.exe":
                        self.last_spawned_worker_pids.append(pid)
            else:
                python_pid = self.next_pid
                cmd_pid = python_pid - 1
                self.next_pid += 10
                self.add_process(
                    python_pid,
                    self.exe_name,
                    self.daemon_cmdline(),
                    parent=cmd_pid,
                    holds_log=self.uses_log,
                )
                self.last_spawned_worker_pids.append(python_pid)
                if self.uses_log:
                    self.add_process(cmd_pid, "cmd.exe", self.wrapper_cmdline(), parent=4)
            self.task_running = True
            self.last_task_result = 0x41301
            return _done(args, 0, "ERFOLGREICH", "")
        if verb == "/Create":
            self.task_registered = True
            return _done(args, 0)
        if verb == "/Delete":
            self.old_alive_at_delete.append(bool(self.tracked_old_pids & set(self.processes)))
            self.task_registered = False
            self.task_running = False
            return _done(args, 0)
        return _done(args, 0)

    # -- Windows tools seam (PowerShell CIM + taskkill + netstat) ------------

    def run_windows_command(
        self,
        argv: Sequence[str],
        timeout: float = 20.0,
        *,
        runner: Any = None,
    ) -> subprocess.CompletedProcess[str]:
        self._reap_exited()
        argv = list(argv)
        self.windows_commands.append(tuple(argv))
        image = argv[0].replace("\\", "/").rsplit("/", 1)[-1].lower()
        if image == "taskkill.exe":
            self.taskkill_calls.append(argv)
            pid = int(argv[argv.index("/PID") + 1])
            if pid not in self.processes:
                return _done(argv, 128, "", "")
            if pid in self.unkillable_pids:
                return _done(argv, 1, "", "FEHLER: Zugriff verweigert")
            targets = [pid]
            if "/T" in argv:
                targets.extend(self.children_of.get(pid, []))
            if self.exit_delay_s > 0:
                for target in targets:
                    if target not in self.unkillable_pids and target in self.processes:
                        # Once terminating, a repeat taskkill cannot revive or
                        # push back a process's pending exit.
                        self.exit_at.setdefault(target, self.clock.now() + self.exit_delay_s)
                return _done(argv, 0, "OK", "")
            for target in targets:
                self.processes.pop(target, None)
                self.log_holders.discard(target)
            return _done(argv, 0, "OK", "")
        if image == "netstat.exe":
            return _done(argv, 0, self.netstat_stdout, "")
        # PowerShell
        script = argv[-1]
        if "Win32_Process" in script:
            if self.fail_process_query:
                return _done(argv, 1, "", "Get-CimInstance : Zugriff verweigert")
            # Return the full table (a superset of real PowerShell's filtered
            # fetch): Python's _matches_identity must do the real filtering.
            return _done(argv, 0, json.dumps(list(self.processes.values())), "")
        if "Get-NetTCPConnection" in script:
            if self.listener_query_fails:
                return _done(argv, 1, "", "Get-NetTCPConnection : Zugriff verweigert")
            rows = [{"OwningProcess": pid} for pid in sorted(self.listener_pids)]
            return _done(argv, 0, json.dumps(rows), "")
        if "Get-ScheduledTaskInfo" in script:
            if not self.task_registered or self.fail_task_info:
                return _done(argv, 1, "", "CIM query failed")
            payload = {
                "LastTaskResult": self.last_task_result,
                "State": self.numeric_state(),
                "LastRunTimeMs": self.last_run_time_ms,
            }
            return _done(argv, 0, json.dumps(payload), "")
        return _done(argv, 1, "", "unexpected command")
