"""CLI (`lop computer`, `lop permissions`) and Session `_reconcile_computer_tool` tests."""

from __future__ import annotations

import argparse
import gc
import json
import os
import secrets
from pathlib import Path
from typing import Any

import pytest

from local_operator import permissions_cli
from local_operator.computer_use import backend as computer_backend
from local_operator.computer_use import cli as computer_cli
from local_operator.computer_use import state as computer_state
from local_operator.harness.types import ModelSpec
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from tests.computer_use.conftest import MockComputerHostServer


def _never_streams(request: Any, signal: Any) -> Any:
    async def gen():
        raise AssertionError("no LLM stream expected in reconcile unit test")
        yield

    return gen()


def test_lop_computer_cli_status_blocklist_and_observe(
    mock_computer_host: MockComputerHostServer,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="subcommand")
    computer_cli.register(sub, None)

    # 1. `lop computer status --json` is read-only and redacts session_key
    args = parser.parse_args(["computer", "status", "--json"])
    assert computer_cli.main(args) == 0
    snap = json.loads(capsys.readouterr().out)
    assert snap["liveness"] == "fresh"
    assert snap["live_status"]["permissions"]["accessibility"] == "granted"
    assert "session_key" not in snap["host"]

    # 2. Blanket access: `lop computer observe` succeeds immediately with no prior approval
    args_obs = parser.parse_args(["computer", "observe", "--app", "com.example.Notes", "--json"])
    assert computer_cli.main(args_obs) == 0
    obs = json.loads(capsys.readouterr().out)
    assert obs["observation_id"].startswith("obs-")
    assert any(n["ref"] == "e2" for n in obs["tree"]["nodes"])

    # 3. `lop computer blocklist list` starts empty
    args_list = parser.parse_args(["computer", "blocklist", "list", "--json"])
    assert computer_cli.main(args_list) == 0
    bl_empty = json.loads(capsys.readouterr().out)
    assert bl_empty == {"blocked_apps": [], "count": 0}

    # 4. `lop computer blocklist add` blocks the app so observe fails closed
    args_add = parser.parse_args(["computer", "blocklist", "add", "com.example.Notes", "--json"])
    assert computer_cli.main(args_add) == 0
    added = json.loads(capsys.readouterr().out)
    assert added["ok"] is True
    assert added["app_id"] == "com.example.notes"
    assert added["blocked_apps"] == ["com.example.notes"]
    assert added["count"] == 1

    assert computer_cli.main(args_obs) == 1
    assert "block list" in capsys.readouterr().err

    # 5. Attempting to add or remove a hard-denied app fails with exit code 2
    args_add_hard = parser.parse_args(
        ["computer", "blocklist", "add", "com.1password.1password", "--json"]
    )
    assert computer_cli.main(args_add_hard) == 2
    assert "non-overridable" in capsys.readouterr().err

    args_rm_hard = parser.parse_args(
        ["computer", "blocklist", "remove", "com.1password.1password", "--json"]
    )
    assert computer_cli.main(args_rm_hard) == 2
    assert "non-overridable" in capsys.readouterr().err

    # 5b. Observe with control-char / NUL app_id fails cleanly with exit code 2
    args_obs_nul = parser.parse_args(
        ["computer", "observe", "--app", "com.apple.securityagent\x00", "--json"]
    )
    assert computer_cli.main(args_obs_nul) == 2
    assert "Invalid target" in capsys.readouterr().err

    # 6. `lop computer blocklist remove` restores blanket access
    args_rm = parser.parse_args(["computer", "blocklist", "remove", "com.example.Notes", "--json"])
    assert computer_cli.main(args_rm) == 0
    removed = json.loads(capsys.readouterr().out)
    assert removed["ok"] is True
    assert removed["app_id"] == "com.example.notes"
    assert removed["removed"] is True
    assert removed["blocked_apps"] == []
    assert removed["count"] == 0

    assert computer_cli.main(args_obs) == 0
    obs2 = json.loads(capsys.readouterr().out)
    assert obs2["observation_id"].startswith("obs-")


def test_lop_permissions_status_includes_companion_section_read_only(
    isolated_config_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_RUNTIME_ROOT", str(isolated_config_root.parent / "rt"))
    # Ensure status never spawns the companion or requests permissions
    monkeypatch.setattr(
        permissions_cli,
        "_runtime_preflight",
        lambda *_: "unknown",
    )
    rc = permissions_cli.permissions_command(argparse.Namespace(permissions_command="status"))
    assert rc == 0
    out = capsys.readouterr().out
    assert "Local Operator Computer (com.local-operator.computer):" in out
    assert "Companion host: not running" in out

    # Test `lop permissions wizard` and `lop computer permissions --wizard` through
    # the REAL launch_permissions_wizard() without mocking away its return contract!
    fake_bin = isolated_config_root.parent / "local-operator-computer"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    spawned: list[list[str]] = []

    monkeypatch.setattr(
        computer_backend,
        "verify_staged_companion",
        lambda path: computer_backend.CompanionProbeResult(
            ok=True,
            path=path,
            proto=1,
            platform="darwin",
            arch="arm64",
            bundle_id="com.local-operator.computer",
            version="0.1.0",
        ),
    )
    monkeypatch.setattr(
        computer_cli.subprocess,
        "Popen",
        lambda cmd, **kw: spawned.append(list(cmd)) or object(),
    )

    rc_wiz = permissions_cli.permissions_command(
        argparse.Namespace(permissions_command="wizard", path=str(fake_bin))
    )
    assert rc_wiz == 0
    assert "Opened Local Operator Computer permissions wizard." in capsys.readouterr().out
    assert spawned[-1] == [str(fake_bin), "--permissions-wizard"]

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="subcommand")
    computer_cli.register(sub, None)
    args_wiz = parser.parse_args(["computer", "permissions", "--wizard", "--path", str(fake_bin)])
    assert computer_cli.main(args_wiz) == 0
    assert "Opened Local Operator Computer permissions wizard." in capsys.readouterr().out

    # Probe failure path returns non-zero cleanly on both CLI entry points
    monkeypatch.setattr(
        computer_backend,
        "verify_staged_companion",
        lambda path: computer_backend.CompanionProbeResult(
            ok=False, path=path, error="staged companion not found"
        ),
    )
    assert (
        permissions_cli.permissions_command(
            argparse.Namespace(permissions_command="wizard", path=str(fake_bin))
        )
        == 1
    )
    assert "staged companion not found" in capsys.readouterr().err
    assert computer_cli.main(args_wiz) == 1
    assert "staged companion not found" in capsys.readouterr().err


def test_launch_permissions_wizard_uses_macos_open_for_unredirected_default_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """launch_permissions_wizard uses /usr/bin/open -n -a for unredirected default root only."""
    fake_home = (tmp_path / "real-home").resolve()
    fake_default = (fake_home / ".local-operator").resolve()
    redirected_cfg = (tmp_path / "iso-cfg").resolve()
    app_bundle = tmp_path / "Local Operator Computer.app"
    macos_dir = app_bundle / "Contents" / "MacOS"
    macos_dir.mkdir(parents=True)
    exe = macos_dir / "LocalOperatorComputer"
    exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    exe.chmod(0o755)

    monkeypatch.setattr(computer_backend.sys, "platform", "darwin")
    monkeypatch.setattr(computer_backend, "_unredirected_user_config_dir", lambda: fake_default)
    monkeypatch.setattr(
        computer_backend,
        "verify_staged_companion",
        lambda path: computer_backend.CompanionProbeResult(
            ok=True,
            path=path,
            proto=1,
            platform="darwin",
            arch="arm64",
            bundle_id="com.local-operator.computer",
            version="0.79.31",
        ),
    )

    spawned: list[list[str]] = []
    monkeypatch.setattr(
        computer_cli.subprocess,
        "Popen",
        lambda cmd, **kw: spawned.append(list(cmd)) or object(),
    )

    # 1) Live `lop` session: LOCAL_OPERATOR_CONFIG_DIR explicitly equals real default root
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(fake_default))
    ok, _ = computer_cli.launch_permissions_wizard(app_bundle)
    assert ok is True
    assert spawned[-1] == [
        "/usr/bin/open",
        "-n",
        "-a",
        str(app_bundle),
        "--args",
        "--permissions-wizard",
    ]

    # 2) Normal CLI: LOCAL_OPERATOR_CONFIG_DIR unset and HOME == real home
    monkeypatch.delenv("LOCAL_OPERATOR_CONFIG_DIR", raising=False)
    ok, _ = computer_cli.launch_permissions_wizard(app_bundle)
    assert ok is True
    assert spawned[-1] == [
        "/usr/bin/open",
        "-n",
        "-a",
        str(app_bundle),
        "--args",
        "--permissions-wizard",
    ]

    # 3) Redirected LOCAL_OPERATOR_CONFIG_DIR -> direct binary execution (never /usr/bin/open)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(redirected_cfg))
    ok, _ = computer_cli.launch_permissions_wizard(app_bundle)
    assert ok is True
    assert spawned[-1] == [str(exe), "--permissions-wizard"]

    # 4) Redirected HOME -> direct binary execution even if LOCAL_OPERATOR_CONFIG_DIR == default
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(fake_default))
    monkeypatch.setenv("HOME", str(tmp_path / "iso-home"))
    ok, _ = computer_cli.launch_permissions_wizard(app_bundle)
    assert ok is True
    assert spawned[-1] == [str(exe), "--permissions-wizard"]


def test_lop_computer_start_uses_staged_path_and_launch_verified_companion(
    isolated_config_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """B4: `lop computer start` constructs ComputerHostClient(staged_path=...) cleanly."""
    fake_bundle = tmp_path / "Local Operator Computer.app"
    seen_staged: list[Path | None] = []

    async def fake_launch(
        self: computer_backend.ComputerHostClient, **kw: Any
    ) -> computer_state.ComputerHostState:
        del kw
        seen_staged.append(self._staged_path)
        return computer_state.ComputerHostState(
            instance_id="inst-started",
            pid=os.getpid(),
            port=54321,
            session_key=secrets.token_hex(32),
            platform="darwin",
            arch="arm64",
        )

    monkeypatch.setattr(
        computer_backend.ComputerHostClient,
        "launch_verified_companion",
        fake_launch,
    )
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="subcommand")
    computer_cli.register(sub, None)
    args = parser.parse_args(["computer", "start", "--path", str(fake_bundle), "--json"])
    assert computer_cli.main(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["host"]["instance_id"] == "inst-started"
    assert "session_key" not in out["host"]
    assert seen_staged == [fake_bundle]


def test_lop_computer_stop_cleans_record_and_orphan_pids(
    isolated_config_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """lop computer stop stops both host.json pid and orphan companion daemons."""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="subcommand")
    computer_cli.register(sub, None)

    alive_pids: set[int] = {51001, 51002}
    stopped_calls: list[list[int]] = []

    monkeypatch.setattr(computer_state, "pid_alive", lambda pid: pid in alive_pids)
    monkeypatch.setattr(computer_backend, "is_companion_process", lambda pid: pid in alive_pids)
    monkeypatch.setattr(
        computer_backend,
        "find_companion_pids_for_root",
        lambda root=None: [pid for pid in (51001, 51002) if pid in alive_pids],
    )

    def fake_stop(pids: list[int], *, timeout_s: float = 5.0) -> tuple[list[int], list[int]]:
        del timeout_s
        stopped_calls.append(list(pids))
        stopped: list[int] = []
        remaining: list[int] = []
        for pid in pids:
            if pid == 51999:
                remaining.append(pid)
            else:
                alive_pids.discard(pid)
                stopped.append(pid)
        return stopped, remaining

    monkeypatch.setattr(computer_backend, "stop_companion_pids", fake_stop)

    # 1) Active host.json + extra orphan PID -> both stopped, host.json removed,
    #    json keys preserved.
    rec = computer_state.ComputerHostState(
        instance_id="inst-stop-1",
        pid=51001,
        port=54321,
        session_key=secrets.token_hex(32),
        platform="darwin",
        arch="arm64",
    )
    computer_state.publish(rec, isolated_config_root)
    args_stop = parser.parse_args(["computer", "stop", "--json"])
    assert computer_cli.main(args_stop) == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1 == {
        "ok": True,
        "stopped": True,
        "pid": 51001,
        "stopped_pids": [51001, 51002],
    }
    assert stopped_calls == [[51001, 51002]]
    assert computer_state.read(isolated_config_root) is None

    # 2) No host.json, but an orphan daemon is still alive -> orphan still stopped!
    alive_pids.add(51003)
    monkeypatch.setattr(
        computer_backend,
        "find_companion_pids_for_root",
        lambda root=None: [51003] if 51003 in alive_pids else [],
    )
    assert computer_cli.main(args_stop) == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2 == {
        "ok": True,
        "stopped": True,
        "stopped_pids": [51003],
    }

    # 3) Stuck PID -> returns exit 1, keeps host.json, and reports remaining_pids.
    alive_pids.add(51999)
    computer_state.publish(rec.model_copy(update={"pid": 51999}), isolated_config_root)
    monkeypatch.setattr(computer_backend, "find_companion_pids_for_root", lambda root=None: [])
    assert computer_cli.main(args_stop) == 1
    out3 = json.loads(capsys.readouterr().out)
    assert out3 == {
        "ok": False,
        "stopped": False,
        "pid": 51999,
        "stopped_pids": [],
        "remaining_pids": [51999],
    }
    assert computer_state.read(isolated_config_root) is not None

    # 4) Recycled non-companion PID in host.json -> never signaled, record cleared cleanly.
    alive_pids.add(52001)
    computer_state.publish(rec.model_copy(update={"pid": 52001}), isolated_config_root)
    monkeypatch.setattr(computer_backend, "is_companion_process", lambda pid: False)
    stopped_calls.clear()
    assert computer_cli.main(args_stop) == 0
    out4 = json.loads(capsys.readouterr().out)
    assert out4 == {
        "ok": True,
        "stopped": False,
        "reason": "stale_record_cleared",
        "stopped_pids": [],
    }
    assert stopped_calls == []
    assert computer_state.read(isolated_config_root) is None


def test_lop_computer_stop_never_signals_recycled_unrelated_pid(
    isolated_config_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Real unrelated subprocess in a STALE host.json is never killed by `lop computer stop`."""
    import signal
    import subprocess
    import sys
    import time

    if not (sys.platform == "darwin" or sys.platform.startswith("linux")):
        pytest.skip("POSIX process inspection test runs on macOS and Linux")

    unrelated = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        stale_rec = computer_state.ComputerHostState(
            instance_id="inst-stop-recycled",
            pid=unrelated.pid,
            port=54325,
            session_key=secrets.token_hex(32),
            platform="darwin",
            arch="arm64",
            heartbeat_at=time.time() - 3600.0,
        )
        host_path = computer_state.publish(stale_rec, isolated_config_root)
        stale_payload = stale_rec.model_dump(mode="json")
        stale_payload["heartbeat_at"] = time.time() - 3600.0
        host_path.write_text(json.dumps(stale_payload), encoding="utf-8")
        computer_state.invalidate_state_cache(isolated_config_root)
        liv, _ = computer_state.liveness(isolated_config_root)
        assert liv is computer_state.Liveness.STALE

        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers(dest="subcommand")
        computer_cli.register(sub, None)
        args_stop = parser.parse_args(["computer", "stop", "--json"])
        assert computer_cli.main(args_stop) == 0
        out = json.loads(capsys.readouterr().out)
        assert out == {
            "ok": True,
            "stopped": False,
            "reason": "stale_record_cleared",
            "stopped_pids": [],
        }
        assert computer_state.read(isolated_config_root) is None
        # Unrelated process MUST still be alive!
        assert unrelated.poll() is None
    finally:
        if unrelated.poll() is None:
            try:
                os.killpg(unrelated.pid, signal.SIGTERM)
            except OSError:
                unrelated.terminate()
            try:
                unrelated.wait(timeout=5.0)
            except Exception:  # noqa: BLE001
                try:
                    os.killpg(unrelated.pid, signal.SIGKILL)
                except OSError:
                    unrelated.kill()
                unrelated.wait(timeout=5.0)


def test_cli_status_zero_fd_leak(
    mock_computer_host: MockComputerHostServer,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """m5: Repeated CLI status calls close pooled sockets cleanly with zero FD leak."""
    fd_dir = Path("/dev/fd")
    if not fd_dir.is_dir():
        pytest.skip("/dev/fd unavailable on this platform")

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="subcommand")
    computer_cli.register(sub, None)
    args = parser.parse_args(["computer", "status", "--json"])

    # Warm once, then measure across 5 consecutive invocations
    assert computer_cli.main(args) == 0
    capsys.readouterr()
    gc.collect()
    before = len(os.listdir(fd_dir))
    for _ in range(5):
        assert computer_cli.main(args) == 0
        capsys.readouterr()
    gc.collect()
    after = len(os.listdir(fd_dir))
    assert after - before <= 0, f"FD leak detected across CLI status calls: {before} -> {after}"


@pytest.mark.asyncio
async def test_session_reconcile_computer_tool_at_turn_boundary(
    isolated_config_root: Path,
    tmp_path: Path,
) -> None:
    """Turn-boundary reconciliation adds `computer` when host.json appears and drops when gone."""
    transcript_dir = tmp_path / "sess-reconcile"
    transcript = Transcript(transcript_dir)
    model = ModelSpec(provider="test", model_id="m", context_window=4096)

    # Start with NO host.json -> `computer` tool absent
    session = Session(
        model=model,
        stream_fn=_never_streams,
        tools=[],
        transcript=transcript,
        system_blocks_provider=lambda: [],
        cwd=str(tmp_path),
    )
    try:
        assert all(t.name != "computer" for t in session._tools)
        assert session._computer_host_advertisable is False

        # Companion starts mid-session -> publishes host.json
        server = MockComputerHostServer(isolated_config_root)
        try:
            session._reconcile_computer_tool()
            assert session._computer_host_advertisable is True
            assert any(t.name == "computer" for t in session._tools)
            ctx = session._build_tool_context()
            assert ctx.computer_worker is not None

            # Unchanged liveness preserves a caller's explicit refresh_tools replacement
            custom_tools = [t for t in session._tools if t.name != "computer"]
            session.refresh_tools(custom_tools, republish=False)
            session._reconcile_computer_tool()
            assert all(t.name != "computer" for t in session._tools)

            # Put it back, then stop companion -> transition removes `computer`
            session._merge_capability_tools(("computer",))
            assert any(t.name == "computer" for t in session._tools)
        finally:
            server.close()

        session._reconcile_computer_tool()
        assert session._computer_host_advertisable is False
        assert all(t.name != "computer" for t in session._tools)
    finally:
        await session.dispose()
