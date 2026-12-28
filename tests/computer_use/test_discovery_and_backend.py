"""Discovery state (0700/0600 atomic host.json) and loopback backend client tests."""

from __future__ import annotations

import json
import os
import plistlib
import secrets
import stat
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.computer_use import state as state_store
from local_operator.computer_use.backend import (
    CompanionProbeResult,
    ComputerHostClient,
    ComputerHostError,
    ComputerHostUnreachable,
    companion_executable_for,
    verify_staged_companion,
)
from local_operator.computer_use.protocol import (
    HEADER_INSTANCE_ID,
    HEADER_SESSION_KEY,
    AxAction,
    Target,
)
from tests.computer_use.conftest import MockComputerHostServer


def test_atomic_state_file_permissions_and_read_only_absence(tmp_path: Path) -> None:
    root = tmp_path / "cfg"
    # Reading absent state must NOT create directories.
    assert state_store.read(root) is None
    assert not root.exists()
    assert state_store.liveness(root) == (state_store.Liveness.ABSENT, None)
    assert not state_store.available(root)
    # Advertisement is unconditional: the tool auto-starts the companion on use.
    assert state_store.advertisable(root)

    rec = state_store.ComputerHostState(
        instance_id="inst-123",
        pid=os.getpid(),
        port=54321,
        session_key=secrets.token_hex(32),
        platform="darwin",
        arch="arm64",
        app_version="0.1.0",
        capabilities=["ax", "input"],
    )
    path = state_store.publish(rec, root)
    assert path.is_file()
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700

    loaded = state_store.read(root)
    assert loaded is not None
    assert loaded.instance_id == "inst-123"
    assert loaded.session_key == rec.session_key

    # Liveness transitions: FRESH -> STALE past 45 s
    now = rec.heartbeat_at
    assert state_store.liveness(root, now=now + 10.0)[0] is state_store.Liveness.FRESH
    assert state_store.available(root, now=now + 10.0) is True
    assert state_store.liveness(root, now=now + 60.0)[0] is state_store.Liveness.STALE
    assert state_store.available(root, now=now + 60.0) is False
    assert state_store.advertisable(root, now=now + 60.0) is True

    # Dead PID is ABSENT even with fresh heartbeat
    dead = rec.model_copy(update={"pid": 999_999_999})
    state_store.publish(dead, root)
    assert state_store.liveness(root, now=now)[0] is state_store.Liveness.ABSENT

    state_store.remove(root)
    assert not path.exists()


@pytest.mark.asyncio
async def test_backend_auth_headers_and_forced_agent_tool_source(
    mock_computer_host: MockComputerHostServer,
) -> None:
    client = ComputerHostClient(mock_computer_host.config_root)
    try:
        status = await client.status(session_id="sess-test")
        assert status.platform == "darwin"
        assert status.permissions.accessibility == "granted"
        assert status.capture_tier == 0

        # Verify the server observed exact headers + forced agent_tool invocation_source.
        last = mock_computer_host.requests[-1]
        assert last["path"] == "/status"
        assert last["headers"][HEADER_SESSION_KEY] == mock_computer_host.session_key
        assert last["headers"][HEADER_INSTANCE_ID] == mock_computer_host.instance_id
        assert last["envelope"]["invocation_source"] == "agent_tool"

        # Bad key rejected on GET /health
        async with httpx.AsyncClient(trust_env=False) as raw_client:
            r = await raw_client.get(
                f"http://127.0.0.1:{mock_computer_host.port}/health",
                headers={HEADER_SESSION_KEY: "0" * 64},
            )
            assert r.status_code == 401

        # Private direct-control channel MUST refuse agent_tool with 403 source_forbidden
        # and create ZERO windows and ZERO focus changes.
        with pytest.raises(ComputerHostError) as exc_info:
            await client.call(
                "/hud/show",
                {"binding_id": "b1"},
                session_id="sess-test",
            )
        assert exc_info.value.code == "source_forbidden"
        assert exc_info.value.http_status == 403
        assert mock_computer_host.windows_created == 0
        assert mock_computer_host.focus_changes == 0
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_backend_status_never_auto_launches(
    isolated_config_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launched: list[object] = []

    async def fail_launch(
        self: ComputerHostClient, *args: object, **kwargs: object
    ) -> state_store.ComputerHostState:
        launched.append(True)
        raise AssertionError("status() must be strictly read-only and never auto-launch")

    monkeypatch.setattr(ComputerHostClient, "launch_verified_companion", fail_launch)
    client = ComputerHostClient(isolated_config_root)
    with pytest.raises(ComputerHostUnreachable):
        await client.status(session_id="sess-ro")
    assert launched == []


@pytest.mark.asyncio
async def test_backend_never_replays_mutating_action_after_delivery_failure(
    mock_computer_host: MockComputerHostServer,
) -> None:
    """Abrupt mid-request disconnect on /act must NOT replay the mutating call."""
    mock_computer_host.drop_connection_on_act = True
    async with ComputerHostClient(mock_computer_host.config_root) as client:
        with pytest.raises((ComputerHostUnreachable, ComputerHostError)) as exc_info:
            await client.act(
                action=AxAction(observation_id="obs-1", ref="e2", ax_op="press"),
                session_id="sess-noreplay",
                timeout_s=5.0,
            )
        assert "not replayed" in str(exc_info.value) or isinstance(
            exc_info.value, ComputerHostUnreachable
        )

    act_calls = [r for r in mock_computer_host.requests if r["path"] == "/act"]
    assert len(act_calls) == 1, f"mutating /act was replayed: {len(act_calls)} deliveries"


@pytest.mark.asyncio
async def test_backend_rediscovers_once_on_definite_pre_delivery_failure(
    isolated_config_root: Path,
) -> None:
    """If host.json rotates while an old generation is unreachable, client rediscovers once."""
    # Publish a stale/dead port first, then rotate to a real live server during rediscovery.
    dead_rec = state_store.ComputerHostState(
        instance_id="old-inst",
        pid=os.getpid(),
        port=1,  # connection refused -> definite pre-delivery failure
        session_key=secrets.token_hex(32),
        platform="darwin",
        arch="arm64",
    )
    state_store.publish(dead_rec, isolated_config_root)

    live_server = MockComputerHostServer(isolated_config_root)
    # Put dead record back, then swap to live_server when rediscovery reads the file a second time.
    live_rec = state_store.read(isolated_config_root)
    assert live_rec is not None
    state_store.publish(dead_rec, isolated_config_root)

    client = ComputerHostClient(isolated_config_root)
    reads = 0
    real_read = state_store.read

    def rotating_read(root: Path | None = None) -> state_store.ComputerHostState | None:
        nonlocal reads
        reads += 1
        if reads == 1:
            return dead_rec
        state_store.publish(live_rec, isolated_config_root)
        return real_read(root)

    try:
        import local_operator.computer_use.backend as backend_mod

        orig = backend_mod.state_store.read
        backend_mod.state_store.read = rotating_read  # type: ignore[assignment]
        try:
            st = await client.status(session_id="sess-rot", timeout_s=5.0)
            assert st.app_version == "0.1.0-test"
        finally:
            backend_mod.state_store.read = orig  # type: ignore[assignment]
    finally:
        await client.aclose()
        live_server.close()


def test_verify_staged_companion_cli_probe(tmp_path: Path) -> None:
    """Verify --lo-computer-probe contract with a real executable script."""
    script = tmp_path / "local-operator-computer"
    probe_json = json.dumps(
        {
            "ok": True,
            "proto": 1,
            "platform": "darwin",
            "arch": "arm64",
            "bundle_id": "com.local-operator.computer",
            "version": "0.1.0",
        }
    )
    script.write_text(
        f"#!/usr/bin/env python3\nimport sys\n"
        f"assert '--lo-computer-probe' in sys.argv\n"
        f"print('LOCAL_OPERATOR_COMPUTER_PROBE {probe_json}')\n",
        encoding="utf-8",
    )
    script.chmod(0o755)

    res = verify_staged_companion(script)
    assert res.ok is True
    assert res.proto == 1
    assert res.bundle_id == "com.local-operator.computer"
    assert res.version == "0.1.0"


def test_companion_executable_resolves_info_plist_and_swiftpm_fallback(tmp_path: Path) -> None:
    """B5: macOS .app resolves CFBundleExecutable from Info.plist and LocalOperatorComputer."""
    app_bundle = tmp_path / "Local Operator Computer.app"
    macos_dir = app_bundle / "Contents" / "MacOS"
    macos_dir.mkdir(parents=True)
    swift_bin = macos_dir / "LocalOperatorComputer"
    swift_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    swift_bin.chmod(0o755)

    # 1. With Info.plist CFBundleExecutable -> resolves declared executable
    custom_bin = macos_dir / "CustomCompanionExec"
    custom_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    custom_bin.chmod(0o755)
    plist_path = app_bundle / "Contents" / "Info.plist"
    with plist_path.open("wb") as fh:
        plistlib.dump({"CFBundleExecutable": "CustomCompanionExec"}, fh)
    assert companion_executable_for(app_bundle) == custom_bin

    # 2. Path traversal in Info.plist is ignored; falls back to LocalOperatorComputer
    with plist_path.open("wb") as fh:
        plistlib.dump({"CFBundleExecutable": "../../etc/passwd"}, fh)
    assert companion_executable_for(app_bundle) == swift_bin

    # 3. Without Info.plist -> resolves SwiftPM LocalOperatorComputer directly
    plist_path.unlink()
    assert companion_executable_for(app_bundle) == swift_bin


@pytest.mark.asyncio
async def test_status_parses_active_lease_with_ttl_s(
    mock_computer_host: MockComputerHostServer,
) -> None:
    """M6: LeaseInfo accepts ttl_s and status() succeeds while a lease is active."""
    async with ComputerHostClient(mock_computer_host.config_root) as client:
        acq = await client.lease_acquire(
            mode="input",
            target=Target(app_id="com.example.Notes"),
            ttl_s=60,
            session_id="sess-lease",
        )
        lease_id = acq["lease_id"]
        st = await client.status(session_id="sess-lease")
        assert st.active_lease is not None
        assert st.active_lease.lease_id == lease_id
        assert st.active_lease.ttl_s == 60
        assert st.active_lease.mode == "input"


@pytest.mark.asyncio
async def test_backend_pools_http_client_caches_health_and_recovers_on_rotation(
    isolated_config_root: Path,
) -> None:
    """M2: Persistent keep-alive pool + 5s /health TTL cuts overhead & recovers on host rotation."""
    server1 = MockComputerHostServer(isolated_config_root)
    server2: MockComputerHostServer | None = None
    try:
        # Warm baseline: 30x status on pooled client should hit /health ONLY ONCE!
        async with ComputerHostClient(isolated_config_root) as pooled:
            t0 = time.perf_counter()
            for _ in range(30):
                st = await pooled.status(session_id="sess-bench")
                assert st.platform == "darwin"
            pooled_ms = (time.perf_counter() - t0) * 1000.0
            assert (
                server1.health_requests == 1
            ), f"expected 1 cached /health probe for 30 status calls, got {server1.health_requests}"
            first_pool_client = pooled._http_client
            assert first_pool_client is not None

            # Compare against unpooled (fresh client + /health per call) to verify speedup.
            t1 = time.perf_counter()
            for _ in range(30):
                async with ComputerHostClient(isolated_config_root, health_cache_ttl_s=0.0) as cold:
                    await cold.status(session_id="sess-bench-cold")
            cold_ms = (time.perf_counter() - t1) * 1000.0
            assert (
                pooled_ms < cold_ms
            ), f"pooled 30x status ({pooled_ms:.1f}ms) should beat unpooled ({cold_ms:.1f}ms)"

            # Rotate companion: stop server1 (so pooled client hits ConnectError/401/409),
            # publish server2, and confirm automatic cache invalidation + single rediscovery!
            server1.close()
            server2 = MockComputerHostServer(isolated_config_root)
            st2 = await pooled.status(session_id="sess-after-rotate")
            assert st2.platform == "darwin"
            assert server2.health_requests == 1
            assert pooled._http_client is not first_pool_client
    finally:
        if server2 is not None:
            server2.close()
        else:
            server1.close()


@pytest.mark.asyncio
async def test_launch_verified_companion_skips_open_when_config_dir_env_set(
    isolated_config_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """m3: Never use `/usr/bin/open -g -a` when LOCAL_OPERATOR_CONFIG_DIR is set."""
    import local_operator.computer_use.backend as backend_mod

    app_bundle = tmp_path / "Local Operator Computer.app"
    macos_dir = app_bundle / "Contents" / "MacOS"
    macos_dir.mkdir(parents=True)
    exe = macos_dir / "LocalOperatorComputer"
    exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    exe.chmod(0o755)

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(isolated_config_root))
    monkeypatch.setattr(
        backend_mod,
        "verify_staged_companion",
        lambda path, **kw: CompanionProbeResult(
            ok=True,
            path=app_bundle,
            proto=1,
            platform="darwin",
            arch="arm64",
            bundle_id="com.local-operator.computer",
            version="0.1.0",
        ),
    )

    spawned_cmds: list[list[str]] = []

    def fake_popen(cmd: list[str], **kwargs: Any) -> object:
        del kwargs
        spawned_cmds.append(list(cmd))
        # Publish a fresh record immediately so launch_verified_companion settles.
        state_store.publish(
            state_store.ComputerHostState(
                instance_id="inst-launch",
                pid=os.getpid(),
                port=54321,
                session_key=secrets.token_hex(32),
                platform="darwin",
                arch="arm64",
            ),
            isolated_config_root,
        )
        return object()

    monkeypatch.setattr(backend_mod.subprocess, "Popen", fake_popen)

    async def fake_health(self: ComputerHostClient, current: Any, **kw: Any) -> Any:
        del self, kw
        return {"ok": True, "ready": True, "instance_id": current.instance_id}

    monkeypatch.setattr(ComputerHostClient, "probe_health", fake_health)

    # Even with root=None, LOCAL_OPERATOR_CONFIG_DIR in env MUST exec the binary directly!
    async with ComputerHostClient(root=None, staged_path=app_bundle) as client:
        rec = await client.launch_verified_companion(timeout_s=2.0)
        assert rec.instance_id == "inst-launch"

    assert len(spawned_cmds) == 1
    assert spawned_cmds[0][0] == str(exe)
    assert "/usr/bin/open" not in spawned_cmds[0]


def test_find_companion_pids_for_root_scoping_and_parsing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """find_companion_pids_for_root parses paths with spaces and strictly scopes by argv or env."""
    import subprocess

    import local_operator.computer_use.backend as backend_mod

    default_home = (tmp_path / "real-home").resolve()
    default_root = (default_home / ".local-operator").resolve()
    iso_a = (tmp_path / "iso-a").resolve()
    iso_b = (tmp_path / "iso with spaces" / "cfg").resolve()
    iso_home = (tmp_path / "redirected home").resolve()
    iso_home_root = (iso_home / ".local-operator").resolve()
    for path in (default_root, iso_a, iso_b, iso_home_root):
        path.mkdir(parents=True)

    staged_bin = (
        "/Users/tester/.local/share/lop/computer/"
        "Local Operator Computer.app/Contents/MacOS/LocalOperatorComputer"
    )
    app_bin = "/Users/tester/Local Operator Computer.app/Contents/MacOS/LocalOperatorComputer"
    cmd_1001 = f"{staged_bin} --daemon"
    cmd_1011 = f"{staged_bin} --daemon"
    cmd_1012 = f"{staged_bin} --daemon"
    cmd_1013 = f"{staged_bin} --daemon"
    cmd_1014 = f"{staged_bin} --daemon"
    ps_stdout = "\n".join(
        [
            f"  1001 {cmd_1001}",
            f"  1002 {staged_bin} --daemon --config-dir {iso_a}",
            f"  1003 /opt/bin/LocalOperatorComputer --config-dir={iso_a} --daemon",
            f"  1004 {app_bin} --config-dir {iso_b} --daemon",
            f"  1005 {app_bin}Helper --daemon",
            f"  1006 /usr/bin/grep {app_bin}",
            f"  1007 /bin/sh -c {app_bin} --daemon",
            "  1008 /usr/bin/python3 -m pytest -k LocalOperatorComputer",
            f"  1009 {app_bin} --lo-computer-probe",
            f"  1010 {app_bin} --daemon --config-dir",
            f"  1011 {cmd_1011}",
            f"  1012 {cmd_1012}",
            f"  1013 {cmd_1013}",
            f"  1014 {cmd_1014}",
            f"  {os.getpid()} {app_bin} --daemon",
        ]
    )

    darwin_env_by_pid: dict[str, tuple[int, str]] = {
        "1001": (0, f"{cmd_1001} HOME={default_home} PATH=/usr/bin\n"),
        # Launched as `[exe, "--daemon"]` with LOCAL_OPERATOR_CONFIG_DIR containing spaces.
        "1011": (
            0,
            f"{cmd_1011} HOME={default_home} LOCAL_OPERATOR_CONFIG_DIR={iso_b} Z_AFTER=1\n",
        ),
        # Launched with redirected HOME only (no LOCAL_OPERATOR_CONFIG_DIR, no --config-dir).
        "1012": (0, f"{cmd_1012} HOME={iso_home} PATH=/usr/bin\n"),
        # Environment unreadable (ps -E omits env for restricted/foreign PID) -> fail closed!
        "1013": (0, f"{cmd_1013}\n"),
        # Environment readable but lacks both LOCAL_OPERATOR_CONFIG_DIR and HOME -> fail closed!
        "1014": (0, f"{cmd_1014} PATH=/usr/bin\n"),
    }

    def fake_darwin_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        del kw
        if "-axo" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=ps_stdout, stderr="")
        if "-E" in cmd and "-p" in cmd:
            pid_str = cmd[cmd.index("-p") + 1]
            rc, out = darwin_env_by_pid.get(pid_str, (1, ""))
            return subprocess.CompletedProcess(cmd, rc, stdout=out, stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unexpected")

    monkeypatch.setattr(backend_mod.sys, "platform", "darwin")
    monkeypatch.setattr(backend_mod.subprocess, "run", fake_darwin_run)

    # Default root matches ONLY 1001 (never redirected 1011/1012, unreadable
    # 1013/1014, or wrappers).
    assert backend_mod.find_companion_pids_for_root(default_root) == [1001]
    # Explicit --config-dir roots match ONLY their own daemons.
    assert backend_mod.find_companion_pids_for_root(iso_a) == [1002, 1003]
    # iso_b matches BOTH explicit --config-dir (1004) AND env-redirected
    # LOCAL_OPERATOR_CONFIG_DIR (1011).
    assert backend_mod.find_companion_pids_for_root(iso_b) == [1004, 1011]
    # Redirected HOME daemon matches ONLY its own <HOME>/.local-operator root.
    assert backend_mod.find_companion_pids_for_root(iso_home_root) == [1012]
    assert backend_mod.find_companion_pids_for_root(tmp_path / "unused") == []

    # Linux /proc/<pid>/environ parser handles NUL-delimited env and fails closed on empty/error.
    linux_env = backend_mod._parse_proc_environ(
        f"HOME={default_home}\x00LOCAL_OPERATOR_CONFIG_DIR={iso_a}\x00".encode()
    )
    assert linux_env is not None
    assert backend_mod._resolve_config_root_from_env(linux_env) == iso_a
    assert backend_mod._parse_proc_environ(b"") is None

    # ps failure returns [] cleanly.
    monkeypatch.setattr(
        backend_mod.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 1, stdout="", stderr="err"),
    )
    assert backend_mod.find_companion_pids_for_root(default_root) == []

    # Non-POSIX platform returns [] cleanly without invoking ps (never mutate global os.name).
    monkeypatch.setattr(backend_mod.sys, "platform", "win32")
    assert backend_mod.find_companion_pids_for_root(default_root) == []
    assert backend_mod.is_companion_process(1001) is False


def _resolve_real_python_executable() -> str:
    """Return a non-shim Python binary that preserves a custom argv[0] in ``ps``."""
    framework_bin = Path(sys.prefix) / "Resources" / "Python.app" / "Contents" / "MacOS" / "Python"
    if framework_bin.is_file():
        return str(framework_bin)
    return sys.executable


def _terminate_test_process(proc: Any) -> None:
    """Deterministically reap a helper subprocess created with start_new_session=True."""
    import signal

    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except Exception:  # noqa: BLE001
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        proc.wait(timeout=5.0)


def test_find_companion_pids_for_root_real_process_env_scoping(tmp_path: Path) -> None:
    """Real POSIX ps/env inspection scopes redirected daemons and rejects unrelated PIDs."""
    import subprocess
    import time

    import local_operator.computer_use.backend as backend_mod

    if not (sys.platform == "darwin" or sys.platform.startswith("linux")):
        pytest.skip("POSIX ps/env process inspection test runs on macOS and Linux")

    tmp_a = (tmp_path / "cfg with spaces" / "root-a").resolve()
    tmp_b = (tmp_path / "root-b").resolve()
    tmp_home = (tmp_path / "fake home").resolve()
    tmp_home_cfg = (tmp_home / ".local-operator").resolve()
    for path in (tmp_a, tmp_b, tmp_home_cfg):
        path.mkdir(parents=True)

    fake_argv0 = str(
        tmp_path / "Local Operator Computer.app" / "Contents" / "MacOS" / "LocalOperatorComputer"
    )
    py_exe = _resolve_real_python_executable()

    env_a = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path / "unused-home"),
        "LOCAL_OPERATOR_CONFIG_DIR": str(tmp_a),
    }
    env_home = {"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_home)}

    proc_a = subprocess.Popen(
        [fake_argv0, "-c", "import time; time.sleep(30)"],
        executable=py_exe,
        env=env_a,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    proc_home = subprocess.Popen(
        [fake_argv0, "-c", "import time; time.sleep(30)"],
        executable=py_exe,
        env=env_home,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    unrelated = subprocess.Popen(
        [py_exe, "-c", "import time; time.sleep(30)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        # Wait briefly for execv to commit argv0 + envp in the kernel process table.
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if backend_mod.is_companion_process(proc_a.pid) and backend_mod.is_companion_process(
                proc_home.pid
            ):
                break
            time.sleep(0.05)

        assert backend_mod.is_companion_process(proc_a.pid) is True
        assert backend_mod.is_companion_process(proc_home.pid) is True
        assert backend_mod.is_companion_process(unrelated.pid) is False
        assert backend_mod.is_companion_process(os.getpid()) is False

        # Redirected LOCAL_OPERATOR_CONFIG_DIR matches ONLY tmp_a (never tmp_b or default root).
        assert backend_mod.find_companion_pids_for_root(tmp_a) == [proc_a.pid]
        assert backend_mod.find_companion_pids_for_root(tmp_b) == []

        # Redirected HOME matches ONLY <tmp_home>/.local-operator (never default root).
        assert backend_mod.find_companion_pids_for_root(tmp_home_cfg) == [proc_home.pid]

        default_pids = backend_mod.find_companion_pids_for_root(
            backend_mod._unredirected_default_config_dir()
        )
        assert proc_a.pid not in default_pids
        assert proc_home.pid not in default_pids
        assert unrelated.pid not in default_pids
    finally:
        for proc in (proc_a, proc_home, unrelated):
            _terminate_test_process(proc)


def test_stop_companion_pids_signals_and_reports_remaining(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """stop_companion_pids sends SIGTERM, skips self/dead PIDs, and separates stopped vs stuck."""
    import signal

    import local_operator.computer_use.backend as backend_mod

    alive: set[int] = {2001, 2002, 2003}
    killed: list[tuple[int, int]] = []

    def fake_alive(pid: int) -> bool:
        return pid in alive

    def fake_kill(pid: int, sig: int) -> None:
        killed.append((pid, sig))
        if pid == 2001:
            alive.discard(2001)
        elif pid == 2003:
            raise PermissionError("operation not permitted")

    monkeypatch.setattr(backend_mod.state_store, "pid_alive", fake_alive)
    monkeypatch.setattr(backend_mod.os, "kill", fake_kill)

    stopped, still_alive = backend_mod.stop_companion_pids(
        [os.getpid(), 2001, 2001, 2002, 2003, 99999],
        timeout_s=0.15,
    )
    assert stopped == [2001]
    assert still_alive == [2002, 2003]
    assert (os.getpid(), signal.SIGTERM) not in killed
    assert (99999, signal.SIGTERM) not in killed
    assert (2001, signal.SIGTERM) in killed
    assert (2002, signal.SIGTERM) in killed


@pytest.mark.asyncio
async def test_launch_verified_companion_restarts_on_version_drift_and_cleans_orphans(
    isolated_config_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """launch_verified_companion stops version-drifted/orphan daemons and skips dying host.json."""
    import local_operator.computer_use.backend as backend_mod

    app_bundle = tmp_path / "Local Operator Computer.app"
    macos_dir = app_bundle / "Contents" / "MacOS"
    macos_dir.mkdir(parents=True)
    exe = macos_dir / "LocalOperatorComputer"
    exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    exe.chmod(0o755)

    monkeypatch.setattr(
        backend_mod,
        "verify_staged_companion",
        lambda path, **kw: CompanionProbeResult(
            ok=True,
            path=app_bundle,
            proto=1,
            platform="darwin",
            arch="arm64",
            bundle_id="com.local-operator.computer",
            version="0.79.28",
        ),
    )

    alive_pids: set[int] = {41001, 41002, 42000}
    stopped_calls: list[list[int]] = []
    spawned_cmds: list[list[str]] = []

    monkeypatch.setattr(backend_mod.state_store, "pid_alive", lambda pid: pid in alive_pids)
    monkeypatch.setattr(backend_mod, "is_companion_process", lambda pid: pid in alive_pids)
    monkeypatch.setattr(
        backend_mod,
        "find_companion_pids_for_root",
        lambda root=None: [41001, 41002] if 41001 in alive_pids else [],
    )

    def fake_stop(pids: list[int], *, timeout_s: float = 5.0) -> tuple[list[int], list[int]]:
        del timeout_s
        stopped_calls.append(list(pids))
        for p in pids:
            alive_pids.discard(p)
        return list(pids), []

    monkeypatch.setattr(backend_mod, "stop_companion_pids", fake_stop)

    # Seed a FRESH pre-upgrade host.json (v0.79.27 vs staged v0.79.28).
    old_rec = state_store.ComputerHostState(
        instance_id="inst-old-27",
        pid=41001,
        port=54320,
        session_key=secrets.token_hex(32),
        platform="darwin",
        arch="arm64",
        app_version="0.79.27",
    )
    state_store.publish(old_rec, isolated_config_root)

    # Simulate dying pre-upgrade record briefly re-publishing on first poll, then new 0.79.28.
    poll_reads = 0
    real_liveness = state_store.liveness
    new_rec = state_store.ComputerHostState(
        instance_id="inst-new-28",
        pid=42000,
        port=54328,
        session_key=secrets.token_hex(32),
        platform="darwin",
        arch="arm64",
        app_version="0.79.28",
    )

    def fake_popen(cmd: list[str], **kwargs: Any) -> object:
        del kwargs
        spawned_cmds.append(list(cmd))
        # First write a dying record with the old version (must be skipped by poll loop!).
        state_store.publish(
            new_rec.model_copy(update={"instance_id": "inst-dying", "app_version": "0.79.27"}),
            isolated_config_root,
        )
        return object()

    def stepping_liveness(root: Path | None = None, **kw: Any) -> Any:
        nonlocal poll_reads
        if spawned_cmds:
            poll_reads += 1
            if poll_reads == 2:
                state_store.publish(new_rec, isolated_config_root)
        return real_liveness(root, **kw)

    monkeypatch.setattr(backend_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(backend_mod.state_store, "liveness", stepping_liveness)

    async def fake_health(self: ComputerHostClient, current: Any, **kw: Any) -> Any:
        del self, kw
        return {"ok": True, "ready": True, "instance_id": current.instance_id}

    monkeypatch.setattr(ComputerHostClient, "probe_health", fake_health)

    # 1) Version drift triggers full stop of old PID + orphan, clears host.json, spawns 0.79.28.
    async with ComputerHostClient(root=isolated_config_root, staged_path=app_bundle) as client:
        rec = await client.launch_verified_companion(timeout_s=2.0)
        assert rec.instance_id == "inst-new-28"
        assert rec.app_version == "0.79.28"
        assert rec.pid == 42000
    assert stopped_calls == [[41001, 41002]]
    assert len(spawned_cmds) == 1

    # 2) Fresh matching version (0.79.28) stops extra orphan sibling and reuses
    #    healthy instance (no spawn).
    alive_pids.add(43001)
    monkeypatch.setattr(
        backend_mod,
        "find_companion_pids_for_root",
        lambda root=None: [42000, 43001],
    )
    stopped_calls.clear()
    spawned_cmds.clear()
    async with ComputerHostClient(root=isolated_config_root, staged_path=app_bundle) as client:
        reused = await client.launch_verified_companion(timeout_s=2.0)
        assert reused.instance_id == "inst-new-28"
    assert stopped_calls == [[43001]]
    assert spawned_cmds == []


@pytest.mark.asyncio
async def test_launch_verified_companion_never_signals_recycled_unrelated_pid(
    isolated_config_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """STALE host.json pointing at a live unrelated PID is cleared without signaling it."""
    import subprocess
    import time

    import local_operator.computer_use.backend as backend_mod

    if not (sys.platform == "darwin" or sys.platform.startswith("linux")):
        pytest.skip("POSIX process inspection test runs on macOS and Linux")

    app_bundle = tmp_path / "Local Operator Computer.app"
    macos_dir = app_bundle / "Contents" / "MacOS"
    macos_dir.mkdir(parents=True)
    exe = macos_dir / "LocalOperatorComputer"
    exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    exe.chmod(0o755)

    unrelated = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        # Write a STALE host.json whose PID was recycled by the live unrelated process.
        stale_rec = state_store.ComputerHostState(
            instance_id="inst-stale-recycled",
            pid=unrelated.pid,
            port=54322,
            session_key=secrets.token_hex(32),
            platform="darwin",
            arch="arm64",
            app_version="0.79.27",
            heartbeat_at=time.time() - 3600.0,
        )
        host_path = state_store.publish(stale_rec, isolated_config_root)
        # publish() stamps heartbeat_at=now; rewrite with an expired heartbeat to simulate STALE.
        stale_payload = stale_rec.model_dump(mode="json")
        stale_payload["heartbeat_at"] = time.time() - 3600.0
        host_path.write_text(json.dumps(stale_payload), encoding="utf-8")
        state_store.invalidate_state_cache(isolated_config_root)
        liv, _ = state_store.liveness(isolated_config_root)
        assert liv is state_store.Liveness.STALE
        assert backend_mod.is_companion_process(unrelated.pid) is False

        monkeypatch.setattr(
            backend_mod,
            "verify_staged_companion",
            lambda path, **kw: CompanionProbeResult(
                ok=True,
                path=app_bundle,
                proto=1,
                platform="darwin",
                arch="arm64",
                bundle_id="com.local-operator.computer",
                version="0.79.28",
            ),
        )

        new_rec = state_store.ComputerHostState(
            instance_id="inst-fresh-after-stale",
            pid=os.getpid(),
            port=54329,
            session_key=secrets.token_hex(32),
            platform="darwin",
            arch="arm64",
            app_version="0.79.28",
        )

        def fake_popen(cmd: list[str], **kwargs: Any) -> object:
            del cmd, kwargs
            state_store.publish(new_rec, isolated_config_root)
            return object()

        monkeypatch.setattr(backend_mod.subprocess, "Popen", fake_popen)

        async def fake_health(self: ComputerHostClient, current: Any, **kw: Any) -> Any:
            del self, kw
            return {"ok": True, "ready": True, "instance_id": current.instance_id}

        monkeypatch.setattr(ComputerHostClient, "probe_health", fake_health)

        async with ComputerHostClient(root=isolated_config_root, staged_path=app_bundle) as client:
            launched = await client.launch_verified_companion(timeout_s=2.0)
            assert launched.instance_id == "inst-fresh-after-stale"

        # Unrelated process MUST still be alive (never signaled by launch_verified_companion!).
        assert unrelated.poll() is None
    finally:
        _terminate_test_process(unrelated)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["unset_env", "unredirected_env", "unredirected_root"])
async def test_launch_verified_companion_uses_macos_open_for_unredirected_default_root(
    case: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real unredirected ~/.local-operator root launches via /usr/bin/open -g -n -a for TCC."""
    import local_operator.computer_use.backend as backend_mod

    fake_home = (tmp_path / "real-user-home").resolve()
    fake_default = (fake_home / ".local-operator").resolve()
    fake_default.mkdir(parents=True)

    app_bundle = tmp_path / "Local Operator Computer.app"
    macos_dir = app_bundle / "Contents" / "MacOS"
    macos_dir.mkdir(parents=True)
    exe = macos_dir / "LocalOperatorComputer"
    exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    exe.chmod(0o755)

    monkeypatch.setattr(backend_mod.sys, "platform", "darwin")
    monkeypatch.setattr(backend_mod, "_unredirected_user_config_dir", lambda: fake_default)
    monkeypatch.setattr(backend_mod, "find_companion_pids_for_root", lambda _root=None: [])
    monkeypatch.setenv("HOME", str(fake_home))

    client_root: Path | None = None
    if case == "unset_env":
        monkeypatch.delenv("LOCAL_OPERATOR_CONFIG_DIR", raising=False)
        client_root = None
    elif case == "unredirected_env":
        # Live `lop` shells export LOCAL_OPERATOR_CONFIG_DIR=~/.local-operator
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(fake_default))
        client_root = None
    elif case == "unredirected_root":
        # Live ComputerUseWorkerController passes root=Path("~/.local-operator")
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(fake_default))
        client_root = fake_default

    monkeypatch.setattr(
        backend_mod,
        "verify_staged_companion",
        lambda path, **kw: CompanionProbeResult(
            ok=True,
            path=app_bundle,
            proto=1,
            platform="darwin",
            arch="arm64",
            bundle_id="com.local-operator.computer",
            version="0.79.31",
        ),
    )

    spawned_cmds: list[list[str]] = []

    def fake_popen(cmd: list[str], **kwargs: Any) -> object:
        del kwargs
        spawned_cmds.append(list(cmd))
        state_store.publish(
            state_store.ComputerHostState(
                instance_id=f"inst-open-{case}",
                pid=os.getpid(),
                port=54331,
                session_key=secrets.token_hex(32),
                platform="darwin",
                arch="arm64",
                app_version="0.79.31",
            ),
            fake_default,
        )
        return object()

    monkeypatch.setattr(backend_mod.subprocess, "Popen", fake_popen)

    async def fake_health(self: ComputerHostClient, current: Any, **kw: Any) -> Any:
        del self, kw
        return {"ok": True, "ready": True, "instance_id": current.instance_id}

    monkeypatch.setattr(ComputerHostClient, "probe_health", fake_health)

    async with ComputerHostClient(root=client_root, staged_path=app_bundle) as client:
        rec = await client.launch_verified_companion(timeout_s=2.0)
        assert rec.instance_id == f"inst-open-{case}"

    assert spawned_cmds == [
        ["/usr/bin/open", "-g", "-n", "-a", str(app_bundle), "--args", "--daemon"]
    ]


def test_should_launch_via_macos_open_guards_redirections_and_platform(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """should_launch_via_macos_open rejects redirected HOME/root/env, non-.app, and non-Darwin."""
    import local_operator.computer_use.backend as backend_mod

    fake_home = (tmp_path / "real-home").resolve()
    fake_default = (fake_home / ".local-operator").resolve()
    redirected_home = (tmp_path / "iso-home").resolve()
    redirected_cfg = (tmp_path / "iso-cfg").resolve()
    app_bundle = tmp_path / "Local Operator Computer.app"
    raw_bin = tmp_path / "LocalOperatorComputer"

    monkeypatch.setattr(backend_mod.sys, "platform", "darwin")
    monkeypatch.setattr(backend_mod, "_unredirected_user_config_dir", lambda: fake_default)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("LOCAL_OPERATOR_CONFIG_DIR", raising=False)

    assert backend_mod.should_launch_via_macos_open(app_bundle, root=None) is True
    assert backend_mod.should_launch_via_macos_open(app_bundle, root=fake_default) is True

    # Redirected root -> False
    assert backend_mod.should_launch_via_macos_open(app_bundle, root=redirected_cfg) is False

    # Redirected LOCAL_OPERATOR_CONFIG_DIR -> False
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(redirected_cfg))
    assert backend_mod.should_launch_via_macos_open(app_bundle, root=None) is False

    # Redirected HOME -> False even if LOCAL_OPERATOR_CONFIG_DIR matches real_default
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(fake_default))
    monkeypatch.setenv("HOME", str(redirected_home))
    assert backend_mod.should_launch_via_macos_open(app_bundle, root=None) is False
    assert backend_mod.should_launch_via_macos_open(app_bundle, root=fake_default) is False

    # Restore HOME, test non-.app, non-darwin, and unavailable real_default
    monkeypatch.setenv("HOME", str(fake_home))
    assert backend_mod.should_launch_via_macos_open(raw_bin, root=None) is False

    monkeypatch.setattr(backend_mod.sys, "platform", "linux")
    assert backend_mod.should_launch_via_macos_open(app_bundle, root=None) is False

    monkeypatch.setattr(backend_mod.sys, "platform", "darwin")
    monkeypatch.setattr(backend_mod, "_unredirected_user_config_dir", lambda: None)
    assert backend_mod.should_launch_via_macos_open(app_bundle, root=None) is False


@pytest.mark.asyncio
async def test_lease_renew_forwards_and_validates_ttl_s(
    mock_computer_host: MockComputerHostServer,
) -> None:
    """lease_renew sends optional ttl_s inside /lease renew params and validates bounds."""
    async with ComputerHostClient(mock_computer_host.config_root) as client:
        acq = await client.lease_acquire(
            mode="input",
            target=Target(app_id="com.example.Notes"),
            ttl_s=60,
            session_id="sess-renew",
        )
        lease_id = str(acq["lease_id"])

        await client.lease_renew(lease_id=lease_id, ttl_s=120, session_id="sess-renew")
        last_with_ttl = mock_computer_host.requests[-1]
        assert last_with_ttl["path"] == "/lease"
        assert last_with_ttl["envelope"]["lease_id"] == lease_id
        assert last_with_ttl["envelope"]["params"] == {"operation": "renew", "ttl_s": 120}

        await client.lease_renew(lease_id=lease_id, session_id="sess-renew")
        last_without_ttl = mock_computer_host.requests[-1]
        assert last_without_ttl["envelope"]["params"] == {"operation": "renew"}

        for bad_ttl in (4, 301, True, False):
            with pytest.raises(ValueError, match="ttl_s must be between 5 and"):
                await client.lease_renew(
                    lease_id=lease_id,
                    ttl_s=bad_ttl,
                    session_id="sess-renew",
                )


# --- Linux companion discovery & process recognition -------------------------


@pytest.mark.parametrize(
    ("command", "expected_args"),
    [
        # Linux staged binary spawned by absolute path (what the desktop app does).
        (
            "/home/u/.local/share/lop/computer/local-operator-computer --daemon "
            "--config-dir /home/u/.local-operator",
            "--daemon --config-dir /home/u/.local-operator",
        ),
        # Bare argv[0] resolved through PATH.
        ("local-operator-computer --config-dir=/tmp/cfg", "--config-dir=/tmp/cfg"),
        # Path containing spaces (packaged deb/rpm install under /opt).
        ("/opt/Local Operator/resources/computer/local-operator-computer --daemon", "--daemon"),
        # Electron AppImage mount point.
        (
            "/tmp/.mount_LocalAbCdEf/resources/computer/local-operator-computer "
            "--config-dir /home/u/.local-operator",
            "--config-dir /home/u/.local-operator",
        ),
        # Windows binary name.
        (
            "local-operator-computer.exe --config-dir C:\\Users\\u\\.local-operator",
            "--config-dir C:\\Users\\u\\.local-operator",
        ),
        (
            "/opt/Local Operator/resources/computer/local-operator-computer.exe --daemon",
            "--daemon",
        ),
        # macOS bundle binary keeps matching.
        (
            "/Users/u/.local/share/lop/computer/Local Operator Computer.app/Contents/MacOS/"
            "LocalOperatorComputer --daemon",
            "--daemon",
        ),
        # No trailing args.
        ("/opt/Local Operator/resources/computer/local-operator-computer", ""),
    ],
)
def test_extract_companion_args_recognises_every_platform_binary(
    command: str, expected_args: str
) -> None:
    """Process recognition accepts Linux/Windows companion binary names next to macOS."""
    import local_operator.computer_use.backend as backend_mod

    assert backend_mod._extract_companion_args(command) == expected_args


@pytest.mark.parametrize(
    "command",
    [
        # Prefix-sharing names are not the companion binary.
        "local-operator-computer-helper --daemon",
        "/opt/Local Operator/resources/computer/local-operator-computer-helper --daemon",
        "/opt/Local Operator/resources/computer/local-operator-computer.bak --daemon",
        # A path passed to another binary (grep/sh/python) is not argv[0].
        "/usr/bin/grep /opt/Local Operator/resources/computer/local-operator-computer",
        "/bin/sh -c /opt/Local Operator/resources/computer/local-operator-computer --daemon",
        "/usr/bin/python3 -m pytest -k local-operator-computer",
        "vim /home/u/.local/share/lop/computer/local-operator-computer",
    ],
)
def test_extract_companion_args_rejects_wrappers_and_prefix_sharers(command: str) -> None:
    """The Linux/Windows names never match wrappers, search commands or lookalike binaries."""
    import local_operator.computer_use.backend as backend_mod

    assert backend_mod._extract_companion_args(command) is None


def test_linux_process_recognition_scopes_standalone_binary_pids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`is_companion_process` / `find_companion_pids_for_root` match Linux binary argv[0]."""
    import subprocess

    import local_operator.computer_use.backend as backend_mod

    root = (tmp_path / "cfg").resolve()
    other = (tmp_path / "other-cfg").resolve()
    linux_home = (tmp_path / "linux-home").resolve()
    root.mkdir()
    other.mkdir()
    linux_home.mkdir()

    staged_bin = "/home/u/.local/share/lop/computer/local-operator-computer"
    opt_bin = "/opt/Local Operator/resources/computer/local-operator-computer"
    appimage_bin = "/tmp/.mount_LocalAbCdEf/resources/computer/local-operator-computer"
    cmd_by_pid = {
        2001: f"{staged_bin} --daemon --config-dir {root}",
        2002: f"{staged_bin} --config-dir={root} --daemon",
        2003: f"{opt_bin} --config-dir {other}",
        # No --config-dir: the effective root comes from the process environment.
        2004: f"{appimage_bin} --daemon",
        2005: f"{staged_bin} --daemon --config-dir {root} --lo-computer-probe",
        2006: f"/usr/bin/grep {staged_bin}",
        2007: f"/bin/sh -c {staged_bin} --daemon",
        2008: f"{staged_bin}-helper --config-dir {root}",
    }
    ps_stdout = "\n".join(f"  {pid} {command}" for pid, command in cmd_by_pid.items())

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        del kwargs
        if "-axo" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=ps_stdout, stderr="")
        if "-p" in cmd:
            pid = int(cmd[cmd.index("-p") + 1])
            command = cmd_by_pid.get(pid)
            if command is None:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{command}\n", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unexpected")

    monkeypatch.setattr(backend_mod.sys, "platform", "linux")
    monkeypatch.setattr(backend_mod.subprocess, "run", fake_run)
    real_read_process_env = backend_mod._read_process_env
    monkeypatch.setattr(
        backend_mod,
        "_read_process_env",
        lambda pid, command: {"HOME": str(linux_home)} if pid == 2004 else None,
    )

    assert backend_mod.find_companion_pids_for_root(root) == [2001, 2002]
    assert backend_mod.find_companion_pids_for_root(other) == [2003]
    assert backend_mod.find_companion_pids_for_root(linux_home / ".local-operator") == [2004]
    assert backend_mod.find_companion_pids_for_root(tmp_path / "unused") == []

    assert backend_mod.is_companion_process(2001) is True
    assert backend_mod.is_companion_process(2003) is True
    # Probe runs, wrappers and lookalike binaries are never companion daemons.
    assert backend_mod.is_companion_process(2005) is False
    assert backend_mod.is_companion_process(2006) is False
    assert backend_mod.is_companion_process(2007) is False
    assert backend_mod.is_companion_process(2008) is False
    assert backend_mod.is_companion_process(2999) is False

    # The Linux env reader reads /proc/<pid>/environ and fails closed when unreadable.
    monkeypatch.setattr(backend_mod, "_read_process_env", real_read_process_env)
    assert backend_mod._read_process_env(2**31 - 1, f"{staged_bin} --daemon") is None


def test_linux_companion_path_candidates_staged_first_then_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Linux discovery keeps the staged path primary, then env/AppImage/install prefixes."""
    import local_operator.computer_use.backend as backend_mod

    monkeypatch.setattr(backend_mod.sys, "platform", "linux")
    home = (tmp_path / "home").resolve()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("LOCAL_OPERATOR_COMPUTER_BIN", raising=False)
    monkeypatch.delenv("APPDIR", raising=False)
    install_prefix = tmp_path / "opt-local-operator"
    monkeypatch.setattr(backend_mod, "_LINUX_INSTALL_PREFIXES", (install_prefix,))

    staged = home / ".local" / "share" / "lop" / "computer" / "local-operator-computer"
    install_bin = install_prefix / "resources" / "computer" / "local-operator-computer"
    assert backend_mod.default_staged_companion_path() == staged

    # Nothing installed: staged + install candidates, discovery falls back to the staged path.
    candidates = backend_mod.companion_path_candidates()
    assert [(c.source, c.path) for c in candidates] == [
        ("staged", staged),
        ("install", install_bin),
    ]
    assert backend_mod.discover_companion_path() == staged

    # Packaged install (or AppImage) found even though the desktop app never staged anything.
    install_bin.parent.mkdir(parents=True)
    install_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    assert backend_mod.discover_companion_path() == install_bin

    # Staged copy is primary again as soon as it exists.
    staged.parent.mkdir(parents=True)
    staged.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    assert backend_mod.discover_companion_path() == staged

    # AppImage mount and explicit env override join the ordered candidate list.
    appdir = tmp_path / "appimage-mount"
    env_bin = tmp_path / "dev-build" / "local-operator-computer"
    monkeypatch.setenv("APPDIR", str(appdir))
    monkeypatch.setenv("LOCAL_OPERATOR_COMPUTER_BIN", str(env_bin))
    candidates = backend_mod.companion_path_candidates()
    assert [(c.source, c.path) for c in candidates] == [
        ("staged", staged),
        ("env", env_bin),
        ("appimage", appdir / "resources" / "computer" / "local-operator-computer"),
        ("install", install_bin),
    ]

    # Without a staged copy, the explicit env override wins over AppImage/install.
    staged.unlink()
    env_bin.parent.mkdir(parents=True)
    env_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    appimage_bin = appdir / "resources" / "computer" / "local-operator-computer"
    appimage_bin.parent.mkdir(parents=True)
    appimage_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    assert backend_mod.discover_companion_path() == env_bin

    # AppImage mount is the fallback when no override is set.
    monkeypatch.delenv("LOCAL_OPERATOR_COMPUTER_BIN", raising=False)
    assert backend_mod.discover_companion_path() == appimage_bin


def test_macos_companion_discovery_ignores_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """macOS only ever discovers the staged .app bundle; an env override is not a candidate."""
    import local_operator.computer_use.backend as backend_mod

    monkeypatch.setattr(backend_mod.sys, "platform", "darwin")
    home = (tmp_path / "home").resolve()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("APPDIR", raising=False)
    override = tmp_path / "dev-build" / "LocalOperatorComputer"
    override.parent.mkdir(parents=True)
    override.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    monkeypatch.setenv("LOCAL_OPERATOR_COMPUTER_BIN", str(override))

    candidates = backend_mod.companion_path_candidates()
    assert [(c.source, c.path) for c in candidates] == [
        (
            "staged",
            home / ".local" / "share" / "lop" / "computer" / "Local Operator Computer.app",
        )
    ]
    assert backend_mod.discover_companion_path() == candidates[0].path


def test_linux_missing_companion_error_names_searched_paths_and_remedy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`verify_staged_companion()` on Linux says what it searched and how to fix it."""
    import local_operator.computer_use.backend as backend_mod

    monkeypatch.setattr(backend_mod.sys, "platform", "linux")
    home = (tmp_path / "home").resolve()
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("LOCAL_OPERATOR_COMPUTER_BIN", raising=False)
    monkeypatch.delenv("APPDIR", raising=False)
    install_prefix = tmp_path / "opt-local-operator"
    monkeypatch.setattr(backend_mod, "_LINUX_INSTALL_PREFIXES", (install_prefix,))

    staged = home / ".local" / "share" / "lop" / "computer" / "local-operator-computer"
    install_bin = install_prefix / "resources" / "computer" / "local-operator-computer"

    result = backend_mod.verify_staged_companion()
    assert result.ok is False
    assert result.path == staged
    assert result.error.startswith("staged companion not found (searched: ")
    assert str(staged) in result.error
    assert str(install_bin) in result.error
    assert "LOCAL_OPERATOR_COMPUTER_BIN" in result.error

    # An explicit path keeps the short, caller-owned error message.
    explicit = backend_mod.verify_staged_companion(tmp_path / "elsewhere" / "companion")
    assert explicit.error == "staged companion not found"


@pytest.mark.asyncio
async def test_linux_auto_start_uses_discovered_bundled_companion(
    isolated_config_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auto-start (no staged copy) launches the discovered Linux binary via `--daemon`."""
    import local_operator.computer_use.backend as backend_mod

    monkeypatch.setattr(backend_mod.sys, "platform", "linux")
    home = (tmp_path / "home").resolve()
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("LOCAL_OPERATOR_COMPUTER_BIN", raising=False)
    monkeypatch.delenv("APPDIR", raising=False)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(isolated_config_root))
    install_prefix = tmp_path / "opt-local-operator"
    monkeypatch.setattr(backend_mod, "_LINUX_INSTALL_PREFIXES", (install_prefix,))
    install_bin = install_prefix / "resources" / "computer" / "local-operator-computer"
    install_bin.parent.mkdir(parents=True)
    probe_json = json.dumps(
        {
            "ok": True,
            "proto": 1,
            "platform": "linux",
            "arch": "x64",
            "bundle_id": "com.local-operator.computer",
            "version": "0.9.9",
        }
    )
    install_bin.write_text(
        f"#!/bin/sh\nprintf '%s\\n' 'LOCAL_OPERATOR_COMPUTER_PROBE {probe_json}'\n",
        encoding="utf-8",
    )
    install_bin.chmod(0o755)

    probed_paths: list[Path] = []

    def fake_verify(path: Path | None, **kw: Any) -> CompanionProbeResult:
        del kw
        resolved = path if path is not None else backend_mod.discover_companion_path()
        probed_paths.append(resolved)
        return CompanionProbeResult(
            ok=True,
            path=resolved,
            proto=1,
            platform="linux",
            arch="x64",
            bundle_id="com.local-operator.computer",
            version="0.9.9",
        )

    # Auto-start (staged_path=None) verifies the *discovered* candidate.
    monkeypatch.setattr(backend_mod, "verify_staged_companion", fake_verify)

    spawned_cmds: list[list[str]] = []

    def fake_popen(cmd: list[str], **kwargs: Any) -> object:
        del kwargs
        spawned_cmds.append(list(cmd))
        state_store.publish(
            state_store.ComputerHostState(
                instance_id="inst-linux-launch",
                pid=os.getpid(),
                port=54321,
                session_key=secrets.token_hex(32),
                platform="linux",
                arch="x64",
            ),
            isolated_config_root,
        )
        return object()

    monkeypatch.setattr(backend_mod.subprocess, "Popen", fake_popen)

    async def fake_health(self: ComputerHostClient, current: Any, **kw: Any) -> Any:
        del self, kw
        return {"ok": True, "ready": True, "instance_id": current.instance_id}

    monkeypatch.setattr(ComputerHostClient, "probe_health", fake_health)

    async with ComputerHostClient(root=isolated_config_root) as client:
        rec = await client.launch_verified_companion(timeout_s=2.0)
        assert rec.instance_id == "inst-linux-launch"

    assert probed_paths == [install_bin]
    assert spawned_cmds == [[str(install_bin), "--daemon"]]


def test_linux_cli_status_and_start_use_discovered_binary(
    isolated_config_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`lop computer status|start` on Linux report searched paths, then launch what they find."""
    import argparse

    import local_operator.computer_use.backend as backend_mod
    from local_operator.computer_use import cli as computer_cli

    monkeypatch.setattr(backend_mod.sys, "platform", "linux")
    home = (tmp_path / "home").resolve()
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("LOCAL_OPERATOR_COMPUTER_BIN", raising=False)
    monkeypatch.delenv("APPDIR", raising=False)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(isolated_config_root))
    install_prefix = tmp_path / "opt-local-operator"
    monkeypatch.setattr(backend_mod, "_LINUX_INSTALL_PREFIXES", (install_prefix,))
    staged = home / ".local" / "share" / "lop" / "computer" / "local-operator-computer"
    bundled = install_prefix / "resources" / "computer" / "local-operator-computer"

    # 1) Nothing installed: JSON names every searched location, text output is actionable.
    assert computer_cli.main(argparse.Namespace(computer_command="status", json=True)) == 0
    snap = json.loads(capsys.readouterr().out)
    assert snap["staged"]["exists"] is False
    assert snap["staged"]["path"] == str(staged)
    assert snap["staged"]["source"] == "staged"
    assert snap["staged"]["searched"] == [str(staged), str(bundled)]

    assert computer_cli.main(argparse.Namespace(computer_command="status", json=False)) == 0
    text = capsys.readouterr().out
    assert f"Staged companion: not installed ({staged})" in text
    assert f"Also searched: {bundled}" in text
    assert "LOCAL_OPERATOR_COMPUTER_BIN" in text

    # `start` without --path goes through discovery and reports the searched paths,
    # not a bare "staged companion not found".
    assert (
        computer_cli.main(argparse.Namespace(computer_command="start", path=None, json=False)) == 1
    )
    err = capsys.readouterr().err
    assert "staged companion not found (searched: " in err
    assert str(bundled) in err
    assert "LOCAL_OPERATOR_COMPUTER_BIN" in err

    # 2) A probe-capable binary at the install prefix is discovered, verified, and started.
    probe_json = json.dumps(
        {
            "ok": True,
            "proto": 1,
            "platform": "linux",
            "arch": "x64",
            "bundle_id": "com.local-operator.computer",
            "version": "0.9.9",
        }
    )
    bundled.parent.mkdir(parents=True)
    bundled.write_text(
        f"#!/bin/sh\nprintf '%s\\n' 'LOCAL_OPERATOR_COMPUTER_PROBE {probe_json}'\n",
        encoding="utf-8",
    )
    bundled.chmod(0o755)

    assert computer_cli.main(argparse.Namespace(computer_command="status", json=True)) == 0
    snap = json.loads(capsys.readouterr().out)
    assert snap["staged"]["exists"] is True
    assert snap["staged"]["path"] == str(bundled)
    assert snap["staged"]["source"] == "install"
    assert snap["staged"]["verified"] is True
    assert snap["staged"]["version"] == "0.9.9"

    assert computer_cli.main(argparse.Namespace(computer_command="status", json=False)) == 0
    text = capsys.readouterr().out
    assert f"Staged companion: {bundled} [verified (v0.9.9)]" in text
    assert "Companion source: bundled with the installed desktop app" in text

    verified_paths: list[Path] = []

    def fake_verify(path: Path | None, **kw: Any) -> CompanionProbeResult:
        del kw
        # `lop computer start` without --path passes staged_path=None; the real
        # verify_staged_companion resolves it through companion discovery.
        resolved = path if path is not None else backend_mod.discover_companion_path()
        verified_paths.append(resolved)
        return CompanionProbeResult(
            ok=True,
            path=resolved,
            proto=1,
            platform="linux",
            arch="x64",
            bundle_id="com.local-operator.computer",
            version="0.9.9",
        )

    # `start` must verify/launch what discovery found (never a hardcoded staged path).
    monkeypatch.setattr(backend_mod, "verify_staged_companion", fake_verify)

    spawned_cmds: list[list[str]] = []

    def fake_popen(cmd: list[str], **kwargs: Any) -> object:
        del kwargs
        spawned_cmds.append(list(cmd))
        state_store.publish(
            state_store.ComputerHostState(
                instance_id="inst-linux-cli",
                pid=os.getpid(),
                port=54321,
                session_key=secrets.token_hex(32),
                platform="linux",
                arch="x64",
            ),
            isolated_config_root,
        )
        return object()

    monkeypatch.setattr(backend_mod.subprocess, "Popen", fake_popen)

    async def fake_health(self: ComputerHostClient, current: Any, **kw: Any) -> Any:
        del self, kw
        return {"ok": True, "ready": True, "instance_id": current.instance_id}

    monkeypatch.setattr(ComputerHostClient, "probe_health", fake_health)

    assert (
        computer_cli.main(argparse.Namespace(computer_command="start", path=None, json=False)) == 0
    )
    assert spawned_cmds == [[str(bundled), "--daemon"]]
    assert verified_paths == [bundled]
    out = capsys.readouterr().out
    assert "Local Operator Computer started (pid=" in out


def test_linux_host_unavailable_setup_reports_discovered_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The computer tool's setup error points at the discovered Linux binary, not a stale path."""
    import local_operator.computer_use.backend as backend_mod
    from local_operator.computer_use.tool import (
        ComputerParams,
        _computer_host_unavailable_result,
    )
    from local_operator.harness.types import TextContent

    monkeypatch.setattr(backend_mod.sys, "platform", "linux")
    home = (tmp_path / "home").resolve()
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("LOCAL_OPERATOR_COMPUTER_BIN", raising=False)
    monkeypatch.delenv("APPDIR", raising=False)
    install_prefix = tmp_path / "opt-local-operator"
    monkeypatch.setattr(backend_mod, "_LINUX_INSTALL_PREFIXES", (install_prefix,))
    bundled = install_prefix / "resources" / "computer" / "local-operator-computer"
    bundled.parent.mkdir(parents=True)
    bundled.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    result = _computer_host_unavailable_result(
        "Local Operator Computer is not running",
        params=ComputerParams(op="status"),
        config_dir=None,
    )
    setup = (result.details or {}).get("details", {}).get("setup", {})
    assert setup["staged_path"] == str(bundled)
    assert setup["start_command"] == "lop computer start"
    assert setup["status_command"] == "lop computer status"
    texts = [block.text for block in result.content if isinstance(block, TextContent)]
    assert any("lop computer status" in text for text in texts)


def test_linux_permissions_wizard_refuses_truthfully_without_spawning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The macOS drag-to-Settings wizard never spawns the Linux binary with an ignored flag."""
    import local_operator.computer_use.backend as backend_mod
    from local_operator.computer_use import cli as computer_cli

    monkeypatch.setattr(backend_mod.sys, "platform", "linux")
    spawned: list[list[str]] = []
    monkeypatch.setattr(
        computer_cli.subprocess,
        "Popen",
        lambda cmd, **kw: spawned.append(list(cmd)) or object(),
    )

    ok, message = computer_cli.launch_permissions_wizard(tmp_path / "local-operator-computer")
    assert ok is False
    assert "macOS-only" in message
    assert "lop computer permissions" in message
    assert spawned == []


def test_linux_permissions_status_points_at_computer_start_not_the_macos_wizard(
    isolated_config_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`lop permissions status` on Linux hints at `lop computer start`, not the macOS wizard."""
    import local_operator.computer_use.backend as backend_mod
    from local_operator import permissions_cli

    monkeypatch.setattr(backend_mod.sys, "platform", "linux")
    lines = permissions_cli._computer_companion_lines()
    hint = next(line for line in lines if "unavailable while companion is stopped" in line)
    assert "lop computer start" in hint
    assert "lop permissions wizard" not in hint
