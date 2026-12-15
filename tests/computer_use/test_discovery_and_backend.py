"""Discovery state (0700/0600 atomic host.json) and loopback backend client tests."""

from __future__ import annotations

import json
import os
import plistlib
import secrets
import stat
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
    assert not state_store.advertisable(root)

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
