"""Discovery state (0700/0600 atomic host.json) and loopback backend client tests."""

from __future__ import annotations

import json
import os
import secrets
import stat
from pathlib import Path

import httpx
import pytest

from local_operator.computer_use import state as state_store
from local_operator.computer_use.backend import (
    ComputerHostClient,
    ComputerHostError,
    ComputerHostUnreachable,
    verify_staged_companion,
)
from local_operator.computer_use.protocol import (
    HEADER_INSTANCE_ID,
    HEADER_SESSION_KEY,
    AxAction,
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
    client = ComputerHostClient(mock_computer_host.config_root)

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
