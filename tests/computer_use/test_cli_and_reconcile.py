"""CLI (`lop computer`, `lop permissions`) and Session `_reconcile_computer_tool` tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pytest

from local_operator import permissions_cli
from local_operator.computer_use import cli as computer_cli
from local_operator.harness.types import ModelSpec
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from tests.computer_use.conftest import MockComputerHostServer


def _never_streams(request: Any, signal: Any) -> Any:
    async def gen():
        raise AssertionError("no LLM stream expected in reconcile unit test")
        yield

    return gen()


def test_lop_computer_cli_status_approvals_and_observe(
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

    # 2. `lop computer observe` fails closed before approval
    args_obs = parser.parse_args(["computer", "observe", "--app", "com.example.Notes", "--json"])
    assert computer_cli.main(args_obs) == 1
    assert "not approved" in capsys.readouterr().err

    # 3. `lop computer approvals grant` -> observe succeeds
    args_grant = parser.parse_args(
        ["computer", "approvals", "grant", "com.example.Notes", "--json"]
    )
    assert computer_cli.main(args_grant) == 0
    _ = json.loads(capsys.readouterr().out)

    assert computer_cli.main(args_obs) == 0
    obs = json.loads(capsys.readouterr().out)
    assert obs["observation_id"].startswith("obs-")
    assert any(n["ref"] == "e2" for n in obs["tree"]["nodes"])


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

    # Test `lop permissions wizard` dispatches to launch_permissions_wizard
    called: list[Any] = []
    monkeypatch.setattr(
        computer_cli,
        "launch_permissions_wizard",
        lambda path=None: (called.append(path) or True, "Wizard opened"),
    )
    rc_wiz = permissions_cli.permissions_command(
        argparse.Namespace(permissions_command="wizard", path=None)
    )
    assert rc_wiz == 0
    assert len(called) == 1
    assert "Wizard opened" in capsys.readouterr().out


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
