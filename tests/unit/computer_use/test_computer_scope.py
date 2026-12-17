"""Real dispatcher/HTTP boundaries, with an isolated synthetic proto 1 companion."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from local_operator.computer_use.tool import build_computer_tool
from local_operator.computer_use.worker import (
    ComputerUseWorkerController,
    ComputerUseWorkerRecord,
)
from local_operator.harness.types import AgentTool, StreamEndEvent, ToolContext
from tests.computer_use.conftest import MockComputerHostServer

APP = "com.example.Notes"
OTHER = "com.example.Other"
WINDOW = {"app_id": APP, "window_id": "w1"}
PRESS = {"kind": "ax_action", "observation_id": "obs-1", "ref": "e2", "ax_op": "press"}
SCOPE = "X-Lop-Cursor-Scope"


class _Host(MockComputerHostServer):
    platform = "darwin"
    background_ax = True
    bad_echo: dict[str, Any] | None = None

    def _dispatch(self, path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        code, payload = super()._dispatch(path, env)
        if path == "/status":
            payload["result"]["platform"] = self.platform
            if self.background_ax:
                payload["result"]["capabilities"].append("background_ax")
        elif path == "/lease" and env["params"]["operation"] == "acquire":
            if self.bad_echo is not None:
                payload["result"]["lease"].update(self.bad_echo)
        elif path in ("/act", "/batch") and code == 200:
            # Exercise the real extra observation RPC when inline diffs are unavailable.
            payload["result"].pop("post_observation", None)
        return code, payload

    @property
    def scopes(self) -> list[tuple[str, str | None]]:
        return [(r["path"], r["headers"].get(SCOPE)) for r in self.requests]


@pytest_asyncio.fixture
async def rig(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[tuple[_Host, ComputerUseWorkerController, AgentTool]]:
    root = tmp_path / "config"
    root.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    host = _Host(root)
    controller = ComputerUseWorkerController(session_id="s1", config_dir=root, session_dir=tmp_path)
    tool = build_computer_tool(None, controller_override=controller)
    assert tool is not None
    try:
        yield host, controller, tool
    finally:
        await controller.dispose()
        host.close()


async def _call(
    tool: AgentTool, op: str, *, error: str | None = None, **args: Any
) -> dict[str, Any]:
    result = await tool.execute("tc", {"op": op, **args}, None, None, ToolContext(session_id="s1"))
    assert result.is_error == (error is not None), result.text
    assert result.details is not None
    if error:
        assert result.details["code"] == error, result.text
    return result.details


@pytest.mark.asyncio
async def test_explicit_desktop_only_follows_its_lease_and_automatic_observations(rig):
    host, controller, tool = rig
    await _call(tool, "observe", **WINDOW, app_ids=[APP, OTHER])
    await _call(tool, "observe", **WINDOW)
    await _call(tool, "apps", operation="list", cursor_scope="desktop")
    await _call(tool, "lease_acquire", **WINDOW, cursor_scope="desktop")
    await _call(tool, "apps", operation="focus", **WINDOW)
    await _call(tool, "apps", operation="launch", **WINDOW)
    await _call(tool, "act", action=PRESS, return_diff=True)
    await _call(tool, "batch", actions=[PRESS], return_diff=True)
    await _call(tool, "observe", app_id=APP, cursor_scope="app")
    host.next_observe_error = (403, "permission_denied", "fixture denial", {})
    await _call(tool, "ground", target_description="tab", error="permission_denied")
    await _call(tool, "observe", app_id=OTHER, app_ids=[OTHER], error="policy_denied")
    await _call(tool, "act", action=PRESS, app_ids=[OTHER], error="policy_denied")
    await _call(tool, "lease_release")
    await _call(tool, "observe", app_id=OTHER)
    assert host.scopes == [
        ("/observe", None),
        ("/observe", None),
        ("/apps", None),
        ("/lease", "desktop"),
        ("/apps", "desktop"),
        ("/apps", "desktop"),
        ("/act", "desktop"),
        ("/observe", "desktop"),
        ("/batch", "desktop"),
        ("/observe", "desktop"),
        ("/observe", None),
        ("/observe", "desktop"),
        ("/lease", None),
        ("/observe", None),
    ]
    assert host.requests[3]["envelope"]["params"] == {
        "operation": "acquire",
        "mode": "input",
        "target": WINDOW,
    }
    assert all("cursor_scope" not in json.dumps(r["envelope"]) for r in host.requests)
    await _call(tool, "lease_acquire", mode="stream", app_id=APP, cursor_scope="desktop")
    await controller.cleanup_turn()
    await _call(tool, "observe", app_id=OTHER)
    assert host.scopes[-3:] == [("/lease", "desktop"), ("/lease", None), ("/observe", None)]


@pytest.mark.asyncio
async def test_background_rejects_mixed_batch_and_conflicting_or_unbound_requests(rig):
    host, controller, tool = rig
    for bad in (
        {"mode": "approved"},
        {"lease_mode": "approved"},
        {"mode": "background", "lease_mode": "input"},
    ):
        await _call(tool, "lease_acquire", **WINDOW, **bad, error="invalid_request")
    await _call(tool, "lease_acquire", app_id=APP, lease_mode="background", error="invalid_request")
    await _call(
        tool, "act", **WINDOW, action=PRESS, lease_mode="background", error="lease_required"
    )
    assert not host.requests
    await _call(tool, "observe", **WINDOW)
    await _call(tool, "lease_acquire", **WINDOW, lease_mode="background", cursor_scope="desktop")
    assert host.requests[-1]["envelope"]["params"] == {
        "operation": "acquire",
        "mode": "background",
        "target": WINDOW,
    }
    active = (await controller.client.status(session_id="s1")).active_lease
    assert active and active.mode == "background"
    before = len(host.requests)
    for unsafe in [
        *[{**PRESS, "ax_op": op} for op in ("focus", "raise", "show_menu")],
        {"kind": "key", "observation_id": "obs-1", "keys": ["enter"]},
        {"kind": "type", "observation_id": "obs-1", "text": "draft"},
        {"kind": "click", "observation_id": "obs-1", "frame_id": "f1", "x": 1, "y": 2},
    ]:
        await _call(tool, "act", action=unsafe, error="policy_denied")
        denied = await _call(tool, "batch", actions=[PRESS, unsafe], error="policy_denied")
        assert denied["details"] == {"failed_index": 1, "completed": 0, "remaining": 2}
    for op in ("focus", "launch"):
        await _call(tool, "apps", app_id=APP, operation=op, error="policy_denied")
    await _call(tool, "observe", app_id=APP, mode="screenshot", error="policy_denied")
    await _call(tool, "act", action=PRESS, window_id="w2", error="policy_denied")
    await _call(tool, "act", action=PRESS, lease_id="other", error="policy_denied")
    await _call(tool, "lease_acquire", **WINDOW, lease_mode="input", error="desktop_busy")
    assert len(host.requests) == before
    await _call(tool, "act", action=PRESS, cursor_scope="desktop")
    await _call(
        tool,
        "batch",
        actions=[
            {**PRESS, "ax_op": "set_value", "value": "fixture"},
            {"kind": "wait_until", "observation_id": "obs-1", "until": "ax_change"},
            {"kind": "wait", "observation_id": "obs-1", "duration_ms": 1},
        ],
    )
    await _call(tool, "observe", app_id=APP)
    assert all(r["envelope"]["params"]["target"] == WINDOW for r in host.requests[before:])
    assert all(scope is None for _, scope in host.scopes)


@pytest.mark.asyncio
async def test_background_requires_capability_and_verified_echo_no_downgrade(rig):
    host, controller, tool = rig
    for platform, cap in [("darwin", False), ("linux", True)]:
        host.platform, host.background_ax = platform, cap
        await _call(
            tool, "lease_acquire", **WINDOW, lease_mode="background", error="capability_unsupported"
        )
    assert host.scopes == [("/status", None), ("/status", None)]
    host.platform = "win32"
    for echo in [
        {"mode": "input"},
        {"mode": None},
        {"target": None},
        {"target": {**WINDOW, "app_id": OTHER}},
        {"target": {**WINDOW, "window_id": "w2"}},
        {"lease_id": "other"},
        {"worker_id": "other"},
        {"session_id": "other"},
    ]:
        host.bad_echo = echo
        await _call(
            tool, "lease_acquire", **WINDOW, mode="background", error="capability_unsupported"
        )
        assert controller.direct_lease_id is None and host.active_lease is None
    host.bad_echo = {"target": {**WINDOW, "app_id": APP.lower()}}
    await _call(tool, "lease_acquire", **WINDOW, mode="background")
    modes = [
        r["envelope"]["params"]["mode"] for r in host.requests if "mode" in r["envelope"]["params"]
    ]
    assert modes == ["background"] * 9


@pytest.mark.asyncio
async def test_interrupted_direct_lease_does_not_resume_or_reuse_desktop_scope(rig):
    host, controller, tool = rig
    await _call(tool, "lease_acquire", **WINDOW, cursor_scope="desktop")
    await _call(tool, "observe", **WINDOW)
    host.user_interrupt_next_act = True
    await _call(tool, "act", action=PRESS, error="user_interrupted")
    assert controller.direct_lease_id is None
    await _call(tool, "observe", **WINDOW)
    await _call(tool, "act", action=PRESS, error="user_interrupted")
    await _call(tool, "lease_acquire", **WINDOW, error="user_interrupted")
    assert host.scopes[-2:] == [("/act", "desktop"), ("/observe", None)]
    await controller.cleanup_turn()
    await _call(tool, "lease_acquire", **WINDOW)
    assert host.scopes[-1] == ("/lease", None)


@pytest.mark.asyncio
async def test_single_window_worker_cannot_escape_on_release_pause_or_interrupt(rig):
    host, controller, tool = rig
    ready = asyncio.Event()
    child_tools: list[AgentTool] = []

    async def run(record: ComputerUseWorkerRecord, child: AgentTool) -> None:
        child_tools.append(child)
        ready.set()
        await asyncio.Event().wait()

    controller._runner_factory = run
    parent = build_computer_tool(None, allowed_app_ids=[APP, OTHER], controller_override=controller)
    assert parent is not None
    start = await _call(parent, "worker_start", goal="Inspect fixture", app_id=APP)
    await ready.wait()
    child = child_tools[0]
    assert start["app_ids"] == [APP.lower()] and start["required_mode"] == "background"
    await _call(child, "lease_acquire", **WINDOW, lease_mode="input", error="policy_denied")
    await _call(child, "lease_acquire", **WINDOW, mode="stream", error="policy_denied")
    await _call(
        child, "lease_acquire", app_id=OTHER, window_id="w2", app_ids=[OTHER], error="policy_denied"
    )
    await _call(child, "lease_release", lease_id="other", error="policy_denied")
    await _call(child, "apps", operation="focus", app_id=APP, error="policy_denied")
    assert not host.requests
    listing = await _call(child, "apps", operation="list")
    assert listing["apps"][0]["windows"][0]["window_id"] == "w1"
    await _call(child, "lease_acquire", **WINDOW, cursor_scope="desktop")
    await _call(child, "observe", app_id=APP)
    await _call(child, "act", action=PRESS, lease_id="cli", error="policy_denied")
    await _call(child, "lease_release")
    await _call(child, "lease_acquire", app_id=APP, window_id="w2", error="policy_denied")
    await _call(child, "lease_acquire", **WINDOW)
    await controller.steer(start["worker_id"], command="pause")
    assert host.active_lease is None
    await controller.steer(start["worker_id"], command="resume")
    await _call(child, "lease_acquire", **WINDOW, mode="input", error="policy_denied")
    await _call(child, "lease_acquire", **WINDOW)
    host.user_interrupt_next_act = True
    await _call(child, "act", action=PRESS, error="user_interrupted")
    await _call(child, "lease_acquire", **WINDOW, error="user_interrupted")
    assert host.scopes[-1] == ("/act", None)
    assert all(scope is None for _, scope in host.scopes)
    assert all(r["envelope"]["worker_id"] == start["worker_id"] for r in host.requests)


@pytest.mark.asyncio
async def test_desktop_worker_keeps_scope_not_authority_across_apps(rig):
    host, controller, tool = rig

    async def run(record: ComputerUseWorkerRecord, child: AgentTool) -> str:
        for app in (APP, OTHER):
            await _call(child, "lease_acquire", app_id=app)
            await _call(child, "observe", app_id=app)
            await _call(
                child, "observe", app_id="outside", app_ids=["outside"], error="policy_denied"
            )
            await _call(child, "lease_release")
        return "done"

    controller._runner_factory = run
    start = await _call(
        tool,
        "worker_start",
        goal="Inspect two fixtures",
        app_id=APP,
        app_ids=[APP, OTHER],
        cursor_scope="desktop",
        lease_mode="input",
    )
    worker = controller.get_record(start["worker_id"])
    assert worker and worker._custom_task
    await worker._custom_task
    assert worker.state == "completed", worker.last_error
    assert host.scopes == [("/lease", "desktop"), ("/observe", "desktop"), ("/lease", None)] * 2


@pytest.mark.asyncio
async def test_real_eval_bridge_preserves_explicit_scope_without_inheriting_label(rig, tmp_path):
    from local_operator.tools import eval as eval_tool
    from local_operator.tools.registry import create_tools
    from tests.unit.harness.test_tool_call_analytics import _calls, _run

    host, controller, _ = rig
    ctx = ToolContext(
        session_id="s1", memory_config_dir=str(host.config_root), computer_worker=controller
    )
    code = f"""tool("computer", op="lease_acquire", app_id="{APP}", cursor_scope="desktop")
tool("computer", op="observe", app_id="{APP}")
tool("computer", op="lease_release")"""
    try:
        recorded = await _run(
            _calls((0, "eval-1", "eval", json.dumps({"code": code, "i": "Outer private task"})))
            + [StreamEndEvent(stop_reason="toolUse")],
            create_tools(ctx, ["eval", "computer"]),
            cwd=str(tmp_path),
            computer_worker=controller,
        )
    finally:
        await eval_tool.close_session_kernel("s1")
    assert [(name, origin, fault) for name, origin, fault, _ in recorded] == [
        ("computer", "nested", ""),
        ("computer", "nested", ""),
        ("computer", "nested", ""),
        ("eval", "model", ""),
    ]
    assert host.scopes == [("/lease", "desktop"), ("/observe", "desktop"), ("/lease", None)]
    assert all("X-Lop-Cursor-Intent" not in r["headers"] for r in host.requests)
