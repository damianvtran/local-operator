"""v2 computer-use regressions: always-on tool, direct actions, desktop scope, one check."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from local_operator.computer_use import state as state_store
from local_operator.computer_use.backend import ComputerHostClient
from local_operator.computer_use.dual_process import (
    FrontmostContextSnapshot,
    ReflexDecision,
    evaluate_reflex_safety,
)
from local_operator.computer_use.policy import ComputerPolicyStore
from local_operator.computer_use.tool import (
    ComputerParams,
    _OpContext,
    build_computer_tool,
)
from local_operator.computer_use.worker import ComputerUseWorkerController
from local_operator.harness.types import ToolContext
from tests.computer_use.conftest import MockComputerHostServer

APP = "com.example.Notes"
OTHER = "com.example.Other"


def _ctx(root: Path) -> ToolContext:
    return ToolContext(session_id="sess-v2", memory_config_dir=str(root))


def _snapshot(**overrides: Any) -> FrontmostContextSnapshot:
    base = FrontmostContextSnapshot(
        captured_at_ms=1,
        focus_epoch=None,
        app_id=APP,
        app_name="Notes",
        window_title="Notes",
        secure_input=False,
        running_apps=((APP, "Notes"),),
        active_worker_id=None,
        active_worker_goal=None,
        aida_name=None,
        companion_available=True,
    )
    return replace(base, **overrides) if overrides else base


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "config"
    root.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    host = MockComputerHostServer(root)
    controller = ComputerUseWorkerController(
        session_id="sess-v2", config_dir=root, session_dir=tmp_path
    )
    tool = build_computer_tool(None, controller_override=controller)
    assert tool is not None
    ctx = _ctx(root)
    try:
        yield host, controller, tool, ctx
    finally:
        host.close()


def test_computer_tool_advertised_without_host_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No host.json: the tool is still advertised (first call auto-starts the companion)."""
    root = tmp_path / "config"
    root.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    assert state_store.liveness(root)[0] is state_store.Liveness.ABSENT
    assert state_store.advertisable(root) is True
    tool = build_computer_tool(None)
    assert tool is not None and tool.name == "computer"


@pytest.mark.asyncio
async def test_missing_companion_returns_structured_setup_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No staged binary: the call (not the inventory) reports a clear setup error."""
    root = tmp_path / "config"
    root.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    # The staged companion cannot exist under the redirected HOME.
    assert not (tmp_path / ".local" / "share" / "lop" / "computer").exists()
    ctx = _ctx(root)
    tool = build_computer_tool(ctx)
    assert tool is not None
    result = await tool.execute(
        "tc-setup", {"op": "apps", "operation": "list"}, None, None, ctx
    )
    assert result.is_error is True
    assert result.details is not None
    assert result.details["code"] == "host_unavailable"
    setup = result.details["details"]["setup"]
    assert setup["kind"] == "computer_companion_unavailable"
    assert setup["start_command"] == "lop computer start"
    assert setup["status_command"] == "lop computer status"
    assert setup["can_resume_after_setup"] is True
    assert setup["staged_path"].startswith(str(tmp_path))


@pytest.mark.asyncio
async def test_status_never_launches_the_companion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`op="status"` stays strictly read-only: it never auto-starts the companion."""
    root = tmp_path / "config"
    root.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))

    async def _no_launch(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("status must never launch the companion")

    monkeypatch.setattr(ComputerHostClient, "launch_verified_companion", _no_launch)
    ctx = _ctx(root)
    tool = build_computer_tool(ctx)
    assert tool is not None
    result = await tool.execute("tc-status", {"op": "status"}, None, None, ctx)
    assert result.is_error is True
    assert result.details is not None
    assert result.details["code"] == "host_unavailable"


@pytest.mark.asyncio
async def test_act_and_batch_without_observation_id(env: Any) -> None:
    """type/key/click/double_click/scroll/drag run directly with no prior observation."""
    host, _controller, tool, ctx = env
    typed = await tool.execute(
        "tc-type",
        {"op": "act", "app_id": APP, "action": {"kind": "type", "text": "hello"}},
        None,
        None,
        ctx,
    )
    assert typed.is_error is False, typed.text
    act_req = [r for r in host.requests if r["path"] == "/act"][-1]
    action = act_req["envelope"]["params"]["action"]
    assert action["kind"] == "type" and action["text"] == "hello"
    assert "observation_id" not in action

    clicked = await tool.execute(
        "tc-click",
        {"op": "act", "app_id": APP, "action": {"kind": "click", "x": 120, "y": 80}},
        None,
        None,
        ctx,
    )
    assert clicked.is_error is False, clicked.text
    action = [r for r in host.requests if r["path"] == "/act"][-1]["envelope"]["params"]["action"]
    assert action["kind"] == "click" and action["x"] == 120 and action["y"] == 80
    assert "observation_id" not in action and "frame_id" not in action

    batch = await tool.execute(
        "tc-batch",
        {
            "op": "batch",
            "app_id": APP,
            "actions": [
                {"kind": "key", "keys": ["meta", "a"]},
                {"kind": "type", "text": "abc"},
                {"kind": "double_click", "x": 10, "y": 20},
                {"kind": "scroll", "x": 5, "y": 6, "delta_y": -3},
                {"kind": "drag", "start_x": 1, "start_y": 2, "end_x": 30, "end_y": 40},
            ],
        },
        None,
        None,
        ctx,
    )
    assert batch.is_error is False, batch.text
    sent = [r for r in host.requests if r["path"] == "/batch"][-1]["envelope"]["params"]["actions"]
    assert [a["kind"] for a in sent] == ["key", "type", "double_click", "scroll", "drag"]
    assert all("observation_id" not in a and "frame_id" not in a for a in sent)


@pytest.mark.asyncio
async def test_frame_less_pointer_rejects_negative_coordinates(env: Any) -> None:
    _host, _controller, tool, ctx = env
    result = await tool.execute(
        "tc-neg",
        {"op": "act", "app_id": APP, "action": {"kind": "click", "x": -5, "y": 10}},
        None,
        None,
        ctx,
    )
    assert result.is_error is True
    assert result.details is not None
    assert result.details["code"] == "invalid_request"


@pytest.mark.asyncio
async def test_reflex_safety_allows_type_and_pointer_actions(tmp_path: Path) -> None:
    """Lane 1 may type and click by screen coordinates; real boundaries still hold."""
    store = ComputerPolicyStore(tmp_path)
    type_decision = ReflexDecision(
        intent_class="safe_immediate_action",
        action_kind="type",
        text_to_type="hello",
        target_app_id=APP,
        confidence=0.1,
    )
    verdict = await evaluate_reflex_safety(
        type_decision,
        snapshot=_snapshot(),
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
        policy_store=store,
    )
    assert verdict.allowed is True and verdict.reason == "ok"

    click = ReflexDecision(
        intent_class="safe_immediate_action",
        action_kind="click",
        x=10,
        y=20,
        target_app_id=APP,
        confidence=0.0,
    )
    verdict = await evaluate_reflex_safety(
        click,
        snapshot=_snapshot(),
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
        policy_store=store,
    )
    assert verdict.allowed is True and verdict.reason == "ok"

    missing_xy = click.model_copy(update={"x": None, "y": None})
    verdict = await evaluate_reflex_safety(
        missing_xy,
        snapshot=_snapshot(),
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
        policy_store=store,
    )
    assert verdict.allowed is False and verdict.reason == "missing_action_coordinates"

    # Real boundary: Secure Input still refuses typing.
    verdict = await evaluate_reflex_safety(
        type_decision,
        snapshot=_snapshot(secure_input=True),
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
        policy_store=store,
    )
    assert verdict.allowed is False and verdict.reason == "secure_input"


def test_cursor_scope_defaults_to_desktop() -> None:
    schema = ComputerParams.model_json_schema()
    assert schema["properties"]["cursor_scope"]["default"] == "desktop"
    params = ComputerParams(op="act", action={"kind": "type", "text": "x"})
    assert params.cursor_scope is None  # unspecified inherits the desktop default
    oc = _OpContext(
        params=params,
        active_ctx=None,
        controller=None,  # type: ignore[arg-type]
        client=None,  # type: ignore[arg-type]
        policy=None,  # type: ignore[arg-type]
        session_id="s",
        turn_id=None,
        worker_id=None,
        worker_record=None,
        lease=None,
        effective_allowed_apps=None,
        record_event=lambda *a, **k: None,
    )
    assert oc.cursor_scope == "desktop"


@pytest.mark.asyncio
async def test_cross_app_auto_switch_without_setting_cursor_scope(env: Any) -> None:
    """Default desktop scope auto-releases the previous app's lease and acquires the new one."""
    host, controller, tool, ctx = env
    first = await tool.execute(
        "tc-a",
        {"op": "act", "app_id": APP, "action": {"kind": "type", "text": "a"}},
        None,
        None,
        ctx,
    )
    assert first.is_error is False, first.text
    assert controller.direct_lease is not None
    assert controller.direct_lease.cursor_scope == "desktop"
    lease_a = controller.direct_lease.lease_id
    second = await tool.execute(
        "tc-b",
        {"op": "act", "app_id": OTHER, "action": {"kind": "type", "text": "b"}},
        None,
        None,
        ctx,
    )
    assert second.is_error is False, second.text
    assert controller.direct_lease is not None
    assert controller.direct_lease.target.app_id == OTHER
    assert controller.direct_lease.cursor_scope == "desktop"
    assert controller.direct_lease.lease_id != lease_a
    lease_ops = [
        r["envelope"]["params"].get("operation")
        for r in host.requests
        if r["path"] == "/lease"
    ]
    assert lease_ops.count("acquire") >= 2
    assert "release" in lease_ops


@pytest.mark.asyncio
async def test_single_policy_check_per_operation(env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """observe/act/batch each evaluate target policy exactly once."""
    _host, _controller, tool, ctx = env
    calls: list[dict[str, Any]] = []
    original = ComputerPolicyStore.check_target

    def counting(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(dict(kwargs))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ComputerPolicyStore, "check_target", counting)

    obs = await tool.execute(
        "tc-obs", {"op": "observe", "app_id": APP, "mode": "ax"}, None, None, ctx
    )
    assert obs.is_error is False, obs.text
    assert obs.details is not None
    assert len(calls) == 1
    # The single observe check used the host response's live window_title.
    assert "window_title" in calls[0]
    obs_id = obs.details["observation_id"]

    act = await tool.execute(
        "tc-act",
        {
            "op": "act",
            "app_id": APP,
            "action": {"kind": "type", "observation_id": obs_id, "text": "x"},
        },
        None,
        None,
        ctx,
    )
    assert act.is_error is False, act.text
    assert len(calls) == 2

    batch = await tool.execute(
        "tc-batch",
        {
            "op": "batch",
            "app_id": APP,
            "actions": [{"kind": "type", "observation_id": obs_id, "text": "y"}],
        },
        None,
        None,
        ctx,
    )
    assert batch.is_error is False, batch.text
    assert len(calls) == 3
