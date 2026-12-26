"""v2 computer-use regressions: always-on tool, direct actions, desktop scope, one check."""

from __future__ import annotations

import os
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
    execute_safe_reflex_action,
)
from local_operator.computer_use.policy import ComputerPolicyStore, normalize_app_id
from local_operator.computer_use.tool import (
    ComputerParams,
    _OpContext,
    build_computer_tool,
)
from local_operator.computer_use.worker import ComputerUseWorkerController
from local_operator.harness.types import ToolContext, ToolResult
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
    result = await tool.execute("tc-setup", {"op": "apps", "operation": "list"}, None, None, ctx)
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


def test_computer_params_mode_enumerates_accepted_values() -> None:
    """The tool schema lists the accepted observe modes; invalid modes fail validation."""
    from pydantic import ValidationError

    from local_operator.computer_use.protocol import ObserveMode

    schema = ComputerParams.model_json_schema()
    mode_schema = schema["properties"]["mode"]
    enum_values: set[str] = set()
    for branch in mode_schema.get("anyOf", [mode_schema]):
        enum_values.update(branch.get("enum", ()))
    observe_modes: tuple[ObserveMode, ...] = (
        "ax",
        "ax_diff",
        "window_screenshot",
        "screenshot",
        "stream_frames",
        "ocr",
    )
    assert set(observe_modes) <= enum_values
    for mode in observe_modes:
        assert ComputerParams(op="observe", app_id=APP, mode=mode).mode == mode
    # The model's observed "both" now fails schema validation up front.
    with pytest.raises(ValidationError):
        ComputerParams.model_validate({"op": "observe", "app_id": APP, "mode": "both"})
    # Legacy lease_acquire mode alias still validates.
    assert ComputerParams(op="lease_acquire", mode="input").mode == "input"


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
        r["envelope"]["params"].get("operation") for r in host.requests if r["path"] == "/lease"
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


class _LegacyHost(MockComputerHostServer):
    """Companion predating the ``direct_actions`` capability (0.80.14 contract)."""

    @property
    def _caps(self) -> list[str]:
        return sorted(state_store.KNOWN_CAPABILITIES - {"direct_actions"})

    def publish_state(self) -> state_store.ComputerHostState:
        rec = state_store.ComputerHostState(
            instance_id=self.instance_id,
            pid=os.getpid(),
            port=self.port,
            session_key=self.session_key,
            platform="darwin",
            arch="arm64",
            app_version="0.80.14",
            capabilities=self._caps,
        )
        state_store.publish(rec, self.config_root)
        return rec

    def _dispatch(self, path: str, env: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        code, payload = super()._dispatch(path, env)
        if path == "/status" and code == 200:
            payload["result"]["capabilities"] = self._caps
        return code, payload


@pytest.mark.asyncio
async def test_frame_less_actions_gated_on_direct_actions_capability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A companion without ``direct_actions`` never receives a frame-less payload."""
    root = tmp_path / "config"
    root.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    host = _LegacyHost(root)
    controller = ComputerUseWorkerController(
        session_id="sess-legacy", config_dir=root, session_dir=tmp_path
    )
    tool = build_computer_tool(None, controller_override=controller)
    assert tool is not None
    ctx = _ctx(root)
    try:
        typed = await tool.execute(
            "tc-l-type",
            {"op": "act", "app_id": APP, "action": {"kind": "type", "text": "hi"}},
            None,
            None,
            ctx,
        )
        assert typed.is_error is True and typed.text
        assert typed.details is not None
        assert typed.details["code"] == "capability_unsupported"
        assert typed.details["details"]["capability"] == "direct_actions"
        assert typed.details["details"]["next_step"] == "observe_first_or_update_companion"
        assert "observe" in typed.text

        batched = await tool.execute(
            "tc-l-batch",
            {"op": "batch", "app_id": APP, "actions": [{"kind": "key", "keys": ["enter"]}]},
            None,
            None,
            ctx,
        )
        assert batched.is_error is True and batched.details is not None
        assert batched.details["code"] == "capability_unsupported"

        unbound_pointer = await tool.execute(
            "tc-l-click",
            {
                "op": "act",
                "app_id": APP,
                "action": {"kind": "click", "observation_id": "obs-1", "x": 10, "y": 20},
            },
            None,
            None,
            ctx,
        )
        assert unbound_pointer.is_error is True and unbound_pointer.details is not None
        assert unbound_pointer.details["code"] == "capability_unsupported"
        assert unbound_pointer.details["details"]["actions"] == ["click"]
        assert [r for r in host.requests if r["path"] in ("/act", "/batch")] == []

        obs = await tool.execute(
            "tc-l-obs", {"op": "observe", "app_id": APP, "mode": "ax"}, None, None, ctx
        )
        assert obs.is_error is False, obs.text
        assert obs.details is not None
        obs_id = obs.details["observation_id"]
        bound = await tool.execute(
            "tc-l-bound",
            {
                "op": "act",
                "app_id": APP,
                "action": {"kind": "type", "observation_id": obs_id, "text": "ok"},
            },
            None,
            None,
            ctx,
        )
        assert bound.is_error is False, bound.text
        sent = [r for r in host.requests if r["path"] == "/act"]
        assert sent and sent[-1]["envelope"]["params"]["action"]["observation_id"] == obs_id
    finally:
        await controller.dispose()
        host.close()


@pytest.mark.asyncio
async def test_read_only_ops_never_launch_the_companion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """permissions_guide and record_status stay read-only: they never launch the host."""
    root = tmp_path / "config"
    root.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))

    async def _no_launch(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("read-only op must never launch the companion")

    monkeypatch.setattr(ComputerHostClient, "launch_verified_companion", _no_launch)
    ctx = _ctx(root)
    tool = build_computer_tool(ctx)
    assert tool is not None
    for call_id, params in (
        ("tc-pg", {"op": "permissions_guide", "permission": "accessibility"}),
        ("tc-rs", {"op": "record_status"}),
    ):
        result = await tool.execute(call_id, params, None, None, ctx)
        assert result.is_error is True and result.details is not None
        assert result.details["code"] == "host_unavailable", result.text


@pytest.mark.asyncio
async def test_reflex_executes_every_admitted_pointer_action_and_requires_scroll_coords(
    tmp_path: Path,
) -> None:
    """Gate and executor agree: triple_click/hover/mouse_down/mouse_up run; scroll needs x/y."""
    store = ComputerPolicyStore(tmp_path)
    dispatched: list[dict[str, Any]] = []

    async def _dispatch(args: dict[str, Any]) -> ToolResult:
        dispatched.append(args)
        return ToolResult(tool_call_id="tc-reflex", details={"ok": True})

    for kind in ("triple_click", "hover", "mouse_down", "mouse_up", "scroll", "click"):
        decision = ReflexDecision(
            intent_class="safe_immediate_action",
            action_kind=kind,  # type: ignore[arg-type]
            x=40,
            y=60,
            scroll_dy=-120 if kind == "scroll" else 0,
            target_app_id=APP,
            confidence=0.9,
        )
        verdict = await evaluate_reflex_safety(
            decision,
            snapshot=_snapshot(),
            policy_store=store,
            decision_generation=1,
            current_generation=1,
            pending_card=False,
            system2_computer_active=False,
        )
        assert verdict.allowed is True, (kind, verdict.reason)
        ok, _worker_id, error = await execute_safe_reflex_action(
            decision,
            normalized_app_id=normalize_app_id(APP),
            controller=None,
            dispatch=_dispatch,
        )
        assert (ok, error) == (True, None), kind
        assert dispatched[-1]["action"]["kind"] == kind
        assert dispatched[-1]["action"]["x"] == 40 and dispatched[-1]["action"]["y"] == 60

    # Scroll without explicit coordinates is refused, never sent at (0, 0).
    coordless = ReflexDecision(
        intent_class="safe_immediate_action",
        action_kind="scroll",
        scroll_dy=-120,
        target_app_id=APP,
        confidence=0.9,
    )
    verdict = await evaluate_reflex_safety(
        coordless,
        snapshot=_snapshot(),
        policy_store=store,
        decision_generation=1,
        current_generation=1,
        pending_card=False,
        system2_computer_active=False,
    )
    assert verdict.allowed is False and verdict.reason == "missing_action_coordinates"
    before = len(dispatched)
    ok, _worker_id, error = await execute_safe_reflex_action(
        coordless, normalized_app_id=normalize_app_id(APP), controller=None, dispatch=_dispatch
    )
    assert (ok, error) == (False, "missing_action_coordinates")
    assert len(dispatched) == before
