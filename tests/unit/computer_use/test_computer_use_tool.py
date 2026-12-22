"""Unit tests for computer tool op='ground', permission_handoff, and proto 1 extensions."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from local_operator.computer_use.backend import ComputerHostClient
from local_operator.computer_use.policy import ComputerPolicyStore
from local_operator.computer_use.protocol import (
    CursorStateParams,
    DirectEvent,
    DirectEventsParams,
    Target,
    VoiceLatencyMetrics,
)
from local_operator.computer_use.system1 import System1VisualAdapter
from local_operator.computer_use.tool import build_computer_tool
from local_operator.computer_use.trajectory import TrajectoryStore
from local_operator.computer_use.worker import (
    COMPUTER_WORKER_SYSTEM_INSTRUCTIONS,
    WORKER_ALLOWED_COMPUTER_OPS,
    ComputerUseWorkerController,
    ComputerUseWorkerRecord,
)
from local_operator.harness.intent import CURRENT_TOOL_INTENT, ToolNarration
from local_operator.harness.types import ToolContext
from tests.computer_use.conftest import MockComputerHostServer


@pytest.fixture()
def isolated_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "config"
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    for var in (
        "RADIENT_API_KEY",
        "TYPESAFE_API_KEY",
        "JEV_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENROUTER_API_KEY_DEV",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    return root


@pytest.fixture()
def mock_host(isolated_root: Path):
    server = MockComputerHostServer(isolated_root)
    try:
        yield server
    finally:
        server.close()


@pytest.mark.asyncio
async def test_cursor_intent_is_only_a_per_request_header(
    mock_host: MockComputerHostServer,
) -> None:
    """A strict proto 1 peer still gets its old body, even across short leases."""
    controller = ComputerUseWorkerController(session_id="cursor", config_dir=mock_host.config_root)
    ctx = ToolContext(session_id="cursor", memory_config_dir=str(mock_host.config_root))
    tool = build_computer_tool(ctx, controller_override=controller)
    assert tool is not None
    app = "com.example.Notes"
    press = {"kind": "ax_action", "observation_id": "obs-1", "ref": "e2", "ax_op": "press"}
    typed = {"kind": "type", "observation_id": "obs-1", "text": "draft"}
    mock_host.next_observe_overrides.append({"window_title": "Private notebook"})

    async def check(intent: str | None, expected: str | None, **params: Any) -> None:
        before = len(mock_host.requests)
        token = CURRENT_TOOL_INTENT.set(ToolNarration(intent, lambda s: s.replace("maskme", "***")))
        try:
            result = await tool.execute("tc", params, None, None, ctx)
        finally:
            CURRENT_TOOL_INTENT.reset(token)
        assert not result.is_error, result.text
        (request,) = mock_host.requests[before:]
        header = request["headers"].get("X-Lop-Cursor-Intent")
        assert (base64.b64decode(header, validate=True).decode() if header else None) == expected
        envelope = request["envelope"]
        assert set(envelope) == {
            "proto",
            "request_id",
            "invocation_source",
            "session_id",
            "turn_id",
            "worker_id",
            "lease_id",
            "params",
        }
        assert not {"cursor_intent", "i", "intent"}.intersection(envelope["params"])

    try:
        await check("Listing apps", None, op="apps", operation="list")
        await check("Taking lease", None, op="lease_acquire", app_id=app)
        await check("Opening notes", "Opening notes", op="apps", operation="launch", app_id=app)
        await check("Releasing lease", None, op="lease_release")
        await check("Inspecting 文本", "Inspecting 文本", op="observe", app_id=app)
        await check("Taking lease", None, op="lease_acquire", app_id=app)
        await check("Saving maskme", "Saving ***", op="act", action=press)
        await check("Updating notes", "Updating notes", op="batch", actions=[typed, press])
        await check(None, None, op="act", action=typed)

        # Values can veto the narration (including a later batch member), never supply it.
        await check("Typing ＤＲＡＦＴ", None, op="act", action=typed)
        await check("Updating d r a f t", None, op="batch", actions=[press, typed])
        await check("Saving private notebook", None, op="act", action=press)
        value = {**press, "ax_op": "set_value", "value": "draft"}
        await check("Setting draft", None, op="act", action=value)
        paste = {
            **typed,
            "kind": "paste_text",
            "keys": ["meta", "v"],
            "clipboard_policy": "overwrite",
        }
        await check("Pasting draft", None, op="act", action=paste)
        await check("Hiding\u202e text", None, op="act", action=press)
        key = {"kind": "key", "observation_id": "obs-1", "keys": ["q"]}
        await check("Entering Q", None, op="act", action=key)
        shortcut = {**key, "keys": ["meta", "s"]}
        await check("Saving changes", "Saving changes", op="act", action=shortcut)
        wait = {
            "kind": "wait_until",
            "observation_id": "obs-1",
            "until": "window_title",
            "match": "Draft",
        }
        await check("Waiting for Draft", None, op="act", action=wait)
        await check("Releasing lease", None, op="lease_release")
        assert mock_host.active_lease is None
    finally:
        await controller.dispose()


@pytest.mark.asyncio
async def test_cursor_vetoes_recent_titles_without_copying_them_into_diffs(
    mock_host: MockComputerHostServer,
) -> None:
    controller = ComputerUseWorkerController(session_id="cursor", config_dir=mock_host.config_root)
    ctx = ToolContext(session_id="cursor", memory_config_dir=str(mock_host.config_root))
    tool = build_computer_tool(ctx, controller_override=controller)
    assert tool is not None
    app = "com.example.Notes"
    target = {"app_id": app, "window_id": "w1"}
    echo = "Inspecting ＱＵＩＥＴ ledger"
    safe = "Inspecting controls"

    async def check(
        intent: str, expected: str | None, *, error: str | None = None, **params: Any
    ) -> dict[str, Any]:
        before = len(mock_host.requests)
        token = CURRENT_TOOL_INTENT.set(ToolNarration(intent, lambda s: s))
        try:
            result = await tool.execute("tc", params, None, None, ctx)
        finally:
            CURRENT_TOOL_INTENT.reset(token)
        assert result.is_error == (error is not None), result.text
        if error:
            assert (result.details or {}).get("code") == error
        (request,) = mock_host.requests[before:]
        header = request["headers"].get("X-Lop-Cursor-Intent")
        assert (base64.b64decode(header, validate=True).decode() if header else None) == expected
        assert "Quiet Ledger" not in json.dumps(request["envelope"])
        return dict(result.details or {})

    try:
        mock_host.next_observe_overrides.append({"window_title": "Quiet Ledger"})
        first = await check(safe, safe, op="observe", **target)
        await check("Taking lease", None, op="lease_acquire", app_id=app)
        await check(echo, None, op="apps", operation="focus", **target)
        await check(echo, None, op="apps", operation="launch", app_id=app)
        await check(echo, None, op="observe", mode="ax", **target)
        await check(echo, None, op="observe", app_id=app.lower(), window_id="w2")
        # Stop after the automatic screenshot request, before any visual model call.
        mock_host.next_observe_error = (403, "permission_denied", "fixture denied", {})
        await check(
            echo,
            None,
            op="ground",
            auto_observe=True,
            target_description="tab",
            error="permission_denied",
            **target,
        )
        press = {
            "kind": "ax_action",
            "observation_id": first["observation_id"],
            "ref": "e2",
            "ax_op": "press",
        }
        receipt = await check(echo, None, op="act", action=press, return_diff=True)
        post = receipt["post_observation"]
        assert post["mode"] == "ax_diff" and post.get("window_title") is None
        cached = controller.get_cached_observation(post["observation_id"])
        assert cached is not None and cached.get("window_title") is None
        followup = {**press, "observation_id": post["observation_id"]}
        await check(echo, None, op="act", action=followup)
        await check(echo, None, op="batch", actions=[followup])
        await check(safe, safe, op="act", action=followup)
        await check("Releasing lease", None, op="lease_release")
    finally:
        await controller.dispose()


@pytest.mark.asyncio
async def test_cursor_header_bounds_and_quiet_routes(mock_host: MockComputerHostServer) -> None:
    async with ComputerHostClient(mock_host.config_root) as client:

        async def post(path: str, label: str, **params: Any) -> str | None:
            await client.call(path, params, session_id="cursor", cursor_intent=label)
            return mock_host.requests[-1]["headers"].get("X-Lop-Cursor-Intent")

        limit = "🔎" * 80
        assert (
            await post("/apps", limit, operation="focus")
            == base64.b64encode(limit.encode()).decode()
        )
        for invalid in ("", " ", "A" * 81, "\r\n", "a\x00b", "a\u202eb", "a\ud800b"):
            assert await post("/apps", invalid, operation="focus") is None
        assert await post("/status", "Checking status") is None
        assert await post("/apps", "Listing apps", operation="list") is None
        assert await post("/lease", "Releasing lease", operation="release") is None
        assert (
            await post("/permissions/guide", "Checking access", permission="input", open=False)
            is None
        )


def test_worker_prompt_and_allowed_ops_include_hybrid_grounding() -> None:
    assert "ground" in WORKER_ALLOWED_COMPUTER_OPS
    assert 'op="ground"' in COMPUTER_WORKER_SYSTEM_INSTRUCTIONS
    assert 'mode="ax"' in COMPUTER_WORKER_SYSTEM_INSTRUCTIONS
    assert 'op="batch"' in COMPUTER_WORKER_SYSTEM_INSTRUCTIONS


@pytest.mark.asyncio
async def test_computer_tool_ground_end_to_end_records_trajectory_and_is_clickable(
    mock_host: MockComputerHostServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RADIENT_API_KEY", "rad-ground-key")
    policy = ComputerPolicyStore(mock_host.config_root)

    def jev_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "where" in body["questions"]:
            return httpx.Response(
                200,
                json={
                    "model": "jev-1.16.0",
                    "answers": {
                        "present": {"noul": 0.96},
                        "where": {
                            "box": {"top": 0.2, "bottom": 0.4, "left": 0.25, "right": 0.75},
                            "confidence": 0.92,
                        },
                    },
                    "cost": {"v": 1, "amount_usd": 0.0003, "basis": "billed"},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "jev-1.16.0",
                "answers": {
                    "safe": {"noul": 0.95},
                    "kind": {"choice": "click"},
                },
                "cost": {"v": 1, "amount_usd": 0.0001, "basis": "billed"},
            },
        )

    session_dir = tmp_path / "session"
    session_dir.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(transport=httpx.MockTransport(jev_handler)) as http:
        adapter = System1VisualAdapter(config_dir=mock_host.config_root, client=http)
        controller = ComputerUseWorkerController(
            session_id="sess-ground",
            config_dir=mock_host.config_root,
            session_dir=session_dir,
            policy_store=policy,
            system1_adapter=adapter,
        )
        try:
            traj = TrajectoryStore(session_dir, "cw-ground1", "sess-ground")
            worker_rec = ComputerUseWorkerRecord(
                worker_id="cw-ground1",
                session_id="sess-ground",
                goal="Click canvas icon",
                trajectory=traj,
            )
            tool = build_computer_tool(
                None,
                worker_mode=True,
                worker_record=worker_rec,
                controller_override=controller,
            )
            assert tool is not None
            ctx = ToolContext(
                cwd=str(tmp_path),
                session_id="sess-ground",
                memory_config_dir=str(mock_host.config_root),
            )

            # 1. op="status" exposes read-only system1 metadata (no secrets!)
            st = await tool.execute("c-st", {"op": "status"}, None, None, ctx)
            assert st.is_error is False
            assert st.details is not None
            assert st.details["system1_available"] is True
            assert st.details["preferred_system1_route"] == "radient:jev-1.16"
            assert "rad-ground-key" not in json.dumps(st.details)

            # 2. op="ground" with auto_observe=True + vet_action captures frame & grounds
            g_res = await tool.execute(
                "c-g1",
                {
                    "op": "ground",
                    "app_id": "com.example.Notes",
                    "target_description": "Blue save icon",
                    "auto_observe": True,
                    "min_confidence": 0.75,
                    "vet_action": "Click Blue save icon",
                },
                None,
                None,
                ctx,
            )
            assert g_res.is_error is False
            assert g_res.details is not None
            assert g_res.details["found"] is True
            assert g_res.details["frame_point"] == [400, 150]
            assert g_res.details["screen_point"] == [400, 150]
            assert g_res.details["vendor"] == "radient"
            assert g_res.details["model"] == "jev-1.16"
            assert g_res.details["mode"] == "system1_decision"
            assert g_res.details["vet"]["allow_auto"] is True
            suggested = g_res.details["suggested_click_action"]
            assert suggested["kind"] == "click"
            assert suggested["x"] == 400
            assert suggested["y"] == 150

            # 3. Suggested ClickAction executes cleanly through computer(op="act")!
            act_res = await tool.execute(
                "c-act",
                {
                    "op": "act",
                    "app_id": "com.example.Notes",
                    "action": suggested,
                },
                None,
                None,
                ctx,
            )
            assert act_res.is_error is False

            # 4. TrajectoryStore recorded BOTH system1_ground and system1_vet cleanly
            q = traj.query()
            event_types = [ev.event_type for ev in q.events]
            assert "system1_ground" in event_types
            assert "system1_vet" in event_types
            ground_ev = next(ev for ev in q.events if ev.event_type == "system1_ground")
            assert ground_ev.data["target_description"] == "Blue save icon"
            assert ground_ev.data["found"] is True
            assert ground_ev.data["present_confidence"] == pytest.approx(0.96)
            assert ground_ev.data["screen_point"] == [400, 150]
            assert ground_ev.data["vendor"] == "radient"
            assert ground_ev.data["model"] == "jev-1.16"
            assert ground_ev.data["mode"] == "system1_decision"
            assert ground_ev.data["cost_usd"] == pytest.approx(0.0003)

            # Zero raw base64 or secrets on disk in JSONL!
            raw_jsonl = traj.path.read_text(encoding="utf-8")
            assert "data:image/" not in raw_jsonl
            assert "rad-ground-key" not in raw_jsonl
        finally:
            await controller.dispose()


@pytest.mark.asyncio
async def test_computer_tool_permission_handoff_only_on_os_permission_denied(
    mock_host: MockComputerHostServer,
    tmp_path: Path,
) -> None:
    policy = ComputerPolicyStore(mock_host.config_root)
    controller = ComputerUseWorkerController(
        session_id="sess-handoff",
        config_dir=mock_host.config_root,
        session_dir=tmp_path / "sess",
        policy_store=policy,
    )
    try:
        tool = build_computer_tool(None, controller_override=controller)
        assert tool is not None
        ctx = ToolContext(
            cwd=str(tmp_path),
            session_id="sess-handoff",
            memory_config_dir=str(mock_host.config_root),
        )

        # 1. Blanket access: normal app succeeds immediately with zero prior approvals
        res_blanket = await tool.execute(
            "c-blanket",
            {"op": "observe", "app_id": "com.example.Notes", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert res_blanket.is_error is False

        # 2. User-blocked app -> policy_denied with blocked_by_user=True and NO permission_handoff!
        policy.block_app("com.example.Blocked", authority="operator_ui")
        res_blocked = await tool.execute(
            "c-pol",
            {"op": "observe", "app_id": "com.example.Blocked", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert res_blocked.is_error is True
        assert res_blocked.details is not None
        assert res_blocked.details["code"] == "policy_denied"
        assert res_blocked.details["details"] == {
            "app_id": "com.example.blocked",
            "blocked_by_user": True,
        }
        assert "permission_handoff" not in res_blocked.details

        # 3. Hard deny-list app (1Password / Apple Passwords) -> hard_denied_surface, NO handoff!
        for denied_app in ("com.1password.1password", "com.apple.passwords"):
            res_hard = await tool.execute(
                "c-hard",
                {"op": "observe", "app_id": denied_app, "mode": "ax"},
                None,
                None,
                ctx,
            )
            assert res_hard.is_error is True
            assert res_hard.details is not None
            assert res_hard.details["code"] == "hard_denied_surface"
            assert "permission_handoff" not in res_hard.details

        # 3b. Control-char / NUL suffixes cannot bypass hard-deny or user block list (BLOCKER-1)
        obs_count_before = len(mock_host.requests)
        for bad_app in (
            "com.apple.securityagent\x00",
            "com.apple.securityagent\n",
            "com.example.Blocked\x00",
            "com.example.Blocked\r",
            "com.example.Notes\x1f",
            "com.example.Notes\x7f",
        ):
            res_bad = await tool.execute(
                "c-bad",
                {"op": "observe", "app_id": bad_app, "mode": "ax"},
                None,
                None,
                ctx,
            )
            assert res_bad.is_error is True, bad_app
            assert res_bad.details is not None
            assert res_bad.details["code"] == "invalid_request"
            assert "permission_handoff" not in res_bad.details
        assert len(mock_host.requests) == obs_count_before

        # 4. Companion returning policy_denied with legacy requires_approval emits NO handoff!
        mock_host.next_observe_error = (
            403,
            "policy_denied",
            "Blocked by companion policy",
            {"requires_approval": True, "app_id": "com.example.Notes"},
        )
        res_host_pol = await tool.execute(
            "c-host-pol",
            {"op": "observe", "app_id": "com.example.Notes", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert res_host_pol.is_error is True
        assert res_host_pol.details is not None
        assert res_host_pol.details["code"] == "policy_denied"
        assert "permission_handoff" not in res_host_pol.details

        # 5. Ordinary app hitting OS permission_denied -> os_permission_missing handoff
        mock_host.next_observe_error = (
            403,
            "permission_denied",
            "Accessibility permission required",
            {"permission": "accessibility"},
        )
        res_os = await tool.execute(
            "c-os",
            {"op": "observe", "app_id": "com.example.Notes", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert res_os.is_error is True
        assert res_os.details is not None
        assert res_os.details["code"] == "permission_denied"
        os_handoff = res_os.details["permission_handoff"]
        assert os_handoff == {
            "kind": "computer_permission_required",
            "reason": "os_permission_missing",
            "missing_permissions": ["accessibility"],
            "app_id": "com.example.Notes",
            "session_id": "sess-handoff",
            "guide_route": "/v1/desktop/computer/permissions/guide",
            "approve_and_guide_route": "/v1/desktop/computer/permissions/approve-and-guide",
            "wizard_command": "lop permissions wizard",
            "can_resume_after_grant": True,
        }

        # 6. PERMISSION_DENIED handoff falls back to exc.details["app_id"] / worker target (m3)
        worker_traj = TrajectoryStore(tmp_path / "sess", "cw-perm", "sess-handoff")
        worker_rec = ComputerUseWorkerRecord(
            worker_id="cw-perm",
            session_id="sess-handoff",
            goal="Observe notes",
            target=Target(app_id="com.example.Notes", window_id="w1"),
            trajectory=worker_traj,
        )
        worker_tool = build_computer_tool(
            None,
            worker_mode=True,
            worker_record=worker_rec,
            controller_override=controller,
        )
        assert worker_tool is not None
        mock_host.next_observe_error = (
            403,
            "permission_denied",
            "Screen Recording permission required",
            {"permission": "screen_recording", "app_id": "com.example.FromHost"},
        )
        res_os_detail = await worker_tool.execute(
            "c-os-detail",
            {"op": "observe", "app_id": "com.example.Notes", "mode": "window_screenshot"},
            None,
            None,
            ctx,
        )
        assert res_os_detail.is_error is True
        assert res_os_detail.details is not None
        assert res_os_detail.details["permission_handoff"]["app_id"] == "com.example.FromHost"

        mock_host.next_observe_error = (
            403,
            "permission_denied",
            "Accessibility permission required",
            {"permission": "accessibility"},
        )
        res_os_worker = await worker_tool.execute(
            "c-os-worker",
            {"op": "ground", "target_description": "Save button", "auto_observe": True},
            None,
            None,
            ctx,
        )
        assert res_os_worker.is_error is True
        assert res_os_worker.details is not None
        assert res_os_worker.details["permission_handoff"]["app_id"] == "com.example.Notes"
    finally:
        await controller.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case_id", "geometry", "box", "expected_screen", "expected_frame"),
    [
        (
            "right_display",
            {
                "native": {"width": 1600, "height": 1000, "origin": "top_left", "unit": "pixel"},
                "model_visible": {
                    "width": 800,
                    "height": 500,
                    "origin": "top_left",
                    "unit": "pixel",
                },
                "origin_x": 1920.0,
                "origin_y": 0.0,
            },
            {"top": 0.2, "bottom": 0.4, "left": 0.25, "right": 0.75},
            [2320, 150],
            [400, 150],
        ),
        (
            "left_negative_origin_display",
            {
                "native": {"width": 1600, "height": 1000, "origin": "top_left", "unit": "pixel"},
                "model_visible": {
                    "width": 800,
                    "height": 500,
                    "origin": "top_left",
                    "unit": "pixel",
                },
                "origin_x": -1440.0,
                "origin_y": 0.0,
            },
            {"top": 0.2, "bottom": 0.4, "left": 0.25, "right": 0.75},
            [-1040, 150],
            [400, 150],
        ),
        (
            "cropped_window_frame",
            {
                "native": {"width": 800, "height": 400, "origin": "top_left", "unit": "pixel"},
                "model_visible": {
                    "width": 400,
                    "height": 200,
                    "origin": "top_left",
                    "unit": "pixel",
                },
                "origin_x": 100.0,
                "origin_y": 50.0,
                "crop_rect": {"x": 20.0, "y": 10.0, "width": 400.0, "height": 200.0},
            },
            {"top": 0.7, "bottom": 0.9, "left": 0.7, "right": 0.9},
            [440, 220],
            [320, 160],
        ),
    ],
)
async def test_computer_tool_ground_to_act_multidisplay_and_cropped_geometry(
    mock_host: MockComputerHostServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_id: str,
    geometry: dict[str, object],
    box: dict[str, float],
    expected_screen: list[int],
    expected_frame: list[int],
) -> None:
    """M1: op='ground' -> op='act' uses frame-local model_visible coords on all displays."""
    monkeypatch.setenv("RADIENT_API_KEY", "rad-geom-test-key")
    policy = ComputerPolicyStore(mock_host.config_root)

    def jev_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "jev-1.16.0",
                "answers": {
                    "present": {"noul": 0.95},
                    "where": {"box": box, "confidence": 0.93},
                },
            },
        )

    session_dir = tmp_path / f"session-{case_id}"
    session_dir.mkdir(parents=True, exist_ok=True)
    obs_id = f"obs-{case_id}"
    frame_id = f"frame-{case_id}"
    # Persist a legitimate screenshot artifact under the session artifacts root.
    from io import BytesIO

    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (400, 300), color=(40, 90, 180)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    async with httpx.AsyncClient(transport=httpx.MockTransport(jev_handler)) as http:
        adapter = System1VisualAdapter(config_dir=mock_host.config_root, client=http)
        controller = ComputerUseWorkerController(
            session_id=f"sess-{case_id}",
            config_dir=mock_host.config_root,
            session_dir=session_dir,
            policy_store=policy,
            system1_adapter=adapter,
        )
        try:
            ref = controller.direct_trajectory.save_screenshot_artifact(
                png_bytes,
                mime_type="image/png",
                observation_id=obs_id,
                frame_id=frame_id,
                width=400,
                height=300,
            )
            controller.remember_observation(
                {
                    "observation_id": obs_id,
                    "target": {"app_id": "com.example.Notes"},
                    "mode": "window_screenshot",
                    "frame": {
                        "frame_id": frame_id,
                        "mime_type": "image/png",
                        "artifact_path": ref.path,
                        "geometry": geometry,
                    },
                }
            )
            tool = build_computer_tool(None, controller_override=controller)
            assert tool is not None
            ctx = ToolContext(
                cwd=str(tmp_path),
                session_id=f"sess-{case_id}",
                memory_config_dir=str(mock_host.config_root),
            )

            g_res = await tool.execute(
                "c-g",
                {
                    "op": "ground",
                    "observation_id": obs_id,
                    "app_id": "com.example.Notes",
                    "target_description": "Primary button",
                },
                None,
                None,
                ctx,
            )
            assert g_res.is_error is False
            assert g_res.details is not None
            assert g_res.details["screen_point"] == expected_screen
            assert g_res.details["frame_point"] == expected_frame
            suggested = g_res.details["suggested_click_action"]
            assert suggested == {
                "kind": "click",
                "observation_id": obs_id,
                "frame_id": frame_id,
                "x": expected_frame[0],
                "y": expected_frame[1],
            }
            # Text line must report frame-local ClickAction coords!
            text = g_res.content[0].text  # type: ignore[union-attr]
            assert f"Resolved point: ({expected_frame[0]}, {expected_frame[1]})" in text

            # Feeding suggested_click_action straight into op="act" MUST pass validation & succeed!
            act_res = await tool.execute(
                "c-act",
                {
                    "op": "act",
                    "app_id": "com.example.Notes",
                    "action": suggested,
                },
                None,
                None,
                ctx,
            )
            assert act_res.is_error is False
        finally:
            await controller.dispose()


@pytest.mark.asyncio
async def test_computer_tool_ground_enforces_policy_on_targetless_cache_and_contains_artifacts(
    mock_host: MockComputerHostServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M3: Targetless cached frames fail closed on policy & out-of-root/non-image artifacts."""
    monkeypatch.setenv("RADIENT_API_KEY", "rad-m3-test-key")
    policy = ComputerPolicyStore(mock_host.config_root)
    policy.block_app("com.example.Blocked", authority="operator_ui")
    http_calls = 0

    def jev_handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(
            200,
            json={
                "model": "jev-1.16.0",
                "answers": {
                    "present": {"noul": 0.91},
                    "where": {
                        "box": {"top": 0.2, "bottom": 0.3, "left": 0.2, "right": 0.3},
                        "confidence": 0.9,
                    },
                },
            },
        )

    from io import BytesIO

    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (400, 300), color=(20, 60, 120)).save(buf, format="PNG")
    valid_png = buf.getvalue()

    session_dir = tmp_path / "session-m3"
    session_dir.mkdir(parents=True, exist_ok=True)
    base_geom = {
        "native": {"width": 800, "height": 600, "origin": "top_left", "unit": "pixel"},
        "model_visible": {"width": 400, "height": 300, "origin": "top_left", "unit": "pixel"},
    }

    async with httpx.AsyncClient(transport=httpx.MockTransport(jev_handler)) as http:
        adapter = System1VisualAdapter(config_dir=mock_host.config_root, client=http)
        controller = ComputerUseWorkerController(
            session_id="sess-m3",
            config_dir=mock_host.config_root,
            session_dir=session_dir,
            policy_store=policy,
            system1_adapter=adapter,
        )
        try:
            # 1. Valid artifact inside root, BUT observation has target=None!
            good_ref = controller.direct_trajectory.save_screenshot_artifact(
                valid_png,
                mime_type="image/png",
                observation_id="obs-notarget",
                frame_id="f-notarget",
                width=400,
                height=300,
            )
            controller.remember_observation(
                {
                    "observation_id": "obs-notarget",
                    "target": None,
                    "mode": "window_screenshot",
                    "frame": {
                        "frame_id": "f-notarget",
                        "mime_type": "image/png",
                        "artifact_path": good_ref.path,
                        "geometry": base_geom,
                    },
                }
            )

            # 2. Out-of-root artifact path (valid PNG sitting outside artifacts root!)
            outside_png = tmp_path / "outside.png"
            outside_png.write_bytes(valid_png)
            controller.remember_observation(
                {
                    "observation_id": "obs-outside",
                    "target": {"app_id": "com.example.Notes"},
                    "mode": "window_screenshot",
                    "frame": {
                        "frame_id": "f-outside",
                        "mime_type": "image/png",
                        "artifact_path": str(outside_png),
                        "geometry": base_geom,
                    },
                }
            )

            # 3. Parent symlink escape from inside artifacts root to outside file!
            escape_dir = controller.direct_trajectory.artifacts_dir / "escape_link"
            escape_dir.symlink_to(tmp_path)
            controller.remember_observation(
                {
                    "observation_id": "obs-symlink-escape",
                    "target": {"app_id": "com.example.Notes"},
                    "mode": "window_screenshot",
                    "frame": {
                        "frame_id": "f-sym",
                        "mime_type": "image/png",
                        "artifact_path": str(escape_dir / "outside.png"),
                        "geometry": base_geom,
                    },
                }
            )

            # 4. Non-image bytes inside artifacts root disguised as .png!
            fake_png = controller.direct_trajectory.artifacts_dir / "fake-not-image.png"
            fake_png.write_bytes(b"SECRET_PLAINTEXT_NOT_AN_IMAGE")
            controller.remember_observation(
                {
                    "observation_id": "obs-nonimage",
                    "target": {"app_id": "com.example.Notes"},
                    "mode": "window_screenshot",
                    "frame": {
                        "frame_id": "f-nonimage",
                        "mime_type": "image/png",
                        "artifact_path": str(fake_png),
                        "geometry": base_geom,
                    },
                }
            )

            tool = build_computer_tool(None, controller_override=controller)
            assert tool is not None
            ctx = ToolContext(
                cwd=str(tmp_path),
                session_id="sess-m3",
                memory_config_dir=str(mock_host.config_root),
            )

            # A. Targetless cached frame + hard-denied app -> hard_denied_surface!
            r_1p = await tool.execute(
                "c-1p",
                {
                    "op": "ground",
                    "observation_id": "obs-notarget",
                    "app_id": "com.1password.1password",
                    "target_description": "vault password",
                },
                None,
                None,
                ctx,
            )
            assert r_1p.is_error is True
            assert r_1p.details is not None
            assert r_1p.details["code"] == "hard_denied_surface"

            # B. Targetless cached frame + user-blocked app -> policy_denied!
            r_blocked = await tool.execute(
                "c-blocked",
                {
                    "op": "ground",
                    "observation_id": "obs-notarget",
                    "app_id": "com.example.Blocked",
                    "target_description": "button",
                },
                None,
                None,
                ctx,
            )
            assert r_blocked.is_error is True
            assert r_blocked.details is not None
            assert r_blocked.details["code"] == "policy_denied"

            # C. Targetless cached frame + NO app_id -> fail-closed policy_denied!
            r_noapp = await tool.execute(
                "c-noapp",
                {
                    "op": "ground",
                    "observation_id": "obs-notarget",
                    "target_description": "button",
                },
                None,
                None,
                ctx,
            )
            assert r_noapp.is_error is True
            assert r_noapp.details is not None
            assert r_noapp.details["code"] == "policy_denied"

            # D. Out-of-root, symlink-escaped, and non-image artifacts are NEVER loaded!
            for obs_id in ("obs-outside", "obs-symlink-escape", "obs-nonimage"):
                r_bad = await tool.execute(
                    f"c-{obs_id}",
                    {
                        "op": "ground",
                        "observation_id": obs_id,
                        "app_id": "com.example.Notes",
                        "target_description": "button",
                    },
                    None,
                    None,
                    ctx,
                )
                assert r_bad.is_error is True
                assert r_bad.details is not None
                assert r_bad.details["code"] == "invalid_request"

            # Zero outbound System 1 requests across ALL rejected cases!
            assert http_calls == 0

            # E. Contained valid PNG + approved app succeeds cleanly!
            r_ok = await tool.execute(
                "c-ok",
                {
                    "op": "ground",
                    "observation_id": "obs-notarget",
                    "app_id": "com.example.Notes",
                    "target_description": "Save button",
                },
                None,
                None,
                ctx,
            )
            assert r_ok.is_error is False
            assert r_ok.details is not None
            assert r_ok.details["found"] is True
            assert r_ok.details["app_id"] == "com.example.Notes"
            assert http_calls == 1
        finally:
            await controller.dispose()


@pytest.mark.asyncio
async def test_proto1_cursor_state_long_poll_and_voice_onset_backwards_compat(
    mock_host: MockComputerHostServer,
) -> None:
    # 1. CursorStateParams validation + client call (supported & 404 graceful fallback)
    params = CursorStateParams(
        mode="thinking",
        x=420.5,
        y=180.0,
        display_id="main",
        label="Grounding target",
        ttl_ms=3000,
    )
    assert params.mode == "thinking"
    with pytest.raises(ValidationError):
        CursorStateParams(mode="invalid_mode")  # type: ignore[arg-type]

    async with ComputerHostClient(mock_host.config_root) as client:
        mock_host.support_cursor_state = True
        ok_res = await client.set_cursor_state(
            mode="click",
            x=400.0,
            y=150.0,
            display_id="main",
            label="Save",
            ttl_ms=1500,
            session_id="sess-cursor",
        )
        assert ok_res["supported"] is True
        assert mock_host.cursor_states[-1]["mode"] == "click"

        # Older companion without /cursor/state returns 404 -> graceful no-op {"supported": False}
        mock_host.support_cursor_state = False
        fallback_res = await client.set_cursor_state(
            mode="hover",
            x=10.0,
            y=20.0,
            session_id="sess-cursor",
        )
        assert fallback_res == {"supported": False}

    # 2. DirectEventsParams long-poll wait_ms bounds & backwards-compatible default=0
    default_poll = DirectEventsParams()
    assert default_poll.wait_ms == 0
    long_poll = DirectEventsParams(after_seq=4, limit=32, wait_ms=15000)
    assert long_poll.wait_ms == 15000
    with pytest.raises(ValidationError):
        DirectEventsParams(wait_ms=30001)
    with pytest.raises(ValidationError):
        DirectEventsParams(wait_ms=-1)

    # 3. DirectEvent voice_onset + optional VoiceLatencyMetrics (100% backwards-compatible)
    legacy_ev = DirectEvent.model_validate(
        {"seq": 1, "kind": "voice_utterance", "text": "open notes"}
    )
    assert legacy_ev.voice_metrics is None

    onset_ev = DirectEvent(
        seq=2,
        kind="voice_onset",
        session_id="sess-voice",
        voice_metrics=VoiceLatencyMetrics(
            onset_detect_ms=14.2,
            eos_detect_ms=185.0,
            trim_saved_ms=120.5,
            queue_wait_ms=0.8,
            audio_duration_ms=1420.0,
        ),
    )
    assert onset_ev.kind == "voice_onset"
    assert onset_ev.voice_metrics is not None
    assert onset_ev.voice_metrics.onset_detect_ms == pytest.approx(14.2)
    assert onset_ev.voice_metrics.trim_saved_ms == pytest.approx(120.5)


@pytest.mark.asyncio
async def test_apps_list_omits_foreign_focused_window_id_when_filtered(
    mock_host: MockComputerHostServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 2: apps(list) must never leak another app's focused_window_id after filtering."""
    orig_dispatch = mock_host._dispatch

    def custom_dispatch(path: str, env: dict[str, Any]):
        if path == "/apps" and (env.get("params") or {}).get("operation", "list") == "list":
            return mock_host._ok(
                str(env.get("request_id", "req")),
                {
                    "apps": [
                        {
                            "app_id": "com.lemon.lvoverseas",
                            "name": "CapCut",
                            "pid": 1111,
                            "active": False,
                            "windows": [
                                {
                                    "window_id": "3582",
                                    "app_id": "com.lemon.lvoverseas",
                                    "title": "CapCut",
                                    "bounds": {"x": 0, "y": 0, "width": 1200, "height": 800},
                                    "focused": False,
                                    "onscreen": True,
                                }
                            ],
                        },
                        {
                            "app_id": "com.other.App",
                            "name": "Other",
                            "pid": 2222,
                            "active": True,
                            "windows": [
                                {
                                    "window_id": "3583",
                                    "app_id": "com.other.App",
                                    "title": "Other",
                                    "bounds": {"x": 50, "y": 50, "width": 600, "height": 400},
                                    "focused": True,
                                    "onscreen": True,
                                }
                            ],
                        },
                    ],
                    "focused_window_id": "3583",
                },
            )
        return orig_dispatch(path, env)

    monkeypatch.setattr(mock_host, "_dispatch", custom_dispatch)
    controller = ComputerUseWorkerController(
        session_id="sess-foreign-win", config_dir=mock_host.config_root
    )
    ctx = ToolContext(session_id="sess-foreign-win", memory_config_dir=str(mock_host.config_root))
    narrow_tool = build_computer_tool(
        ctx, controller_override=controller, allowed_app_ids=["com.lemon.lvoverseas"]
    )
    wide_tool = build_computer_tool(ctx, controller_override=controller)
    assert narrow_tool is not None and wide_tool is not None

    try:
        # 1. Narrowed scope (CapCut only): foreign focused_window_id=3583 must be cleared.
        r_narrow = await narrow_tool.execute(
            "apps-narrow", {"op": "apps", "operation": "list"}, None, None, ctx
        )
        assert not r_narrow.is_error and r_narrow.details is not None
        assert r_narrow.details["focused_window_id"] is None
        assert "focused_window=" not in r_narrow.text
        assert "window_id=3582" in r_narrow.text
        assert "3583" not in r_narrow.text

        # 2. Policy-blocked foreign app: same leak protection when unrestricted caller lists apps.
        controller.policy_store.block_app("com.other.App")
        r_blocked = await wide_tool.execute(
            "apps-blocked", {"op": "apps", "operation": "list"}, None, None, ctx
        )
        assert not r_blocked.is_error and r_blocked.details is not None
        assert r_blocked.details["focused_window_id"] is None
        assert "focused_window=" not in r_blocked.text

        # 3. Unblocked app owning focused_window_id keeps focused_window=3583 intact.
        controller.policy_store.unblock_app("com.other.App")
        r_wide = await wide_tool.execute(
            "apps-wide", {"op": "apps", "operation": "list"}, None, None, ctx
        )
        assert not r_wide.is_error and r_wide.details is not None
        assert r_wide.details["focused_window_id"] == "3583"
        assert "focused_window=3583" in r_wide.text
    finally:
        await controller.dispose()


@pytest.mark.asyncio
async def test_observe_ax_sparse_tree_auto_attaches_window_screenshot_and_swallows_errors(
    mock_host: MockComputerHostServer,
) -> None:
    """Fix 3: sparse GPU/canvas AX observation auto-attaches a window screenshot inline."""
    from local_operator.harness.types import ImageContent

    controller = ComputerUseWorkerController(
        session_id="sess-sparse-ax", config_dir=mock_host.config_root
    )
    ctx = ToolContext(session_id="sess-sparse-ax", memory_config_dir=str(mock_host.config_root))
    tool = build_computer_tool(ctx, controller_override=controller)
    assert tool is not None
    capcut = "com.lemon.lvoverseas"
    sparse_tree = {
        "kind": "full",
        "base_observation_id": None,
        "nodes": [
            {
                "ref": "e1",
                "parent": None,
                "index": 0,
                "role": "AXWindow",
                "name": "CapCut",
                "value": None,
                "enabled": True,
                "focused": True,
                "bounds": {"x": 0, "y": 0, "width": 1200, "height": 800},
                "actions": ["raise"],
                "redacted": False,
            }
        ],
        "removed": [],
        "truncated": False,
    }

    try:
        # 1. Foreground observe(mode="ax") returning 1 bare AXWindow -> auto window_screenshot!
        mock_host.next_observe_overrides.append({"tree": sparse_tree})
        before = len(mock_host.requests)
        res = await tool.execute(
            "obs-sparse-1",
            {"op": "observe", "app_id": capcut, "window_id": "3582", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert not res.is_error and res.details is not None
        assert any(isinstance(b, ImageContent) for b in res.content)
        assert "sparse AX (1 nodes); auto-attached window screenshot" in res.text
        assert res.details.get("frame") is not None
        obs_reqs = [r for r in mock_host.requests[before:] if r["path"] == "/observe"]
        assert [r["envelope"]["params"]["mode"] for r in obs_reqs] == ["ax", "window_screenshot"]
        assert obs_reqs[1]["envelope"]["params"]["format"] == "jpeg"
        assert obs_reqs[1]["envelope"]["params"]["max_edge"] <= 1280
        assert controller.get_cached_frame(res.details["observation_id"]) is not None

        # 2. Screen Recording denied on auto-screenshot -> gracefully returns AX observation!
        mock_host.next_observe_overrides.append({"tree": sparse_tree})
        orig_dispatch = mock_host._dispatch
        call_seen = {"shot_failed": False}

        def fail_shot_once(path: str, env: dict[str, Any]):
            if (
                path == "/observe"
                and (env.get("params") or {}).get("mode") == "window_screenshot"
                and not call_seen["shot_failed"]
            ):
                call_seen["shot_failed"] = True
                return mock_host._err(
                    403, str(env.get("request_id", "req")), "permission_denied", "no screen rec"
                )
            return orig_dispatch(path, env)

        mock_host._dispatch = fail_shot_once  # type: ignore[method-assign]
        try:
            res_perm = await tool.execute(
                "obs-sparse-perm",
                {"op": "observe", "app_id": capcut, "window_id": "3582", "mode": "ax"},
                None,
                None,
                ctx,
            )
            assert not res_perm.is_error
            assert not any(isinstance(b, ImageContent) for b in res_perm.content)
            assert "CapCut" in res_perm.text
        finally:
            mock_host._dispatch = orig_dispatch  # type: ignore[method-assign]

        # 3. Background observe(mode="ax") NEVER triggers auto-screenshot!
        mock_host.next_observe_overrides.append({"tree": sparse_tree})
        before_bg = len(mock_host.requests)
        res_bg = await tool.execute(
            "obs-sparse-bg",
            {
                "op": "observe",
                "app_id": capcut,
                "window_id": "3582",
                "mode": "ax",
                "lease_mode": "background",
            },
            None,
            None,
            ctx,
        )
        assert not res_bg.is_error
        assert not any(isinstance(b, ImageContent) for b in res_bg.content)
        bg_obs_reqs = [r for r in mock_host.requests[before_bg:] if r["path"] == "/observe"]
        assert [r["envelope"]["params"]["mode"] for r in bg_obs_reqs] == ["ax"]

        # 4. Secure Input active on AX observation NEVER triggers auto-screenshot!
        mock_host.next_observe_overrides.append({"tree": sparse_tree, "secure_input": True})
        before_sec = len(mock_host.requests)
        res_sec = await tool.execute(
            "obs-sparse-sec",
            {"op": "observe", "app_id": capcut, "window_id": "3582", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert not res_sec.is_error
        assert not any(isinstance(b, ImageContent) for b in res_sec.content)
        sec_obs_reqs = [r for r in mock_host.requests[before_sec:] if r["path"] == "/observe"]
        assert [r["envelope"]["params"]["mode"] for r in sec_obs_reqs] == ["ax"]
    finally:
        await controller.dispose()
