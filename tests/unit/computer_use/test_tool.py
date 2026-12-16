"""Unit tests for computer tool op='ground', permission_handoff, and proto 1 extensions."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from local_operator.computer_use.backend import ComputerHostClient
from local_operator.computer_use.policy import ComputerPolicyStore
from local_operator.computer_use.protocol import (
    CursorStateParams,
    DirectEvent,
    DirectEventsParams,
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
    policy.grant("com.example.Notes", scope="persistent", authority="operator_ui")

    def jev_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "where" in body["questions"]:
            return httpx.Response(
                200,
                json={
                    "model": "jev-1.14.0",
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
                "model": "jev-1.14.0",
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
            assert st.details["preferred_system1_route"] == "radient:jev-1.14"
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
            assert g_res.details["screen_point"] == [400, 150]
            assert g_res.details["vendor"] == "radient"
            assert g_res.details["model"] == "jev-1.14"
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
            assert ground_ev.data["model"] == "jev-1.14"
            assert ground_ev.data["mode"] == "system1_decision"
            assert ground_ev.data["cost_usd"] == pytest.approx(0.0003)

            # Zero raw base64 or secrets on disk in JSONL!
            raw_jsonl = traj.path.read_text(encoding="utf-8")
            assert "data:image/" not in raw_jsonl
            assert "rad-ground-key" not in raw_jsonl
        finally:
            await controller.dispose()


@pytest.mark.asyncio
async def test_computer_tool_permission_handoff_on_policy_and_os_permission_denied(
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

        # 1. Unapproved normal app -> policy_denied WITH structured permission_handoff
        res_unapproved = await tool.execute(
            "c-pol",
            {"op": "observe", "app_id": "com.example.Notes", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert res_unapproved.is_error is True
        assert res_unapproved.details is not None
        assert res_unapproved.details["code"] == "policy_denied"
        handoff = res_unapproved.details["permission_handoff"]
        assert handoff == {
            "kind": "computer_permission_required",
            "reason": "app_approval_required",
            "missing_permissions": [],
            "app_id": "com.example.notes",
            "session_id": "sess-handoff",
            "approve_and_guide_route": "/v1/desktop/computer/permissions/approve-and-guide",
            "wizard_command": "lop permissions wizard",
            "can_resume_after_grant": True,
        }

        # 2. Hard deny-list app (1Password / System Settings) -> hard_denied_surface, NO handoff!
        for denied_app in ("com.1password.1password", "com.apple.systempreferences"):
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

        # 3. Approved app hitting OS permission_denied -> os_permission_missing handoff
        policy.grant("com.example.Notes", scope="persistent", authority="operator_ui")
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
            "approve_and_guide_route": "/v1/desktop/computer/permissions/approve-and-guide",
            "wizard_command": "lop permissions wizard",
            "can_resume_after_grant": True,
        }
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
