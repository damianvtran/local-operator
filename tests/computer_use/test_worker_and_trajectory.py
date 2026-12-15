"""Mock proto: 1 worker execution, peering, steer, redacted trajectory & Desktop API."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from local_operator.computer_use.policy import ComputerPolicyStore
from local_operator.computer_use.tool import build_computer_tool
from local_operator.computer_use.trajectory import TrajectoryStore
from local_operator.computer_use.worker import (
    ComputerUseWorkerController,
    ComputerUseWorkerRecord,
)
from local_operator.harness.types import ImageContent, TextContent, ToolContext
from local_operator.secrets.runtime import _LEDGER
from local_operator.server.desktop import require_desktop
from local_operator.server.routes import desktop_computer
from tests.computer_use.conftest import MockComputerHostServer


@pytest.mark.asyncio
async def test_observe_window_screenshot_returns_bounded_image_content_no_base64_in_text(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
) -> None:
    store = ComputerPolicyStore(mock_computer_host.config_root)
    store.grant("com.example.Notes", scope="persistent", authority="operator_ui")

    session_dir = tmp_path / "session-img"
    session_dir.mkdir(parents=True)
    ctx = ToolContext(
        session_id="sess-img",
        session_dir=str(session_dir),
        memory_config_dir=str(mock_computer_host.config_root),
    )
    tool = build_computer_tool(ctx)
    assert tool is not None

    res = await tool.execute(
        "call-obs",
        {
            "op": "observe",
            "app_id": "com.example.Notes",
            "mode": "window_screenshot",
        },
        None,
        None,
        ctx,
    )
    assert res.is_error is False
    image_blocks = [b for b in res.content if isinstance(b, ImageContent)]
    text_blocks = [b for b in res.content if isinstance(b, TextContent)]
    assert len(image_blocks) == 1
    assert image_blocks[0].mime_type in {"image/png", "image/jpeg", "image/webp"}
    assert image_blocks[0].source_sha256 is not None
    # Tool text carries concise AX tree summary, never raw base64!
    assert "e2 [AXButton]" in text_blocks[0].text
    assert mock_computer_host._tiny_png_b64 not in text_blocks[0].text


def test_trajectory_redacts_secrets_and_never_persists_base64(tmp_path: Path) -> None:
    secret_val = "sk-live-super-secret-computer-99887766"
    _LEDGER.register(secret_val)
    try:
        traj = TrajectoryStore(tmp_path, "cw_test01", "sess-1")
        ref = traj.save_screenshot_artifact(
            frame_id="f1",
            observation_id="obs-1",
            raw_bytes=b"\x89PNG\r\n\x1a\nfakebytes",
            mime_type="image/png",
            width=800,
            height=500,
        )
        assert Path(ref.path).is_file()
        assert len(ref.sha256) == 64

        ev1 = traj.append(
            "observe",
            step=1,
            summary=f"Observed secret={secret_val}",
            data={
                "data_b64": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB",
                "note": f"token is {secret_val}",
            },
            artifact_refs=[ref],
        )
        ev2 = traj.append("act", step=2, summary="Clicked Save")
        ev3 = traj.append("act", step=3, summary="Typed title")

        raw_jsonl = traj.path.read_text(encoding="utf-8")
        assert secret_val not in raw_jsonl
        assert "iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB" not in raw_jsonl
        assert "<stripped-binary>" in raw_jsonl
        assert ref.path in raw_jsonl

        # Query modes: from_step/to_step, tail, after_seq
        q_steps = traj.query(from_step=2, to_step=3)
        assert [e.step for e in q_steps.events] == [2, 3]
        q_tail = traj.query(tail=1)
        assert [e.seq for e in q_tail.events] == [ev3.seq]
        q_after = traj.query(after_seq=ev1.seq)
        assert [e.seq for e in q_after.events] == [ev2.seq, ev3.seq]
    finally:
        with _LEDGER._lock:
            _LEDGER._values.discard(secret_val)


@pytest.mark.asyncio
async def test_worker_live_peering_mid_flight_steer_pause_resume_cancel_and_turn_cleanup(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
) -> None:
    store = ComputerPolicyStore(mock_computer_host.config_root)
    store.grant("com.example.Notes", scope="persistent", authority="operator_ui")

    class _FakeSession:
        def __init__(self) -> None:
            self.session_id = "sess-worker"
            self._config_dir = mock_computer_host.config_root
            self._dir = tmp_path / "sess-worker"
            self._dir.mkdir(parents=True, exist_ok=True)
            self.jobs = None
            self.subagent_comms = None

        def _session_dir(self) -> str:
            return str(self._dir)

    fake_session = _FakeSession()
    step_gate = asyncio.Event()
    observed_stale_rejection: list[str] = []

    async def custom_runner(
        record: ComputerUseWorkerRecord,
        worker_tool: Any,
    ) -> str:
        # Confirm non-recursive restriction inside the worker child tool!
        rec_refusal = await worker_tool.execute(
            "w-rec",
            {"op": "worker_start", "goal": "recursive", "app_id": "com.example.Notes"},
            None,
            None,
            None,
        )
        assert rec_refusal.is_error is True

        # Step 1: acquire lease through the real worker_tool and record step 1
        lease_res = await worker_tool.execute(
            "w-lease",
            {"op": "lease_acquire", "app_id": "com.example.Notes", "lease_mode": "input"},
            None,
            None,
            None,
        )
        assert lease_res.is_error is False
        plan_gen = record.generation
        record.trajectory.append("observe", step=1, generation=plan_gen, summary="Observed Notes")
        record.step_count = 1
        step_gate.set()

        # Wait until steered / paused / resumed
        await asyncio.sleep(0.08)
        stale_msg = controller.check_generation(record, plan_gen)
        if stale_msg is not None:
            observed_stale_rejection.append(stale_msg)
            record.trajectory.append(
                "stale_plan_dropped",
                step=2,
                generation=record.generation,
                summary=stale_msg,
            )
            record.step_count = 2

        # Block while paused; wake on resume or cancel
        await controller.wait_if_paused(record)
        record.trajectory.append(
            "act",
            step=3,
            generation=record.generation,
            summary="Completed steered instruction",
        )
        record.step_count = 3
        await asyncio.sleep(0.5)
        return "done"

    controller = ComputerUseWorkerController(
        session_id=fake_session.session_id,
        config_dir=mock_computer_host.config_root,
        session_dir=fake_session._dir,
        parent_session=fake_session,  # type: ignore[arg-type]
        runner_factory=custom_runner,
    )
    ctx = ToolContext(
        session_id=fake_session.session_id,
        session_dir=fake_session._session_dir(),
        memory_config_dir=str(mock_computer_host.config_root),
        computer_worker=controller,
    )
    tool = build_computer_tool(ctx)
    assert tool is not None

    try:
        # 1. Start worker via tool
        start_res = await tool.execute(
            "c-start",
            {
                "op": "worker_start",
                "goal": "Create a note",
                "app_id": "com.example.Notes",
                "max_steps": 15,
            },
            None,
            None,
            ctx,
        )
        assert start_res.is_error is False
        worker_id = start_res.details["worker_id"]
        await asyncio.wait_for(step_gate.wait(), timeout=2.0)

        # 2. Steer with instruct -> bumps generation so old plan_gen drops!
        steer_res = await tool.execute(
            "c-steer",
            {
                "op": "worker_steer",
                "worker_id": worker_id,
                "command": "instruct",
                "instruction": "Title it Weekly Sync instead",
            },
            None,
            None,
            ctx,
        )
        assert steer_res.is_error is False
        assert steer_res.details["generation"] == 1

        # 3. Pause immediately releases the active lease on the companion host!
        pause_res = await tool.execute(
            "c-pause",
            {
                "op": "worker_steer",
                "worker_id": worker_id,
                "command": "pause",
            },
            None,
            None,
            ctx,
        )
        assert pause_res.is_error is False
        assert pause_res.details["state"] == "paused"
        assert mock_computer_host.active_lease is None
        assert len(mock_computer_host.released_leases) >= 1

        # 4. Resume lets the worker continue and record step 3
        resume_res = await tool.execute(
            "c-resume",
            {
                "op": "worker_steer",
                "worker_id": worker_id,
                "command": "resume",
            },
            None,
            None,
            ctx,
        )
        assert resume_res.is_error is False
        assert resume_res.details["state"] == "running"
        await asyncio.sleep(0.15)
        assert observed_stale_rejection, "monotonic generation check should detect stale plan"

        # 5. Peer live trajectory via worker_status
        peer_res = await tool.execute(
            "c-status",
            {
                "op": "worker_status",
                "worker_id": worker_id,
                "from_step": 1,
                "to_step": 3,
            },
            None,
            None,
            ctx,
        )
        assert peer_res.is_error is False
        events = peer_res.details["trajectory"]["events"]
        assert any(e["event_type"] == "stale_plan_dropped" for e in events)
        assert any(e["event_type"] == "act" for e in events)

        # 6. Desktop API routes expose live status, approvals, and worker peering/steering
        api_app = FastAPI()
        api_app.state.config_dir = mock_computer_host.config_root
        api_app.dependency_overrides[require_desktop] = lambda: None
        api_app.include_router(desktop_computer.router)
        with TestClient(api_app) as http:
            r_status = http.get("/v1/desktop/computer/status")
            assert r_status.status_code == 200
            status_body = r_status.json()["result"]
            assert status_body["liveness"] == "fresh"
            assert "session_key" not in (status_body.get("host") or {})

            r_list = http.get("/v1/desktop/computer/workers")
            assert r_list.status_code == 200
            assert any(w["worker_id"] == worker_id for w in r_list.json()["result"]["workers"])

            r_one = http.get(f"/v1/desktop/computer/workers/{worker_id}", params={"tail": 2})
            assert r_one.status_code == 200
            assert len(r_one.json()["result"]["trajectory"]["events"]) <= 2

            # Approvals API: grant, V7 voice refusal (403), revoke
            r_voice = http.post(
                "/v1/desktop/computer/approvals",
                json={"app_id": "com.example.Mail", "authority": "voice"},
            )
            assert r_voice.status_code == 403
            r_grant = http.post(
                "/v1/desktop/computer/approvals",
                json={"app_id": "com.example.Mail", "scope": "persistent"},
            )
            assert r_grant.status_code == 200
            r_rev = http.delete("/v1/desktop/computer/approvals/com.example.Mail")
            assert r_rev.status_code == 200
            assert r_rev.json()["result"]["removed"] == 1

            # Stop via Desktop API
            r_stop = http.post(f"/v1/desktop/computer/workers/{worker_id}/stop")
            assert r_stop.status_code == 200
            assert r_stop.json()["result"]["state"] == "cancelled"

        # 7. Direct lease turn cleanup releases active lease on attention-turn end
        acq = await tool.execute(
            "c-lease",
            {
                "op": "lease_acquire",
                "app_id": "com.example.Notes",
                "lease_mode": "input",
            },
            None,
            None,
            ctx,
        )
        assert acq.is_error is False
        assert mock_computer_host.active_lease is not None
        await controller.cleanup_turn()
        assert mock_computer_host.active_lease is None
    finally:
        await controller.dispose()
