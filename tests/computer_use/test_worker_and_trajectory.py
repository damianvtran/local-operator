"""Mock proto: 1 worker execution, peering, steer, redacted trajectory & Desktop API."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from local_operator.computer_use.tool import build_computer_tool
from local_operator.computer_use.trajectory import TrajectoryStore
from local_operator.computer_use.worker import (
    WORKER_ALLOWED_COMPUTER_OPS,
    ComputerUseWorkerController,
    ComputerUseWorkerRecord,
)
from local_operator.harness.types import (
    ChatRequest,
    ImageContent,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolContext,
)
from local_operator.secrets.runtime import _LEDGER
from local_operator.server.desktop import require_desktop
from local_operator.server.routes import desktop_computer
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from tests.computer_use.conftest import MockComputerHostServer


@pytest.mark.asyncio
async def test_observe_window_screenshot_returns_bounded_image_content_no_base64_in_text(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
) -> None:
    session_dir = tmp_path / "session-img"
    session_dir.mkdir(parents=True)
    controller = ComputerUseWorkerController(
        session_id="sess-img",
        config_dir=mock_computer_host.config_root,
        session_dir=session_dir,
    )
    ctx = ToolContext(
        session_id="sess-img",
        session_dir=str(session_dir),
        memory_config_dir=str(mock_computer_host.config_root),
        computer_worker=controller,
    )
    tool = build_computer_tool(ctx)
    assert tool is not None
    try:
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
    finally:
        await controller.dispose()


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
                "lease_mode": "input",
                "max_steps": 15,
            },
            None,
            None,
            ctx,
        )
        assert start_res.is_error is False
        assert start_res.details is not None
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
        assert steer_res.details is not None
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
        assert pause_res.details is not None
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
        assert resume_res.details is not None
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
        assert peer_res.details is not None
        events = peer_res.details["trajectory"]["events"]
        assert any(e["event_type"] == "stale_plan_dropped" for e in events)
        assert any(e["event_type"] == "act" for e in events)

        # 6. Desktop API routes expose live status, apps, blocklist, and worker peering/steering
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

            r_apps = http.get("/v1/desktop/computer/apps")
            assert r_apps.status_code == 200
            apps_body = r_apps.json()["result"]
            assert apps_body["running"] is True
            assert apps_body["error"] is None
            assert any(a["app_id"] == "com.example.Notes" for a in apps_body["apps"])

            r_list = http.get("/v1/desktop/computer/workers")
            assert r_list.status_code == 200
            assert any(w["worker_id"] == worker_id for w in r_list.json()["result"]["workers"])

            r_one = http.get(f"/v1/desktop/computer/workers/{worker_id}", params={"tail": 2})
            assert r_one.status_code == 200
            assert len(r_one.json()["result"]["trajectory"]["events"]) <= 2

            # Blocklist API: V7 voice refusal (403), spoofed authority (400), add, list, remove,
            # and hard-denied unblock refusal (403)
            r_voice = http.post(
                "/v1/desktop/computer/blocklist",
                json={"app_id": "com.example.Mail", "authority": "voice"},
            )
            assert r_voice.status_code == 403
            assert r_voice.json()["detail"]["code"] == "voice_policy_forbidden"
            r_spoof = http.post(
                "/v1/desktop/computer/blocklist",
                json={"app_id": "com.example.Mail", "authority": "operator_cli"},
            )
            assert r_spoof.status_code == 400
            assert r_spoof.json()["detail"]["code"] == "policy_denied"
            r_block = http.post(
                "/v1/desktop/computer/blocklist",
                json={"app_id": "com.example.Mail"},
            )
            assert r_block.status_code == 200
            assert r_block.json()["result"]["blocked_apps"] == ["com.example.mail"]
            r_bl_get = http.get("/v1/desktop/computer/blocklist")
            assert r_bl_get.status_code == 200
            bl_data = r_bl_get.json()["result"]
            assert bl_data["blocked_apps"] == ["com.example.mail"]
            assert bl_data["count"] == 1
            assert "com.1password.1password" in bl_data["hard_denied_apps"]
            r_unblock_hard = http.delete("/v1/desktop/computer/blocklist/com.apple.SecurityAgent")
            assert r_unblock_hard.status_code == 403
            assert r_unblock_hard.json()["detail"]["code"] == "hard_denied_surface"
            r_unblock = http.delete("/v1/desktop/computer/blocklist/com.example.Mail")
            assert r_unblock.status_code == 200
            assert r_unblock.json()["result"]["removed"] is True
            assert r_unblock.json()["result"]["blocked_apps"] == []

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


@pytest.mark.asyncio
async def test_real_run_subagent_worker_lifecycle_steer_and_cancel(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
) -> None:
    """B3: Exercise real run_subagent child surface, trajectory, steering, and cancel."""
    seen_tool_names: list[list[str]] = []
    seen_op_enums: list[list[str]] = []
    turn_index = 0
    ready_to_steer = asyncio.Event()
    steer_done = asyncio.Event()

    async def stub_stream(request: ChatRequest, signal: Any):
        nonlocal turn_index
        del signal
        turn_index += 1
        names = [t.name for t in request.tools]
        seen_tool_names.append(names)
        for t in request.tools:
            if t.name == "computer":
                enum = t.parameters.get("properties", {}).get("op", {}).get("enum")
                if isinstance(enum, list):
                    seen_op_enums.append(list(enum))

        if turn_index == 1:
            # Acquire lease through the restricted child worker_tool!
            yield StreamToolCallDelta(index=0, id="tc-1", name="computer")
            yield StreamToolCallDelta(
                index=0,
                argument_delta=json.dumps(
                    {"op": "lease_acquire", "app_id": "com.example.Notes", "lease_mode": "input"}
                ),
            )
            yield StreamEndEvent(stop_reason="toolUse")
            return

        if turn_index == 2:
            # The worker bypasses the builtin registry. Its own public intent
            # must still be lifted by the loop, never borrowed from the goal.
            yield StreamToolCallDelta(index=0, id="tc-2", name="computer")
            yield StreamToolCallDelta(
                index=0,
                argument_delta=json.dumps(
                    {
                        "i": "Checking available controls",
                        "op": "observe",
                        "app_id": "com.example.Notes",
                        "mode": "ax",
                    }
                ),
            )
            yield StreamEndEvent(stop_reason="toolUse")
            return

        if turn_index == 3:
            # Pause briefly so the test can issue a real mid-flight steer before this call runs!
            ready_to_steer.set()
            await asyncio.wait_for(steer_done.wait(), timeout=3.0)
            yield StreamToolCallDelta(index=0, id="tc-3", name="computer")
            yield StreamToolCallDelta(
                index=0,
                argument_delta=json.dumps(
                    {"op": "observe", "app_id": "com.example.Notes", "mode": "ax"}
                ),
            )
            yield StreamEndEvent(stop_reason="toolUse")
            return

        # Turn 4+: finish cleanly with a factual summary
        yield StreamTextDelta(delta="Completed Notes task after steering.")
        yield StreamEndEvent(stop_reason="stop")

    transcript_dir = tmp_path / "sess-real-subagent"
    transcript = Transcript(transcript_dir)
    model = ModelSpec(provider="test", model_id="m", context_window=8192)
    session = Session(
        model=model,
        stream_fn=stub_stream,
        tools=[],
        transcript=transcript,
        system_blocks_provider=lambda: [],
        cwd=str(tmp_path),
    )

    controller = ComputerUseWorkerController(
        session_id=session.session_id,
        config_dir=mock_computer_host.config_root,
        session_dir=transcript_dir,
        parent_session=session,
    )
    try:
        record = await controller.start(
            goal="Inspect Notes window",
            target=None,
            app_ids=["com.example.Notes"],
            lease_mode="input",
            max_steps=10,
        )
        assert record.job_id is not None

        # Wait until turn 3, then mid-flight steer via real SubagentComms.steer!
        await asyncio.wait_for(ready_to_steer.wait(), timeout=5.0)
        steer_snap = await controller.steer(
            record.worker_id,
            command="instruct",
            instruction="Wrap up now",
        )
        assert steer_snap["generation"] == 1
        steer_done.set()

        # Wait for the watcher task (driven by jobs.settled_event) to finish cleanly.
        assert record._watcher_task is not None
        await asyncio.wait_for(record._watcher_task, timeout=8.0)

        # Verify child received ONLY the restricted worker_tool!
        assert seen_tool_names
        assert all(names == ["computer"] for names in seen_tool_names)
        assert seen_op_enums
        assert all(set(enum) == set(WORKER_ALLOWED_COMPUTER_OPS) for enum in seen_op_enums)

        labeled = [
            (req["path"], req["envelope"]["worker_id"], base64.b64decode(label, validate=True))
            for req in mock_computer_host.requests
            if (label := req["headers"].get("X-Lop-Cursor-Intent"))
        ]
        assert labeled == [("/observe", record.worker_id, b"Checking available controls")]

        # Verify settlement, trajectory recording, generation gate, and lease release!
        assert record.state == "completed"
        assert record.final_summary == "Completed Notes task after steering."
        assert mock_computer_host.active_lease is None
        assert len(mock_computer_host.released_leases) >= 1
        snap = controller.status(record.worker_id)
        event_types = [e["event_type"] for e in snap["trajectory"]["events"]]
        assert "lease_acquired" in event_types
        assert "observe" in event_types
        assert "stale_plan_dropped" in event_types
        assert "worker_end" in event_types

        # Second worker: verify real cancel awaits jobs.cancel and releases lease!
        cancel_gate = asyncio.Event()

        async def blocking_stream(request: ChatRequest, signal: Any):
            del request
            if not cancel_gate.is_set():
                yield StreamToolCallDelta(index=0, id="tc-c1", name="computer")
                yield StreamToolCallDelta(
                    index=0,
                    argument_delta=json.dumps(
                        {
                            "op": "lease_acquire",
                            "app_id": "com.example.Notes",
                            "lease_mode": "input",
                        }
                    ),
                )
                yield StreamEndEvent(stop_reason="toolUse")
                cancel_gate.set()
                return
            while signal is None or not signal.aborted:
                await asyncio.sleep(0.02)
            yield StreamEndEvent(stop_reason="aborted")

        session._stream_fn = blocking_stream
        rec2 = await controller.start(
            goal="Long task to cancel",
            app_ids=["com.example.Notes"],
            lease_mode="input",
            max_steps=10,
        )
        await asyncio.wait_for(cancel_gate.wait(), timeout=5.0)
        # Allow lease_acquire tool execution to complete before cancelling.
        for _ in range(50):
            if rec2.lease_id is not None:
                break
            await asyncio.sleep(0.02)
        assert rec2.lease_id is not None
        stop_snap = await controller.stop(rec2.worker_id)
        assert stop_snap["state"] == "cancelled"
        assert mock_computer_host.active_lease is None
        assert rec2._watcher_task is not None
        await asyncio.wait_for(rec2._watcher_task, timeout=5.0)
    finally:
        await controller.dispose()
        await session.dispose()
