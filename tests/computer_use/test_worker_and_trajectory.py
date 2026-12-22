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
    COMPUTER_WORKER_SYSTEM_INSTRUCTIONS,
    WORKER_ALLOWED_COMPUTER_OPS,
    ComputerUseWorkerController,
    ComputerUseWorkerRecord,
)
from local_operator.harness import subagent as subagent_mod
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
from local_operator.model.configure import SessionStreamFn, create_stream_fn
from local_operator.providers.failover import ProviderError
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
    secret_val = "synthetic-trajectory-secret"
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
    seen_turn4_texts: list[str] = []
    turn_index = 0
    tc3_yielded = False
    ready_to_steer = asyncio.Event()
    steer_done = asyncio.Event()

    async def stub_stream(request: ChatRequest, signal: Any):
        nonlocal turn_index, tc3_yielded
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
            # Park in-flight so mid-turn voice/typed steer preempts this LLM
            # stream immediately via ``steer_superseded`` before tc-3 can fire.
            ready_to_steer.set()
            await asyncio.wait_for(steer_done.wait(), timeout=3.0)
            tc3_yielded = True
            yield StreamToolCallDelta(index=0, id="tc-3", name="computer")
            yield StreamToolCallDelta(
                index=0,
                argument_delta=json.dumps(
                    {"op": "observe", "app_id": "com.example.Notes", "mode": "ax"}
                ),
            )
            yield StreamEndEvent(stop_reason="toolUse")
            return

        # Turn 4+: receives the drained steer instruction and finishes cleanly.
        seen_turn4_texts.extend(m.text for m in request.messages if m.role == "user")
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

        # The restricted host computer tool plus the gated builtin send tool,
        # and nothing else, are declared on every real child model call.
        assert seen_tool_names
        assert all(
            len(names) == 2 and set(names) == {"computer", "send"} for names in seen_tool_names
        )
        assert seen_op_enums
        assert all(set(enum) == set(WORKER_ALLOWED_COMPUTER_OPS) for enum in seen_op_enums)

        labeled = [
            (req["path"], req["envelope"]["worker_id"], base64.b64decode(label, validate=True))
            for req in mock_computer_host.requests
            if (label := req["headers"].get("X-Lop-Cursor-Intent"))
        ]
        assert labeled == [("/observe", record.worker_id, b"Checking available controls")]

        # Verify settlement, in-stream voice steer preemption (tc-3 never ran),
        # drained steering delivery on turn 4, trajectory recording, and lease release!
        assert tc3_yielded is False
        assert any("Wrap up now" in txt for txt in seen_turn4_texts)
        assert record.state == "completed"
        assert record.final_summary == "Completed Notes task after steering."
        assert mock_computer_host.active_lease is None
        assert len(mock_computer_host.released_leases) >= 1
        snap = controller.status(record.worker_id)
        event_types = [e["event_type"] for e in snap["trajectory"]["events"]]
        assert "lease_acquired" in event_types
        assert "observe" in event_types
        assert "steer" in event_types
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


@pytest.mark.asyncio
async def test_real_worker_post_plan_generation_gate_drops_stale_tool_call(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
) -> None:
    """R2-B5: Post-plan generation bump (no in-stream abort) drops stale tool calls at the gate."""
    turn_index = 0
    record_holder: list[ComputerUseWorkerRecord] = []

    async def stub_stream(request: ChatRequest, signal: Any):
        nonlocal turn_index
        del request, signal
        turn_index += 1
        if turn_index == 1:
            yield StreamToolCallDelta(index=0, id="gp-1", name="computer")
            yield StreamToolCallDelta(
                index=0,
                argument_delta=json.dumps(
                    {"op": "lease_acquire", "app_id": "com.example.Notes", "lease_mode": "input"}
                ),
            )
            yield StreamEndEvent(stop_reason="toolUse")
            return
        if turn_index == 2:
            # Emit a planned observe call and bump generation right after the
            # stream finishes yielding (simulating a steer arriving between LLM
            # plan completion and tool dispatch, without in-stream abort).
            yield StreamToolCallDelta(index=0, id="gp-2", name="computer")
            yield StreamToolCallDelta(
                index=0,
                argument_delta=json.dumps(
                    {"op": "observe", "app_id": "com.example.Notes", "mode": "ax"}
                ),
            )
            yield StreamEndEvent(stop_reason="toolUse")
            if record_holder:
                rec = record_holder[0]
                rec.generation += 1
                rec.latest_instruction = "Re-observe before acting"
            return
        yield StreamTextDelta(delta="Handled stale plan cleanly.")
        yield StreamEndEvent(stop_reason="stop")

    transcript_dir = tmp_path / "sess-post-plan-gate"
    session = Session(
        model=ModelSpec(provider="test", model_id="m", context_window=8192),
        stream_fn=stub_stream,
        tools=[],
        transcript=Transcript(transcript_dir),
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
            goal="Verify post-plan generation gate",
            app_ids=["com.example.Notes"],
            lease_mode="input",
            max_steps=10,
        )
        obs_after_bootstrap = sum(
            1 for req in mock_computer_host.requests if req["path"] == "/observe"
        )
        record_holder.append(record)
        assert record._watcher_task is not None
        await asyncio.wait_for(record._watcher_task, timeout=8.0)

        assert record.state == "completed"
        assert record.final_summary == "Handled stale plan cleanly."
        # Stale observe call must have been blocked at the gate — zero post-bootstrap /observe RPCs!
        assert (
            sum(1 for req in mock_computer_host.requests if req["path"] == "/observe")
            == obs_after_bootstrap
        )
        snap = controller.status(record.worker_id)
        event_types = [e["event_type"] for e in snap["trajectory"]["events"]]
        assert "lease_acquired" in event_types
        assert "stale_plan_dropped" in event_types
        assert "worker_end" in event_types
    finally:
        await controller.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_real_worker_hands_off_by_name_and_never_executes_forbidden_shapes(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real child uses builtin send, while its surface gate blocks wider reach."""
    import os

    from local_operator.session.runtime import registry
    from local_operator.tools import builtin
    from tests.unit.tools.test_send_tool import _start_peer

    registrant, _alias, handle = await _start_peer("Ada")
    synthetic_pids = {910_001, 910_002}
    real_pid_alive = registry.pid_alive

    def synthetic_pid_alive(pid: int, *, check_zombie: bool = False) -> bool:
        if pid in synthetic_pids:
            return True
        return real_pid_alive(pid, check_zombie=check_zombie)

    monkeypatch.setattr(registry, "pid_alive", synthetic_pid_alive)
    for index, pid in enumerate(sorted(synthetic_pids)):
        registry.publish(
            registry.SessionRecord(
                pid=pid,
                kind="tui",
                session_id=f"worker-multi-{index}",
                conversation_name=f"multi session {index}",
                cwd="/tmp",
                model_label="test/model",
                control_port=9,
                control_key="synthetic",
                started=True,
            )
        )

    send_executions: list[dict[str, Any]] = []
    bash_executions: list[dict[str, Any]] = []
    real_send = builtin.execute_send
    real_bash = builtin.execute_bash

    async def counted_send(*args: Any, **kwargs: Any) -> Any:
        send_executions.append(dict(args[1]))
        return await real_send(*args, **kwargs)

    async def counted_bash(*args: Any, **kwargs: Any) -> Any:
        bash_executions.append(dict(args[1]))
        return await real_bash(*args, **kwargs)

    monkeypatch.setattr(builtin, "execute_send", counted_send)
    monkeypatch.setattr(builtin, "execute_bash", counted_bash)

    calls: list[tuple[str, dict[str, Any]]] = [
        (
            "send",
            {
                "target": "Ada",
                "message": "Please take this handoff",
                "wake": False,
                "i": "Tell Ada",
            },
        ),
        ("send", {"target": "Ada", "message": "steer", "now": True}),
        ("send", {"target": "Ada", "message": "wait", "patience": "5m"}),
        ("send", {"target": "Ada", "message": "repeat", "repeat": True}),
        ("send", {"target": "Ada", "model": "test/other"}),
        ("send", {"target": "Ada", "message": "remote", "peer": "other-device"}),
        ("send", {"session": "alias-session", "message": "raw id"}),
        ("send", {"pid": os.getppid(), "message": "raw pid"}),
        ("bash", {"command": "printf forbidden > worker-should-not-write"}),
        ("send", {"target": "fake", "message": "self"}),
        ("send", {"target": "multi session", "message": "ambiguous"}),
    ]
    seen_tool_names: list[list[str]] = []
    turn_index = 0

    async def scripted_stream(request: ChatRequest, signal: Any):
        nonlocal turn_index
        del signal
        seen_tool_names.append([tool.name for tool in request.tools])
        if turn_index < len(calls):
            name, args = calls[turn_index]
            turn_index += 1
            yield StreamToolCallDelta(index=0, id=f"handoff-{turn_index}", name=name)
            yield StreamToolCallDelta(index=0, argument_delta=json.dumps(args))
            yield StreamEndEvent(stop_reason="toolUse")
            return
        yield StreamTextDelta(delta="Handoff attempt complete")
        yield StreamEndEvent(stop_reason="stop")

    surfaces: list[Any] = []
    profiles: list[Any] = []
    real_run_subagent = subagent_mod.run_subagent

    def capture_surface(*args: Any, **kwargs: Any) -> Any:
        surfaces.append(kwargs["surface"])
        profiles.append(kwargs["profile_override"])
        return real_run_subagent(*args, **kwargs)

    monkeypatch.setattr(subagent_mod, "run_subagent", capture_surface)
    transcript_dir = tmp_path / "sess-handoff"
    session = Session(
        model=ModelSpec(provider="test", model_id="m", context_window=8192),
        stream_fn=scripted_stream,
        tools=[],
        transcript=Transcript(transcript_dir),
        system_blocks_provider=lambda: [],
        cwd=str(tmp_path),
        yolo=True,
    )
    controller = ComputerUseWorkerController(
        session_id=session.session_id,
        config_dir=mock_computer_host.config_root,
        session_dir=transcript_dir,
        parent_session=session,
    )
    try:
        record = await controller.start(
            goal="Tell Ada to take this handoff",
            app_ids=["com.example.Notes"],
            lease_mode="background",
            max_steps=20,
        )
        assert record._watcher_task is not None
        await asyncio.wait_for(record._watcher_task, timeout=20.0)

        assert record.state == "completed", record.last_error
        assert seen_tool_names
        assert all(
            len(names) == 2 and set(names) == {"computer", "send"} for names in seen_tool_names
        )
        assert len(surfaces) == 1 and len(profiles) == 1
        surface = surfaces[0]
        profile = profiles[0]
        assert profile.tools == ("computer", "send")
        assert profile.may_delegate is False
        assert surface.ceiling == frozenset({"send"})
        assert [tool.name for tool in surface.host_tools] == ["computer"]
        assert "send(target=" in COMPUTER_WORKER_SYSTEM_INSTRUCTIONS
        assert "Ada" in COMPUTER_WORKER_SYSTEM_INSTRUCTIONS

        gate = surface.tool_gate
        assert gate is not None
        assert gate("computer", {"op": "observe"}) is None
        assert (
            gate("send", {"target": "Ada", "message": "hello", "wake": False, "i": "Handoff"})
            is None
        )
        forbidden: list[dict[str, Any]] = [{"message": "missing target"}]
        for key, value in [
            ("session", "alias-session"),
            ("pid", os.getppid()),
            ("peer", "other-device"),
            ("model", "test/other"),
            ("now", True),
            ("patience", "5m"),
            ("repeat", True),
            ("unknown", True),
        ]:
            forbidden.append({"target": "Ada", "message": "x", key: value})
        assert all(gate("send", args) is not None for args in forbidden)
        assert gate("task", {}) is not None
        assert gate("bash", {}) is not None

        # Only the valid name send, self-send, and ambiguity checks reached the
        # REAL resolver. Every forbidden shape/tool was stopped before execute.
        assert len(send_executions) == 3, send_executions
        assert bash_executions == []
        deliveries = [call for call in handle.calls if call[0] == "receive_peer_message"]
        assert len(deliveries) == 1, deliveries
        assert deliveries[0][1] == ("Please take this handoff",)
        assert deliveries[0][2]["wake"] is False
        assert not (tmp_path / "worker-should-not-write").exists()
    finally:
        await controller.dispose()
        await session.dispose()
        registrant.close()


class _FakeRouteClock:
    """Wall and monotonic clocks in one deterministic millisecond domain."""

    def __init__(self) -> None:
        self.start_ms = self.now_ms = 1_000_000_000_000

    def time(self) -> float:
        return self.now_ms / 1000.0

    def monotonic(self) -> float:
        return self.now_ms / 1000.0

    def perf_counter(self) -> float:
        return self.now_ms / 1000.0

    def advance_to(self, elapsed_ms: int) -> None:
        self.now_ms = self.start_ms + elapsed_ms


class _WorkerFailoverRig:
    """Advance one script only when a synthetic provider actually serves it."""

    def __init__(
        self,
        clock: _FakeRouteClock,
        *,
        status: int,
        message: str,
        retryable: bool,
        final_step: int,
        elapsed_ms_by_step: dict[int, int] | None,
        recover_at_step: int | None,
    ) -> None:
        self.clock = clock
        self.status = status
        self.message = message
        self.retryable = retryable
        self.final_step = final_step
        self.elapsed_ms_by_step = dict(elapsed_ms_by_step or {})
        self.recover_at_step = recover_at_step
        self.step = 0
        self.healthy = False
        self.attempts: list[tuple[int, str]] = []
        self.probes: list[tuple[int, str, ChatRequest]] = []
        self.probe_rearmed = asyncio.Event()

    async def before_attempt(self, route: Any) -> None:
        elapsed_ms = self.elapsed_ms_by_step.pop(self.step, None)
        if elapsed_ms is not None:
            self.clock.advance_to(elapsed_ms)
            # Advancing wall time won't expire asyncio's timer. Wake the real
            # controller and let a due failure rearm before the next tool result.
            self.probe_rearmed.clear()
            route.notify_probe_wake()
            if 0 < route.next_probe_at_ms <= self.clock.now_ms:
                await self.probe_rearmed.wait()
        if self.step == self.recover_at_step:
            self.healthy = True

    def primary_error(self, provider: str) -> ProviderError | None:
        if provider != "a" or self.healthy:
            return None
        return ProviderError(self.status, self.message, retryable=self.retryable)

    def events(self) -> list[Any]:
        step = self.step
        if step >= self.final_step:
            return [
                StreamTextDelta(delta="route task complete"),
                StreamEndEvent(stop_reason="stop"),
            ]
        return [
            StreamToolCallDelta(index=0, id=f"route-{step}", name="computer"),
            StreamToolCallDelta(
                index=0,
                argument_delta=json.dumps(
                    {
                        "i": f"Observe step {step}",
                        "op": "observe",
                        "app_id": "com.example.Notes",
                        "mode": "ax",
                    }
                ),
            ),
            StreamEndEvent(stop_reason="toolUse"),
        ]


class _WorkerFailoverClient:
    def __init__(self, rig: _WorkerFailoverRig, provider: str, route: Any) -> None:
        self.rig = rig
        self.provider = provider
        self.route = route

    async def stream(self, request: ChatRequest, api_key: str | None, oauth_access: Any = None):
        del api_key, oauth_access
        self.rig.attempts.append((self.rig.step, self.provider))
        is_probe = request.purpose == "recovery_probe"
        if is_probe:
            # A synthetic ping never consumes a step of the user's script.
            clock = self.rig.clock
            self.rig.probes.append((clock.now_ms - clock.start_ms, self.provider, request))
        else:
            await self.rig.before_attempt(self.route)
        error = self.rig.primary_error(self.provider)
        if error is not None:
            raise error
        if is_probe:
            yield StreamEndEvent(stop_reason="stop")
            return
        events = self.rig.events()
        self.rig.step += 1
        for event in events:
            yield event


async def _exercise_failover_worker(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    status: int,
    message: str,
    retryable: bool,
    final_step: int,
    elapsed_ms_by_step: dict[int, int] | None = None,
    recover_at_step: int | None = None,
    recovery_probe_enabled: bool | None = None,
) -> dict[str, Any]:
    """Drive a REAL worker child and SessionStreamFn over synthetic A/B clients."""
    from dataclasses import replace

    import local_operator.model.configure as configure_module
    import local_operator.providers.failover as failover_module
    import local_operator.providers.recovery_probe as recovery_probe_module
    from tests.unit.providers.test_failover import FakeAuth

    clock = _FakeRouteClock()
    monkeypatch.setattr(configure_module, "time", clock)
    monkeypatch.setattr(failover_module, "time", clock)
    # A real wall clock would see every deadline written by the fake clock
    # as already expired, even immediately after a failed probe rearmed it.
    monkeypatch.setattr(recovery_probe_module, "time", clock)
    rig = _WorkerFailoverRig(
        clock,
        status=status,
        message=message,
        retryable=retryable,
        final_step=final_step,
        elapsed_ms_by_step=elapsed_ms_by_step,
        recover_at_step=recover_at_step,
    )

    original_failure = failover_module.FailoverRouteState.record_probe_failure

    def record_failure(self: Any, now_ms: int | None = None) -> None:
        original_failure(self, now_ms)
        rig.probe_rearmed.set()

    monkeypatch.setattr(failover_module.FailoverRouteState, "record_probe_failure", record_failure)

    class _RecoveryAuth(FakeAuth):
        # Keep the synthetic credential readable so a later probe can model
        # quota/provider recovery; the real failover classifier and cascade run.
        def rotate_sibling(
            self,
            provider: str,
            session_id: str | None,
            error: Any,
            api_key: str | None = None,
            *,
            model_id: str = "",
        ) -> bool:
            del session_id, error, model_id
            self.rotations.append((provider, api_key))
            return False

    auth = _RecoveryAuth({"a": ["synthetic-a"], "b": ["synthetic-b"]})
    retry: dict[str, Any] = {
        "usageAwareFallback": False,
        "baseDelayMs": 1,
        "maxRetries": 0,
        "fallbackChains": {"default": ["b/fallback"]},
    }
    if recovery_probe_enabled is not None:
        retry["recoveryProbeEnabled"] = recovery_probe_enabled
    stream = create_stream_fn(
        auth,  # type: ignore[arg-type]
        {"retry": retry},
        session_id="route-parent",
    )

    def client_for(stream: Any, spec: ModelSpec) -> Any:
        return _WorkerFailoverClient(rig, spec.provider, stream._route_state)

    monkeypatch.setattr(SessionStreamFn, "_client_for", client_for)
    route_events: list[tuple[str, str | None]] = []
    original_change = SessionStreamFn._on_route_change
    original_settle = SessionStreamFn._on_route_settle

    async def record_change(self: Any, target: Any, reason: str) -> None:
        route_events.append(("change", target.selector if target is not None else None))
        await original_change(self, target, reason)

    async def record_settle(self: Any, target: Any, reason: str) -> None:
        route_events.append(("settle", target.selector if target is not None else None))
        await original_settle(self, target, reason)

    monkeypatch.setattr(SessionStreamFn, "_on_route_change", record_change)
    monkeypatch.setattr(SessionStreamFn, "_on_route_settle", record_settle)

    reprobes: list[bool] = []
    original_request = Session.request_route_reprobe

    def record_request(self: Any, *, withdraw: bool = False, launch_pin: object = None) -> None:
        reprobes.append(withdraw)
        original_request(self, withdraw=withdraw, launch_pin=launch_pin)

    monkeypatch.setattr(Session, "request_route_reprobe", record_request)

    tool_results: list[dict[str, Any]] = []
    real_run_subagent = subagent_mod.run_subagent

    def capture_tool_results(*args: Any, **kwargs: Any) -> Any:
        surface = kwargs["surface"]
        original_observer = surface.on_tool_result

        def observe(
            tool_name: str, args: dict[str, Any], content: list[Any], is_error: bool
        ) -> None:
            tool_results.append(
                {
                    "tool_name": tool_name,
                    "args": dict(args),
                    "is_error": is_error,
                    "content": [getattr(block, "text", repr(block)) for block in content],
                }
            )
            if original_observer is not None:
                original_observer(tool_name, args, content, is_error)

        kwargs["surface"] = replace(surface, on_tool_result=observe)
        return real_run_subagent(*args, **kwargs)

    monkeypatch.setattr(subagent_mod, "run_subagent", capture_tool_results)
    transcript_dir = tmp_path / "sess-route-recovery"
    session = Session(
        model=ModelSpec(provider="a", model_id="primary", context_window=8192),
        stream_fn=stream,
        tools=[],
        transcript=Transcript(transcript_dir),
        system_blocks_provider=lambda: [],
        cwd=str(tmp_path),
        yolo=True,
    )
    controller = ComputerUseWorkerController(
        session_id=session.session_id,
        config_dir=mock_computer_host.config_root,
        session_dir=transcript_dir,
        parent_session=session,
    )
    try:
        record = await controller.start(
            goal="Observe through synthetic route recovery",
            app_ids=["com.example.Notes"],
            lease_mode="input",
            max_steps=20,
        )
        post_bootstrap_idx = len(mock_computer_host.requests)
        assert record._watcher_task is not None
        await asyncio.wait_for(record._watcher_task, timeout=20.0)
        tool_host_requests = [
            req
            for req in mock_computer_host.requests[post_bootstrap_idx:]
            if req["path"] not in ("/lease", "/cursor/state")
        ]
        return {
            "attempts": list(rig.attempts),
            "probes": list(rig.probes),
            "route_events": list(route_events),
            "reprobes": list(reprobes),
            "state": record.state,
            "last_error": record.last_error,
            "final_summary": record.final_summary,
            "host_requests": len(tool_host_requests),
            "tool_results": list(tool_results),
        }
    finally:
        await controller.dispose()
        await session.dispose()
        await stream.close()


@pytest.mark.asyncio
async def test_real_worker_metered_reprobe_recovers_primary_after_quota(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = await _exercise_failover_worker(
        mock_computer_host,
        tmp_path,
        monkeypatch,
        status=402,
        message="Insufficient credits",
        retryable=False,
        final_step=3,
        elapsed_ms_by_step={2: 61_000},
        recover_at_step=3,
    )

    # A's plain 402/credits failure pins B. Results inside the TTL/cooldown
    # stay on B; the result after 61s arms one probe, and recovered A serves
    # the final call and settles the route back exactly once.
    assert result["attempts"] == [(0, "a"), (0, "b"), (1, "b"), (2, "b"), (3, "a")]
    assert result["probes"] == []
    assert result["reprobes"] == [False]
    assert result["route_events"] == [
        ("change", "b/fallback"),
        ("settle", "b/fallback"),
        ("settle", None),
    ]
    assert result["state"] == "completed", result["last_error"]
    assert result["host_requests"] == 3, result["tool_results"]


@pytest.mark.asyncio
async def test_real_worker_failed_reprobe_resumes_fallback_without_route_spam(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = await _exercise_failover_worker(
        mock_computer_host,
        tmp_path,
        monkeypatch,
        status=503,
        message="overloaded",
        retryable=True,
        final_step=4,
        elapsed_ms_by_step={2: 61_000},
        # Pin the metered path; the default periodic path is covered separately.
        recovery_probe_enabled=False,
    )

    # The due probe hits A once and fails; B resumes the SAME script step. The
    # following result is inside the renewed 60s memo/cooldown, so B finishes
    # without another A call and without any new route-change/settle notice.
    assert result["attempts"] == [
        (0, "a"),
        (0, "b"),
        (1, "b"),
        (2, "b"),
        (3, "a"),
        (3, "b"),
        (4, "b"),
    ]
    assert result["probes"] == []
    assert result["reprobes"] == [False]
    assert result["route_events"] == [("change", "b/fallback"), ("settle", "b/fallback")]
    assert result["state"] == "completed", result["last_error"]
    assert result["host_requests"] == 4, result["tool_results"]


@pytest.mark.asyncio
async def test_real_worker_default_periodic_reprobes_keep_work_on_fallback(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Cross the metered threshold, then sample both sides of the default
    # 15-minute initial delay and the 30-minute interval after a failed ping.
    result = await _exercise_failover_worker(
        mock_computer_host,
        tmp_path,
        monkeypatch,
        status=503,
        message="overloaded",
        retryable=True,
        final_step=7,
        elapsed_ms_by_step={2: 61_000, 3: 899_999, 4: 900_000, 5: 2_699_999, 6: 2_700_000},
    )

    assert [(ms, provider) for ms, provider, _ in result["probes"]] == [
        (900_000, "a"),
        (2_700_000, "a"),
    ]
    for _, _, ping in result["probes"]:
        assert ping.isolated and not ping.system_blocks and not ping.tools
        assert [(m.role, m.text) for m in ping.messages] == [("user", "ping")]
    # Both pings fail while B is serving a request. Neither retries a user
    # prompt on A, duplicates a computer action, nor changes the pinned route.
    assert result["attempts"] == [
        (0, "a"),
        (0, "b"),
        (1, "b"),
        (2, "b"),
        (3, "b"),
        (4, "b"),
        (4, "a"),
        (5, "b"),
        (6, "b"),
        (6, "a"),
        (7, "b"),
    ]
    assert result["reprobes"] == []
    assert result["route_events"] == [("change", "b/fallback"), ("settle", "b/fallback")]
    assert result["state"] == "completed", result["last_error"]
    assert result["final_summary"] == "route task complete"
    assert result["host_requests"] == 7, result["tool_results"]
    assert [tool["is_error"] for tool in result["tool_results"]] == [False] * 7


@pytest.mark.asyncio
async def test_real_worker_request_defect_400_does_not_cascade(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = await _exercise_failover_worker(
        mock_computer_host,
        tmp_path,
        monkeypatch,
        status=400,
        message="unsupported field",
        retryable=False,
        final_step=0,
    )

    assert result["attempts"] == [(0, "a")]
    assert result["route_events"] == []
    assert result["reprobes"] == []
    assert result["state"] == "failed"
    assert "HTTP 400" in (result["last_error"] or "")
    assert "invalid request" in (result["last_error"] or "").lower()
    assert result["host_requests"] == 0


@pytest.mark.asyncio
async def test_worker_send_name_only_negative_matrix_and_numeric_name_collision(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BLOCKER-1: worker send rejects 12-hex ID, numeric PID, cwd basename; numeric name wins."""
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.server import RuntimeServer
    from tests.unit.tools.test_send_tool import _DetailHandle

    # Peer 1: conversation_name="Build", pid=424242, session_id="a1b2c3d4e5f6",
    # cwd="/tmp/unique-worker-proj".
    # Peer 2: conversation_name="424242", pid=424243, session_id="f6e5d4c3b2a1",
    # cwd="/tmp/other-proj".
    build_handle = _DetailHandle()
    numeric_handle = _DetailHandle()
    build_server = RuntimeServer(build_handle, kind="tui")
    numeric_server = RuntimeServer(numeric_handle, kind="tui")
    build_server.start()
    numeric_server.start()
    synthetic_pids = {424_242, 424_243}
    real_pid_alive = registry.pid_alive

    def synthetic_pid_alive(pid: int, *, check_zombie: bool = False) -> bool:
        if pid in synthetic_pids:
            return True
        return real_pid_alive(pid, check_zombie=check_zombie)

    monkeypatch.setattr(registry, "pid_alive", synthetic_pid_alive)
    try:
        build_server.set_record_started(True)
        numeric_server.set_record_started(True)
        await build_server.wait_until_published()
        await numeric_server.wait_until_published()
        registry.publish(
            registry.SessionRecord(
                pid=424_242,
                kind="tui",
                session_id="a1b2c3d4e5f6",
                conversation_name="Build",
                cwd="/tmp/unique-worker-proj",
                model_label="test/model",
                control_port=build_server._record.control_port,
                control_key=build_server._record.control_key,
                started=True,
            )
        )
        registry.publish(
            registry.SessionRecord(
                pid=424_243,
                kind="tui",
                session_id="f6e5d4c3b2a1",
                conversation_name="424242",
                cwd="/tmp/other-proj",
                model_label="test/model",
                control_port=numeric_server._record.control_port,
                control_key=numeric_server._record.control_key,
                started=True,
            )
        )

        calls: list[tuple[str, dict[str, Any]]] = [
            # Raw 12-hex session ID must NOT resolve in name_only mode.
            ("send", {"target": "a1b2c3d4e5f6", "message": "by raw id", "wake": False}),
            # Numeric PID of another peer (424243) must NOT resolve as PID.
            ("send", {"target": "424243", "message": "by raw pid", "wake": False}),
            # Cwd basename must NOT resolve in name_only mode.
            ("send", {"target": "unique-worker-proj", "message": "by cwd", "wake": False}),
            # Numeric conversation name "424242" MUST resolve to conversation "424242",
            # NEVER to conversation "Build" whose PID happens to be 424242!
            ("send", {"target": "424242", "message": "for numeric name", "wake": False}),
        ]
        from local_operator.tools import builtin

        tool_results: list[tuple[str, bool, str]] = []
        real_send = builtin.execute_send

        async def recording_send(*args: Any, **kwargs: Any) -> Any:
            res = await real_send(*args, **kwargs)
            target = (
                str(args[1].get("target", ""))
                if len(args) > 1 and isinstance(args[1], dict)
                else ""
            )
            text = getattr(res.content[0], "text", "") if getattr(res, "content", None) else ""
            tool_results.append((target, bool(getattr(res, "is_error", False)), str(text)))
            return res

        monkeypatch.setattr(builtin, "execute_send", recording_send)
        turn_index = 0

        async def scripted_stream(request: ChatRequest, signal: Any):
            nonlocal turn_index
            del request, signal
            if turn_index < len(calls):
                name, args = calls[turn_index]
                turn_index += 1
                yield StreamToolCallDelta(index=0, id=f"neg-{turn_index}", name=name)
                yield StreamToolCallDelta(index=0, argument_delta=json.dumps(args))
                yield StreamEndEvent(stop_reason="toolUse")
                return
            yield StreamTextDelta(delta="Done.")
            yield StreamEndEvent(stop_reason="stop")

        transcript_dir = tmp_path / "sess-name-only-matrix"
        session = Session(
            model=ModelSpec(provider="test", model_id="m", context_window=8192),
            stream_fn=scripted_stream,
            tools=[],
            transcript=Transcript(transcript_dir),
            system_blocks_provider=lambda: [],
            cwd=str(tmp_path),
            yolo=True,
        )
        controller = ComputerUseWorkerController(
            session_id=session.session_id,
            config_dir=mock_computer_host.config_root,
            session_dir=transcript_dir,
            parent_session=session,
        )
        try:
            record = await controller.start(
                goal="Test name-only send matrix",
                app_ids=["com.example.Notes"],
                lease_mode="background",
                max_steps=10,
            )
            assert record._watcher_task is not None
            await asyncio.wait_for(record._watcher_task, timeout=20.0)
            assert record.state == "completed", record.last_error
        finally:
            await controller.dispose()
            await session.dispose()

        # Peer "Build" (pid=424242, id=a1b2c3d4e5f6, cwd=unique-worker-proj) received ZERO messages.
        build_deliveries = [c for c in build_handle.calls if c[0] == "receive_peer_message"]
        assert build_deliveries == [], build_deliveries

        # Peer named "424242" received ONLY the numeric-name message (not the 424243 PID message).
        numeric_deliveries = [c for c in numeric_handle.calls if c[0] == "receive_peer_message"]
        assert len(numeric_deliveries) == 1, numeric_deliveries
        assert numeric_deliveries[0][1] == ("for numeric name",)
        # First three calls (raw 12-hex ID, numeric PID, cwd basename) all failed cleanly.
        assert len(tool_results) == 4, tool_results
        assert all(is_err for _, is_err, _ in tool_results[:3]), tool_results
        assert tool_results[3][1] is False, tool_results[3]
    finally:
        build_server.close()
        numeric_server.close()


@pytest.mark.asyncio
async def test_worker_fast_bootstrap_preacquires_lease_cursor_and_attaches_sparse_ax_screenshot(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
) -> None:
    """Fix 4A: input workers pre-acquire lease, show cursor at t=0, and seed Turn-1 screenshot."""
    from local_operator.harness.types import ImageContent

    sparse_tree = {
        "kind": "full",
        "base_observation_id": None,
        "nodes": [
            {
                "ref": "e1",
                "parent": None,
                "index": 0,
                "role": "AXWindow",
                "name": "Notes",
                "value": None,
                "enabled": True,
                "focused": True,
                "bounds": {"x": 0, "y": 0, "width": 800, "height": 500},
                "actions": ["raise"],
                "redacted": False,
            }
        ],
        "removed": [],
        "truncated": False,
    }
    mock_computer_host.next_observe_overrides.append({"tree": sparse_tree})

    seen_turn1_prompts: list[str] = []
    seen_turn1_images: list[ImageContent] = []

    async def turn1_stream(request: ChatRequest, signal: Any):
        del signal
        for msg in request.messages:
            if getattr(msg, "role", None) == "user":
                seen_turn1_prompts.append(msg.text)
                for block in getattr(msg, "content", ()) or ():
                    if isinstance(block, ImageContent):
                        seen_turn1_images.append(block)
        yield StreamTextDelta(delta="Clicked Agree on Turn 1.")
        yield StreamEndEvent(stop_reason="stop")

    transcript_dir = tmp_path / "sess-fast-bootstrap"
    session = Session(
        model=ModelSpec(provider="test", model_id="m", context_window=8192, supports_images=True),
        stream_fn=turn1_stream,
        tools=[],
        transcript=Transcript(transcript_dir),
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
            goal="Accept Terms & Conditions",
            app_ids=["com.example.Notes"],
            lease_mode="input",
            max_steps=10,
        )
        # Immediately on return from start(): app-scoped lease is bound (NOT pinned
        # to a single window_id so multi-window apps keep access to sibling windows),
        # window_id=w1 is seeded into Turn 1, and .thinking cursor heartbeat is queued!
        assert record.lease is not None and record.lease_id is not None
        assert record.lease.target is not None
        assert record.lease.target.app_id == "com.example.Notes"
        assert record.lease.target.window_id is None
        assert record.target is not None and record.target.window_id is None
        assert record._watcher_task is not None
        await asyncio.wait_for(record._watcher_task, timeout=8.0)

        assert record.state == "completed", record.last_error
        assert any(
            "Pre-acquired active lease" in p and "window_id=w1" in p for p in seen_turn1_prompts
        )
        assert any("Pre-seeded initial screenshot" in p for p in seen_turn1_prompts)
        assert len(seen_turn1_images) >= 1, "Turn 1 must receive initial screenshot ImageContent"
        assert any(cs.get("mode") == "thinking" for cs in mock_computer_host.cursor_states)
        assert mock_computer_host.active_lease is None

        # Policy fail-closed check: hard-denied window title must NEVER pre-acquire or attach!
        orig_dispatch = mock_computer_host._dispatch

        def keychain_window_dispatch(path: str, env: dict[str, Any]):
            if path == "/apps" and (env.get("params") or {}).get("operation", "list") == "list":
                return mock_computer_host._ok(
                    str(env.get("request_id", "req")),
                    {
                        "apps": [
                            {
                                "app_id": "com.example.Notes",
                                "name": "Notes",
                                "pid": 4242,
                                "active": True,
                                "windows": [
                                    {
                                        "window_id": "w-sec",
                                        "app_id": "com.example.Notes",
                                        "title": "Keychain Access wants to sign",
                                        "bounds": {"x": 0, "y": 0, "width": 500, "height": 300},
                                        "focused": True,
                                        "onscreen": True,
                                    }
                                ],
                            }
                        ],
                        "focused_window_id": "w-sec",
                    },
                )
            return orig_dispatch(path, env)

        mock_computer_host._dispatch = keychain_window_dispatch  # type: ignore[method-assign]
        try:
            seen_turn1_images.clear()
            rec_sec = await controller.start(
                goal="Inspect secure window",
                app_ids=["com.example.Notes"],
                lease_mode="input",
                max_steps=5,
            )
            assert rec_sec.lease_id is None
            assert rec_sec._watcher_task is not None
            await asyncio.wait_for(rec_sec._watcher_task, timeout=8.0)
            assert seen_turn1_images == []
        finally:
            mock_computer_host._dispatch = orig_dispatch  # type: ignore[method-assign]
    finally:
        await controller.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_worker_status_wait_s_wakes_immediately_on_state_step_and_timeout(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
) -> None:
    """Fix 4B: worker_status(wait_s=...) wakes immediately on step/state change and rejects bool."""
    import time as _time

    from local_operator.computer_use.tool import build_computer_tool
    from local_operator.harness.types import ToolContext

    step_gate = asyncio.Event()
    finish_gate = asyncio.Event()

    async def runner(record: ComputerUseWorkerRecord, worker_tool: Any) -> str:
        await step_gate.wait()
        await worker_tool.execute(
            "w-obs-1",
            {"op": "observe", "app_id": "com.example.Notes", "mode": "ax"},
            None,
            None,
            ToolContext(session_id=record.session_id),
        )
        await finish_gate.wait()
        return "worker done"

    controller = ComputerUseWorkerController(
        session_id="sess-wait-status",
        config_dir=mock_computer_host.config_root,
        session_dir=tmp_path,
        runner_factory=runner,
    )
    ctx = ToolContext(
        session_id="sess-wait-status", memory_config_dir=str(mock_computer_host.config_root)
    )
    tool = build_computer_tool(ctx, controller_override=controller)
    assert tool is not None

    try:
        # 1. Bool wait_s=True must be rejected cleanly by validation.
        bad = await tool.execute(
            "ws-bool",
            {"op": "worker_status", "worker_id": "cw-none", "wait_s": True},
            None,
            None,
            ctx,
        )
        assert bad.is_error

        record = await controller.start(goal="Wait status test", app_ids=["com.example.Notes"])

        # 2. Timeout when nothing changes returns quickly after wait_s.
        t0 = _time.monotonic()
        r_timeout = await tool.execute(
            "ws-timeout",
            {"op": "worker_status", "worker_id": record.worker_id, "wait_s": 0.05},
            None,
            None,
            ctx,
        )
        dt_timeout = _time.monotonic() - t0
        assert not r_timeout.is_error and r_timeout.details is not None
        assert r_timeout.details["state"] == "running"
        assert r_timeout.details["step_count"] == 0
        assert dt_timeout < 1.0

        # 3. Wakes immediately when worker advances a step!
        async def trigger_step() -> None:
            await asyncio.sleep(0.03)
            step_gate.set()

        t1 = _time.monotonic()
        step_task = asyncio.create_task(trigger_step())
        r_step = await tool.execute(
            "ws-step",
            {"op": "worker_status", "worker_id": record.worker_id, "wait_s": 5.0},
            None,
            None,
            ctx,
        )
        await step_task
        dt_step = _time.monotonic() - t1
        assert not r_step.is_error and r_step.details is not None
        assert r_step.details["step_count"] >= 1
        assert dt_step < 1.5

        # 4. Wakes immediately when worker completes!
        async def trigger_finish() -> None:
            await asyncio.sleep(0.03)
            finish_gate.set()

        t2 = _time.monotonic()
        fin_task = asyncio.create_task(trigger_finish())
        r_done = await tool.execute(
            "ws-done",
            {"op": "worker_status", "worker_id": record.worker_id, "wait_s": 5.0},
            None,
            None,
            ctx,
        )
        await fin_task
        dt_done = _time.monotonic() - t2
        assert not r_done.is_error and r_done.details is not None
        assert r_done.details["state"] == "completed"
        assert r_done.details["final_summary"] == "worker done"
        assert dt_done < 1.5
    finally:
        step_gate.set()
        finish_gate.set()
        await controller.dispose()


@pytest.mark.asyncio
async def test_worker_bootstrap_fails_closed_when_denied_app_frontmost_or_onscreen(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
) -> None:
    """Finding #2: denied frontmost apps abort bootstrap; on-screen denied apps skip screenshots."""
    from local_operator.harness.types import ImageContent

    seen_turn1_images: list[ImageContent] = []

    async def noop_stream(request: ChatRequest, signal: Any):
        del signal
        for msg in request.messages:
            if getattr(msg, "role", None) == "user":
                for block in getattr(msg, "content", ()) or ():
                    if isinstance(block, ImageContent):
                        seen_turn1_images.append(block)
        yield StreamTextDelta(delta="Done.")
        yield StreamEndEvent(stop_reason="stop")

    transcript_dir = tmp_path / "sess-bootstrap-denied"
    session = Session(
        model=ModelSpec(provider="test", model_id="m", context_window=8192, supports_images=True),
        stream_fn=noop_stream,
        tools=[],
        transcript=Transcript(transcript_dir),
        system_blocks_provider=lambda: [],
        cwd=str(tmp_path),
    )
    controller = ComputerUseWorkerController(
        session_id=session.session_id,
        config_dir=mock_computer_host.config_root,
        session_dir=transcript_dir,
        parent_session=session,
    )
    controller.policy_store.block_app("com.example.BlockedApp")

    orig_dispatch = mock_computer_host._dispatch
    apps_payload: list[dict[str, Any]] = []
    focused_win = "w-1p"

    def custom_dispatch(path: str, env: dict[str, Any]):
        if path == "/apps" and (env.get("params") or {}).get("operation", "list") == "list":
            return mock_computer_host._ok(
                str(env.get("request_id", "req")),
                {"apps": apps_payload, "focused_window_id": focused_win},
            )
        return orig_dispatch(path, env)

    mock_computer_host._dispatch = custom_dispatch  # type: ignore[method-assign]
    try:
        # Case A: 1Password frontmost with Notes in background -> zero lease, zero screenshot.
        apps_payload[:] = [
            {
                "app_id": "com.1password.1password",
                "name": "1Password",
                "pid": 1111,
                "active": True,
                "frontmost": True,
                "windows": [
                    {
                        "window_id": "w-1p",
                        "app_id": "com.1password.1password",
                        "title": "1Password",
                        "bounds": {"x": 0, "y": 0, "width": 800, "height": 500},
                        "focused": True,
                        "onscreen": True,
                    }
                ],
            },
            {
                "app_id": "com.example.Notes",
                "name": "Notes",
                "pid": 4242,
                "active": False,
                "windows": [
                    {
                        "window_id": "w1",
                        "app_id": "com.example.Notes",
                        "title": "Untitled",
                        "bounds": {"x": 10, "y": 20, "width": 800, "height": 500},
                        "focused": False,
                        "onscreen": True,
                    }
                ],
            },
        ]
        mock_computer_host.requests.clear()
        seen_turn1_images.clear()
        rec_desktop = await controller.start(
            goal="Open Steam",
            lease_mode="input",
            cursor_scope="desktop",
            max_steps=5,
        )
        assert rec_desktop.lease_id is None
        assert rec_desktop._watcher_task is not None
        await asyncio.wait_for(rec_desktop._watcher_task, timeout=8.0)
        assert seen_turn1_images == []
        assert not any(r["path"] in ("/lease", "/observe") for r in mock_computer_host.requests)

        # Also fail closed for targeted worker when user-blocked app is frontmost!
        apps_payload[0]["app_id"] = "com.example.BlockedApp"
        apps_payload[0]["name"] = "BlockedApp"
        apps_payload[0]["windows"][0]["app_id"] = "com.example.BlockedApp"
        mock_computer_host.requests.clear()
        seen_turn1_images.clear()
        rec_targeted = await controller.start(
            goal="Inspect Notes",
            app_ids=["com.example.Notes"],
            lease_mode="input",
            max_steps=5,
        )
        assert rec_targeted.lease_id is None
        assert rec_targeted._watcher_task is not None
        await asyncio.wait_for(rec_targeted._watcher_task, timeout=8.0)
        assert seen_turn1_images == []
        assert not any(r["path"] in ("/lease", "/observe") for r in mock_computer_host.requests)

        # Case B: Safari frontmost, but 1Password has an on-screen background window ->
        # targetless desktop worker MUST NOT capture a full-display screenshot!
        focused_win = "w-safari"
        apps_payload[:] = [
            {
                "app_id": "com.apple.Safari",
                "name": "Safari",
                "pid": 2222,
                "active": True,
                "frontmost": True,
                "windows": [
                    {
                        "window_id": "w-safari",
                        "app_id": "com.apple.Safari",
                        "title": "Start Page",
                        "bounds": {"x": 0, "y": 0, "width": 1200, "height": 800},
                        "focused": True,
                        "onscreen": True,
                    }
                ],
            },
            {
                "app_id": "com.1password.1password",
                "name": "1Password",
                "pid": 1111,
                "active": False,
                "frontmost": False,
                "windows": [
                    {
                        "window_id": "w-1p",
                        "app_id": "com.1password.1password",
                        "title": "1Password",
                        "bounds": {"x": 50, "y": 50, "width": 600, "height": 400},
                        "focused": False,
                        "onscreen": True,
                        "minimized": False,
                    }
                ],
            },
        ]
        # Case B: Safari frontmost, but 1Password has an on-screen background window ->
        # targetless desktop worker still pre-acquires a safe desktop lease on Safari
        # for t=0 cursor visibility, while NEVER capturing any /observe or screenshot!
        mock_computer_host.requests.clear()
        seen_turn1_images.clear()
        rec_bg_denied = await controller.start(
            goal="Open Steam",
            lease_mode="input",
            cursor_scope="desktop",
            max_steps=5,
        )
        assert rec_bg_denied.lease is not None
        assert rec_bg_denied.lease.cursor_scope == "desktop"
        assert rec_bg_denied.lease.target.app_id == "com.apple.Safari"
        assert rec_bg_denied.lease.target.window_id is None
        assert rec_bg_denied.target is None
        assert rec_bg_denied._watcher_task is not None
        await asyncio.wait_for(rec_bg_denied._watcher_task, timeout=8.0)
        assert seen_turn1_images == []
        assert not any(r["path"] == "/observe" for r in mock_computer_host.requests)
    finally:
        mock_computer_host._dispatch = orig_dispatch  # type: ignore[method-assign]
        await controller.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_worker_bootstrap_targetless_desktop_scope_not_trapped_in_frontmost_app(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
) -> None:
    """Finding #2: targetless desktop workers don't pin Safari and can launch Steam/observe Dock."""
    from local_operator.harness.types import ImageContent

    orig_dispatch = mock_computer_host._dispatch

    def safari_front_dispatch(path: str, env: dict[str, Any]):
        if path == "/apps" and (env.get("params") or {}).get("operation", "list") == "list":
            return mock_computer_host._ok(
                str(env.get("request_id", "req")),
                {
                    "apps": [
                        {
                            "app_id": "com.apple.Safari",
                            "name": "Safari",
                            "pid": 2222,
                            "active": True,
                            "frontmost": True,
                            "windows": [
                                {
                                    "window_id": "w-safari",
                                    "app_id": "com.apple.Safari",
                                    "title": "Start Page",
                                    "bounds": {"x": 0, "y": 0, "width": 1200, "height": 800},
                                    "focused": True,
                                    "onscreen": True,
                                }
                            ],
                        }
                    ],
                    "focused_window_id": "w-safari",
                },
            )
        return orig_dispatch(path, env)

    mock_computer_host._dispatch = safari_front_dispatch  # type: ignore[method-assign]

    seen_turn1_prompts: list[str] = []
    seen_turn1_images: list[ImageContent] = []
    tool_outcomes: list[tuple[str, bool]] = []
    calls = [
        ("computer", {"op": "observe", "app_id": "com.apple.dock", "mode": "ax"}),
        ("computer", {"op": "apps", "operation": "launch", "app_id": "com.valvesoftware.steam"}),
    ]
    turn_index = 0

    async def desktop_stream(request: ChatRequest, signal: Any):
        nonlocal turn_index
        del signal
        if turn_index == 0:
            for msg in request.messages:
                if getattr(msg, "role", None) == "user":
                    seen_turn1_prompts.append(msg.text)
                    for block in getattr(msg, "content", ()) or ():
                        if isinstance(block, ImageContent):
                            seen_turn1_images.append(block)
        for msg in request.messages:
            if getattr(msg, "role", None) == "tool":
                tool_outcomes.append((msg.text, bool(getattr(msg, "is_error", False))))
        if turn_index < len(calls):
            name, args = calls[turn_index]
            turn_index += 1
            yield StreamToolCallDelta(index=0, id=f"desk-{turn_index}", name=name)
            yield StreamToolCallDelta(index=0, argument_delta=json.dumps(args))
            yield StreamEndEvent(stop_reason="toolUse")
            return
        yield StreamTextDelta(delta="Launched Steam.")
        yield StreamEndEvent(stop_reason="stop")

    transcript_dir = tmp_path / "sess-desktop-unpinned"
    session = Session(
        model=ModelSpec(provider="test", model_id="m", context_window=8192, supports_images=True),
        stream_fn=desktop_stream,
        tools=[],
        transcript=Transcript(transcript_dir),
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
            goal="Open Steam",
            lease_mode="input",
            cursor_scope="desktop",
            max_steps=8,
        )
        # Targetless desktop worker pre-acquires a t=0 desktop-scope lease on
        # Safari (window_id=None, record.target=None) so the visible agent cursor
        # appears immediately, without pinning/trapping it from Dock or Steam!
        assert record.lease is not None and record.lease_id is not None
        assert record.lease.cursor_scope == "desktop"
        assert record.lease.target.app_id == "com.apple.Safari"
        assert record.lease.target.window_id is None
        assert record.target is None
        assert record._watcher_task is not None
        await asyncio.wait_for(record._watcher_task, timeout=8.0)
        assert record.state == "completed", record.last_error
        assert any(
            "Visible running apps:" in p and "com.apple.Safari" in p for p in seen_turn1_prompts
        )
        assert len(seen_turn1_images) == 1
        assert len(tool_outcomes) >= 2
        assert all(not is_err for _, is_err in tool_outcomes), tool_outcomes
        assert mock_computer_host.active_lease is None
    finally:
        mock_computer_host._dispatch = orig_dispatch  # type: ignore[method-assign]
        await controller.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_worker_bootstrap_keeps_multi_window_scope_unpinned(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
) -> None:
    """Finding #2: caller-unpinned single-app workers can observe/act on sibling window w2."""
    orig_dispatch = mock_computer_host._dispatch

    def multi_win_dispatch(path: str, env: dict[str, Any]):
        if path == "/apps" and (env.get("params") or {}).get("operation", "list") == "list":
            return mock_computer_host._ok(
                str(env.get("request_id", "req")),
                {
                    "apps": [
                        {
                            "app_id": "com.example.Notes",
                            "name": "Notes",
                            "pid": 4242,
                            "active": True,
                            "windows": [
                                {
                                    "window_id": "w1",
                                    "app_id": "com.example.Notes",
                                    "title": "Main",
                                    "bounds": {"x": 10, "y": 20, "width": 800, "height": 500},
                                    "focused": True,
                                    "onscreen": True,
                                },
                                {
                                    "window_id": "w2",
                                    "app_id": "com.example.Notes",
                                    "title": "Inspector",
                                    "bounds": {"x": 820, "y": 20, "width": 300, "height": 500},
                                    "focused": False,
                                    "onscreen": True,
                                },
                            ],
                        }
                    ],
                    "focused_window_id": "w1",
                },
            )
        return orig_dispatch(path, env)

    mock_computer_host._dispatch = multi_win_dispatch  # type: ignore[method-assign]

    seen_prompts: list[str] = []
    tool_results: list[tuple[str, bool]] = []
    step = 0

    async def multi_win_stream(request: ChatRequest, signal: Any):
        nonlocal step
        del signal
        if step == 0:
            for msg in request.messages:
                if getattr(msg, "role", None) == "user":
                    seen_prompts.append(msg.text)
            step = 1
            yield StreamToolCallDelta(index=0, id="mw-1", name="computer")
            yield StreamToolCallDelta(
                index=0,
                argument_delta=json.dumps(
                    {
                        "op": "observe",
                        "app_id": "com.example.Notes",
                        "window_id": "w2",
                        "mode": "ax",
                    }
                ),
            )
            yield StreamEndEvent(stop_reason="toolUse")
            return
        for msg in request.messages:
            if getattr(msg, "role", None) == "tool":
                tool_results.append((msg.text, bool(getattr(msg, "is_error", False))))
        yield StreamTextDelta(delta="Observed w2.")
        yield StreamEndEvent(stop_reason="stop")

    transcript_dir = tmp_path / "sess-multi-win"
    session = Session(
        model=ModelSpec(provider="test", model_id="m", context_window=8192, supports_images=True),
        stream_fn=multi_win_stream,
        tools=[],
        transcript=Transcript(transcript_dir),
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
            goal="Inspect second window",
            app_ids=["com.example.Notes"],
            lease_mode="input",
            max_steps=6,
        )
        assert record.lease is not None and record.lease.target is not None
        assert record.lease.target.app_id == "com.example.Notes"
        assert record.lease.target.window_id is None
        assert record._watcher_task is not None
        await asyncio.wait_for(record._watcher_task, timeout=8.0)
        assert record.state == "completed", record.last_error
        assert any("window_id=w1" in p and "window_id=w2" in p for p in seen_prompts)
        assert tool_results and not tool_results[-1][1], tool_results
        assert "outside the lease scope" not in tool_results[-1][0]
    finally:
        mock_computer_host._dispatch = orig_dispatch  # type: ignore[method-assign]
        await controller.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_worker_start_stop_race_launch_failure_and_bootstrap_timeout(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding #4: stop() during bootstrap, subagent launch errors, and timeout stay clean."""
    from local_operator.harness import subagent as subagent_mod

    seen_prompts: list[str] = []

    async def simple_stream(request: ChatRequest, signal: Any):
        del signal
        for msg in request.messages:
            if getattr(msg, "role", None) == "user":
                seen_prompts.append(msg.text)
        yield StreamTextDelta(delta="Done.")
        yield StreamEndEvent(stop_reason="stop")

    transcript_dir = tmp_path / "sess-races"
    session = Session(
        model=ModelSpec(provider="test", model_id="m", context_window=8192, supports_images=True),
        stream_fn=simple_stream,
        tools=[],
        transcript=Transcript(transcript_dir),
        system_blocks_provider=lambda: [],
        cwd=str(tmp_path),
    )
    controller = ComputerUseWorkerController(
        session_id=session.session_id,
        config_dir=mock_computer_host.config_root,
        session_dir=transcript_dir,
        parent_session=session,
    )
    in_lease = asyncio.Event()
    release_lease = asyncio.Event()
    try:
        # Race A: stop() while bootstrap is awaiting lease_acquire -> never spawns run_subagent,
        # releases any acquired lease, marks record cancelled with ended_at set.
        orig_lease_acquire = controller.client.lease_acquire

        async def gated_lease_acquire(*args: Any, **kwargs: Any) -> Any:
            res = await orig_lease_acquire(*args, **kwargs)
            in_lease.set()
            await release_lease.wait()
            return res

        subagent_calls: list[str] = []
        orig_run_subagent = subagent_mod.run_subagent

        def spy_run_subagent(*args: Any, **kwargs: Any) -> Any:
            subagent_calls.append(str(args[0]))
            return orig_run_subagent(*args, **kwargs)

        monkeypatch.setattr(controller.client, "lease_acquire", gated_lease_acquire)
        monkeypatch.setattr(subagent_mod, "run_subagent", spy_run_subagent)

        start_task = asyncio.create_task(
            controller.start(
                goal="Race stop during bootstrap",
                app_ids=["com.example.Notes"],
                lease_mode="input",
                max_steps=5,
            )
        )
        await asyncio.wait_for(in_lease.wait(), timeout=5.0)
        worker_ids = [w["worker_id"] for w in controller.list_workers()]
        assert len(worker_ids) == 1
        await controller.stop(worker_ids[0])
        release_lease.set()
        rec_a = await asyncio.wait_for(start_task, timeout=5.0)
        assert rec_a.state == "cancelled"
        assert rec_a.ended_at is not None
        assert rec_a.lease_id is None
        assert subagent_calls == []
        assert mock_computer_host.active_lease is None

        # Race B: run_subagent raises -> transitions to failed (never zombie "starting")
        # and releases pre-acquired lease.
        monkeypatch.setattr(controller.client, "lease_acquire", orig_lease_acquire)

        def boom_run_subagent(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("boom subagent launch")

        monkeypatch.setattr(subagent_mod, "run_subagent", boom_run_subagent)
        with pytest.raises(RuntimeError, match="boom subagent launch"):
            await controller.start(
                goal="Fail run_subagent",
                app_ids=["com.example.Notes"],
                lease_mode="input",
                max_steps=5,
            )
        failed_rows = [w for w in controller.list_workers() if w["goal"] == "Fail run_subagent"]
        assert len(failed_rows) == 1
        rec_b = controller._workers[failed_rows[0]["worker_id"]]
        assert rec_b.state == "failed"
        assert rec_b.ended_at is not None
        assert rec_b.lease_id is None
        assert mock_computer_host.active_lease is None
        assert any(ev.event_type == "worker_end" for ev in rec_b.trajectory.query().events)

        # Race C: bootstrap times out AFTER lease_acquire -> releases partial lease and
        # Turn-1 prompt strictly matches runtime state (no stale lease claim).
        monkeypatch.setattr(subagent_mod, "run_subagent", orig_run_subagent)
        orig_observe = controller.client.observe

        async def slow_observe(*args: Any, **kwargs: Any) -> Any:
            await asyncio.sleep(1.5)
            return await orig_observe(*args, **kwargs)

        monkeypatch.setattr(controller.client, "observe", slow_observe)
        seen_prompts.clear()
        rec_c = await controller.start(
            goal="Bootstrap timeout after lease",
            app_ids=["com.example.Notes"],
            lease_mode="input",
            max_steps=5,
        )
        assert rec_c.lease_id is None
        assert mock_computer_host.active_lease is None
        assert rec_c._watcher_task is not None
        await asyncio.wait_for(rec_c._watcher_task, timeout=8.0)
        assert rec_c.state == "completed", rec_c.last_error
        assert seen_prompts
        assert not any("Pre-acquired active lease" in p for p in seen_prompts)
    finally:
        release_lease.set()
        await controller.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_desktop_worker_bootstrap_preacquires_lease_ignoring_sentinel_windows(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
) -> None:
    """Fix 2: multi-app desktop worker skips 1x1 off-screen sentinels and pre-acquires t=0 lease."""
    from local_operator.harness.types import ImageContent

    orig_dispatch = mock_computer_host._dispatch

    def steam_dispatch(path: str, env: dict[str, Any]):
        if path == "/apps" and (env.get("params") or {}).get("operation", "list") == "list":
            return mock_computer_host._ok(
                str(env.get("request_id", "req")),
                {
                    "apps": [
                        {
                            "app_id": "com.valvesoftware.steam",
                            "name": "Steam",
                            "pid": 1001,
                            "active": True,
                            "frontmost": True,
                            "windows": [
                                {
                                    "window_id": "99",
                                    "app_id": "com.valvesoftware.steam",
                                    "title": "",
                                    "bounds": {"x": -15000, "y": 16116, "width": 1, "height": 1},
                                    "focused": False,
                                    "onscreen": True,
                                }
                            ],
                        },
                        {
                            "app_id": "com.valvesoftware.steam.helper",
                            "name": "Steam Helper",
                            "pid": 1002,
                            "active": False,
                            "frontmost": False,
                            "windows": [
                                {
                                    "window_id": "121",
                                    "app_id": "com.valvesoftware.steam.helper",
                                    "title": "Steam",
                                    "bounds": {"x": 100, "y": 100, "width": 1200, "height": 800},
                                    "focused": True,
                                    "is_main": True,
                                    "onscreen": True,
                                }
                            ],
                        },
                    ],
                    "focused_window_id": "121",
                },
            )
        return orig_dispatch(path, env)

    sparse_tree = {
        "kind": "full",
        "base_observation_id": None,
        "nodes": [
            {
                "ref": "e1",
                "parent": None,
                "index": 0,
                "role": "AXWindow",
                "name": "Steam",
                "value": None,
                "enabled": True,
                "focused": True,
                "bounds": {"x": 100, "y": 100, "width": 1200, "height": 800},
                "actions": ["raise"],
                "redacted": False,
            }
        ],
        "removed": [],
        "truncated": False,
    }
    mock_computer_host.next_observe_overrides.append({"tree": sparse_tree, "window_title": "Steam"})
    mock_computer_host._dispatch = steam_dispatch  # type: ignore[method-assign]
    seen_prompts: list[str] = []
    seen_images: list[ImageContent] = []

    async def steam_stream(request: ChatRequest, signal: Any):
        del signal
        for msg in request.messages:
            if getattr(msg, "role", None) == "user":
                seen_prompts.append(msg.text)
                for block in getattr(msg, "content", ()) or ():
                    if isinstance(block, ImageContent):
                        seen_images.append(block)
        yield StreamTextDelta(delta="Done.")
        yield StreamEndEvent(stop_reason="stop")

    transcript_dir = tmp_path / "sess-steam-boot"
    session = Session(
        model=ModelSpec(provider="test", model_id="m", context_window=8192, supports_images=True),
        stream_fn=steam_stream,
        tools=[],
        transcript=Transcript(transcript_dir),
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
            goal="Interact with Steam",
            app_ids=["com.valvesoftware.steam", "com.valvesoftware.steam.helper"],
            lease_mode="input",
            cursor_scope="desktop",
            max_steps=6,
        )
        # Immediately at t=0: lease acquired on steam.helper (not sentinel steam),
        # window_id=None, record.target=None, and .thinking cursor heartbeat queued!
        assert record.lease is not None and record.lease_id is not None
        assert record.lease.cursor_scope == "desktop"
        assert record.lease.target.app_id == "com.valvesoftware.steam.helper"
        assert record.lease.target.window_id is None
        assert record.target is None
        assert record._watcher_task is not None
        await asyncio.wait_for(record._watcher_task, timeout=8.0)
        assert record.state == "completed", record.last_error
        assert any("Pre-acquired active lease" in p and "window_id=121" in p for p in seen_prompts)
        assert any("Pre-seeded initial screenshot" in p for p in seen_prompts)
        assert len(seen_images) >= 1
        assert any(cs.get("mode") == "thinking" for cs in mock_computer_host.cursor_states)
    finally:
        mock_computer_host._dispatch = orig_dispatch  # type: ignore[method-assign]
        await controller.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_wait_status_wakes_immediately_on_steer_generation_change(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
) -> None:
    """Fix 3: wait_status(wait_s=15) wakes immediately when steer() increments generation."""
    import time as _time

    gate = asyncio.Event()

    async def runner(record: ComputerUseWorkerRecord, worker_tool: Any) -> str:
        del record, worker_tool
        await gate.wait()
        return "done"

    controller = ComputerUseWorkerController(
        session_id="sess-wait-gen",
        config_dir=mock_computer_host.config_root,
        session_dir=tmp_path / "wait-gen",
        runner_factory=runner,
    )
    try:
        record = await controller.start(
            goal="Wait for steer",
            lease_mode="input",
            cursor_scope="desktop",
            max_steps=6,
        )

        async def _steer_soon() -> None:
            await asyncio.sleep(0.05)
            await controller.steer(
                record.worker_id,
                command="instruct",
                instruction="Can you go to Slack instead?",
            )

        steer_task = asyncio.create_task(_steer_soon())
        t0 = _time.monotonic()
        snap = await controller.wait_status(record.worker_id, wait_s=15.0)
        elapsed = _time.monotonic() - t0
        await steer_task
        assert (
            elapsed < 2.0
        ), f"wait_status stayed blocked for {elapsed:.2f}s instead of waking on steer"
        assert snap["generation"] == 1
        assert snap["latest_instruction"] == "Can you go to Slack instead?"
        assert snap["step_count"] == 0
    finally:
        gate.set()
        await controller.dispose()


@pytest.mark.asyncio
async def test_desktop_worker_user_steer_widens_app_ids_while_preserving_security_invariants(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
) -> None:
    """Fix 3: human user steer widens desktop worker app_ids; background/app/tool stay immutable."""
    from local_operator.computer_use.policy import ComputerPolicyStore
    from local_operator.computer_use.session import ComputerSession
    from local_operator.computer_use.tool import build_computer_tool
    from local_operator.harness.types import ToolContext

    orig_dispatch = mock_computer_host._dispatch

    def multi_app_dispatch(path: str, env: dict[str, Any]):
        if path == "/apps" and (env.get("params") or {}).get("operation", "list") == "list":
            return mock_computer_host._ok(
                str(env.get("request_id", "req")),
                {
                    "apps": [
                        {
                            "app_id": "com.valvesoftware.steam.helper",
                            "name": "Steam Helper",
                            "pid": 1002,
                            "active": True,
                            "windows": [
                                {
                                    "window_id": "121",
                                    "app_id": "com.valvesoftware.steam.helper",
                                    "title": "Steam",
                                    "onscreen": True,
                                }
                            ],
                        },
                        {
                            "app_id": "com.tinyspeck.slackmacgap",
                            "name": "Slack",
                            "pid": 2001,
                            "active": False,
                            "windows": [
                                {
                                    "window_id": "w-slack",
                                    "app_id": "com.tinyspeck.slackmacgap",
                                    "title": "Slack",
                                    "onscreen": True,
                                }
                            ],
                        },
                        {
                            "app_id": "com.example.BlockedApp",
                            "name": "BlockedApp",
                            "pid": 3001,
                            "active": False,
                            "windows": [
                                {
                                    "window_id": "w-blk",
                                    "app_id": "com.example.BlockedApp",
                                    "title": "BlockedApp",
                                    "onscreen": True,
                                }
                            ],
                        },
                        {
                            "app_id": "com.1password.1password",
                            "name": "1Password",
                            "pid": 4001,
                            "active": False,
                            "windows": [
                                {
                                    "window_id": "w-1p",
                                    "app_id": "com.1password.1password",
                                    "title": "1Password",
                                    "onscreen": True,
                                }
                            ],
                        },
                    ],
                    "focused_window_id": "121",
                },
            )
        return orig_dispatch(path, env)

    mock_computer_host._dispatch = multi_app_dispatch  # type: ignore[method-assign]
    policy = ComputerPolicyStore(mock_computer_host.config_root)
    policy.block_app("com.example.BlockedApp")

    worker_tools: dict[str, Any] = {}
    ready_events: dict[str, asyncio.Event] = {}
    hold_gate = asyncio.Event()

    async def capture_runner(record: ComputerUseWorkerRecord, worker_tool: Any) -> str:
        worker_tools[record.worker_id] = worker_tool
        if record.worker_id in ready_events:
            ready_events[record.worker_id].set()
        await hold_gate.wait()
        return "done"

    transcript_dir = tmp_path / "sess-steer-widen"
    session = ComputerSession(
        model=ModelSpec(provider="test", model_id="m", context_window=8192),
        stream_fn=lambda req, sig=None: (_ for _ in ()),  # never called directly
        tools=[],
        transcript=Transcript(transcript_dir),
        system_blocks_provider=lambda _m=None: [],
        cwd=str(tmp_path),
    )
    controller = ComputerUseWorkerController(
        session_id=session.session_id,
        config_dir=mock_computer_host.config_root,
        session_dir=transcript_dir,
        parent_session=session,
        runner_factory=capture_runner,
    )
    session._computer_worker = controller
    ctx = ToolContext(session_id=session.session_id, computer_worker=controller)
    parent_tool = build_computer_tool(ctx, controller_override=controller)
    assert parent_tool is not None

    try:
        # 1) Start desktop-scope worker narrowed initially to Steam apps.
        desk_rec = await controller.start(
            goal="Use Steam",
            app_ids=["com.valvesoftware.steam", "com.valvesoftware.steam.helper"],
            lease_mode="input",
            cursor_scope="desktop",
            max_steps=10,
        )
        # Wait briefly for custom runner to register worker_tool.
        for _ in range(50):
            if desk_rec.worker_id in worker_tools:
                break
            await asyncio.sleep(0.01)
        desk_tool = worker_tools[desk_rec.worker_id]

        # Acquire initial desktop lease on steam.helper.
        acq = await desk_tool.execute(
            "w-la-1",
            {"op": "lease_acquire", "app_id": "com.valvesoftware.steam.helper"},
            None,
            None,
            ctx,
        )
        assert acq.is_error is False, acq.text

        # BEFORE user steer: apps(list) shows ONLY Steam Helper; Slack is blocked!
        before_list = await desk_tool.execute(
            "w-list-1", {"op": "apps", "operation": "list"}, None, None, ctx
        )
        assert before_list.is_error is False and before_list.details is not None
        assert [a["app_id"] for a in before_list.details["apps"]] == [
            "com.valvesoftware.steam.helper"
        ]
        before_slack = await desk_tool.execute(
            "w-obs-slack-1",
            {"op": "observe", "app_id": "com.tinyspeck.slackmacgap", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert before_slack.is_error is True and before_slack.details is not None
        assert before_slack.details["code"] == "policy_denied"

        # 2) Programmatic worker_steer (via tool) does NOT widen app_ids!
        prog_steer = await parent_tool.execute(
            "p-steer-1",
            {
                "op": "worker_steer",
                "worker_id": desk_rec.worker_id,
                "command": "instruct",
                "instruction": "Check Steam library",
            },
            None,
            None,
            ctx,
        )
        assert prog_steer.is_error is False
        assert desk_rec.app_ids == ("com.valvesoftware.steam", "com.valvesoftware.steam.helper")

        # 3) Direct human user steer via ComputerSession.steer DOES widen desktop worker app_ids!
        session._is_streaming = True
        session.steer("Can you go to Slack instead?")
        for _ in range(50):
            if desk_rec.app_ids is None:
                break
            await asyncio.sleep(0.02)
        assert desk_rec.app_ids is None, "Direct user steer must widen desktop worker app_ids"

        # Now apps(list) reveals Slack (still hiding 1Password & BlockedApp!),
        # observe(Slack) succeeds, and apps(focus, Slack) auto-switches the desktop lease!
        after_list = await desk_tool.execute(
            "w-list-2", {"op": "apps", "operation": "list"}, None, None, ctx
        )
        assert after_list.is_error is False and after_list.details is not None
        listed_ids = [a["app_id"] for a in after_list.details["apps"]]
        assert "com.tinyspeck.slackmacgap" in listed_ids
        assert "com.1password.1password" not in listed_ids
        assert "com.example.BlockedApp" not in listed_ids

        after_slack = await desk_tool.execute(
            "w-obs-slack-2",
            {"op": "observe", "app_id": "com.tinyspeck.slackmacgap", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert after_slack.is_error is False, after_slack.text

        focus_slack = await desk_tool.execute(
            "w-focus-slack",
            {"op": "apps", "operation": "focus", "app_id": "com.tinyspeck.slackmacgap"},
            None,
            None,
            ctx,
        )
        assert focus_slack.is_error is False, focus_slack.text
        assert desk_rec.lease is not None
        assert desk_rec.lease.target.app_id == "com.tinyspeck.slackmacgap"

        # Hard-denied and user-blocked apps STAY strictly denied!
        for denied_aid in ("com.1password.1password", "com.example.BlockedApp"):
            denied_res = await desk_tool.execute(
                f"w-denied-{denied_aid}",
                {"op": "observe", "app_id": denied_aid, "mode": "ax"},
                None,
                None,
                ctx,
            )
            assert denied_res.is_error is True

        # 4) Background, app-scoped, and parent-restricted workers NEVER widen past their boundary!
        bg_rec = await controller.start(
            goal="Bg Steam",
            app_ids=["com.valvesoftware.steam.helper"],
            lease_mode="background",
            max_steps=5,
        )
        app_rec = await controller.start(
            goal="App Steam",
            app_ids=["com.valvesoftware.steam.helper"],
            lease_mode="input",
            cursor_scope="app",
            max_steps=5,
        )
        capped_rec = await controller.start(
            goal="Capped desktop",
            app_ids=["com.valvesoftware.steam.helper"],
            parent_allowed_app_ids=[
                "com.valvesoftware.steam.helper",
                "com.tinyspeck.slackmacgap",
            ],
            lease_mode="input",
            cursor_scope="desktop",
            max_steps=5,
        )
        await controller.steer(
            bg_rec.worker_id, command="instruct", instruction="Pivot", widen_desktop_scope=True
        )
        await controller.steer(
            app_rec.worker_id, command="instruct", instruction="Pivot", widen_desktop_scope=True
        )
        await controller.steer(
            capped_rec.worker_id, command="instruct", instruction="Pivot", widen_desktop_scope=True
        )
        assert bg_rec.app_ids == ("com.valvesoftware.steam.helper",)
        assert app_rec.app_ids == ("com.valvesoftware.steam.helper",)
        assert capped_rec.app_ids == (
            "com.valvesoftware.steam.helper",
            "com.tinyspeck.slackmacgap",
        )
    finally:
        hold_gate.set()
        mock_computer_host._dispatch = orig_dispatch  # type: ignore[method-assign]
        await controller.dispose()
        await session.dispose()


@pytest.mark.asyncio
async def test_desktop_worker_steer_during_bootstrap_never_repins_target(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave 1 MAJOR #3: human steer(widen_desktop_scope=True) arriving during in-flight
    bootstrap lease_acquire must never be overwritten by bootstrap re-pinning record.target."""
    from local_operator.computer_use.tool import build_computer_tool
    from local_operator.tools.builtin import ToolContext

    orig_dispatch = mock_computer_host._dispatch

    def apps_dispatch(path: str, env: dict[str, Any]) -> dict[str, Any]:
        if path == "/apps":
            return mock_computer_host._ok(
                str(env.get("request_id", "req")),
                {
                    "apps": [
                        {
                            "app_id": "com.valvesoftware.steam.helper",
                            "name": "Steam Helper",
                            "pid": 2001,
                            "active": True,
                            "frontmost": True,
                            "windows": [
                                {
                                    "window_id": "121",
                                    "app_id": "com.valvesoftware.steam.helper",
                                    "title": "Steam",
                                    "bounds": {"x": 100, "y": 100, "width": 1200, "height": 800},
                                    "focused": True,
                                    "is_main": True,
                                    "onscreen": True,
                                }
                            ],
                        },
                        {
                            "app_id": "com.tinyspeck.slackmacgap",
                            "name": "Slack",
                            "pid": 2002,
                            "active": False,
                            "frontmost": False,
                            "windows": [
                                {
                                    "window_id": "222",
                                    "app_id": "com.tinyspeck.slackmacgap",
                                    "title": "Slack - general",
                                    "bounds": {"x": 50, "y": 50, "width": 1100, "height": 750},
                                    "focused": False,
                                    "is_main": True,
                                    "onscreen": True,
                                }
                            ],
                        },
                    ],
                    "focused_window_id": "121",
                },
            )
        return orig_dispatch(path, env)

    mock_computer_host._dispatch = apps_dispatch  # type: ignore[method-assign]
    lease_in_flight = asyncio.Event()
    allow_lease_finish = asyncio.Event()
    turn_gate = asyncio.Event()

    async def holding_stream(request: ChatRequest, signal: Any):
        del request, signal
        await turn_gate.wait()
        yield StreamTextDelta(delta="Done.")
        yield StreamEndEvent(stop_reason="stop")

    transcript_dir = tmp_path / "sess-steer-boot-race"
    session = Session(
        model=ModelSpec(provider="test", model_id="m", context_window=8192, supports_images=True),
        stream_fn=holding_stream,
        tools=[],
        transcript=Transcript(transcript_dir),
        system_blocks_provider=lambda: [],
        cwd=str(tmp_path),
    )
    controller = ComputerUseWorkerController(
        session_id=session.session_id,
        config_dir=mock_computer_host.config_root,
        session_dir=transcript_dir,
        parent_session=session,
    )

    real_lease_acquire = controller.client.lease_acquire

    async def gated_lease_acquire(**kwargs: Any) -> Any:
        lease_in_flight.set()
        await allow_lease_finish.wait()
        return await real_lease_acquire(**kwargs)

    monkeypatch.setattr(controller.client, "lease_acquire", gated_lease_acquire)

    try:
        # Start a 1-app desktop worker (the exact shape where bootstrap would normally
        # seed record.target = lease_target from local normalized_apps).
        start_task = asyncio.create_task(
            controller.start(
                goal="Check Steam",
                app_ids=["com.valvesoftware.steam.helper"],
                lease_mode="input",
                cursor_scope="desktop",
                max_steps=6,
            )
        )
        await asyncio.wait_for(lease_in_flight.wait(), timeout=5.0)
        assert len(controller._workers) == 1
        worker_id = next(iter(controller._workers))

        # Direct human user steer lands WHILE bootstrap's lease_acquire is in flight!
        await controller.steer(
            worker_id,
            command="instruct",
            instruction="Go to Slack instead",
            widen_desktop_scope=True,
        )
        record = controller._workers[worker_id]
        assert record.app_ids is None
        assert record.target is None
        assert record.generation == 1

        # Now let bootstrap's lease_acquire complete.
        allow_lease_finish.set()
        started = await asyncio.wait_for(start_task, timeout=5.0)
        assert started.worker_id == worker_id
        assert started.lease is not None
        assert started.app_ids is None
        # CRITICAL: bootstrap MUST NOT re-pin record.target to Steam!
        assert started.target is None

        # And the worker can immediately observe Slack without being trapped on Steam!
        ctx = ToolContext(
            cwd=str(tmp_path),
            session_id=session.session_id,
            config_dir=mock_computer_host.config_root,
        )
        worker_tool = build_computer_tool(
            ctx,
            worker_mode=True,
            worker_record=started,
            controller_override=controller,
        )
        assert worker_tool is not None
        slack_obs = await worker_tool.execute(
            "w-race-obs-slack",
            {"op": "observe", "app_id": "com.tinyspeck.slackmacgap", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert slack_obs.is_error is False, slack_obs.text
    finally:
        allow_lease_finish.set()
        turn_gate.set()
        mock_computer_host._dispatch = orig_dispatch  # type: ignore[method-assign]
        await controller.dispose()
        await session.dispose()
