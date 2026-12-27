"""Cross-surface convergence: Agents decisions settle chat gates/asks and vice versa.

Real ``Session`` + real ``ServingSessionHandle`` gates, real store and real
serving ``approval_answer`` RPC. Scripted in-process stream only; no network.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator import profile_proposals as P
from local_operator.harness.types import (
    CustomMessage,
    StreamEndEvent,
    StreamTextDelta,
    ToolContext,
)
from local_operator.session.input_classifiers import _profile_input_class
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript, _entry_to_message
from local_operator.tools.profile_proposal_tool import (
    build_profile_proposal_tool,
    execute_profile_proposal,
)
from tests.unit.session.test_account_profile_consent import MODEL
from tests.unit.session.test_account_profile_consent import stores as profile_stores
from tests.unit.test_profile_proposals import _agent, _prompt

stores = profile_stores
pytestmark = pytest.mark.asyncio

PEER = CustomMessage(custom_type="peer_message", attribution="user", details={"text": "edit"})


class _AckStream:
    """Every model turn answers with a short acknowledgement and stops."""

    def __init__(self, text: str = "Acknowledged.") -> None:
        self.text = text
        self.requests: list[Any] = []

    def __call__(self, request: Any, signal: Any):
        self.requests.append(request)

        async def gen():
            yield StreamTextDelta(delta=self.text)
            yield StreamEndEvent(stop_reason="stop")

        return gen()


def _taint(session: Session) -> None:
    session._run_owner_texts = []
    session._run_owner_text_bindings = []
    session._run_owner_consent = False
    session._run_untrusted_input = False
    session._note_run_input(PEER)


def _ctx(session: Session, stores: dict[str, Any]) -> ToolContext:
    return ToolContext(
        cwd=".",
        agent_registry=stores["agents"],
        team_registry=stores["teams"],
        session_id=session._session_id,
        decide_profile_proposal=session.decide_profile_proposal,
        decide_profile_proposals=session.decide_profile_proposals,
        reconcile_profile_proposals=session._reconcile_profile_proposals_for_host,
    )


def _file_untrusted(root: Path, name: str, text: str) -> dict[str, Any]:
    row, before = _agent(root, name=name, prompt=f"Before {name}.")
    rec = P.file(
        root,
        profile_kind="agent",
        operation="update",
        target_id=row.id,
        name=name,
        before=before,
        after={**before, "instructions": text},
        session_id="filer-session",
        trust="untrusted",
    )
    rec["_agent_id"] = row.id
    return rec


async def _wait_for(predicate, timeout: float = 8.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.03)
    assert predicate(), "condition not met before timeout"


async def _rig(stores: dict[str, Any], monkeypatch: pytest.MonkeyPatch):
    root = stores["agents"].config_dir
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("HOME", str(root))
    stream = _AckStream()
    session_dir = Path(root) / "sessions" / "reconcile-session"
    session_dir.mkdir(parents=True, exist_ok=True)
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(session_dir),
        system_blocks_provider=lambda: ["stable"],
        agent_registry=stores["agents"],
        team_registry=stores["teams"],
        owner_prompt_consent=True,
    )
    session._config_dir = Path(root)
    handle = ServingSessionHandle(
        session, asyncio.get_running_loop(), cwd=str(root), config_dir=root
    )
    return root, session, handle, stream


async def test_parked_chat_gate_settles_on_agents_accept_without_double_apply(stores, monkeypatch):
    root, session, handle, _stream = await _rig(stores, monkeypatch)
    try:
        rec = _file_untrusted(root, "recon-acc", "Applied by desktop.")
        _taint(session)
        task = asyncio.create_task(
            execute_profile_proposal(
                "t1", {"op": "apply", "id": rec["id"]}, None, None, _ctx(session, stores)
            )
        )
        await _wait_for(lambda: len(handle._pending_futures) == 1 and not task.done())
        reqs = handle._fold.pending_requests()
        assert len(reqs) == 1
        assert reqs[0].profile_proposal_ids == [rec["id"]]
        await _wait_for(lambda: handle._proposal_reconcile_task is not None, timeout=3)

        # Agents HTTP route decision in another thread/process writes store only.
        applied = await asyncio.to_thread(P.apply, root, rec["id"], actor="desktop")
        assert applied["proposal"]["state"] == "accepted"

        result = await asyncio.wait_for(task, timeout=10)
        assert not result.is_error, result.content
        text = "".join(b.text for b in result.content if hasattr(b, "text"))
        assert "(already approved)" in text and rec["id"] in text
        await _wait_for(lambda: not handle._pending_futures and handle._projection.pending is None)
        assert session._frontend_state_store is None or session._frontend_state_store.state.pending_gate is None
        rec_after = P.stored_record(root, rec["id"])
        assert rec_after["state"] == "accepted" and rec_after["decided_by"] == "desktop"
        assert _prompt(root, rec["_agent_id"]) == "Applied by desktop."
    finally:
        await handle.dispose()
    assert handle._proposal_reconcile_task is None


async def test_parked_chat_gate_settles_on_agents_reject_without_reject_overwrite(stores, monkeypatch):
    root, session, handle, _stream = await _rig(stores, monkeypatch)
    try:
        rec = _file_untrusted(root, "recon-rej", "Rejected in Agents.")
        _taint(session)
        task = asyncio.create_task(
            execute_profile_proposal(
                "t1", {"op": "apply", "id": rec["id"]}, None, None, _ctx(session, stores)
            )
        )
        await _wait_for(lambda: len(handle._pending_futures) == 1 and not task.done())
        rejected = await asyncio.to_thread(P.reject, root, rec["id"], actor="desktop", note="no")
        assert rejected["state"] == "rejected"

        result = await asyncio.wait_for(task, timeout=10)
        text = "".join(b.text for b in result.content if hasattr(b, "text"))
        assert rec["id"] in text and "rejected" in text.lower(), text
        assert "owner confirmation is required" not in text
        rec_after = P.stored_record(root, rec["id"])
        assert rec_after["state"] == "rejected" and rec_after["decided_by"] == "desktop"
        assert _prompt(root, rec["_agent_id"]) == f"Before recon-rej."
        await _wait_for(lambda: not handle._pending_futures and handle._projection.pending is None)
    finally:
        await handle.dispose()


async def test_explicit_chat_deny_rejects_store_and_notes_denied(stores, monkeypatch):
    root, session, handle, _stream = await _rig(stores, monkeypatch)
    try:
        rec = _file_untrusted(root, "recon-deny", "Explicitly denied.")
        _taint(session)
        task = asyncio.create_task(
            execute_profile_proposal(
                "t1", {"op": "apply", "id": rec["id"]}, None, None, _ctx(session, stores)
            )
        )
        await _wait_for(lambda: len(handle._pending_futures) == 1 and not task.done())
        request_id = next(iter(handle._pending_futures))
        reply = await handle.approval_answer(request_id, False, False)
        assert reply == "denied"
        result = await asyncio.wait_for(task, timeout=10)
        text = "".join(b.text for b in result.content if hasattr(b, "text"))
        assert not result.is_error, text
        assert "Denied proposal(s)" in text and "rejected and profiles unchanged." in text
        rec_after = P.stored_record(root, rec["id"])
        assert rec_after["state"] == "rejected"
        assert rec_after["note"] == "Denied in conversation"
        assert rec_after["decided_by"] == f"conversation:{session._session_id}"
        assert _prompt(root, rec["_agent_id"]) == "Before recon-deny."
    finally:
        await handle.dispose()


async def test_timeout_and_abort_leave_proposal_pending(stores, monkeypatch):
    root, session, handle, _stream = await _rig(stores, monkeypatch)
    try:
        # 1. Real gate timeout (wait_for TimeoutError path).
        rec1 = _file_untrusted(root, "recon-to", "Times out.")
        monkeypatch.setattr(handle, "_gate_timeout_s", lambda: 0.08)
        _taint(session)
        r1 = await asyncio.wait_for(
            execute_profile_proposal(
                "t-to", {"op": "apply", "id": rec1["id"]}, None, None, _ctx(session, stores)
            ),
            timeout=10,
        )
        assert r1.is_error and "Not applied" in "".join(b.text for b in r1.content if hasattr(b, "text"))
        assert P.stored_record(root, rec1["id"])["state"] == "pending"

        # 2. Stop / abort resolving pending futures False (not via approval_answer).
        monkeypatch.setattr(handle, "_gate_timeout_s", lambda: 60.0)
        rec2 = _file_untrusted(root, "recon-abort", "Aborted.")
        _taint(session)
        task = asyncio.create_task(
            execute_profile_proposal(
                "t-ab", {"op": "apply", "id": rec2["id"]}, None, None, _ctx(session, stores)
            )
        )
        await _wait_for(lambda: len(handle._pending_futures) == 1 and not task.done())
        handle._deny_pending_gates()
        r2 = await asyncio.wait_for(task, timeout=10)
        assert r2.is_error
        assert P.stored_record(root, rec2["id"])["state"] == "pending"
        assert not handle._explicit_gate_denials
    finally:
        await handle.dispose()


async def test_multi_ids_parks_one_bound_gate_and_applies_all(stores, monkeypatch):
    root, session, handle, _stream = await _rig(stores, monkeypatch)
    try:
        recs = [_file_untrusted(root, f"batch-g-{i}", f"Batch body {i}.") for i in range(4)]
        ids = [r["id"] for r in recs]
        _taint(session)
        task = asyncio.create_task(
            execute_profile_proposal(
                "t-batch", {"op": "apply", "ids": ids}, None, None, _ctx(session, stores)
            )
        )
        await _wait_for(lambda: len(handle._pending_futures) == 1 and not task.done())
        await asyncio.sleep(0.05)
        assert len(handle._pending_futures) == 1, "batch apply must park ONE card"
        (req,) = handle._fold.pending_requests()
        assert req.title == "account profile save"
        assert req.profile_proposal_ids == ids
        assert not req.detail.startswith("Apply proposal ")
        for pid in ids:
            assert pid in req.detail

        state = session._frontend_state_store.state if session._frontend_state_store else None
        if state is not None and state.pending_gates:
            assert state.pending_gates[0].profile_proposal_ids == ids

        request_id = req.request_id
        assert await handle.approval_answer(request_id, True, False) == "approved"
        result = await asyncio.wait_for(task, timeout=15)
        text = "".join(b.text for b in result.content if hasattr(b, "text"))
        assert not result.is_error, text
        for i, r in enumerate(recs):
            stored = P.stored_record(root, r["id"])
            assert stored["state"] == "accepted"
            assert stored["decided_by"] == f"conversation:{session._session_id}"
            assert _prompt(root, r["_agent_id"]) == f"Batch body {i}."
            assert r["id"] in text
    finally:
        await handle.dispose()


async def test_open_ask_closes_and_delivers_non_consent_host_notice_waking_idle_session(
    stores, monkeypatch
):
    root, session, handle, stream = await _rig(stores, monkeypatch)
    try:
        rec = _file_untrusted(root, "ask-sync", "From Agents.")
        queue = session.ask_queue()
        assert queue is not None
        q = {
            "id": "q1",
            "question": f"Apply proposal {rec['id']} to reviewer?",
            "header": "Proposal",
            "options": [
                {"label": "Yes", "description": f"apply {rec['id']}"},
                {"label": "No", "description": "skip"},
            ],
            "multi": False,
            "secret": False,
            "persist": False,
        }
        enq = queue.enqueue([q], 3600)
        assert enq.get("ok"), enq
        ask_id = enq["details"]["ask_id"]
        assert len(queue.open_records()) == 1

        # Approve in Agents (no chat answer to the ask).
        P.apply(root, rec["id"], actor="desktop")
        out = await handle.reconcile_profile_proposals()
        assert out["asks"] == 1, out
        assert queue.open_records() == []
        found = queue.find(ask_id)
        assert found is not None and found["status"] == "withdrawn"

        # Host message persisted durably, delivered to model, and woke an idle turn.
        await _wait_for(
            lambda: any(
                e.payload.get("custom_type") == "profile_proposal_result"
                for e in session._transcript.entries()
            )
        )
        await _wait_for(lambda: len(stream.requests) >= 1)
        await _wait_for(
            lambda: any(
                (m := _entry_to_message(e)) is not None
                and getattr(m, "role", None) == "assistant"
                and "Acknowledged." in (getattr(m, "text", "") or "")
                for e in session._transcript.entries()
            )
        )
        custom_msgs = [
            m
            for e in session._transcript.entries()
            for m in [_entry_to_message(e)]
            if isinstance(m, CustomMessage) and m.custom_type == "profile_proposal_result"
        ]
        assert len(custom_msgs) == 1, custom_msgs
        notice = custom_msgs[0]
        assert rec["id"] in notice.details["text"]
        assert "approved/applied" in notice.details["text"]
        assert "do not call profile_proposal again" in notice.details["text"]
        # Security invariants: non-owner, non-consent, non-tainting.
        assert _profile_input_class(notice) == "benign"
        session._run_owner_texts = []
        session._run_owner_text_bindings = []
        session._run_owner_consent = False
        session._run_untrusted_input = False
        session._note_run_input(notice)
        assert session._run_owner_consent is False
        assert session._run_owner_texts == []
        assert session._run_untrusted_input is False
        # No lingering poller once no proposal gates/asks remain open.
        await _wait_for(
            lambda: handle._proposal_reconcile_task is None
            or handle._proposal_reconcile_task.done(),
            timeout=5,
        )
    finally:
        await handle.dispose()
    assert handle._proposal_reconcile_task is None


async def test_tool_schema_shared_concurrency_and_param_rules(stores):
    rec_tool = build_profile_proposal_tool(
        ToolContext(cwd=".", agent_registry=stores["agents"])
    )
    assert rec_tool is not None
    assert rec_tool.concurrency == "shared"
    assert "ids" in rec_tool.parameters["properties"]
    assert rec_tool.parameters.get("additionalProperties") is False
    pid1 = "pp_" + "1" * 16
    pid2 = "pp_" + "2" * 16
    ok = await execute_profile_proposal("p1", {"op": "list", "ids": [pid1]}, None, None, None)
    assert ok.is_error  # params invalid (list takes ids) -> validation error result
    for bad in (
        {"op": "list", "id": pid1},
        {"op": "apply", "id": pid1, "ids": [pid2]},
        {"op": "apply"},
        {"op": "apply", "ids": [pid1], "consent": True},
        {"op": "apply", "ids": [pid1], "force": True},
        {"op": "apply", "ids": ["not-a-proposal-id"]},
        {"op": "apply", "ids": [f"pp_{i:016x}" for i in range(51)]},
    ):
        r = await execute_profile_proposal(
            "bad",
            bad,
            None,
            None,
            ToolContext(cwd=".", agent_registry=stores["agents"]),
        )
        assert r.is_error, bad
