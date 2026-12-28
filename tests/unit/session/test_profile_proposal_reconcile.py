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


def _rec(root: Path, pid: str) -> dict[str, Any]:
    rec = P.stored_record(root, pid)
    assert rec is not None, f"missing stored proposal {pid}"
    return rec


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
        assert (
            session._frontend_state_store is None
            or session._frontend_state_store.state.pending_gate is None
        )
        rec_after = _rec(root, rec["id"])
        assert rec_after["state"] == "accepted" and rec_after["decided_by"] == "desktop"
        assert _prompt(root, rec["_agent_id"]) == "Applied by desktop."
    finally:
        await handle.dispose()
    assert handle._proposal_reconcile_task is None


async def test_parked_chat_gate_settles_on_agents_reject_without_reject_overwrite(
    stores, monkeypatch
):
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
        rec_after = _rec(root, rec["id"])
        assert rec_after["state"] == "rejected" and rec_after["decided_by"] == "desktop"
        assert _prompt(root, rec["_agent_id"]) == "Before recon-rej."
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
        rec_after = _rec(root, rec["id"])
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
        assert r1.is_error and "Not applied" in "".join(
            b.text for b in r1.content if hasattr(b, "text")
        )
        assert _rec(root, rec1["id"])["state"] == "pending"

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
        assert _rec(root, rec2["id"])["state"] == "pending"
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
            stored = _rec(root, r["id"])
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

        # Cancel the enqueue-triggered poller before the explicit pass so this
        # pass is the sole observer of the open ask (same setup as the other
        # explicit-count tests below). Any pass re-armed by withdraw_ask's
        # state sink is serialized behind this pass by the handle's lock.
        handle._cancel_proposal_reconcile_task()
        await asyncio.sleep(0.05)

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
    rec_tool = build_profile_proposal_tool(ToolContext(cwd=".", agent_registry=stores["agents"]))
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


def _ask_question(qid: str, text: str, opt_hint: str) -> dict[str, Any]:
    return {
        "id": qid,
        "question": text,
        "header": "Review",
        "options": [
            {"label": "Yes", "description": f"{opt_hint} yes"},
            {"label": "No", "description": f"{opt_hint} no"},
        ],
        "multi": False,
        "secret": False,
        "persist": False,
    }


def _file_for_session(root: Path, name: str, body: str, session_id: str) -> dict[str, Any]:
    row, before = _agent(root, name=name, prompt=f"Before {name}.")
    rec = P.file(
        root,
        profile_kind="agent",
        operation="update",
        target_id=row.id,
        name=name,
        before=before,
        after={**before, "instructions": body},
        session_id=session_id,
        trust="untrusted",
    )
    rec["_agent_id"] = row.id
    return rec


def _custom_messages(session: Session, custom_type: str) -> list[CustomMessage]:
    out: list[CustomMessage] = []
    for entry in session._transcript.entries():
        msg = _entry_to_message(entry)
        if isinstance(msg, CustomMessage) and msg.custom_type == custom_type:
            out.append(msg)
    return out


async def _reopen_session(root: Path, sdir: Path, stores: dict[str, Any]) -> tuple[Session, Any]:
    transcript = Transcript(sdir)
    stream = _AckStream("Reopened ack.")
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=transcript,
        system_blocks_provider=lambda: ["stable"],
        agent_registry=stores["agents"],
        team_registry=stores["teams"],
        owner_prompt_consent=True,
    )
    session._config_dir = Path(root)
    return session, transcript


async def test_major2_reconcile_withdrawal_keeps_clean_trust_across_reopen(stores, monkeypatch):
    from local_operator.harness.message_types import ASK_WITHDRAWN_MESSAGE_TYPE
    from local_operator.session.input_classifiers import _profile_input_class

    root, session, handle, _stream = await _rig(stores, monkeypatch)
    sdir = Path(root) / "sessions" / "reconcile-session"
    rec = _file_untrusted(root, "m2-clean", "Clean body.")
    queue = session.ask_queue()
    assert queue is not None
    enq = queue.enqueue(
        [_ask_question("q1", f"Apply proposal {rec['id']}?", rec["id"])],
        3600,
    )
    assert enq.get("ok"), enq
    ask_id = enq["details"]["ask_id"]
    assert session._reconstruct_profile_trust() is False

    handle._cancel_proposal_reconcile_task()
    await asyncio.sleep(0.05)
    P.apply(root, rec["id"], actor="desktop")
    out = await handle.reconcile_profile_proposals()
    assert out["asks"] == 1, out
    assert queue.find(ask_id)["status"] == "withdrawn"

    await _wait_for(
        lambda: bool(_custom_messages(session, ASK_WITHDRAWN_MESSAGE_TYPE)),
        timeout=8.0,
    )
    withdraw_msgs = _custom_messages(session, ASK_WITHDRAWN_MESSAGE_TYPE)
    assert withdraw_msgs, "withdrawal receipt row must be persisted"
    assert all(_profile_input_class(m) == "benign" for m in withdraw_msgs)
    session._profile_episode_untrusted = None
    assert session._reconstruct_profile_trust() is False
    assert session._profile_episode_tainted() is False
    assert session.profile_lineage()[1] is False
    assert session._run_owner_consent is False

    await handle.dispose()
    await session.dispose()
    session._transcript.close()

    session2, t2 = await _reopen_session(root, sdir, stores)
    try:
        # Non-vacuous: the withdrawal row IS in the reopened transcript.
        assert _custom_messages(
            session2, ASK_WITHDRAWN_MESSAGE_TYPE
        ), "reopened transcript must contain ask_withdrawn row"
        assert session2._profile_episode_tainted() is False
        assert session2._reconstruct_profile_trust() is False
        assert session2.profile_lineage()[1] is False
        assert session2._run_owner_consent is False
        for m in _custom_messages(session2, ASK_WITHDRAWN_MESSAGE_TYPE):
            session2._note_run_input(m)
        assert session2._run_owner_consent is False
        assert session2._run_untrusted_input is False
        assert session2._profile_episode_tainted() is False
    finally:
        await session2.dispose()
        t2.close()


async def test_major2_reconcile_withdrawal_never_clears_prior_untrusted_taint(stores, monkeypatch):
    from local_operator.harness.message_types import ASK_WITHDRAWN_MESSAGE_TYPE
    from local_operator.session.input_classifiers import _profile_input_class

    root, session, handle, _stream = await _rig(stores, monkeypatch)
    sdir = Path(root) / "sessions" / "reconcile-session"
    # Prior untrusted external/peer content persisted in transcript and noted live.
    await session._transcript.append_message(PEER)
    _taint(session)
    assert session._reconstruct_profile_trust() is True

    rec = _file_untrusted(root, "m2-tainted", "Tainted body.")
    queue = session.ask_queue()
    assert queue is not None
    enq = queue.enqueue([_ask_question("q1", f"Apply proposal {rec['id']}?", rec["id"])], 3600)
    assert enq.get("ok"), enq
    handle._cancel_proposal_reconcile_task()
    await asyncio.sleep(0.05)
    P.reject(root, rec["id"], actor="desktop")
    out = await handle.reconcile_profile_proposals()
    assert out["asks"] == 1, out

    await _wait_for(
        lambda: bool(_custom_messages(session, ASK_WITHDRAWN_MESSAGE_TYPE)),
        timeout=8.0,
    )
    withdraw_msgs = _custom_messages(session, ASK_WITHDRAWN_MESSAGE_TYPE)
    assert withdraw_msgs and all(_profile_input_class(m) == "benign" for m in withdraw_msgs)
    session._profile_episode_untrusted = None
    assert session._reconstruct_profile_trust() is True
    assert session._profile_episode_tainted() is True
    assert session._run_owner_consent is False
    for m in withdraw_msgs:
        session._note_run_input(m)
    assert session._profile_episode_tainted() is True
    assert session._run_owner_consent is False

    await handle.dispose()
    await session.dispose()
    session._transcript.close()

    session2, t2 = await _reopen_session(root, sdir, stores)
    try:
        assert _custom_messages(session2, ASK_WITHDRAWN_MESSAGE_TYPE)
        assert session2._profile_episode_tainted() is True
        assert session2._reconstruct_profile_trust() is True
        assert session2._run_owner_consent is False
    finally:
        await session2.dispose()
        t2.close()


async def test_major3_mixed_proposal_and_dns_question_keeps_ask_open(stores, monkeypatch):
    root, session, handle, _stream = await _rig(stores, monkeypatch)
    try:
        rec = _file_untrusted(root, "m3-mixed", "Mixed body.")
        queue = session.ask_queue()
        assert queue is not None
        enq = queue.enqueue(
            [
                _ask_question("q1", f"Apply proposal {rec['id']}?", rec["id"]),
                _ask_question(
                    "q2",
                    "Should I delete the production DNS zone?",
                    "dns-zone",
                ),
            ],
            3600,
        )
        assert enq.get("ok"), enq
        ask_id = enq["details"]["ask_id"]

        handle._cancel_proposal_reconcile_task()
        await asyncio.sleep(0.05)
        P.apply(root, rec["id"], actor="desktop")
        out = await handle.reconcile_profile_proposals()
        assert out["asks"] == 0, out
        assert len(queue.open_records()) == 1
        assert queue.find(ask_id)["status"] == "open"
        await asyncio.sleep(0.15)
        assert _custom_messages(session, "profile_proposal_result") == []
    finally:
        await handle.dispose()
        await session.dispose()


async def test_major3_two_proposal_questions_close_only_when_all_decided(stores, monkeypatch):
    root, session, handle, _stream = await _rig(stores, monkeypatch)
    try:
        r1 = _file_untrusted(root, "m3-one", "One body.")
        r2 = _file_untrusted(root, "m3-two", "Two body.")
        queue = session.ask_queue()
        assert queue is not None
        enq = queue.enqueue(
            [
                _ask_question("q1", f"Apply proposal {r1['id']}?", r1["id"]),
                _ask_question("q2", f"Apply proposal {r2['id']}?", r2["id"]),
            ],
            3600,
        )
        assert enq.get("ok"), enq
        ask_id = enq["details"]["ask_id"]

        handle._cancel_proposal_reconcile_task()
        await asyncio.sleep(0.05)
        P.apply(root, r1["id"], actor="desktop")
        out1 = await handle.reconcile_profile_proposals()
        assert out1["asks"] == 0, out1
        assert queue.find(ask_id)["status"] == "open"

        handle._cancel_proposal_reconcile_task()
        await asyncio.sleep(0.05)
        P.reject(root, r2["id"], actor="desktop")
        out2 = await handle.reconcile_profile_proposals()
        assert out2["asks"] == 1, out2
        assert queue.open_records() == []
        assert queue.find(ask_id)["status"] == "withdrawn"
    finally:
        await handle.dispose()
        await session.dispose()


async def test_major4_idle_origin_no_gate_no_ask_one_notice_and_self_stops(stores, monkeypatch):
    from local_operator.session.input_classifiers import _profile_input_class

    root, session, handle, stream = await _rig(stores, monkeypatch)
    sid = session._session_id
    try:
        acc = [_file_for_session(root, f"m4-acc-{i}", f"Accept body {i}.", sid) for i in range(3)]
        rej = [_file_for_session(root, f"m4-rej-{i}", f"Reject body {i}.", sid) for i in range(2)]
        assert handle._bound_proposal_gates() == []
        queue = session.ask_queue()
        assert queue is not None and queue.open_records() == []

        handle._request_profile_reconcile_schedule(immediate=False)
        await _wait_for(lambda: handle._proposal_reconcile_task is not None)
        # One full poll interval with nothing decided: no premature notice/wake.
        await asyncio.sleep(1.35)
        assert _custom_messages(session, "profile_proposal_result") == []
        assert stream.requests == []

        P.mutate_many(
            root,
            [{"proposal_id": r["id"], "action": "accept"} for r in acc]
            + [{"proposal_id": r["id"], "action": "reject"} for r in rej],
            actor="desktop",
        )

        await _wait_for(lambda: len(stream.requests) >= 1, timeout=15)
        await _wait_for(
            lambda: bool(_custom_messages(session, "profile_proposal_result")),
            timeout=15,
        )
        # Self-terminates once every origin proposal is decided and noticed.
        await _wait_for(
            lambda: any(
                (m := _entry_to_message(e)) is not None
                and getattr(m, "role", None) == "assistant"
                and "Acknowledged." in (getattr(m, "text", "") or "")
                for e in session._transcript.entries()
            ),
            timeout=15,
        )
        await _wait_for(lambda: handle._proposal_reconcile_task is None, timeout=12)
        notices = _custom_messages(session, "profile_proposal_result")
        assert len(notices) == 1, notices
        notice = notices[0]
        text = str((notice.details or {}).get("text") or "")
        assert _profile_input_class(notice) == "benign"
        assert set(notice.details["proposal_ids"]) == {r["id"] for r in acc + rej}
        approved_part, rejected_part = text.split("rejected/denied:", 1)
        for r in acc:
            assert r["id"] in approved_part
        for r in rej:
            assert r["id"] in rejected_part and r["id"] not in approved_part
        assert session._run_owner_consent is False
        assert session._run_untrusted_input is False
        owner_joined = " ".join(session._run_owner_texts)
        for r in acc + rej:
            assert r["id"] not in owner_joined
    finally:
        await handle.dispose()
        await session.dispose()


async def test_major4_non_origin_not_woken_and_own_tool_actor_not_renotified(stores, monkeypatch):
    root, session, handle, stream = await _rig(stores, monkeypatch)
    try:
        other = _file_for_session(root, "m4-other", "Other body.", "some-other-session")
        P.mutate_many(
            root,
            [{"proposal_id": other["id"], "action": "accept"}],
            actor="desktop",
        )
        out = await handle.reconcile_profile_proposals()
        assert out == {"gates": 0, "asks": 0}, out
        assert _custom_messages(session, "profile_proposal_result") == []
        assert stream.requests == []

        # Own tool apply already produces a tool result -> no duplicate notice.
        own = _file_for_session(root, "m4-own", "Own body.", session._session_id)
        P.apply(
            root,
            own["id"],
            actor=f"conversation:{session._session_id}",
        )
        handle._gate_answered_proposal_ids.clear()
        out2 = await handle.reconcile_profile_proposals()
        assert out2 == {"gates": 0, "asks": 0}, out2
        assert _custom_messages(session, "profile_proposal_result") == []
    finally:
        await handle.dispose()
        await session.dispose()


async def test_major4_mixed_gate_and_origin_notice_has_no_duplicate_ack(stores, monkeypatch):
    root, session, handle, _stream = await _rig(stores, monkeypatch)
    sid = session._session_id
    try:
        p1 = _file_for_session(root, "m4-mix-1", "Mix body one.", sid)
        p2 = _file_for_session(root, "m4-mix-2", "Mix body two.", sid)
        ctx = ToolContext(
            cwd=".",
            agent_registry=stores["agents"],
            team_registry=stores["teams"],
            session_id=sid,
            decide_profile_proposal=session.decide_profile_proposal,
            decide_profile_proposals=session.decide_profile_proposals,
        )
        task = asyncio.create_task(
            execute_profile_proposal("m4-gate", {"op": "apply", "id": p1["id"]}, None, None, ctx)
        )
        await _wait_for(lambda: len(handle._pending_futures) == 1 and not task.done())
        (req,) = handle._fold.pending_requests()
        assert req.profile_proposal_ids == [p1["id"]]

        handle._cancel_proposal_reconcile_task()
        P.mutate_many(
            root,
            [
                {"proposal_id": p1["id"], "action": "accept"},
                {"proposal_id": p2["id"], "action": "accept"},
            ],
            actor="desktop",
        )
        out = await handle.reconcile_profile_proposals()
        assert out["gates"] == 1, out
        result = await asyncio.wait_for(task, timeout=15)
        rtext = "".join(b.text for b in result.content if hasattr(b, "text"))
        assert not result.is_error and p1["id"] in rtext, rtext

        await _wait_for(lambda: len(_custom_messages(session, "profile_proposal_result")) >= 1)
        notices = _custom_messages(session, "profile_proposal_result")
        assert len(notices) == 1, notices
        ntext = str(notices[0].details.get("text") or "")
        assert p2["id"] in ntext and p1["id"] not in ntext, ntext

        # Repeated reconcile never re-delivers an already-acked decision.
        handle._cancel_proposal_reconcile_task()
        await handle.reconcile_profile_proposals()
        await asyncio.sleep(0.15)
        assert len(_custom_messages(session, "profile_proposal_result")) == 1
        assert len(_custom_messages(session, "profile_proposal_result")) == 1
    finally:
        await handle.dispose()
        await session.dispose()


async def test_minor1_unknown_ids_skipped_for_apply_and_withdraw(stores, monkeypatch):
    root, session, handle, _stream = await _rig(stores, monkeypatch)
    try:
        p0 = _file_untrusted(root, "m1-zero", "Zero body.")
        p1 = _file_untrusted(root, "m1-one", "One body.")
        missing = "pp_" + "0" * 16
        assert missing not in {p0["id"], p1["id"]}
        ctx = ToolContext(
            cwd=".",
            agent_registry=stores["agents"],
            team_registry=stores["teams"],
            session_id=session._session_id,
            decide_profile_proposal=session.decide_profile_proposal,
            decide_profile_proposals=session.decide_profile_proposals,
        )

        task = asyncio.create_task(
            execute_profile_proposal(
                "m1-apply",
                {"op": "apply", "ids": [p0["id"], missing, p1["id"]]},
                None,
                None,
                ctx,
            )
        )
        await _wait_for(lambda: len(handle._pending_futures) == 1 and not task.done())
        (req,) = handle._fold.pending_requests()
        # ONE card for ONLY the existing ids [p0, p1].
        assert req.profile_proposal_ids == [p0["id"], p1["id"]]
        assert await handle.approval_answer(req.request_id, True, False) == "approved"
        result = await asyncio.wait_for(task, timeout=15)
        text = "".join(b.text for b in result.content if hasattr(b, "text"))
        assert not result.is_error, text
        assert p0["id"] in text and p1["id"] in text
        assert "Skipped unknown proposal id(s):" in text and missing in text
        assert _rec(root, p0["id"])["state"] == "accepted"
        assert _rec(root, p1["id"])["state"] == "accepted"
        assert P.stored_record(root, missing) is None

        # withdraw: p2 + missing + p3 -> both valid withdrawn, missing named.
        p2 = _file_untrusted(root, "m1-two", "Two body.")
        p3 = _file_untrusted(root, "m1-three", "Three body.")
        missing2 = "pp_" + "1" * 16
        wres = await execute_profile_proposal(
            "m1-withdraw",
            {"op": "withdraw", "ids": [p2["id"], missing2, p3["id"]]},
            None,
            None,
            ctx,
        )
        wtext = "".join(b.text for b in wres.content if hasattr(b, "text"))
        assert not wres.is_error, wtext
        assert f"Withdrew {p2['id']}" in wtext and f"Withdrew {p3['id']}" in wtext
        assert missing2 in wtext
        assert _rec(root, p2["id"])["state"] == "rejected"
        assert _rec(root, p3["id"])["state"] == "rejected"
        assert _prompt(root, p2["_agent_id"]) == "Before m1-two."
        assert P.stored_record(root, missing2) is None

        # All-missing -> clear not-found result naming missing ids, no card.
        miss_a, miss_b = "pp_" + "a" * 16, "pp_" + "b" * 16
        nres = await execute_profile_proposal(
            "m1-none",
            {"op": "apply", "ids": [miss_a, miss_b]},
            None,
            None,
            ctx,
        )
        ntext = "".join(b.text for b in nres.content if hasattr(b, "text"))
        assert nres.is_error and "Proposal not found" in ntext
        assert miss_a in ntext and miss_b in ntext
        assert handle._pending_futures == {}

        # Session ladder itself also filters missing ids rather than refusing all.
        p4 = _file_untrusted(root, "m1-four", "Four body.")
        token = await session.decide_profile_proposals([p4["id"], missing], "reject")
        assert token in {"granted", "autonomous"}, token
    finally:
        await handle.dispose()
        await session.dispose()


async def test_reconcile_hooks_noop_on_partial_init_handle_without_session(monkeypatch):
    """Unattached/partial-init handles (no ``_session``) never raise on ask hooks.

    Host ask hooks (``_ask_state_changed``) run on handles built before session
    attach in tests or lifecycle edges; reconcile must be a general no-op when
    there is no live session, a closed loop, or disposal in progress.
    """
    import asyncio
    from types import SimpleNamespace

    from local_operator.session.runtime.serving import ServingSessionHandle

    loop = asyncio.get_running_loop()
    handle = ServingSessionHandle.__new__(ServingSessionHandle)
    assert not hasattr(handle, "_session")
    handle._loop = loop  # real running loop: schedule must still no-op
    handle._on_projection = None
    monkeypatch.setattr(handle, "_sync_queued_ask_pending", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(handle, "_publish_pending_gate", lambda: None, raising=False)
    tasks_before = set(asyncio.all_tasks(loop))

    handle._request_profile_reconcile_schedule(immediate=False)
    handle._request_profile_reconcile_schedule(immediate=True)
    assert handle._proposal_reconcile_has_targets() is False
    assert handle._proposal_open_asks() == []
    assert handle._proposal_root() is None
    assert getattr(handle, "_proposal_reconcile_task", None) is None

    # The real host ask-sink hook path that failed in CI (test_parked_gates).
    handle._ask_state_changed([{"ask_id": "a1", "status": "open"}], 1)
    assert getattr(handle, "_proposal_reconcile_task", None) is None
    assert set(asyncio.all_tasks(loop)) == tasks_before, "no poller task may be scheduled"

    # Attached session but loop already closed -> still a safe no-op.
    handle2 = ServingSessionHandle.__new__(ServingSessionHandle)
    handle2._session = SimpleNamespace(_disposed=False, _config_dir=None)
    closed_loop = asyncio.new_event_loop()
    closed_loop.close()
    handle2._loop = closed_loop
    handle2._request_profile_reconcile_schedule(immediate=True)
    assert getattr(handle2, "_proposal_reconcile_task", None) is None


async def test_concurrent_reconcile_serialized_and_dispose_never_wakes(stores, monkeypatch, caplog):
    """Two concurrent passes serialize; disposal never wakes or logs a failure.

    Controlled barriers (no sleeps-only timing assertions): pass 2 is started
    while pass 1 holds the handle lock inside ``_origin_proposals_cached``
    offload and cannot enter until pass 1 finishes, so ``seen_keys`` dedupes to
    exactly one delivered notice. On unserialized code pass 2 enters the offload
    during pass 1's hold and both deliver -> this test fails deterministically.
    """
    import asyncio

    from local_operator.session import open_io

    root, session, handle, _stream = await _rig(stores, monkeypatch)
    sid = session._session_id
    real_offload = open_io.offload
    first_in_offload = asyncio.Event()
    release_first = asyncio.Event()
    offload_calls = 0
    deliver_calls = 0
    orig_deliver = session.deliver_profile_proposal_notice

    async def fake_offload(fn, *args, **kwargs):
        nonlocal offload_calls
        out = await real_offload(fn, *args, **kwargs)
        if getattr(fn, "__name__", "") == "_origin_proposals_cached":
            offload_calls += 1
            if offload_calls == 1:
                first_in_offload.set()
                # Bound the hold so unserialized code also terminates promptly.
                try:
                    await asyncio.wait_for(release_first.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    pass
        return out

    async def slow_deliver(text, *, proposal_ids):
        nonlocal deliver_calls
        deliver_calls += 1
        # Yield before real delivery so an unserialized sibling pass can reach
        # its own deliver() before the first marks ``_proposal_notice_seen``.
        await asyncio.sleep(0.05)
        return await orig_deliver(text, proposal_ids=proposal_ids)

    try:
        rec = _file_for_session(root, "conc-race", "Concurrent body.", sid)
        P.apply(root, rec["id"], actor="desktop")
        monkeypatch.setattr(open_io, "offload", fake_offload)
        monkeypatch.setattr(session, "deliver_profile_proposal_notice", slow_deliver)
        handle._cancel_proposal_reconcile_task()

        t1 = asyncio.create_task(handle.reconcile_profile_proposals())
        await asyncio.wait_for(first_in_offload.wait(), timeout=5.0)
        t2 = asyncio.create_task(handle.reconcile_profile_proposals())
        # While t1 holds the lock inside its offload hold, t2 must not enter.
        await asyncio.sleep(0.1)
        assert (
            offload_calls == 1
        ), f"second pass entered critical section concurrently: {offload_calls}"
        release_first.set()
        r1, r2 = await asyncio.wait_for(asyncio.gather(t1, t2), timeout=10.0)
        assert r1 == {"gates": 0, "asks": 0} and r2 == {"gates": 0, "asks": 0}
        assert deliver_calls == 1, f"expected exactly one notice delivery, got {deliver_calls}"

        await _wait_for(
            lambda: len(_custom_messages(session, "profile_proposal_result")) >= 1,
            timeout=8.0,
        )
        await asyncio.sleep(0.15)
        assert len(_custom_messages(session, "profile_proposal_result")) == 1
        assert session._run_owner_consent is False

        # Disposal race: session flips _disposed AFTER spawning the wake task but
        # BEFORE that task's first loop slice (the 360-line dispose window).
        monkeypatch.setattr(session, "deliver_profile_proposal_notice", orig_deliver)
        handle._cancel_proposal_reconcile_task()
        with caplog.at_level("WARNING", logger="local_operator.session.session"):
            delivered = await orig_deliver(
                "System update: the user reviewed proposals in Agents and "
                f"approved/applied: {rec['id']}; rejected/denied: none.",
                proposal_ids=[rec["id"]],
            )
            assert delivered is True
            session._disposed = True  # synchronous: before wake task ever runs
            try:
                await asyncio.sleep(0.05)
            finally:
                session._disposed = False
        assert "background session task failed" not in caplog.text, caplog.text
        assert "session is disposed" not in caplog.text, caplog.text

        # Already-disposed session is a clean no-op on both entry points.
        session._disposed = True
        try:
            assert (
                await session.deliver_profile_proposal_notice("x", proposal_ids=[rec["id"]])
                is False
            )
            assert await handle.reconcile_profile_proposals() == {"gates": 0, "asks": 0}
        finally:
            session._disposed = False
    finally:
        monkeypatch.setattr(open_io, "offload", real_offload)
        handle._cancel_proposal_reconcile_task()
        await handle.dispose()
