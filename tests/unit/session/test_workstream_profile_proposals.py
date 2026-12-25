"""A local UI turn in an exec workstream can draft edits, never authorize them."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import pytest

from local_operator import profile_proposals as P
from local_operator.harness.message_types import TEAM_BRIDGE_MESSAGE_TYPE
from local_operator.harness.types import (
    CustomMessage,
    DurableWriteIntent,
    StreamEndEvent,
    StreamEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    ToolContext,
)
from local_operator.profile_scope import durable_write_decision
from local_operator.resume import ORIGIN_AGENT_WORKSTREAM, mark_session_origin
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.tools.profile_proposal_tool import execute_profile_proposal
from local_operator.tools.registry import create_tools
from local_operator.tools.team_tool import execute_team
from tests.unit.session.test_account_profile_consent import MODEL, _text
from tests.unit.session.test_account_profile_consent import stores as profile_stores
from tests.unit.session.test_profile_autonomy import (
    ASK_YES,
    WAKE,
    _file,
    _revision,
    _stored,
)
from tests.unit.session.test_profile_proposal_consent import PEER, start
from tests.unit.session.test_session import ScriptedStream
from tests.unit.session.test_skill_proposals import BEFORE, _disk, _seed

stores = profile_stores
pytestmark = pytest.mark.asyncio


def _call(name, /, **arguments) -> list[StreamEvent]:
    return [
        StreamToolCallDelta(
            index=0, id=f"call-{name}", name=name, argument_delta=json.dumps(arguments)
        ),
        StreamEndEvent(stop_reason="toolUse"),
    ]


_DONE: list[StreamEvent] = [StreamTextDelta(delta="Done."), StreamEndEvent(stop_reason="stop")]


def _team(stores):
    return dict(
        op="update",
        scope="global",
        name="lopdev",
        base_revision=_revision(stores),
        edits=[dict(field="instructions", old="Ship.", new="Review first.")],
    )


def _session(stores, stream, monkeypatch, *, origin=ORIGIN_AGENT_WORKSTREAM, **kwargs):
    root = stores["account"].config_dir
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    directory = stores["session_dir"]
    directory.mkdir(exist_ok=True)
    if origin:
        mark_session_origin(directory, origin)
    ctx = ToolContext(
        agent_registry=stores["agents"], team_registry=stores["teams"], memory_config_dir=str(root)
    )
    names = ["team", "skill", "profile_proposal", "eval"]
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=create_tools(ctx, enabled=names),
        transcript=Transcript(directory),
        system_blocks_provider=lambda: ["stable"],
        agent_registry=stores["agents"],
        team_registry=stores["teams"],
        **kwargs,
    )
    session.set_conversation_name("Synthetic workstream")
    session.set_tool_inventory(names, unattended=True)
    return session


async def test_local_attachment_files_only_reviewable_drafts_direct_and_nested(stores, monkeypatch):
    root = stores["account"].config_dir
    skill = dict(
        op="edit",
        name="marketing",
        expected_fingerprint=_seed(stores),
        edits=[dict(path="SKILL.md", old_text="Plan.", new_text="Plan and measure.")],
    )
    stream = ScriptedStream(
        [_call("team", **_team(stores)), _call("eval", code=f"tool('skill', **{skill!r})"), _DONE]
    )
    session = _session(stores, stream, monkeypatch)
    session.enable_exec_profile_proposals()
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(root))
    events = []
    session.subscribe(events.append)
    try:
        await handle.prompt(
            "Update lopdev and marketing.",
            command_id="local",
            input_surface="desktop",
            wait_complete=True,
        )
        results = [
            e.result for e in events if e.type == "tool_execution_end" and e.tool_name != "eval"
        ]
        assert [r.tool_name for r in results] == ["team", "skill"]
        assert session.profile_lineage() == (False, False)
        assert not session.owner_turn_witness("Update lopdev and marketing.").ok
        for result in results:
            assert not result.is_error, _text(result)
            assert result.details["status"] == "proposed"
            assert "Agents →" in _text(result) and "op=apply" not in _text(result)
            assert f"profile_proposal op=withdraw id={result.details['proposal_id']}" in _text(
                result
            )
            record = P.get(root, result.details["proposal_id"])
            assert record is not None
            assert record["origin"]["trust"] == "untrusted"
            assert record["origin"]["lineage"]["clean"] is False
            assert await session.decide_profile_proposal(record["id"], "apply") == "refused"
        assert len(P.list_proposals(root)) == 2
        assert _stored(stores) == "Ship."
        assert _disk(stores) == BEFORE
    finally:
        await handle.dispose()


async def test_consumed_local_steer_opens_only_this_run_even_after_bridge(stores, monkeypatch):
    # The machine run's context already exists when the owner joins it. Neither
    # queueing nor the next headless prompt is a substitute for consumption.
    root = stores["account"].config_dir
    attempts = []
    contexts = []

    async def stream(request, signal) -> AsyncIterator[StreamEvent]:
        ctx = session._context.tool_context
        contexts.append(ctx)
        if len(contexts) == 1:
            session._steering_queue.put_nowait(
                CustomMessage(custom_type=TEAM_BRIDGE_MESSAGE_TYPE, attribution="user", details={})
            )
            session.steer("Please review the team brief.", input_surface="tui")
        attempts.append(await execute_team("update", _team(stores), None, None, ctx))
        for event in _DONE:
            yield event

    session = _session(stores, stream, monkeypatch)
    session.enable_exec_profile_proposals()
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(root))
    try:
        assert await handle.run_headless_prompt("machine opener", owner_typed=False)
        assert len(attempts) == 2
        assert contexts[0] is contexts[1]
        assert attempts[0].is_error and "no way to ask" in _text(attempts[0])
        assert (attempts[1].details or {})["status"] == "proposed"
        assert session.profile_lineage() == (False, True)
        assert await handle.run_headless_prompt("Update lopdev.")
        assert len(attempts) == 3
        assert attempts[-1].is_error and "no way to ask" in _text(attempts[-1])
        assert len(P.list_proposals(root)) == 1
        assert _stored(stores) == "Ship."
    finally:
        await handle.dispose()


async def test_resumed_open_task_needs_fresh_local_input(stores, monkeypatch):
    from local_operator.tools import builtin

    # Discard the process table on restart: only the transcript may restore work.
    monkeypatch.setattr(builtin, "TODO_STORE", {})
    first = _session(stores, ScriptedStream([_DONE]), monkeypatch)
    first.enable_exec_profile_proposals()
    try:
        await first.prompt("Review lopdev later.", input_surface="desktop")
        result = await builtin.execute_todo(
            "todo",
            {"op": "init", "items": ["Review lopdev"]},
            None,
            None,
            first._build_tool_context(),
        )
        assert not result.is_error
    finally:
        await first.dispose()
    builtin.TODO_STORE.clear()
    attempts = {}

    async def stream(request, signal) -> AsyncIterator[StreamEvent]:
        token = resumed._attention_run_token
        if token not in attempts:
            attempts[token] = await execute_team(
                "update", _team(stores), None, None, resumed._context.tool_context
            )
        for event in _DONE:
            yield event

    # No --workstream and no new origin stamp: this is an existing transcript.
    resumed = _session(stores, stream, monkeypatch, origin="")
    try:
        await resumed.async_init()
        resumed.enable_exec_profile_proposals()
        assert [item["text"] for item in builtin.open_todos(resumed.session_id)] == [
            "Review lopdev"
        ]
        assert any(
            getattr(row, "text", "") == "Review lopdev later." for row in resumed._context.messages
        )
        for trigger in (PEER, WAKE):
            async with resumed._turn_lock:
                await resumed._run_turn_pipeline([trigger])
            assert not P.list_proposals(stores["account"].config_dir)
        await resumed.prompt("Please review now.", input_surface="desktop")
        peer, timer, local = attempts.values()
        assert all(r.is_error and "no way to ask" in _text(r) for r in (peer, timer))
        assert (local.details or {})["status"] == "proposed"
        assert _stored(stores) == "Ship."
    finally:
        await resumed.dispose()


async def test_workstream_cannot_apply_but_can_withdraw(stores, monkeypatch):
    """A workstream still never applies (even its own trusted pre-file), but
    dismissing a pending draft never writes a profile, so it may withdraw its
    own draft, a foreign pre-file, or its review-only draft without consent."""
    root = stores["account"].config_dir
    stream = ScriptedStream([])
    session = _session(stores, stream, monkeypatch)
    session.enable_exec_profile_proposals()
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(root))
    events = []
    session.subscribe(events.append)
    try:
        # 1. Own pre-filed trusted proposal: apply stays refused via real stream.
        own_plan = _file(stores, session.session_id, {"description": "Updated own"}, trust="agent")
        stream.turns.extend([_call("profile_proposal", op="apply", id=own_plan["id"]), _DONE])
        await handle.prompt(
            f"apply {own_plan['id']}",
            command_id="ws-apply-own",
            input_surface="desktop",
            wait_complete=True,
        )
        assert await session.decide_profile_proposal(own_plan["id"], "apply") == "refused"
        apply_results = [
            e.result
            for e in events
            if e.type == "tool_execution_end" and e.tool_name == "profile_proposal"
        ]
        assert len(apply_results) == 1 and apply_results[0].is_error
        assert "Not applied: owner confirmation is required" in _text(apply_results[0])
        assert P.get(root, own_plan["id"])["state"] == "pending"
        assert _stored(stores) == "Ship."

        # Clear the "apply <id>" owner words from the apply-refusal turn above,
        # and taint the run: withdrawal must not depend on either.
        start(session, PEER)

        # 2. Workstream withdraws its own pre-file without owner words.
        own_withdraw = await execute_profile_proposal(
            "ws-own-w",
            {"op": "withdraw", "id": own_plan["id"]},
            None,
            None,
            session._build_tool_context(),
        )
        assert not own_withdraw.is_error, _text(own_withdraw)
        assert P.get(root, own_plan["id"])["state"] == "rejected"
        assert P.get(root, own_plan["id"])["decided_by"] == f"agent:{session.session_id}"
        assert _stored(stores) == "Ship."

        # 3. Trusted pre-file from ANOTHER session id: reject also works.
        foreign_plan = _file(stores, "other-session", {"description": "Foreign"}, trust="agent")
        assert await session.decide_profile_proposal(foreign_plan["id"], "apply") == "refused"
        assert await session.decide_profile_proposal(foreign_plan["id"], "reject") in {
            "granted",
            "autonomous",
        }
        foreign_reject = await execute_profile_proposal(
            "ws-foreign-r",
            {"op": "reject", "id": foreign_plan["id"]},
            None,
            None,
            session._build_tool_context(),
        )
        assert not foreign_reject.is_error, _text(foreign_reject)
        assert P.get(root, foreign_plan["id"])["state"] == "rejected"
        assert _stored(stores) == "Ship."

        start(session, PEER)

        # 4. review_only workstream draft filed in a real local UI turn.
        events.clear()
        stream.turns.extend([_call("team", **_team(stores)), _DONE])
        await handle.prompt(
            "Draft a team brief change.",
            command_id="ws-review-draft",
            input_surface="desktop",
            wait_complete=True,
        )
        team_results = [
            e.result for e in events if e.type == "tool_execution_end" and e.tool_name == "team"
        ]
        assert len(team_results) == 1 and not team_results[0].is_error
        draft_pid = team_results[0].details["proposal_id"]
        assert P.get(root, draft_pid)["state"] == "pending"
        assert await session.decide_profile_proposal(draft_pid, "apply") == "refused"
        assert await session.decide_profile_proposal(draft_pid, "withdraw") in {
            "granted",
            "autonomous",
        }
        draft_withdraw = await execute_profile_proposal(
            "ws-draft-w",
            {"op": "withdraw", "id": draft_pid},
            None,
            None,
            session._build_tool_context(),
        )
        assert not draft_withdraw.is_error, _text(draft_withdraw)
        assert P.get(root, draft_pid)["state"] == "rejected"
        assert P.list_proposals(root) == []
        assert _stored(stores) == "Ship."
    finally:
        await handle.dispose()


@pytest.mark.parametrize("input_kind", ["peer", "ask", "remote", "injected", "unknown"])
async def test_nonlocal_inputs_never_enable_proposals(stores, monkeypatch, input_kind):
    stream = ScriptedStream([_call("team", **_team(stores)), _DONE])
    session = _session(stores, stream, monkeypatch)
    session.enable_exec_profile_proposals()
    events = []
    session.subscribe(events.append)
    try:
        if input_kind in {"peer", "ask"}:
            async with session._turn_lock:
                await session._run_turn_pipeline([PEER if input_kind == "peer" else ASK_YES])
        else:
            await session.prompt(
                "Update lopdev.",
                owner_typed=input_kind != "remote",
                harness_injected=input_kind == "injected",
                input_surface="unknown" if input_kind == "unknown" else "desktop",
            )
        results = [e.result for e in events if e.type == "tool_execution_end"]
        assert len(results) == 1 and "no way to ask" in _text(results[0])
        assert not P.list_proposals(stores["account"].config_dir)
        assert _stored(stores) == "Ship."
    finally:
        await session.dispose()


@pytest.mark.parametrize("host", ["sdk", "child", "plain", "agent-shell", "custom"])
async def test_other_hosts_never_gain_the_draft_callback(stores, monkeypatch, host):
    async def deny(intent):
        return None

    session = _session(
        stores,
        ScriptedStream([]),
        monkeypatch,
        origin={"plain": "", "agent-shell": "agent-shell"}.get(host, ORIGIN_AGENT_WORKSTREAM),
        parent_session_id="parent" if host == "child" else "",
        authorize_durable_write=deny if host == "custom" else None,
    )
    try:
        if host != "sdk":
            session.enable_exec_profile_proposals()
        ctx = session._build_tool_context()
        assert ctx.propose_profile_write is None
        intent = DurableWriteIntent(kind="team", name="lopdev", operation="update")
        _, reason = await durable_write_decision(ctx, intent)
        assert reason == ("declined" if host == "custom" else "no_seam")
    finally:
        await session.dispose()
