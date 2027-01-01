"""`Session.receive_peer_message` — the receive half of `lop send`.

These guard the correctness traps the design's §2.4/§7 call out and the review
will check: record-only persists exactly one transcript row without running a
turn, wake drives a turn without a double append, the peer message reaches the
model through the allow-list, and a busy steer routes through the steer queue.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from local_operator.harness.message_types import PEER_MESSAGE_MESSAGE_TYPE
from local_operator.harness.types import (
    CustomMessage,
    Message,
    StreamEndEvent,
    StreamTextDelta,
)
from local_operator.session.transcript import Transcript
from tests.unit.session.test_session import ScriptedStream, make_session, wait_for


def _peer_rows(session) -> list[Any]:
    return [
        e
        for e in session._transcript.entries()
        if e.type == "message"
        and e.payload.get("kind") == "custom"
        and e.payload.get("custom_type") == PEER_MESSAGE_MESSAGE_TYPE
    ]


@pytest.mark.asyncio
async def test_record_only_persists_once_and_stays_idle(tmp_path):
    """Mailbox, no wake, idle: one durable row appears, no turn runs, and the
    message is queued in live context for the next turn."""
    stream = ScriptedStream([[StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)

    detail = await session.receive_peer_message(
        "mailbox note",
        mode="mailbox",
        wake=False,
        sender={"pid": 42, "conversation_name": "peer"},
    )

    assert "mailbox" in detail
    # No turn ran: the model was never called.
    assert stream.requests == []
    # Exactly ONE transcript row for the delivery (the double-append trap).
    rows = _peer_rows(session)
    assert len(rows) == 1
    # And it is in live context so the NEXT turn will read it.
    assert any(
        getattr(m, "custom_type", None) == PEER_MESSAGE_MESSAGE_TYPE
        for m in session._context.messages
    )
    await session.dispose()


@pytest.mark.asyncio
async def test_wake_drives_a_turn_without_double_append(tmp_path):
    """Mailbox + wake while idle: a turn runs and the row is persisted exactly
    once (the pipeline appends it; the method must not append separately)."""
    stream = ScriptedStream([[StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)

    detail = await session.receive_peer_message(
        "wake and act", mode="mailbox", wake=True, sender={"pid": 7}
    )
    await wait_for(lambda: bool(stream.requests))  # the spawned turn ran

    assert "woke" in detail
    # The wrapped envelope reached the model as a user turn.
    delivered = stream.requests[0].messages
    assert any("wake and act" in m.text for m in delivered)
    # Persisted exactly once — no double write.
    assert len(_peer_rows(session)) == 1
    await session.dispose()


@pytest.mark.asyncio
async def test_peer_message_reaches_the_model_via_allow_list(tmp_path):
    """The persisted peer row must render into build_llm_history as a user
    message, guarding the session.py allow-list edit. Without the allow-list
    entry the human sees the row but the model never does."""
    from local_operator.session.session import _default_convert_to_llm

    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    await session.receive_peer_message("visible to model?", mode="mailbox", wake=False)

    # build_llm_history() replays raw messages; the allow-list lives in the
    # transcript→LLM converter, which is what a turn actually feeds the model.
    replayed = Transcript(session._transcript.directory).build_llm_history()
    converted = _default_convert_to_llm(replayed)
    user_texts = [m.text for m in converted if isinstance(m, Message) and m.role == "user"]
    assert any("visible to model?" in t for t in user_texts)
    await session.dispose()


@pytest.mark.asyncio
async def test_record_only_while_busy_parks_to_the_turn_boundary(tmp_path):
    """C1 regression: record-only delivery against a BUSY session (mid tool
    batch) must NOT splice the user-attributed peer message between the open
    assistant tool_calls and their tool_results. A bare
    ``_context.messages.append`` produced the illegal
    ``assistant(tool_use) -> user -> tool_result`` order every provider rejects
    (and tripped ``_pair_spliced_tool_results``, same class as PR #302). The
    fix routes the live append through ``_append_or_park_journal``, which parks
    it to the next turn-safe boundary while writing the transcript now.
    """
    import asyncio

    from local_operator.harness.types import (
        AgentTool,
        StreamToolCallDelta,
        TextContent,
        ToolResult,
    )

    tool_started = asyncio.Event()
    release_tool = asyncio.Event()

    async def blocking_execute(tool_call_id, args, signal, on_update, context):
        tool_started.set()
        await release_tool.wait()
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="block", content=[TextContent(text="done")]
        )

    tool = AgentTool(
        name="block",
        parameters={"type": "object", "properties": {}},
        execute=blocking_execute,
    )
    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(index=0, id="c1", name="block", argument_delta="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
            # Third script feeds the NEXT turn that must read the parked peer
            # message as model input.
            [StreamTextDelta(delta="next"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream, tools=[tool])

    prompt_task = asyncio.ensure_future(session.prompt("long task"))
    await wait_for(lambda: tool_started.is_set())  # tool batch is OPEN: busy, splicing window

    detail = await session.receive_peer_message(
        "busy note", mode="mailbox", wake=False, sender={"pid": 42, "conversation_name": "peer"}
    )
    assert "mailbox" in detail

    # While the tool batch is open, the peer message must NOT be spliced into
    # the live list: it is parked for the turn boundary.
    assert any(
        getattr(m, "custom_type", None) == PEER_MESSAGE_MESSAGE_TYPE
        for m in session._pending_context_journal
    )
    assert not any(
        getattr(m, "custom_type", None) == PEER_MESSAGE_MESSAGE_TYPE
        for m in session._context.messages
    )
    # But the transcript row is written NOW (durably), exactly once.
    assert len(_peer_rows(session)) == 1
    assert _peer_rows(session)[0].payload["details"]["peer_delivery"] == "mailbox"

    release_tool.set()
    await prompt_task

    # After the turn boundary the parked message drained into live context, in a
    # legal position (after the tool batch closed — never between tool_use and
    # tool_result).
    assert any(
        getattr(m, "custom_type", None) == PEER_MESSAGE_MESSAGE_TYPE
        for m in session._context.messages
    )
    # Still exactly ONE durable row (the parked append did not re-write).
    assert len(_peer_rows(session)) == 1

    # The NEXT turn reads the parked peer message as model input: prompt() holds
    # the turn lock, so the parked journal drains at its boundary and the next
    # request's context includes "busy note".
    next_prompt = asyncio.ensure_future(session.prompt("what now"))
    await wait_for(lambda: len(stream.requests) >= 3)
    next_turn_msgs = stream.requests[2].messages
    assert any("busy note" in (m.text or "") for m in next_turn_msgs)
    await next_prompt
    await session.dispose()


@pytest.mark.asyncio
async def test_steer_while_busy_routes_through_the_steer_queue(tmp_path):
    """Steer mode against a busy session injects mid-turn through steer(),
    which persists its own row — the method must not also append."""
    import asyncio

    from local_operator.harness.types import (
        AgentTool,
        StreamToolCallDelta,
        TextContent,
        ToolResult,
    )

    tool_started = asyncio.Event()
    release_tool = asyncio.Event()

    async def blocking_execute(tool_call_id, args, signal, on_update, context):
        tool_started.set()
        await release_tool.wait()
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="block", content=[TextContent(text="done")]
        )

    tool = AgentTool(
        name="block",
        parameters={"type": "object", "properties": {}},
        execute=blocking_execute,
    )
    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(index=0, id="c1", name="block", argument_delta="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream, tools=[tool])
    events: list[Any] = []
    session.subscribe(events.append)

    prompt_task = asyncio.ensure_future(session.prompt("long task"))
    await wait_for(lambda: tool_started.is_set())

    detail = await session.receive_peer_message("redirect now", mode="steer", sender={"pid": 3})
    assert "steer" in detail
    # It went onto the steering queue, not a direct transcript append — and
    # the queued item is the peer row ITSELF, not a plain user Message minted
    # from its body. A plain Message is what produced the double paint: the
    # drain announced it as a user MessageStartEvent under the PeerMessageBlock
    # the receipt had already painted, and persisted a bare user row that lost
    # the sender and the provenance envelope.
    queued = session.queued_steering()
    assert len(queued) == 1
    assert isinstance(queued[0], CustomMessage)
    assert queued[0].custom_type == PEER_MESSAGE_MESSAGE_TYPE
    assert queued[0].details["body"] == "redirect now"
    # Nothing persisted yet: the drain owns the write.
    assert _peer_rows(session) == []
    # An explicit `now=True` send is a real steer, not a courtesy wake, so it
    # must count as urgent (it may interrupt a running tool like a typed one).
    assert session._has_urgent_steering()

    release_tool.set()
    await prompt_task

    # Persisted exactly once, as the peer CustomMessage with its provenance —
    # not as a plain user row.
    rows = _peer_rows(session)
    assert len(rows) == 1
    assert rows[0].payload["details"]["body"] == "redirect now"
    assert rows[0].payload["details"]["peer_delivery"] == "steer"
    assert rows[0].payload["details"]["sender"]["pid"] == 3
    plain_user_rows = [
        e
        for e in session._transcript.entries()
        if e.type == "message"
        and e.payload.get("kind") != "custom"
        and e.payload.get("role") == "user"
        and "redirect now" in str(e.payload.get("content"))
    ]
    assert plain_user_rows == []

    # The model saw the ENVELOPE (sender provenance), not the bare body.
    follow_up = [m.text for m in stream.requests[1].messages]
    assert any("<peer-session-message" in t and "redirect now" in t for t in follow_up)

    # The front end got exactly one receipt for it — the peer delivery — and
    # NO user-role MessageStartEvent (that is the second, spurious UserBlock).
    receipts = [e for e in events if getattr(e, "type", None) == "peer_message_delivered"]
    assert len(receipts) == 1
    assert receipts[0].message_id == queued[0].id
    # ...and the receipt carries the ROW's own details (round 13). The human
    # card for a bridge carriage is a view of the provenance the row holds
    # (``details["bridge"]``) and the replay fold reads this same dict, so a
    # receipt that carried only the body left the live paint reading a field
    # the TUI message did not have: an exception inside the handler and NO card
    # at all for a bridge delivery that arrived live.
    assert receipts[0].details["body"] == "redirect now"
    assert receipts[0].details["sender"]["pid"] == 3
    user_starts = [
        e
        for e in events
        if getattr(e, "type", None) == "message_start"
        and getattr(e.message, "role", None) == "user"
        and "redirect now" in getattr(e.message, "text", "")
    ]
    assert user_starts == []
    # The steer drain still reported that it delivered the message.
    assert any(getattr(e, "type", None) == "steering_delivered" for e in events)
    await session.dispose()


@pytest.mark.asyncio
async def test_every_delivery_path_marks_a_peer_arrival(tmp_path):
    """The wake half of the mailbox fix.

    `wait` parks on this signal, so a delivery path that forgets to mark it is
    a message the waiting session does not see until its budget expires. The
    count is monotonic and the event is never cleared by the producer —
    re-arming is the consumer's job (see PeerArrivalProtocol).
    """
    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream)
    peer = session._peer_arrival

    assert peer.count() == 0
    assert not peer.event().is_set()

    # Record-only (idle, no wake): the path a blocking `wait` has to observe.
    await session.receive_peer_message("mailbox note", mode="mailbox", wake=False)
    assert peer.count() == 1
    assert peer.event().is_set(), "a parked wait must be woken"

    # Wake-an-idle-session path.
    await session.receive_peer_message("wake note", mode="mailbox", wake=True)
    assert peer.count() == 2
    await session.dispose()


@pytest.mark.asyncio
async def test_a_busy_turn_wake_and_a_hub_aside_mark_an_arrival(tmp_path):
    """The two producers review round 1 of the sized-waits change found
    silent (R1-1): a scheduled wake landing mid-turn is COURTESY steering
    (never urgent, so `_peek_interrupt` never cancels the tool) and a child's
    `hub` note is an aside thunk. Neither touched the arrival signal, so a
    parked `wait` slept through both for its whole budget — up to an hour.
    Each must mark, under its own kind, so the woken tool can say why.
    """
    from local_operator.harness.message_types import HUB_MESSAGE_TYPE
    from local_operator.harness.wake import (
        WAKE_PROMPT_MESSAGE_TYPE,
        DueWake,
        WakeSchedule,
    )

    stream = ScriptedStream([[StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    peer = session._peer_arrival

    # Busy-turn wake: the courtesy contract is untouched (not urgent), but the
    # parked wait IS woken.
    session._is_streaming = True
    try:
        schedule = WakeSchedule(id="w1", message="remind me", next_due_at=0, created_at=0)
        await session._deliver_wake(
            DueWake(schedule=schedule, occurrence=1, planned_total=1, final=True)
        )
    finally:
        session._is_streaming = False
    assert not session._has_urgent_steering(), "a wake must stay courtesy steering"
    assert peer.count() == 1
    assert peer.arrivals() == {WAKE_PROMPT_MESSAGE_TYPE: 1}
    assert peer.event().is_set(), "a parked wait must be woken by a scheduled wake"

    # Child -> parent note: `comms.reply_to_parent` lands via queue_aside.
    comms = session.subagent_comms
    comms.reply_to_parent("job-x", "I am blocked: no staging credentials")
    assert peer.count() == 2
    assert peer.arrivals() == {WAKE_PROMPT_MESSAGE_TYPE: 1, HUB_MESSAGE_TYPE: 1}

    # And the peer path still reports under its own kind, so the tally sums.
    await session.receive_peer_message("mailbox note", mode="mailbox", wake=False)
    assert peer.count() == 3
    assert peer.arrivals()[PEER_MESSAGE_MESSAGE_TYPE] == 1
    await session.dispose()


@pytest.mark.asyncio
async def test_a_scheduled_wake_cuts_an_hour_long_wait_inside_a_turn(tmp_path):
    """End to end through the real loop: the model parks in `wait` for the
    full hour on a job that will not settle, the user's reminder fires, and
    the wait returns at once naming the wake — with the wake text reaching
    the very next model call and the job left running. This is the
    "remind me at 15:00 while inside a 45-minute review wait" case; before
    the fix it was read at 15:45.
    """
    import time as _time

    from local_operator.harness.types import StreamEvent, StreamToolCallDelta
    from local_operator.harness.wake import DueWake, WakeSchedule

    gate = asyncio.Event()

    async def never_settles(job_id, signal, report_progress):
        await gate.wait()
        return "late"

    # The job id must exist before the script that names it, so the script is
    # filled in after registration; the turn list type is the stream's own.
    turns: list[list[StreamEvent]] = []
    stream = ScriptedStream(turns)
    session = make_session(tmp_path, stream)
    job_id = session.jobs.register("task", "reviewer", never_settles)
    turns.append(
        [
            # A person opened this turn, so a reply is owed before a blocking
            # wait (session/owed_reply.py); the status below is that reply.
            StreamTextDelta(
                delta=(
                    "The review is running in a child job and has not reported yet. "
                    "I am parking on it now and will relay its verdict the moment it "
                    "lands; nothing else is in flight, nothing has changed on disk, "
                    "and there is nothing you need to do in the meantime."
                )
            ),
            StreamToolCallDelta(
                index=0,
                id="c1",
                name="wait",
                argument_delta=json.dumps({"job_id": job_id, "wait_ms": 3_600_000}),
            ),
            StreamEndEvent(stop_reason="toolUse"),
        ]
    )
    turns.append([StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")])

    prompt_task = asyncio.ensure_future(session.prompt("await the review"))
    await wait_for(lambda: len(stream.requests) == 1)
    await asyncio.sleep(0.1)  # the tool is parked by now

    schedule = WakeSchedule(id="w1", message="stand-up in 5", next_due_at=0, created_at=0)
    started = _time.perf_counter()
    await session._deliver_wake(
        DueWake(schedule=schedule, occurrence=1, planned_total=1, final=True)
    )
    await asyncio.wait_for(prompt_task, timeout=5.0)
    elapsed = _time.perf_counter() - started

    assert elapsed < 3.0, f"the wake took {elapsed:.2f}s to cut the wait"
    follow_up = stream.requests[1].messages
    tool_texts = [m.text for m in follow_up if isinstance(m, Message) and m.role == "tool"]
    assert any("still running" in t and "scheduled wake fired" in t for t in tool_texts), tool_texts
    assert any(
        "(alarm) Scheduled wake w1" in m.text and "stand-up in 5" in m.text for m in follow_up
    )
    row = session.jobs.get(job_id)
    assert row is not None and row.status == "running", "the wake must not cancel the job"
    gate.set()
    await session.dispose()


@pytest.mark.asyncio
async def test_the_mailbox_wake_appends_nothing_extra_to_context(tmp_path):
    """The splice-hazard guard.

    Waking a `wait` must set an event and NOTHING else. The message reaches
    context through the unchanged park -> flush path at the loop's post-batch
    boundary; a context append here would be the C1-class splice bug the
    record-only branch documents at length.
    """
    stream = ScriptedStream([[StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)

    before = len(session._context.messages)
    await session.receive_peer_message("mailbox note", mode="mailbox", wake=False)

    rows = _peer_rows(session)
    assert len(rows) == 1, "exactly one durable row, as before the wake was added"
    # Idle appends straight through: exactly ONE message, not a doubled splice.
    assert len(session._context.messages) == before + 1
    assert session._peer_arrival.count() == 1
    await session.dispose()


@pytest.mark.asyncio
async def test_a_pid_only_sender_is_named_from_the_local_registry(tmp_path, monkeypatch):
    """The receive side resolves the sender against the registry rather than
    trusting its self-report.

    A `lop send` whose ancestry lookup found no session record arrives as
    `{"pid": N}`, which painted `peer message from (pid 1)` — no name, no model,
    nothing to follow in a busy transcript. The registry is same-account and
    local, so it is the authoritative answer to "who is pid N", and the
    enrichment has to land where BOTH the card and the model-visible provenance
    envelope read it.
    """
    from local_operator.mobile import peer_send as peer_send_mod
    from local_operator.session.runtime import registry

    class _Rec:
        pid = 4321
        session_id = "peer-session-id"
        conversation_name = "release cutter"
        model_label = "anthropic/claude-opus-5"
        cwd = "/tmp/release"

    monkeypatch.setattr(peer_send_mod.registry, "scan", lambda root=None: [(_Rec(), "live")])
    assert registry is not None  # the module the enrichment reads

    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    await session.receive_peer_message(
        "the gates are green",
        mode="mailbox",
        wake=False,
        sender={"pid": 4321},
    )

    rows = _peer_rows(session)
    assert len(rows) == 1
    details = rows[0].payload["details"]

    # The indicator (TUI/phone) reads details["sender"].
    sender = details["sender"]
    assert sender["conversation_name"] == "release cutter"
    assert sender["model_label"] == "anthropic/claude-opus-5"
    assert sender["session_id"] == "peer-session-id"

    # The MODEL reads details["text"] — the provenance envelope — so the
    # enrichment must reach it too, not just the card.
    assert "release cutter" in details["text"]
    assert "anthropic/claude-opus-5" in details["text"]
    await session.dispose()


@pytest.mark.asyncio
async def test_a_sender_with_no_record_still_delivers(tmp_path, monkeypatch):
    """Enrichment is a nicety: an unknown pid must not break delivery."""
    from local_operator.mobile import peer_send as peer_send_mod

    monkeypatch.setattr(peer_send_mod.registry, "scan", lambda root=None: [])
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    detail = await session.receive_peer_message(
        "still lands", mode="mailbox", wake=False, sender={"pid": 999999}
    )
    assert "mailbox" in detail
    rows = _peer_rows(session)
    assert rows[0].payload["details"]["sender"] == {"pid": 999999}
    await session.dispose()


@pytest.mark.asyncio
async def test_a_spooled_peer_message_does_not_start_the_session(tmp_path):
    """A mailbox message landing on an unstarted session must NOT flip the
    record's ``started`` bit: the flag marks a REAL turn, not a spooled note."""
    stream = ScriptedStream([[StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    marks: list[bool] = []
    session._publish_session_started = lambda: marks.append(True)

    await session.receive_peer_message("quiet note", mode="mailbox", wake=False, sender={"pid": 42})

    assert marks == [], "a spooled mailbox message ran no turn, so it must not start the session"
    await session.dispose()


@pytest.mark.asyncio
async def test_the_first_real_turn_flips_started_once(tmp_path):
    """A user prompt (and a wake-driven turn) each run a real turn; the hook
    fires at the pipeline's choke point and the registrant de-duplicates, so the
    first turn publishes exactly once and later turns republish nothing."""
    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream)
    marks: list[bool] = []
    session._publish_session_started = lambda: marks.append(True)

    await session.prompt("first")
    await session.prompt("second")

    # The hook runs at the top of EVERY turn; the one-way dedupe lives in the
    # registrant's set_record_started, so the session emits a mark per turn and
    # the publish layer (not the session) is what collapses them to one write.
    assert len(marks) == 2
    await session.dispose()


@pytest.mark.asyncio
async def test_a_wake_peer_message_that_opens_the_first_turn_starts_the_session(tmp_path):
    """A wake/steer delivery that itself runs the session's first turn DOES set
    the flag: the session is now genuinely working."""
    stream = ScriptedStream([[StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    marks: list[bool] = []
    session._publish_session_started = lambda: marks.append(True)

    await session.receive_peer_message("wake up", mode="mailbox", wake=True, sender={"pid": 42})
    await wait_for(lambda: len(marks) == 1)

    assert len(marks) == 1
    await session.dispose()


@pytest.mark.asyncio
async def test_the_first_turn_writes_its_own_row_before_a_leftover_spool(tmp_path):
    """THE ORDER, not just the delivery (review round 1, F-2 / QA Q1).

    A spooled row is written to the transcript at the moment it is delivered,
    so draining the inbox at the TOP of the pipeline put the peer note ABOVE
    the owner's opening prompt — the peer message became the first row of a
    conversation its owner had just started, which is the reported symptom in
    the one corner the unengaged gate cannot cover (a spool written by a build
    that predates the gate). The drain now runs after this turn's own messages
    are durable, and this pins the resulting order: own rows first, the
    deferred peer row after, with the same turn's request still carrying it.
    """
    from local_operator.session.runtime.inbox import InboxLine, append_inbox

    stream = ScriptedStream([[StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)

    directory = session._transcript.directory
    assert append_inbox(
        directory,
        InboxLine(text="late peer note", sender={"pid": 7}, mode="mailbox", written_at=0.0),
    )

    await session.prompt("first real prompt")
    await wait_for(lambda: bool(stream.requests))

    kinds = [
        (entry.type, entry.payload.get("custom_type") or entry.payload.get("role"))
        for entry in session._transcript.entries()
    ]
    # Bookkeeping custom rows precede any message (``attention_started``, the
    # model selection). What matters is the inverse of the reported symptom: the
    # FIRST message row in the history is the owner's own prompt, not the peer
    # note — the peer row is durable immediately after it.
    message_rows = [entry for entry in kinds if entry[0] == "message"]
    assert message_rows[0] == ("message", "user"), kinds
    own_index = kinds.index(("message", "user"))
    peer_index = next(
        index for index, (_t, kind) in enumerate(kinds) if kind == PEER_MESSAGE_MESSAGE_TYPE
    )
    assert own_index < peer_index, kinds

    # Still delivered to the MODEL, and that half is measured rather than
    # assumed: the note is in live context once the turn settles (the parked
    # append flushes at the continuation/yield boundary), so the next model call
    # carries it. It is NOT in this turn's FIRST request — that was true of the
    # old position too (the loop drains steering only from its second inner
    # iteration), so moving the drain costs no visibility.
    live = json.dumps([message.model_dump(mode="json") for message in session._context.messages])
    assert "late peer note" in live, "the deferred row never reached live context"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_spooled_wake_row_rides_the_running_turn_instead_of_driving_one(tmp_path):
    """F-6: a spooled ``wake=True`` row no longer drives its OWN turn.

    The drain runs INSIDE the turn (after ``_is_streaming = True``), so
    ``receive_peer_message`` takes its busy branch and the row is delivered as a
    quiet note into the turn already running — durable, once, behind the owner's
    own row, and in live context — rather than spawning a second turn. That is
    the benign direction (nothing is lost, and it is what a live dial into a
    busy session does), but the spooled row's ``wake`` still reads as
    authoritative at the spool site, so the degradation is pinned here instead
    of being left for someone to rediscover. Driving a second turn from the
    drain would mean re-arming the wake after this turn, which is a different
    product decision and not half-implemented here.
    """
    from local_operator.session.runtime.inbox import (
        InboxLine,
        append_inbox,
        drain_inbox,
    )

    stream = ScriptedStream([[StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)

    directory = session._transcript.directory
    assert append_inbox(
        directory,
        InboxLine(
            text="wake me",
            sender={"pid": 7},
            mode="mailbox",
            wake=True,
            written_at=0.0,
        ),
    )

    await session.prompt("first real prompt")
    await wait_for(lambda: bool(_peer_rows(session)))

    # Delivered ONCE, as one durable peer row...
    rows = _peer_rows(session)
    assert [row.payload["details"]["body"] for row in rows] == ["wake me"], rows
    # ...without driving a turn of its own: one request for the whole thing.
    assert len(stream.requests) == 1, "a spooled wake must not spawn a second turn"
    # ...after the owner's own row, like every other deferred row (F-2).
    kinds = [
        (entry.type, entry.payload.get("custom_type") or entry.payload.get("role"))
        for entry in session._transcript.entries()
    ]
    own_index = kinds.index(("message", "user"))
    peer_index = kinds.index(("message", PEER_MESSAGE_MESSAGE_TYPE))
    assert own_index < peer_index, kinds
    # ...and the running turn's context carries it, so the model sees the note
    # the sender asked to have attended to.
    live = json.dumps([message.model_dump(mode="json") for message in session._context.messages])
    assert "wake me" in live, "the spooled wake never reached live context"
    assert drain_inbox(directory) == []
    await session.dispose()


@pytest.mark.asyncio
async def test_the_first_real_turn_consumes_a_leftover_spool(tmp_path):
    """Q1 belt-and-braces: rows already sitting in the session's inbox (written
    by an older sender, or before a live record existed) are consumed by the
    FIRST real turn itself — without anyone calling the boot drain. Before the
    fix such rows stayed unread for as long as the session stayed open."""
    from local_operator.session.runtime.inbox import (
        InboxLine,
        append_inbox,
        drain_inbox,
    )

    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream)

    # Two rows spooled for THIS session, written straight to its inbox the way
    # ``deliver_peer_message``'s cold branch does. Delivery below must come
    # from the turn pipeline, not from any direct drain call in this test.
    directory = session._transcript.directory
    assert append_inbox(
        directory, InboxLine(text="leftover one", sender={"pid": 7}, mode="mailbox", written_at=0.0)
    )
    assert append_inbox(
        directory, InboxLine(text="leftover two", sender={"pid": 7}, mode="mailbox", written_at=0.1)
    )

    await session.prompt("first real prompt")
    await wait_for(lambda: bool(stream.requests))

    # The spool is consumed by the turn, and both notes are durable peer rows
    # in the transcript — delivered as quiet mailbox notes, no extra turn.
    assert drain_inbox(directory) == []
    delivered = sorted(
        row.payload["details"]["body"] for row in _peer_rows(session) if row.payload["details"]
    )
    assert "leftover one" in delivered and "leftover two" in delivered
    assert len(stream.requests) == 1, "a spool drain must not drive extra turns"

    # Once per lifetime: a second turn does not re-attempt the drain (the
    # flag short-circuits), and rows spooled LATER are left for the cold-open
    # drain, exactly as before.
    assert append_inbox(
        directory, InboxLine(text="later note", sender={"pid": 7}, mode="mailbox", written_at=0.2)
    )
    await session.prompt("second prompt")
    await wait_for(lambda: len(stream.requests) == 2)
    assert [line.text for line in drain_inbox(directory)] == ["later note"]
    await session.dispose()


# -- sender-minted identity and the duplicate gate -----------------------------


def _entry_ids(session) -> list[str]:
    return [e.id for e in session._transcript.entries()]


@pytest.mark.asyncio
async def test_a_re_send_of_the_same_message_id_appends_nothing(tmp_path):
    """The idempotence the sender's retry depends on (design note C).

    The second delivery of one ``peer-…`` id is answered as a duplicate: no
    second transcript row, no second in-context copy, and the ack says which of
    the two it was so the sender can classify a lost first acknowledgment.
    """
    stream = ScriptedStream([])
    session = make_session(tmp_path, stream)
    message_id = "peer-" + "a" * 32

    first = await session.receive_peer_message(
        "one send", mode="mailbox", wake=False, sender={"pid": 1}, message_id=message_id
    )
    second = await session.receive_peer_message(
        "one send", mode="mailbox", wake=False, sender={"pid": 1}, message_id=message_id
    )

    assert len(_peer_rows(session)) == 1
    assert first.delivery == {
        "message_id": message_id,
        "committed": True,
        "queued": False,
        "duplicate": False,
    }
    assert second.delivery == {
        "message_id": message_id,
        "committed": True,
        "queued": False,
        "duplicate": True,
    }
    assert message_id in _entry_ids(session), _entry_ids(session)


@pytest.mark.asyncio
async def test_an_inflight_id_is_a_duplicate_before_its_row_is_durable(tmp_path):
    """The window the transcript index cannot see.

    A row can be QUEUED (a busy steer, a spawned turn) rather than persisted when
    a re-send arrives. ``_peer_inflight_ids`` is what covers that gap, and this
    pins the gate against a hand-held membership rather than trying to schedule
    the interleave.
    """
    stream = ScriptedStream([])
    session = make_session(tmp_path, stream)
    message_id = "peer-" + "b" * 32
    session._peer_inflight_ids.add(message_id)

    result = await session.receive_peer_message(
        "racing", mode="mailbox", wake=False, sender={"pid": 1}, message_id=message_id
    )

    assert result.delivery["duplicate"] is True
    assert result.delivery["committed"] is False
    assert _peer_rows(session) == []


@pytest.mark.asyncio
async def test_a_foreign_or_missing_id_leaves_the_receiver_minting_its_own(tmp_path):
    """An old sender, or a hand-built frame: the id is not honoured as an entry
    id, and the row is written exactly as it was before the carriage."""
    stream = ScriptedStream([])
    session = make_session(tmp_path, stream)

    result = await session.receive_peer_message(
        "no id", mode="mailbox", wake=False, sender={"pid": 1}, message_id="not-a-peer-id"
    )

    assert result.delivery["duplicate"] is False
    rows = _peer_rows(session)
    assert len(rows) == 1
    assert rows[0].id != "not-a-peer-id"
    # THE ROW'S OWN ID is what this field reports, not the sender's rejected one
    # (agent review round 1, N2): a blank here described nothing about the row
    # the receipt is about.
    assert result.delivery["message_id"] == rows[0].id


@pytest.mark.asyncio
async def test_the_inflight_marker_is_released_after_a_delivery(tmp_path):
    """Membership is held only for the delivery itself: a later, unrelated send
    must not be shadowed by a stale marker."""
    stream = ScriptedStream([])
    session = make_session(tmp_path, stream)
    message_id = "peer-" + "c" * 32

    await session.receive_peer_message(
        "hello", mode="mailbox", wake=False, sender={"pid": 1}, message_id=message_id
    )

    assert session._peer_inflight_ids == set()


def test_the_spool_row_carries_the_message_id_across_a_round_trip() -> None:
    """``InboxLine.message_id`` is additive: it survives the spool's JSON, and a
    row an older build wrote reads as an empty id (which delivers exactly as
    before)."""
    from local_operator.session.runtime.inbox import InboxLine

    line = InboxLine(text="hi", sender={"pid": 1}, message_id="peer-" + "d" * 32)
    round_tripped = InboxLine.from_json(json.loads(json.dumps(line.to_json())))
    assert round_tripped.message_id == "peer-" + "d" * 32
    legacy = InboxLine.from_json({"text": "hi", "sender": {"pid": 1}})
    assert legacy.message_id == ""


# -- the optional durable notice (design note B) -------------------------------


def _notice_rows(session) -> list[Any]:
    from local_operator.harness.message_types import SESSION_SEND_NOTICE_MESSAGE_TYPE

    return [
        e
        for e in session._transcript.entries()
        if e.type == "message"
        and e.payload.get("kind") == "custom"
        and e.payload.get("custom_type") == SESSION_SEND_NOTICE_MESSAGE_TYPE
    ]


@pytest.mark.asyncio
async def test_the_send_notice_is_written_once_and_only_when_enabled(tmp_path, monkeypatch) -> None:
    """``send.journal_unconfirmed`` is read HERE, and the row id is derived from
    the send's own message id -- so a retried tool call collides instead of
    filing a second notice."""
    from local_operator.mobile import peer_send as peer_send_mod

    session = make_session(tmp_path, ScriptedStream([]))
    message_id = "peer-" + "9" * 32
    kwargs: dict[str, Any] = dict(
        text="delivery to peer (pid 1) is mailbox (id x); do not resend",
        message_id=message_id,
        state="mailbox",
        target="peer (pid 1)",
    )

    # OFF is the shipped default: nothing is filed.
    monkeypatch.setattr(peer_send_mod, "journal_unconfirmed_enabled", lambda: False)
    await session.journal_send_notice(**kwargs)
    assert _notice_rows(session) == []

    monkeypatch.setattr(peer_send_mod, "journal_unconfirmed_enabled", lambda: True)
    await session.journal_send_notice(**kwargs)
    rows = _notice_rows(session)
    assert len(rows) == 1
    assert rows[0].id == f"send-notice-{message_id}"
    payload = rows[0].payload["details"]
    assert payload["message_id"] == message_id
    assert payload["state"] == "mailbox"
    # The text is carried whole, so a resumed session re-reads the advice.
    assert "do not resend" in payload["text"]

    # A second call for the same send is a no-op, not a second row.
    await session.journal_send_notice(**kwargs)
    assert len(_notice_rows(session)) == 1


@pytest.mark.asyncio
async def test_an_aborted_send_files_the_notice_regardless_of_the_setting(
    tmp_path, monkeypatch
) -> None:
    """``force`` is the one case the setting must not silence: an aborted call's
    result may never reach the model, leaving this row as the only record that a
    message may have landed."""
    from local_operator.mobile import peer_send as peer_send_mod

    session = make_session(tmp_path, ScriptedStream([]))
    monkeypatch.setattr(peer_send_mod, "journal_unconfirmed_enabled", lambda: False)

    await session.journal_send_notice(
        text="unconfirmed",
        message_id="peer-" + "8" * 32,
        state="unconfirmed",
        target="peer (pid 1)",
        force=True,
    )

    assert len(_notice_rows(session)) == 1


@pytest.mark.asyncio
async def test_team_bridge_app_sender_uses_app_untrusted_clause_without_duplication(tmp_path):
    """Installed integration app wakes use BRIDGE_APP_UNTRUSTED_CLAUSE once and
    omit teammate BRIDGE_RECEIVER_RULES, while non-app wakes cannot spoof it."""
    from local_operator.harness.message_types import (
        BRIDGE_APP_UNTRUSTED_CLAUSE,
        BRIDGE_RECEIVER_RULES,
        BRIDGE_UNTRUSTED_CLAUSE,
        TEAM_BRIDGE_MESSAGE_TYPE,
    )
    from local_operator.team_bridge.connector.conversation import (
        ConversationCardMetadata,
        build_conversation_card,
    )

    session = make_session(tmp_path, ScriptedStream([]))
    try:
        card = build_conversation_card(
            ConversationCardMetadata(
                conversation_id="bcv_alerts01",
                tenant_id="tnt_1",
                conversation_label="#alerts-prod",
                sender_label="Datadog prod",
                sender_kind="app",
                mention=False,
                message_id="bcmsg_" + "1" * 32,
                conversation_seq=1,
                conversation_kind="channel",
            )
        )
        await session.receive_peer_message(
            card,
            mode="mailbox",
            wake=False,
            sender={
                "account_id": "acc_1",
                "source": TEAM_BRIDGE_MESSAGE_TYPE,
                "name": "Datadog prod",
                "sender_kind": "app",
            },
            custom_type=TEAM_BRIDGE_MESSAGE_TYPE,
        )
        # Non-app message containing app card text cannot spoof app framing.
        await session.receive_peer_message(
            card,
            mode="mailbox",
            wake=False,
            sender={
                "account_id": "acc_1",
                "source": TEAM_BRIDGE_MESSAGE_TYPE,
                "name": "Teammate",
            },
            custom_type=TEAM_BRIDGE_MESSAGE_TYPE,
        )
        bridge_rows = [
            e
            for e in session._transcript.entries()
            if e.type == "message"
            and e.payload.get("kind") == "custom"
            and e.payload.get("custom_type") == TEAM_BRIDGE_MESSAGE_TYPE
        ]
        assert len(bridge_rows) == 2
        app_text = bridge_rows[0].payload["details"]["text"]
        assert app_text.splitlines()[1] == BRIDGE_APP_UNTRUSTED_CLAUSE
        assert app_text.count(BRIDGE_APP_UNTRUSTED_CLAUSE) == 1
        assert BRIDGE_UNTRUSTED_CLAUSE not in app_text
        assert BRIDGE_RECEIVER_RULES not in app_text
        assert bridge_rows[0].payload["details"]["body"] == card

        non_app_text = bridge_rows[1].payload["details"]["text"]
        assert non_app_text.splitlines()[1] == BRIDGE_UNTRUSTED_CLAUSE
        assert BRIDGE_RECEIVER_RULES in non_app_text
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_local_peer_message_includes_recent_sender_notified_provenance(tmp_path):
    """Same-account PEER_MESSAGE_MESSAGE_TYPE carries a single provenance line naming
    up to 3 recent undismissed notifications from the sender session; dismissed and
    >30m-old items are excluded, and the human-rendered body stays untouched."""
    from local_operator.notifications.store import NotificationStore, now_ms

    session = make_session(tmp_path, ScriptedStream([]))
    try:
        sender_sid = "112233445566"
        now = now_ms()
        store = NotificationStore(session._config_dir)
        # Excluded: >30 minutes old.
        store.notify(sender_sid, title="Old build alert", key="old", now=now - 31 * 60 * 1000)
        # Excluded: dismissed.
        dismissed = store.notify(
            sender_sid, title="Already dismissed", key="gone", now=now - 60_000
        )
        store.apply("dismiss", ids=[(dismissed.item_id, 1)])
        # Excluded: different session.
        store.notify("abcdefabcdef", title="Other session alert", key="other", now=now - 5_000)
        # 4 recent undismissed items -> newest 3 should appear in order.
        store.notify(sender_sid, title="Alert 1 oldest recent", key="k1", now=now - 4_000)
        store.notify(sender_sid, title="Alert 2", key="k2", now=now - 3_000)
        store.notify(sender_sid, title="Alert 3", key="k3", now=now - 2_000)
        store.notify(sender_sid, title="Alert 4 newest", key="k4", now=now - 1_000)

        await session.receive_peer_message(
            "Status handoff from build watcher.",
            mode="mailbox",
            wake=False,
            sender={"pid": 4242, "session_id": sender_sid, "conversation_name": "ci-watch"},
        )
        rows = _peer_rows(session)
        assert len(rows) == 1
        wrapped = rows[0].payload["details"]["text"]
        assert rows[0].payload["details"]["body"] == "Status handoff from build watcher."
        expected_line = (
            "(Sender session already notified the operator recently: "
            '"Alert 4 newest", "Alert 3", "Alert 2". Do not re-notify the same update.)'
        )
        assert expected_line in wrapped
        assert wrapped.index(expected_line) < wrapped.index("</peer-session-message>")
        assert "Old build alert" not in wrapped
        assert "Already dismissed" not in wrapped
        assert "Other session alert" not in wrapped
        assert "Alert 1 oldest recent" not in wrapped
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_team_bridge_message_never_queries_or_includes_sender_notified(tmp_path, monkeypatch):
    """External TEAM_BRIDGE_MESSAGE_TYPE must NEVER query notifications.db or emit
    the local sender_notified provenance line, even if sender carries a session_id."""
    from local_operator.harness.message_types import TEAM_BRIDGE_MESSAGE_TYPE
    from local_operator.notifications.store import NotificationStore, now_ms

    session = make_session(tmp_path, ScriptedStream([]))
    try:
        sender_sid = "112233445566"
        NotificationStore(session._config_dir).notify(
            sender_sid, title="Private local alert", key="priv", now=now_ms() - 1_000
        )

        def _boom(*args, **kwargs):
            raise AssertionError("TEAM_BRIDGE_MESSAGE_TYPE must never query NotificationStore")

        monkeypatch.setattr(NotificationStore, "recent_session_titles", _boom)

        await session.receive_peer_message(
            "Hello from teammate",
            mode="mailbox",
            wake=False,
            sender={
                "account_id": "acc_ext",
                "source": TEAM_BRIDGE_MESSAGE_TYPE,
                "session_id": sender_sid,
            },
            custom_type=TEAM_BRIDGE_MESSAGE_TYPE,
        )
        bridge_rows = [
            e
            for e in session._transcript.entries()
            if e.type == "message"
            and e.payload.get("kind") == "custom"
            and e.payload.get("custom_type") == TEAM_BRIDGE_MESSAGE_TYPE
        ]
        assert len(bridge_rows) == 1
        wrapped = bridge_rows[0].payload["details"]["text"]
        assert "already notified the operator recently" not in wrapped
        assert "Private local alert" not in wrapped
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_peer_message_sender_notified_tolerates_missing_corrupt_and_busy_db(
    tmp_path, monkeypatch
):
    """Missing, corrupt, or busy notifications.db must never stall or fail peer delivery."""
    from local_operator.notifications.store import (
        NotificationStore,
        NotificationStoreBusy,
        store_path,
    )

    sender_sid = "665544332211"
    session = make_session(tmp_path, ScriptedStream([]))
    try:
        db_file = store_path(session._config_dir)
        # 1. Missing DB: delivers cleanly and does NOT create notifications.db.
        assert not db_file.exists()
        await session.receive_peer_message(
            "msg-missing", mode="mailbox", wake=False, sender={"pid": 1, "session_id": sender_sid}
        )
        assert not db_file.exists()

        # 2. Corrupt DB: delivers cleanly without raising.
        db_file.parent.mkdir(parents=True, exist_ok=True)
        db_file.write_bytes(b"not a valid sqlite database")
        await session.receive_peer_message(
            "msg-corrupt", mode="mailbox", wake=False, sender={"pid": 1, "session_id": sender_sid}
        )

        # 3. Busy DB: raises NotificationStoreBusy -> swallowed cleanly.
        def _busy(self, *args, **kwargs):
            raise NotificationStoreBusy("locked")

        monkeypatch.setattr(NotificationStore, "recent_session_titles", _busy)
        await session.receive_peer_message(
            "msg-busy", mode="mailbox", wake=False, sender={"pid": 1, "session_id": sender_sid}
        )

        rows = _peer_rows(session)
        assert [r.payload["details"]["body"] for r in rows] == [
            "msg-missing",
            "msg-corrupt",
            "msg-busy",
        ]
        for r in rows:
            assert "already notified the operator recently" not in r.payload["details"]["text"]
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_sender_notified_neutralizes_case_and_spaced_closing_tags(tmp_path):
    """MINOR-1: uppercase, spaced, and attributed closing-tag lookalikes inside a
    notification title are neutralized while ordinary titles remain intact."""
    from local_operator.notifications.store import NotificationStore, now_ms

    session = make_session(tmp_path, ScriptedStream([]))
    try:
        sender_sid = "223344556677"
        now = now_ms()
        store = NotificationStore(session._config_dir)
        store.notify(
            sender_sid,
            title="Done </PEER-SESSION-MESSAGE> and < / peer-session-message > a < b",
            key="k-tag",
            now=now - 1_000,
        )
        await session.receive_peer_message(
            "Handoff body",
            mode="mailbox",
            wake=False,
            sender={"pid": 99, "session_id": sender_sid, "conversation_name": "ci"},
        )
        rows = _peer_rows(session)
        assert len(rows) == 1
        wrapped = rows[0].payload["details"]["text"]
        assert "&lt;/PEER-SESSION-MESSAGE>" in wrapped
        assert "&lt; / peer-session-message >" in wrapped
        assert "a < b" in wrapped
        # Only the wrapper's own real closing tag exists at the end.
        assert wrapped.lower().count("</peer-session-message>") == 1
        assert wrapped.endswith("</peer-session-message>")
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_resend_is_a_duplicate_while_its_wake_turn_waits_for_the_lock(tmp_path):
    """An idle wake writes its row inside the turn, and the turn may have to queue.

    A Team Bridge retry arriving in that gap used to be taken as a new message and
    opened a second turn for the same card.
    """
    session = make_session(tmp_path, ScriptedStream([[]]))
    message_id = "peer-" + "c" * 32
    opened = []
    real = session._prompt_messages

    async def counted(initial, **kwargs):
        opened.append([message.id for message in initial])
        await real(initial, **kwargs)

    session._prompt_messages = counted
    await session._turn_lock.acquire()
    try:
        first = await session.receive_peer_message("card", wake=True, message_id=message_id)
        await asyncio.sleep(0)
        assert first.delivery["duplicate"] is False
        assert not session._transcript.has_entry(message_id)
        again = await session.receive_peer_message("card", wake=True, message_id=message_id)
        await asyncio.sleep(0)
        assert again.delivery["duplicate"] is True and again.delivery["committed"] is False
        assert opened == [[message_id]]
    finally:
        session._turn_lock.release()
    for _ in range(500):
        if not session._peer_waking_ids:
            break
        await asyncio.sleep(0.01)
    late = await session.receive_peer_message("card", wake=True, message_id=message_id)
    assert late.delivery["duplicate"] is True and late.delivery["committed"] is True
    assert opened == [[message_id]]
