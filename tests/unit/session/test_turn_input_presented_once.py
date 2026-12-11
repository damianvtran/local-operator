"""A durable message already in live context is never handed to the loop again.

Live defect (2026-12-07 journal): after a peer message's wake turn ended quiet
(``no_reply``), the SAME durable peer row was appended to the live context
again on three consecutive turns — one model call each, ~1250 input tokens per
call, and no new transcript row. The re-feeding caller could not be identified
(``attention_started`` recorded no opener), so the fix is structural: the two
seams that hand turn input to the loop (``_run_turn``'s opening list and
``_drain_steering``'s return) refuse an id the context already holds, and a
turn opened ONLY to re-present an already-answered message spends no call.

These cells hand the same message object back through both seams, directly —
the shapes any unidentified caller would have to take — rather than guessing
which caller did it live.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import pytest

from local_operator.harness.message_types import PEER_MESSAGE_MESSAGE_TYPE
from local_operator.harness.types import (
    AgentEndEvent,
    AgentStartEvent,
    StreamEndEvent,
    StreamEvent,
    StreamTextDelta,
    StreamToolCallDelta,
)
from local_operator.tools import eval as eval_tool
from tests.unit.session.test_session import make_session

PEER_ID = "peer-" + "5eed0001" * 4
CANARY = "PEER-CANARY-4417"


class RepeatingStream:
    """Answers request i with ``scripts[i]`` (the last one repeats); keeps requests."""

    def __init__(self, scripts: list[list[StreamEvent]]) -> None:
        self.scripts = scripts
        self.requests: list[Any] = []

    def __call__(self, request, signal):
        self.requests.append(request)
        events = self.scripts[min(len(self.requests) - 1, len(self.scripts) - 1)]

        async def gen():
            for event in events:
                yield event

        return gen()


class BlockingStream(RepeatingStream):
    """Every request hangs until cancelled: the runtime is cut off mid-request."""

    def __init__(self) -> None:
        super().__init__([[]])

    def __call__(self, request, signal):
        self.requests.append(request)

        async def gen():
            await asyncio.Event().wait()
            yield StreamEndEvent(stop_reason="stop")

        return gen()


def _quiet(wrapped: bool) -> list[StreamEvent]:
    if wrapped:
        return [
            StreamToolCallDelta(
                index=0,
                id="wrapper",
                name="eval",
                argument_delta=json.dumps({"code": "tool('no_reply')"}),
            ),
            StreamEndEvent(stop_reason="toolUse"),
        ]
    return [
        StreamToolCallDelta(index=0, id="quiet", name="no_reply", argument_delta="{}"),
        StreamEndEvent(stop_reason="toolUse"),
    ]


def _answer() -> list[StreamEvent]:
    return [StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")]


def _texts(request) -> list[str]:
    out: list[str] = []
    for message in request.messages:
        content = getattr(message, "content", None)
        if isinstance(content, str):
            out.append(content)
            continue
        for block in content or []:
            text = getattr(block, "text", None)
            if isinstance(text, str):
                out.append(text)
    return out


def _count(request, needle: str) -> int:
    return sum(text.count(needle) for text in _texts(request))


def _rows(session, message_id: str) -> int:
    return sum(
        1
        for entry in session._transcript.entries()
        if entry.type == "message"
        and (entry.id == message_id or entry.payload.get("id") == message_id)
    )


def _in_context(session, message_id: str) -> int:
    return sum(1 for message in session._context.messages if message.id == message_id)


def _opener_rows(session) -> list[dict[str, Any]]:
    return [
        dict(entry.payload.get("data") or entry.payload.get("details") or {})
        for entry in session._transcript.entries()
        if entry.type == "custom" and entry.payload.get("custom_type") == "attention_started"
    ]


async def _settle(session) -> None:
    """Await every spawned turn until the session is idle and nothing re-arms."""
    for _ in range(50):
        await asyncio.sleep(0)
        pending = [task for task in session._background_tasks if not task.done()]
        if not pending and not session._turn_lock.locked():
            return
        await asyncio.gather(*pending, return_exceptions=True)
    raise AssertionError("session never settled")


async def _deliver_and_go_quiet(session, stream) -> Any:
    await session.receive_peer_message(
        CANARY + " please review", mode="mailbox", wake=True, message_id=PEER_ID
    )
    await _settle(session)
    assert len(stream.requests) == 1
    assert _count(stream.requests[0], CANARY) == 1
    return next(m for m in session._context.messages if m.id == PEER_ID)


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "eval_wrapped"])
@pytest.mark.parametrize("door", ["prompt_messages", "steering_wake"])
async def test_answered_peer_row_re_handed_after_quiet_spends_no_call(
    tmp_path, caplog, wrapped, door
):
    stream = RepeatingStream([_quiet(wrapped)])
    tools = [eval_tool.build_eval_tool()] if wrapped else None
    session = make_session(tmp_path, stream, tools=tools)
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        message = await _deliver_and_go_quiet(session, stream)
        ends_before = sum(isinstance(e, AgentEndEvent) for e in events)
        caplog.set_level(logging.WARNING, logger="local_operator.session.session")
        for _ in range(3):  # the live defect repeated on three consecutive turns
            if door == "prompt_messages":
                await session._prompt_messages([message], carried_prompt=True, opener="peer_wake")
            else:
                session._steering_queue.put_nowait(message)
                session._ensure_steering_wake()
            await _settle(session)
        # Zero additional provider requests, no extra turn painted, one row,
        # and the row is in the live context exactly once.
        assert len(stream.requests) == 1
        assert sum(isinstance(e, AgentEndEvent) for e in events) == ends_before
        assert _rows(session, PEER_ID) == 1
        assert _in_context(session, PEER_ID) == 1
        assert all(_count(request, CANARY) == 1 for request in stream.requests)
        # The refusal names the opener and the id, never the body.
        warnings = [
            r.getMessage() for r in caplog.records if "already in live context" in r.getMessage()
        ]
        assert warnings and all(PEER_ID in w and CANARY not in w for w in warnings)
        assert all(PEER_MESSAGE_MESSAGE_TYPE in w for w in warnings)
        expected = "peer_wake" if door == "prompt_messages" else "steering_wake"
        assert any(f"opener={expected}" in w for w in warnings)
    finally:
        if wrapped:
            await eval_tool.close_session_kernel(session.session_id)
        await session.dispose()


@pytest.mark.asyncio
async def test_cut_off_then_successor_quiet_presents_the_row_at_most_once(tmp_path):
    first = BlockingStream()
    a = make_session(tmp_path, first)
    await a.receive_peer_message(
        CANARY + " please review", mode="mailbox", wake=True, message_id=PEER_ID
    )
    for _ in range(200):
        await asyncio.sleep(0.01)
        if first.requests:
            break
    assert len(first.requests) == 1
    await a.dispose()  # cut off mid-request: the model never answered

    second = RepeatingStream([_quiet(False)])
    b = make_session(tmp_path, second)
    try:
        # The successor replays the durable row into its live context, unanswered.
        assert _in_context(b, PEER_ID) == 1
        replayed = next(m for m in b._context.messages if m.id == PEER_ID)
        # Re-handed as turn input: the turn must still run (the model has not
        # answered it), but carry the row once, not twice.
        await b._prompt_messages([replayed], carried_prompt=True, opener="peer_wake")
        await _settle(b)
        assert len(second.requests) == 1
        assert _count(second.requests[0], CANARY) == 1
        # ...and once it is answered (quiet), handing it again spends nothing.
        await b._prompt_messages([replayed], carried_prompt=True, opener="peer_wake")
        b._steering_queue.put_nowait(replayed)
        b._ensure_steering_wake()
        await _settle(b)
        assert len(second.requests) == 1
        assert _rows(b, PEER_ID) == 1
        assert _in_context(b, PEER_ID) == 1
    finally:
        await b.dispose()


@pytest.mark.asyncio
async def test_distinct_peer_message_and_typed_prompt_still_run(tmp_path):
    stream = RepeatingStream([_quiet(False), _answer(), _answer()])
    session = make_session(tmp_path, stream)
    try:
        await _deliver_and_go_quiet(session, stream)
        other = "peer-" + "5eed0002" * 4
        await session.receive_peer_message(
            "SECOND-CANARY new work", mode="mailbox", wake=True, message_id=other
        )
        await _settle(session)
        assert len(stream.requests) == 2
        assert _count(stream.requests[1], "SECOND-CANARY") == 1
        assert _count(stream.requests[1], CANARY) == 1
        await session.prompt("TYPED-CANARY hello")
        await _settle(session)
        assert len(stream.requests) == 3
        assert _count(stream.requests[2], "TYPED-CANARY") == 1
        # Every run that opened recorded who opened it, and how many inputs.
        openers = [(row.get("opener"), row.get("input_count")) for row in _opener_rows(session)]
        assert openers == [("peer_wake", 1), ("peer_wake", 1), ("prompt", 1)]
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_held_but_unanswered_row_handed_as_input_still_gets_its_turn(tmp_path):
    """A record-only delivery is in live context but the model never answered
    it: handing it as input must still buy the turn, carrying the row once."""
    stream = RepeatingStream([_answer()])
    session = make_session(tmp_path, stream)
    try:
        await session.receive_peer_message(
            CANARY + " noted", mode="mailbox", wake=False, message_id=PEER_ID
        )
        assert stream.requests == []
        held = next(m for m in session._context.messages if m.id == PEER_ID)
        await session._prompt_messages([held], carried_prompt=True)
        await _settle(session)
        assert len(stream.requests) == 1
        assert _count(stream.requests[0], CANARY) == 1
        assert _in_context(session, PEER_ID) == 1
        assert _rows(session, PEER_ID) == 1
    finally:
        await session.dispose()


# -- agent review round 1 (PR #4937): the held-but-UNANSWERED branch ----------


def _spy_notify(session) -> list[dict[str, Any]]:
    """Record each run's attribution as ``_finalize_attention_notify`` reads it."""
    seen: list[dict[str, Any]] = []
    original = session._finalize_attention_notify

    def spy(event):
        triggers = sorted(session._run_triggers)
        input_types = sorted(session._run_input_types)
        notify = original(event)
        seen.append({"notify": notify, "triggers": triggers, "input_types": input_types})
        return notify

    session._finalize_attention_notify = spy
    return seen


async def _cut_off_peer_turn(tmp_path) -> None:
    first = BlockingStream()
    a = make_session(tmp_path, first)
    await a.receive_peer_message(
        CANARY + " please review", mode="mailbox", wake=True, message_id=PEER_ID
    )
    for _ in range(200):
        await asyncio.sleep(0.01)
        if first.requests:
            break
    assert len(first.requests) == 1
    await a.dispose()  # cut off mid-request: the model never answered


@pytest.mark.asyncio
async def test_successor_answering_replayed_peer_row_keeps_peer_attribution(tmp_path):
    """MAJOR-1: the run kept alive for a held, unanswered peer row is a
    peer-only run -- same triggers as a fresh peer row, and it does not notify."""
    await _cut_off_peer_turn(tmp_path)
    second = RepeatingStream([_answer()])
    b = make_session(tmp_path, second)
    seen = _spy_notify(b)
    try:
        replayed = next(m for m in b._context.messages if m.id == PEER_ID)
        await b._prompt_messages([replayed], carried_prompt=True, opener="peer_wake")
        await _settle(b)
        assert len(second.requests) == 1
        assert _count(second.requests[0], CANARY) == 1
        assert _in_context(b, PEER_ID) == 1
        assert seen == [
            {"notify": False, "triggers": ["internal"], "input_types": [PEER_MESSAGE_MESSAGE_TYPE]}
        ]
        assert b._run_untrusted_input is True
        # The row counts as the run's input; ``held_count`` says the context
        # already held it. Integers only -- never content.
        row = _opener_rows(b)[-1]
        assert (row["opener"], row["input_count"], row["held_count"]) == ("peer_wake", 1, 1)
        assert CANARY not in json.dumps(row)
    finally:
        await b.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("door", ["prompt_messages", "steering_wake"])
async def test_unanswered_held_row_gets_its_turn_through_both_doors(tmp_path, door):
    """MINOR-1: both seams apply one rule -- an unanswered held row keeps its
    turn (one request, carried once); only answered rows skip."""
    stream = RepeatingStream([_answer()])
    session = make_session(tmp_path, stream)
    seen = _spy_notify(session)
    try:
        await session.receive_peer_message(
            CANARY + " noted", mode="mailbox", wake=False, message_id=PEER_ID
        )
        assert stream.requests == []
        held = next(m for m in session._context.messages if m.id == PEER_ID)
        if door == "prompt_messages":
            await session._prompt_messages([held], carried_prompt=True, opener="peer_wake")
        else:
            session._steering_queue.put_nowait(held)
            session._ensure_steering_wake()
        await _settle(session)
        assert len(stream.requests) == 1
        assert _count(stream.requests[0], CANARY) == 1
        assert _in_context(session, PEER_ID) == 1
        assert _rows(session, PEER_ID) == 1
        assert [(s["notify"], s["triggers"]) for s in seen] == [(False, ["internal"])]
        # Now answered: the same hand-off through either door spends nothing.
        if door == "prompt_messages":
            await session._prompt_messages([held], carried_prompt=True, opener="peer_wake")
        else:
            session._steering_queue.put_nowait(held)
            session._ensure_steering_wake()
        await _settle(session)
        assert len(stream.requests) == 1
        assert _in_context(session, PEER_ID) == 1
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_typed_prompt_with_answered_id_resolves_admission_and_runs_visibly(tmp_path):
    """MINOR-2/3: a typed prompt whose id the context already holds (answered)
    resolves its producer's ``admitted`` future and never vanishes silently:
    the turn runs on the existing context, with its start/end pair."""
    stream = RepeatingStream([_answer()])
    session = make_session(tmp_path, stream)
    events: list[Any] = []
    session.subscribe(events.append)
    try:
        await session.prompt("TYPED-CANARY once", message_id="dup-1")
        await _settle(session)
        assert len(stream.requests) == 1
        starts = sum(isinstance(e, AgentStartEvent) for e in events)
        ends = sum(isinstance(e, AgentEndEvent) for e in events)
        admitted: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        await asyncio.wait_for(
            session.prompt(
                "TYPED-CANARY once",
                message_id="dup-1",
                producer_command_id="cmd-dup",
                admitted=admitted,
            ),
            timeout=10,
        )
        await _settle(session)
        assert admitted.done() and admitted.exception() is None
        assert sum(isinstance(e, AgentStartEvent) for e in events) == starts + 1
        assert sum(isinstance(e, AgentEndEvent) for e in events) == ends + 1
        # It ran on the context that already holds the row: one copy, one row.
        assert len(stream.requests) == 2
        assert _count(stream.requests[1], "TYPED-CANARY") == 1
        assert _in_context(session, "dup-1") == 1
        assert _rows(session, "dup-1") == 1
    finally:
        await session.dispose()
