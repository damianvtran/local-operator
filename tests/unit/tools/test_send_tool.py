"""The in-session ``send`` tool against a REAL in-process registrant.

Mirrors ``test_peer_client.py``'s loopback approach: the tool resolves a target
from the registry, dials the target's control socket, and returns the receive
side's own detail string. What lives HERE rather than in the client tests is the
tool's own behaviour — the wake/now -> mode mapping, the self-send guard, the
multi-match disambiguation, and the sender identity — because those decisions
are made by ``execute_send`` before and around the dial, not by the wire.

The registrant publishes its record under the TEST process's pid, which is
exactly the pid the tool's self-send guard refuses. The delivery tests therefore
publish an ALIAS record under a live pid that is not this process's (the parent
pid), pointing at the same socket, so there is a reachable target that passes the
guard. The self-send test targets the registrant's OWN record to trip the guard.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator.harness.types import ToolContext
from local_operator.session.runtime import registry
from local_operator.session.runtime.server import RuntimeServer
from local_operator.tools.builtin import build_send_tool, execute_send
from tests.unit.session.runtime.test_server import FakeHandle, _wait_record


class _DetailHandle(FakeHandle):
    """Returns the detail string the REAL receive side would for each mode.

    ``Session.receive_peer_message`` answers differently per delivery mode; the
    tool must surface whichever string comes back verbatim, so the fake answers
    the way the real session does and the assertions pin the pass-through.
    """

    async def receive_peer_message(  # noqa: ANN001, ANN202
        self, text, *, mode="mailbox", wake=False, sender=None
    ) -> str:
        self.calls.append(
            ("receive_peer_message", (text,), {"mode": mode, "wake": wake, "sender": sender})
        )
        if mode == "steer":
            return "delivered mid-turn (steered)"
        if wake:
            return "delivered and woke the session"
        return "delivered to the mailbox (will be read on the next turn)"


async def _start_peer(conversation_name: str = "peer-target"):
    """Start a real registrant and publish an ALIAS record under a live pid that
    is NOT this process's, so the send tool's self-send guard does not fire on
    the only reachable session. Returns ``(registrant, alias_record, handle)``."""
    handle = _DetailHandle()
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    try:
        # The registrant's OWN record (pid = this process) is what the self-send
        # guard and sender-identity tests resolve. A fresh RuntimeServer starts
        # with ``started=False`` and would now be broadcast-invisible / spooled,
        # so these working-session tests flip it the way a real first turn does.
        registrant.set_record_started(True)
        own = await _wait_record()  # the registrant's record (pid = this process)
        alias = registry.SessionRecord(
            # The parent pid is alive and is not us: it passes both the
            # registry's liveness check and the tool's self-send guard while the
            # socket it points at is still the registrant's real one.
            pid=os.getppid(),
            kind="tui",
            session_id="alias-session",
            conversation_name=conversation_name,
            cwd="/tmp",
            model_label="test/model",
            control_port=own.control_port,
            control_key=own.control_key,
            # These tests exercise a WORKING session's delivery; ``started``
            # defaults False so the alias would be broadcast-invisible and
            # spooled without this.
            started=True,
        )
        registry.publish(alias)
        return registrant, alias, handle
    except BaseException:
        registrant.close()
        raise


def _context(**overrides: Any) -> ToolContext:
    fields: dict[str, Any] = {
        "cwd": "/tmp",
        "session_id": "sender-session",
        "session_name": "sender session",
    }
    fields.update(overrides)
    return ToolContext(**fields)


@pytest.mark.asyncio
async def test_nine_same_turn_sends_make_one_real_peer_row_and_wake(tmp_path, monkeypatch):
    from local_operator.harness.types import StreamEndEvent, StreamTextDelta
    from tests.unit.session.test_session import ScriptedStream, make_session, wait_for
    from tests.unit.session.test_session_peer import _peer_rows

    stream = ScriptedStream(
        [[StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")] for _ in range(9)]
    )
    session = make_session(tmp_path, stream)
    registrant, _alias, handle = await _start_peer()
    monkeypatch.setattr(handle, "receive_peer_message", session.receive_peer_message)
    context = _context(send_turn_id="turn-one")
    try:
        results = []
        for i in range(9):
            results.append(
                await execute_send(
                    f"send-{i}",
                    {"target": "peer-target", "message": "same note"},
                    None,
                    None,
                    context,
                )
            )
            await wait_for(lambda: not session._background_tasks and not session.is_streaming)
        assert stream.requests
        assert all(not result.is_error for result in results)
        assert len(_peer_rows(session)) == 1
        assert len(stream.requests) == 1
        for result in results[1:]:
            assert "delivery" not in result.details and "wake" not in result.details
            assert result.details["original_receipt"]["details"]["delivery"]["state"] == "delivered"
        ids = [
            (result.details["original_receipt"]["details"] if i else result.details)["delivery"][
                "message_id"
            ]
            for i, result in enumerate(results)
        ]
        assert len(set(ids)) == 1
        assert [result.tool_call_id for result in results] == [f"send-{i}" for i in range(9)]
        assert "duplicate suppressed" not in results[0].text
        assert all(result.details["duplicate_suppressed"] for result in results[1:])
    finally:
        registrant.close()
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("single_batch", [False, True])
async def test_real_sender_attention_turn_reuses_receipts_but_next_turn_delivers(
    tmp_path, monkeypatch, single_batch
):
    from local_operator.harness.types import (
        StreamEndEvent,
        StreamEvent,
        StreamTextDelta,
        StreamToolCallDelta,
    )
    from tests.unit.session.test_session import ScriptedStream, make_session, wait_for
    from tests.unit.session.test_session_peer import _peer_rows

    def call(i, index=0) -> list[StreamEvent]:
        return [
            StreamToolCallDelta(
                index=index,
                id=f"call-{i}",
                name="send",
                argument_delta=json.dumps({"target": "peer-target", "message": "same host note"}),
            ),
            StreamEndEvent(stop_reason="toolUse"),
        ]

    finish: list[StreamEvent] = [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")]
    scripts = [call(i) for i in range(9)]
    if single_batch:
        scripts = [
            [*[call(i, index=i)[0] for i in range(9)], StreamEndEvent(stop_reason="toolUse")]
        ]
    sender_stream = ScriptedStream(scripts + [finish, call(9), finish])
    receiver_stream = ScriptedStream([finish, finish])
    tool = build_send_tool(_context())
    assert tool is not None
    sender = make_session(tmp_path / "sender", sender_stream, tools=[tool], yolo=True)
    receiver = make_session(tmp_path / "receiver", receiver_stream)
    registrant, _alias, handle = await _start_peer()
    monkeypatch.setattr(handle, "receive_peer_message", receiver.receive_peer_message)
    try:
        await sender.prompt("deliver the note")
        await wait_for(lambda: not receiver._background_tasks and not receiver.is_streaming)
        assert len(_peer_rows(receiver)) == len(receiver_stream.requests) == 1
        assert len(sender_stream.requests) == len(scripts) + 1
        assert (
            sum("duplicate suppressed" in m.text for m in sender_stream.requests[-1].messages) == 8
        )
        await sender.prompt("deliver the same note in this new turn")
        await wait_for(lambda: not receiver._background_tasks and not receiver.is_streaming)
        assert len(_peer_rows(receiver)) == len(receiver_stream.requests) == 2
    finally:
        registrant.close()
        await sender.dispose()
        await receiver.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changed",
    [
        {"message": "same note "},
        {"wake": False},
        {"now": True},
        {"patience": "5m"},
        {"repeat": True},
    ],
)
async def test_changed_delivery_intent_still_dials(changed):
    registrant, _alias, handle = await _start_peer()
    context = _context(send_turn_id="intent-turn")
    args = {"target": "peer-target", "message": "same note"}
    try:
        first = await execute_send("first", args, None, None, context)
        second = await execute_send("second", {**args, **changed}, None, None, context)
        assert not first.is_error and not second.is_error
        assert len(handle.calls) == 2
        assert first.details is not None and second.details is not None
        assert first.details["delivery"]["message_id"] != second.details["delivery"]["message_id"]
    finally:
        registrant.close()


@pytest.mark.asyncio
async def test_new_turn_and_unscoped_hosts_do_not_reuse_receipts():
    registrant, _alias, handle = await _start_peer()
    args = {"target": "peer-target", "message": "same note"}
    try:
        for i, context in enumerate(
            [
                _context(send_turn_id="one"),
                _context(send_turn_id="two"),
                _context(),
                _context(),
            ]
        ):
            result = await execute_send(str(i), args, None, None, context)
            assert not result.is_error
        assert len(handle.calls) == 4
    finally:
        registrant.close()


@pytest.mark.asyncio
async def test_resolved_sid_not_raw_selector_owns_the_receipt():
    from dataclasses import replace

    registrant, alias, handle = await _start_peer()
    context = _context(send_turn_id="recipient-turn")
    try:
        first = await execute_send(
            "first",
            {"target": "peer-target", "message": "note"},
            None,
            None,
            context,
        )
        same = await execute_send(
            "same",
            {"session": alias.session_id, "message": "note"},
            None,
            None,
            context,
        )
        assert same.details is not None
        assert same.details["duplicate_suppressed"] is True
        registry.publish(
            replace(
                alias,
                session_id="other-recipient",
                conversation_name="other-peer",
            )
        )
        other = await execute_send(
            "other",
            {"session": "other-recipient", "message": "note"},
            None,
            None,
            context,
        )
        assert not first.is_error and not other.is_error
        assert len(handle.calls) == 2
    finally:
        registrant.close()


@pytest.mark.asyncio
async def test_failed_send_allows_a_real_retry(monkeypatch):
    registrant, _alias, handle = await _start_peer()
    original = handle.receive_peer_message
    attempts = []

    async def refuse_once(*args, **kwargs):
        attempts.append(True)
        if len(attempts) == 1:
            raise RuntimeError("refused before delivery")
        return await original(*args, **kwargs)

    monkeypatch.setattr(handle, "receive_peer_message", refuse_once)
    context = _context(send_turn_id="retry-turn")
    args = {"target": "peer-target", "message": "retry me"}
    try:
        failed = await execute_send("failed", args, None, None, context)
        retried = await execute_send("retried", args, None, None, context)
        cached = await execute_send("cached", args, None, None, context)
        assert failed.is_error and not retried.is_error and not cached.is_error
        assert len(attempts) == 2
        assert cached.details is not None
        assert cached.details["duplicate_suppressed"] is True
    finally:
        registrant.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["unconfirmed", "mailbox"])
async def test_uncertain_local_outcomes_are_not_cached(monkeypatch, state):
    from local_operator.mobile.peer_send import DeliveryOutcome

    registrant, _alias, _handle = await _start_peer()
    attempts = []

    async def uncertain(*args, **kwargs):
        attempts.append(True)
        return DeliveryOutcome(
            state, "uncertain", f"id-{len(attempts)}", "unknown", 1, "ack_lost", "live", "peer"
        )

    monkeypatch.setattr("local_operator.mobile.peer_send.deliver_peer_message_outcome", uncertain)
    context = _context(send_turn_id="uncertain-turn")
    try:
        for i in range(2):
            result = await execute_send(
                str(i),
                {"target": "peer-target", "message": "note"},
                None,
                None,
                context,
            )
            assert result.details is not None
            assert result.details["partial_result"] is True
        assert len(attempts) == 2
    finally:
        registrant.close()


@pytest.mark.asyncio
async def test_cached_send_does_not_rearm_patience(monkeypatch):
    registrant, _alias, handle = await _start_peer()
    armed = []

    async def arm(*args, **kwargs):
        armed.append(kwargs)
        return " (wait armed)"

    monkeypatch.setattr("local_operator.tools.builtin._arm_send_patience", arm)
    context = _context(send_turn_id="patience-turn")
    result = None
    try:
        for i in range(2):
            result = await execute_send(
                str(i),
                {"target": "peer-target", "message": "note", "patience": "5m"},
                None,
                None,
                context,
            )
            assert not result.is_error
        assert len(handle.calls) == len(armed) == 1
        assert result is not None
        assert "no new delivery, wake or patience wait" in result.text
    finally:
        registrant.close()


@pytest.mark.asyncio
async def test_mesh_uncertainty_and_model_control_are_never_suppressed(monkeypatch):
    calls = []
    _fake_mesh(
        monkeypatch, {"ok": False, "outcome": "lost", "session_id": "remote-id"}, rc=1, calls=calls
    )
    context = _context(send_turn_id="control-turn")
    for i in range(2):
        result = await execute_send(
            str(i),
            {"peer": PEER, "session": "remote-id", "message": "note"},
            None,
            None,
            context,
        )
        assert result.is_error
    assert len(calls) == 2
    switches = []

    async def switch(call_id, params, context):
        from local_operator.tools.builtin import _text

        switches.append(params.model)
        return _text(call_id, "send", "model applied")

    monkeypatch.setattr("local_operator.tools.builtin._execute_send_model", switch)
    for i in range(2):
        await execute_send(
            str(i),
            {"session": "local-id", "model": "provider/model"},
            None,
            None,
            context,
        )
    assert len(switches) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["unknown-sender", "oversized-entry", "capacity"])
async def test_confirmed_receipt_cache_bounds_fail_open(monkeypatch, kind):
    registrant, _alias, handle = await _start_peer()
    context = _context(
        send_turn_id="bounded-turn", session_id="" if kind == "unknown-sender" else "sender"
    )
    monkeypatch.setattr(
        "local_operator.tools.builtin._CONFIRMED_SEND_CACHE_MAX_ENTRIES", 2, raising=False
    )
    body = "x" * 16384 if kind == "oversized-entry" else "note"
    try:
        if kind == "capacity":
            for i in range(3):
                result = await execute_send(
                    str(i), {"target": "peer-target", "message": f"note-{i}"}, None, None, context
                )
                assert not result.is_error
            assert len(context.confirmed_send_receipts) == 2
            result = await execute_send(
                "again", {"target": "peer-target", "message": "note-2"}, None, None, context
            )
            assert not result.is_error and len(handle.calls) == 4
        else:
            for i in range(2):
                result = await execute_send(
                    str(i), {"target": "peer-target", "message": body}, None, None, context
                )
                assert not result.is_error
            assert not context.confirmed_send_receipts
            assert len(handle.calls) == 2
    finally:
        registrant.close()


async def _last_peer_call(handle: _DetailHandle) -> dict[str, Any]:
    name, args, kwargs = handle.calls[-1]
    assert name == "receive_peer_message"
    return {"text": args[0], **kwargs}


@pytest.mark.asyncio
async def test_default_wake_true_sends_a_waking_mailbox_frame() -> None:
    registrant, alias, handle = await _start_peer()
    try:
        result = await execute_send(
            "t1",
            {"target": "peer-target", "message": "gates are green"},
            None,
            None,
            _context(),
        )
        assert result.is_error is False
        call = await _last_peer_call(handle)
        assert call["text"] == "gates are green"
        assert call["mode"] == "mailbox"
        # wake defaults ON: an idle peer is driven to respond right away.
        assert call["wake"] is True
        assert "delivered and woke the session" in result.text
        assert "peer-target" in result.text
        assert f"pid {alias.pid}" in result.text
    finally:
        registrant.close()


@pytest.mark.asyncio
async def test_wake_false_is_the_quiet_mailbox_drop() -> None:
    registrant, _alias, handle = await _start_peer()
    try:
        result = await execute_send(
            "t2",
            {"target": "peer-target", "message": "fold this in later", "wake": False},
            None,
            None,
            _context(),
        )
        assert result.is_error is False
        call = await _last_peer_call(handle)
        assert call["mode"] == "mailbox"
        assert call["wake"] is False
        assert "delivered to the mailbox" in result.text
    finally:
        registrant.close()


@pytest.mark.asyncio
async def test_now_true_steers_mid_turn() -> None:
    registrant, _alias, handle = await _start_peer()
    try:
        result = await execute_send(
            "t3",
            {"target": "peer-target", "message": "hold off, schema changed", "now": True},
            None,
            None,
            _context(),
        )
        assert result.is_error is False
        call = await _last_peer_call(handle)
        assert call["mode"] == "steer"
        assert "delivered mid-turn (steered)" in result.text
    finally:
        registrant.close()


@pytest.mark.asyncio
async def test_sender_identity_carries_this_sessions_registry_record() -> None:
    """The tool runs INSIDE the sender process, so its identity comes from the
    registry record under ``os.getpid()`` (the registrant's own record here) —
    NOT ``os.getppid()`` as the CLI child does. The peer's inbound indicator
    reads these fields to name the sender."""
    registrant, _alias, handle = await _start_peer()
    try:
        await execute_send(
            "t4",
            {"target": "peer-target", "message": "who are you"},
            None,
            None,
            _context(),
        )
        call = await _last_peer_call(handle)
        sender = cast("dict[str, Any]", call["sender"])
        assert sender["pid"] == os.getpid()
        # Copied from this process's registry record (the registrant's).
        assert sender["conversation_name"] == "fake"
        assert sender["session_id"] == "s1"
        assert sender["model_label"] == "test/model"
    finally:
        registrant.close()


@pytest.mark.asyncio
async def test_sender_identity_falls_back_to_the_tool_context(monkeypatch) -> None:
    """When no registry record names this process, the sender still carries the
    pid plus the ToolContext's session identity, so the peer can label the card."""
    registrant, _alias, handle = await _start_peer()
    try:
        # The identity lookup finds nothing under this process's pid, so the
        # tool must backfill from the ToolContext. Patched at the module level
        # the function-local import reads at call time; target resolution above
        # it still runs against the real registry.
        import local_operator.mobile.peer_send as peer_send_mod

        monkeypatch.setattr(peer_send_mod, "peer_sender_identity", lambda pid: {"pid": pid})
        result = await execute_send(
            "t5",
            {"target": "peer-target", "message": "identity check"},
            None,
            None,
            _context(),
        )
        assert result.is_error is False
        call = await _last_peer_call(handle)
        sender = cast("dict[str, Any]", call["sender"])
        assert sender["pid"] == os.getpid()
        assert sender["session_id"] == "sender-session"
        assert sender["conversation_name"] == "sender session"
    finally:
        registrant.close()


@pytest.mark.asyncio
async def test_self_send_is_refused_before_any_dial() -> None:
    """Targeting the registrant's OWN record (pid = this process) is a session
    messaging itself; the tool refuses before opening a connection."""
    registrant, _alias, handle = await _start_peer()
    try:
        # The registrant's record is named by its FakeHandle projection ("fake").
        result = await execute_send(
            "t6",
            {"target": "fake", "message": "note to self"},
            None,
            None,
            _context(),
        )
        assert result.is_error is True
        assert "this session" in result.text
        # No delivery was attempted.
        assert not any(name == "receive_peer_message" for name, _a, _k in handle.calls)
    finally:
        registrant.close()


@pytest.mark.asyncio
async def test_ambiguous_target_returns_candidates_and_asks_for_a_pid() -> None:
    # Two live records sharing a substring: resolution is ambiguous and the tool
    # must list the candidates rather than guess. No socket is needed — the error
    # precedes any dial.
    for index, pid in enumerate((os.getppid(), 1)):
        registry.publish(
            registry.SessionRecord(
                pid=pid,
                kind="tui",
                session_id=f"multi-{index}",
                conversation_name=f"multi session {index}",
                cwd="/tmp",
                model_label="test/model",
                control_port=9,  # never dialed: disambiguation fires first
                control_key="k",
                # Working sessions: ``started`` defaults False and would make
                # these broadcast-invisible without it.
                started=True,
            )
        )
    result = await execute_send(
        "t7",
        {"target": "multi session", "message": "which one?"},
        None,
        None,
        _context(),
    )
    assert result.is_error is True
    assert "2 sessions match" in result.text
    assert "retry with pid=<n>" in result.text
    assert "multi session 0" in result.text
    assert "multi session 1" in result.text
    # Review round 1, BLOCKER-2: the minimal edit a model makes to its previous
    # call is to KEEP `target` and add `pid`, which the conflict rule now
    # refuses. The instruction must name the removal, or it teaches the error.
    assert "drop `target`" in result.text
    assert "passing both is refused" in result.text


@pytest.mark.asyncio
async def test_no_matching_target_is_a_clean_error() -> None:
    result = await execute_send(
        "t8",
        {"target": "no-such-session-anywhere", "message": "hello?"},
        None,
        None,
        _context(),
    )
    assert result.is_error is True
    # The send now searches BOTH the live registry and the stored session store
    # before refusing, and the error says so rather than implying only the live
    # fleet was checked.
    assert "searched live and stored sessions" in result.text


@pytest.mark.asyncio
async def test_empty_message_is_refused() -> None:
    registrant, _alias, handle = await _start_peer()
    try:
        result = await execute_send(
            "t9",
            {"target": "peer-target", "message": "   "},
            None,
            None,
            _context(),
        )
        assert result.is_error is True
        assert "empty" in result.text
        assert not any(name == "receive_peer_message" for name, _a, _k in handle.calls)
    finally:
        registrant.close()


@pytest.mark.asyncio
async def test_concurrent_sends_to_one_peer_all_report_delivery() -> None:
    """Regression for the delivery-receipt false negative (review round 1).

    ``send_peer_message`` dials DAEMON-class, and a registrant admits at most one
    daemon connection — a new daemon dial evicts the existing one. Under
    ``concurrency="shared"`` two sends in one batch therefore raced: the earlier
    sender's socket was torn down while it awaited its ack, so it raised
    ConnectionError and reported "could not deliver" for a message the peer had
    already received and processed. Measured before the fix: 3 concurrent sends
    -> 2 ConnectionErrors, 3/3 actually delivered.

    The tool is declared ``exclusive``, which is what serialises a batch. This
    test pins BOTH halves: the declaration (a future edit back to "shared"
    fails here) and the delivered-and-acked behaviour when the calls are run in
    the serial order the loop guarantees.
    """
    from local_operator.harness.types import ToolContext as _Ctx
    from local_operator.tools.builtin import build_send_tool

    tool = build_send_tool(_Ctx())
    assert tool is not None
    # The declaration IS the fix: the loop serialises exclusive tools, so the
    # eviction race cannot be entered in the first place.
    assert tool.concurrency == "exclusive"

    registrant, _alias, handle = await _start_peer()
    try:
        results = []
        for index in range(3):
            results.append(
                await execute_send(
                    f"c{index}",
                    {"target": "peer-target", "message": f"batch {index}"},
                    None,
                    None,
                    _context(),
                )
            )
        # Every call reports success, and every message reached the peer: no
        # sender is told a delivered message failed.
        assert [r.is_error for r in results] == [False, False, False]
        delivered = [args[0] for name, args, _k in handle.calls if name == "receive_peer_message"]
        assert delivered == ["batch 0", "batch 1", "batch 2"]
    finally:
        registrant.close()


@pytest.mark.asyncio
async def test_a_lost_ack_is_not_reported_as_a_failed_delivery(monkeypatch) -> None:
    """The receive side commits BEFORE it acks, so a dropped socket or an ack
    timeout can mean "delivered, receipt lost". Claiming "could not deliver"
    there asserts a non-delivery this side cannot know, and a model that
    believes it retries and duplicates the message (review round 1, MINOR-3).

    Since the delivery states landed, a transport failure has ONE honest answer
    and it is a state, not a sentence: ``unconfirmed``, ``is_error=False``, the
    amber ``partial_result`` flag, and the ``delivery`` payload a renderer reads
    instead of sniffing the prose.
    """
    registrant, _alias, _handle = await _start_peer()
    try:
        import local_operator.mobile.peer_client as peer_client_mod

        async def _boom(*args, **kwargs):
            raise ConnectionError("session closed the connection before acking")

        monkeypatch.setattr(peer_client_mod, "send_peer_message", _boom)
        result = await execute_send(
            "lost",
            {"target": "peer-target", "message": "did this land?"},
            None,
            None,
            _context(),
        )
        assert result.is_error is False
        assert result.details is not None
        assert result.details["delivery"]["state"] == "unconfirmed"
        assert result.details["delivery"]["cause"] == "no_answer"
        assert result.details["delivery"]["route"] == "live"
        assert result.details["partial_result"] is True
        assert "delivery unconfirmed" in result.text
        assert "may still arrive" in result.text
        # The confident claim must NOT appear on this arm, and the text has to
        # carry the id a human would quote plus the retry advice.
        assert "could not deliver" not in result.text
        assert result.details["delivery"]["message_id"] in result.text
        assert "retry" in result.text or "resending" in result.text
    finally:
        registrant.close()


@pytest.mark.asyncio
async def test_a_timed_out_dial_is_an_unconfirmed_delivery(monkeypatch) -> None:
    """A read deadline expiring is not a failed delivery, on the timeout arm.

    The reproduced case is a real child server whose loop was blocked for 0.7 s:
    the sender's 0.2 s deadline expired, and the receiver recorded the delivered
    steer the moment its loop came back. Reporting that as a failure is the
    defect the delivery states exist to remove, so the tool answers with
    ``unconfirmed`` — not an error — and the text forbids exactly the retry that
    would duplicate a message which may already be queued in the owner's buffer.

    R4's other half is asserted below: against a receiver that does NOT advertise
    ``peer-message-id-v1`` the dial is attempted ONCE. A retry is only safe when
    the receiver can dedupe the id (see ``peer_send``'s capability gate).
    """
    registrant, _alias, _handle = await _start_peer()
    dials: list[dict[str, Any]] = []
    try:
        import local_operator.mobile.peer_client as peer_client_mod

        async def _timeout(*args, **kwargs):
            dials.append(kwargs)
            raise TimeoutError

        monkeypatch.setattr(peer_client_mod, "send_peer_message", _timeout)
        result = await execute_send(
            "slow",
            {"target": "peer-target", "message": "did this land?"},
            None,
            None,
            _context(),
        )
        assert result.is_error is False
        assert result.details is not None
        assert result.details["delivery"]["state"] == "unconfirmed"
        assert result.details["partial_result"] is True
        assert "delivery unconfirmed" in result.text
        assert "may still arrive" in result.text
        # Neither confident claim: not "could not deliver", and nothing that
        # invites an automatic retry of a steer that may already have landed.
        assert "could not deliver" not in result.text
        assert len(dials) == 1, dials
    finally:
        registrant.close()


@pytest.mark.asyncio
async def test_a_protocol_refusal_still_says_it_did_not_deliver(monkeypatch) -> None:
    """A RuntimeError is the peer ANSWERING no (an older registrant, a handle
    that cannot receive): nothing was delivered, so the confident wording is
    correct and the model may safely retry elsewhere."""
    registrant, _alias, _handle = await _start_peer()
    try:
        import local_operator.mobile.peer_client as peer_client_mod

        async def _refuse(*args, **kwargs):
            raise RuntimeError("this session cannot receive peer messages")

        monkeypatch.setattr(peer_client_mod, "send_peer_message", _refuse)
        result = await execute_send(
            "refused",
            {"target": "peer-target", "message": "hello"},
            None,
            None,
            _context(),
        )
        assert result.is_error is True
        assert "could not deliver" in result.text
    finally:
        registrant.close()


@pytest.mark.asyncio
async def test_disambiguation_prints_the_parameter_syntax() -> None:
    """The reader is a model that must turn the line into an argument, so the
    candidates are written as ``pid=<n>`` (review round 1, MINOR-1)."""
    for index, pid in enumerate((os.getppid(), 1)):
        registry.publish(
            registry.SessionRecord(
                pid=pid,
                kind="tui",
                session_id=f"syntax-{index}",
                conversation_name=f"syntax session {index}",
                cwd="/tmp",
                model_label="test/model",
                control_port=9,
                control_key="k",
                started=True,
            )
        )
    result = await execute_send(
        "syntax",
        {"target": "syntax session", "message": "which?"},
        None,
        None,
        _context(),
    )
    assert result.is_error is True
    assert "pid=<n>" in result.text
    assert f"pid={os.getppid()}" in result.text


@pytest.mark.asyncio
async def test_addressing_by_pid_and_session_id() -> None:
    registrant, alias, handle = await _start_peer()
    try:
        by_pid = await execute_send(
            "t10",
            {"pid": alias.pid, "message": "by pid"},
            None,
            None,
            _context(),
        )
        assert by_pid.is_error is False
        by_session = await execute_send(
            "t11",
            {"session": alias.session_id, "message": "by session id"},
            None,
            None,
            _context(),
        )
        assert by_session.is_error is False
        assert len([c for c in handle.calls if c[0] == "receive_peer_message"]) == 2
    finally:
        registrant.close()


# -- the stored fallback's entry guard (review round 1) ----------------------
#
# BLOCKER-1 and MAJOR-1 both live in ONE decision: the stored fallback runs
# only when the live resolver said "no match anywhere". Every other
# no-record outcome — a conflicting target+selector pair, a unique match that
# is wedged — is a refusal about a live session the call DID reach, and
# round 1 delivered those to a stored session that merely shared the
# substring. Both tests fake ONLY the live resolver and put a REAL stored
# session on disk, so a regressed guard spools a real file and is caught.


def _plant_stored_session(monkeypatch, tmp_path, session_id: str, name: str) -> Path:
    """A real store row the fallback would find if its guard regresses.

    The transcript is what both the name scan and the activity clock read, so
    this is the store the picker would list — not a mock of it. The line is the
    writer's envelope (``type: message`` wrapping a ``payload``; the text nested
    in a ``content`` list): a bare ``{"role": ..., "text": ...}`` row yields an
    EMPTY name from the scan, which once made an earlier version of this
    fixture vacuous — the fallback found no name match, so a regressed guard
    passed the test anyway.
    """
    from local_operator.mobile import peer_send

    session_dir = tmp_path / "sessions" / session_id
    session_dir.mkdir(parents=True)
    entry = json.dumps(
        {
            "type": "message",
            "payload": {
                "role": "user",
                "content": [{"type": "text", "text": name}],
            },
        }
    )
    (session_dir / "transcript.jsonl").write_text(entry + "\n")
    monkeypatch.setattr(peer_send, "config_dir", lambda: tmp_path)
    return session_dir


@pytest.mark.asyncio
async def test_a_live_target_conflict_is_refused_not_stored_delivered(
    monkeypatch, tmp_path
) -> None:
    """BLOCKER-1: `target` + `pid` is a refusal, never a stored-session send."""
    from local_operator.mobile import peer_send

    _plant_stored_session(monkeypatch, tmp_path, "dead00000abc", "credential work")

    def _conflict(**_kwargs: Any) -> tuple[None, list[Any], str]:
        return (
            None,
            [],
            "pass either a target substring or an exact pid/session, not both — "
            "they name different sessions",
        )

    monkeypatch.setattr(peer_send, "resolve_peer_target", _conflict)
    result = await execute_send(
        "t12",
        {"target": "credential", "pid": 12345, "message": "hello", "wake": False},
        None,
        None,
        _context(),
    )
    assert result.is_error is True
    assert "not both" in result.text
    assert "searched live and stored" not in result.text
    # The refusal is the answer: nothing was spooled to the lookalike store row.
    assert not (tmp_path / "sessions" / "dead00000abc" / "inbox.jsonl").exists()


@pytest.mark.asyncio
async def test_a_wedged_unique_live_match_is_refused_not_stored_delivered(
    monkeypatch, tmp_path
) -> None:
    """MAJOR-1: a wedged live session is still THE session — no cold send."""
    from local_operator.mobile import peer_send

    _plant_stored_session(monkeypatch, tmp_path, "wedge0000abc", "credential work")

    def _wedged(**_kwargs: Any) -> tuple[None, list[Any], str]:
        return (
            None,
            [],
            "the only match for 'credential' has not reported for 4m (pid 4242), so a plain send "
            "will not dial it; it may report again on its own",
        )

    monkeypatch.setattr(peer_send, "resolve_peer_target", _wedged)
    result = await execute_send(
        "t13",
        {"target": "credential", "message": "hello", "wake": False},
        None,
        None,
        _context(),
    )
    assert result.is_error is True
    # The shared refusal wording (`peer_send._not_dialable`): the measured age
    # rather than the old "is not responding ... try again shortly", which
    # asserted a cause and a timetable the record cannot support.
    assert "has not reported for 4m" in result.text
    assert not (tmp_path / "sessions" / "wedge0000abc" / "inbox.jsonl").exists()


@pytest.mark.asyncio
async def test_a_withheld_stored_row_is_named_by_the_tool_path_too(monkeypatch, tmp_path) -> None:
    """F-10: the tool's half of F-4.

    ``builtin`` reads the stored resolver's refusal off its third element
    (``elif stored_error: error = stored_error``) rather than overwriting it
    with the composed two-search sentence. Only the CLI twin was pinned, so a
    regression here would have been visible only to a human typing ``lop
    send`` — nothing else in this file mentioned the withheld case at all.

    The stored row is real and really unengaged: its transcript holds a peer
    note and no message row, which is the state the incident produced.
    """
    from local_operator.mobile import peer_send

    sid = "quiet0000abc"
    session_dir = tmp_path / "sessions" / sid
    session_dir.mkdir(parents=True)
    (session_dir / "transcript.jsonl").write_text(
        json.dumps(
            {
                "id": "p1",
                "ts": 1,
                "type": "message",
                "payload": {
                    "kind": "custom",
                    "custom_type": "peer_message",
                    "attribution": "user",
                    "details": {"body": "a peer got here first"},
                },
            }
        )
        + "\n"
    )
    monkeypatch.setattr(peer_send, "config_dir", lambda: tmp_path)

    class _Row:
        id = sid
        name = "credential work"
        mtime = 0.0

    # The listing rule is the picker's, and this row is on it while its store
    # has no durable history — the only shape that reaches the withheld branch.
    monkeypatch.setattr(
        "local_operator.resume.recent_session_rows", lambda directory, limit=None: [_Row()]
    )
    monkeypatch.setattr(
        peer_send, "resolve_peer_target", lambda **_kwargs: (None, [], "no live session matches")
    )

    result = await execute_send(
        "t14",
        {"target": "credential", "message": "hello", "wake": False},
        None,
        None,
        _context(),
    )

    assert result.is_error is True
    assert "has not been engaged yet" in result.text, result.text
    assert f"session '{sid}'" in result.text, result.text
    assert "searched live and stored" not in result.text, result.text
    # Nothing was spooled to the row on the way to that answer.
    assert not (session_dir / "inbox.jsonl").exists()


@pytest.mark.asyncio
async def test_the_tool_receipt_reports_the_matches_a_name_send_skipped(monkeypatch) -> None:
    """D1 (design round 1), tool half: the model sees what a human sees.

    ``execute_send`` appends ``skipped_clause`` to the delivered line, so a
    name send that reached one recipient and passed over unengaged matches does
    not tell the model it was a clean success. The resolver's own half — that
    it collects those matches into ``skipped`` — is pinned in
    ``mobile/test_peer_send.py``; this pins the receipt plumbing, with a real
    delivery to a real registrant.
    """
    from local_operator.mobile import peer_send

    registrant, alias, _handle = await _start_peer("release cutter")
    try:

        def _resolve(**kwargs):
            skipped = kwargs["skipped"]
            assert skipped == []
            skipped.extend([object(), object()])
            return (alias, [], "")

        monkeypatch.setattr(peer_send, "resolve_peer_target", _resolve)
        result = await execute_send(
            "t15",
            {"target": "release", "message": "announce to every peer", "wake": False},
            None,
            None,
            _context(),
        )
        assert result.is_error is False
        assert result.text.startswith("→ release cutter"), result.text
        assert "delivered to the mailbox (will be read on the next turn)" in result.text
        assert "2 matches skipped (not engaged yet)" in result.text, result.text
    finally:
        registrant.close()


@pytest.mark.asyncio
async def test_an_exact_session_naming_a_live_composer_is_refused_live_not_cold(
    monkeypatch, tmp_path
) -> None:
    """Q8 on the tool path: the twin of the CLI pin.

    The cold lookup is gated on the live resolver's not-found form, so a live
    composer addressed by exact session gets the LIVE refusal and nothing is
    spooled. The store holds the same id with real history — a regressed gate
    would spool a note behind the live process and tell the model it was merely
    held.
    """
    from local_operator.mobile import peer_send

    sid = "composer0002"
    session_dir = _plant_stored_session(monkeypatch, tmp_path, sid, "credential work")
    record = registry.SessionRecord(
        pid=os.getppid(),
        kind="daemon",
        session_id=sid,
        conversation_name="",
        cwd="/tmp",
        model_label="test/model",
        control_port=1,
        control_key="k",
        started=False,
    )
    monkeypatch.setattr(peer_send.registry, "scan", lambda root=None: [(record, "live")])

    result = await execute_send(
        "t16",
        {"session": sid, "message": "note to a live composer", "wake": False},
        None,
        None,
        _context(),
    )

    assert result.is_error is True
    assert f"session '{sid}' has not been engaged yet" in result.text, result.text
    assert "its owner has to send a first message" in result.text, result.text
    assert "once someone opens it" not in result.text, result.text
    assert not (session_dir / "inbox.jsonl").exists()


@pytest.mark.asyncio
async def test_a_target_with_a_selector_never_spools_to_the_selector(monkeypatch, tmp_path) -> None:
    """NIT-4 (review round 4): the predicate closes BLOCKER-1's class here too.

    ``target`` plus ``session=`` names two things, so the resolver refuses. The
    Q8 gate is what stopped the tool then asking the store for ``session`` and
    spooling the note to it — a delivery to a recipient the call did not
    unambiguously name. The store holds that id WITH history, so a regressed
    predicate writes a file and is caught.
    """
    sid = "conflict0001"
    session_dir = _plant_stored_session(monkeypatch, tmp_path, sid, "credential work")

    result = await execute_send(
        "t17",
        {"target": "somebody", "session": sid, "message": "hi", "wake": False},
        None,
        None,
        _context(),
    )

    assert result.is_error is True
    assert "not both" in result.text, result.text
    assert "held for the next runtime" not in result.text, result.text
    assert not (session_dir / "inbox.jsonl").exists()


@pytest.mark.asyncio
async def test_an_amber_send_offers_the_notice_hook_and_a_clean_one_does_not(monkeypatch) -> None:
    """The tool's second-surface seam (design note B): the hook is offered the
    settled state, the message id and the target for the two amber states, and
    is NOT called for a delivery that went through — one row per unanswered
    send, never a row per send."""
    registrant, _alias, _handle = await _start_peer()
    calls: list[dict[str, Any]] = []

    async def _journal(**kwargs: Any) -> None:
        calls.append(kwargs)

    context = _context()
    context.journal_send_notice = _journal
    try:
        import local_operator.mobile.peer_client as peer_client_mod

        async def _timeout(*args, **kwargs):
            raise TimeoutError

        monkeypatch.setattr(peer_client_mod, "send_peer_message", _timeout)
        result = await execute_send(
            "slow", {"target": "peer-target", "message": "did this land?"}, None, None, context
        )
        assert result.is_error is False
        assert result.details is not None
        assert len(calls) == 1, calls
        call = calls[0]
        assert call["state"] == "unconfirmed"
        assert call["message_id"] == result.details["delivery"]["message_id"]
        assert call["message_id"].startswith("peer-")
        assert "peer-target" in call["target"]
        assert call["force"] is False
        assert "do not resend it" in call["text"] and call["message_id"] in call["text"]
        # THE ROW SPEAKS THE SHARED WORD, not the raw state token, and its next
        # step is the reader-neutral one every other surface now uses (design
        # round 2 D5 = UX round 2 U8 = QA round 2 Q1).
        from local_operator.mobile.peer_send import DELIVERY_STATE_WORDS

        assert DELIVERY_STATE_WORDS[call["state"]] in call["text"], call["text"]
        assert "is unconfirmed" not in call["text"], "the token, not the word"
        assert "sessions(op=" not in call["text"], call["text"]
        assert "check the target's transcript first" in call["text"], call["text"]

        # THE ABORTED CALL IS FILED REGARDLESS OF THE SETTING (round 1, MINOR-3,
        # now EXERCISED rather than described): the loop appends a COMPLETED
        # call's result before it consults the abort signal, but a call the abort
        # CANCELS is paired with a synthetic ``aborted`` result that carries
        # neither the id nor the cause — so for that one call the notice row is
        # the only durable record that a message may have landed.
        from local_operator.harness.types import AbortSignal

        calls.clear()
        aborted = AbortSignal()
        aborted.abort("operator stopped the turn")
        await execute_send(
            "aborted",
            {"target": "peer-target", "message": "did this land?"},
            aborted,
            None,
            context,
        )
        assert len(calls) == 1, calls
        assert calls[0]["force"] is True, "an aborted send is filed even with the key off"

        # A delivered send offers nothing: the result IS the receipt.
        calls.clear()

        async def _deliver(*args, **kwargs):
            return "delivered and woke the session"

        monkeypatch.setattr(peer_client_mod, "send_peer_message", _deliver)
        result = await execute_send(
            "ok", {"target": "peer-target", "message": "hello"}, None, None, context
        )
        assert result.is_error is False
        assert result.details is not None
        assert result.details["delivery"]["state"] == "delivered"
        assert calls == []
    finally:
        registrant.close()


@pytest.mark.asyncio
async def test_a_role_word_target_is_refused_and_delivers_nothing(tmp_path: Path) -> None:
    """A team role word is not an address on the tool surface either.

    The alias record below is a LIVE substring hit on the name
    "Article-search campaigns: manager", so ``target="manager"`` used to deliver
    to it SILENTLY. Now it is refused with the shared sentence, and the refusal
    must not read as a no-match — the tool enters the stored fallback on exactly
    that predicate and would spool the note to a stored namesake.
    """
    from local_operator.teams import TeamEditFields, TeamRegistry

    teams = TeamRegistry(tmp_path)
    teams.create_team(TeamEditFields(name="lopdev", manager="manager"))
    registrant, _alias, handle = await _start_peer("Article-search campaigns: manager")
    try:
        result = await execute_send(
            "t-role",
            {"target": "manager", "message": "digest"},
            None,
            None,
            _context(team_registry=teams),
        )
        assert result.is_error
        assert "is a team role (roles on: lopdev), not a session address" in result.text
        assert "no live session matches" not in result.text
        # Nothing was dialled: the wrong recipient is the whole defect.
        assert handle.calls == []
    finally:
        registrant.close()


@pytest.mark.asyncio
async def test_the_role_guard_is_disabled_without_a_registry() -> None:
    """A reduced host (``team_registry`` is None) keeps the old behaviour: a
    substring send still resolves. The guard may never refuse a legitimate name
    just because it could not read a teams tree."""
    registrant, _alias, handle = await _start_peer("manager of ops")
    try:
        result = await execute_send(
            "t-noreg",
            {"target": "manager", "message": "still works"},
            None,
            None,
            _context(),
        )
        assert result.is_error is False
        call = await _last_peer_call(handle)
        assert call["text"] == "still works"
    finally:
        registrant.close()


# ---------------------------------------------------------------------------
# PR-B: `peer` — a session on ANOTHER device (design §3B, §5, §8.1)
# ---------------------------------------------------------------------------

PEER = "cloud-node-1"


def _fake_mesh(
    monkeypatch: pytest.MonkeyPatch,
    payload: Any,
    *,
    rc: int = 0,
    calls: list[tuple[list[str], float]] | None = None,
) -> None:
    """Replace the ONE process boundary the mesh path has: the child call.

    The real delivery is `lop network sessions --peer P --send …`, so a double
    at ``_mesh_cli_json`` exercises every line of the tool's own logic — argv
    and bound included, because the fake receives what the tool spelled.
    """

    async def fake(argv: list[str], timeout: float, context: object | None = None):
        if calls is not None:
            calls.append((argv, timeout))
        return rc, payload, ""

    monkeypatch.setattr("local_operator.tools.builtin._mesh_cli_json", fake)


@pytest.mark.asyncio
async def test_peer_send_against_an_old_owner_renders_the_turn_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An owner too old for the mesh mailbox runs the send as a turn (the CLI's
    ``fallback: "prompt"``); the owner's reply is in the result and the receipt
    says it went as a turn."""
    calls: list[tuple[list[str], float]] = []
    _fake_mesh(
        monkeypatch,
        {
            "session_id": "s1",
            "peer": PEER,
            "verb": "send",
            "ok": True,
            "outcome": "finished",
            "reply": "done over there",
            "fallback": "prompt",
        },
        calls=calls,
    )
    result = await execute_send(
        "t1", {"peer": PEER, "target": "alpha", "message": "hello"}, None, None, _context()
    )
    assert not result.is_error, result.text
    assert "the turn finished" in result.text and "done over there" in result.text
    details = result.details or {}
    assert details["mode"] == "mesh" and details["reply"] == "done over there"
    assert details["outcome"] == "finished"
    assert "sent as a turn" in result.text
    # §3A's spelling, at the boundary: --json BEFORE the act, text after `--`,
    # and ``--mailbox`` (PR #3827 A1) — the tool always asks for the mailbox.
    assert calls == [
        (
            [
                "network",
                "sessions",
                "--json",
                "--peer",
                PEER,
                "--send",
                "alpha",
                "--mailbox",
                "--",
                "hello",
            ],
            600.0,
        )
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("given", "flags", "phrase"),
    [
        ({}, ["--mailbox"], "or wakes for it if idle"),
        ({"wake": False}, ["--mailbox", "--no-wake"], "quietly"),
        ({"now": True}, ["--mailbox", "--now"], "as a steer"),
    ],
)
async def test_a_peer_send_is_a_mailbox_delivery_with_wake_and_now(
    monkeypatch: pytest.MonkeyPatch, given: dict[str, Any], flags: list[str], phrase: str
) -> None:
    """PR #3827 A1: ``send peer=`` is local-send parity — a mailbox delivery whose
    ``wake``/``now`` reach the CLI as ``--no-wake``/``--now``, and whose success is
    the owner's mailbox admission, worded for the mode actually used."""
    calls: list[tuple[list[str], float]] = []
    mode = "steer" if given.get("now") else "mailbox"
    _fake_mesh(
        monkeypatch,
        {
            "session_id": "s1",
            "peer": PEER,
            "verb": "send",
            "ok": True,
            "outcome": "delivered",
            "delivery_path": "mailbox",
            "mode": mode,
            "wake": given.get("wake", True),
            "message_id": "peer-" + "a" * 32,
        },
        calls=calls,
    )
    result = await execute_send(
        "t", {"peer": PEER, "target": "alpha", "message": "hi", **given}, None, None, _context()
    )
    assert not result.is_error, result.text
    assert phrase in result.text, result.text
    assert (result.details or {})["outcome"] == "delivered"
    argv = calls[0][0]
    assert argv[argv.index("alpha") + 1 : argv.index("--")] == flags


@pytest.mark.asyncio
async def test_peer_send_addresses_by_exact_session_id_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`session` (an exact id there) is the same address `target` is, and reaches
    the CLI in the same slot — plus ``--queue``: only an exact id may be held for
    a peer that is not answering (``network/mailqueue.py``)."""
    calls: list[tuple[list[str], float]] = []
    _fake_mesh(
        monkeypatch,
        {
            "session_id": "abcdef012345",
            "peer": PEER,
            "verb": "send",
            "ok": True,
            "outcome": "finished",
            "reply": "ok",
        },
        calls=calls,
    )
    result = await execute_send(
        "t2", {"peer": PEER, "session": "abcdef012345", "message": "hello"}, None, None, _context()
    )
    assert not result.is_error
    assert calls[0][0] == [
        "network",
        "sessions",
        "--json",
        "--peer",
        PEER,
        "--send",
        "abcdef012345",
        "--mailbox",
        "--queue",
        "--",
        "hello",
    ]


@pytest.mark.asyncio
async def test_peer_send_refuses_the_local_only_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """§3B: `patience`/`model` act on THIS machine; beside `peer` they are
    refused — never dropped. (`wake`/`now` left the list with PR #3827 A1.)"""
    for given in ({"patience": "5m"}, {"model": "x/y"}):
        _fake_mesh(monkeypatch, {})  # must never be reached
        args: dict[str, Any] = {"peer": PEER, "target": "alpha", "message": "hi", **given}
        result = await execute_send("t", args, None, None, _context())
        assert result.is_error, given
        assert "local-only" in result.text, given
        assert "drop `patience`/`model`" in result.text, given


@pytest.mark.asyncio
async def test_peer_send_refuses_a_pid_a_double_address_and_a_missing_one() -> None:
    """A pid names a process HERE; two addresses name two sessions; none names
    nothing — each refused in words that say what to pass instead."""
    result = await execute_send(
        "t", {"peer": PEER, "pid": 4, "message": "hi"}, None, None, _context()
    )
    assert result.is_error and "`pid` names a process on THIS machine" in result.text

    result = await execute_send(
        "t", {"peer": PEER, "target": "a", "session": "b", "message": "hi"}, None, None, _context()
    )
    assert result.is_error and "exactly one" in result.text

    result = await execute_send("t", {"peer": PEER, "message": "hi"}, None, None, _context())
    assert result.is_error and "needs `target`" in result.text

    result = await execute_send("t", {"peer": PEER, "target": "a"}, None, None, _context())
    assert result.is_error and "needs `message`" in result.text


@pytest.mark.asyncio
async def test_an_admitted_peer_send_still_running_is_a_delivery_not_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`running` (turn path only: an old owner) is reported only once the owner's
    user row for our id exists — ADMITTED and still running when the CLI stopped
    waiting (the CLI exits 1 so a script never reads it as a reply). For the tool
    it is a delivery, so NOT an error. It still carries the outcome and the
    resume hint."""
    _fake_mesh(
        monkeypatch,
        {
            "session_id": "s1",
            "peer": PEER,
            "verb": "send",
            "ok": False,
            "outcome": "running",
            "code": "turn_running",
        },
        rc=1,
    )
    result = await execute_send(
        "t", {"peer": PEER, "target": "alpha", "message": "go"}, None, None, _context()
    )
    assert not result.is_error, result.text
    assert "still running it" in result.text and "lop --resume s1" in result.text
    assert (result.details or {})["outcome"] == "running"


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["queued", "failed", "lost"])
async def test_a_peer_send_that_did_not_run_or_failed_stays_an_error(
    monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    """The contrast to `running`: no turn ran, it failed, or nobody knows."""
    _fake_mesh(
        monkeypatch,
        {
            "session_id": "s1",
            "peer": PEER,
            "verb": "send",
            "ok": False,
            "outcome": outcome,
        },
        rc=1,
    )
    result = await execute_send(
        "t", {"peer": PEER, "target": "alpha", "message": "go"}, None, None, _context()
    )
    assert result.is_error
    assert (result.details or {})["outcome"] == outcome


@pytest.mark.asyncio
async def test_a_turn_parked_behind_a_busy_owner_is_an_error_not_a_delivery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #3827 A1: a turn-path wait that ended BEFORE the owner admitted it is
    parked in that runtime's prompt queue — not delivered, lost if it stops — so
    the tool says so and flags an error (the earlier revision called it success)."""
    _fake_mesh(
        monkeypatch,
        {
            "session_id": "s1",
            "peer": PEER,
            "verb": "send",
            "ok": False,
            "outcome": "queued",
            "code": "queued_behind_turn",
            "fallback": "prompt",
        },
        rc=1,
    )
    result = await execute_send(
        "t", {"peer": PEER, "target": "alpha", "message": "go"}, None, None, _context()
    )
    assert result.is_error
    assert "NOT delivered yet" in result.text and "queued behind its running turn" in result.text
    assert (result.details or {})["code"] == "queued_behind_turn"


@pytest.mark.asyncio
async def test_a_busy_owner_that_cannot_confirm_stays_a_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mailbox path's own non-delivery: an owner too busy to confirm admission
    is a ``session_unreachable`` refusal, relayed as an error — never a delivery."""
    _fake_mesh(
        monkeypatch,
        {
            "ok": False,
            "code": "session_unreachable",
            "message": "s1 on cloud-node-1 was too busy to confirm the message within 60s; "
            "it is not confirmed delivered — check before you retry",
        },
        rc=1,
    )
    result = await execute_send(
        "t", {"peer": PEER, "target": "alpha", "message": "go"}, None, None, _context()
    )
    assert result.is_error
    assert "too busy to confirm" in result.text


@pytest.mark.asyncio
async def test_a_family_refusal_comes_back_verbatim(monkeypatch: pytest.MonkeyPatch) -> None:
    """A refusal document (`{ok: false, code, message}`) is relayed as the
    sentence the CLI composed — no paraphrase, no guessed outcome."""
    message = (
        "cloud-node-1 does not hold 'ghost': `lop network sessions --peer cloud-node-1` "
        "lists what it does hold"
    )
    _fake_mesh(monkeypatch, {"ok": False, "code": "session_unknown", "message": message}, rc=1)
    result = await execute_send(
        "t", {"peer": PEER, "target": "ghost", "message": "hi"}, None, None, _context()
    )
    assert result.is_error and result.text == message


# ---------------------------------------------------------------------------
# the peer hint — a bare remote id names the peer that holds it
# ---------------------------------------------------------------------------
#
# The defect (operator-visible, Aida's acceptance run, 2026-10-06): ``send``
# called with a REMOTE session id and no ``peer`` answered "no session found
# with session id '<id>'" — the session exists, just on a peer, and the caller
# spent a turn concluding it did not. The refusal now becomes "`<id>` is held
# by <device> — pass `peer=<device>`" when the id is in a peer's catalogue.
#
# The arms below pin the whole policy: a warm cache answers with ZERO reads; a
# cold cache pays ONE bounded federated read; no relay record (no catalogue
# built) and an unreadable relay both leave the sentence byte for byte; an id
# the mesh does not hold is still "unknown"; a local success pays nothing; and
# every non-miss refusal — the conflict form, the wedged form — is untouched.


def _remote_peer_row(
    session_id: str = "ffff12345678",
    *,
    name: str = "remote work",
    device_id: str = "d_cloud_node_1",
    device_name: str = "cloud-node-1",
):
    """One peer-held row, shaped as the federated read builds them."""
    from local_operator.resume import SessionRow

    return SessionRow(
        session_id,
        1.0,
        name,
        locality="remote",
        owner_device=device_id,
        owner_device_name=device_name,
    )


def _poison_peer_reads(
    monkeypatch: pytest.MonkeyPatch, message: str, *, both: bool = False
) -> None:
    """Make peer-catalogue touches loud, so "no read" is measured.

    ``both`` also poisons the cache-only lookup, which the zero-read guards use
    so ANY touch fails the cell. The warm-cache cells leave the lookup live on
    purpose — it is the thing that must answer — and poison only the read.
    """
    from local_operator.session import peer_rows as peer_rows_mod

    def _forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError(message)

    monkeypatch.setattr(peer_rows_mod, "peer_session_rows", _forbidden)
    if both:
        monkeypatch.setattr(peer_rows_mod, "peer_session_row", _forbidden)


@pytest.mark.asyncio
async def test_a_bare_remote_id_routes_from_the_warm_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A row the last federated listing already reported costs no read at all:
    the cached holder answers, and the send is routed to it.

    The read is poisoned, so a cache-only hit is the ONLY way this can pass.
    """
    from local_operator.paths import config_dir
    from local_operator.session.peer_rows import clear_cache, seed_peer_row

    clear_cache()
    seed_peer_row(config_dir(), _remote_peer_row())
    _poison_peer_reads(
        monkeypatch, "a warm cache hit paid a listing read; the cached row must answer"
    )
    calls: list[tuple[list[str], float]] = []
    _fake_mesh(monkeypatch, dict(_ROUTED_PAYLOAD), calls=calls)

    result = await execute_send(
        "t", {"session": "ffff12345678", "message": "hi", "wake": False}, None, None, _context()
    )
    assert not result.is_error, result.text
    assert result.text.startswith("routed to cloud-node-1 (it holds `ffff12345678`)\n")
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# AUTO-ROUTING: an exact `session=` id with ONE remote holder is delivered there
# ---------------------------------------------------------------------------
#
# Parity with a local send (2026-11-13): the tool already KNEW the holder when
# it refused with "pass `peer=…`", so a remote coordinator spent a turn
# re-sending what it had already said. An exact `session=` id that exactly one
# peer holds is now delivered via that peer, and the receipt says so. Several
# holders stay refused with every candidate listed; `target=` is untouched.

_ROUTED_PAYLOAD = {
    "session_id": "ffff12345678",
    "peer": "d_cloud_node_1",
    "verb": "send",
    "ok": True,
    "outcome": "delivered",
    "delivered": True,
}


@pytest.mark.asyncio
async def test_an_exact_remote_id_routes_to_its_one_holder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`session=<id>` held by one known peer, no `peer` passed: delivered over
    the mesh to that device — addressed by its DEVICE ID, which a duplicated
    device name cannot make ambiguous — and the receipt names the device."""
    from local_operator.paths import config_dir
    from local_operator.session.peer_rows import clear_cache, seed_peer_row

    clear_cache()
    seed_peer_row(config_dir(), _remote_peer_row())
    calls: list[tuple[list[str], float]] = []
    _fake_mesh(monkeypatch, dict(_ROUTED_PAYLOAD), calls=calls)

    result = await execute_send(
        "t", {"session": "ffff12345678", "message": "hi", "wake": False}, None, None, _context()
    )
    assert not result.is_error, result.text
    assert result.text.startswith("routed to cloud-node-1 (it holds `ffff12345678`)\n")
    assert len(calls) == 1
    argv = calls[0][0]
    assert argv[argv.index("--peer") + 1] == "d_cloud_node_1"
    assert argv[argv.index("--send") + 1] == "ffff12345678"
    assert "--no-wake" in argv and argv[-1] == "hi"
    assert result.details is not None
    assert result.details["peer"] == "d_cloud_node_1"
    assert result.details["routed_to"] == "cloud-node-1"


@pytest.mark.asyncio
async def test_a_routed_send_the_peer_refuses_still_names_the_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refusal from the holder keeps the routing line, so the caller knows
    which device answered rather than reading it as a local refusal."""
    from local_operator.paths import config_dir
    from local_operator.session.peer_rows import clear_cache, seed_peer_row

    clear_cache()
    seed_peer_row(config_dir(), _remote_peer_row())
    _fake_mesh(
        monkeypatch,
        {"ok": False, "code": "session_unknown", "error": "ffff12345678 is gone"},
        rc=1,
    )

    result = await execute_send(
        "t", {"session": "ffff12345678", "message": "hi", "wake": False}, None, None, _context()
    )
    assert result.is_error
    assert result.text.startswith("routed to cloud-node-1 (it holds `ffff12345678`)\n")


@pytest.mark.asyncio
async def test_an_id_held_by_two_devices_is_refused_with_both_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ambiguity stays a refusal: two devices report the same id, nothing is
    sent, and both are listed by the `peer=` value that would pick each."""
    from local_operator.paths import config_dir
    from local_operator.session.peer_rows import clear_cache, seed_peer_row

    clear_cache()
    seed_peer_row(config_dir(), _remote_peer_row())
    seed_peer_row(
        config_dir(), _remote_peer_row(device_id="d_build_box_2", device_name="build-box")
    )
    calls: list[tuple[list[str], float]] = []
    _fake_mesh(monkeypatch, dict(_ROUTED_PAYLOAD), calls=calls)

    result = await execute_send(
        "t", {"session": "ffff12345678", "message": "hi", "wake": False}, None, None, _context()
    )
    assert result.is_error
    assert calls == [], "an ambiguous holder must never be dialled"
    assert result.text == (
        "`ffff12345678` is held by 2 devices — pass `peer=` with one of:\n"
        "  peer=d_cloud_node_1  (cloud-node-1)\n"
        "  peer=d_build_box_2  (build-box)"
    )


@pytest.mark.asyncio
async def test_a_full_id_target_is_not_auto_routed(monkeypatch: pytest.MonkeyPatch) -> None:
    """`target=` semantics are unchanged: even a full-id needle keeps the
    hint and dials nothing — auto-routing is the exact `session=` spelling's."""
    from local_operator.paths import config_dir
    from local_operator.session.peer_rows import clear_cache, seed_peer_row

    clear_cache()
    seed_peer_row(config_dir(), _remote_peer_row())
    calls: list[tuple[list[str], float]] = []
    _fake_mesh(monkeypatch, dict(_ROUTED_PAYLOAD), calls=calls)

    result = await execute_send(
        "t", {"target": "ffff12345678", "message": "hi", "wake": False}, None, None, _context()
    )
    assert result.is_error
    assert calls == []
    assert result.text == "`ffff12345678` is held by cloud-node-1 — pass `peer=cloud-node-1`"


def _federated_fakes(dials: list[str], *, rows):
    """A ``RelayPeerCatalog`` double counting every phase of one read.

    ``_read`` builds the catalogue once and calls ``peers()``/``rows()`` on it;
    the counter makes a second dial — or a skipped read — visible.
    """

    class _Facts:
        device_id = "d_cloud_node_1"
        name = "cloud-node-1"
        network_id = "n_1"
        reachable = True
        reason = ""

    class _Catalog:
        def __init__(self, root: Any = None) -> None:
            dials.append("built")

        def peers(self):  # noqa: ANN201
            dials.append("peers")
            return [_Facts()]

        def rows(self, device_id: str = ""):  # noqa: ANN201
            dials.append("rows")
            return list(rows)

    return _Catalog


@pytest.mark.asyncio
async def test_a_cold_cache_pays_one_bounded_read_then_routes_to_the_peer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a miss, ONE bounded federated read (the sidebar/CLI projection), and
    the send is routed to the device the read answered with. The phase count
    is the receipt: exactly one read."""
    from local_operator.network import projection
    from local_operator.network import store as net_store
    from local_operator.session.peer_rows import clear_cache

    clear_cache()
    monkeypatch.setattr(net_store, "find_own_relay", lambda root=None: object())

    class _Row:
        session_id = "ffff12345678"
        device_id = "d_cloud_node_1"
        conversation_name = "remote work"
        state = "idle"
        pending = None
        kind = "tui"
        started = 10.0

    dials: list[str] = []
    monkeypatch.setattr(projection, "RelayPeerCatalog", _federated_fakes(dials, rows=[_Row()]))
    calls: list[tuple[list[str], float]] = []
    _fake_mesh(monkeypatch, dict(_ROUTED_PAYLOAD), calls=calls)

    result = await execute_send(
        "t", {"session": "ffff12345678", "message": "hi", "wake": False}, None, None, _context()
    )
    assert not result.is_error, result.text
    assert result.text.startswith("routed to cloud-node-1 (it holds `ffff12345678`)\n")
    assert calls[0][0][calls[0][0].index("--peer") + 1] == "d_cloud_node_1"
    assert dials == ["built", "peers", "rows"], "the miss is ONE read, no more and no less"


@pytest.mark.asyncio
async def test_a_device_with_no_relay_keeps_the_resolver_sentence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The zero-peer property, measured on the call: no relay record means the
    record is looked for, NO catalogue is built, and the sentence does not
    move — every install outside a mesh stays byte-identical."""
    from local_operator.network import projection
    from local_operator.network import store as net_store
    from local_operator.session.peer_rows import clear_cache

    clear_cache()
    asked: list[str] = []

    def _find(root: Any = None) -> None:
        asked.append("asked")
        return None

    monkeypatch.setattr(net_store, "find_own_relay", _find)
    built: list[object] = []

    class _Spy:
        def __init__(self, root: Any = None) -> None:
            built.append(self)
            raise AssertionError("a device in no mesh must not build a projection reader")

    monkeypatch.setattr(projection, "RelayPeerCatalog", _Spy)

    result = await execute_send(
        "t", {"session": "ffff12345678", "message": "hi", "wake": False}, None, None, _context()
    )
    assert result.is_error
    assert result.text == "no session found with session id 'ffff12345678'"
    assert asked == ["asked"], "the relay record must be looked for, not assumed"
    assert built == [], "no catalogue may be built when there is no relay record"


@pytest.mark.asyncio
async def test_a_relay_that_cannot_answer_keeps_the_resolver_sentence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refused/timed-out/unreadable relay is an empty answer (``peer_rows``'s
    contract), not a new failure mode: the ORIGINAL refusal stands, and no
    exception escapes the tool."""
    from local_operator.network import projection
    from local_operator.network import store as net_store
    from local_operator.session.peer_rows import clear_cache

    clear_cache()
    monkeypatch.setattr(net_store, "find_own_relay", lambda root=None: object())

    class _Broken:
        def __init__(self, root: Any = None) -> None:
            pass

        def peers(self):  # noqa: ANN201
            raise RuntimeError("the relay went away")

        def rows(self, device_id: str = ""):  # noqa: ANN201
            raise RuntimeError("the relay went away")

    monkeypatch.setattr(projection, "RelayPeerCatalog", _Broken)

    result = await execute_send(
        "t", {"session": "ffff12345678", "message": "hi", "wake": False}, None, None, _context()
    )
    assert result.is_error
    assert result.text == "no session found with session id 'ffff12345678'"


@pytest.mark.asyncio
async def test_an_id_the_mesh_does_not_hold_keeps_the_resolver_sentence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A catalogue that ANSWERED without the id is still "unknown": the read is
    what tells the two apart, and the sentence is not replaced by a guess."""
    from local_operator.network import projection
    from local_operator.network import store as net_store
    from local_operator.session.peer_rows import clear_cache

    clear_cache()
    monkeypatch.setattr(net_store, "find_own_relay", lambda root=None: object())

    class _Row:
        session_id = "aaaa11112222"  # the mesh holds a DIFFERENT session
        device_id = "d_cloud_node_1"
        conversation_name = "someone else"
        state = "idle"
        pending = None
        kind = "tui"
        started = 10.0

    dials: list[str] = []
    monkeypatch.setattr(projection, "RelayPeerCatalog", _federated_fakes(dials, rows=[_Row()]))

    result = await execute_send(
        "t", {"session": "ffff12345678", "message": "hi", "wake": False}, None, None, _context()
    )
    assert result.is_error
    assert result.text == "no session found with session id 'ffff12345678'"
    assert dials == ["built", "peers", "rows"], "the read is the only way to learn 'unknown'"


@pytest.mark.asyncio
async def test_a_locally_resolved_send_pays_no_peer_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """THE ZERO-READ GUARD (the series' "resolution paid a listing read"
    discipline): a send that resolves and delivers HERE must not touch the peer
    catalogue at all — both catalogue entry points are poisoned, so any touch
    raises. The hint belongs to refusals, never to successes."""
    registrant, _alias, handle = await _start_peer()
    try:
        _poison_peer_reads(monkeypatch, "a local resolution paid a peer read", both=True)
        result = await execute_send(
            "t", {"target": "peer-target", "message": "gates are green"}, None, None, _context()
        )
        assert not result.is_error, result.text
        call = await _last_peer_call(handle)
        assert call["text"] == "gates are green"
        assert call["wake"] is True
    finally:
        registrant.close()


@pytest.mark.asyncio
async def test_a_conflicting_selector_pair_never_asks_the_peer_catalogue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hint's trigger is the exact-id MISS and nothing else: a refusal
    about an address this device DID resolve (a target+pid conflict) stays a
    local answer, with no peer read."""
    _poison_peer_reads(monkeypatch, "a conflict refusal asked the peer catalogue", both=True)
    result = await execute_send(
        "t",
        {"target": "credential", "pid": 12345, "message": "hello", "wake": False},
        None,
        None,
        _context(),
    )
    assert result.is_error is True
    assert "not both" in result.text


@pytest.mark.asyncio
async def test_a_wedged_match_never_asks_the_peer_catalogue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The wedged form is the other side of the same rule: the id was REACHED
    (a record exists, its owner did not answer), so the refusal stands and the
    peer catalogue is never consulted."""
    from local_operator.mobile import peer_send

    def _wedged(**_kwargs: Any) -> tuple[None, list[Any], str]:
        return (
            None,
            [],
            "the only match for 'credential' has not reported for 4m (pid 4242), so a "
            "plain send will not dial it; it may report again on its own",
        )

    monkeypatch.setattr(peer_send, "resolve_peer_target", _wedged)
    _poison_peer_reads(monkeypatch, "a wedged refusal asked the peer catalogue", both=True)
    result = await execute_send(
        "t", {"target": "credential", "message": "hello", "wake": False}, None, None, _context()
    )
    assert result.is_error is True
    assert "has not reported for 4m" in result.text


# ---------------------------------------------------------------------------
# the target= spelling of an exact-id miss (round-1 extend)
# ---------------------------------------------------------------------------
#
# The reviewer's round-1 finding, decision EXTEND: `target=<full remote id>`
# addresses the same session as `session=<id>`, so the miss must name the peer
# exactly as the session= spelling does. The hint stays ID-SPECIFIC — a
# name-shaped target keeps its sentence and pays no read — and the new trigger
# must not add reads anywhere except the existing miss path.


@pytest.mark.asyncio
async def test_a_full_id_target_names_the_peer_from_the_warm_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`target=<full remote id>` — the miss names the peer. Warm cache, read
    poisoned, so a cache-only hit is the only way this passes."""
    from local_operator.paths import config_dir
    from local_operator.session.peer_rows import clear_cache, seed_peer_row

    clear_cache()
    seed_peer_row(config_dir(), _remote_peer_row())
    _poison_peer_reads(
        monkeypatch, "a warm cache hit paid a listing read; the cached row must answer"
    )

    result = await execute_send(
        "t", {"target": "ffff12345678", "message": "hi", "wake": False}, None, None, _context()
    )
    assert result.is_error
    assert result.text == "`ffff12345678` is held by cloud-node-1 — pass `peer=cloud-node-1`"


@pytest.mark.asyncio
async def test_a_cold_cache_pays_one_bounded_read_for_a_full_id_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The target spelling pays the SAME one bounded read on a cold cache:
    exactly one read (counted at the catalogue), then the peer is named."""
    from local_operator.network import projection
    from local_operator.network import store as net_store
    from local_operator.session.peer_rows import clear_cache

    clear_cache()
    monkeypatch.setattr(net_store, "find_own_relay", lambda root=None: object())

    class _Row:
        session_id = "ffff12345678"
        device_id = "d_cloud_node_1"
        conversation_name = "remote work"
        state = "idle"
        pending = None
        kind = "tui"
        started = 10.0

    dials: list[str] = []
    monkeypatch.setattr(projection, "RelayPeerCatalog", _federated_fakes(dials, rows=[_Row()]))

    result = await execute_send(
        "t", {"target": "ffff12345678", "message": "hi", "wake": False}, None, None, _context()
    )
    assert result.is_error
    assert result.text == "`ffff12345678` is held by cloud-node-1 — pass `peer=cloud-node-1`"
    assert dials == ["built", "peers", "rows"], "the miss is ONE read, no more and no less"


@pytest.mark.asyncio
async def test_a_name_target_miss_pays_no_peer_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """CONTROL for the extension: the hint is id-specific. A name that matches
    nothing locally keeps the rewritten sentence and never touches the
    catalogue — both entry points are poisoned, so any lookup fails the cell."""
    _poison_peer_reads(monkeypatch, "a name target miss asked the peer catalogue", both=True)
    result = await execute_send(
        "t", {"target": "nothing-here", "message": "hi", "wake": False}, None, None, _context()
    )
    assert result.is_error
    assert result.text == "no session matches 'nothing-here' (searched live and stored sessions)"


@pytest.mark.asyncio
async def test_a_wedged_full_id_target_never_asks_the_peer_catalogue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tail gate: the needle IS a full id, but the refusal is about a
    record this device REACHED (the wedged form) — not the miss. The sentence
    stands and the catalogue is never consulted."""
    from local_operator.mobile import peer_send

    def _wedged(**_kwargs: Any) -> tuple[None, list[Any], str]:
        return (
            None,
            [],
            "target session ffff12345678 has not reported for 4m (pid 4242), so a "
            "plain send will not dial it; it may report again on its own",
        )

    monkeypatch.setattr(peer_send, "resolve_peer_target", _wedged)
    _poison_peer_reads(monkeypatch, "a wedged refusal asked the peer catalogue", both=True)
    result = await execute_send(
        "t", {"target": "ffff12345678", "message": "hello", "wake": False}, None, None, _context()
    )
    assert result.is_error is True
    assert "has not reported for 4m" in result.text


@pytest.mark.asyncio
async def test_a_locally_resolved_full_id_target_pays_no_peer_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ZERO-READ, the new trigger's success side: an id-shaped target that
    resolves and delivers HERE must not consult the catalogue first — both
    entry points are poisoned, so any 'is this id remote?' check raises."""
    registrant, alias, handle = await _start_peer()
    try:
        # A second addressable record, this one with a session id the shape
        # check accepts, so the resolution under test is the id tier.
        registry.publish(
            registry.SessionRecord(
                pid=os.getppid(),
                kind="tui",
                session_id="ffff12345678",
                conversation_name="id-addressed",
                cwd="/tmp",
                model_label="test/model",
                control_port=alias.control_port,
                control_key=alias.control_key,
                started=True,
            )
        )
        _poison_peer_reads(monkeypatch, "a local resolution paid a peer read", both=True)
        result = await execute_send(
            "t", {"target": "ffff12345678", "message": "id delivered"}, None, None, _context()
        )
        assert not result.is_error, result.text
        call = await _last_peer_call(handle)
        assert call["text"] == "id delivered"
    finally:
        registrant.close()


# ---------------------------------------------------------------------------
# a REMOTE pid — `send(pid=N)` for a pid `sessions` listed on another device
# ---------------------------------------------------------------------------
#
# Measured 2026-11-18: `send(pid=89338)` for a live session on a paired Mac
# answered "no session found with pid 89338", while `session='79bddc262663'`
# routed and delivered. Pids are device-local and recycle, so a local MISS is
# translated to a session id only when ONE live remote row reports the pid;
# that session rides the existing session-id route. Ambiguous and stale rows
# refuse; a local hit never reads the catalogue.

_REMOTE_PID = 89338


class _PidFacts:
    def __init__(self, device_id: str, name: str, reachable: bool = True) -> None:
        self.device_id = device_id
        self.name = name
        self.network_id = "n_1"
        self.reachable = reachable
        self.reason = "" if reachable else "asked, and it did not answer"


class _PidRow:
    def __init__(self, session_id: str, device_id: str, pid: int, state: str = "idle") -> None:
        self.session_id = session_id
        self.device_id = device_id
        self.device_name = ""
        self.pid = pid
        self.state = state
        self.conversation_name = "remote work"
        self.pending = None
        self.kind = "tui"
        self.started = 10.0
        self.busy = state == "busy"
        self.detached = False


def _pid_mesh(monkeypatch: pytest.MonkeyPatch, *, facts, rows, dials: list[str]) -> None:
    """A relay with one or more peer devices, counting every catalogue phase."""
    from local_operator.network import projection
    from local_operator.network import store as net_store
    from local_operator.session.peer_rows import clear_cache

    clear_cache()
    monkeypatch.setattr(net_store, "find_own_relay", lambda root=None: object())

    class _Catalog:
        def __init__(self, root: Any = None) -> None:
            dials.append("built")

        def peers(self):  # noqa: ANN201
            dials.append("peers")
            return list(facts)

        def rows(self, device_id: str = ""):  # noqa: ANN201
            dials.append("rows")
            return list(rows)

    monkeypatch.setattr(projection, "RelayPeerCatalog", _Catalog)


_MAC = _PidFacts("d_mac", "damians-MacBook-Pro")


@pytest.mark.asyncio
async def test_a_remote_pid_with_one_live_row_routes_by_its_session_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Base-red reproduction: on base this was "no session found with pid
    89338". Now the pid is translated to the ONE live session reporting it and
    delivered through the session-id route, and the receipt says so first."""
    dials: list[str] = []
    _pid_mesh(
        monkeypatch,
        facts=[_MAC],
        rows=[_PidRow("79bddc262663", "d_mac", _REMOTE_PID)],
        dials=dials,
    )
    calls: list[tuple[list[str], float]] = []
    payload = dict(_ROUTED_PAYLOAD, session_id="79bddc262663", peer="d_mac")
    _fake_mesh(monkeypatch, payload, calls=calls)

    result = await execute_send(
        "t", {"pid": _REMOTE_PID, "message": "hi", "wake": False}, None, None, _context()
    )
    assert not result.is_error, result.text
    lines = result.text.split("\n")
    assert lines[0] == (
        "pid 89338 is session 79bddc262663 on damians-MacBook-Pro; routed by session id"
    )
    assert lines[1] == "routed to damians-MacBook-Pro (it holds `79bddc262663`)"
    assert len(calls) == 1
    argv = calls[0][0]
    assert argv[argv.index("--peer") + 1] == "d_mac"
    assert argv[argv.index("--send") + 1] == "79bddc262663"
    assert result.details is not None
    assert result.details["routed_from_pid"] == _REMOTE_PID
    assert dials == ["built", "peers", "rows"], "ONE fresh read, no more"


@pytest.mark.asyncio
async def test_a_remote_pid_on_two_devices_is_refused_with_both_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pids recycle across devices: two live rows with one pid is ambiguity,
    refused with each session id and device, and nothing is delivered."""
    dials: list[str] = []
    linux = _PidFacts("d_linux", "node2")
    _pid_mesh(
        monkeypatch,
        facts=[_MAC, linux],
        rows=[
            _PidRow("79bddc262663", "d_mac", _REMOTE_PID),
            _PidRow("aaaabbbbcccc", "d_linux", _REMOTE_PID, state="busy"),
        ],
        dials=dials,
    )
    calls: list[tuple[list[str], float]] = []
    _fake_mesh(monkeypatch, dict(_ROUTED_PAYLOAD), calls=calls)

    result = await execute_send("t", {"pid": _REMOTE_PID, "message": "hi"}, None, None, _context())
    assert result.is_error
    assert calls == []
    assert result.text.startswith("no session found with pid 89338 on this device, and 2 sessions")
    assert "  session=79bddc262663  (79bddc262663 on damians-MacBook-Pro)" in result.text
    assert "  session=aaaabbbbcccc  (aaaabbbbcccc on node2)" in result.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("facts", "state", "reason"),
    [
        (
            [_PidFacts("d_mac", "damians-MacBook-Pro", reachable=False)],
            "idle",
            "its device did not answer this read",
        ),
        ([_MAC], "stored", "it is not running there"),
        ([_MAC], "wedged", "it is wedged there"),
        ([], "idle", "its device did not answer this read"),
    ],
    ids=["owner-offline", "stored-row", "wedged-row", "owner-missing"],
)
async def test_a_stale_remote_pid_row_is_refused_naming_the_session(
    monkeypatch: pytest.MonkeyPatch, facts: list[Any], state: str, reason: str
) -> None:
    """A row whose owner is not answering for it now is never routed: the
    refusal names the session id and why, and nothing is delivered."""
    dials: list[str] = []
    _pid_mesh(
        monkeypatch,
        facts=facts,
        rows=[_PidRow("79bddc262663", "d_mac", _REMOTE_PID, state=state)],
        dials=dials,
    )
    calls: list[tuple[list[str], float]] = []
    _fake_mesh(monkeypatch, dict(_ROUTED_PAYLOAD), calls=calls)

    result = await execute_send("t", {"pid": _REMOTE_PID, "message": "hi"}, None, None, _context())
    assert result.is_error
    assert calls == []
    assert result.text.startswith("no session found with pid 89338 on this device, and not routed:")
    assert "session 79bddc262663 on " in result.text
    assert f"reports pid 89338, but {reason}" in result.text
    assert "session=79bddc262663" in result.text


@pytest.mark.asyncio
async def test_a_pid_nobody_reports_says_pids_are_device_local(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero matches: still refused, keeping the resolver's prefix, and the
    sentence says pids are device-local and how to address a remote session."""
    dials: list[str] = []
    _pid_mesh(
        monkeypatch,
        facts=[_MAC],
        rows=[_PidRow("79bddc262663", "d_mac", 4242)],
        dials=dials,
    )
    calls: list[tuple[list[str], float]] = []
    _fake_mesh(monkeypatch, dict(_ROUTED_PAYLOAD), calls=calls)

    result = await execute_send("t", {"pid": _REMOTE_PID, "message": "hi"}, None, None, _context())
    assert result.is_error
    assert calls == []
    assert result.text.startswith("no session found with pid 89338 — pids are device-local")
    assert "session=<id>" in result.text


@pytest.mark.asyncio
async def test_a_local_pid_hit_never_reads_the_mesh_catalogue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Local wins: a pid this device holds is delivered locally, and the
    catalogue is never built — even when a remote row reports the SAME pid."""
    from local_operator.network import projection
    from local_operator.network import store as net_store

    monkeypatch.setattr(net_store, "find_own_relay", lambda root=None: object())

    class _Poison:
        def __init__(self, root: Any = None) -> None:
            raise AssertionError("a local pid hit must not read the mesh catalogue")

    monkeypatch.setattr(projection, "RelayPeerCatalog", _Poison)
    registrant, alias, handle = await _start_peer()
    try:
        result = await execute_send(
            "t", {"pid": alias.pid, "message": "by pid"}, None, None, _context()
        )
        assert result.is_error is False, result.text
        assert "routed" not in result.text
        assert len([c for c in handle.calls if c[0] == "receive_peer_message"]) == 1
    finally:
        registrant.close()
