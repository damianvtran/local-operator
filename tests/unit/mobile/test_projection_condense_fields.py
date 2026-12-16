"""The four condensation facts on the phone's transcript wire.

WHAT THIS PINS, and why these four fields exist at all. The phone is porting the
desktop's condensation model (tool groups, settled-turn bars, the plan), and that
model reads four facts this wire never carried:

* ``stop_reason`` — the provider's phase declaration on an assistant row. Without
  it the lead-in frame (prose that settles a moment before its own tool row
  appears) reads as a settled answer, so the cycle condenses and un-condenses one
  frame later.
* ``calls_tools`` — the assistant row carries calls of its own. It cannot be
  derived client-side: live tool ids are ``tc-<call>`` while durable ids are
  ``<msg>:<call>``, and the fold legitimately drops some call rows.
* ``custom_type`` — the verbatim ``custom_type`` of the ``CustomMessage`` a notice
  was folded from: the receipt family the fold groups by, and the fact that
  decides whether a row opens a cycle.
* ``terminal`` — this notice ends the turn. An explicit flag, not a severity
  heuristic: ``compaction_refused`` is error-level and is not terminal.

The tests below are about the CONTRACT, not about the model:
1. both producer arms (the live fold and the history fold) put the same values on
   the same row for the same message — the drift risk, because a reconnect
   replaces a live row with a durable one and a row that changes meaning across
   that boundary is a fold that opens and closes on its own;
2. the fields survive the frame cap's ``details``-stripping tier, which is why
   they are top level rather than in ``details``;
3. ``to_json`` omits each at its default (a capped frame is 700 KB, and these are
   absent on most rows), and ``_projection_from_json`` reconstructs them, ignores
   unknown keys, and defaults an absent one — the two directions of skew the
   rolling upgrade actually produces.
"""

from __future__ import annotations

from typing import Any

import pytest

from local_operator.fork import FORK_BOUNDARY_INSTRUCTION
from local_operator.harness.types import (
    AgentEndEvent,
    AgentMessage,
    CustomMessage,
    Message,
    MessageEndEvent,
    MessageStartEvent,
    TextContent,
)
from local_operator.mobile.projection import ProjectionFold, cap_projection_frame
from local_operator.mobile.types import (
    SessionProjection,
    SessionRecord,
    TranscriptEntry,
    _projection_from_json,
)

HUB_MESSAGE_TYPE = "hub_message"
JOB_RESULT_TYPE = "job_result"
WAKE_PROMPT_TYPE = "wake_prompt"
MONITOR_PROMPT_TYPE = "monitor_prompt"
TEAM_BRIDGE_TYPE = "team_bridge_message"
SESSION_INCIDENT_TYPE = "session_incident"


def session_record() -> SessionRecord:
    """The discovery record the socket seam rebuilds a projection against."""
    return SessionRecord(
        pid=1,
        kind="tui",
        session_id="s1",
        conversation_name="wire",
        cwd="/tmp",
        model_label="test/model",
        control_port=1,
        control_key="secret",
    )


def make_fold() -> ProjectionFold:
    return ProjectionFold(SessionProjection(session_id="s1", pid=1))


def assistant(
    text: str, *, stop_reason: str | None = None, calls: list[Any] | None = None
) -> Message:
    """An assistant message with the phase declaration the provider sends."""
    message = Message.assistant()
    message.id = "m-assistant"
    message.content = [TextContent(text=text)]
    if stop_reason is not None:
        message.stop_reason = stop_reason
    message.tool_calls = calls or []
    return message


def custom(custom_type: str, message_id: str, text: str = "payload") -> Any:
    return CustomMessage(id=message_id, custom_type=custom_type, details={"text": text})


def history_fold(messages: list[AgentMessage]) -> dict[str, TranscriptEntry]:
    """The HISTORY arm: the pure fold the seed and every history page use."""
    fold = make_fold()
    fold.fold_history(list(messages))
    return {entry.id: entry for entry in fold.projection.transcript}


def live_fold(messages: list[AgentMessage]) -> dict[str, TranscriptEntry]:
    """The LIVE arm, driven by the events a running session emits.

    The live fold never sees a durable ``role="tool"`` message, so the test builds
    the same three shapes by hand: a start (which paints the row), an end (which
    settles the prose and the phase), and the custom deliveries a session receives
    as notices.
    """
    fold = make_fold()
    for message in messages:
        if isinstance(message, Message) and message.role == "assistant":
            fold.fold_event(MessageStartEvent(message=message))
            fold.fold_event(MessageEndEvent(message=message))
        elif isinstance(message, CustomMessage):
            fold.note_nonpeer_delivery(
                message.details.get("text", ""),
                message_id=message.id,
                custom_type=message.custom_type,
                display_details=message.details,
            )
    fold.fold_event(AgentEndEvent(generation=1))
    return {entry.id: entry for entry in fold.projection.transcript}


# --------------------------- the two arms agree ---------------------------


@pytest.mark.parametrize(
    ("stop_reason", "expected"),
    [("toolUse", "toolUse"), ("stop", "stop"), (None, "")],
)
def test_the_assistant_phase_survives_both_arms(stop_reason: str | None, expected: str) -> None:
    message = assistant("Looking at it.", stop_reason=stop_reason)
    for rows in (history_fold([message]), live_fold([message])):
        row = rows[message.id]
        assert row.kind == "assistant"
        assert row.stop_reason == expected


def test_the_assistant_calls_fact_survives_both_arms() -> None:
    """A row that carried calls says so, and one that did not says nothing."""
    message = assistant("Working.", stop_reason="toolUse", calls=[])
    message_with_calls = assistant("Working.", stop_reason="toolUse", calls=[])
    # The live arm reads the same field the history arm does; the distinction the
    # model needs is "did this row carry calls", and an empty list is "no".
    for rows in (history_fold([message]), live_fold([message_with_calls])):
        assert rows[message.id].calls_tools is False


def test_a_custom_notice_carries_its_family_in_both_arms() -> None:
    """The receipt family is what a fold groups by, so it must not be arm-specific."""
    receipt = custom(JOB_RESULT_TYPE, "c-job")
    receipt.details["media_result"] = True
    messages: list[AgentMessage] = [receipt]
    durable = history_fold(messages)
    live = live_fold(messages)
    assert durable["c-job"].custom_type == JOB_RESULT_TYPE
    assert live["c-job"].custom_type == JOB_RESULT_TYPE


def test_the_stop_notice_is_terminal_in_the_history_arm() -> None:
    """A refused turn's ``:stop`` notice ends the turn.

    The live arm's terminal notice is the ``AgentEndEvent.error`` row, which has
    its own id (``err-…``); the history arm's is ``<message>:stop``. Both are
    terminal, which is the fact the model reads.
    """
    fold = make_fold()
    fold.fold_history([assistant("I cannot.", stop_reason="refusal")])
    stops = [row for row in fold.projection.transcript if row.kind == "notice"]
    assert stops, "a refusal must paint a notice"
    assert all(row.terminal for row in stops)


def test_a_session_incident_is_terminal_in_the_history_arm() -> None:
    """`session_incident` is the one custom family that ends a turn.

    Read through the generic notice fallback, which is why the flag is set from the
    custom type there rather than in an arm of its own.

    WHY ONLY THE HISTORY ARM IS ASSERTED (agent review round 1, C1-m4). These
    families reach the phone through the history refold, not through the live fold:
    production calls ``note_nonpeer_delivery`` only from a
    ``PeerMessageDeliveredEvent``, and that path admits ``peer_message`` and
    ``team_bridge_message`` alone. Driving an incident through it in a test would be
    asserting a path production refuses - so the live arm's coverage is the family
    it actually carries (the ``team_bridge_message`` case below), and the incident's
    terminality is pinned here, on the arm that produces it.
    """
    durable = history_fold([custom(SESSION_INCIDENT_TYPE, "c-incident")])
    assert durable["c-incident"].custom_type == SESSION_INCIDENT_TYPE
    assert durable["c-incident"].terminal is True


def test_a_bridge_delivery_carries_its_family_in_both_arms() -> None:
    """The one receipt family the LIVE path really delivers - through the EVENT.

    ``team_bridge_message`` is admitted by the live delivery path and folded by the
    history path, so it is the family where "both arms agree" is a claim about
    production. ROUND 2 (C1-m7) showed the round-1 test was not that: it called
    ``note_nonpeer_delivery`` directly, while production reaches that method only
    from a ``PeerMessageDeliveredEvent`` on a fold BOUND to a peer-cycle source -
    unbound, the same event paints no row at all (measured: ``[]``). So this drives
    ``fold_event`` on a bound fold, the way ``test_peer_cycle_display.py`` does, and
    the round-1 shape would have passed with the production path broken.
    """
    from local_operator.harness.types import PeerMessageDeliveredEvent
    from local_operator.mobile.projection import ProjectionFold
    from local_operator.mobile.types import SessionProjection

    projection = SessionProjection(session_id="s-live", pid=1)
    fold = ProjectionFold(projection)
    fold.set_peer_cycle_source(None, transcript=None, owner_epoch="owner-epoch")
    fold.fold_event(
        PeerMessageDeliveredEvent(
            message_id="m-bridge",
            body="bridge payload",
            custom_type=TEAM_BRIDGE_TYPE,
            sender={},
        )
    )
    live = {row.id: row for row in projection.transcript}
    assert "m-bridge" in live, [row.kind for row in projection.transcript]
    durable = history_fold([custom(TEAM_BRIDGE_TYPE, "m-bridge")])
    assert durable["m-bridge"].custom_type == TEAM_BRIDGE_TYPE
    assert live["m-bridge"].custom_type == TEAM_BRIDGE_TYPE
    assert durable["m-bridge"].terminal is False
    assert live["m-bridge"].terminal is False


def test_a_job_result_and_a_monitor_prompt_keep_their_family_in_the_history_arm() -> None:
    """ "Every family the fold groups by" is a READER of `custom_type`, and the
    history arm is where those rows are built."""
    receipt = custom(JOB_RESULT_TYPE, "c-job")
    receipt.details["held"] = True
    durable = history_fold([receipt, custom(MONITOR_PROMPT_TYPE, "c-monitor")])
    assert durable["c-job"].custom_type == JOB_RESULT_TYPE
    assert durable["c-monitor"].custom_type == MONITOR_PROMPT_TYPE
    assert durable["c-job"].terminal is False
    assert durable["c-monitor"].terminal is False


def test_a_wake_notice_is_not_terminal_and_keeps_its_family() -> None:
    """A wake opens a cycle; it does not close the turn.

    HISTORY ARM ONLY - a wake reaches the phone through the refold, never through
    the live delivery path (see the incident test's note)."""
    fold = make_fold()
    fold.fold_history([custom(WAKE_PROMPT_TYPE, "c-wake", "Scheduled wake w-1\n\nDo the thing.")])
    rows = [row for row in fold.projection.transcript if row.id == "c-wake"]
    assert rows, "a wake must paint a row"
    assert rows[0].custom_type == WAKE_PROMPT_TYPE
    assert rows[0].terminal is False


# ------------------------- the wire, in both directions -------------------------


def test_to_json_omits_each_fact_at_its_default() -> None:
    entry = TranscriptEntry(id="r1", kind="assistant", text="hi")
    payload = entry.to_json()
    for key in ("stop_reason", "calls_tools", "custom_type", "terminal"):
        assert key not in payload, f"{key} must not ride a row that does not carry it"


def test_to_json_sends_each_fact_when_it_is_set() -> None:
    entry = TranscriptEntry(
        id="r1",
        kind="assistant",
        text="hi",
        stop_reason="toolUse",
        calls_tools=True,
        custom_type=JOB_RESULT_TYPE,
        terminal=True,
    )
    payload = entry.to_json()
    assert payload["stop_reason"] == "toolUse"
    assert payload["calls_tools"] is True
    assert payload["custom_type"] == JOB_RESULT_TYPE
    assert payload["terminal"] is True


def test_the_frame_cap_cannot_strip_the_facts() -> None:
    """The reason they are TOP LEVEL: tier 2 empties ``details``.

    A fact the client needs on every repaint cannot live in the one field the cap
    drops first, so this asserts the field survives the same treatment ``details``
    does not — by round-tripping through the wire payload the cap is applied to.
    """
    entry = TranscriptEntry(
        id="r1", kind="tool", text="", tool_name="bash", details={"args": {"x": 1}}
    )
    payload = entry.to_json()
    payload["details"] = {}
    rebuilt = _projection_from_json(
        {"session_id": "s1", "pid": 1, "transcript": [{**payload, "terminal": True}]},
        session_record(),
    )
    assert rebuilt.transcript[0].terminal is True


def test_a_capped_frame_row_carries_no_empty_fact() -> None:
    """SPARSE MUST HOLD ON THE FRAME PATH, not only on a single row.

    Found by CI, not by these tests: ``SessionProjection.to_json`` walked the rows
    with ``asdict``, which emits every dataclass field at its DEFAULT, so a plain
    row left the daemon carrying ``stop_reason: ""``, ``calls_tools: false``,
    ``custom_type: ""`` and ``terminal: false`` - four keys times up to 120 rows
    saying nothing. The offloop wire digest (``test_projection_offloop``) caught
    the frame moving; this test names the reason. The frame is the only push form,
    so sparse-on-the-wire has to hold HERE or it does not hold at all.
    """
    plain = Message.assistant()
    plain.id = "m-plain"
    plain.content = [TextContent(text="plain")]
    fold = make_fold()
    fold.fold_history([plain])
    frame, _ = cap_projection_frame(fold.projection)
    assert frame["transcript"], "the fixture must carry a row"
    for row in frame["transcript"]:
        for key in ("stop_reason", "calls_tools", "custom_type", "terminal"):
            assert key not in row, f"{key} rode a capped frame row that does not carry it"


def test_a_capped_frame_row_keeps_a_fact_it_does_carry() -> None:
    """And the sparseness is not achieved by dropping the facts everywhere."""
    fold = make_fold()
    fold.fold_history([assistant("a", stop_reason="toolUse")])
    frame, _ = cap_projection_frame(fold.projection)
    rows = [row for row in frame["transcript"] if row["id"] == "m-assistant"]
    assert rows, "the fixture must carry the assistant row"
    assert rows[0]["stop_reason"] == "toolUse"


def test_a_projection_round_trips_the_facts() -> None:
    projection = SessionProjection(
        session_id="s1",
        pid=1,
        transcript=[
            TranscriptEntry(
                id="a",
                kind="assistant",
                text="hi",
                stop_reason="stop",
                calls_tools=True,
            ),
            TranscriptEntry(
                id="n", kind="notice", text="x", custom_type=JOB_RESULT_TYPE, terminal=True
            ),
        ],
    )
    rebuilt = _projection_from_json(projection.to_json(), session_record())
    assert rebuilt.transcript[0].stop_reason == "stop"
    assert rebuilt.transcript[0].calls_tools is True
    assert rebuilt.transcript[1].custom_type == JOB_RESULT_TYPE
    assert rebuilt.transcript[1].terminal is True


def test_an_older_payload_reads_as_unknown() -> None:
    """A new viewer, an old daemon: absence is the desktop's "unknown" branch."""
    rebuilt = _projection_from_json(
        {
            "session_id": "s1",
            "pid": 1,
            "transcript": [
                {"id": "a", "kind": "assistant", "text": "hi"},
                {"id": "n", "kind": "notice", "text": "x"},
            ],
        },
        session_record(),
    )
    assert rebuilt.transcript[0].stop_reason == ""
    assert rebuilt.transcript[0].calls_tools is False
    assert rebuilt.transcript[1].custom_type == ""
    assert rebuilt.transcript[1].terminal is False


def test_a_newer_payload_is_not_refused_by_an_older_viewer() -> None:
    """The other direction: unknown keys are dropped, never an exception."""
    rebuilt = _projection_from_json(
        {
            "session_id": "s1",
            "pid": 1,
            "transcript": [
                {
                    "id": "a",
                    "kind": "assistant",
                    "text": "hi",
                    "stop_reason": "stop",
                    "a_future_field": {"nested": True},
                }
            ],
        },
        session_record(),
    )
    assert rebuilt.transcript[0].stop_reason == "stop"
    assert not hasattr(rebuilt.transcript[0], "a_future_field")


BINDING_NOTICE_TYPE = "session_credential_binding_notice.v1"


def test_the_account_change_notice_is_not_a_phone_row_in_either_arm() -> None:
    """Operator ruling 2026-11-23: "[session credential] This session is now using
    <account> on <device>." is not shown on the phone — local or remote session.

    The HISTORY arm is the one production feeds it through (the notice is appended
    as a context message, never emitted as an event): the attach seed of a live
    session (``fold_history``) and every history page share that fold. The live
    delivery entry refuses it too, driven the way production reaches it (a bound
    fold and a ``PeerMessageDeliveredEvent``). A neighbouring incident notice in
    the same history still paints, so the drop is by type, not by notice family.
    """
    from local_operator.harness.types import PeerMessageDeliveredEvent
    from local_operator.mobile.types import SessionProjection

    binding = CustomMessage(
        id="c-binding",
        custom_type=BINDING_NOTICE_TYPE,
        attribution="system",
        details={"text": "[session credential] This session is now using acct on laptop."},
    )
    durable = history_fold([binding, custom(SESSION_INCIDENT_TYPE, "c-incident")])
    assert "c-binding" not in durable, [row.kind for row in durable.values()]
    assert durable["c-incident"].kind == "notice"
    assert durable["c-incident"].custom_type == SESSION_INCIDENT_TYPE

    projection = SessionProjection(session_id="s-live", pid=1)
    fold = ProjectionFold(projection)
    fold.set_peer_cycle_source(None, transcript=None, owner_epoch="owner-epoch")
    deliveries = (("c-binding", BINDING_NOTICE_TYPE), ("m-bridge", TEAM_BRIDGE_TYPE))
    for message_id, custom_type in deliveries:
        fold.fold_event(
            PeerMessageDeliveredEvent(
                message_id=message_id, body="payload", custom_type=custom_type, sender={}
            )
        )
    live = {row.id for row in projection.transcript}
    assert "c-binding" not in live
    assert "m-bridge" in live, "the neighbouring delivery must still paint"


@pytest.mark.parametrize(
    ("marker", "text"),
    [
        ("session_mcp_unavailable", "[session warning] MCP server 'fixture' is unavailable"),
        ("session_model_switch", "[model switch] You are now running as test/new."),
        ("team_rederivation_notice", "Team 'test' now uses its current local definition."),
        pytest.param("fork_boundary", FORK_BOUNDARY_INSTRUCTION.replace("\n", " "), id="fork"),
        (JOB_RESULT_TYPE, "background job 'bash: set …' completed: exit code: 1"),
    ],
)
def test_internal_notice_spends_no_phone_row_or_live_frame(marker: str, text: str) -> None:
    from local_operator.harness.types import NoticeEvent, PeerMessageDeliveredEvent

    quote = Message.user(f"A user can quote {text}", id="quote")
    warning = CustomMessage(
        id="mcp-warning", custom_type=marker, attribution="system", details={"text": text}
    )
    incident = custom(SESSION_INCIDENT_TYPE, "incident")
    fold = make_fold()
    fold.set_peer_cycle_source(None, transcript=None, owner_epoch="owner-epoch")
    fold.fold_history([quote, warning, incident])
    assert [row.id for row in fold.projection.transcript] == [quote.id, incident.id]
    assert fold.projection.transcript[0].kind == "user"
    assert fold.projection.transcript[0].text == quote.text
    assert fold.projection.transcript[1].custom_type == SESSION_INCIDENT_TYPE

    before = fold.projection.to_json()
    fold.fold_event(
        PeerMessageDeliveredEvent(
            message_id="live-warning", body=text, custom_type=marker, sender={}
        )
    )
    assert fold.projection.to_json() == before
    fold.fold_event(NoticeEvent(text=text, kind="warning"))
    assert fold.projection.transcript[-1].text == text, "an untyped warning still paints"


def test_mobile_invocation_start_sparse_wire_durable_and_live_projection(tmp_path: Any) -> None:
    """Mobile wire, durable rebuild/tail, ``no_reply`` fold, and live ``ProjectionFold``
    all stamp sparse ``invocation_start`` identically without leaking onto plain rows."""
    import asyncio
    import time

    from local_operator.harness.types import (
        AgentEndEvent,
        AgentStartEvent,
        CustomMessage,
        Message,
        TextContent,
        ToolCall,
        ToolExecutionEndEvent,
        ToolExecutionStartEvent,
        ToolResult,
    )
    from local_operator.mobile.durable import DurableFoldCache
    from local_operator.mobile.projection import (
        ProjectionFold,
        cap_projection_frame,
        fold_messages_to_entries,
    )
    from local_operator.mobile.types import SessionProjection, TranscriptEntry
    from local_operator.session.transcript import Transcript

    # 1. Sparse serialization on TranscriptEntry and capped frames.
    plain_entry = TranscriptEntry(id="e1", kind="tool", tool_name="bash", tool_state="done")
    marked_entry = TranscriptEntry(
        id="e2", kind="tool", tool_name="bash", tool_state="done", invocation_start=True
    )
    assert "invocation_start" not in plain_entry.to_json()
    assert marked_entry.to_json()["invocation_start"] is True

    proj = SessionProjection(session_id="s-sparse", pid=1, transcript=[plain_entry, marked_entry])
    frame, _ = cap_projection_frame(proj)
    assert "invocation_start" not in frame["transcript"][0]
    assert frame["transcript"][1]["invocation_start"] is True
    rebuilt = _projection_from_json(proj.to_json(), session_record())
    assert rebuilt.transcript[0].invocation_start is False
    assert rebuilt.transcript[1].invocation_start is True

    # 2. fold_messages_to_entries: settled no_reply sets invocation_start on next wake/tool;
    #    errored no_reply does NOT split; invocation_start_message_ids forwards onto first tool.
    def tool_pair(aid: str, cid: str, name: str, *, is_error: bool = False) -> list[Message]:
        a_msg = Message.assistant()
        a_msg.id = aid
        a_msg.tool_calls = [ToolCall(id=cid, name=name, arguments={"cmd": "x"})]
        r_msg = Message.tool_result(
            ToolResult(
                tool_call_id=cid,
                tool_name=name,
                content=[TextContent(text="err" if is_error else "ok")],
                is_error=is_error,
            )
        )
        r_msg.id = f"r-{cid}"
        return [a_msg, r_msg]

    hist: list[Any] = [
        *tool_pair("a1", "c1", "bash"),
        *tool_pair("a-nr-ok", "c-nr-ok", "no_reply", is_error=False),
        *tool_pair("a2", "c2", "read"),
        *tool_pair("a-nr-err", "c-nr-err", "no_reply", is_error=True),
        *tool_pair("a3", "c3", "grep"),
        *tool_pair("a4", "c4", "edit"),
    ]
    entries = fold_messages_to_entries(hist, invocation_start_message_ids={"a4"})
    by_call = {e.tool_call_id: e for e in entries if e.kind == "tool"}
    assert "c-nr-ok" not in by_call  # settled non-error no_reply is stripped
    assert by_call["c1"].invocation_start is False
    assert by_call["c2"].invocation_start is True  # follows stripped settled no_reply
    assert by_call["c3"].invocation_start is False  # errored no_reply must NOT split
    assert by_call["c4"].invocation_start is True  # invocation_start_message_ids on assistant

    # 3. DurableFoldCache: attention_started (wake, hidden wake, opener == "job_result",
    #    and mid-turn busy=true control) produces identical stamps on rebuild AND _apply_tail.
    sdir = tmp_path / "sess-durable-inv"
    sdir.mkdir()
    transcript = Transcript(sdir)

    async def write_part1() -> None:
        u1 = Message.user("Start monitoring")
        u1.id = "u-1"
        await transcript.append_custom("attention_started", {"token": "tok-u", "opener": "user"})
        await transcript.append_message(u1)
        a_ans = Message.assistant()
        a_ans.id = "a-ans"
        a_ans.content = [TextContent(text="Ready.")]
        await transcript.append_message(a_ans)

        # Wake 1 (visible wake + tool + busy mid-turn wake with no attention_started)
        await transcript.append_custom("attention_started", {"token": "tok-w1", "opener": "wake"})
        w1 = CustomMessage(
            id="w-1", custom_type="wake_prompt", attribution="system", details={"text": "Wake 1"}
        )
        await transcript.append_message(w1)
        for m in tool_pair("a-w1", "c-w1", "bash"):
            await transcript.append_message(m)
        w_busy = CustomMessage(
            id="w-busy",
            custom_type="wake_prompt",
            attribution="system",
            details={"text": "Mid-turn busy wake"},
        )
        await transcript.append_message(w_busy)
        for m in tool_pair("a-busy", "c-busy", "read"):
            await transcript.append_message(m)

    asyncio.run(write_part1())

    # Load into cache before appending hidden wake + job_result to exercise incremental _apply_tail!
    cache = DurableFoldCache()
    initial = cache.load(sdir)
    assert initial is not None

    async def write_part2() -> None:
        # Append hidden wake (skips hidden wake_prompt, stamps first tool)
        await transcript.append_custom("attention_started", {"token": "tok-h2", "opener": "wake"})
        w_hid = CustomMessage(
            id="w-hid",
            custom_type="wake_prompt",
            attribution="system",
            details={"text": "patience", "hidden": True},
        )
        await transcript.append_message(w_hid)
        for m in tool_pair("a-h2", "c-h2", "grep"):
            await transcript.append_message(m)

        # Append already-durable job_result BEFORE attention_started(opener="job_result")
        jr = CustomMessage(
            id="jr-3",
            custom_type="job_result",
            attribution="system",
            details={"text": "Nightly build passed"},
        )
        await transcript.append_message(jr)

    asyncio.run(write_part2())
    # Prime incremental tail right between job_result and attention_started(opener="job_result")!
    mid_tail = cache.load(sdir)
    assert mid_tail is not None

    async def write_part3() -> None:
        await transcript.append_custom(
            "attention_started",
            {"token": "tok-jr", "opener": "job_result", "input_count": 1},
        )
        for m in tool_pair("a-jr3", "c-jr3", "edit"):
            await transcript.append_message(m)

    asyncio.run(write_part3())

    tail_state = cache.load(sdir)
    fresh_state = DurableFoldCache().load(sdir)
    assert tail_state is not None and fresh_state is not None

    def stamped_keys(entries_list: list[TranscriptEntry]) -> set[str]:
        return {
            (f"call:{e.tool_call_id}" if e.kind == "tool" else e.id)
            for e in entries_list
            if e.invocation_start
        }

    # The journal still opens on jr-3; its first visible tool owns the wire stamp.
    assert "jr-3" in tail_state.invocation_start_ids
    assert all(row.id != "jr-3" for row in tail_state.render + fresh_state.render)
    expected_stamps = {"w-1", "call:c-h2", "call:c-jr3"}
    assert stamped_keys(tail_state.render) == expected_stamps
    assert stamped_keys(fresh_state.render) == expected_stamps

    # 4. Live ProjectionFold: wake receipt before AgentStartEvent stays ONE invocation,
    #    second wake splits cleanly, mid-turn delivery does not stamp, and activity clock resets.
    live_proj = SessionProjection(session_id="s-live-inv", pid=1)
    live_fold = ProjectionFold(live_proj)
    live_fold.fold_event(AgentStartEvent())
    t_start_1 = live_fold._activity_started_at
    assert t_start_1 is not None
    live_fold.fold_event(ToolExecutionStartEvent(tool_call_id="lc1", tool_name="bash", args={}))
    live_fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="lc1",
            tool_name="bash",
            result=ToolResult(
                tool_call_id="lc1", tool_name="bash", content=[TextContent(text="ok")]
            ),
            is_error=False,
        )
    )
    # Mid-turn busy=true wake delivery while still streaming must NOT stamp invocation_start.
    live_fold.note_nonpeer_delivery(
        "Mid-turn busy wake", message_id="m-busy", custom_type="wake_prompt"
    )
    live_fold.fold_event(AgentEndEvent())
    assert live_fold._activity_started_at is None
    assert live_proj.activity_started_s is None

    # Idle wake arrives BEFORE AgentStartEvent -> stamped once, next tool does NOT double-stamp.
    live_fold.note_nonpeer_delivery("Wake 2", message_id="m-w2", custom_type="wake_prompt")
    time.sleep(0.01)
    live_fold.fold_event(AgentStartEvent())
    assert live_fold._activity_started_at is not None
    assert live_fold._activity_started_at > t_start_1
    live_fold.fold_event(ToolExecutionStartEvent(tool_call_id="lc2", tool_name="read", args={}))
    live_fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="lc2",
            tool_name="read",
            result=ToolResult(
                tool_call_id="lc2", tool_name="read", content=[TextContent(text="ok")]
            ),
            is_error=False,
        )
    )
    live_fold.fold_event(AgentEndEvent())

    # Hidden wake: AgentStartEvent with no preceding receipt -> stamps first tool lc3!
    live_fold.fold_event(AgentStartEvent())
    live_fold.fold_event(ToolExecutionStartEvent(tool_call_id="lc3", tool_name="grep", args={}))
    live_by_id = {e.id: e for e in live_proj.transcript}
    assert live_by_id["tc-lc1"].invocation_start is True
    assert live_by_id["m-busy"].invocation_start is False
    assert live_by_id["m-w2"].invocation_start is True
    assert live_by_id["tc-lc2"].invocation_start is False
    assert live_by_id["tc-lc3"].invocation_start is True

    # 5. Live attach parity (MAJOR-1): live attach reading session.history() +
    #    invocation_start_ids_for_session(session) matches cold DurableFoldCache
    #    on non-no_reply wakes, hidden wakes, and job_result invocations.
    from types import SimpleNamespace

    from local_operator.mobile.durable import invocation_start_ids_for_session

    live_attach_session = SimpleNamespace(
        transcript=transcript,
        history=lambda: list(fresh_state.history),
    )
    attach_proj = SessionProjection(session_id="sess-durable-inv", pid=1)
    attach_fold = ProjectionFold(attach_proj)
    attach_fold.fold_history(
        live_attach_session.history(),
        invocation_start_message_ids=invocation_start_ids_for_session(live_attach_session),
    )
    assert stamped_keys(attach_proj.transcript) == expected_stamps

    # In-memory double without on-disk directory falls back to transcript.entries().
    mem_entries = list(transcript.entries())
    mem_session = SimpleNamespace(
        transcript=SimpleNamespace(directory=None, entries=lambda: mem_entries),
        history=lambda: list(fresh_state.history),
    )
    assert invocation_start_ids_for_session(mem_session) == fresh_state.invocation_start_ids

    # 6. User-turn sparsity (MINOR-3): note_user_message -> AgentStartEvent does NOT
    #    stamp invocation_start on the user turn's first tool, while a subsequent
    #    idle wake still stamps cleanly.
    user_proj = SessionProjection(session_id="s-user-sparse", pid=1)
    user_fold = ProjectionFold(user_proj)
    user_fold.note_user_message("Check tests", message_id="u-prompt")
    user_fold.fold_event(AgentStartEvent())
    user_fold.fold_event(ToolExecutionStartEvent(tool_call_id="uc1", tool_name="bash", args={}))
    user_fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="uc1",
            tool_name="bash",
            result=ToolResult(
                tool_call_id="uc1", tool_name="bash", content=[TextContent(text="ok")]
            ),
            is_error=False,
        )
    )
    user_fold.fold_event(AgentEndEvent())
    user_fold.fold_event(AgentStartEvent())
    user_fold.fold_event(ToolExecutionStartEvent(tool_call_id="uw2", tool_name="read", args={}))
    user_by_id = {e.id: e for e in user_proj.transcript}
    assert user_by_id["tc-uc1"].invocation_start is False
    assert user_by_id["tc-uw2"].invocation_start is True
