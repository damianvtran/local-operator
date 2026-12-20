"""The wire bound for an ``agent_end`` conversation frame.

``AgentEndEvent.messages`` is the turn's whole conversation, and every encoder
that turns an event into viewer bytes used to ship it unbounded — which is not
a storage-hygiene complaint on the path that matters. ``lop exec --json``
writes one NDJSON line per event, and an external supervisor reads that stream
with a ``bufio.Scanner`` bounded at 4 MiB, returning ``scanner.Err()`` as a RUN
FAILURE: five pasted screenshots measure a 4,667,340-byte line, so the run
dies. Measured on a 104-message / 50-tool-row conversation the frame is 531,082
bytes, 88.7% of it tool rows whose bytes already crossed during the turn as
``tool_execution_end`` events.

These tests assert on the LINE each real encoder emits, not on the helper in
isolation, because "the next transport bypasses the bound" is the failure mode
worth pinning: three encoders exist (NDJSON, SSE, the runtime socket), and one
of them not calling the bound is invisible from the helper's own tests.
"""

from __future__ import annotations

import asyncio
import copy
import io
import json
import queue
from contextlib import redirect_stdout
from typing import Any, cast

import pytest

from local_operator.harness import wire
from local_operator.harness.types import (
    AgentEndEvent,
    AgentEvent,
    AgentMessage,
    AgentToolUpdate,
    ImageContent,
    Message,
    NoticeEvent,
    TextContent,
    ToolCall,
    ToolResult,
    Usage,
)
from local_operator.headless_print import PrintRenderer, strip_provider_payload
from local_operator.mobile.tui_handle import TuiSessionHandle
from local_operator.server.utils.operator import AgentEventBridge
from local_operator.server.utils.sse import envelope, frame
from local_operator.session.protocol import SessionProtocol
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.session.transcript import (
    TRANSCRIPT_FILENAME,
    Transcript,
    read_transcript_page,
)

SESSION_ID = "sess-0123456789abcdef"
JOB_ID = "job-1"

#: The supervisor's own ceiling: ``scanner.Buffer(64*1024, 4*1024*1024)`` in
#: Minerva's ``adapters/lopcli/adapter.go``. Crossing it fails the whole run.
SUPERVISOR_LINE_MAX_BYTES = 4 * 1024 * 1024


def _lorem(n: int, seed: int = 0) -> str:
    unit = (
        "the quick brown fox jumps over the lazy dog 0123456789 "
        "def foo(bar): return bar.baz  # src/main.py\n"
    )
    return (unit * (n // len(unit) + 1))[:n]


def _conversation(rows: int = 50) -> list[AgentMessage]:
    """A 102-message turn when ``rows`` is 50: 1 user, 50 pairs, 1 closing turn."""
    msgs: list[AgentMessage] = [Message(role="user", content=[TextContent(text=_lorem(1_100))])]
    oversized = [72_000, 66_000, 51_000, 24_000, 21_000]
    sizes = (oversized + [7_000] * 5 + [1_500] * max(0, rows - len(oversized) - 5))[:rows]
    for i, chars in enumerate(sizes):
        call = ToolCall(
            id=f"call_{i:03d}",
            name=["Read", "Grep", "Bash", "Glob"][i % 4],
            arguments={"path": f"src/mod_{i:03d}.py"},
        )
        msgs.append(
            Message(
                role="assistant",
                content=[TextContent(text=_lorem(300))],
                tool_calls=[call],
                usage=Usage(input_tokens=18_000 + i, output_tokens=180 + i, context_tokens=19_000),
            )
        )
        msgs.append(
            Message.tool_result(
                ToolResult(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    content=[TextContent(text=_lorem(chars, seed=i))],
                    details={"path": f"src/mod_{i:03d}.py"},
                )
            )
        )
    msgs.append(Message(role="assistant", content=[TextContent(text=_lorem(700))]))
    return msgs


def _conversation_event(rows: int = 50) -> AgentEndEvent:
    return AgentEndEvent(messages=_conversation(rows), generation=831, context_tokens=214_000)


def _many_row_turn(rows: int, per_row: int, details_chars: int) -> AgentEndEvent:
    """A turn of ``rows`` tool rows, each ``per_row`` chars, each with bookkeeping.

    The shape that decides whether the budget holds on every encoder: past
    ``AGENT_END_PREVIEW_ROWS_MAX`` every row keeps a preview AND its
    ``provider_payload``, so a share measured against a frame that dropped that
    key is spent twice over (``wire._spendable_share`` states the measurement).
    """
    msgs: list[AgentMessage] = [Message(role="user", content=[TextContent(text="go")])]
    for i in range(rows):
        call = ToolCall(id=f"call_{i:05d}", name="Read", arguments={"path": f"src/f{i}.py"})
        msgs.append(
            Message(role="assistant", content=[TextContent(text="reading")], tool_calls=[call])
        )
        msgs.append(
            Message.tool_result(
                ToolResult(
                    tool_call_id=call.id,
                    tool_name="Read",
                    content=[TextContent(text="x" * per_row)],
                    details={"path": "d" * details_chars} if details_chars else {"p": "f"},
                )
            )
        )
    return AgentEndEvent(messages=msgs, generation=1)


def _small_event() -> AgentEndEvent:
    return AgentEndEvent(
        messages=[
            Message(role="user", content=[TextContent(text="hello")]),
            Message(
                role="assistant",
                content=[TextContent(text="hi")],
                tool_calls=[ToolCall(id="call_0", name="Read", arguments={"path": "a.py"})],
                usage=Usage(input_tokens=10, output_tokens=1),
            ),
            Message.tool_result(
                ToolResult(
                    tool_call_id="call_0",
                    tool_name="Read",
                    content=[TextContent(text="ok")],
                )
            ),
        ],
        generation=1,
    )


class _StubSession:
    """The minimum a renderer or a serving handle touches: an id and subscribe."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.handler: Any = None

    def subscribe(self, handler: Any) -> Any:
        self.handler = handler
        return lambda: None


def _ndjson_line(event: AgentEvent, *, session_id: str | None = SESSION_ID) -> bytes:
    """The NDJSON line ``lop exec --json`` writes, through the real renderer."""
    renderer = PrintRenderer(json_mode=True)
    # ``cast`` rather than a real session: the renderer touches only
    # ``subscribe`` and ``session_id``, and building a Session here would test
    # the session rather than the encoder (the same shape
    # ``tests/unit/tui/test_herdr_reporter.py`` uses for its fakes).
    renderer.attach(cast(SessionProtocol, _StubSession(session_id or "")))
    out = io.StringIO()
    with redirect_stdout(out):
        renderer.handle(event)
    return out.getvalue().encode("utf-8")


def _sse_payload(event: AgentEndEvent) -> dict[str, Any]:
    """The payload the SSE bridge hands the broker, before any framing."""
    captured: queue.Queue[Any] = queue.Queue()
    bridge = AgentEventBridge(status_queue=captured, job_id=JOB_ID, session_id=SESSION_ID)
    bridge.handle(event)
    payload = None
    while not captured.empty():
        kind, _job, body = captured.get()
        if kind == "agent_event":
            payload = body
    assert payload is not None, "the bridge published no agent_event"
    return cast("dict[str, Any]", payload)


def _sse_frame(event: AgentEndEvent) -> bytes:
    """The SSE frame the broker publishes, through the real bridge."""
    payload = _sse_payload(event)
    body = {key: value for key, value in payload.items() if key != "type"}
    body["job_id"] = JOB_ID
    return frame("agent.end", envelope("agent.end", body)).encode("utf-8")


def _tool_texts(payload: dict[str, Any]) -> list[str]:
    """Every tool row's text in a payload, in order."""
    return [
        "".join(
            block["text"]
            for block in (message.get("content") or [])
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        )
        for message in payload.get("messages") or []
        if isinstance(message, dict) and message.get("role") == "tool"
    ]


def _socket_payload(event: AgentEndEvent) -> dict[str, Any]:
    """The payload the runtime relay frames, through the real subscribe handler."""
    relayed: list[dict[str, Any]] = []
    handle = ServingSessionHandle.__new__(ServingSessionHandle)
    stub = _StubSession(SESSION_ID)
    handle._session = stub  # type: ignore[assignment]
    ServingSessionHandle.subscribe_events(handle, relayed.append)
    stub.handler(event)
    return relayed[0]


def _tui_socket_payload(event: AgentEndEvent) -> dict[str, Any]:
    """The same relay payload from the OTHER handle capability implementation.

    ``RuntimeServer`` relays whichever handle the host supplied, and the TUI's
    handle serialises events itself (``mobile/tui_handle.py``). A bound that
    only covered the serving handle would be bypassed by any TUI-owned session.
    """
    relayed: list[dict[str, Any]] = []
    handle = TuiSessionHandle.__new__(TuiSessionHandle)
    stub = _StubSession(SESSION_ID)
    handle._session = lambda: stub  # type: ignore[method-assign]
    TuiSessionHandle.subscribe_events(handle, relayed.append)
    stub.handler(event)
    return relayed[0]


def _size_of(payload: Any) -> int:
    return len(json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8"))


#: Examples for the minimal instance of each event class, keyed by FIELD name.
#: Kept here rather than inline so a new event type whose required field is
#: unfamiliar fails with a message naming the field instead of a stack trace.
#: The sweep demands a sample for every REQUIRED field of EVERY ``AgentEvent``
#: subclass, so a new event with a required ``delta`` -- the reasoning channel's
#: ``reasoning_delta`` is the first -- needs a line here or the whole sweep
#: reports itself incomplete (which is the sweep working as designed: the
#: alternative is a silently partial audit of the wire).
_FIELD_EXAMPLES: dict[str, Any] = {
    "message": Message(id="m1", role="assistant", content=[TextContent(text="hi")]),
    "result": ToolResult(tool_call_id="c1", tool_name="Read", content=[]),
    "partial_result": AgentToolUpdate(content=[TextContent(text="hi")]),
    "tool_call_id": "c1",
    "tool_name": "Read",
    "text": "hi",
    "delta": "tok",
    "body": "hi",
    "reason": "auto",
    "success": True,
    "attempt": 1,
    "error": "boom",
    "provider": "test",
    "model_id": "m",
    "job_id": "j1",
    "label": "l",
    "status": "ok",
    "progress": "50%",
    # ``SupplementProgressEvent`` (turn supplements, lane C0): the anchor is a final
    # assistant message id, ``job`` a 12-hex job id, ``state`` from its vocabulary.
    "anchor": "m1",
    "job": "3f9c1a7e5b20",
    "version": 1,
    "state": "queued",
    # ``ComputerTurnSettledEvent`` follows the latest negotiated HUD ACK.
    "turn_id": "ct-example",
    "generation": 1,
    "outcome": "complete",
    # ``ComputerWorkerEscalationEvent`` / ``ComputerWorkerEscalationResolvedEvent``:
    "escalation_id": "esc-1",
    "worker_id": "wrk-1",
    "session_id": SESSION_ID,
}


def _minimal_event(cls: type) -> Any:
    """The smallest valid instance of an event class, or ``None`` with a reason."""
    kwargs: dict[str, Any] = {}
    for name, field in cls.model_fields.items():
        if not field.is_required() or name == "type":
            continue
        if name not in _FIELD_EXAMPLES:
            return f"no example for required field {name!r}"
        kwargs[name] = _FIELD_EXAMPLES[name]
    try:
        return cls(**kwargs)
    except Exception as exc:  # noqa: BLE001 - the message is the point
        return str(exc)


def _agent_event_classes() -> list[type]:
    """Every concrete ``AgentEvent`` subclass the printer can be handed."""
    from local_operator.harness import types as harness_types

    return [
        value
        for value in vars(harness_types).values()
        if isinstance(value, type) and issubclass(value, AgentEvent) and value is not AgentEvent
        # ``vars`` also exposes the parametrised aliases (``AgentEvent[...]``).
        and "[" not in value.__name__
    ]


def test_every_emitted_line_carries_the_session_id() -> None:
    """The stamp is a per-LINE contract, so every line must carry it (Q1).

    External supervisors parse this stream line-by-line and statelessly (a
    per-line jq filter), so a line without the session id is unrecoverable for
    them — and the id is what lets them resume. The stamp used to be applied at
    the call site AFTER this function shaped the payload, which covered every
    event type; when it moved inside, the collapsed ``message_update`` early
    return skipped it, and ``message_update`` is the most frequent line on the
    stream. This test would have caught that: it drives the real renderer for
    EVERY event class in ``harness.types`` and asserts on the emitted line, not
    on the payload builder.
    """
    built: list[str] = []
    unbuildable: list[tuple[str, Any]] = []
    for cls in _agent_event_classes():
        event = _minimal_event(cls)
        if not isinstance(event, AgentEvent):
            unbuildable.append((cls.__name__, event))
            continue
        payload = json.loads(_ndjson_line(event))
        assert (
            payload.get("session_id") == SESSION_ID
        ), f"{cls.__name__} emitted a line with no session id: {sorted(payload)[:6]}"
        built.append(cls.__name__)

    assert not unbuildable, (
        "no minimal instance could be built for every event class, so the sweep "
        f"above is not complete: {unbuildable}"
    )
    # The sweep is only meaningful if it covers the classes that matter, and it
    # must fail loudly if a future refactor stops enumerating them.
    assert "MessageUpdateEvent" in built
    assert len(built) >= 20, f"only {len(built)} event classes were exercised"


def test_a_small_turn_is_returned_by_identity() -> None:
    """The common path must not get more expensive: no copy, no allocation."""
    payload = _small_event().model_dump(mode="json")
    assert wire.bound_agent_end_for_wire(payload, session_id=SESSION_ID) is payload


def test_a_frame_already_under_budget_is_the_dump_it_always_was() -> None:
    """A small turn's NDJSON line is byte-identical to the unbounded shape."""
    event = _small_event()
    line = _ndjson_line(event)
    dump = strip_provider_payload(event.model_dump(mode="json"))
    expected = json.dumps({**dump, "session_id": SESSION_ID}, ensure_ascii=False) + "\n"
    assert line.decode() == expected


def test_every_encoder_bounds_the_conversation_fixture() -> None:
    """The transports, each measured on the line/payload it emits."""
    event = _conversation_event()
    budget = wire.AGENT_END_FRAME_BUDGET_BYTES

    assert len(_ndjson_line(event)) <= budget
    sse = _sse_frame(event)
    # The SSE frame is the payload plus the transport's own envelope and framing.
    assert _size_of(_socket_payload(event)) <= budget
    assert _size_of(_tui_socket_payload(event)) <= budget
    assert len(sse) <= budget + 1024, f"SSE frame {len(sse)} bytes"


@pytest.mark.parametrize("details_chars", [0, 200])
def test_a_full_preview_window_is_bounded_on_every_encoder(details_chars: int) -> None:
    """100 rows, each keeping a preview AND its provider payload (review R1-1).

    This is the shape the budget did not hold on: every row past
    ``AGENT_END_PREVIEW_ROWS_MAX`` here is INSIDE the preview window, so every
    row keeps its ``provider_payload``, while the share measured its residual
    against a frame that had dropped the key. Measured on the previous
    revision: SSE and socket payloads of 267,626 B with no extra ``details`` and
    287,826 B with a 200-char one, against a 262,144 B budget — the NDJSON path
    is immune (``strip_provider_payload`` runs first) which is why only that
    path's line was asserted before.
    """
    budget = wire.AGENT_END_FRAME_BUDGET_BYTES
    event = _many_row_turn(
        rows=wire.AGENT_END_PREVIEW_ROWS_MAX, per_row=2_500, details_chars=details_chars
    )
    assert wire._frame_bytes(event.model_dump(mode="json")) > budget  # the bound really runs

    assert len(_ndjson_line(event)) <= budget
    assert _size_of(_sse_payload(event)) <= budget
    assert _size_of(_socket_payload(event)) <= budget
    assert _size_of(_tui_socket_payload(event)) <= budget


def test_a_single_oversized_row_lands_inside_the_budget() -> None:
    """One long result is the narrowest case of the same accounting (R1-1).

    The frame is nothing but the row, so the share is the whole residual: a
    residual that ignores the scalars this function appends, or the clip marker
    it appends to a block, lands a few bytes OVER the budget — measured at
    262,163 B for a 300,000-char result before the scalars were counted.
    """
    budget = wire.AGENT_END_FRAME_BUDGET_BYTES
    for chars in (300_000, 3_000_000):
        event = _many_row_turn(rows=1, per_row=chars, details_chars=0)
        assert len(_ndjson_line(event)) <= budget
        payload = wire.bound_agent_end_for_wire(event.model_dump(mode="json"))
        assert wire._frame_bytes(payload) <= budget


def test_the_row_counters_report_every_row_that_lost_content() -> None:
    """A zero beside a multi-kilobyte ``elided_bytes`` reads as "nothing cut" (R1-4).

    The fixture's 50 rows mostly fit their share, so ``elided_tool_rows`` is
    honestly 0 while ``clipped_tool_rows`` (measured: 10 of the 50) is what says
    content was cut. The 120-row case splits the other way, and exactly: 20
    elided in whole, 100 clipped.
    """
    line = json.loads(_ndjson_line(_conversation_event()))
    assert line["elided_bytes"] > 0
    assert line["elided_tool_rows"] == 0
    assert line["clipped_tool_rows"] > 0

    wide = json.loads(_ndjson_line(_conversation_event(rows=wire.AGENT_END_PREVIEW_ROWS_MAX + 20)))
    assert wide["elided_tool_rows"] == 20
    assert wide["clipped_tool_rows"] == wire.AGENT_END_PREVIEW_ROWS_MAX
    # The counter is defined by what the reader sees, so it must agree with the
    # markers in the rows themselves: every clipped row ends in the clip marker.
    tool_rows = [m for m in wide["messages"] if m.get("role") == "tool"]
    ending_in_clip = sum(
        1 for m in tool_rows if "".join(b.get("text", "") for b in m["content"]).endswith("…")
    )
    assert ending_in_clip == wide["clipped_tool_rows"]


def test_the_sse_string_cap_supersedes_the_bound_for_one_long_string() -> None:
    """The seam R1-2 names, pinned: ONE long result is bounded here and then
    clipped again by the SSE transport's per-string cap, with its own
    un-referenceable marker, while the socket relay and the supervisor keep the
    longer text. ``elided_bytes`` counts this bound's own reduction only, and
    this test is what stops that number being read as "what the SSE reader
    lost"."""
    from local_operator.server.utils.operator import STREAM_TRUNCATION_MARKER

    event = _many_row_turn(rows=1, per_row=300_000, details_chars=0)
    payload = _sse_payload(event)
    sse_text = _tool_texts(payload)[0]
    socket_text = _tool_texts(_socket_payload(event))[0]

    assert sse_text.endswith(STREAM_TRUNCATION_MARKER)
    assert len(sse_text) < 20_000, "the per-string cap is what the SSE reader meets"
    assert len(socket_text) > len(sse_text) * 10
    # The bound's own number explains a fraction of what the SSE reader lost —
    # asserted on the value, with the key's presence named, so a mutation that
    # stops the bound running fails on the seam rather than on a KeyError.
    elided = payload.get("elided_bytes")
    assert elided is not None, "the bound did not run: no elided_bytes on the SSE payload"
    assert elided < 300_000 - len(
        sse_text
    ), f"elided_bytes ({elided}) claims to cover what the SSE reader lost"


def test_a_row_with_no_entry_id_says_so_instead_of_naming_a_fake_entry() -> None:
    """The marker's contract is a RESOLVABLE reference (R1-5)."""
    event = _conversation_event(rows=wire.AGENT_END_PREVIEW_ROWS_MAX + 5)
    payload = event.model_dump(mode="json")
    for message in payload["messages"]:
        message.pop("id", None)

    bounded = wire.bound_agent_end_for_wire(payload, session_id=SESSION_ID)
    markers = [
        block["text"]
        for message in bounded["messages"]
        if message.get("role") == "tool"
        for block in (message.get("content") or [])
        if isinstance(block.get("text"), str) and block["text"].startswith("[tool output elided")
    ]
    assert markers
    for marker in markers:
        assert "unknown" not in marker
        assert "no transcript entry" in marker


def test_every_usage_receipt_and_all_conversation_text_survives() -> None:
    """Receipts are the billing record and prose is the conversation: neither
    may be elided, because cost reconciliation and the frozen ``/v1/chat``
    projection read them straight off this frame."""
    event = _conversation_event()
    line = json.loads(_ndjson_line(event))
    source = event.model_dump(mode="json")["messages"]

    assert [m.get("usage") for m in line["messages"] if m.get("usage")] == [
        m.get("usage") for m in source if m.get("usage")
    ]
    for role in ("assistant", "user"):
        assert [
            b.get("text") for m in line["messages"] if m.get("role") == role for b in m["content"]
        ] == [b.get("text") for m in source if m.get("role") == role for b in m["content"]]
    assert [m["id"] for m in line["messages"]] == [m["id"] for m in source]


def test_tool_rows_past_the_preview_cap_carry_an_honest_marker() -> None:
    """A row that loses its content in whole says so, in its own block."""
    event = _conversation_event(rows=wire.AGENT_END_PREVIEW_ROWS_MAX + 20)
    line = json.loads(_ndjson_line(event))
    rows = [m for m in line["messages"] if m.get("role") == "tool"]

    assert len(rows) == wire.AGENT_END_PREVIEW_ROWS_MAX + 20
    assert line["elided_tool_rows"] == 20
    assert line["elided_bytes"] > 0
    elided = [
        m
        for m in rows
        if len(m["content"]) == 1 and "[tool output elided" in m["content"][0]["text"]
    ]
    assert len(elided) == 20
    marker = elided[0]["content"][0]["text"]
    assert f"of session {SESSION_ID}" in marker
    assert f"transcript entry {elided[0]['id']}" in marker
    # The marker is where the reader is sent, so it must not promise the frame.
    assert "http" not in marker and "/Users/" not in marker


def test_a_marker_without_a_session_still_names_what_it_can() -> None:
    """An encoder that has no session id must degrade honestly, not lie.

    The transcript is per session, so without one the reference cannot be
    complete: the marker keeps the entry id and drops the session clause rather
    than naming a session it never saw.
    """
    event = _conversation_event(rows=wire.AGENT_END_PREVIEW_ROWS_MAX + 5)
    payload = wire.bound_agent_end_for_wire(event.model_dump(mode="json"))
    rows = [m for m in payload["messages"] if m.get("role") == "tool"]
    marker = next(
        m["content"][0]["text"]
        for m in rows
        if len(m["content"]) == 1 and "[tool output elided" in m["content"][0]["text"]
    )
    assert "transcript entry " in marker and "of session" not in marker
    assert payload["elided_tool_rows"] == 5


def test_the_marker_s_resolution_is_proved_not_asserted(tmp_path) -> None:
    """The elided row's text is really retrievable at the reference it names.

    The marker claims "full text: transcript entry <id> of session <sid>". This
    writes the SAME message to a real transcript through the real writer and
    reads it back through the real pager with the id the marker named — the only
    form of this claim that is worth anything.
    """
    session_dir = tmp_path / SESSION_ID
    transcript = Transcript(session_dir)
    event = _conversation_event(rows=wire.AGENT_END_PREVIEW_ROWS_MAX + 20)
    # The first tool row is the oldest, so it is one of the elided ones.
    elided_message = next(m for m in event.messages if isinstance(m, Message) and m.role == "tool")
    full_text = elided_message.text
    assert len(full_text) > 10_000
    asyncio.run(transcript.append_message(elided_message))

    line = json.loads(_ndjson_line(event))
    marker = next(
        m["content"][0]["text"]
        for m in line["messages"]
        if m.get("id") == elided_message.id and m.get("role") == "tool"
    )
    assert f"transcript entry {elided_message.id}" in marker
    assert f"of session {SESSION_ID}" in marker

    # ``through_id`` is the inclusive cursor: the page whose NEWEST row is the
    # one the marker names. Every viewer's pager takes the same argument, so
    # this is the read a reader actually performs on the marker.
    page = read_transcript_page(session_dir, through_id=elided_message.id, limit=5)
    assert elided_message.id in [entry.id for entry in page.entries]
    recovered = next(entry for entry in page.entries if entry.id == elided_message.id).payload
    assert "".join(b["text"] for b in recovered["content"]) == full_text
    assert (session_dir / TRANSCRIPT_FILENAME).exists()


def test_the_bound_never_mutates_the_payload_it_was_handed() -> None:
    """The loop's message objects are the durable record and the ledger input."""
    payload = _conversation_event().model_dump(mode="json")
    before = copy.deepcopy(payload)
    wire.bound_agent_end_for_wire(payload, session_id=SESSION_ID)
    assert payload == before


def test_the_bound_fails_open() -> None:
    """A size bound must never turn a normal event into a failed run."""

    def boom(*_args: Any, **_kwargs: Any) -> int:
        raise RuntimeError("simulated measurement failure")

    original = wire._frame_bytes
    wire._frame_bytes = boom  # type: ignore[assignment]
    try:
        payload = _conversation_event().model_dump(mode="json")
        assert wire.bound_agent_end_for_wire(payload, session_id=SESSION_ID) is payload
    finally:
        wire._frame_bytes = original  # type: ignore[assignment]


def test_only_agent_end_is_touched() -> None:
    """Every other frame keeps the byte-identical path it had."""
    notice = NoticeEvent(text=_lorem(1_000)).model_dump(mode="json")
    assert wire.bound_agent_end_for_wire(notice, session_id=SESSION_ID) is notice


def test_the_supervisor_breakpoint_is_no_longer_crossed() -> None:
    """The incident: pasted screenshots used to fail the whole external run.

    Five 700 KB images inline measure a 4,667,340-byte NDJSON line against the
    supervisor's 4 MiB ``bufio.Scanner`` buffer, and ``scanner.Err()`` is
    returned as a run failure. The bound is not image-specific — these are user
    blocks, and stage 4a is what reaches them.
    """
    content: list[Any] = [TextContent(text="look at these")]
    for i in range(5):
        content.append(ImageContent(data="A" * 700_000))
    event = AgentEndEvent(messages=[Message(role="user", content=content)], generation=1)

    line = _ndjson_line(event)
    assert len(line) < SUPERVISOR_LINE_MAX_BYTES
    assert len(_sse_frame(event)) < SUPERVISOR_LINE_MAX_BYTES
    assert wire._frame_bytes(_socket_payload(event)) < SUPERVISOR_LINE_MAX_BYTES
    assert wire._frame_bytes(_tui_socket_payload(event)) < SUPERVISOR_LINE_MAX_BYTES


def test_a_deep_turn_fits_by_keeping_the_newest_messages() -> None:
    """The 1,500-row skeleton: 1,117,282 B at the socket, now a bounded tail.

    THE FRAME THIS STAGE EXISTS FOR. The content stages bound what one message
    COSTS; none of them bounds the number of messages, so a 3,001-message turn
    crossed the 1 MiB socket line no matter how small each row was clipped to.
    ``relay_frame_or_degraded`` then replaced the WHOLE ``agent_end`` with a
    passive notice — the viewer lost the turn and its composer waited forever
    on an acknowledgement carried by the same stream. The tail keeps what a
    reader is looking at and names what it removed.
    """
    event = _many_row_turn(rows=1_500, per_row=500, details_chars=0)
    payload = event.model_dump(mode="json")
    assert wire._frame_bytes(payload) > wire.AGENT_END_FRAME_BUDGET_BYTES

    bounded = wire.bound_agent_end_for_wire(payload)

    assert wire._frame_bytes(bounded) <= wire.AGENT_END_FRAME_BUDGET_BYTES
    assert bounded["messages_total"] == 3_001
    assert bounded["messages_omitted"] == 3_001 - len(bounded["messages"])
    assert len(bounded["messages"]) <= wire.AGENT_END_MESSAGE_TAIL_MAX
    # A contiguous NEWEST suffix, not a sample: the rows a reader was watching
    # when the end landed are exactly the ones kept.
    kept = bounded["messages"]
    original_tail = payload["messages"][-len(kept) :]
    assert [row.get("tool_call_id") for row in kept] == [
        row.get("tool_call_id") for row in original_tail
    ]
    # The counters describe what is IN the frame. A dropped row is reported by
    # ``messages_omitted``, never as content cut from a row the reader cannot
    # find — that was the honesty rule the dropped-row arithmetic had to keep.
    tool_rows = [row for row in kept if row.get("role") == "tool"]
    assert bounded["elided_tool_rows"] + bounded["clipped_tool_rows"] <= len(tool_rows)

    # Every encoder shares the function, and every encoder gets the same bound.
    assert len(_ndjson_line(event)) <= wire.AGENT_END_FRAME_BUDGET_BYTES
    assert _size_of(_sse_payload(event)) <= wire.AGENT_END_FRAME_BUDGET_BYTES
    assert _size_of(_socket_payload(event)) <= wire.AGENT_END_FRAME_BUDGET_BYTES
    assert _size_of(_tui_socket_payload(event)) <= wire.AGENT_END_FRAME_BUDGET_BYTES
    for relayed in (_socket_payload(event), _tui_socket_payload(event)):
        assert relayed["messages_total"] == 3_001


def test_the_dropped_messages_usage_survives_as_one_folded_aggregate() -> None:
    """The status band must not undercount a turn the wire had to shorten.

    ``EventController._handle_agent_end`` sums ``event.messages[*].usage``, and a
    REMOTE viewer only sees what the encoder emits. Dropping rows without
    folding their receipts would show a smaller bill than the session actually
    incurred — so the omitted suffix rides as ONE aggregate, folded by serving
    identity (bounded by distinct models, not by call count).
    """
    # A skeleton-only oversize: 3,001 messages of tiny rows, which no
    # content stage can bring under the line — only the tail can.
    base = _many_row_turn(rows=1_500, per_row=5, details_chars=0)
    usage = Usage(
        input_tokens=1_000,
        output_tokens=10,
        cache_read_tokens=5,
        cache_write_tokens=2,
        usd_cost=0.5,
        provider="test",
        model_id="m",
    )
    # ``model_copy`` rather than attribute assignment: ``messages`` is a union
    # of message kinds, and only the assistant row's type has a ``usage``.
    messages = [
        (
            message.model_copy(update={"usage": usage})
            if isinstance(message, Message) and message.role == "assistant"
            else copy.deepcopy(message)
        )
        for message in base.messages
    ]
    event = AgentEndEvent(messages=messages, generation=1)

    bounded = wire.bound_agent_end_for_wire(event.model_dump(mode="json"))

    assert bounded["messages_omitted"] > 0
    aggregate = bounded["usage_aggregate"]
    source = event.model_dump(mode="json")["messages"]
    dropped_receipts = sum(
        1 for row in source if isinstance(row, dict) and isinstance(row.get("usage"), dict)
    ) - sum(
        1
        for row in bounded["messages"]
        if isinstance(row, dict) and isinstance(row.get("usage"), dict)
    )
    assert dropped_receipts > 0
    assert aggregate["input_tokens"] == dropped_receipts * 1_000
    assert aggregate["output_tokens"] == dropped_receipts * 10
    # Folded, not capped or concatenated: one serving identity is one receipt.
    assert len(aggregate["cost_components"]) == 1
    assert aggregate["cost_components"][0]["input_tokens"] == aggregate["input_tokens"]
    # ...and it costs a few hundred bytes, not one receipt per dropped row.
    assert len(json.dumps(aggregate)) < 2_000
    # Retained rows keep their own receipts untouched, so nothing is counted
    # twice and nothing is lost: aggregate + retained == the original total.
    retained_usage = sum(
        row["usage"]["input_tokens"]
        for row in bounded["messages"]
        if isinstance(row, dict) and isinstance(row.get("usage"), dict)
    )
    assert aggregate["input_tokens"] + retained_usage == 1_500 * 1_000
