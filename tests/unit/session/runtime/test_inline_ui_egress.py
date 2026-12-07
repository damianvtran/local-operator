"""The runtime event relay and reconnect seed publish the same legacy prose."""

from types import SimpleNamespace

import pytest

from local_operator.harness.types import (
    AgentEndEvent,
    Message,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    TextContent,
)
from local_operator.harness.wire import AGENT_END_FRAME_BUDGET_BYTES, _frame_bytes
from local_operator.session.frontend_state import FrontendStateStore
from local_operator.session.runtime.inline_ui_egress import (
    InlineUiEvents,
    bound_event_with_inline_ui,
    without_inline_ui,
)
from local_operator.session.runtime.server import (
    _MAX_LINE_BYTES,
    _frame_line_bytes,
    fit_frame_for_wire,
)
from local_operator.session.runtime.serving import ServingSessionHandle
from tests.unit.session.test_frontend_state import _state


@pytest.mark.parametrize("marked", [True, False])
def test_runtime_live_and_reconnect_egress(marked: bool) -> None:
    relay = object.__new__(ServingSessionHandle)
    listeners = []
    relay._session = SimpleNamespace(subscribe=lambda callback: listeners.append(callback))
    frames = []
    relay.subscribe_events(frames.append)
    seed = FrontendStateStore(_state())
    msg = Message(role="assistant")
    msg._inline_ui_source_version = 1 if marked else None

    def emit(event):
        listeners[0](event)
        seed._fold_live_event(event)

    emit(MessageStartEvent(message=msg))
    raw = 'Before.\n\n```lop-ui\n{"type":"bar","title":"Internal","data":[["A",1]]}\n```\nAfter.'
    for char in raw:
        emit(MessageUpdateEvent(message=msg, delta=char))
        if marked:
            assert "lop-ui" not in frames[-1]["delta"]
            assert "Internal" not in str(seed.live_events_copy())
    prose = "Before.\n\n\nAfter." if marked else raw
    assert "".join(frame.get("delta", "") for frame in frames) == prose
    last_seed = next(
        frame for frame in seed.live_events_copy() if frame["type"] == "message_update"
    )
    assert last_seed["delta"] == (prose if marked else raw[-1:])

    mid = raw.index("lop-ui") + 2
    msg.content = [TextContent(text=raw[:mid]), TextContent(text=raw[mid:])]
    emit(MessageEndEvent(message=msg))
    assert "".join(block["text"] for block in frames[-1]["message"]["content"]) == prose
    emit(AgentEndEvent(messages=[msg]))
    assert "".join(block["text"] for block in frames[-1]["messages"][0]["content"]) == prose
    assert msg.text == raw


def test_sidecar_is_cumulative_validated_and_kept_out_of_message_payload() -> None:
    marked = Message(role="assistant")
    marked._inline_ui_source_version = 1
    projector = InlineUiEvents(sidecars=True)
    lead = "Before 📈\n\n"
    fence = '```lop-ui\n{"type":"bar","title":"Usage","data":[["A",1]],"extra":true}\n```'
    for char in lead + fence:
        assert "inline_ui" not in projector.dump(MessageUpdateEvent(message=marked, delta=char))
    complete = projector.dump(MessageUpdateEvent(message=marked, delta="\n"))
    widgets = [
        {"offset": len(lead) + 1, "payload": {"type": "bar", "title": "Usage", "data": [["A", 1]]}}
    ]
    message_sidecar = {"version": 1, "text": lead + "\n", "widgets": widgets}
    expected = {"version": 1, "messages": {marked.id: message_sidecar}}
    assert complete["inline_ui"] == expected
    after = projector.dump(MessageUpdateEvent(message=marked, delta="After."))
    message_sidecar["text"] = lead + "\nAfter."
    assert after["inline_ui"] == expected
    assert "inline_ui" not in after["message"]
    assert after["delta"] == "After."
    marked.content = [TextContent(text=lead + fence + "\nAfter.")]
    assert projector.dump(MessageEndEvent(message=marked))["inline_ui"] == expected


def test_authoritative_final_retracts_a_provisional_widget() -> None:
    message = Message(role="assistant")
    message._inline_ui_source_version = 1
    projector = InlineUiEvents(sidecars=True)
    event = projector.dump(
        MessageUpdateEvent(
            message=message,
            delta='```lop-ui\n{"type":"bar","title":"Provisional","data":[["A",1]]}\n```\n',
        )
    )
    assert event["inline_ui"]["messages"][message.id]["widgets"]
    message.content = [TextContent(text='```lop-ui\n{"type":"bar",')]
    final = projector.dump(MessageEndEvent(message=message))
    assert final["inline_ui"] == {"version": 1, "messages": {message.id: None}}
    assert '"type":"bar"' not in str(final)


def test_oversized_continuation_retracts_overlay_without_dropping_prose() -> None:
    msg = Message.assistant("")
    msg._inline_ui_source_version = 1
    events = InlineUiEvents(sidecars=True)
    first = events.dump(
        MessageUpdateEvent(
            message=msg,
            delta='Lead.\n\n```lop-ui\n{"type":"bar","title":"First","data":[["A",1]]}\n```\n',
        )
    )
    assert first["inline_ui"]["messages"][msg.id]["widgets"]
    tail = "Next paragraph. " * 3300
    second = events.dump(MessageUpdateEvent(message=msg, delta=tail))
    assert second["delta"] == tail
    assert second["inline_ui"] == {"version": 1, "messages": {msg.id: None}}


def test_widget_budget_never_changes_base_event_or_agent_end_transcript() -> None:
    source = Message.assistant(
        'Summary.\n\n```lop-ui\n{"type":"bar","title":"One","data":[["A",1]]}\n```\n'
    )
    source._inline_ui_source_version = 1
    events = InlineUiEvents(sidecars=True)
    end = events.dump(MessageEndEvent(message=source))
    event = {"op": "event", "data": {**end, "other": ""}}
    base = {"op": "event", "data": without_inline_ui(event["data"])}
    base["data"]["other"] = "p" * (_MAX_LINE_BYTES - _frame_line_bytes(base) - 8)
    event["data"]["other"] = base["data"]["other"]
    assert _frame_line_bytes(base) == _MAX_LINE_BYTES - 8 < _frame_line_bytes(event)
    assert _frame_line_bytes(event) > _MAX_LINE_BYTES
    assert fit_frame_for_wire(event, _MAX_LINE_BYTES) == base

    finished = events.dump(AgentEndEvent(messages=[source]))
    finished["messages"][0]["content"].append({"type": "text", "text": ""})
    plain = without_inline_ui(finished)
    padding = finished["messages"][0]["content"][-1]
    padding["text"] = "p" * (AGENT_END_FRAME_BUDGET_BYTES - _frame_bytes(plain) - 8)
    assert _frame_bytes(plain) == AGENT_END_FRAME_BUDGET_BYTES - 8
    assert _frame_bytes(finished) > AGENT_END_FRAME_BUDGET_BYTES
    fitted = bound_event_with_inline_ui(finished)
    assert without_inline_ui(fitted) == plain
    assert fitted["inline_ui"] == {"version": 1, "messages": {source.id: None}}


def test_agent_end_image_strip_preserves_inline_ui_widgets_when_within_budget() -> None:
    """MAJOR-1 regression: stripping an inline image >1024 chars from a small
    ``agent_end`` leaves every text row and widget offset intact, so
    ``bound_event_with_inline_ui`` must keep rendered ``lop-ui`` widgets rather
    than retracting them."""
    from local_operator.harness.types import ImageContent

    user_msg = Message(
        role="user",
        content=[
            TextContent(text="chart this"),
            ImageContent(data="A" * 4_096, mime_type="image/png"),
        ],
    )
    assistant_msg = Message.assistant(
        'Here is the chart.\n\n```lop-ui\n{"type":"bar","title":"Sales","data":[["Q1",10]]}\n```\n'
    )
    assistant_msg._inline_ui_source_version = 1

    events = InlineUiEvents(sidecars=True)
    finished = events.dump(AgentEndEvent(messages=[user_msg, assistant_msg]))
    assert _frame_bytes(finished) < 8_192
    expected_sidecar = finished["inline_ui"]
    assert expected_sidecar["messages"][assistant_msg.id]["widgets"]

    bounded = bound_event_with_inline_ui(finished, session_id="sess-inline-img")
    assert _frame_bytes(bounded) <= AGENT_END_FRAME_BUDGET_BYTES
    # Inline image blob was stripped to metadata placeholder...
    assert bounded["messages"][0]["content"][1] == {
        "type": "image",
        "mime_type": "image/png",
        "omitted_bytes": 4_096,
    }
    assert bounded["elided_bytes"] == 4_096
    # ...while the lop-ui widget sidecar survives intact (NOT retracted to None!).
    assert bounded["inline_ui"] == expected_sidecar

    # Negative control: when tool-row elision DOES occur alongside the image,
    # widgets MUST still be retracted.
    from local_operator.harness.types import ToolResult

    huge_tool = Message.tool_result(
        ToolResult(
            tool_call_id="c-huge",
            tool_name="Read",
            content=[TextContent(text="x" * 300_000)],
        )
    )
    oversized = InlineUiEvents(sidecars=True).dump(
        AgentEndEvent(messages=[user_msg, huge_tool, assistant_msg])
    )
    assert oversized["inline_ui"]["messages"][assistant_msg.id]["widgets"]
    retracted = bound_event_with_inline_ui(oversized, session_id="sess-inline-oversized")
    assert retracted["clipped_tool_rows"] == 1
    assert retracted["inline_ui"] == {"version": 1, "messages": {assistant_msg.id: None}}
