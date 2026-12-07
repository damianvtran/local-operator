"""Regression tests for lean ``agent_end`` wire encoding on image-heavy sessions."""

from __future__ import annotations

import logging
import time
from typing import Any

import pytest

from local_operator.harness import wire
from local_operator.harness.types import (
    AgentEndEvent,
    AgentMessage,
    ImageContent,
    Message,
    TextContent,
    ToolCall,
    ToolResult,
    Usage,
)


def _visual_session_payload(
    turns: int = 200,
    *,
    b64_chars_per_image: int = 135_000,
    text_chars_per_tool: int = 40,
    include_mcp_server_result: bool = False,
) -> dict[str, Any]:
    """Build a realistic multi-turn visual ``agent_end`` JSON payload (~27-54 MB)."""
    fake_b64 = "A" * b64_chars_per_image
    messages: list[AgentMessage] = [Message(role="user", content=[TextContent(text="solve task")])]
    for i in range(turns):
        call = ToolCall(id=f"call_{i:04d}", name="mcp__desktop_screenshot", arguments={})
        messages.append(
            Message(
                role="assistant",
                content=[TextContent(text=f"step {i}")],
                tool_calls=[call],
                usage=Usage(input_tokens=10_000 + i, output_tokens=50, context_tokens=10_000 + i),
            )
        )
        details: dict[str, Any] | None = None
        if include_mcp_server_result:
            details = {
                "server_result": {
                    "content": [
                        {"type": "text", "text": f"shot {i}"},
                        {"type": "image", "data": fake_b64, "mimeType": "image/jpeg"},
                    ],
                    "isError": False,
                }
            }
        messages.append(
            Message.tool_result(
                ToolResult(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    content=[
                        TextContent(text=("x" * text_chars_per_tool) + f" #{i}"),
                        ImageContent(data=fake_b64, mime_type="image/png"),
                    ],
                    details=details,
                )
            )
        )
    event = AgentEndEvent(messages=messages, generation=1, context_tokens=200_000)
    return event.model_dump(mode="json")


def test_200_image_agent_end_encodes_fast_under_budget_without_fallback_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """200 screenshots (~27 MB raw) strip before serialization in milliseconds,
    fit under the 256 KiB budget, preserve all receipts, never mutate input,
    and never trigger the oversized-string fallback."""
    # Pre-warm lazy module imports outside the timed region so isolated ``-n 0``
    # runs measure ``bound_agent_end_for_wire`` rather than cold import latency.
    import local_operator.session.frontend_state  # noqa: F401

    payload = _visual_session_payload(turns=200, b64_chars_per_image=135_000)
    original_first_img = payload["messages"][2]["content"][1]["data"]
    assert len(original_first_img) == 135_000

    with caplog.at_level(logging.WARNING, logger="local_operator.harness.wire"):
        t0 = time.monotonic()
        bounded = wire.bound_agent_end_for_wire(payload, session_id="sess-vis-200")
        elapsed_s = time.monotonic() - t0

    assert elapsed_s < 1.0, f"200-image agent_end took {elapsed_s:.3f}s; expected milliseconds"
    encoded_bytes = wire._frame_bytes(bounded)
    assert encoded_bytes <= wire.AGENT_END_FRAME_BUDGET_BYTES
    assert not caplog.records, f"unexpected warnings: {[r.message for r in caplog.records]}"

    # Compact metadata placeholder replaces every large inline image blob.
    tool_rows = [m for m in bounded["messages"] if m.get("role") == "tool"]
    assert len(tool_rows) == 200
    for row in tool_rows:
        img_block = row["content"][1]
        assert img_block == {
            "type": "image",
            "mime_type": "image/png",
            "omitted_bytes": 135_000,
        }
        # Placeholder remains valid ImageContent for remote Pydantic readers.
        validated = ImageContent.model_validate(img_block)
        assert validated.mime_type == "image/png"
        assert validated.data == ""

    # Every usage receipt survives untouched and input payload was not mutated.
    assert bounded["elided_bytes"] >= 200 * 135_000
    assert len(payload["messages"][2]["content"][1]["data"]) == 135_000
    assert [m.get("usage") for m in bounded["messages"] if m.get("usage")] == [
        m.get("usage") for m in payload["messages"] if m.get("usage")
    ]


def test_200_image_agent_end_strips_nested_mcp_server_result_and_heavy_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Nested MCP ``server_result`` camelCase ``mimeType`` image copies (~54 MB)
    and heavy tool text still bound cleanly under 256 KiB without triggering
    the oversized-string truncation warning."""
    # Pre-warm lazy module imports outside the timed region so isolated ``-n 0``
    # runs measure ``bound_agent_end_for_wire`` rather than cold import latency.
    import local_operator.session.frontend_state  # noqa: F401

    # Case 1a: 50 turns with nested MCP server_result camelCase mimeType image copies
    # (~13.5 MB) fit straight under 256 KiB after image stripping so details survive
    # with both canonical and nested server_result placeholders intact.
    mcp_50 = _visual_session_payload(
        turns=50,
        b64_chars_per_image=135_000,
        text_chars_per_tool=40,
        include_mcp_server_result=True,
    )
    with caplog.at_level(logging.WARNING, logger="local_operator.harness.wire"):
        bounded_mcp_50 = wire.bound_agent_end_for_wire(mcp_50, session_id="sess-vis-mcp50")
    assert wire._frame_bytes(bounded_mcp_50) <= wire.AGENT_END_FRAME_BUDGET_BYTES
    assert not caplog.records
    newest_50 = [m for m in bounded_mcp_50["messages"] if m.get("role") == "tool"][-1]
    assert newest_50["content"][1] == {
        "type": "image",
        "mime_type": "image/png",
        "omitted_bytes": 135_000,
    }
    nested_img = newest_50["provider_payload"]["details"]["server_result"]["content"][1]
    assert nested_img == {
        "type": "image",
        "mime_type": "image/jpeg",
        "omitted_bytes": 135_000,
    }

    # Case 1b: 200 turns with nested MCP server_result image copies (~54 MB) strip
    # in milliseconds and bound cleanly under 256 KiB with zero warnings.
    mcp_payload = _visual_session_payload(
        turns=200,
        b64_chars_per_image=135_000,
        text_chars_per_tool=40,
        include_mcp_server_result=True,
    )
    with caplog.at_level(logging.WARNING, logger="local_operator.harness.wire"):
        t0 = time.monotonic()
        bounded_mcp = wire.bound_agent_end_for_wire(mcp_payload, session_id="sess-vis-mcp")
        elapsed_s = time.monotonic() - t0
    assert elapsed_s < 1.0
    assert wire._frame_bytes(bounded_mcp) <= wire.AGENT_END_FRAME_BUDGET_BYTES
    assert not caplog.records
    newest_tool = [m for m in bounded_mcp["messages"] if m.get("role") == "tool"][-1]
    assert newest_tool["content"][1] == {
        "type": "image",
        "mime_type": "image/png",
        "omitted_bytes": 135_000,
    }

    # Case 2: 200 images + 2000 chars text per tool row -> row elision runs on
    # the lean frame and fits cleanly under 256 KiB without oversized-string fallback.
    heavy_payload = _visual_session_payload(
        turns=200,
        b64_chars_per_image=100_000,
        text_chars_per_tool=2_000,
        include_mcp_server_result=False,
    )
    with caplog.at_level(logging.WARNING, logger="local_operator.harness.wire"):
        bounded_heavy = wire.bound_agent_end_for_wire(heavy_payload, session_id="sess-vis-heavy")

    assert wire._frame_bytes(bounded_heavy) <= wire.AGENT_END_FRAME_BUDGET_BYTES
    assert bounded_heavy["elided_bytes"] >= 200 * 100_000
    assert not caplog.records


def test_small_inline_images_stay_untouched_and_identity_is_preserved() -> None:
    """Images at or below the 1024-char threshold keep their exact payload."""
    small_data = "B" * 512
    event = AgentEndEvent(
        messages=[
            Message(
                role="user",
                content=[
                    TextContent(text="tiny icon"),
                    ImageContent(data=small_data, mime_type="image/png"),
                ],
            )
        ],
        generation=1,
    )
    payload = event.model_dump(mode="json")
    bounded = wire.bound_agent_end_for_wire(payload, session_id="sess-small")
    assert bounded is payload
    assert bounded["messages"][0]["content"][1]["data"] == small_data
