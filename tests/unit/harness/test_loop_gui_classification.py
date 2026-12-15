"""Unit tests for GUI vs non-GUI image tool classification in ``harness/loop.py``.

Verifies that ``eval`` returning ``ImageContent`` blocks via inline
``show_image(...)`` is excluded from ``_is_non_gui_image_tool``, never
increments ``gui_tool_steps`` via ``_is_gui_tool_step``, and never triggers
GUI visual oscillation/stagnation nudges — while real desktop/browser
screenshot actions are still classified as GUI steps.
"""

from __future__ import annotations

import base64
import io

import pytest
from PIL import Image, ImageDraw

from local_operator.harness.loop import (
    VISUAL_OSCILLATION_PIVOT_PROMPT,
    VISUAL_STAGNATION_PIVOT_PROMPT,
    _is_gui_driving_visual_call,
    _is_gui_tool_name,
    _is_gui_tool_step,
    _is_non_gui_image_tool,
)
from local_operator.harness.types import (
    CapturedFrame,
    Content,
    ImageContent,
    Message,
    TextContent,
    ToolCall,
    ToolResult,
)
from tests.unit.harness.test_no_progress import run_calls


def _sample_image(variant: int = 0, *, captured_frame: CapturedFrame | None = None) -> ImageContent:
    img = Image.new("RGB", (320, 200), (245, 246, 250))
    draw = ImageDraw.Draw(img)
    color = (30, 100, 200) if variant % 2 == 0 else (200, 70, 40)
    draw.rectangle((40, 30, 280, 170), fill=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return ImageContent(
        data=base64.b64encode(buf.getvalue()).decode("ascii"),
        mime_type="image/png",
        captured_frame=captured_frame,
    )


def test_is_non_gui_image_tool_excludes_eval_and_preserves_gui_tools() -> None:
    assert _is_non_gui_image_tool("eval") is True
    assert _is_non_gui_image_tool("EVAL") is True
    assert _is_non_gui_image_tool("  eval  ") is True
    assert _is_non_gui_image_tool("read") is True
    assert _is_non_gui_image_tool("read_file") is True
    assert _is_non_gui_image_tool("desktop_inspect_region") is True
    assert _is_non_gui_image_tool("mcp__desktop_ui_tree") is True

    for gui_tool in (
        "desktop_actions",
        "mcp__desktop_actions",
        "browser",
        "mcp__browser_click",
        "computer",
        "custom_gui_screenshot",
    ):
        assert _is_non_gui_image_tool(gui_tool) is False, gui_tool


def test_is_gui_tool_step_ignores_eval_images_and_counts_desktop_screenshots() -> None:
    img = _sample_image(0)
    eval_content: list[Content] = [
        TextContent(text="[image 1: plot (image/png, 320x200, 1000 bytes)]"),
        img,
    ]

    # 1. eval returning ImageContent via show_image() is NOT a GUI step.
    eval_call = ToolCall(id="tc-eval", name="eval", arguments={"code": "show_image(fig)"})
    eval_res = ToolResult(tool_call_id="tc-eval", tool_name="eval", content=eval_content)
    assert not _is_gui_tool_name("eval")
    assert not _is_gui_driving_visual_call("eval")
    assert _is_gui_tool_step([eval_call], [eval_res]) is False

    # Also holds when matching falls back to result.tool_name.
    unmatched_res = ToolResult(tool_call_id="other-id", tool_name="eval", content=eval_content)
    assert _is_gui_tool_step([], [unmatched_res]) is False

    # 2. Desktop screenshot / GUI actions ARE still classified as GUI steps.
    desktop_call = ToolCall(id="tc-desk", name="desktop_actions", arguments={"action": "click"})
    desktop_res = ToolResult(tool_call_id="tc-desk", tool_name="desktop_actions", content=[img])
    assert _is_gui_tool_step([desktop_call], [desktop_res]) is True

    mcp_desktop_call = ToolCall(
        id="tc-mcp", name="mcp__desktop_actions", arguments={"action": "screenshot"}
    )
    mcp_desktop_res = ToolResult(
        tool_call_id="tc-mcp", tool_name="mcp__desktop_actions", content=[img]
    )
    assert _is_gui_tool_step([mcp_desktop_call], [mcp_desktop_res]) is True

    # Unknown third-party GUI tool returning ImageContent still counts as a GUI step.
    third_party_call = ToolCall(id="tc-3p", name="vnc_screenshot", arguments={})
    third_party_res = ToolResult(tool_call_id="tc-3p", tool_name="vnc_screenshot", content=[img])
    assert _is_gui_tool_step([third_party_call], [third_party_res]) is True

    # A mixed batch containing both eval and desktop_actions still counts as GUI.
    assert _is_gui_tool_step([eval_call, desktop_call], [eval_res, desktop_res]) is True


@pytest.mark.asyncio
async def test_repeated_eval_show_image_calls_never_trigger_gui_nudges() -> None:
    """Twelve alternating eval show_image() calls (with CapturedFrame provenance)
    never classify as GUI steps or trigger stagnation/oscillation nudges."""
    calls = [("eval", {"code": f"show_image(plot_{i})"}) for i in range(12)]
    results = [
        [
            _sample_image(
                i % 2,
                captured_frame=CapturedFrame(
                    producer_scope="builtin:eval",
                    stream_id="show_image:0",
                    revision_id=f"tc-eval-{i}:0",
                ),
            )
        ]
        for i in range(12)
    ]
    # Direct step check with CapturedFrame-stamped eval image.
    stamped_call = ToolCall(id="tc-eval-0", name="eval", arguments={"code": "show_image(plot_0)"})
    stamped_content: list[Content] = list(results[0])
    stamped_res = ToolResult(tool_call_id="tc-eval-0", tool_name="eval", content=stamped_content)
    assert _is_gui_tool_step([stamped_call], [stamped_res]) is False

    _, _, _, end = await run_calls(calls, results=results)
    assert end.error is None
    assert not any(
        isinstance(m, Message)
        and m.text in (VISUAL_STAGNATION_PIVOT_PROMPT, VISUAL_OSCILLATION_PIVOT_PROMPT)
        for m in end.messages
    )
