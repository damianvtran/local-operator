"""Tests for 2-state visual oscillation detection and autonomous high-step checkpoints."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from local_operator.compaction.cutpoint import RENDERED_INJECTION_KEY
from local_operator.guardrails.check import last_user_request
from local_operator.harness.loop import (
    AUTONOMOUS_CHECKPOINT_STEPS,
    AUTONOMOUS_GUI_CHECKPOINT_RATIO,
    AUTONOMOUS_GUI_EARLY_CHECKPOINT_STEP,
    AUTONOMOUS_GUI_EARLY_MIN_STEPS,
    MAX_VISUAL_OSCILLATION_NUDGES,
    VISUAL_OSCILLATION_MIN_TRANSITIONS,
    VISUAL_OSCILLATION_PIVOT_PROMPT,
    VISUAL_OSCILLATION_WINDOW,
    VISUAL_STAGNATION_PIVOT_PROMPT,
    _is_gui_tool_name,
    _is_gui_tool_step,
    autonomous_checkpoint_prompt,
    autonomous_gui_early_checkpoint_prompt,
)
from local_operator.harness.rows import is_harness_injection
from local_operator.harness.types import (
    Content,
    ImageContent,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    TextContent,
    ToolCall,
    ToolResult,
)
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from tests.unit.harness.test_no_progress import run_calls


def _screen_state(variant: int, *, clock_shade: int = 120) -> list[ImageContent]:
    """Synthetic 640x360 screen with ticking OS clock bar and distinct central UI state."""
    img = Image.new("RGB", (640, 360), (240, 242, 246))
    draw = ImageDraw.Draw(img)
    # Top clock bar & bottom taskbar (masked by clock-masked digest).
    draw.rectangle((0, 0, 640, 12), fill=(32, 36, 44))
    draw.rectangle((560, 2, 632, 10), fill=(clock_shade, clock_shade, clock_shade))
    draw.rectangle((0, 344, 640, 360), fill=(28, 32, 40))
    draw.rectangle((40, 36, 600, 320), fill=(255, 255, 255), outline=(180, 186, 196))
    # Distinct large UI panel per variant inside the unmasked central region.
    x0 = 80 + (variant % 6) * 65
    y0 = 70 + (variant // 6) * 55
    color = ((variant * 67) % 200 + 20, (variant * 41) % 200 + 20, (variant * 97) % 200 + 20)
    draw.rectangle((x0, y0, x0 + 110, y0 + 90), fill=color, outline=(10, 14, 22))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return [
        ImageContent(data=base64.b64encode(buf.getvalue()).decode("ascii"), mime_type="image/png")
    ]


@pytest.mark.asyncio
async def test_two_state_visual_oscillation_triggers_bounded_pivot_with_zero_prefix_wipe() -> None:
    """Alternating A/B/A/B visual states (which reset consecutive stagnation every
    step) trigger ``VISUAL_OSCILLATION_PIVOT_PROMPT`` after 10 frames (>= 5
    transitions), reset the window, cap at 2 nudges, preserve the prefix
    verbatim, and do not fire on one-way transitions, <5 transitions, or genuine
    progress."""
    assert VISUAL_OSCILLATION_WINDOW == 10
    assert VISUAL_OSCILLATION_MIN_TRANSITIONS == 5

    # 1. 25 alternating A/B frames with varying click coords and ticking clock ->
    #    exactly 2 oscillation nudges (after steps 10 and 20), 0 stagnation nudges.
    calls_25 = [("click", {"x": 100 + i, "y": 200}) for i in range(25)]
    imgs_25 = [_screen_state(i % 2, clock_shade=40 + i * 8) for i in range(25)]
    stream_25, _, _, end_25 = await run_calls(calls_25, results=imgs_25)
    assert end_25.error is None

    osc_msgs = [
        m
        for m in end_25.messages
        if isinstance(m, Message) and m.text == VISUAL_OSCILLATION_PIVOT_PROMPT
    ]
    assert len(osc_msgs) == MAX_VISUAL_OSCILLATION_NUDGES
    assert all((m.provider_payload or {}).get(RENDERED_INJECTION_KEY) is True for m in osc_msgs)
    assert all(is_harness_injection(m) for m in osc_msgs)
    assert not any(
        isinstance(m, Message) and m.text == VISUAL_STAGNATION_PIVOT_PROMPT for m in end_25.messages
    )

    first_seen = next(
        idx
        for idx, req in enumerate(stream_25.requests)
        if any(m.text == VISUAL_OSCILLATION_PIVOT_PROMPT for m in req.messages)
    )
    assert first_seen == VISUAL_OSCILLATION_WINDOW
    # Zero prefix wipe: request 10's prefix matches request 9 verbatim (append-only).
    assert stream_25.requests[10].messages[: len(stream_25.requests[9].messages)] == (
        stream_25.requests[9].messages
    )

    # 2. Negative control: one-way transition AAAAA -> BBBBB -> 0 oscillation nudges.
    calls_10 = [("click", {"x": 50 + i, "y": 150}) for i in range(10)]
    imgs_one_way = [_screen_state(0 if i < 5 else 1, clock_shade=50 + i * 15) for i in range(10)]
    _, _, _, end_one_way = await run_calls(calls_10, results=imgs_one_way)
    assert not any(
        isinstance(m, Message) and m.text == VISUAL_OSCILLATION_PIVOT_PROMPT
        for m in end_one_way.messages
    )

    # 3. Negative control: 4 transitions in 10 frames (below MIN_TRANSITIONS=5) -> 0 nudges.
    #    Sequence: A, A, B, B, A, A, B, B, A, A (exactly 4 state changes).
    pattern_4_transitions = [0, 0, 1, 1, 0, 0, 1, 1, 0, 0]
    imgs_4_trans = [
        _screen_state(v, clock_shade=50 + i * 10) for i, v in enumerate(pattern_4_transitions)
    ]
    _, _, _, end_4_trans = await run_calls(calls_10, results=imgs_4_trans)
    assert not any(
        isinstance(m, Message) and m.text == VISUAL_OSCILLATION_PIVOT_PROMPT
        for m in end_4_trans.messages
    )

    # 4. Negative control: 10 distinct progressing screens -> 0 oscillation nudges.
    imgs_prog = [_screen_state(i, clock_shade=50 + i * 15) for i in range(10)]
    _, _, _, end_prog = await run_calls(calls_10, results=imgs_prog)
    assert not any(
        isinstance(m, Message) and m.text == VISUAL_OSCILLATION_PIVOT_PROMPT
        for m in end_prog.messages
    )

    # 5. A/B oscillation with a blinking 1-px vertical text caret inside the
    #    content region: ``A_caret_on`` vs ``A_caret_off`` have distinct SHA-256
    #    digests, yet perceptual similarity against ``_recent_visual_states``
    #    collapses them to 2 states and triggers oscillation at step 10!
    def _jittered_state(variant: int, caret_on: bool) -> list[ImageContent]:
        img = Image.new("RGB", (640, 360), (240, 242, 246))
        draw = ImageDraw.Draw(img)
        draw.rectangle((40, 36, 600, 320), fill=(255, 255, 255), outline=(180, 186, 196))
        x0 = 80 if variant == 0 else 280
        color = (40, 90, 180) if variant == 0 else (180, 70, 50)
        draw.rectangle((x0, 70, x0 + 180, 220), fill=color, outline=(10, 14, 22))
        if caret_on:
            draw.line((500, 245, 500, 261), fill=(20, 24, 32), width=1)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return [
            ImageContent(
                data=base64.b64encode(buf.getvalue()).decode("ascii"), mime_type="image/png"
            )
        ]

    # Alternate A(on), B(on), A(off), B(off)... over 10 frames:
    # 4 distinct SHA-256 digests, only 2 perceptual UI states!
    imgs_jittered = [_jittered_state(i % 2, caret_on=((i // 2) % 2 == 0)) for i in range(10)]
    _, _, _, end_jittered = await run_calls(calls_10, results=imgs_jittered)
    assert end_jittered.error is None
    assert any(
        isinstance(m, Message) and m.text == VISUAL_OSCILLATION_PIVOT_PROMPT
        for m in end_jittered.messages
    )


@pytest.mark.asyncio
async def test_read_and_non_gui_desktop_helpers_never_trigger_gui_steps_or_oscillation() -> None:
    """Gen 11 PR 11-A: ``read``/``read_file`` PNG reads and read-only desktop
    helpers (``desktop_inspect_region``, ``desktop_ui_tree``) never increment
    ``gui_tool_steps`` and never feed visual oscillation or stagnation nudges."""
    # 1. Direct name and step classification checks (including MCP-prefixed forms).
    for non_gui in (
        "desktop_start_service",
        "mcp__desktop_start_service",
        "desktop_ask_user",
        "mcp__desktop_ask_user",
        "desktop_inspect_region",
        "mcp__desktop_inspect_region",
        "desktop_ui_tree",
        "mcp__desktop_ui_tree",
        "read",
        "read_file",
    ):
        assert not _is_gui_tool_name(non_gui), non_gui

    for gui in ("desktop_actions", "mcp__desktop_actions", "browser", "mcp__browser_click"):
        assert _is_gui_tool_name(gui), gui

    sample_img: list[Content] = list(_screen_state(0))
    for excluded_tool in (
        "read",
        "read_file",
        "desktop_inspect_region",
        "mcp__desktop_inspect_region",
        "desktop_ui_tree",
        "mcp__desktop_ui_tree",
    ):
        call = ToolCall(id="c1", name=excluded_tool, arguments={})
        res = ToolResult(tool_call_id="c1", tool_name=excluded_tool, content=sample_img)
        assert not _is_gui_tool_step([call], [res]), excluded_tool

    # Mixed batch: read PNG + bash -> False; read PNG + desktop_actions -> True.
    read_call = ToolCall(id="r1", name="read", arguments={"path": "sheet.png"})
    read_res = ToolResult(tool_call_id="r1", tool_name="read", content=sample_img)
    bash_call = ToolCall(id="b1", name="bash", arguments={"command": "ls"})
    bash_res = ToolResult(tool_call_id="b1", tool_name="bash", content=[TextContent(text="ok")])
    assert not _is_gui_tool_step([read_call, bash_call], [read_res, bash_res])

    gui_call = ToolCall(id="g1", name="mcp__desktop_actions", arguments={"actions": []})
    gui_res = ToolResult(
        tool_call_id="g1", tool_name="mcp__desktop_actions", content=[TextContent(text="ok")]
    )
    assert _is_gui_tool_step([read_call, gui_call], [read_res, gui_res])

    # 2. 55 turns of reading alternating PNG contact sheets (with bash in tool surface):
    #    0 GUI efficiency nudges at step 50, 0 visual oscillation nudges, 0 stagnation nudges.
    calls_read_pngs = [("bash", {"command": "ls"})] + [
        ("read", {"path": f"/tmp/frame_{i}.png"}) for i in range(54)
    ]
    results_read_pngs: list[list[Any]] = [[TextContent(text="ok")]] + [
        _screen_state(i % 2, clock_shade=60 + i * 3) for i in range(54)
    ]
    _, _, _, end_read = await run_calls(
        calls_read_pngs, results=results_read_pngs, autonomous_checkpoints=True
    )
    assert end_read.error is None
    assert not any(
        isinstance(m, Message)
        and (
            m.text.startswith("GUI efficiency check")
            or m.text == VISUAL_OSCILLATION_PIVOT_PROMPT
            or m.text == VISUAL_STAGNATION_PIVOT_PROMPT
        )
        for m in end_read.messages
    )

    # 3. 55 turns of mcp__desktop_inspect_region alternating between 2 zoomed crops:
    #    0 GUI efficiency nudges at step 50, 0 visual oscillation nudges, 0 stagnation nudges.
    calls_inspect = [("bash", {"command": "ls"})] + [
        ("mcp__desktop_inspect_region", {"x": 10 + i, "y": 20, "w": 200, "h": 120})
        for i in range(54)
    ]
    _, _, _, end_inspect = await run_calls(
        calls_inspect, results=results_read_pngs, autonomous_checkpoints=True
    )
    assert end_inspect.error is None
    assert not any(
        isinstance(m, Message)
        and (
            m.text.startswith("GUI efficiency check")
            or m.text == VISUAL_OSCILLATION_PIVOT_PROMPT
            or m.text == VISUAL_STAGNATION_PIVOT_PROMPT
        )
        for m in end_inspect.messages
    )


@pytest.mark.asyncio
async def test_intervening_shell_or_file_write_resets_visual_oscillation_window() -> None:
    """Gen 11 PR 11-A: legitimate A/B side-by-side GUI comparisons separated by
    ``bash``/``eval``/``write``/``edit`` clear ``_recent_visual_digests`` and
    never trigger false visual oscillation nudges."""
    calls: list[tuple[str, dict[str, Any]]] = []
    results: list[list[Any]] = []
    work_tools = [
        ("edit", {"path": "chart.py", "target": "a", "replacement": "b"}),
        ("bash", {"command": "python3 render.py"}),
        ("write", {"path": "out.css", "content": "body {}"}),
        ("eval", {"code": "len([1, 2, 3])"}),
    ]
    # 5 blocks of 6 alternating A/B GUI frames (30 GUI frames total, 25 transitions if unreset),
    # separated by non-GUI shell/file work so no uninterrupted window ever reaches 10 frames.
    step_idx = 0
    for block_idx in range(5):
        for frame_idx in range(6):
            calls.append(("mcp__desktop_actions", {"x": 100 + step_idx, "y": 200}))
            results.append(_screen_state(frame_idx % 2, clock_shade=50 + step_idx * 4))
            step_idx += 1
        if block_idx < len(work_tools):
            tool_name, args = work_tools[block_idx]
            calls.append((tool_name, args))
            results.append([TextContent(text=f"work-{block_idx}")])

    _, _, _, end_ab = await run_calls(calls, results=results)
    assert end_ab.error is None
    assert not any(
        isinstance(m, Message) and m.text == VISUAL_OSCILLATION_PIVOT_PROMPT
        for m in end_ab.messages
    )


@pytest.mark.asyncio
async def test_autonomous_strategic_checkpoint_fires_at_65_and_120_only_when_enabled() -> None:
    """High-step strategic checkpoints fire at steps 65 and 120 only when
    ``autonomous_checkpoints=True``, fire 0 times on <65-step turns, append
    without wiping the prefix, and stay hidden from ``last_user_request``."""
    assert AUTONOMOUS_CHECKPOINT_STEPS == (65, 120)

    # 1. Below threshold (64 steps) with autonomous_checkpoints=True -> 0 checkpoints.
    calls_64 = [("probe", {"step": i}) for i in range(64)]
    results_64 = [[TextContent(text=f"out-{i}")] for i in range(64)]
    _, _, _, end_64 = await run_calls(calls_64, results=results_64, autonomous_checkpoints=True)
    assert end_64.error is None
    assert not any(
        isinstance(m, Message) and m.text.startswith("Strategic checkpoint (step ")
        for m in end_64.messages
    )

    # 2. 125 steps with autonomous_checkpoints=True -> fires exactly at steps 65 and 120.
    calls_125 = [("probe", {"step": i}) for i in range(125)]
    results_125 = [[TextContent(text=f"out-{i}")] for i in range(125)]
    stream_125, _, _, end_125 = await run_calls(
        calls_125, results=results_125, autonomous_checkpoints=True
    )
    assert end_125.error is None
    checkpoints = [
        m
        for m in end_125.messages
        if isinstance(m, Message) and m.text.startswith("Strategic checkpoint (step ")
    ]
    assert [m.text for m in checkpoints] == [
        autonomous_checkpoint_prompt(step) for step in AUTONOMOUS_CHECKPOINT_STEPS
    ]
    assert all((m.provider_payload or {}).get(RENDERED_INJECTION_KEY) is True for m in checkpoints)
    assert all(is_harness_injection(m) for m in checkpoints)
    # Never mistaken for a user instruction by guardrails.last_user_request.
    assert last_user_request([Message.user("Stop instance"), *checkpoints]) == "Stop instance"

    # First appearance in provider requests is right after step 65 (request index 65)
    # and step 120 (request index 120), with zero prefix wipe.
    for step in AUTONOMOUS_CHECKPOINT_STEPS:
        expected_text = autonomous_checkpoint_prompt(step)
        req_idx = next(
            idx
            for idx, req in enumerate(stream_125.requests)
            if any(m.text == expected_text for m in req.messages)
        )
        assert req_idx == step
        assert (
            stream_125.requests[req_idx].messages[: len(stream_125.requests[req_idx - 1].messages)]
            == stream_125.requests[req_idx - 1].messages
        )

    # 3. Interactive / default (autonomous_checkpoints=False) -> 0 checkpoints even at 125 steps.
    _, _, _, end_interactive = await run_calls(
        calls_125, results=results_125, autonomous_checkpoints=False
    )
    assert end_interactive.error is None
    assert not any(
        isinstance(m, Message) and m.text.startswith("Strategic checkpoint (step ")
        for m in end_interactive.messages
    )


@pytest.mark.asyncio
async def test_session_gates_autonomous_checkpoints_off_when_ask_handler_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``Session`` enables ``autonomous_checkpoints`` on headless/no-ask runs
    and keeps it ``False`` on interactive sessions with an ``ask`` handler."""
    seen_flags: list[bool] = []

    from local_operator.harness import loop as loop_mod

    real_run = loop_mod.AgentLoop.run

    def spy_run(
        self: Any, prompts: Any, context: Any, config: Any, *args: Any, **kwargs: Any
    ) -> Any:
        seen_flags.append(bool(config.autonomous_checkpoints))
        return real_run(self, prompts, context, config, *args, **kwargs)

    monkeypatch.setattr(loop_mod.AgentLoop, "run", spy_run)

    def _stream(_req: Any, _sig: Any) -> Any:
        async def _gen() -> Any:
            yield StreamTextDelta(delta="done")
            yield StreamEndEvent(stop_reason="stop")

        return _gen()

    model = ModelSpec(provider="test", model_id="m", context_window=100_000)

    # Headless / autonomous session (no ask handler).
    headless = Session(
        model=model,
        stream_fn=_stream,
        tools=[],
        cwd=str(tmp_path),
        transcript=Transcript(tmp_path / "headless"),
        system_blocks_provider=lambda: ["sys"],
    )
    try:
        await headless.prompt("run task")
    finally:
        await headless.dispose()

    # Interactive session with ask handler installed.
    interactive = Session(
        model=model,
        stream_fn=_stream,
        tools=[],
        cwd=str(tmp_path),
        transcript=Transcript(tmp_path / "interactive"),
        system_blocks_provider=lambda: ["sys"],
    )

    async def _ask(_req: Any) -> Any:  # pragma: no cover
        raise AssertionError("not called")

    interactive.set_ask_handler(_ask)
    try:
        await interactive.prompt("chat task")
    finally:
        await interactive.dispose()

    assert seen_flags == [True, False]


@pytest.mark.asyncio
async def test_autonomous_checkpoint_gui_ratio_pivots_at_65_and_120_only_when_gui_dominant() -> (
    None
):
    """Strategic checkpoints at steps 65 and 120 emit the specialized GUI-pivot
    prompt (naming ``gui_steps/step`` and never pressuring premature finalization)
    iff ``gui_tool_steps >= 0.75 * tool_steps``, preserving zero prefix wipe,
    injection stamping, and non-GUI / short runs."""
    assert AUTONOMOUS_GUI_CHECKPOINT_RATIO == pytest.approx(0.75)

    # Exact threshold boundaries: 48/65 (73.85%) -> standard; 49/65 (75.38%) -> GUI pivot.
    assert "GUI/browser actions" not in autonomous_checkpoint_prompt(65, gui_steps=48)
    gui_65 = autonomous_checkpoint_prompt(65, gui_steps=49)
    assert gui_65.startswith("Strategic checkpoint (step 65):")
    assert "49/65" in gui_65
    assert "direct shell/CLI" in gui_65
    assert "or finalize" not in gui_65

    assert "GUI/browser actions" not in autonomous_checkpoint_prompt(120, gui_steps=89)
    gui_120 = autonomous_checkpoint_prompt(120, gui_steps=90)
    assert gui_120.startswith("Strategic checkpoint (step 120):")
    assert "90/120" in gui_120
    assert "or finalize" not in gui_120

    # 1. GUI-dominant run via tool names (``mcp__desktop_actions`` + ``browser``)
    #    even when results are text-only: 15 bash steps + 110 GUI steps ->
    #    at step 65: 50/65 (76.9%); at step 120: 105/120 (87.5%).
    calls_gui_125 = [("bash", {"cmd": f"echo {i}"}) for i in range(15)] + [
        (
            "mcp__desktop_actions" if i % 2 == 0 else "browser",
            {"action": "click", "i": i},
        )
        for i in range(110)
    ]
    results_gui_125 = [[TextContent(text=f"ok-{i}")] for i in range(125)]
    stream_gui, _, _, end_gui = await run_calls(
        calls_gui_125, results=results_gui_125, autonomous_checkpoints=True
    )
    assert end_gui.error is None
    gui_checkpoints = [
        m
        for m in end_gui.messages
        if isinstance(m, Message) and m.text.startswith("Strategic checkpoint (step ")
    ]
    assert [m.text for m in gui_checkpoints] == [
        autonomous_checkpoint_prompt(65, gui_steps=50),
        autonomous_checkpoint_prompt(120, gui_steps=105),
    ]
    assert "50/65" in gui_checkpoints[0].text
    assert "105/120" in gui_checkpoints[1].text
    assert all(
        (m.provider_payload or {}).get(RENDERED_INJECTION_KEY) is True for m in gui_checkpoints
    )
    assert all(is_harness_injection(m) for m in gui_checkpoints)
    assert last_user_request([Message.user("Finish form"), *gui_checkpoints]) == "Finish form"
    # Zero prefix wipe at both checkpoint boundaries.
    for step, expected_text in (
        (65, autonomous_checkpoint_prompt(65, gui_steps=50)),
        (120, autonomous_checkpoint_prompt(120, gui_steps=105)),
    ):
        req_idx = next(
            idx
            for idx, req in enumerate(stream_gui.requests)
            if any(m.text == expected_text for m in req.messages)
        )
        assert req_idx == step
        assert (
            stream_gui.requests[req_idx].messages[: len(stream_gui.requests[req_idx - 1].messages)]
            == stream_gui.requests[req_idx - 1].messages
        )

    # 2. GUI-dominant run classified via ``ImageContent`` on a generic tool name:
    #    66 distinct frames so visual stagnation/oscillation do not fire.
    def _unique_frame(idx: int) -> list[ImageContent]:
        img = Image.new("RGB", (64, 64), ((idx * 37) % 256, (idx * 73) % 256, (idx * 113) % 256))
        draw = ImageDraw.Draw(img)
        x0 = 4 + (idx % 40)
        y0 = 4 + ((idx // 40) % 3) * 16
        draw.rectangle((x0, y0, x0 + 16, y0 + 16), fill=(255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return [
            ImageContent(
                data=base64.b64encode(buf.getvalue()).decode("ascii"), mime_type="image/png"
            )
        ]

    calls_img = [("custom_screen_tool", {"step": i}) for i in range(66)]
    imgs_66 = [_unique_frame(i) for i in range(66)]
    _, _, _, end_img = await run_calls(calls_img, results=imgs_66, autonomous_checkpoints=True)
    assert end_img.error is None
    img_checkpoints = [
        m
        for m in end_img.messages
        if isinstance(m, Message) and m.text.startswith("Strategic checkpoint (step ")
    ]
    # Gen 29 P3.1: 66 distinct changing frames -> visual progress is active, so step 65
    # emits the calm progress checkpoint (NO "Stop clicking" derailment!).
    assert [m.text for m in img_checkpoints] == [
        autonomous_checkpoint_prompt(65, gui_steps=65, gui_visually_stalled=False)
    ]
    assert "visual progress is active" in img_checkpoints[0].text
    assert "Stop clicking" not in img_checkpoints[0].text
    assert "65/65" in img_checkpoints[0].text

    # 3. Below 75% threshold (40 GUI + 26 bash -> 40/65 = 61.5%) emits standard checkpoint.
    calls_mixed = [("mcp__desktop_actions", {"i": i}) for i in range(40)] + [
        ("bash", {"i": i}) for i in range(26)
    ]
    results_mixed = [[TextContent(text=f"m-{i}")] for i in range(66)]
    _, _, _, end_mixed = await run_calls(
        calls_mixed, results=results_mixed, autonomous_checkpoints=True
    )
    mixed_checkpoints = [
        m
        for m in end_mixed.messages
        if isinstance(m, Message) and m.text.startswith("Strategic checkpoint (step ")
    ]
    assert [m.text for m in mixed_checkpoints] == [autonomous_checkpoint_prompt(65)]
    assert "GUI/browser actions" not in mixed_checkpoints[0].text

    # 4. Non-GUI desktop MCP helpers (``desktop_start_service``, ``desktop_ask_user``,
    #    ``desktop_inspect_region``, ``desktop_ui_tree``) are excluded from GUI-step counting.
    helper_names = (
        "mcp__desktop_start_service",
        "mcp__desktop_ask_user",
        "mcp__desktop_inspect_region",
        "mcp__desktop_ui_tree",
    )
    calls_helpers = [(helper_names[i % len(helper_names)], {"i": i}) for i in range(66)]
    _, _, _, end_helpers = await run_calls(
        calls_helpers, results=results_mixed, autonomous_checkpoints=True
    )
    helper_checkpoints = [
        m
        for m in end_helpers.messages
        if isinstance(m, Message) and m.text.startswith("Strategic checkpoint (step ")
    ]
    assert [m.text for m in helper_checkpoints] == [autonomous_checkpoint_prompt(65)]

    # 5. Short GUI runs (<65 steps) emit zero strategic checkpoints.
    calls_short = [("mcp__desktop_actions", {"i": i}) for i in range(20)]
    results_short = [[TextContent(text=f"s-{i}")] for i in range(20)]
    _, _, _, end_short = await run_calls(
        calls_short, results=results_short, autonomous_checkpoints=True
    )
    assert not any(
        isinstance(m, Message) and m.text.startswith("Strategic checkpoint (step ")
        for m in end_short.messages
    )


@pytest.mark.asyncio
async def test_step35_early_gui_runaway_checkpoint_gates_and_preserves_65_120() -> None:
    """Early GUI-runaway checkpoint fires at most once when ``gui_steps >= 32``
    at step 40, ``autonomous_checkpoints=True``, and workspace/shell tools exist;
    preserves zero prefix wipe and steps 65/120."""
    assert AUTONOMOUS_GUI_EARLY_CHECKPOINT_STEP == 40
    assert AUTONOMOUS_GUI_EARLY_MIN_STEPS == 32

    # 1) Exact positive boundary: 8 bash + 32 GUI = 32/40 GUI steps (plus 30 more bash to hit 70)
    #    -> fires early GUI efficiency check ONCE at step 40 AND still fires step 65 checkpoint.
    calls_70 = (
        [("bash", {"i": i}) for i in range(8)]
        + [("mcp__desktop_actions", {"i": i}) for i in range(32)]
        + [("bash", {"i": i + 100}) for i in range(30)]
    )
    results_70 = [[TextContent(text=f"r-{i}")] for i in range(70)]
    stream_70, _, _, end_70 = await run_calls(
        calls_70, results=results_70, autonomous_checkpoints=True
    )
    assert end_70.error is None
    early_msgs = [
        m
        for m in end_70.messages
        if isinstance(m, Message) and m.text.startswith("GUI efficiency check (step 40):")
    ]
    assert len(early_msgs) == 1
    assert early_msgs[0].text == autonomous_gui_early_checkpoint_prompt(40, gui_steps=32)
    assert (early_msgs[0].provider_payload or {}).get(RENDERED_INJECTION_KEY) is True
    assert is_harness_injection(early_msgs[0])
    assert last_user_request([Message.user("Finish form"), *early_msgs]) == "Finish form"
    # Zero prefix wipe right after step 40 (request index 40).
    req_idx = next(
        idx
        for idx, req in enumerate(stream_70.requests)
        if any(m.text == early_msgs[0].text for m in req.messages)
    )
    assert req_idx == 40
    assert (
        stream_70.requests[req_idx].messages[: len(stream_70.requests[req_idx - 1].messages)]
        == stream_70.requests[req_idx - 1].messages
    )
    # Step-65 checkpoint remains intact!
    assert any(
        isinstance(m, Message) and m.text.startswith("Strategic checkpoint (step 65):")
        for m in end_70.messages
    )

    # 2) Below threshold (31/40 GUI + 9 bash + 10 more) -> 0 early GUI checkpoints.
    calls_19 = (
        [("bash", {"i": i}) for i in range(9)]
        + [("mcp__desktop_actions", {"i": i}) for i in range(31)]
        + [("bash", {"i": i + 50}) for i in range(10)]
    )
    results_50 = [[TextContent(text=f"b-{i}")] for i in range(50)]
    _, _, _, end_19 = await run_calls(calls_19, results=results_50, autonomous_checkpoints=True)
    assert not any(
        isinstance(m, Message) and m.text.startswith("GUI efficiency check (step ")
        for m in end_19.messages
    )

    # 3) Disabled when autonomous_checkpoints=False.
    _, _, _, end_off = await run_calls(
        calls_70[:45], results=results_50[:45], autonomous_checkpoints=False
    )
    assert not any(
        isinstance(m, Message) and m.text.startswith("GUI efficiency check (step ")
        for m in end_off.messages
    )

    # 4) Disabled when NO workspace/shell tools exist in context.tools (GUI-only tool list).
    calls_gui_only = [("mcp__desktop_actions", {"i": i}) for i in range(45)]
    _, _, _, end_gui_only = await run_calls(
        calls_gui_only, results=results_50[:45], autonomous_checkpoints=True
    )
    assert not any(
        isinstance(m, Message) and m.text.startswith("GUI efficiency check (step ")
        for m in end_gui_only.messages
    )


def test_gen15_gui_checkpoints_respect_explicit_gui_only_task_rules() -> None:
    """Step-35 and step-65/120 checkpoints must never override explicit GUI-only task rules."""
    rule_clause = "respecting any task rule against programmatic/API/DOM bypasses"
    assert rule_clause in autonomous_gui_early_checkpoint_prompt(35, gui_steps=28)
    assert rule_clause in autonomous_checkpoint_prompt(65, gui_steps=50)
    assert rule_clause in autonomous_checkpoint_prompt(65, gui_steps=10)
    assert rule_clause in autonomous_checkpoint_prompt(120, gui_steps=95)
