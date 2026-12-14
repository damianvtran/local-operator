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
    VISUAL_OSCILLATION_PIVOT_PROMPT,
    VISUAL_STAGNATION_PIVOT_PROMPT,
    autonomous_checkpoint_prompt,
    autonomous_gui_early_checkpoint_prompt,
)
from local_operator.harness.rows import is_harness_injection
from local_operator.harness.types import (
    ImageContent,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    TextContent,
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
    step) trigger ``VISUAL_OSCILLATION_PIVOT_PROMPT`` after 8 frames, reset the
    window, cap at 2 nudges, preserve the prefix verbatim, and do not fire on
    one-way transitions or genuine progress."""
    # 1. 24 alternating A/B frames with varying click coords and ticking clock ->
    #    exactly 2 oscillation nudges (after steps 8 and 16, none at 24), 0 stagnation nudges.
    calls_24 = [("click", {"x": 100 + i, "y": 200}) for i in range(24)]
    imgs_24 = [_screen_state(i % 2, clock_shade=40 + i * 8) for i in range(24)]
    stream_24, _, _, end_24 = await run_calls(calls_24, results=imgs_24)
    assert end_24.error is None

    osc_msgs = [
        m
        for m in end_24.messages
        if isinstance(m, Message) and m.text == VISUAL_OSCILLATION_PIVOT_PROMPT
    ]
    assert len(osc_msgs) == MAX_VISUAL_OSCILLATION_NUDGES
    assert all((m.provider_payload or {}).get(RENDERED_INJECTION_KEY) is True for m in osc_msgs)
    assert all(is_harness_injection(m) for m in osc_msgs)
    assert not any(
        isinstance(m, Message) and m.text == VISUAL_STAGNATION_PIVOT_PROMPT for m in end_24.messages
    )

    first_seen = next(
        idx
        for idx, req in enumerate(stream_24.requests)
        if any(m.text == VISUAL_OSCILLATION_PIVOT_PROMPT for m in req.messages)
    )
    assert first_seen == 8
    # Zero prefix wipe: request 8's prefix matches request 7 verbatim (append-only).
    assert stream_24.requests[8].messages[: len(stream_24.requests[7].messages)] == (
        stream_24.requests[7].messages
    )

    # 2. Negative control: one-way transition AAAA -> BBBB -> 0 oscillation nudges.
    calls_8 = [("click", {"x": 50 + i, "y": 150}) for i in range(8)]
    imgs_one_way = [_screen_state(0 if i < 4 else 1, clock_shade=50 + i * 15) for i in range(8)]
    _, _, _, end_one_way = await run_calls(calls_8, results=imgs_one_way)
    assert not any(
        isinstance(m, Message) and m.text == VISUAL_OSCILLATION_PIVOT_PROMPT
        for m in end_one_way.messages
    )

    # 3. Negative control: 8 distinct progressing screens -> 0 oscillation nudges.
    imgs_prog = [_screen_state(i, clock_shade=50 + i * 15) for i in range(8)]
    _, _, _, end_prog = await run_calls(calls_8, results=imgs_prog)
    assert not any(
        isinstance(m, Message) and m.text == VISUAL_OSCILLATION_PIVOT_PROMPT
        for m in end_prog.messages
    )

    # 4. A/B oscillation with a blinking 1-px vertical text caret inside the
    #    content region: ``A_caret_on`` vs ``A_caret_off`` have distinct SHA-256
    #    digests, yet perceptual similarity against ``_recent_visual_states``
    #    collapses them to 2 states and triggers oscillation at step 8!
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

    # Alternate A(on), B(on), A(off), B(off), A(on), B(on), A(off), B(off):
    # 4 distinct SHA-256 digests, only 2 perceptual UI states!
    imgs_jittered = [_jittered_state(i % 2, caret_on=((i // 2) % 2 == 0)) for i in range(8)]
    _, _, _, end_jittered = await run_calls(calls_8, results=imgs_jittered)
    assert end_jittered.error is None
    assert any(
        isinstance(m, Message) and m.text == VISUAL_OSCILLATION_PIVOT_PROMPT
        for m in end_jittered.messages
    )


@pytest.mark.asyncio
async def test_autonomous_strategic_checkpoint_fires_at_65_and_110_only_when_enabled() -> None:
    """High-step strategic checkpoints fire at steps 65 and 110 only when
    ``autonomous_checkpoints=True``, fire 0 times on <65-step turns, append
    without wiping the prefix, and stay hidden from ``last_user_request``."""
    # 1. Below threshold (64 steps) with autonomous_checkpoints=True -> 0 checkpoints.
    calls_64 = [("probe", {"step": i}) for i in range(64)]
    results_64 = [[TextContent(text=f"out-{i}")] for i in range(64)]
    _, _, _, end_64 = await run_calls(calls_64, results=results_64, autonomous_checkpoints=True)
    assert end_64.error is None
    assert not any(
        isinstance(m, Message) and m.text.startswith("Strategic checkpoint (step ")
        for m in end_64.messages
    )

    # 2. 115 steps with autonomous_checkpoints=True -> fires exactly at steps 65 and 110.
    calls_115 = [("probe", {"step": i}) for i in range(115)]
    results_115 = [[TextContent(text=f"out-{i}")] for i in range(115)]
    stream_115, _, _, end_115 = await run_calls(
        calls_115, results=results_115, autonomous_checkpoints=True
    )
    assert end_115.error is None
    checkpoints = [
        m
        for m in end_115.messages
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
    # and step 110 (request index 110), with zero prefix wipe.
    for step in AUTONOMOUS_CHECKPOINT_STEPS:
        expected_text = autonomous_checkpoint_prompt(step)
        req_idx = next(
            idx
            for idx, req in enumerate(stream_115.requests)
            if any(m.text == expected_text for m in req.messages)
        )
        assert req_idx == step
        assert (
            stream_115.requests[req_idx].messages[: len(stream_115.requests[req_idx - 1].messages)]
            == stream_115.requests[req_idx - 1].messages
        )

    # 3. Interactive / default (autonomous_checkpoints=False) -> 0 checkpoints even at 115 steps.
    _, _, _, end_interactive = await run_calls(
        calls_115, results=results_115, autonomous_checkpoints=False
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
async def test_autonomous_checkpoint_gui_ratio_pivots_at_65_and_110_only_when_gui_dominant() -> (
    None
):
    """Strategic checkpoints at steps 65 and 110 emit the specialized GUI-pivot
    prompt (naming ``gui_steps/step``) iff ``gui_tool_steps >= 0.75 * tool_steps``,
    preserving zero prefix wipe, injection stamping, and non-GUI / short runs."""
    assert AUTONOMOUS_GUI_CHECKPOINT_RATIO == pytest.approx(0.75)

    # Exact threshold boundaries: 48/65 (73.8%) -> standard; 49/65 (75.4%) -> GUI pivot.
    assert "GUI/browser actions" not in autonomous_checkpoint_prompt(65, gui_steps=48)
    gui_65 = autonomous_checkpoint_prompt(65, gui_steps=49)
    assert gui_65.startswith("Strategic checkpoint (step 65):")
    assert "49/65" in gui_65
    assert "direct shell/CLI" in gui_65

    assert "GUI/browser actions" not in autonomous_checkpoint_prompt(110, gui_steps=82)
    gui_110 = autonomous_checkpoint_prompt(110, gui_steps=83)
    assert gui_110.startswith("Strategic checkpoint (step 110):")
    assert "83/110" in gui_110

    # 1. GUI-dominant run via tool names (``mcp__desktop_actions`` + ``browser``)
    #    even when results are text-only: 15 bash steps + 100 GUI steps ->
    #    at step 65: 50/65 (76.9%); at step 110: 95/110 (86.4%).
    calls_gui_115 = [("bash", {"cmd": f"echo {i}"}) for i in range(15)] + [
        (
            "mcp__desktop_actions" if i % 2 == 0 else "browser",
            {"action": "click", "i": i},
        )
        for i in range(100)
    ]
    results_gui_115 = [[TextContent(text=f"ok-{i}")] for i in range(115)]
    stream_gui, _, _, end_gui = await run_calls(
        calls_gui_115, results=results_gui_115, autonomous_checkpoints=True
    )
    assert end_gui.error is None
    gui_checkpoints = [
        m
        for m in end_gui.messages
        if isinstance(m, Message) and m.text.startswith("Strategic checkpoint (step ")
    ]
    assert [m.text for m in gui_checkpoints] == [
        autonomous_checkpoint_prompt(65, gui_steps=50),
        autonomous_checkpoint_prompt(110, gui_steps=95),
    ]
    assert "50/65" in gui_checkpoints[0].text
    assert "95/110" in gui_checkpoints[1].text
    assert all(
        (m.provider_payload or {}).get(RENDERED_INJECTION_KEY) is True for m in gui_checkpoints
    )
    assert all(is_harness_injection(m) for m in gui_checkpoints)
    assert last_user_request([Message.user("Finish form"), *gui_checkpoints]) == "Finish form"
    # Zero prefix wipe at both checkpoint boundaries.
    for step, expected_text in (
        (65, autonomous_checkpoint_prompt(65, gui_steps=50)),
        (110, autonomous_checkpoint_prompt(110, gui_steps=95)),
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
        draw.rectangle(
            (4 + (idx % 40), 4 + (idx // 40) * 16, 20 + (idx % 40), 20), fill=(255, 255, 255)
        )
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
    assert [m.text for m in img_checkpoints] == [autonomous_checkpoint_prompt(65, gui_steps=65)]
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

    # 4. Non-GUI desktop MCP helpers (``desktop_start_service`` / ``desktop_ask_user``)
    #    are excluded from GUI-step counting.
    calls_helpers = [
        ("mcp__desktop_start_service" if i % 2 == 0 else "mcp__desktop_ask_user", {"i": i})
        for i in range(66)
    ]
    _, _, _, end_helpers = await run_calls(
        calls_helpers, results=results_mixed, autonomous_checkpoints=True
    )
    helper_checkpoints = [
        m
        for m in end_helpers.messages
        if isinstance(m, Message) and m.text.startswith("Strategic checkpoint (step ")
    ]
    assert [m.text for m in helper_checkpoints] == [autonomous_checkpoint_prompt(65)]

    # 5. Short GUI runs (<65 steps) emit zero checkpoints (automation/short runs unaffected).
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
async def test_step35_early_gui_runaway_checkpoint_gates_and_preserves_65_110() -> None:
    """Gen 10: Step-35 early GUI-runaway checkpoint fires at most once when
    ``gui_steps >= 30`` at step 35, ``autonomous_checkpoints=True``, and
    workspace/shell tools exist; preserves zero prefix wipe and steps 65/110."""
    assert AUTONOMOUS_GUI_EARLY_CHECKPOINT_STEP == 35
    assert AUTONOMOUS_GUI_EARLY_MIN_STEPS == 30

    # 1) Exact positive boundary: 5 bash + 30 GUI = 30/35 GUI steps (plus 35 more bash to hit 70)
    #    -> fires early GUI efficiency check ONCE at step 35 AND still fires step 65 checkpoint.
    calls_70 = (
        [("bash", {"i": i}) for i in range(5)]
        + [("mcp__desktop_actions", {"i": i}) for i in range(30)]
        + [("bash", {"i": i + 100}) for i in range(35)]
    )
    results_70 = [[TextContent(text=f"r-{i}")] for i in range(70)]
    stream_70, _, _, end_70 = await run_calls(
        calls_70, results=results_70, autonomous_checkpoints=True
    )
    assert end_70.error is None
    early_msgs = [
        m
        for m in end_70.messages
        if isinstance(m, Message) and m.text.startswith("GUI efficiency check (step 35):")
    ]
    assert len(early_msgs) == 1
    assert early_msgs[0].text == autonomous_gui_early_checkpoint_prompt(35, gui_steps=30)
    assert (early_msgs[0].provider_payload or {}).get(RENDERED_INJECTION_KEY) is True
    assert is_harness_injection(early_msgs[0])
    assert last_user_request([Message.user("Finish form"), *early_msgs]) == "Finish form"
    # Zero prefix wipe right after step 35 (request index 35).
    req_idx = next(
        idx
        for idx, req in enumerate(stream_70.requests)
        if any(m.text == early_msgs[0].text for m in req.messages)
    )
    assert req_idx == 35
    assert (
        stream_70.requests[req_idx].messages[: len(stream_70.requests[req_idx - 1].messages)]
        == stream_70.requests[req_idx - 1].messages
    )
    # Existing step-65 checkpoint remains intact!
    assert any(
        isinstance(m, Message) and m.text.startswith("Strategic checkpoint (step 65):")
        for m in end_70.messages
    )

    # 2) Below threshold (29/35 GUI + 6 bash + 5 more) -> 0 early GUI checkpoints.
    calls_29 = (
        [("bash", {"i": i}) for i in range(6)]
        + [("mcp__desktop_actions", {"i": i}) for i in range(29)]
        + [("bash", {"i": i + 50}) for i in range(5)]
    )
    results_40 = [[TextContent(text=f"b-{i}")] for i in range(40)]
    _, _, _, end_29 = await run_calls(calls_29, results=results_40, autonomous_checkpoints=True)
    assert not any(
        isinstance(m, Message) and m.text.startswith("GUI efficiency check (step ")
        for m in end_29.messages
    )

    # 3) Disabled when autonomous_checkpoints=False.
    _, _, _, end_off = await run_calls(
        calls_70[:40], results=results_40, autonomous_checkpoints=False
    )
    assert not any(
        isinstance(m, Message) and m.text.startswith("GUI efficiency check (step ")
        for m in end_off.messages
    )

    # 4) Disabled when NO workspace/shell tools exist in context.tools (GUI-only tool list).
    calls_gui_only = [("mcp__desktop_actions", {"i": i}) for i in range(40)]
    _, _, _, end_gui_only = await run_calls(
        calls_gui_only, results=results_40, autonomous_checkpoints=True
    )
    assert not any(
        isinstance(m, Message) and m.text.startswith("GUI efficiency check (step ")
        for m in end_gui_only.messages
    )
