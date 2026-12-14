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
    MAX_VISUAL_OSCILLATION_NUDGES,
    VISUAL_OSCILLATION_PIVOT_PROMPT,
    VISUAL_STAGNATION_PIVOT_PROMPT,
    autonomous_checkpoint_prompt,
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
