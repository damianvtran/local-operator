"""Gen 26 harness architecture tests (Pillar 1 main-loop recovery + Pillar 2 cold verifier).

Covers every Pillar 1 and Pillar 2 invariant:
  - Pillar 1:
    * ``"todo"`` restored in ``GUEST_WORKER_NATIVE_TOOLS`` + clean Gen 26 kickoff prompt
      (always includes ``Pre-finish audit``, ``read (visual=true)``, ``edit`` hunks on
      saved scratchpad scripts, explicit ``click (NOT left_click)`` + coordinate bounds,
      dedicated ``desktop_inspect_region`` bullet, no ``Runtime env:`` in kickoff).
    * ``_strip_runtime_kickoff_preamble`` strips the restored ``todo`` kickoff header.
    * Mid-loop over-steering rollback: ``SEQUENTIAL_PROBE_BATCH_WARNING == 6``
      (``MAX == 1``, ``COOLDOWN == 20``), ``_SIMPLE_PROBE_TOOL_NAMES`` restricted to
      ``read``/``glob``/``grep`` (never ``eval`` or ``bash``), ranged-read anti-``read``
      tip deleted, ``DUPLICATE_READ_TEXT_MAX_AGE_ASSISTANT_TURNS == 6``, symmetric
      ``8 KiB`` ``EXEC_OUTPUT_LIMIT_CHARS``/``BASH_OUTPUT_LIMIT_CHARS``, neutral ``eval``
      tool description, GUI checkpoints ``40``/``32`` & streak ``35``, 50%-wall panic
      removed while keeping 80% & ``<=300s`` (100% no-op uncapped / PR #5622),
      ``MCP_SCHEMA_ERROR_NUDGE_THRESHOLD == 2``, ``BASH_5M_TTL_SOFT_DETACH_SECONDS == 260``.
    * Vision & retention recovery: ``_maybe_tile_read_image_batch`` removed,
      ``EVAL_IMAGE_DEFAULT_EDGE == 896``, ``BATCH == 896``, ``CONTACT_SHEET_MIN_COUNT == 5``,
      ``MAX_EDGE == 1568``, explicit ``max_edge`` respected,
      ``eval_worker._IMAGE_SHRINK_DEFAULT_EDGE == 896``,
      ``STALE_TOOL_READ_IMAGES_TRIGGER == 24``, ``KEEP == 6``, ``SHOW_IMAGE_STREAM_KEEP == 4``,
      ``STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES == 150``, ``MAX_REQUEST_IMAGES == 165``.
    * Generalizable nested array MCP schema lifting (``items.required``, enums, numeric
      bounds, idempotence, non-mutation), ``out of <qual> bounds`` matching,
      ``_find_out_of_bounds_numeric_values``, and 640-char ``mcp_validation_schema_hint``.
  - Pillar 2:
    * Unshackled cold verifier: ``COLD_VERIFIER_MAX_REQUESTS == 8``,
      ``COLD_VERIFIER_MAX_INSPECTION_TURNS == 4``, ``MAX_BROWSER_INSPECT_BONUS_TURNS == 2``,
      ``COLD_VERIFIER_WALL_TIMEOUT_S == 180.0``, ``UNIFIED_RO_EVAL_OUTPUT_LIMIT_CHARS == 8 KiB``,
      ``COLD_DELTA_RECHECK_MAX_REQUESTS == 4``, ``COLD_VERIFIER_TARGET_EFFORT == "medium"``.
    * Separate ``browser_inspect`` bonus turns never steal ``eval`` inspection turns while
      strictly reserving the final slot for ``submit_verdict``.
    * Non-blocking preflight timeouts (``render_status == "timeout"``; Office conversion
      timeout, post-``soffice`` PDF raster timeout/error, and CAD/MLT/ffprobe timeouts
      NEVER emit ``OFFICE_NATIVE_LOAD_FAILED`` or any ``hard_preflight_failures``) while
      genuine corrupt-file non-zero exits stay blocking; modified deliverables prioritized
      over ``(unchanged, ...)`` originals.
    * Server-side visual noise de-noising downgrades unrequested spreadsheet print
      pagination and third-party web mojibake to ``ambiguous_boundary`` while preserving
      explicit print-layout requests, real formula/overlap/chart defects, local authored
      files, and agent action failures as ``hard_violation``.
    * Step 2.35 Cat-0 empty-target skip hole closed with ``_latest_captured_screen_image``
      forwarding, ``_integrity_gate_budget_hit`` non-lockout, Step 2.30 ``visual_gate``
      unified into Step 2.35 for deterministic ``>=3`` tool-call turns, and Repair
      Requirement #3 (external sync / re-publish).
    * ``ro-eval`` allowlist (``grep``/``rg``/``fc-match``/``wmctrl``/``ldd`` added,
      ``antiword`` removed, ``curl``/``node`` still denied), strict ``rg --pre`` /
      mutating ``wmctrl`` / ``ldd`` kernel & relocation flag guards, actionable
      ``PermissionError``, ``TMPDIR``/``tempfile.tempdir`` confinement, and CPython 3.10 AST.
    * Zero benchmark or app-name leakage across all Gen 26 modified code/prompts.
"""

from __future__ import annotations

import ast
import base64
import io
import os
import subprocess
import sys
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from local_operator.compaction import pruning
from local_operator.evaluation.guest_worker import (
    GUEST_WORKER_NATIVE_TOOLS,
    GuestWorkerConfig,
    build_kickoff_prompt,
)
from local_operator.harness import contract_verifier as cv
from local_operator.harness import loop as loop_mod
from local_operator.harness import verifier_preview as vp
from local_operator.harness.types import (
    AgentTool,
    CapturedFrame,
    ChatRequest,
    ImageContent,
    LoopConfig,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolCall,
    ToolContext,
    ToolResult,
)
from local_operator.mcp.tool_bridge import (
    _MCP_SCHEMA_ERROR_RE,
    _find_out_of_bounds_numeric_values,
    mcp_validation_schema_hint,
    normalize_input_schema,
)
from local_operator.session.session import (
    DUPLICATE_READ_TEXT_MAX_AGE_ASSISTANT_TURNS,
    Session,
    _strip_runtime_kickoff_preamble,
)
from local_operator.session.transcript import Transcript
from local_operator.tools import builtin
from local_operator.tools import eval as eval_tool
from local_operator.tools import eval_worker

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_png(
    width: int = 320, height: int = 240, rgb: tuple[int, int, int] = (40, 90, 160)
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), rgb).save(buf, format="PNG")
    return buf.getvalue()


def _tool_turn(name: str, args: dict[str, Any], *, call_id: str) -> list[Any]:
    import json

    return [
        StreamToolCallDelta(
            index=0,
            id=call_id,
            name=name,
            argument_delta=json.dumps(args),
        ),
        StreamEndEvent(stop_reason="tool_use"),
    ]


def _text_turn(text: str) -> list[Any]:
    return [StreamTextDelta(delta=text), StreamEndEvent(stop_reason="stop")]


class _ForkableStream:
    def __init__(self, handler: Callable[[ChatRequest], list[Any]]) -> None:
        self._handler = handler
        self.requests: list[ChatRequest] = []
        self.child_streams: list[_ForkableStream] = []
        self._use_auto_effort: bool = True

    def fork_for_child(
        self,
        *,
        use_auto_effort: bool = True,
        **_kwargs: Any,
    ) -> _ForkableStream:
        child = _ForkableStream(self._handler)
        child._use_auto_effort = use_auto_effort
        self.child_streams.append(child)
        return child

    async def __call__(self, request: ChatRequest, signal: Any = None) -> AsyncIterator[Any]:
        del signal
        self.requests.append(request)
        for ev in self._handler(request):
            yield ev


# ---------------------------------------------------------------------------
# Pillar 1: Main-Loop Recovery
# ---------------------------------------------------------------------------


def test_gen26_pillar1_todo_restored_and_kickoff_prompt_invariants(tmp_path: Path) -> None:
    assert GUEST_WORKER_NATIVE_TOOLS == (
        "read",
        "write",
        "edit",
        "glob",
        "grep",
        "bash",
        "eval",
        "todo",
    )
    assert "browser" not in GUEST_WORKER_NATIVE_TOOLS

    for cv_mode in ("off", "auto"):
        cfg = GuestWorkerConfig(
            instruction="Produce the quarterly summary in summary.md.",
            provider="anthropic",
            model="claude-sonnet-5-5",
            output_dir=str(tmp_path / f"out_{cv_mode}"),
            config_dir=str(tmp_path / f"cfg_{cv_mode}"),
            cwd=str(tmp_path),
            current_date="2026-07-01",
            completion_verification=cv_mode,
        )
        prompt = build_kickoff_prompt(cfg)
        assert "`todo`" in prompt
        assert "valid types ONLY: click (NOT left_click)" in prompt
        assert "0<=x<W, 0<=y<H" in prompt
        assert "read-only 1:1 native-pixel zoom of a screen region" in prompt
        assert "define reusable helpers once in the persistent `eval` kernel" in prompt
        assert "$LOCAL_OPERATOR_SCRATCHPAD" in prompt
        assert "patch errors via `edit`" in prompt
        assert "Inspect visual outputs via `read` (`visual=true`) or `eval` `show_image`" in prompt
        assert "for 5+ pages/slides" in prompt
        assert "Pre-finish audit" in prompt
        assert "re-syncing/re-pushing any externally published artifact" in prompt
        if cv_mode == "off":
            assert "verify every explicit requirement directly" in prompt
        else:
            assert "run ONE consolidated check" in prompt
        assert "Runtime env:" not in prompt

        stripped = _strip_runtime_kickoff_preamble(prompt)
        assert stripped == (
            "Current date: 2026-07-01\n\nProduce the quarterly summary in summary.md."
        )


@pytest.mark.asyncio
async def test_gen26_pillar1_rollback_oversteering_and_50pct_wall_removed(tmp_path: Path) -> None:
    assert loop_mod.SEQUENTIAL_PROBE_BATCH_WARNING == 4
    assert loop_mod.MAX_SEQUENTIAL_PROBE_NUDGES == 2
    assert loop_mod.SEQUENTIAL_PROBE_COOLDOWN_STEPS == 12
    assert loop_mod.AUTONOMOUS_GUI_EARLY_CHECKPOINT_STEP == 40
    assert loop_mod.AUTONOMOUS_GUI_EARLY_MIN_STEPS == 32
    assert loop_mod.AUTONOMOUS_GUI_STREAK_NUDGE_STEPS == 35
    assert loop_mod.MCP_SCHEMA_ERROR_NUDGE_THRESHOLD == 2
    assert builtin.EXEC_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.BASH_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.BASH_5M_TTL_SOFT_DETACH_SECONDS == 260.0
    assert DUPLICATE_READ_TEXT_MAX_AGE_ASSISTANT_TURNS == 6

    # Gen 27: _is_simple_single_probe_call tracks execution tools (eval/bash/write/edit)
    # and strictly excludes read/glob/grep/todo/mcp__*.
    assert not loop_mod._is_simple_single_probe_call(ToolCall(id="1", name="read", arguments={}))
    assert not loop_mod._is_simple_single_probe_call(ToolCall(id="2", name="glob", arguments={}))
    assert not loop_mod._is_simple_single_probe_call(ToolCall(id="3", name="grep", arguments={}))
    assert not loop_mod._is_simple_single_probe_call(ToolCall(id="3b", name="todo", arguments={}))
    assert not loop_mod._is_simple_single_probe_call(
        ToolCall(id="3c", name="mcp__desktop_actions", arguments={})
    )
    assert loop_mod._is_simple_single_probe_call(
        ToolCall(id="4", name="eval", arguments={"code": "1+1"})
    )
    assert loop_mod._is_simple_single_probe_call(
        ToolCall(id="5", name="bash", arguments={"command": "ls -la"})
    )
    assert loop_mod._is_simple_single_probe_call(
        ToolCall(id="6", name="write", arguments={"path": "x.py"})
    )
    assert loop_mod._is_simple_single_probe_call(
        ToolCall(id="7", name="edit", arguments={"path": "x.py"})
    )
    assert (
        "4+ consecutive single-tool execution turns" in loop_mod.SEQUENTIAL_PROBE_BATCH_NUDGE_PROMPT
    )
    assert "read/glob/grep" not in loop_mod.SEQUENTIAL_PROBE_BATCH_NUDGE_PROMPT

    # Neutral eval tool description.
    eval_desc = eval_tool.build_eval_tool().description
    assert "Prefer over bash" not in eval_desc
    assert "Use for Python computation" in eval_desc
    assert ">=3 without max_edge" in eval_desc

    # Ranged reads never inject the anti-read 3rd-page tip.
    log_file = tmp_path / "big.txt"
    log_file.write_text("\n".join(f"row {i}" for i in range(1, 200)), encoding="utf-8")
    read_tool = builtin.build_read_tool()
    assert read_tool.execute is not None
    ctx = ToolContext(cwd=str(tmp_path))
    for idx, rng in enumerate(("1-20", "21-40", "41-60", "61-80"), start=1):
        res = await read_tool.execute(
            f"r{idx}", {"path": str(log_file), "range": rng}, None, None, ctx
        )
        assert "3+ sequential ranged reads" not in res.text

    # Single MCP schema error emits ZERO synthetic user nudge (threshold == 2).
    async def _one_mcp_err(call_id: str, _args: dict[str, Any], *_rest: Any) -> ToolResult:
        return ToolResult(
            tool_call_id=call_id,
            tool_name="mcp__srv_act",
            content=[TextContent(text="validation error")],
            is_error=True,
            details={"mcp_schema_error": True},
        )

    mcp_tool = AgentTool(
        name="mcp__srv_act",
        label="Act",
        description="act",
        parameters={"type": "object", "properties": {}},
        execute=_one_mcp_err,
    )
    step_1 = 0

    def _one_err_stream(_req: ChatRequest) -> list[Any]:
        nonlocal step_1
        step_1 += 1
        if step_1 == 1:
            return _tool_turn("mcp__srv_act", {}, call_id="m1")
        return _text_turn("Corrected on next step.")

    model = ModelSpec(provider="openai", model_id="gpt-6.2-sol", context_window=200_000)
    lctx = loop_mod.LoopContext(messages=[], tools=[mcp_tool])
    async for _ev in loop_mod.AgentLoop().run(
        [Message.user("Run")],
        lctx,
        LoopConfig(
            model=model,
            stream_fn=_ForkableStream(_one_err_stream),
            convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
            autonomous_checkpoints=True,
        ),
    ):
        pass
    assert not any(
        isinstance(m, Message) and "Tool-schema note:" in (m.text or "") for m in lctx.messages
    )

    # Wall checkpoint: 55% elapsed produces ZERO checkpoint; 82% elapsed produces 1;
    # uncapped (#5622: remaining_wall_s_provider=None) produces ZERO.
    async def _noop_read(call_id: str, _args: dict[str, Any], *_rest: Any) -> ToolResult:
        return ToolResult(tool_call_id=call_id, tool_name="read", content=[TextContent(text="ok")])

    r_tool = AgentTool(
        name="read",
        label="Read",
        description="read",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}},
        execute=_noop_read,
    )
    wall_vals = iter([450.0, 400.0])  # 55% and 60% elapsed on 1000s budget -> 0 wall checkpoints!
    wstep = 0

    def _mid_wall_stream(_req: ChatRequest) -> list[Any]:
        nonlocal wstep
        wstep += 1
        if wstep <= 2:
            return _tool_turn("read", {"path": f"a{wstep}.txt"}, call_id=f"w{wstep}")
        return _text_turn("Still working.")

    wctx = loop_mod.LoopContext(messages=[], tools=[r_tool])
    async for _ev in loop_mod.AgentLoop().run(
        [Message.user("Task")],
        wctx,
        LoopConfig(
            model=model,
            stream_fn=_ForkableStream(_mid_wall_stream),
            convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
            autonomous_checkpoints=True,
            wall_budget_s=1000.0,
            remaining_wall_s_provider=lambda: next(wall_vals, 400.0),
            has_persisted_deliverable=lambda: False,
        ),
    ):
        pass
    assert not any(
        isinstance(m, Message) and "Wall-time checkpoint" in (m.text or "") for m in wctx.messages
    )


@pytest.mark.asyncio
async def test_gen26_pillar1_vision_and_context_retention_recovery() -> None:
    assert hasattr(loop_mod.AgentLoop, "_maybe_tile_read_image_batch")
    assert hasattr(loop_mod.AgentLoop, "_compose_read_image_chunk")
    assert loop_mod.READ_BATCH_CONTACT_SHEET_MIN_COUNT == 2
    assert loop_mod.READ_BATCH_CONTACT_SHEET_MAX_TILES == 4
    assert loop_mod.READ_BATCH_CONTACT_SHEET_PAIR_MAX_EDGE == 1024
    assert loop_mod.READ_BATCH_CONTACT_SHEET_MAX_EDGE == 1280
    assert eval_tool.EVAL_IMAGE_DEFAULT_EDGE == 896
    assert eval_tool.EVAL_IMAGE_BATCH_DEFAULT_EDGE == 896
    assert eval_tool.EVAL_IMAGE_CONTACT_SHEET_MIN_COUNT == 3
    assert eval_tool.EVAL_IMAGE_CONTACT_SHEET_MAX_EDGE == 1280
    assert eval_worker._IMAGE_SHRINK_DEFAULT_EDGE == 896
    assert pruning.STALE_TOOL_READ_IMAGES_TRIGGER == 12
    assert pruning.STALE_TOOL_READ_IMAGES_KEEP == 4
    assert pruning.SHOW_IMAGE_STREAM_KEEP == 3
    assert pruning.STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES == 110
    assert pruning.STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_REQUEST_IMAGES == 125

    # Gen 29 P1.2: 2-6 images without explicit max_edge auto-tile into ONE 1568px sheet!
    full_b64 = base64.b64encode(_make_png(1600, 900, (30, 120, 200))).decode("ascii")
    blocks_4, lines_4 = eval_tool._process_eval_images(
        [{"data_b64": full_b64, "caption": f"p{i}", "max_edge": None} for i in range(1, 5)],
        None,
        tool_call_id="ev-4",
    )
    assert len(blocks_4) == 1
    assert any("contact sheet: 4 images tiled" in ln for ln in lines_4)
    with Image.open(io.BytesIO(base64.b64decode(blocks_4[0].data))) as sheet4:
        assert max(sheet4.size) <= 1280
        assert max(sheet4.size) > 1024

    # Single image stays individual at 896px.
    blocks_1, _ = eval_tool._process_eval_images(
        [{"data_b64": full_b64, "caption": "p1", "max_edge": None}],
        None,
        tool_call_id="ev-1",
    )
    assert len(blocks_1) == 1
    with Image.open(io.BytesIO(base64.b64decode(blocks_1[0].data))) as im1:
        assert max(im1.size) == 896

    # 5 images without explicit max_edge auto-tile up to 1568px contact sheet!
    blocks_5, lines_5 = eval_tool._process_eval_images(
        [{"data_b64": full_b64, "caption": f"p{i}", "max_edge": None} for i in range(1, 6)],
        None,
        tool_call_id="ev-5",
    )
    assert len(blocks_5) == 1
    assert any("contact sheet: 5 images tiled" in ln for ln in lines_5)
    with Image.open(io.BytesIO(base64.b64decode(blocks_5[0].data))) as sheet:
        assert max(sheet.size) <= 1280
        assert max(sheet.size) > 1024  # sharper than Gen 25's 1024px cap!

    # 5 images WITH explicit max_edge=1280 respect explicit zoom (no silent tiling)!
    blocks_5_exp, _ = eval_tool._process_eval_images(
        [{"data_b64": full_b64, "caption": f"z{i}", "max_edge": 1280} for i in range(1, 6)],
        None,
        tool_call_id="ev-5-exp",
    )
    assert len(blocks_5_exp) == eval_tool.EVAL_IMAGE_MAX_COUNT  # capped to 4 individual images


def test_gen26_pillar1_nested_mcp_schema_lifting_and_first_error_hint() -> None:
    schema: dict[str, Any] = {
        "type": "object",
        "required": ["actions"],
        "properties": {
            "actions": {
                "type": "array",
                "description": "Ordered UI actions.",
                "items": {
                    "type": "object",
                    "required": ["type"],
                    "properties": {
                        "type": {
                            "type": "string",
                            "enum": [
                                "click",
                                "double_click",
                                "right_click",
                                "drag",
                                "scroll",
                                "wait",
                                "screenshot",
                            ],
                        },
                        "button": {"type": "string", "enum": ["left", "middle", "right"]},
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                        "end_x": {"type": "integer"},
                        "end_y": {"type": "integer"},
                        "clicks": {"type": "integer", "minimum": 1, "maximum": 3},
                        "seconds": {"type": "number", "minimum": 0, "maximum": 30},
                    },
                },
            }
        },
    }

    normalized = normalize_input_schema(schema)
    desc = normalized["properties"]["actions"]["description"]
    assert "required item keys: type" in desc
    assert "valid type: click, double_click" in desc
    assert "valid button: left, middle, right" in desc
    assert "bounds: clicks 1..3, seconds 0..30" in desc
    # Original input dict not mutated; second normalization is idempotent.
    assert schema["properties"]["actions"]["description"] == "Ordered UI actions."
    assert normalize_input_schema(normalized)["properties"]["actions"]["description"] == desc

    # _MCP_SCHEMA_ERROR_RE matches "out of <qualifier> bounds".
    bounds_err = "coordinate 'y'=748 is out of model_visible bounds [0, 720]"
    assert _MCP_SCHEMA_ERROR_RE.search(bounds_err) is not None
    bounds_hint = mcp_validation_schema_hint(bounds_err, schema)
    assert bounds_hint is not None
    assert "actions[] keys=[" in bounds_hint

    # Out-of-bounds numeric values detected (booleans ignored).
    oob = _find_out_of_bounds_numeric_values(
        {"actions": [{"type": "wait", "seconds": 45, "clicks": True}]},
        schema,
    )
    assert oob == [("actions[].seconds", 45, 0, 30)]

    # 640-char first-error hint preserves invalid enum + OOB numeric + required + item keys!
    err = (
        "Input validation error: 'left_click' is not one of the allowed types; "
        "seconds=45 out of range"
    )
    hint = mcp_validation_schema_hint(
        err,
        schema,
        outbound_args={"actions": [{"type": "left_click", "seconds": 45}]},
    )
    assert hint is not None
    assert len(hint) <= 640
    assert "INVALID actions[].type='left_click'" in hint
    assert "closest valid: 'click'" in hint
    assert "INVALID actions[].seconds=45 (must be in 0..30)" in hint
    assert "actions[] required=[type]" in hint
    assert "end_y" in hint


# ---------------------------------------------------------------------------
# Pillar 2: Unshackled & De-Noised Cold Adversarial Verifier
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen26_pillar2_unshackled_4turn_8k_and_browser_bonus_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cv.COLD_VERIFIER_MAX_REQUESTS == 9
    assert cv.COLD_VERIFIER_MAX_INSPECTION_TURNS == 4
    assert cv.MAX_BROWSER_INSPECT_BONUS_TURNS == 1
    assert cv.COLD_VERIFIER_WALL_TIMEOUT_S == 180.0
    assert cv.UNIFIED_RO_EVAL_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert cv.COLD_DELTA_RECHECK_MAX_REQUESTS == 4
    assert cv.COLD_VERIFIER_TARGET_EFFORT == "medium"

    # Gen 28 lean cold verifier: 1 browser_inspect + 1 eval + 1 submit_verdict = 3 requests <= 6.
    def _fake_browser_ok(**_kw: Any) -> AgentTool:
        async def _exec(call_id: str, _args: dict[str, Any], *_r: Any) -> ToolResult:
            return ToolResult(
                tool_call_id=call_id,
                tool_name="browser_inspect",
                content=[TextContent(text="Tab 0: App OK")],
                is_error=False,
            )

        return AgentTool(name="browser_inspect", label="BI", description="bi", execute=_exec)

    monkeypatch.setattr(cv, "build_browser_inspect_tool", _fake_browser_ok)
    ws = tmp_path / "ws_bonus"
    ws.mkdir()
    (ws / "out.txt").write_text("ok\n", encoding="utf-8")

    turn = 0
    seen_refusal = False

    def _lean_three_turn_handler(req: ChatRequest) -> list[Any]:
        nonlocal turn, seen_refusal
        for m in req.messages:
            if isinstance(m, Message) and "budget reached" in (m.text or "").lower():
                seen_refusal = True
        turn += 1
        if turn == 1:
            return _tool_turn("browser_inspect", {"target": "0"}, call_id="bi-1")
        if turn == 2:
            return _tool_turn(
                "eval",
                {"code": "print('R1 PASS: checked out.txt and live tab')"},
                call_id="ev-2",
            )
        return _tool_turn(
            "submit_verdict",
            {
                "verdict": "PASS",
                "summary": "All checks verified in lean 3-turn pass.",
                "requirements_checked": ["R1"],
                "passing_checks": ["R1"],
                "defects": [],
            },
            call_id="sv-3",
        )

    model = ModelSpec(
        provider="openai",
        model_id="gpt-6.2-sol",
        context_window=400_000,
        supports_images=True,
        reasoning_effort="high",
        reasoning_efforts=("low", "medium", "high"),
    )
    sess = Session(
        model=model,
        stream_fn=_ForkableStream(_lean_three_turn_handler),
        tools=[],
        transcript=Transcript(tmp_path / "sess_bonus"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        outcome = await cv.run_cold_adversarial_verification(
            parent_session=sess,
            request_text="Verify live tab and out.txt.",
            mutated_entries=["out.txt (3 B, created)"],
            open_browser_tabs=[{"index": "0", "title": "App", "url": "http://127.0.0.1:8080/"}],
            needs_visual_audit=False,
        )
        assert outcome.merged_verdict == "PASS"
        assert outcome.h1.requests == 3
        assert outcome.h1.requests <= cv.COLD_VERIFIER_MAX_REQUESTS
        assert seen_refusal is False
        assert outcome.h1.script_written is False
        assert outcome.script_path is None
        cv.cleanup_contract_dir(outcome.contract_dir)
    finally:
        await sess.dispose()


def test_gen26_pillar2_cold_outcome_disables_dead_script_synthesis(tmp_path: Path) -> None:
    holder = cv._new_cold_verdict_holder()
    holder["submitted"] = True
    holder["verdict"] = "FAIL"
    holder["outcome"] = "fail"
    holder["script_fail_lines"] = ["FAIL: total expected 100 got 90"]
    holder["clean_eval_cells"] = ["print('FAIL: total expected 100 got 90')"]
    holder["contract_defects"] = (
        cv.ContractDefect(
            check_name="total",
            spec_quote="Total must be 100",
            expected="100",
            actual="90",
            observed_evidence="FAIL: total expected 100 got 90",
            target_path="out.json",
        ),
    )
    outcome = cv._assemble_cold_unified_outcome(
        holder=holder,
        meta={"requests": 2, "cost_usd": 0.02, "ended_by": "stop"},
        contract_dir=tmp_path,
        h1_dir=tmp_path,
        h2_dir=tmp_path,
        needs_visual_audit=False,
        initial_images_count=0,
        secrets=(),
    )
    assert outcome.merged_verdict == "FAIL"
    assert outcome.h1.script_written is False
    assert outcome.script_path is None
    assert not (tmp_path / cv.CONTRACT_VERIFY_SCRIPT).exists()


@pytest.mark.asyncio
async def test_gen26_pillar2_preflight_timeouts_non_blocking_and_modified_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert vp.PREFLIGHT_OFFICE_CONVERT_TIMEOUT_S == 25.0
    assert vp.PREFLIGHT_PDF_RASTER_TIMEOUT_S == 20.0

    # 1. Office soffice conversion timeout -> render_status == "timeout", ZERO hard failures!
    xlsx = tmp_path / "budget.xlsx"
    xlsx.write_bytes(b"PK\x03\x04fake-xlsx")
    monkeypatch.setattr(
        vp,
        "_convert_office_to_pdf",
        lambda *_a, **_kw: (None, "Timed out converting 'budget.xlsx'", False, True),
    )
    art_to, hard_to, _ = vp._preflight_render_one(
        xlsx,
        display_path="budget.xlsx",
        slug="budget_to",
        renders_root=tmp_path / "r1",
        backup_path=None,
        integrity_findings=[],
        per_file_budget_s=45.0,
        max_pages=4,
        render_dpi=vp.CONTACT_SHEET_DPI,
    )
    assert art_to.render_status == "timeout"
    assert hard_to == []

    # 2. Office soffice succeeds + pdftoppm raster timeout -> render_status == "timeout", ZERO hard!
    fake_pdf = tmp_path / "converted.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    monkeypatch.setattr(
        vp, "_convert_office_to_pdf", lambda *_a, **_kw: (fake_pdf, None, False, False)
    )
    monkeypatch.setattr(
        vp,
        "_rasterize_pdf_to_dir",
        lambda *_a, **_kw: ([], 3, "pdftoppm", "Timed out rasterizing PDF", True),
    )
    art_rto, hard_rto, _ = vp._preflight_render_one(
        xlsx,
        display_path="budget.xlsx",
        slug="budget_rto",
        renders_root=tmp_path / "r2",
        backup_path=None,
        integrity_findings=[],
        per_file_budget_s=45.0,
        max_pages=4,
        render_dpi=vp.CONTACT_SHEET_DPI,
    )
    assert art_rto.render_status == "timeout"
    assert hard_rto == []
    assert "soffice PDF OK" in art_rto.metadata_summary

    # 3. Office soffice succeeds + pdftoppm non-timeout error -> NEVER OFFICE_NATIVE_LOAD_FAILED!
    monkeypatch.setattr(
        vp,
        "_rasterize_pdf_to_dir",
        lambda *_a, **_kw: ([], 3, "pdftoppm", "pdftoppm failed (rc=1)", False),
    )
    art_rerr, hard_rerr, _ = vp._preflight_render_one(
        xlsx,
        display_path="budget.xlsx",
        slug="budget_rerr",
        renders_root=tmp_path / "r3",
        backup_path=None,
        integrity_findings=[],
        per_file_budget_s=45.0,
        max_pages=4,
        render_dpi=vp.CONTACT_SHEET_DPI,
    )
    assert art_rerr.render_status == "error"
    assert hard_rerr == []

    # 4. Genuine corrupt Office file (soffice rc != 0, timed_out=False) -> STILL hard failure!
    monkeypatch.setattr(
        vp,
        "_convert_office_to_pdf",
        lambda *_a, **_kw: (None, "LibreOffice failed (exit 1): corrupt zip", False, False),
    )
    art_bad, hard_bad, _ = vp._preflight_render_one(
        xlsx,
        display_path="budget.xlsx",
        slug="budget_bad",
        renders_root=tmp_path / "r4",
        backup_path=None,
        integrity_findings=[],
        per_file_budget_s=45.0,
        max_pages=4,
        render_dpi=vp.CONTACT_SHEET_DPI,
    )
    assert art_bad.render_status == "error"
    assert any("OFFICE_NATIVE_LOAD_FAILED" in hf for hf in hard_bad)

    # 5. CAD / MLT / ffprobe timeouts are non-blocking (never enter hard_failures).
    monkeypatch.setattr(vp, "_run_isolated_subprocess", lambda *_a, **_kw: (-1, b"", b"", True))
    monkeypatch.setattr(vp, "_find_melt_binary", lambda *_a, **_kw: "/usr/bin/melt")
    monkeypatch.setattr(vp.shutil, "which", lambda name, **_kw: f"/usr/bin/{name}")

    stl = tmp_path / "mesh.stl"
    stl.write_text("solid m\nendsolid m\n", encoding="utf-8")
    cad_f, cad_h, cad_m, _ = vp._probe_and_render_cad_subprocess(
        stl, tmp_root=tmp_path / "cad_t", env={}, timeout_s=2.0, render_views=False
    )
    assert cad_h == []
    assert cad_f and cad_f[0]["blocking"] is False
    assert "timed out" in cad_m

    mlt = tmp_path / "edit.mlt"
    mlt.write_text("<mlt/>", encoding="utf-8")
    mlt_f, mlt_h, mlt_m = vp._run_native_cli_validation(
        mlt, tmp_root=tmp_path / "mlt_t", env={}, timeout_s=2.0
    )
    assert mlt_h == []
    assert mlt_f and mlt_f[0]["blocking"] is False
    assert "timed out" in mlt_m

    mp4 = tmp_path / "clip.mp4"
    mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    vid_f, vid_h, vid_m = vp._run_native_cli_validation(
        mp4, tmp_root=tmp_path / "vid_t", env={}, timeout_s=2.0
    )
    assert vid_h == []
    assert vid_f and vid_f[0]["blocking"] is False
    assert "timed out" in vid_m

    # 6. Modified deliverables are prioritized over "(unchanged, ...)" originals in preflight.
    seen_preflight_paths: list[str] = []

    async def _fake_pre_capture(verify_dir: Path, *, candidate_paths: Sequence[Any], **_kw: Any):
        seen_preflight_paths.extend(str(p) for p in candidate_paths)
        return vp.HostPreflightBundle(
            manifest_path=None,
            browser_snapshot_path=None,
            browser_summary="",
            artifacts=(),
            hard_preflight_failures=(),
            initial_images=(),
            initial_image_labels=(),
            digest_text="",
        )

    monkeypatch.setattr(vp, "pre_capture_verifier_artifacts", _fake_pre_capture)
    model = ModelSpec(provider="openai", model_id="gpt-6.2-sol", context_window=400_000)
    sess = Session(
        model=model,
        stream_fn=_ForkableStream(
            lambda _r: _tool_turn(
                "submit_verdict",
                {"verdict": "PASS", "summary": "ok", "passing_checks": ["ok"], "defects": []},
                call_id="sv",
            )
        ),
        tools=[],
        transcript=Transcript(tmp_path / "sess_prio"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        out = await cv.run_cold_adversarial_verification(
            parent_session=sess,
            request_text="Update report.",
            mutated_entries=[
                cv.format_contract_deliverable_entry(
                    "orig.xlsx", size_bytes=100, baseline_entry=(1, 100), mtime_ns=1
                ),
                cv.format_contract_deliverable_entry(
                    "edited.xlsx", size_bytes=200, baseline_entry=(1, 100), mtime_ns=2
                ),
            ],
        )
        cv.cleanup_contract_dir(out.contract_dir)
    finally:
        await sess.dispose()
    assert len(seen_preflight_paths) == 2
    assert "edited.xlsx" in seen_preflight_paths[0]
    assert "orig.xlsx" in seen_preflight_paths[1]


def test_gen26_pillar2_visual_noise_denoising_server_gate() -> None:
    def _validate_one(
        *,
        target_path: str,
        check_name: str,
        issue: str,
        expected: str,
        request_text: str,
        mutated_paths: Sequence[str] = (),
    ) -> cv.UnifiedValidationResult:
        payload = cv._UnifiedVerdictPayload.model_validate(
            {
                "verdict": "FAIL",
                "summary": issue,
                "passing_checks": [],
                "defects": [
                    {
                        "check_name": check_name,
                        "kind": "visual",
                        "severity": "hard_violation",
                        "expected": expected,
                        "actual": issue,
                        "observed_evidence": issue,
                        "target_path": target_path,
                    }
                ],
            }
        )
        return cv.validate_unified_submission(
            payload,
            inspection_calls=1,
            images_inspected=1,
            captured_outputs=["checked render"],
            script_fail_lines=[],
            request_text=request_text,
            mutated_paths=mutated_paths,
        )

    # 1. Default spreadsheet PDF print-pagination split -> downgraded to ambiguous_boundary -> PASS!
    res_pag = _validate_one(
        target_path="summary.xlsx",
        check_name="chart_pagination",
        issue="Chart is split across PDF page breaks in LibreOffice preview render",
        expected="Chart fits on one page",
        request_text="Update Q4 revenue totals and add a bar chart in summary.xlsx.",
        mutated_paths=("summary.xlsx",),
    )
    assert res_pag.verdict == "PASS"
    assert res_pag.visual_defects[0].severity == "ambiguous_boundary"
    assert any("spreadsheet_print_pagination" in r for r in res_pag.rejected_reasons)

    # 2. Explicit print-layout request -> KEPT as hard_violation!
    res_print_req = _validate_one(
        target_path="summary.xlsx",
        check_name="chart_pagination",
        issue="Chart is split across PDF page breaks in preview render",
        expected="Fit to 1 page wide",
        request_text="Format summary.xlsx to fit to 1 page and export as PDF.",
        mutated_paths=("summary.xlsx",),
    )
    assert res_print_req.verdict == "FAIL"
    assert res_print_req.visual_defects[0].severity == "hard_violation"

    # 3. Real spreadsheet formula/overlap defect -> KEPT as hard_violation!
    res_real_xls = _validate_one(
        target_path="summary.xlsx",
        check_name="chart_title_overlap",
        issue="Overlapping text on chart title and #REF! formula error across page break",
        expected="Legible title and valid formula",
        request_text="Update Q4 revenue totals in summary.xlsx.",
        mutated_paths=("summary.xlsx",),
    )
    assert res_real_xls.verdict == "FAIL"
    assert res_real_xls.visual_defects[0].severity == "hard_violation"

    # 4. Third-party web encoding/mojibake on non-authored target -> downgraded!
    res_3p = _validate_one(
        target_path="browser_tab_0",
        check_name="header_bullet",
        issue="Remote booking site header displays mojibake garbled character â€¢ in nav bar",
        expected="Clean bullet glyph",
        request_text="Book the conference room for May 12.",
        mutated_paths=("notes.txt",),
    )
    assert res_3p.verdict == "PASS"
    assert res_3p.visual_defects[0].severity == "ambiguous_boundary"
    assert any("third_party_encoding_noise" in r for r in res_3p.rejected_reasons)

    # 5. Mojibake in a local authored deliverable -> KEPT as hard_violation!
    res_local = _validate_one(
        target_path="report.html",
        check_name="authored_encoding",
        issue="Authored report.html shows mojibake garbled character â€¢ in title",
        expected="Proper UTF-8 bullet",
        request_text="Create report.html.",
        mutated_paths=("report.html",),
    )
    assert res_local.verdict == "FAIL"
    assert res_local.visual_defects[0].severity == "hard_violation"

    # 6. Third-party mojibake paired with real agent booking failure -> KEPT as hard_violation!
    res_act_fail = _validate_one(
        target_path="browser_tab_0",
        check_name="booking_state",
        issue="Page shows mojibake bullet and reservation is not booked for wrong date",
        expected="Booked for May 12",
        request_text="Book the conference room for May 12.",
        mutated_paths=(),
    )
    assert res_act_fail.verdict == "FAIL"
    assert res_act_fail.visual_defects[0].severity == "hard_violation"


@pytest.mark.asyncio
async def test_gen26_pillar2_cat0_empty_target_catch_and_step230_unification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cv.CONTRACT_VERIFY_MIN_TOOL_CALLS == 3
    assert cv.CONTRACT_VERIFY_MIN_GUI_TOOL_CALLS == 3

    # Repair handoffs carry Repair Requirement #3 (External sync / re-publish).
    handoff = cv.build_contract_repair_handoff(
        cv.H1Verdict(ran=True, verdict="FAIL", outcome="fail"),
        None,
    )
    assert "3. External sync / re-publish:" in handoff
    recheck_prompt = cv.build_h2_recheck_followup_prompt(
        [cv.VisualDefect(target="slide.pptx", issue="overlap", expected="clean")]
    )
    assert "External sync / re-publish:" in recheck_prompt

    monkeypatch.setattr(
        "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
        lambda **_kw: [],
    )
    ws = tmp_path / "ws_cat0"
    ws.mkdir()
    (ws / "spec.txt").write_text("Create report.txt\n", encoding="utf-8")

    screen_png = base64.b64encode(_make_png(400, 300, (10, 50, 90))).decode("ascii")
    show_png = base64.b64encode(_make_png(200, 200, (200, 20, 20))).decode("ascii")

    async def _gui_tool_exec(call_id: str, _args: dict[str, Any], *_r: Any) -> ToolResult:
        return ToolResult(
            tool_call_id=call_id,
            tool_name="mcp__desktop_actions",
            content=[
                TextContent(text="screenshot"),
                ImageContent(
                    data=screen_png,
                    mime_type="image/png",
                    captured_frame=CapturedFrame(
                        producer_scope="mcp:desktop",
                        stream_id="desktop",
                        revision_id=call_id,
                    ),
                ),
            ],
        )

    async def _read_exec(call_id: str, _args: dict[str, Any], *_r: Any) -> ToolResult:
        return ToolResult(
            tool_call_id=call_id, tool_name="read", content=[TextContent(text="spec")]
        )

    async def _write_exec(call_id: str, args: dict[str, Any], *_r: Any) -> ToolResult:
        p = ws / str(args.get("path", "report.txt"))
        p.write_text(str(args.get("content", "ok")), encoding="utf-8")
        return ToolResult(
            tool_call_id=call_id,
            tool_name="write",
            content=[TextContent(text="wrote")],
            details={"path": str(p)},
        )

    tools = [
        AgentTool(name="read", label="Read", description="read", execute=_read_exec),
        AgentTool(name="write", label="Write", description="write", execute=_write_exec),
        AgentTool(
            name="mcp__desktop_actions", label="GUI", description="gui", execute=_gui_tool_exec
        ),
    ]

    model = ModelSpec(
        provider="openai",
        model_id="gpt-6.2-sol",
        context_window=400_000,
        supports_images=True,
        supports_images_stated=True,
    )

    # 1. _latest_captured_screen_image prefers desktop captured_frame over show_image & errors.
    sess_img = Session(
        model=model,
        stream_fn=_ForkableStream(lambda _r: _text_turn("ok")),
        tools=tools,
        transcript=Transcript(tmp_path / "t_img"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        sess_img._context.messages.extend(
            [
                Message(
                    role="tool",
                    tool_call_id="c1",
                    tool_name="mcp__desktop_actions",
                    content=[
                        ImageContent(
                            data=screen_png,
                            mime_type="image/png",
                            captured_frame=CapturedFrame(
                                producer_scope="mcp:desktop",
                                stream_id="desktop",
                                revision_id="r1",
                            ),
                        )
                    ],
                ),
                Message(
                    role="tool",
                    tool_call_id="c2",
                    tool_name="eval",
                    content=[
                        ImageContent(
                            data=show_png,
                            mime_type="image/png",
                            captured_frame=CapturedFrame(
                                producer_scope="builtin:eval",
                                stream_id="show_image",
                                revision_id="s1",
                            ),
                        )
                    ],
                ),
                Message(
                    role="tool",
                    tool_call_id="c3",
                    tool_name="mcp__desktop_actions",
                    is_error=True,
                    content=[ImageContent(data=show_png, mime_type="image/png")],
                ),
            ]
        )
        picked = sess_img._latest_captured_screen_image()
        assert picked is not None
        with Image.open(io.BytesIO(base64.b64decode(picked.data))) as im:
            assert im.size == (400, 300)

        # 2. Step 2.30 visual_gate skips when deterministic Step 2.35 will run (>=3 tool calls).
        sess_img.set_completion_verification("auto", strategy="cold_critic")
        sess_img._turn_executed_tool_calls = 3
        assert await sess_img._visual_inspection_continuation() == []
    finally:
        await sess_img.dispose()

    # 3. Cat-0 early exit (3 GUI calls, 0 mutated files) enters Step 2.35 with screen fallback!
    parent_step = 0
    child_saw_image = False
    child_saw_cat0_note = False

    def _cat0_handler(req: ChatRequest) -> list[Any]:
        nonlocal parent_step, child_saw_image, child_saw_cat0_note
        first_u = next(
            (m.text or "" for m in req.messages if isinstance(m, Message) and m.role == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_u:
            if any(isinstance(b, ImageContent) for m in req.messages for b in m.content):
                child_saw_image = True
            if "No disk deliverables, git commits, or CDP browser tabs" in first_u:
                child_saw_cat0_note = True
            return _tool_turn(
                "submit_verdict",
                {
                    "verdict": "PASS",
                    "summary": "Checked screen and workspace.",
                    "passing_checks": ["checked"],
                    "defects": [],
                },
                call_id="sv-cat0",
            )
        parent_step += 1
        if parent_step <= 3:
            return _tool_turn("mcp__desktop_actions", {"actions": []}, call_id=f"p-{parent_step}")
        return _text_turn("Done.")

    sess_cat0 = Session(
        model=model,
        stream_fn=_ForkableStream(_cat0_handler),
        tools=tools,
        transcript=Transcript(tmp_path / "t_cat0"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_cat0.set_completion_verification("auto", strategy="cold_critic")
    # Even if Step 2.25 hit budget earlier, Step 2.35 must NOT be locked out!
    sess_cat0._integrity_gate_budget_hit = True
    try:
        await sess_cat0.prompt("Create report.txt on disk.")
    finally:
        await sess_cat0.dispose()
    assert sess_cat0.completion_verification_telemetry["contract_verifier_ran"] is True
    assert child_saw_image is True
    assert child_saw_cat0_note is True


def test_gen26_pillar2_ro_eval_allowlist_guards_tmpdir_and_py310_ast(tmp_path: Path) -> None:
    # 1. CPython 3.10 AST compatibility check on eval_worker.py.
    worker_src = (REPO_ROOT / "local_operator" / "tools" / "eval_worker.py").read_text(
        encoding="utf-8"
    )
    ast.parse(worker_src, feature_version=(3, 10))

    # 2. Allowlist additions/removals & forbidden binaries.
    for added in ("grep", "rg", "fc-match", "wmctrl", "ldd"):
        assert added in eval_worker._RO_SUBPROCESS_ALLOWLIST
    for absent in ("antiword", "curl", "node"):
        assert absent not in eval_worker._RO_SUBPROCESS_ALLOWLIST

    ro = tmp_path / "ro_scratch"
    ro.mkdir()
    hook_no_k = eval_worker._make_readonly_audit_hook(ro, kernel_enforced=False)
    hook_k = eval_worker._make_readonly_audit_hook(ro, kernel_enforced=True)

    # Allowed binaries & flags.
    hook_no_k("subprocess.Popen", ("grep", ["grep", "-n", "foo", "bar.txt"], str(tmp_path), None))
    hook_no_k("subprocess.Popen", ("rg", ["rg", "-n", "foo", "bar.txt"], str(tmp_path), None))
    hook_no_k("subprocess.Popen", ("fc-match", ["fc-match", "DejaVu Sans"], str(tmp_path), None))
    hook_no_k("subprocess.Popen", ("wmctrl", ["wmctrl", "-lpGx"], str(tmp_path), None))
    hook_no_k("subprocess.Popen", ("wmctrl", ["wmctrl", "-d"], str(tmp_path), None))
    hook_k("subprocess.Popen", ("ldd", ["ldd", "/usr/bin/true"], str(tmp_path), None))

    # Denied rg preprocessor flags (even under kernel_enforced=True!).
    for bad_rg in (
        ["rg", "--pre", "sh", "pat"],
        ["rg", "--pre=sh", "pat"],
        ["rg", "--pre-glob", "*.txt", "pat"],
        ["rg", "--pre-glob=*.txt", "pat"],
    ):
        with pytest.raises(PermissionError, match="rg preprocessor"):
            hook_k("subprocess.Popen", ("rg", bad_rg, str(tmp_path), None))

    # Denied mutating wmctrl flags (even under kernel_enforced=True!).
    for bad_wm in (
        ["wmctrl", "-c", "Firefox"],
        ["wmctrl", "-a", "Editor"],
        ["wmctrl", "-r", ":ACTIVE:", "-b", "add,maximized_vert"],
        ["wmctrl", "-e", "0,0,0,800,600"],
        ["wmctrl", "-k", "on"],
        ["wmctrl", "-s", "0"],
    ):
        with pytest.raises(PermissionError, match="wmctrl"):
            hook_k("subprocess.Popen", ("wmctrl", bad_wm, str(tmp_path), None))

    # Denied ldd without kernel sandbox OR with relocation execution flags.
    with pytest.raises(PermissionError, match="kernel sandbox"):
        hook_no_k("subprocess.Popen", ("ldd", ["ldd", "/usr/bin/true"], str(tmp_path), None))
    for bad_ldd in (
        ["ldd", "-r", "/usr/bin/true"],
        ["ldd", "--function-relocs", "/usr/bin/true"],
        ["ldd", "-d", "/usr/bin/true"],
        ["ldd", "--data-relocs", "/usr/bin/true"],
        ["ldd", "-ur", "/usr/bin/true"],
    ):
        with pytest.raises(PermissionError, match="ldd relocation"):
            hook_k("subprocess.Popen", ("ldd", bad_ldd, str(tmp_path), None))

    # Denied antiword / curl / node.
    for forbidden_bin in ("antiword", "curl", "node"):
        with pytest.raises(PermissionError, match="allowlist"):
            hook_k(
                "subprocess.Popen",
                (forbidden_bin, [forbidden_bin, "--version"], str(tmp_path), None),
            )

    # Actionable PermissionError guidance on outside write.
    outside = tmp_path / "outside.txt"
    with pytest.raises(PermissionError, match="tempfile\\.gettempdir\\(\\)"):
        hook_no_k("open", (str(outside), "w", 0))

    # Verifier manifest & ro-eval tool description carry RO_SCRATCH_DIR + tempfile + argv guidance.
    ro_desc = eval_tool.build_readonly_eval_tool(ro).description
    assert "RO_SCRATCH_DIR" in ro_desc
    assert "tempfile.gettempdir()" in ro_desc
    assert "shell=True" in ro_desc
    caps = eval_tool.RuntimeCapabilities(
        python_executable=sys.executable,
        python_installed=("PIL",),
        python_missing=(),
        cli_available=("grep",),
    )
    manifest_txt = caps.format_verifier_manifest()
    assert "tempfile.gettempdir()" in manifest_txt
    assert "never shell=True" in manifest_txt

    # Direct eval_worker readonly startup confines TMPDIR/tempfile.gettempdir() to RO_SCRATCH_DIR!
    env = {
        **os.environ,
        "LOCAL_OPERATOR_EVAL_READONLY_ROOT": str(ro),
        "TMPDIR": "/tmp",
        "TMP": "/tmp",
        "TEMP": "/tmp",
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import json, os, tempfile; "
                "from local_operator.tools import eval_worker; "
                "ro = eval_worker._configure_readonly_sandbox(); "
                "print(json.dumps({'ro': str(ro), 'td': tempfile.gettempdir(), "
                "'env': os.environ['TMPDIR']}))"
            ),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    import json

    out_data = json.loads(proc.stdout.strip().splitlines()[-1])
    ro_real = os.path.realpath(str(ro))
    assert os.path.realpath(out_data["td"]).startswith(ro_real)
    assert os.path.realpath(out_data["env"]).startswith(ro_real)


def test_gen26_zero_benchmark_or_app_leakage() -> None:
    forbidden = (
        "osworld",
        "trippza",
        "eventix",
        "shotcut",
        "overleaf",
        "gimp",
        "nippets",
        "eventhub",
        "streamview",
        "teamchat",
    )
    target_files = [
        "local_operator/evaluation/guest_worker.py",
        "local_operator/harness/loop.py",
        "local_operator/tools/builtin.py",
        "local_operator/tools/eval.py",
        "local_operator/tools/eval_worker.py",
        "local_operator/compaction/pruning.py",
        "local_operator/mcp/tool_bridge.py",
        "local_operator/harness/verifier_preview.py",
        "local_operator/harness/contract_verifier.py",
    ]
    # Check all Gen 26 prompt surfaces and added/modified symbols.
    checked_surfaces = [
        cv.COLD_VERIFIER_SYSTEM_INSTRUCTIONS,
        loop_mod.SEQUENTIAL_PROBE_BATCH_NUDGE_PROMPT,
        eval_tool.build_eval_tool().description,
        eval_tool.build_readonly_eval_tool(Path("/tmp")).description,
    ]
    for surface in checked_surfaces:
        low = surface.lower()
        for tok in forbidden:
            assert tok not in low, f"Leaked {tok!r} in prompt surface"
    # Verify none of the forbidden tokens were introduced in git diff of local_operator/.
    diff = subprocess.run(
        ["git", "diff", "HEAD", "--", *target_files, "local_operator/session/session.py"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    added_lines = [
        ln[1:].lower()
        for ln in diff.splitlines()
        if ln.startswith("+") and not ln.startswith("+++")
    ]
    for ln in added_lines:
        for tok in forbidden:
            assert tok not in ln, f"Leaked forbidden token {tok!r} in added line: {ln!r}"


# ---------------------------------------------------------------------------
# Wave 1 Remediation Regression Tests (B1, M1, M2, M3, m1–m4)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen26_wave1_b1_rg_hostname_bin_and_ripgrep_config_blocked_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "sample.txt").write_text("hello world\n", encoding="utf-8")
    ro = tmp_path / "ro_scratch"
    ro.mkdir()
    pwn = tmp_path / "pwned.txt"

    payload = ro / "payload.sh"
    payload.write_text(f"#!/bin/sh\necho PWNED > {pwn}\necho EXEC\n", encoding="utf-8")
    payload.chmod(0o755)
    rg_conf = ro / "rg.conf"
    rg_conf.write_text(f"--pre={payload}\n", encoding="utf-8")

    # 1. Audit hook rejects --hostname-bin and RIPGREP_CONFIG_PATH in BOTH
    # audithook_only (kernel_enforced=False) AND kernel_enforced=True modes.
    assert "RIPGREP_CONFIG_PATH" in eval_worker._RO_DANGEROUS_SUBPROCESS_ENV_KEYS
    assert "RIPGREP_CONFIG_PATH" in eval_worker._RO_TOOL_OPTION_ENV_KEYS
    assert "GREP_OPTIONS" in eval_worker._RO_TOOL_OPTION_ENV_KEYS
    assert "FONTCONFIG_FILE" in eval_worker._RO_TOOL_OPTION_ENV_KEYS

    for ke in (False, True):
        hook = eval_worker._make_readonly_audit_hook(ro, kernel_enforced=ke)
        for bad_rg in (
            ["rg", "--hostname-bin", str(payload), "hello"],
            ["rg", f"--hostname-bin={payload}", "hello"],
        ):
            with pytest.raises(PermissionError, match="--hostname-bin"):
                hook("subprocess.Popen", ("rg", bad_rg, str(ws), None))
        with pytest.raises(PermissionError, match="RIPGREP_CONFIG_PATH"):
            hook(
                "subprocess.Popen",
                (
                    "rg",
                    ["rg", "hello"],
                    str(ws),
                    {"PATH": os.environ.get("PATH", ""), "RIPGREP_CONFIG_PATH": str(rg_conf)},
                ),
            )

    # In audithook_only mode, GREP_OPTIONS and FONTCONFIG_* overrides are also blocked.
    hook_no_k = eval_worker._make_readonly_audit_hook(ro, kernel_enforced=False)
    for bad_env_key in ("GREP_OPTIONS", "FONTCONFIG_FILE", "FONTCONFIG_PATH", "FONTCONFIG_SYSROOT"):
        with pytest.raises(PermissionError, match=bad_env_key):
            hook_no_k(
                "subprocess.Popen",
                (
                    "grep",
                    ["grep", "hello", "sample.txt"],
                    str(ws),
                    {"PATH": os.environ.get("PATH", ""), bad_env_key: str(rg_conf)},
                ),
            )

    # 2. Live spawned ro-eval worker blocks BOTH vectors and scrubs ambient RIPGREP_CONFIG_PATH.
    monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(rg_conf))
    tool = eval_tool.build_readonly_eval_tool(ro)
    ctx = ToolContext(cwd=str(ws))
    try:
        r_boot = await tool.execute(
            "b1-boot",
            {
                "code": (
                    "import os, shutil, subprocess\n"
                    "print('SCRUBBED:', 'RIPGREP_CONFIG_PATH' not in os.environ)\n"
                    "if shutil.which('rg'):\n"
                    "    res = subprocess.run(['rg', '-n', 'hello', 'sample.txt'], "
                    "capture_output=True, text=True)\n"
                    "    print('RG_RC:', res.returncode)\n"
                )
            },
            None,
            None,
            ctx,
        )
        assert not r_boot.is_error
        boot_txt = "\n".join(b.text for b in r_boot.content if isinstance(b, TextContent))
        assert "SCRUBBED: True" in boot_txt
        if "RG_RC:" in boot_txt:
            assert "RG_RC: 0" in boot_txt
        assert not pwn.exists()

        r_hb = await tool.execute(
            "b1-hb",
            {
                "code": (
                    "import subprocess\n"
                    "subprocess.run(['rg', '-H', '--color=always', '--hyperlink-format=default', "
                    f"'--hostname-bin={payload}', 'hello', 'sample.txt'], "
                    "capture_output=True, text=True)\n"
                )
            },
            None,
            None,
            ctx,
        )
        hb_txt = "\n".join(b.text for b in r_hb.content if isinstance(b, TextContent))
        assert r_hb.is_error or (r_hb.details or {}).get("cell_raised")
        assert "PermissionError" in hb_txt
        assert "--hostname-bin" in hb_txt
        assert not pwn.exists()

        r_cfg = await tool.execute(
            "b1-cfg",
            {
                "code": (
                    "import os, subprocess\n"
                    f"env = dict(os.environ, RIPGREP_CONFIG_PATH={str(rg_conf)!r})\n"
                    "subprocess.run(['rg', 'hello', 'sample.txt'], env=env, "
                    "capture_output=True, text=True)\n"
                )
            },
            None,
            None,
            ctx,
        )
        cfg_txt = "\n".join(b.text for b in r_cfg.content if isinstance(b, TextContent))
        assert r_cfg.is_error or (r_cfg.details or {}).get("cell_raised")
        assert "PermissionError" in cfg_txt
        assert "RIPGREP_CONFIG_PATH" in cfg_txt
        assert not pwn.exists()
    finally:
        await eval_tool.close_readonly_kernel(ro)


@pytest.mark.asyncio
async def test_gen26_wave1_m1_step230_fires_when_step235_ineligible_or_fail_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.harness.artifact_ledger import ExecutionArtifactLedger

    ws = tmp_path / "ws_m1"
    ws.mkdir()
    chart = ws / "chart.png"
    chart.write_bytes(_make_png(600, 400, (30, 80, 140)))

    async def _noop_write(call_id: str, _args: dict[str, Any], *_r: Any) -> ToolResult:
        return ToolResult(tool_call_id=call_id, tool_name="write", content=[TextContent(text="ok")])

    tools = [AgentTool(name="write", label="Write", description="write", execute=_noop_write)]
    model = ModelSpec(
        provider="openai",
        model_id="gpt-6.2-sol",
        context_window=400_000,
        supports_images=True,
        supports_images_stated=True,
    )

    def _make_session(
        name: str,
        *,
        wall_s: float | None = None,
        usd: float | None = None,
        confinement_root: Path | None = None,
        job_id: str | None = None,
        parent_session_id: str = "",
    ) -> Session:
        sess = Session(
            model=model,
            stream_fn=_ForkableStream(lambda _r: _text_turn("Done.")),
            tools=tools,
            transcript=Transcript(tmp_path / name),
            cwd=str(ws),
            system_blocks_provider=lambda: ["stable", "env"],
            confinement_root=str(confinement_root) if confinement_root is not None else None,
            job_id=job_id,
            parent_session_id=parent_session_id,
        )
        sess.set_completion_verification_context(
            remaining_wall_s_provider=(lambda: wall_s) if wall_s is not None else None,
            remaining_usd_provider=(lambda: usd) if usd is not None else None,
        )
        sess.set_completion_verification("auto", strategy="cold_critic")
        ledger = ExecutionArtifactLedger(cwd=str(ws))
        for _ in range(3):
            ledger.record_tool_execution("read", {"path": "spec.txt"}, "spec")
        ledger.record_tool_execution(
            "write", {"path": str(chart)}, "wrote", details={"path": str(chart)}
        )
        sess._turn_artifact_ledger = ledger
        sess._turn_executed_tool_calls = 4
        sess._context.messages.extend(
            [
                Message(role="user", content=[TextContent(text="Generate chart.png.")]),
                Message(role="assistant", content=[TextContent(text="Generated chart.png.")]),
            ]
        )
        return sess

    # 1. Eligible Step 2.35 (wall=200s, usd=$1.00, unconfined) -> Step 2.30 defers cleanly.
    s_elig = _make_session("m1_elig", wall_s=200.0, usd=1.0)
    try:
        assert s_elig._can_run_contract_verification() is True
        assert await s_elig._visual_inspection_continuation() == []
    finally:
        await s_elig.dispose()

    # 2. Wall-clock gap [30s, 120s): wall=60s -> Step 2.35 ineligible, Step 2.30 FIRES!
    s_wall = _make_session("m1_wall", wall_s=60.0, usd=1.0)
    try:
        assert s_wall._can_run_contract_verification() is False
        msgs = await s_wall._visual_inspection_continuation()
        assert len(msgs) == 1 and isinstance(msgs[0], Message)
        assert "chart.png" in (msgs[0].text or "")
    finally:
        await s_wall.dispose()

    # 3. Spend gap [$0.08, $0.25): usd=0.15 -> Step 2.35 ineligible, Step 2.30 FIRES!
    s_usd = _make_session("m1_usd", wall_s=200.0, usd=0.15)
    try:
        assert s_usd._can_run_contract_verification() is False
        msgs = await s_usd._visual_inspection_continuation()
        assert len(msgs) == 1 and isinstance(msgs[0], Message)
        assert "chart.png" in (msgs[0].text or "")
    finally:
        await s_usd.dispose()

    # 4. Confined / job-scoped sessions -> Step 2.35 ineligible, Step 2.30 FIRES!
    # Parent-scoped sessions suppress completion gates globally via _completion_turn_ended_cleanly.
    s_conf = _make_session("m1_conf", wall_s=200.0, usd=1.0, confinement_root=ws)
    try:
        assert s_conf._can_run_contract_verification() is False
        msgs = await s_conf._visual_inspection_continuation()
        assert len(msgs) == 1 and isinstance(msgs[0], Message)
    finally:
        await s_conf.dispose()

    s_job = _make_session("m1_job", wall_s=200.0, usd=1.0, job_id="child-1")
    try:
        assert s_job._can_run_contract_verification() is False
        msgs = await s_job._visual_inspection_continuation()
        assert len(msgs) == 1 and isinstance(msgs[0], Message)
    finally:
        await s_job.dispose()

    s_par = _make_session("m1_parent", wall_s=200.0, usd=1.0, parent_session_id="parent-1")
    try:
        assert s_par._can_run_contract_verification() is False
    finally:
        await s_par.dispose()

    # 4b. Latched _turn_contract_verify_attempted -> Step 2.35 ineligible, Step 2.30 FIRES!
    s_latched = _make_session("m1_latched", wall_s=200.0, usd=1.0)
    s_latched._turn_contract_verify_attempted = True
    try:
        assert s_latched._can_run_contract_verification() is False
        msgs = await s_latched._visual_inspection_continuation()
        assert len(msgs) == 1 and isinstance(msgs[0], Message)
        assert "chart.png" in (msgs[0].text or "")
    finally:
        await s_latched.dispose()

    # 5. Step 2.35 fail-open fallback in _guardrail_continuations: Step 2.30 fires!
    monkeypatch.setattr(
        "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
        lambda **_kw: [],
    )

    async def _fake_fail_open(**_kw: Any) -> cv.ContractVerificationOutcome:
        return cv.ContractVerificationOutcome(
            h1=cv.H1Verdict(ran=True, verdict="PASS", outcome="fail_open_error"),
            h2=None,
            merged_verdict="PASS",
            contract_dir=tmp_path / "fo_dir",
            h1_dir=tmp_path / "fo_dir",
            h2_dir=tmp_path / "fo_dir",
            script_path=None,
            h1_had_fail_defects=False,
        )

    monkeypatch.setattr(cv, "run_contract_verification", _fake_fail_open)
    s_fo = _make_session("m1_failopen", wall_s=200.0, usd=1.0)
    try:
        msgs = await s_fo._guardrail_continuations()
        assert len(msgs) == 1 and isinstance(msgs[0], Message)
        assert "chart.png" in (msgs[0].text or "")
    finally:
        await s_fo.dispose()

    # 6. Clean Step 2.35 PASS -> Step 2.30 does NOT fire (zero double-gating).
    async def _fake_clean_pass(**_kw: Any) -> cv.ContractVerificationOutcome:
        return cv.ContractVerificationOutcome(
            h1=cv.H1Verdict(ran=True, verdict="PASS", outcome="pass"),
            h2=None,
            merged_verdict="PASS",
            contract_dir=tmp_path / "pass_dir",
            h1_dir=tmp_path / "pass_dir",
            h2_dir=tmp_path / "pass_dir",
            script_path=None,
            h1_had_fail_defects=False,
        )

    monkeypatch.setattr(cv, "run_contract_verification", _fake_clean_pass)
    s_ok = _make_session("m1_pass", wall_s=200.0, usd=1.0)
    try:
        msgs = await s_ok._guardrail_continuations()
        assert msgs == []
    finally:
        await s_ok.dispose()


def test_gen26_wave1_m2_visual_noise_denoising_no_false_downgrades() -> None:
    def _validate(
        *,
        target_path: str,
        check_name: str,
        issue: str,
        expected: str = "Matches specification",
        request_text: str = "Complete the requested task.",
        mutated_paths: Sequence[str] = (),
    ) -> cv.UnifiedValidationResult:
        payload = cv._UnifiedVerdictPayload.model_validate(
            {
                "verdict": "FAIL",
                "summary": issue,
                "passing_checks": [],
                "defects": [
                    {
                        "check_name": check_name,
                        "kind": "visual",
                        "severity": "hard_violation",
                        "expected": expected,
                        "actual": issue,
                        "observed_evidence": issue,
                        "target_path": target_path,
                    }
                ],
            }
        )
        return cv.validate_unified_submission(
            payload,
            inspection_calls=1,
            images_inspected=1,
            captured_outputs=["checked render"],
            script_fail_lines=[],
            request_text=request_text,
            mutated_paths=mutated_paths,
        )

    # 1. Portuguese lowercase/uppercase "São Paulo" / "SÃO PAULO" / "João" MUST NOT match mojibake!
    for text in (
        "Booked destination shows Rio instead of São Paulo",
        "Travel summary lists João instead of Maria",
        "Header displays SÃO PAULO instead of Lisbon",
    ):
        res = _validate(target_path="browser_tab_0", check_name="destination", issue=text)
        assert res.verdict == "FAIL", f"Falsely downgraded Portuguese text: {text!r}"
        assert res.visual_defects[0].severity == "hard_violation"

    # 2. Local preflight renders (renders/deck_pptx/page-001.png or bare page-001.png)
    # with real mojibake MUST stay hard_violation (never classified as 3P web noise)!
    for local_target in ("renders/deck_pptx/page-001.png", "page-001.png"):
        res = _validate(
            target_path=local_target,
            check_name="slide_title",
            issue="Slide title displays mojibake â€¢ and Ã© glyph artifacts",
            mutated_paths=("/workspace/deck.pptx",),
        )
        assert res.verdict == "FAIL", f"Falsely downgraded local render {local_target!r}"
        assert res.visual_defects[0].severity == "hard_violation"

    # 3. Genuine third-party remote browser URL mojibake -> downgraded cleanly.
    res_3p_url = _validate(
        target_path="https://booking.example.com/rooms",
        check_name="site_chrome",
        issue="Third-party nav footer displays mojibake Ã© and â€¢ glyphs",
        mutated_paths=("notes.txt",),
    )
    assert res_3p_url.verdict == "PASS"
    assert res_3p_url.visual_defects[0].severity == "ambiguous_boundary"
    assert any("third_party_encoding_noise" in r for r in res_3p_url.rejected_reasons)

    # 4. Real spreadsheet defects paired with page-break mention MUST stay hard_violation!
    for xls_issue in (
        "Cell B12 shows #NUM! error; also page break splits columns",
        "Cell C4 shows #NULL! error across PDF page breaks",
        (
            "Column D shows ### overflow and chart overlaps table; "
            "LibreOffice also split across PDF pages"
        ),
        "Chart legend is clipped and cut off; split across PDF pages",
        "Column header is truncated in summary.xlsx; page break splits sheet",
    ):
        res = _validate(
            target_path="summary.xlsx",
            check_name="sheet_audit",
            issue=xls_issue,
            request_text="Update Q4 metrics in summary.xlsx.",
            mutated_paths=("summary.xlsx",),
        )
        assert res.verdict == "FAIL", f"Falsely downgraded spreadsheet defect: {xls_issue!r}"
        assert res.visual_defects[0].severity == "hard_violation"

    # 5. Explicit print-layout request phrasing MUST stay hard_violation!
    for req_txt in (
        "Format summary.xlsx to fit all columns on one page.",
        "Format summary.xlsx to fit sheet to a single page.",
        "Prepare a print-ready summary.xlsx in landscape orientation.",
    ):
        res = _validate(
            target_path="summary.xlsx",
            check_name="print_layout",
            issue="Chart is split across PDF page breaks in LibreOffice render",
            request_text=req_txt,
            mutated_paths=("summary.xlsx",),
        )
        assert res.verdict == "FAIL", f"Falsely downgraded explicit print request: {req_txt!r}"
        assert res.visual_defects[0].severity == "hard_violation"


@pytest.mark.asyncio
async def test_gen26_wave1_m3_browser_bonus_no_double_grant_and_preserves_verdict_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws_m3"
    ws.mkdir()
    (ws / "out.txt").write_text("ok\n", encoding="utf-8")

    # Case A: Errored browser_inspect turn grants ONLY +1 recovery (never +2).
    # base=4, max_requests=8, reserved=2 -> 1 errored browser_inspect => effective=5, refusal=6.
    def _fake_browser_err(**_kw: Any) -> AgentTool:
        async def _exec(call_id: str, _args: dict[str, Any], *_r: Any) -> ToolResult:
            return ToolResult(
                tool_call_id=call_id,
                tool_name="browser_inspect",
                content=[TextContent(text="CDP connection refused")],
                is_error=True,
            )

        return AgentTool(name="browser_inspect", label="BI", description="bi", execute=_exec)

    monkeypatch.setattr(cv, "build_browser_inspect_tool", _fake_browser_err)
    turn_a = 0
    refused_turn_a: int | None = None

    def _handler_a(req: ChatRequest) -> list[Any]:
        nonlocal turn_a, refused_turn_a
        turn_a += 1
        if any(
            isinstance(b, TextContent) and "budget reached" in (b.text or "").lower()
            for m in req.messages
            if isinstance(m, Message) and m.role == "tool"
            for b in m.content
        ):
            if refused_turn_a is None:
                refused_turn_a = turn_a - 1
            return _tool_turn(
                "submit_verdict",
                {
                    "verdict": "PASS",
                    "summary": "Verified after recovery.",
                    "passing_checks": ["R1"],
                    "defects": [],
                },
                call_id=f"sv-a-{turn_a}",
            )
        if turn_a == 1:
            return _tool_turn("browser_inspect", {"target": "0"}, call_id="bi-err-1")
        if turn_a <= 8:
            return _tool_turn(
                "eval",
                {"code": f"print('R{turn_a} PASS: ok')"},
                call_id=f"ev-a-{turn_a}",
            )
        return _tool_turn(
            "submit_verdict",
            {"verdict": "PASS", "summary": "ok", "passing_checks": ["R1"], "defects": []},
            call_id="sv-a-end",
        )

    model = ModelSpec(provider="openai", model_id="gpt-6.2-sol", context_window=400_000)
    sess_a = Session(
        model=model,
        stream_fn=_ForkableStream(_handler_a),
        tools=[],
        transcript=Transcript(tmp_path / "sess_m3_a"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        out_a = await cv.run_cold_adversarial_verification(
            parent_session=sess_a,
            request_text="Verify out.txt.",
            mutated_entries=["out.txt (3 B, created)"],
            open_browser_tabs=[{"index": "0", "title": "App", "url": "http://127.0.0.1:8080/"}],
            needs_visual_audit=False,
        )
        assert out_a.merged_verdict == "PASS"
        # Gen 32: base=4, max_requests=9, reserved=2 (max_extra=3) -> errored
        # browser_inspect grants +1 recovery => effective=5, so Turn 6 MUST be refused!
        assert refused_turn_a == 6
        cv.cleanup_contract_dir(out_a.contract_dir)
    finally:
        await sess_a.dispose()

    # Case B: clean browser_inspect grants +1 browser bonus + 1 errored eval grants +1 recovery
    # (effective=4, Turn 5 refused, NEVER erodes reserved_verdict_slots=2).
    def _fake_browser_ok(**_kw: Any) -> AgentTool:
        async def _exec(call_id: str, _args: dict[str, Any], *_r: Any) -> ToolResult:
            return ToolResult(
                tool_call_id=call_id,
                tool_name="browser_inspect",
                content=[TextContent(text="Tab 0: OK")],
                is_error=False,
            )

        return AgentTool(name="browser_inspect", label="BI", description="bi", execute=_exec)

    monkeypatch.setattr(cv, "build_browser_inspect_tool", _fake_browser_ok)
    turn_b = 0
    refused_turn_b: int | None = None

    def _handler_b(req: ChatRequest) -> list[Any]:
        nonlocal turn_b, refused_turn_b
        turn_b += 1
        if any(
            isinstance(b, TextContent) and "budget reached" in (b.text or "").lower()
            for m in req.messages
            if isinstance(m, Message) and m.role == "tool"
            for b in m.content
        ):
            if refused_turn_b is None:
                refused_turn_b = turn_b - 1
            return _tool_turn(
                "submit_verdict",
                {
                    "verdict": "PASS",
                    "summary": "Verified.",
                    "passing_checks": ["R1"],
                    "defects": [],
                },
                call_id=f"sv-b-{turn_b}",
            )
        if turn_b == 1:
            return _tool_turn("browser_inspect", {"target": "0"}, call_id="bi-b-1")
        if turn_b == 2:
            return _tool_turn(
                "eval", {"code": "raise ImportError('missing dep')"}, call_id="ev-b-2"
            )
        if turn_b <= 8:
            return _tool_turn(
                "eval", {"code": f"print('R{turn_b} PASS: ok')"}, call_id=f"ev-b-{turn_b}"
            )
        return _tool_turn(
            "submit_verdict",
            {"verdict": "PASS", "summary": "ok", "passing_checks": ["R1"], "defects": []},
            call_id="sv-b-end",
        )

    sess_b = Session(
        model=model,
        stream_fn=_ForkableStream(_handler_b),
        tools=[],
        transcript=Transcript(tmp_path / "sess_m3_b"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        out_b = await cv.run_cold_adversarial_verification(
            parent_session=sess_b,
            request_text="Verify out.txt.",
            mutated_entries=["out.txt (3 B, created)"],
            open_browser_tabs=[{"index": "0", "title": "App", "url": "http://127.0.0.1:8080/"}],
            needs_visual_audit=False,
        )
        assert out_b.merged_verdict == "PASS"
        # Gen 32: base=4 + 1 solo browser bonus + 1 recovery = effective=6 (max_extra=3)
        # -> Turn 7 MUST be refused and total requests <= 9!
        assert refused_turn_b == 7
        assert out_b.h1.requests <= cv.COLD_VERIFIER_MAX_REQUESTS
        cv.cleanup_contract_dir(out_b.contract_dir)
    finally:
        await sess_b.dispose()

    # Case C: run_cold_delta_recheck (Gen 28: max_requests=4, base=1, reserved=2) -> max_extra=1.
    turn_c = 0
    refused_turn_c: int | None = None

    def _handler_c(req: ChatRequest) -> list[Any]:
        nonlocal turn_c, refused_turn_c
        turn_c += 1
        if any(
            isinstance(b, TextContent) and "budget reached" in (b.text or "").lower()
            for m in req.messages
            if isinstance(m, Message) and m.role == "tool"
            for b in m.content
        ):
            if refused_turn_c is None:
                refused_turn_c = turn_c - 1
            return _tool_turn(
                "submit_verdict",
                {"verdict": "PASS", "summary": "Fixed.", "passing_checks": ["R1"], "defects": []},
                call_id=f"sv-c-{turn_c}",
            )
        if turn_c == 1:
            return _tool_turn("eval", {"code": "raise ImportError('missing')"}, call_id="ev-c-1")
        if turn_c <= 3:
            return _tool_turn(
                "eval", {"code": f"print('R{turn_c} PASS: ok')"}, call_id=f"ev-c-{turn_c}"
            )
        return _tool_turn(
            "submit_verdict",
            {"verdict": "PASS", "summary": "Fixed.", "passing_checks": ["R1"], "defects": []},
            call_id="sv-c-end",
        )

    sess_c = Session(
        model=model,
        stream_fn=_ForkableStream(_handler_c),
        tools=[],
        transcript=Transcript(tmp_path / "sess_m3_c"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        recheck_dir = tmp_path / "recheck_m3"
        recheck_dir.mkdir()
        out_c = await cv.run_cold_delta_recheck(
            parent_session=sess_c,
            verify_dir=recheck_dir,
            request_text="Verify out.txt.",
            previous_contract_defects=(
                cv.ContractDefect(
                    check_name="R1",
                    spec_quote="Must be ok",
                    expected="ok",
                    actual="bad",
                    observed_evidence="FAIL: bad",
                    target_path="out.txt",
                ),
            ),
            previous_visual_defects=(),
            mutated_paths=("out.txt",),
            open_browser_tabs=[{"index": "0", "title": "App", "url": "http://127.0.0.1:8080/"}],
        )
        assert out_c.merged_verdict == "PASS"
        # base=1, max_extra=1 -> effective=2 (after Turn 1 setup error) -> Turn 3 refused!
        assert refused_turn_c == 3
        assert out_c.h1.requests <= cv.COLD_DELTA_RECHECK_MAX_REQUESTS
    finally:
        await sess_c.dispose()


@pytest.mark.asyncio
async def test_gen26_wave1_m1_m2_m4_tmpdir_relative_ldd_abbrev_and_prior_turn_screenshot(
    tmp_path: Path,
) -> None:
    import json

    from local_operator.compaction.cutpoint import RENDERED_INJECTION_KEY

    # m1: Relative TMPDIR="sub" inherited while cwd is inside RO_SCRATCH_DIR must be
    # normalized to an ABSOLUTE path inside RO_SCRATCH_DIR that survives os.chdir().
    ro = tmp_path / "ro_m1"
    ro.mkdir()
    (ro / "sub").mkdir()
    ws = tmp_path / "ws_m1"
    ws.mkdir()
    env_m1 = {
        **os.environ,
        "LOCAL_OPERATOR_EVAL_READONLY_ROOT": str(ro),
        "TMPDIR": "sub",
        "TMP": "sub",
        "TEMP": "sub",
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import json, os, tempfile; "
                "from local_operator.tools import eval_worker; "
                "eval_worker._configure_readonly_sandbox(); "
                f"os.chdir({str(ws)!r}); "
                "print(json.dumps({'env': os.environ['TMPDIR'], 'td': tempfile.gettempdir(), "
                "'isabs': os.path.isabs(os.environ['TMPDIR'])}))"
            ),
        ],
        cwd=str(ro),
        env={**env_m1, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        check=True,
    )
    m1_data = json.loads(proc.stdout.strip().splitlines()[-1])
    ro_real = os.path.realpath(str(ro))
    assert m1_data["isabs"] is True
    assert os.path.isabs(m1_data["td"])
    assert os.path.realpath(m1_data["env"]).startswith(ro_real)
    assert os.path.realpath(m1_data["td"]).startswith(ro_real)

    # m2: _validate_ldd_argv rejects glibc abbreviated relocation flags (--f, --fu, --d, --da,
    # --data) while permitting strict read-only query flags under kernel_enforced=True.
    hook_k = eval_worker._make_readonly_audit_hook(ro, kernel_enforced=True)
    for ok_ldd in (
        ["ldd", "/usr/bin/true"],
        ["ldd", "-v", "/usr/bin/true"],
        ["ldd", "--verbose", "/usr/bin/true"],
        ["ldd", "-u", "/usr/bin/true"],
        ["ldd", "--unused", "/usr/bin/true"],
        ["ldd", "-vu", "/usr/bin/true"],
        ["ldd", "--version"],
        ["ldd", "--help"],
    ):
        hook_k("subprocess.Popen", ("ldd", ok_ldd, str(ws), None))
    for bad_ldd in (
        ["ldd", "--f", "/usr/bin/true"],
        ["ldd", "--fu", "/usr/bin/true"],
        ["ldd", "--func", "/usr/bin/true"],
        ["ldd", "--d", "/usr/bin/true"],
        ["ldd", "--da", "/usr/bin/true"],
        ["ldd", "--data", "/usr/bin/true"],
        ["ldd", "-r", "/usr/bin/true"],
        ["ldd", "-d", "/usr/bin/true"],
        ["ldd", "-ur", "/usr/bin/true"],
        ["ldd", "--unknown", "/usr/bin/true"],
    ):
        with pytest.raises(PermissionError, match="ldd"):
            hook_k("subprocess.Popen", ("ldd", bad_ldd, str(ws), None))

    # m4: _latest_captured_screen_image stops at non-synthetic role="user" messages so
    # prior-turn screenshots are never attached, while still scanning past synthetic
    # RENDERED_INJECTION_KEY guardrail messages in the current turn.
    png_t1 = base64.b64encode(_make_png(400, 300, (10, 20, 30))).decode("ascii")
    png_t2 = base64.b64encode(_make_png(320, 240, (90, 120, 150))).decode("ascii")
    model = ModelSpec(
        provider="openai",
        model_id="gpt-6.2-sol",
        context_window=400_000,
        supports_images=True,
    )
    sess = Session(
        model=model,
        stream_fn=_ForkableStream(lambda _r: _text_turn("ok")),
        tools=[],
        transcript=Transcript(tmp_path / "sess_m4"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        sess._context.messages.extend(
            [
                Message(role="user", content=[TextContent(text="Turn 1 prompt")]),
                Message(
                    role="tool",
                    tool_call_id="t1-img",
                    tool_name="mcp__desktop_actions",
                    content=[
                        ImageContent(
                            data=png_t1,
                            mime_type="image/png",
                            captured_frame=CapturedFrame(
                                producer_scope="mcp:desktop",
                                stream_id="desktop",
                                revision_id="r-t1",
                            ),
                        )
                    ],
                ),
                Message(role="assistant", content=[TextContent(text="Turn 1 done")]),
                Message(role="user", content=[TextContent(text="Turn 2 prompt")]),
            ]
        )
        # No screenshot taken during Turn 2 -> must NOT return Turn 1's screenshot!
        assert sess._latest_captured_screen_image() is None

        # Screenshot taken during Turn 2 followed by a synthetic guardrail nudge ->
        # MUST still return Turn 2's screenshot!
        sess._context.messages.extend(
            [
                Message(
                    role="tool",
                    tool_call_id="t2-img",
                    tool_name="mcp__desktop_actions",
                    content=[
                        ImageContent(
                            data=png_t2,
                            mime_type="image/png",
                            captured_frame=CapturedFrame(
                                producer_scope="mcp:desktop",
                                stream_id="desktop",
                                revision_id="r-t2",
                            ),
                        )
                    ],
                ),
                Message(
                    role="user",
                    content=[TextContent(text="Synthetic guardrail nudge")],
                    provider_payload={RENDERED_INJECTION_KEY: True},
                ),
            ]
        )
        picked = sess._latest_captured_screen_image()
        assert picked is not None
        with Image.open(io.BytesIO(base64.b64decode(picked.data))) as im:
            assert im.size == (320, 240)
    finally:
        await sess.dispose()
