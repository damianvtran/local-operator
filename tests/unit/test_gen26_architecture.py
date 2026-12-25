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
        assert "patch with `edit` hunks" in prompt
        assert "reserve `write`/`edit` for deliverables" not in prompt
        assert "Inspect visual outputs via `read` (`visual=true`) or `eval` `show_image`" in prompt
        assert "for 5+ pages/slides" in prompt
        assert "Pre-finish audit" in prompt
        assert "re-syncing/re-pushing any externally published artifact" in prompt
        assert "Runtime env:" not in prompt

        stripped = _strip_runtime_kickoff_preamble(prompt)
        assert stripped == (
            "Current date: 2026-07-01\n\nProduce the quarterly summary in summary.md."
        )


@pytest.mark.asyncio
async def test_gen26_pillar1_rollback_oversteering_and_50pct_wall_removed(tmp_path: Path) -> None:
    assert loop_mod.SEQUENTIAL_PROBE_BATCH_WARNING == 6
    assert loop_mod.MAX_SEQUENTIAL_PROBE_NUDGES == 1
    assert loop_mod.SEQUENTIAL_PROBE_COOLDOWN_STEPS == 20
    assert loop_mod.AUTONOMOUS_GUI_EARLY_CHECKPOINT_STEP == 40
    assert loop_mod.AUTONOMOUS_GUI_EARLY_MIN_STEPS == 32
    assert loop_mod.AUTONOMOUS_GUI_STREAK_NUDGE_STEPS == 35
    assert loop_mod.MCP_SCHEMA_ERROR_NUDGE_THRESHOLD == 2
    assert builtin.EXEC_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.BASH_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.BASH_5M_TTL_SOFT_DETACH_SECONDS == 260.0
    assert DUPLICATE_READ_TEXT_MAX_AGE_ASSISTANT_TURNS == 6

    # _is_simple_single_probe_call strictly excludes eval and bash/shell.
    assert loop_mod._is_simple_single_probe_call(ToolCall(id="1", name="read", arguments={}))
    assert loop_mod._is_simple_single_probe_call(ToolCall(id="2", name="glob", arguments={}))
    assert loop_mod._is_simple_single_probe_call(ToolCall(id="3", name="grep", arguments={}))
    assert not loop_mod._is_simple_single_probe_call(
        ToolCall(id="4", name="eval", arguments={"code": "1+1"})
    )
    assert not loop_mod._is_simple_single_probe_call(
        ToolCall(id="5", name="bash", arguments={"command": "ls -la"})
    )
    assert "eval" not in loop_mod.SEQUENTIAL_PROBE_BATCH_NUDGE_PROMPT
    assert "&&" not in loop_mod.SEQUENTIAL_PROBE_BATCH_NUDGE_PROMPT

    # Neutral eval tool description.
    eval_desc = eval_tool.build_eval_tool().description
    assert "Prefer over bash" not in eval_desc
    assert "Use for Python computation" in eval_desc
    assert ">=5 without max_edge" in eval_desc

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
    assert not hasattr(loop_mod.AgentLoop, "_maybe_tile_read_image_batch")
    assert not hasattr(loop_mod.AgentLoop, "_compose_read_image_chunk")
    assert eval_tool.EVAL_IMAGE_DEFAULT_EDGE == 896
    assert eval_tool.EVAL_IMAGE_BATCH_DEFAULT_EDGE == 896
    assert eval_tool.EVAL_IMAGE_CONTACT_SHEET_MIN_COUNT == 5
    assert eval_tool.EVAL_IMAGE_CONTACT_SHEET_MAX_EDGE == 1568
    assert eval_worker._IMAGE_SHRINK_DEFAULT_EDGE == 896
    assert pruning.STALE_TOOL_READ_IMAGES_TRIGGER == 24
    assert pruning.STALE_TOOL_READ_IMAGES_KEEP == 6
    assert pruning.SHOW_IMAGE_STREAM_KEEP == 4
    assert pruning.STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES == 150
    assert pruning.STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_REQUEST_IMAGES == 165

    # 4 full-frame images via show_image stay individual at 896px!
    full_b64 = base64.b64encode(_make_png(1600, 900, (30, 120, 200))).decode("ascii")
    blocks_4, _ = eval_tool._process_eval_images(
        [{"data_b64": full_b64, "caption": f"p{i}", "max_edge": None} for i in range(1, 5)],
        None,
        tool_call_id="ev-4",
    )
    assert len(blocks_4) == 4
    for blk in blocks_4:
        with Image.open(io.BytesIO(base64.b64decode(blk.data))) as im:
            assert max(im.size) == 896

    # 5 images without explicit max_edge auto-tile up to 1568px contact sheet!
    blocks_5, lines_5 = eval_tool._process_eval_images(
        [{"data_b64": full_b64, "caption": f"p{i}", "max_edge": None} for i in range(1, 6)],
        None,
        tool_call_id="ev-5",
    )
    assert len(blocks_5) == 1
    assert any("contact sheet: 5 images tiled" in ln for ln in lines_5)
    with Image.open(io.BytesIO(base64.b64decode(blocks_5[0].data))) as sheet:
        assert max(sheet.size) <= 1568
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
async def test_gen26_pillar2_unshackled_4turn_8k_and_browser_bonus_turns(tmp_path: Path) -> None:
    assert cv.COLD_VERIFIER_MAX_REQUESTS == 8
    assert cv.COLD_VERIFIER_MAX_INSPECTION_TURNS == 4
    assert cv.MAX_BROWSER_INSPECT_BONUS_TURNS == 2
    assert cv.COLD_VERIFIER_WALL_TIMEOUT_S == 180.0
    assert cv.UNIFIED_RO_EVAL_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert cv.COLD_DELTA_RECHECK_MAX_REQUESTS == 4
    assert cv.COLD_VERIFIER_TARGET_EFFORT == "medium"

    # Simulate 2 browser_inspect turns + 4 eval turns + 1 submit_verdict = 7 requests <= 8:
    # browser_inspect bonus turns must NEVER steal eval inspection turns!
    ws = tmp_path / "ws_bonus"
    ws.mkdir()
    (ws / "out.txt").write_text("ok\n", encoding="utf-8")

    turn = 0
    seen_refusal = False

    def _seven_turn_handler(req: ChatRequest) -> list[Any]:
        nonlocal turn, seen_refusal
        for m in req.messages:
            if isinstance(m, Message) and "budget reached" in (m.text or "").lower():
                seen_refusal = True
        turn += 1
        if turn in (1, 2):
            return _tool_turn("browser_inspect", {"target": "0"}, call_id=f"bi-{turn}")
        if turn in (3, 4, 5, 6):
            return _tool_turn(
                "eval",
                {"code": f"print('R{turn - 2} PASS: checked step {turn}')"},
                call_id=f"ev-{turn}",
            )
        return _tool_turn(
            "submit_verdict",
            {
                "verdict": "PASS",
                "summary": "All 4 checks verified after 2 browser_inspect turns.",
                "requirements_checked": ["R1", "R2", "R3", "R4"],
                "passing_checks": ["R1", "R2", "R3", "R4"],
                "defects": [],
            },
            call_id="sv-7",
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
        stream_fn=_ForkableStream(_seven_turn_handler),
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
        assert outcome.h1.requests == 7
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
    assert seen_preflight_paths
    assert all("edited.xlsx" in p for p in seen_preflight_paths)
    assert not any("orig.xlsx" in p for p in seen_preflight_paths)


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
        sess_img.set_completion_verification("auto", strategy="deterministic")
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
    sess_cat0.set_completion_verification("auto", strategy="deterministic")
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
