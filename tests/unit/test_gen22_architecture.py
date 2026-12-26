"""Focused unit and E2E regression tests for Gen 22 architecture improvements.

Covers all three Gen 22 pillars:
- Pillar 1: MCP validation-error schema hints, loop MCP-schema & autonomous
  pure-GUI streak nudges (strictly silent on interactive sessions), and
  benchmark-agnostic kickoff/telemetry upgrades.
- Pillar 2: Bounded workspace inventory, lean H1/H2 budgets (4 / 3 reqs) with
  2-turn inspection + transition footer + 4 KiB ro-eval cap, 3-tier
  evidence-token grounding with retry-once error, visual-only H2 gating +
  Step 2.30 skip, mandatory ``soffice -env:UserInstallation`` (including under
  ``kernel_enforced=True``), Step 2.45 Pattern 6 self-confession guard,
  defect-proportional repair budgets via ``_install_completion_check_budget``
  (#5622 safe), Round-2 ``ImportError``/``SyntaxError`` fail-open, and scrubbed
  child observability telemetry + ``SubagentProgressEvent``.
- Pillar 3: Header-only dimension-aware image token calibration + 32k rewrite
  cap in ``compaction/pruning.py``, 4 KiB ``eval`` ok / 6 KiB error caps, and
  smart single (896px) / multi-image batch (768px) ``show_image()`` defaults.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from local_operator.compaction.pruning import (
    IMAGE_TOKEN_ESTIMATE,
    OPENAI_IMAGE_TOKEN_ESTIMATE,
    STALE_FLUSH_ECONOMIC_MAX_REWRITE_TOKENS,
    _block_image_token_estimate,
    _sniff_header_dimensions,
    _stale_flush_diagnosis,
)
from local_operator.evaluation.guest_worker import (
    GuestWorkerConfig,
    build_kickoff_prompt,
    run_guest_worker,
)
from local_operator.harness.artifact_ledger import (
    _BASELINE_PRIORITY_ROOT_DIRS,
    capture_workspace_baseline,
    collect_workspace_inventory,
)
from local_operator.harness.completion_gate import (
    SKIPPED_VERIFICATION_GATE_BUDGET_REQUESTS,
    detect_skipped_verification_admissions,
)
from local_operator.harness.contract_verifier import (
    H1_MAX_REQUESTS,
    H1_RO_EVAL_OUTPUT_LIMIT_CHARS,
    H1_SYSTEM_INSTRUCTIONS,
    H1_WALL_TIMEOUT_S,
    H2_MAX_REQUESTS,
    H2_WALL_TIMEOUT_S,
    _build_h1_submit_verdict_tool,
    _H1DefectPayload,
    _H1VerdictPayload,
    build_h1_blind_prompt,
    compute_contract_repair_budget,
    is_recheck_script_environment_error,
    run_contract_verification,
    validate_h1_submission,
)
from local_operator.harness.loop import (
    AUTONOMOUS_GUI_EARLY_CHECKPOINT_STEP,
    AUTONOMOUS_GUI_EARLY_MIN_STEPS,
    AUTONOMOUS_GUI_STREAK_NUDGE_STEPS,
    MCP_SCHEMA_ERROR_NUDGE_THRESHOLD,
    AgentLoop,
    LoopContext,
)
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
    StreamUsageEvent,
    SubagentProgressEvent,
    TextContent,
    ToolContext,
    ToolResult,
    Usage,
)
from local_operator.mcp.config import MCPStdioServerConfig
from local_operator.mcp.manager import McpManager, ServerConnection
from local_operator.mcp.tool_bridge import mcp_validation_schema_hint
from local_operator.session.session import Session
from local_operator.session.spec import SessionRoots, SessionSpec
from local_operator.session.transcript import Transcript
from local_operator.tools import builtin
from local_operator.tools import eval as eval_tool
from local_operator.tools import eval_worker
from local_operator.tools.eval import ReadonlyScriptResult
from tests.unit.session.test_scoped_request_budgets import ForkableBudgetStream

TEXT_MODEL = ModelSpec(
    provider="anthropic",
    model_id="claude-sonnet-test",
    context_window=200_000,
    supports_images=False,
)
VISION_MODEL = ModelSpec(
    provider="anthropic",
    model_id="claude-sonnet-vision-test",
    context_window=200_000,
    supports_images=True,
    supports_images_stated=True,
)
OPENAI_LARGE_MODEL = ModelSpec(
    provider="openai",
    model_id="gpt-6.2-sol",
    context_window=1_050_000,
    supports_images=True,
    supports_images_stated=True,
)


def _make_photo_bytes(width: int, height: int, fmt: str = "PNG") -> bytes:
    """Create a deterministic non-flat RGB image in the requested container format."""
    img = Image.new("RGB", (width, height))
    px = img.load()
    assert px is not None
    step_x = max(1, width // 16)
    step_y = max(1, height // 16)
    for y in range(0, height, step_y):
        for x in range(0, width, step_x):
            px[x, y] = ((x * 7) % 256, (y * 11) % 256, ((x + y) * 5) % 256)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _tool_turn(
    name: str,
    arguments: dict[str, Any],
    *,
    call_id: str,
    cost: float = 0.002,
) -> list[Any]:
    usage = Usage(
        input_tokens=120,
        output_tokens=30,
        usd_cost=cost,
        provider="anthropic",
        model_id="claude-sonnet-test",
    )
    return [
        StreamToolCallDelta(index=0, id=call_id, name=name, argument_delta=json.dumps(arguments)),
        StreamUsageEvent(usage=usage),
        StreamEndEvent(stop_reason="toolUse", usage=usage),
    ]


def _text_turn(text: str, *, cost: float = 0.001) -> list[Any]:
    usage = Usage(
        input_tokens=100,
        output_tokens=20,
        usd_cost=cost,
        provider="anthropic",
        model_id="claude-sonnet-test",
    )
    return [
        StreamTextDelta(delta=text),
        StreamUsageEvent(usage=usage),
        StreamEndEvent(stop_reason="stop", usage=usage),
    ]


def _make_workspace_tools(ws: Path) -> list[AgentTool]:
    async def _read(call_id: str, args: dict[str, Any], *_rest: Any) -> ToolResult:
        target = ws / str(args["path"])
        if target.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            data_b64 = base64.b64encode(target.read_bytes()).decode("ascii")
            return ToolResult(
                tool_call_id=call_id,
                tool_name="read",
                content=[
                    TextContent(text=f"Image {args['path']}"),
                    ImageContent(data=data_b64, mime_type="image/png"),
                ],
            )
        return ToolResult(
            tool_call_id=call_id,
            tool_name="read",
            content=[TextContent(text=target.read_text(encoding="utf-8"))],
        )

    async def _write(call_id: str, args: dict[str, Any], *_rest: Any) -> ToolResult:
        target = ws / str(args["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix.lower() == ".png":
            target.write_bytes(_make_photo_bytes(160, 120))
        else:
            target.write_text(str(args.get("content", "")), encoding="utf-8")
        return ToolResult(
            tool_call_id=call_id,
            tool_name="write",
            content=[TextContent(text=f"Wrote {args['path']}")],
        )

    async def _gui(call_id: str, args: dict[str, Any], *_rest: Any) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=call_id,
            tool_name="mcp__desktop_actions",
            content=[TextContent(text="Action ok")],
        )

    return [
        AgentTool(
            name="read",
            label="Read",
            description="Read file",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            approval_tier="read",
            execute=_read,
        ),
        AgentTool(
            name="write",
            label="Write",
            description="Write file",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
            approval_tier="write",
            execute=_write,
        ),
        AgentTool(
            name="mcp__desktop_actions",
            label="Desktop actions",
            description="GUI actions",
            parameters={"type": "object", "properties": {"actions": {"type": "array"}}},
            approval_tier="exec",
            execute=_gui,
        ),
    ]


# ===========================================================================
# Pillar 1 — MCP Validation Schema Hints, Loop Nudges, & Kickoff Upgrade
# ===========================================================================


def test_mcp_validation_schema_hint_nested_enums_bounds_dedup_and_non_schema_errors() -> None:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "actions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {
                            "type": "string",
                            "enum": ["click", "double_click", "hotkey", "key", "type", "wait"],
                        },
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                        "clicks": {"type": "integer", "minimum": 1, "maximum": 3},
                        "seconds": {"type": "number", "minimum": 0, "maximum": 30},
                    },
                    "required": ["type"],
                },
            }
        },
        "required": ["actions"],
    }

    # 1. Argument/enum error -> appends required, actions[].type enum, and bounds.
    hint = mcp_validation_schema_hint(
        "Error: action #1: unsupported action type 'left_click_placeholder'",
        schema,
        rejected_args=("bogus_flag",),
    )
    assert hint is not None
    assert len(hint) <= 360
    assert "required=[actions]" in hint
    assert "actions[].type enum=[click, double_click, hotkey, key, type, wait]" in hint
    assert "clicks(1..3)" in hint
    assert "seconds(0..30)" in hint
    assert "rejected=[bogus_flag]" in hint

    # 2. Dedup guard: when server error already lists all enum values verbatim, omit enum echo.
    verbose_err = (
        "Invalid type 'zoom': expected one of "
        "['click', 'double_click', 'hotkey', 'key', 'type', 'wait']"
    )
    hint_dedup = mcp_validation_schema_hint(verbose_err, schema)
    assert hint_dedup is not None
    assert "actions[].type enum=" not in hint_dedup
    assert "clicks(1..3)" in hint_dedup

    # 3. Non-schema errors (transient 503 / network / auth / EOF / DNS / XML / file) -> None.
    for non_schema in (
        "HTTP 503 Service Unavailable",
        "HTTP 401 Unauthorized: Invalid API key",
        "Error: invalid token provided",
        "Error: Unexpected EOF reading from server",
        "Error: unknown host api.example.com",
        "Error: authentication required",
        "Error: file missing: /tmp/foo.txt",
        "Error: invalid accessibility XML",
        "Connection timed out after 30s",
        "Permission denied by remote host",
    ):
        assert (
            mcp_validation_schema_hint(non_schema, schema) is None
        ), f"Unexpected schema hint for non-validation error: {non_schema!r}"

    # 4. Top-level scalar sibling keys (e.g. format) remain visible alongside nested objects!
    mixed_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "page_id": {"type": "string"},
            "format": {"type": "string"},
            "filter": {
                "type": "object",
                "properties": {"status": {"type": "string"}},
            },
        },
        "required": ["page_id"],
    }
    mixed_hint = mcp_validation_schema_hint(
        "Error: unknown parameter 'fmt'",
        mixed_schema,
    )
    assert mixed_hint is not None
    assert "filter keys=[status]" in mixed_hint
    assert "keys=[page_id, format]" in mixed_hint


@pytest.mark.asyncio
async def test_mcp_manager_call_tool_appends_schema_hint_and_respects_machine_read(
    tmp_path: Path,
) -> None:
    from mcp.types import CallToolResult
    from mcp.types import TextContent as McpText
    from mcp.types import Tool as McpTool

    class _FakeSession:
        async def call_tool(self, name: str, args: dict[str, Any], **_kw: Any) -> CallToolResult:
            del name, args
            return CallToolResult(
                content=[McpText(type="text", text="unsupported action type 'zoom'")],
                is_error=True,
            )

    tool_schema = {
        "type": "object",
        "properties": {
            "actions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {"type": "string", "enum": ["click", "hotkey", "wait"]},
                        "seconds": {"type": "number", "minimum": 0, "maximum": 30},
                    },
                    "required": ["type"],
                },
            }
        },
        "required": ["actions"],
    }
    manager = McpManager(cwd=tmp_path)
    conn = ServerConnection(
        name="desktop",
        config=MCPStdioServerConfig(command="true"),
        session=_FakeSession(),  # type: ignore[arg-type]
        tools=[McpTool(name="actions", description="Act", input_schema=tool_schema)],
    )
    manager._connections["desktop"] = conn

    # Interactive call: block 0 stays byte-identical, hint appended, details flagged.
    ctx_normal = ToolContext(cwd=".", session_id="s-mcp-1")
    res = await manager._execute_tool_call(
        "desktop",
        "actions",
        "tc-1",
        {"actions": [{"type": "zoom"}]},
        None,
        ctx_normal,
        deferred=False,
    )
    assert res.is_error is True
    assert isinstance(res.content[0], TextContent)
    assert res.content[0].text == "Error: unsupported action type 'zoom'"
    assert len(res.content) == 2
    assert isinstance(res.content[1], TextContent)
    assert "[Schema hint:" in res.content[1].text
    assert "INVALID actions[].type='zoom'" in res.content[1].text
    assert "[click, hotkey, wait]" in res.content[1].text
    assert (res.details or {}).get("mcp_schema_error") is True

    # machine_read=True -> no schema hint appended and no tag added.
    ctx_machine = ToolContext(cwd=".", session_id="s-mcp-2", result_parsed_by_harness=True)
    res_m = await manager._execute_tool_call(
        "desktop",
        "actions",
        "tc-2",
        {"actions": [{"type": "zoom"}]},
        None,
        ctx_machine,
        deferred=False,
    )
    assert res_m.is_error is True
    assert len(res_m.content) == 1
    assert (res_m.details or {}).get("mcp_schema_error") is None

    # Raised transport exception (e.g. ConnectionError / Unexpected EOF) -> no schema hint/tag!
    class _BrokenSession:
        async def call_tool(self, name: str, args: dict[str, Any], **_kw: Any) -> CallToolResult:
            del name, args
            raise ConnectionError("Unexpected EOF reading from server")

    manager._connections["desktop"] = ServerConnection(
        name="desktop",
        config=MCPStdioServerConfig(command="true"),
        session=_BrokenSession(),  # type: ignore[arg-type]
        tools=[McpTool(name="actions", description="Act", input_schema=tool_schema)],
    )
    res_err = await manager._execute_tool_call(
        "desktop",
        "actions",
        "tc-3",
        {"actions": []},
        None,
        ctx_normal,
        deferred=False,
    )
    assert res_err.is_error is True
    assert "[Schema hint:" not in res_err.text
    assert (res_err.details or {}).get("mcp_schema_error") is None


@pytest.mark.asyncio
async def test_loop_mcp_schema_error_and_autonomous_gui_streak_nudges() -> None:
    assert MCP_SCHEMA_ERROR_NUDGE_THRESHOLD == 2
    assert AUTONOMOUS_GUI_STREAK_NUDGE_STEPS == 35
    assert AUTONOMOUS_GUI_EARLY_CHECKPOINT_STEP == 40
    assert AUTONOMOUS_GUI_EARLY_MIN_STEPS == 32

    # 1. MCP schema error nudge fires ONCE at 3 schema errors in a turn.
    async def _failing_mcp(call_id: str, args: dict[str, Any], *_rest: Any) -> ToolResult:
        return ToolResult(
            tool_call_id=call_id,
            tool_name="mcp__desktop_actions",
            content=[TextContent(text=f"Error: unsupported action {args.get('n')}")],
            is_error=True,
            details={"mcp_schema_error": True},
        )

    async def _noop_eval(call_id: str, args: dict[str, Any], *_rest: Any) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=call_id,
            tool_name="eval",
            content=[TextContent(text="ok")],
        )

    tools = [
        AgentTool(
            name="mcp__desktop_actions",
            label="GUI",
            description="GUI",
            parameters={"type": "object", "properties": {"n": {"type": "integer"}}},
            execute=_failing_mcp,
        ),
        AgentTool(
            name="eval",
            label="Eval",
            description="Eval",
            parameters={"type": "object", "properties": {"code": {"type": "string"}}},
            execute=_noop_eval,
        ),
    ]

    step = 0

    def _schema_err_stream(_req: ChatRequest) -> list[Any]:
        nonlocal step
        step += 1
        if step <= 4:
            return _tool_turn("mcp__desktop_actions", {"n": step}, call_id=f"mc-{step}")
        return _text_turn("Recovered.")

    ctx = LoopContext(messages=[], tools=tools)
    loop = AgentLoop()
    cfg = LoopConfig(
        model=TEXT_MODEL,
        stream_fn=ForkableBudgetStream(_schema_err_stream),
        convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
        autonomous_checkpoints=False,
    )
    async for _ev in loop.run([Message.user("Do task")], ctx, cfg):
        pass
    schema_nudges = [
        m
        for m in ctx.messages
        if isinstance(m, Message) and m.role == "user" and "Tool-schema note:" in (m.text or "")
    ]
    assert len(schema_nudges) == 2

    # 2. Pure-GUI streak nudge fires ONCE at 20 stalled pure-GUI steps
    #    (visual_stagnation_streak >= 2) when autonomous_checkpoints=True,
    #    and NEVER when autonomous_checkpoints=False (interactive sessions untouched!).
    stalled_png_b64 = base64.b64encode(_make_photo_bytes(160, 100)).decode("ascii")

    async def _ok_gui(call_id: str, args: dict[str, Any], *_rest: Any) -> ToolResult:
        return ToolResult(
            tool_call_id=call_id,
            tool_name="mcp__desktop_actions",
            content=[
                TextContent(text=f"step {args.get('n')}"),
                ImageContent(data=stalled_png_b64, mime_type="image/jpeg"),
            ],
        )

    gui_tools = [
        AgentTool(
            name="mcp__desktop_actions",
            label="GUI",
            description="GUI",
            parameters={"type": "object", "properties": {"n": {"type": "integer"}}},
            execute=_ok_gui,
        ),
        AgentTool(
            name="eval",
            label="Eval",
            description="Eval",
            parameters={"type": "object", "properties": {"code": {"type": "string"}}},
            execute=_noop_eval,
        ),
    ]

    for auto_flag, expect_count in ((True, 1), (False, 0)):
        gstep = 0

        def _gui_stream(_req: ChatRequest) -> list[Any]:
            nonlocal gstep
            gstep += 1
            if gstep <= 36:
                return _tool_turn("mcp__desktop_actions", {"n": gstep}, call_id=f"gs-{gstep}")
            return _text_turn("Finished.")

        gctx = LoopContext(messages=[], tools=gui_tools)
        gloop = AgentLoop()
        gcfg = LoopConfig(
            model=TEXT_MODEL,
            stream_fn=ForkableBudgetStream(_gui_stream),
            convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
            autonomous_checkpoints=auto_flag,
        )
        async for _ev in gloop.run([Message.user("Work")], gctx, gcfg):
            pass
        streak_nudges = [
            m
            for m in gctx.messages
            if isinstance(m, Message)
            and m.role == "user"
            and "35 consecutive GUI steps" in (m.text or "")
        ]
        assert len(streak_nudges) == expect_count


def test_kickoff_prompt_gen22_generalizable_rules(tmp_path: Path) -> None:
    cfg = GuestWorkerConfig(
        instruction="Complete the requested workspace report.",
        provider="anthropic",
        model="claude-sonnet-test",
        output_dir=str(tmp_path / "out"),
        config_dir=str(tmp_path / "cfg"),
        cwd=str(tmp_path),
    )
    prompt = build_kickoff_prompt(cfg)
    lowered = prompt.lower()
    # Zero benchmark/app-specific identifiers.
    for forbidden in ("osworld", "trippza", "nippets", "overleaf", "wandb"):
        assert forbidden not in lowered
    # Key generalizable Gen 26 lean kickoff guidance present.
    assert "`todo`" in prompt
    assert "Programmatic first & batching" in prompt
    assert 'hotkey (keys=["ctrl","s"])' in prompt
    assert "Sources, structure & visuals" in prompt
    assert "verify codes/IDs via zoom crop" in prompt
    assert "Scrub secrets only in repo copies" in prompt
    assert "contact sheet" in prompt
    assert "Pre-finish audit" in prompt
    assert "Runtime env:" not in prompt


# ===========================================================================
# Pillar 2 — Workspace Inventory, H1/H2 v2, Proof Gate, soffice, Step 2.45, R2
# ===========================================================================


def test_collect_workspace_inventory_priority_filters_and_secret_scrubbing(tmp_path: Path) -> None:
    assert _BASELINE_PRIORITY_ROOT_DIRS == ("Desktop", "Documents")
    secret = "sk-secret-inventory-token-999"
    (tmp_path / "Desktop").mkdir()
    (tmp_path / "Documents").mkdir()
    (tmp_path / "Downloads").mkdir()
    (tmp_path / "Templates").mkdir()
    (tmp_path / ".hidden_dir").mkdir()
    (tmp_path / "Desktop" / "report.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (tmp_path / "Desktop" / f"note_{secret}.txt").write_text("hi", encoding="utf-8")
    (tmp_path / "Desktop" / "subproj").mkdir()
    (tmp_path / "Desktop" / "subproj" / "app.py").write_text("print(1)\n", encoding="utf-8")
    (tmp_path / "Documents" / "spec.pdf").write_bytes(b"%PDF-1.4\n" * 200)
    (tmp_path / "Downloads" / "input.json").write_text("{}", encoding="utf-8")
    (tmp_path / "Templates" / "stub.txt").write_text("ignore", encoding="utf-8")
    (tmp_path / ".hidden_dir" / "secret.txt").write_text("ignore", encoding="utf-8")
    (tmp_path / "Desktop" / ".env").write_text("KEY=1", encoding="utf-8")
    (tmp_path / "Desktop" / "draft.swp").write_text("swap", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    (tmp_path / "Desktop" / "link.txt").symlink_to(outside)

    inv = collect_workspace_inventory(
        tmp_path, max_entries=40, max_depth=2, budget_ms=500.0, secrets=(secret,)
    )
    joined = "\n".join(inv)
    assert secret not in joined
    assert any("Desktop/report.csv" in item for item in inv)
    assert any("Desktop/subproj/ (dir)" in item for item in inv)
    assert any("Desktop/subproj/app.py" in item for item in inv)
    assert any("Documents/spec.pdf" in item for item in inv)
    assert any("Downloads/input.json" in item for item in inv)
    assert "Templates" not in joined
    assert ".hidden_dir" not in joined
    assert ".env" not in joined
    assert "draft.swp" not in joined
    assert "link.txt" not in joined

    h1_prompt = build_h1_blind_prompt(
        request_text="Verify Desktop/report.csv",
        h1_dir=tmp_path / "h1",
        workspace_inventory=inv,
        secrets=(secret,),
    )
    assert "Workspace files (bounded overview, <=40 entries):" in h1_prompt
    assert "Desktop/report.csv" in h1_prompt
    assert secret not in h1_prompt

    # Regression (Wave 1 MAJOR-2): noisy Downloads/ (600 files) MUST NEVER starve
    # nested Desktop/proj/ or Documents/sub/ deliverables in either baseline or inventory!
    noisy = tmp_path / "noisy_ws"
    (noisy / "Desktop" / "proj").mkdir(parents=True)
    (noisy / "Documents" / "sub").mkdir(parents=True)
    (noisy / "Downloads").mkdir(parents=True)
    (noisy / "Desktop" / "proj" / "deliverable.pptx").write_bytes(b"pptx")
    (noisy / "Documents" / "sub" / "report.docx").write_bytes(b"docx")
    for idx in range(600):
        (noisy / "Downloads" / f"junk_{idx:04d}.txt").write_text("x", encoding="utf-8")

    baseline_stats, _ = capture_workspace_baseline(noisy, max_entries=500, max_wall_ms=500.0)
    assert "Desktop/proj/deliverable.pptx" in baseline_stats
    assert "Documents/sub/report.docx" in baseline_stats

    noisy_inv = collect_workspace_inventory(noisy, max_entries=40, max_depth=2, budget_ms=500.0)
    assert any("Desktop/proj/deliverable.pptx" in item for item in noisy_inv)
    assert any("Documents/sub/report.docx" in item for item in noisy_inv)


def test_h1_turn1_template_injects_ro_scratch_dir_and_file_globals(tmp_path: Path) -> None:
    """Gen 23: H1 Turn-1 runs lean direct Python using RO_SCRATCH_DIR & ro_render_pages."""
    assert "RO_SCRATCH_DIR" in H1_SYSTEM_INSTRUCTIONS
    assert "ro_render_pages(path, dpi=150)" in H1_SYSTEM_INSTRUCTIONS
    assert "MANDATORY TURN-2 FAST-PASS" in H1_SYSTEM_INSTRUCTIONS
    # Execute a script referencing both __file__ and RO_SCRATCH_DIR globals.
    ro_dir = tmp_path / "ro_scratch"
    ro_dir.mkdir()
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "assert Path(__file__).parent == RO_SCRATCH_DIR\n"
        "(RO_SCRATCH_DIR / 'probe.txt').write_text('ok', encoding='utf-8')\n"
        "sys.exit(0)\n"
    )
    p = ro_dir / "verify_contract.py"
    p.write_text(script, encoding="utf-8")
    exit_code: int | None = None
    try:
        exec(
            compile(script, str(p), "exec"),
            {"__name__": "__main__", "__file__": str(p), "RO_SCRATCH_DIR": ro_dir},
        )
    except SystemExit as exc:
        exit_code = int(exc.code) if isinstance(exc.code, int) else 1
    assert exit_code == 0
    assert (ro_dir / "probe.txt").read_text(encoding="utf-8") == "ok"


def test_h1_constants_repair_budget_and_three_tier_grounding() -> None:
    assert H1_MAX_REQUESTS == 6
    assert H1_WALL_TIMEOUT_S == 120.0
    assert H2_MAX_REQUESTS == 5
    assert H2_WALL_TIMEOUT_S == 150.0
    assert H1_RO_EVAL_OUTPUT_LIMIT_CHARS == 10 * 1024
    assert compute_contract_repair_budget(0) == 12
    assert compute_contract_repair_budget(1) == 12
    assert compute_contract_repair_budget(2) == 16
    assert compute_contract_repair_budget(5) == 16

    # Tier 3 evidence-token grounding: paraphrased defect with >= 2 distinct observed tokens passes!
    paraphrased = _H1VerdictPayload(
        verdict="FAIL",
        summary="Checklist incomplete.",
        passing_checks=[],
        defects=[
            _H1DefectPayload(
                check_name="check_items",
                expected="15 items including event_signup",
                actual="only 14 items present; event_signup omitted",
                observed_evidence="QA_CHECKLIST.md shows 14 checked entries and lacks event_signup",
            )
        ],
    )
    v, o, defs, _ = validate_h1_submission(
        paraphrased,
        inspection_calls=1,
        captured_outputs=["Read QA_CHECKLIST.md: count=14; missing key event_signup"],
        script_fail_lines=(),
    )
    assert v == "FAIL" and o == "fail" and len(defs) == 1

    # Single observed filename alone (without a second observed value/identifier) MUST NOT ground!
    single_tok = _H1VerdictPayload(
        verdict="FAIL",
        summary="Vague claim.",
        passing_checks=[],
        defects=[
            _H1DefectPayload(
                check_name="check_vague",
                expected="clean formatting",
                actual="wrong formatting",
                observed_evidence="report.txt does not look right in output",
            )
        ],
    )
    v1, o1, d1, _ = validate_h1_submission(
        single_tok,
        inspection_calls=1,
        captured_outputs=["Read report.txt: rows=50 status=ready"],
        script_fail_lines=(),
    )
    assert (v1, o1, d1) == ("PASS", "pass_unproved_fail_downgraded", ())


@pytest.mark.asyncio
async def test_h1_submit_verdict_retries_once_on_ungrounded_fail_before_downgrade() -> None:
    holder: dict[str, Any] = {
        "submitted": False,
        "inspection_calls": 1,
        "captured_outputs": ["summary.txt: rows=12 status=draft"],
        "script_fail_lines": [],
        "grounding_retry_used": False,
    }
    tool = _build_h1_submit_verdict_tool(
        holder=holder,
        is_parallel_with_other_tools=lambda: False,
    )

    ungrounded_args = {
        "verdict": "FAIL",
        "summary": "Speculation.",
        "passing_checks": [],
        "defects": [
            {
                "check_name": "check_style",
                "expected": "polished prose",
                "actual": "unpolished wording",
                "observed_evidence": "the wording looks inconsistent with expectations",
            }
        ],
    }

    tool_ctx = ToolContext(cwd=".", session_id="h1-retry-test")
    # Attempt 1: returns is_error=True, does NOT silently flip to PASS!
    res1 = await tool.execute("sv-1", ungrounded_args, None, None, tool_ctx)
    assert res1.is_error is True
    assert "could not be grounded" in res1.text
    assert holder["submitted"] is False
    assert holder["grounding_retry_used"] is True

    # Attempt 2 (still ungrounded): now downgrades cleanly to PASS.
    res2 = await tool.execute("sv-2", ungrounded_args, None, None, tool_ctx)
    assert res2.is_error is False
    assert holder["submitted"] is True
    assert holder["verdict"] == "PASS"
    assert holder["outcome"] == "pass_unproved_fail_downgraded"

    # Separate holder: retry succeeds when second attempt quotes exact observed tokens!
    holder2: dict[str, Any] = {
        "submitted": False,
        "inspection_calls": 1,
        "captured_outputs": ["summary.txt: rows=12 status=draft"],
        "script_fail_lines": [],
        "grounding_retry_used": False,
    }
    tool2 = _build_h1_submit_verdict_tool(
        holder=holder2,
        is_parallel_with_other_tools=lambda: False,
    )
    r_err = await tool2.execute("sv-a", ungrounded_args, None, None, tool_ctx)
    assert r_err.is_error is True
    r_ok = await tool2.execute(
        "sv-b",
        {
            "verdict": "FAIL",
            "summary": "Row count mismatch.",
            "passing_checks": [],
            "defects": [
                {
                    "check_name": "check_rows",
                    "expected": "20",
                    "actual": "rows=12",
                    "observed_evidence": "summary.txt reported rows=12 and status=draft",
                }
            ],
        },
        None,
        None,
        tool_ctx,
    )
    assert r_ok.is_error is False
    assert holder2["submitted"] is True
    assert holder2["verdict"] == "FAIL"
    assert holder2["outcome"] == "fail"


def test_eval_worker_soffice_enforces_user_installation_even_under_kernel_sandbox(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    ro = tmp_path / "ro"
    ro.mkdir()
    clean_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}

    for kernel_enforced in (False, True):
        hook = eval_worker._make_readonly_audit_hook(ro, kernel_enforced=kernel_enforced)

        def _call(argv: list[str]) -> None:
            hook("subprocess.Popen", (argv[0], argv, str(ws), clean_env))

        # Missing -env:UserInstallation= -> denied fast with actionable error!
        with pytest.raises(PermissionError, match=r"-env:UserInstallation="):
            _call(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(ro), "a.pptx"])

        # -env:UserInstallation outside RO_SCRATCH_DIR -> denied!
        with pytest.raises(PermissionError, match=r"-env:UserInstallation"):
            _call(
                [
                    "soffice",
                    f"-env:UserInstallation=file://{ws}/lo_profile",
                    "--headless",
                    "--convert-to",
                    "pdf",
                    "--outdir",
                    str(ro),
                    "a.pptx",
                ]
            )

        # Remote URI scheme -> denied!
        with pytest.raises(PermissionError, match=r"local file://"):
            _call(
                [
                    "soffice",
                    "-env:UserInstallation=http://127.0.0.1/lo_profile",
                    "--headless",
                    "--outdir",
                    str(ro),
                    "a.pptx",
                ]
            )

        # Valid file:// URI inside RO_SCRATCH_DIR -> permitted!
        _call(
            [
                "soffice",
                f"-env:UserInstallation=file://{ro}/lo_profile",
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(ro),
                "a.pptx",
            ]
        )
        # Single --version flag still allowed.
        _call(["soffice", "--version"])


def test_is_recheck_script_environment_error_and_step245_pattern6() -> None:
    assert SKIPPED_VERIFICATION_GATE_BUDGET_REQUESTS == 6

    # Round-2 script environment errors fail open.
    for exc_name in ("ModuleNotFoundError", "ImportError", "SyntaxError", "IndentationError"):
        res = ReadonlyScriptResult(
            ok=False,
            returncode=1,
            stdout="",
            stderr=f"Traceback:\n{exc_name}: bad import or syntax",
            timed_out=False,
            sandbox_mode="audithook_only",
        )
        assert is_recheck_script_environment_error(res) is True

    # Real FAIL: output is NOT an environment error!
    real_fail = ReadonlyScriptResult(
        ok=False,
        returncode=1,
        stdout='FAIL: check_total | SPEC="10" | EXPECTED=10 | ACTUAL=5\n',
        stderr="ImportError: optional helper missing",
        timed_out=False,
        sandbox_mode="audithook_only",
    )
    assert is_recheck_script_environment_error(real_fail) is False
    assert (
        is_recheck_script_environment_error(
            ReadonlyScriptResult(
                ok=True,
                returncode=0,
                stdout="",
                stderr="",
                timed_out=False,
                sandbox_mode="seatbelt",
            )
        )
        is False
    )

    # Step 2.45 Pattern 6: catches explicit unverified-deliverable & memory-over-lookup confessions.
    positives = [
        "I haven't looked at the rendered PDF yet.",
        "I did not verify the exported PDF.",
        "I did not inspect the final output video.",
        "I haven't checked the remaining slides.",
        "I didn't review the updated model.",
        "I haven't verified the updated worksheets.",
        "I relied on my own memory rather than verifying against the primary source.",
        "I could not fix this mismatch.",
        "I didn't try to match the reference template layout.",
    ]
    for sample in positives:
        hits = detect_skipped_verification_admissions(sample)
        assert hits, f"Expected Pattern 6 hit for: {sample!r}"

    # Zero FP on clean summaries, routine engineering caveats, and intentional exemptions.
    negatives = [
        "I updated report.xlsx, recalculated formulas, and inspected every sheet cleanly.",
        "I didn't open the PDF — I rendered it via soffice and inspected every page.",
        "As requested, I did not inspect the final archive and left it untouched.",
        "I did not modify the existing baseline rows per your instructions.",
        "I did not check all 4,000 unrelated files in the repo.",
        "I haven't reviewed all legacy modules outside the changed path.",
        "I did not open the remaining unrelated PRs.",
        "We couldn't beat the 1.2ms hardware ceiling, so we kept the 1.4ms solution.",
        "I didn't check the output of the optional linter.",
        "Done as you asked; I did not check all other tables.",
    ]
    for sample in negatives:
        assert detect_skipped_verification_admissions(sample) == [], f"False positive: {sample!r}"


@pytest.mark.asyncio
async def test_session_h2_visual_only_step230_skip_zero_target_skip_and_uncapped_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_s22"))
    monkeypatch.setattr(
        "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
        lambda **_kw: [],
    )
    ws = tmp_path / "ws_s22"
    ws.mkdir()
    (ws / "in.txt").write_text("ok\n", encoding="utf-8")

    # 1. PR #5622 default: _completion_verification_mode == "off", strategy == "deterministic".
    sess_def = Session(
        model=VISION_MODEL,
        stream_fn=ForkableBudgetStream(lambda _r: _text_turn("ok")),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_def"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        assert sess_def._completion_verification_mode == "off"
        assert sess_def._completion_verification_strategy == "deterministic"
    finally:
        await sess_def.dispose()

    # 2. Gen 26 Cat-0 empty-target protection: GUI calls with 0 mutated files
    #    STILL enter Step 2.35 so early exits without saved deliverables cannot
    #    slip past cold verification; uncapped empty sandboxes with 0 GUI calls
    #    and 0 workspace files still fast-skip.
    g_step = 0

    def _pure_gui_no_targets(req: ChatRequest) -> list[Any]:
        nonlocal g_step
        first_u = next(
            (m.text or "" for m in req.messages if isinstance(m, Message) and m.role == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_u:
            return _tool_turn(
                "submit_verdict",
                {
                    "verdict": "PASS",
                    "summary": "Checked screen and workspace.",
                    "passing_checks": ["checked"],
                    "defects": [],
                },
                call_id="cv-zero-pass",
            )
        g_step += 1
        if g_step <= 6:
            return _tool_turn("mcp__desktop_actions", {"actions": []}, call_id=f"g-{g_step}")
        return _text_turn("Done clicking.")

    sess_zero = Session(
        model=VISION_MODEL,
        stream_fn=ForkableBudgetStream(_pure_gui_no_targets),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_zero"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_zero.set_completion_verification("auto", strategy="deterministic")
    try:
        await sess_zero.prompt("Perform GUI check.")
    finally:
        await sess_zero.dispose()
    assert sess_zero.completion_verification_telemetry["contract_verifier_ran"] is True
    assert sess_zero.completion_verification_telemetry["visual_inspector_ran"] is False

    empty_ws = tmp_path / "ws_empty_s22"
    empty_ws.mkdir()
    e_step = 0

    def _uncapped_empty_reads(_r: ChatRequest) -> list[Any]:
        nonlocal e_step
        e_step += 1
        if e_step <= 3:
            return _tool_turn("bash", {"command": "true"}, call_id=f"er-{e_step}")
        return _text_turn("Nothing found.")

    sess_empty = Session(
        model=VISION_MODEL,
        stream_fn=ForkableBudgetStream(_uncapped_empty_reads),
        tools=_make_workspace_tools(empty_ws),
        transcript=Transcript(tmp_path / "t_empty"),
        cwd=str(empty_ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_empty.set_completion_verification("auto", strategy="deterministic")
    try:
        await sess_empty.prompt("Inspect empty sandbox.")
    finally:
        await sess_empty.dispose()
    assert sess_empty.completion_verification_telemetry["contract_verifier_ran"] is False

    # 3. Non-visual text deliverable + 6+ GUI calls + open CDP tabs -> H1 runs, H2 SKIPPED!
    monkeypatch.setattr(
        "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
        lambda **_kw: [{"index": "0", "title": "App", "url": "http://127.0.0.1:8080/"}],
    )
    nv_step = 0

    def _non_visual_with_gui(req: ChatRequest) -> list[Any]:
        nonlocal nv_step
        first_u = next(
            (m.text or "" for m in req.messages if isinstance(m, Message) and m.role == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_u:
            return _tool_turn(
                "submit_verdict",
                {
                    "verdict": "PASS",
                    "summary": "Text file verified.",
                    "passing_checks": ["c1"],
                    "defects": [],
                },
                call_id="h1-nv",
            )
        nv_step += 1
        if nv_step <= 6:
            return _tool_turn("mcp__desktop_actions", {"actions": []}, call_id=f"nvg-{nv_step}")
        if nv_step == 7:
            return _tool_turn("write", {"path": "notes.txt", "content": "done\n"}, call_id="nvw")
        return _text_turn("Saved notes.txt.")

    sess_nv = Session(
        model=VISION_MODEL,
        stream_fn=ForkableBudgetStream(_non_visual_with_gui),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_nv"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_nv.set_completion_verification("auto", strategy="deterministic")
    try:
        await sess_nv.prompt("Write notes.txt.")
    finally:
        await sess_nv.dispose()
    tel_nv = sess_nv.completion_verification_telemetry
    assert tel_nv["contract_verifier_ran"] is True
    assert tel_nv["visual_inspector_ran"] is False

    # 4. Step 2.30 already audited cleanly -> H2 SKIPPED even for a visual PNG deliverable!
    monkeypatch.setattr(
        "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
        lambda **_kw: [],
    )
    s230_step = 0

    def _step230_then_h1(req: ChatRequest) -> list[Any]:
        nonlocal s230_step
        first_u = next(
            (m.text or "" for m in req.messages if isinstance(m, Message) and m.role == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_u:
            return _tool_turn(
                "submit_verdict",
                {"verdict": "PASS", "summary": "OK", "passing_checks": ["ok"], "defects": []},
                call_id="h1-230",
            )
        s230_step += 1
        if s230_step <= 5:
            return _tool_turn("read", {"path": "in.txt"}, call_id=f"r230-{s230_step}")
        if s230_step == 6:
            # Write uninspected PNG -> triggers Step 2.30 visual gate!
            return _tool_turn("write", {"path": "plot.png", "content": ""}, call_id="w230-png")
        if s230_step == 7:
            return _text_turn("Saved plot.png.")
        if s230_step == 8:
            # Step 2.30 continuation: inspect plot.png cleanly.
            return _tool_turn("read", {"path": "plot.png"}, call_id="r230-png")
        return _text_turn("Visually verified plot.png.")

    sess_230 = Session(
        model=VISION_MODEL,
        stream_fn=ForkableBudgetStream(_step230_then_h1),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_230"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_230.set_completion_verification("auto", strategy="deterministic")
    try:
        await sess_230.prompt("Create plot.png.")
    finally:
        await sess_230.dispose()
    tel_230 = sess_230.completion_verification_telemetry
    # Gen 26: Step 2.30 visual_gate is unified into Step 2.35 for deterministic
    # turns with >=3 tool calls so the cold verifier owns visual inspection directly.
    assert tel_230["visual_gate_triggered_count"] == 0
    assert tel_230["contract_verifier_ran"] is True
    assert tel_230["visual_inspector_ran"] is True


@pytest.mark.asyncio
async def test_e2e_h2_3req_crop_turn2_h1_observability_and_round2_importerror_fail_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_e2e22"))
    monkeypatch.setattr(
        "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
        lambda **_kw: [],
    )
    ws = tmp_path / "ws_e2e22"
    ws.mkdir()
    (ws / "chart.png").write_bytes(_make_photo_bytes(200, 140))
    (ws / "out.txt").write_text("bad=1\n", encoding="utf-8")

    # 1. E2E H2 at H2_MAX_REQUESTS=3: Turn 1 overview, Turn 2 zoom-crop + transition footer,
    #    Turn 3 submit_verdict("FAIL") with crop attached, plus SubagentProgressEvent emitted!
    h1_t = 0
    h2_t = 0
    h2_saw_transition_footer = False
    progress_events: list[SubagentProgressEvent] = []

    def _h1_h2_stream(req: ChatRequest) -> list[Any]:
        nonlocal h1_t, h2_t, h2_saw_transition_footer
        first_u = next(
            (m.text or "" for m in req.messages if isinstance(m, Message) and m.role == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_u:
            h1_t += 1
            if h1_t == 1:
                # Wave 1 MINOR-5: errored cell with stdout BEFORE ZeroDivisionError MUST
                # capture the exception summary line, NOT trailing stdout!
                return _tool_turn(
                    "eval",
                    {"code": "print('checking step 1')\n1 / 0\n"},
                    call_id="h1-e0-err",
                )
            if h1_t == 2:
                # Write a verify_contract.py that raises ModuleNotFoundError on Round-2 recheck
                # (after first passing an inline FAIL: print for Turn 2).
                code = (
                    "p = RO_SCRATCH_DIR / 'verify_contract.py'\n"
                    "p.write_text('import nonexistent_pkg_gen22\\n', encoding='utf-8')\n"
                    "print('FAIL: check_out | SPEC=ok | EXPECTED=ok | ACTUAL=bad=1')\n"
                )
                return _tool_turn("eval", {"code": code}, call_id="h1-e1")
            return _tool_turn(
                "submit_verdict",
                {
                    "verdict": "FAIL",
                    "summary": "Found bad=1 in out.txt [secret:sk-canary-22]",
                    "passing_checks": [],
                    "defects": [
                        {
                            "check_name": "check_out",
                            "expected": "ok",
                            "actual": "bad=1",
                            "observed_evidence": (
                                "FAIL: check_out | SPEC=ok | EXPECTED=ok | ACTUAL=bad=1"
                            ),
                        }
                    ],
                },
                call_id="h1-sv",
            )
        if "[role: visual_inspector]" in first_u:
            h2_t += 1
            if h2_t == 1:
                return _tool_turn(
                    "eval",
                    {"code": "show_image('chart.png', 'overview')"},
                    call_id="h2-e1",
                )
            if h2_t == 2:
                code = (
                    "from PIL import Image\n"
                    "crop = Image.open('chart.png').crop((0, 0, 80, 60))\n"
                    "cp = RO_SCRATCH_DIR / 'zoom.png'\n"
                    "crop.save(cp)\n"
                    "show_image(cp, 'zoom')\n"
                )
                return _tool_turn("eval", {"code": code}, call_id="h2-e2")
            last_tool = next(
                (m for m in reversed(req.messages) if isinstance(m, Message) and m.role == "tool"),
                None,
            )
            if last_tool is not None and "Inspection budget complete" in (last_tool.text or ""):
                h2_saw_transition_footer = True
            return _tool_turn(
                "submit_verdict",
                {
                    "verdict": "FAIL",
                    "summary": "Legend overlap on chart.png",
                    "defects": [
                        {
                            "target": "chart.png",
                            "issue": "Legend box overlaps the chart title text",
                            "expected": "Clear separation",
                            "crop_path": "zoom.png",
                        }
                    ],
                },
                call_id="h2-sv",
            )
        return _text_turn("parent")

    sess = Session(
        model=VISION_MODEL,
        stream_fn=ForkableBudgetStream(_h1_h2_stream),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_h1h2"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess.subscribe(
        lambda ev: progress_events.append(ev) if isinstance(ev, SubagentProgressEvent) else None
    )
    try:
        outcome = await run_contract_verification(
            parent_session=sess,
            request_text="Create out.txt and chart.png",
            mutated_entries=["out.txt (new, 6B)", "chart.png (new, 1000B)"],
            needs_visual_audit=True,
            secrets=("sk-canary-22",),
        )
        assert outcome.merged_verdict == "FAIL"
        assert outcome.h1.verdict == "FAIL"
        assert "sk-canary-22" not in outcome.h1.summary
        assert outcome.h1.defect_checks == ("check_out",)
        assert any(
            "eval:err:" in t and "ZeroDivisionError: division by zero" in t
            for t in outcome.h1.tool_trace
        )
        assert all("checking step 1" not in t for t in outcome.h1.tool_trace)
        assert any(t.startswith("eval:ok:") for t in outcome.h1.tool_trace)
        assert outcome.h2 is not None
        assert outcome.h2.verdict == "FAIL"
        assert outcome.h2.requests == 3
        assert len(outcome.h2.crops) == 1
        assert outcome.h2.defect_checks == ("chart.png",)
        assert h2_saw_transition_footer is True
        assert any("contract_verifier:" in ev.progress for ev in progress_events)
        assert any("visual_inspector:" in ev.progress for ev in progress_events)
        assert all("sk-canary-22" not in ev.progress for ev in progress_events)

        # Verify proportional repair budget on 2 defects is 16 and unenforced on uncapped session!
        b, unsub = sess._install_completion_check_budget(
            compute_contract_repair_budget(len(outcome.h1.defects) + len(outcome.h2.defects)),
            scope="contract-verify-repair",
        )
        assert b.max_requests == 16
        assert b.enforced is False
        unsub()

        # Verify Round-2 ModuleNotFoundError fails open without spawning a follow-up!
        sess._turn_contract_verify_dir = outcome.contract_dir
        sess._turn_contract_verify_h1_dir = outcome.h1_dir
        sess._turn_contract_verify_script_path = outcome.script_path
        sess._turn_contract_verify_h1_had_fail = True
        sess._turn_in_contract_verify_repair = True
        followup = await sess._handle_active_contract_verify_yield()
        assert followup == []
        assert sess._deterministic_recheck_ran is True
        assert sess._deterministic_recheck_followup_triggered is False
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_guest_worker_serializes_gen22_verifier_observability_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_gw22"))
    monkeypatch.setattr(
        "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
        lambda **_kw: [],
    )
    ws = tmp_path / "ws_gw22"
    ws.mkdir()
    (ws / "in.txt").write_text("ok\n", encoding="utf-8")

    p_step = 0

    def _respond(req: ChatRequest) -> list[Any]:
        nonlocal p_step
        first_u = next(
            (m.text or "" for m in req.messages if isinstance(m, Message) and m.role == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_u:
            return _tool_turn(
                "submit_verdict",
                {
                    "verdict": "PASS",
                    "summary": "Clean verification summary.",
                    "passing_checks": ["c1"],
                    "defects": [],
                },
                call_id="h1-gw",
            )
        p_step += 1
        if p_step <= 5:
            return _tool_turn("read", {"path": "in.txt"}, call_id=f"r-{p_step}")
        if p_step == 6:
            return _tool_turn("write", {"path": "out.txt", "content": "done\n"}, call_id="w-6")
        return _text_turn("Completed cleanly.")

    from contextlib import asynccontextmanager

    out_dir = tmp_path / "out_gw22"
    cfg = GuestWorkerConfig(
        instruction="Write out.txt.",
        provider="anthropic",
        model="claude-sonnet-test",
        output_dir=str(out_dir),
        config_dir=str(tmp_path / "cfg_gw22_inner"),
        cwd=str(ws),
        completion_verification="auto",
        completion_verification_strategy="deterministic",
        verifier_rounds=0,
        warm_audit_rounds=0,
    )

    @asynccontextmanager
    async def _opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
        del spec, roots, mode
        sess = Session(
            model=TEXT_MODEL,
            stream_fn=ForkableBudgetStream(_respond),
            tools=_make_workspace_tools(ws),
            transcript=Transcript(tmp_path / "gw22_sess"),
            cwd=str(ws),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        sess.set_completion_verification("auto", strategy="deterministic")
        try:
            yield sess
        finally:
            await sess.dispose()

    await run_guest_worker(
        cfg,
        session_opener=_opener,
        capture_screen_fn=lambda: _make_photo_bytes(64, 48),
    )
    outcome = json.loads((out_dir / "outcome.json").read_text(encoding="utf-8"))
    assert outcome["contract_verifier_summary"] == "Clean verification summary."
    assert outcome["contract_verifier_defect_checks"] == []
    assert isinstance(outcome["contract_verifier_tool_trace"], list)
    assert outcome["visual_inspector_summary"] is None
    assert outcome["visual_inspector_defect_targets"] == []
    assert outcome["visual_inspector_tool_trace"] == []


# ===========================================================================
# Pillar 3 — Pruning Image Token Calibration, Eval 4K/6K Caps & Batch Scaling
# ===========================================================================


def test_pruning_dimension_aware_image_tokens_and_32k_rewrite_cap() -> None:
    assert STALE_FLUSH_ECONOMIC_MAX_REWRITE_TOKENS == 32_000

    for fmt, mime in (("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/webp")):
        raw = _make_photo_bytes(1280, 720, fmt=fmt)
        blk = ImageContent(data=base64.b64encode(raw).decode("ascii"), mime_type=mime)
        assert _block_image_token_estimate(blk, is_openai=True) == 1_104
        assert _block_image_token_estimate(blk, is_openai=False) == 1_229

    # Undecodable bytes fall back cleanly.
    dummy = ImageContent(data="aGVsbG8=", mime_type="image/jpeg")
    assert _block_image_token_estimate(dummy, is_openai=True) == OPENAI_IMAGE_TOKEN_ESTIMATE
    assert _block_image_token_estimate(dummy, is_openai=False) == IMAGE_TOKEN_ESTIMATE

    # Wave 1 MINOR-6 edge cases: JPEG 0xFF 0xFF fill bytes, SOS scan stop,
    # 76-char MIME-wrapped base64, and minimal 25-byte VP8L WebP headers.
    jpeg_fill = b"\xff\xd8\xff\xff\xc0\x00\x0b\x08\x02\xd0\x05\x00\x03\x01\x22\x00"
    assert _sniff_header_dimensions(jpeg_fill) == (1280, 720)
    jpeg_sos_only = (
        b"\xff\xd8\xff\xda\x00\x08\x01\x01\x00\x00\x3f\x00\xff\xc0\x00\x0b\x08\x01\x00\x02\x00"
    )
    assert _sniff_header_dimensions(jpeg_sos_only) is None
    # Minimal 25-byte VP8L header encoding 320x240 ((w-1)=319, (h-1)=239).
    vp8l_bits = (319 & 0x3FFF) | ((239 & 0x3FFF) << 14)
    vp8l_min = b"RIFF\x11\x00\x00\x00WEBPVP8L\x05\x00\x00\x00\x2f" + vp8l_bits.to_bytes(4, "little")
    assert len(vp8l_min) == 25
    assert _sniff_header_dimensions(vp8l_min) == (320, 240)
    # 76-char MIME-wrapped base64 PNG decodes accurately.
    png_raw = _make_photo_bytes(1280, 720, fmt="PNG")
    b64_raw = base64.b64encode(png_raw).decode("ascii")
    b64_wrapped = "\r\n".join(b64_raw[i : i + 76] for i in range(0, len(b64_raw), 76))
    blk_wrapped = ImageContent(data=b64_wrapped, mime_type="image/png")
    assert _block_image_token_estimate(blk_wrapped, is_openai=True) == 1_104

    # 50 stale 1280x720 OpenAI screenshots free 55,200 tokens (not 37,500!),
    # keeping surviving rewrite tokens < 32,000 so the profitable mid-run flush fires.
    shot_b64 = base64.b64encode(_make_photo_bytes(1280, 720, fmt="JPEG")).decode("ascii")
    msgs: list[Message] = [Message.user("Run GUI task")]
    for idx in range(56):
        msgs.append(
            Message(
                role="tool",
                tool_call_id=f"f-{idx}",
                tool_name="mcp__desktop_actions",
                content=[
                    TextContent(text="ok"),
                    ImageContent(
                        data=shot_b64,
                        mime_type="image/jpeg",
                        captured_frame=CapturedFrame(
                            producer_scope="mcp:desktop",
                            stream_id="screen",
                            revision_id=f"rev-{idx}",
                        ),
                    ),
                ],
            )
        )
    msgs.append(Message(role="assistant", content=[TextContent(text="continuing")]))

    reason, metrics = _stale_flush_diagnosis(
        msgs,
        context_window=1_050_000,
        keep_recent_frames=6,
        max_frames=120,
        max_request_images=200,
        model=OPENAI_LARGE_MODEL,
        cache_read_to_write_ratio=0.10,
        measured_conversation_tokens=72_000,
    )
    assert reason == "stale_frames_economic"
    assert metrics["freed_image_tokens"] == 50 * 1_104
    assert metrics["surviving_rewrite_tokens"] <= STALE_FLUSH_ECONOMIC_MAX_REWRITE_TOKENS

    # Gen 23 adaptive cap: 34,000 surviving with 55,200 freed (>= 50k) flushes on
    # high-discount large-window routes, while rewrites > 44,000 stay blocked!
    reason_mid, _ = _stale_flush_diagnosis(
        msgs,
        context_window=1_050_000,
        keep_recent_frames=6,
        max_frames=120,
        max_request_images=200,
        model=OPENAI_LARGE_MODEL,
        cache_read_to_write_ratio=0.10,
        measured_conversation_tokens=50 * 1_104 + 34_000,
    )
    assert reason_mid == "stale_frames_economic"

    # Rewrites > 72,000 stay blocked even on >=100k high-context routes.
    reason_late, _ = _stale_flush_diagnosis(
        msgs,
        context_window=1_050_000,
        keep_recent_frames=6,
        max_frames=120,
        max_request_images=200,
        model=OPENAI_LARGE_MODEL,
        cache_read_to_write_ratio=0.10,
        measured_conversation_tokens=50 * 1_104 + 76_000,
    )
    assert reason_late is None


@pytest.mark.asyncio
async def test_eval_output_caps_and_smart_single_vs_batch_image_scaling(tmp_path: Path) -> None:
    assert builtin.EVAL_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.EVAL_ERROR_OUTPUT_LIMIT_CHARS == 6 * 1024
    assert builtin.TOOL_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.READ_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.READ_RANGE_OUTPUT_LIMIT_CHARS == 16 * 1024
    assert eval_tool.EVAL_IMAGE_DEFAULT_EDGE == 896
    assert eval_tool.EVAL_IMAGE_BATCH_DEFAULT_EDGE == 896
    assert eval_tool.EVAL_IMAGE_TALL_DOC_EDGE == 1280
    assert eval_tool.EVAL_IMAGE_TALL_DOC_BATCH_EDGE == 896

    # 1. Ok eval output of 3 KiB stays inline (<= 8 KiB), 9 KiB spills at 8 KiB;
    #    error traceback of 5 KiB stays inline (<= 6 KiB)!
    ctx = ToolContext(cwd=str(tmp_path), session_id="gen22-eval-caps")
    try:
        ok_3k = await eval_tool.execute_eval(
            "tc-ok-3k", {"code": "print('A' * 3000)"}, None, None, ctx
        )
        assert ok_3k.is_error is False
        assert "spill://" not in ok_3k.text

        ok_9k = await eval_tool.execute_eval(
            "tc-ok-9k", {"code": "print('A' * 9200)"}, None, None, ctx
        )
        assert ok_9k.is_error is False
        assert "spill://" in ok_9k.text

        err_res = await eval_tool.execute_eval(
            "tc-err-5k",
            {"code": "raise RuntimeError('E' * 4800 + 'TAIL_MARKER')"},
            None,
            None,
            ctx,
        )
        assert err_res.is_error is True
        assert "spill://" not in err_res.text
        assert "TAIL_MARKER" in err_res.text
    finally:
        await eval_tool.close_session_kernel(ctx.session_id)

    # 2. Smart single vs batch show_image scaling + H2 default_max_edge preservation.
    slide_b64 = base64.b64encode(_make_photo_bytes(1920, 1080)).decode("ascii")
    tall_b64 = base64.b64encode(_make_photo_bytes(1034, 1462)).decode("ascii")

    # Single landscape -> 896px.
    single_blk, _ = eval_tool._process_eval_images(
        [{"data_b64": slide_b64, "caption": "single"}],
        context=None,
        tool_call_id="tc-s1",
    )
    with Image.open(io.BytesIO(base64.b64decode(single_blk[0].data))) as im:
        assert max(im.size) == 896

    # Single tall portrait doc -> 1280px.
    single_tall, _ = eval_tool._process_eval_images(
        [{"data_b64": tall_b64, "caption": "doc"}],
        context=None,
        tool_call_id="tc-s2",
    )
    with Image.open(io.BytesIO(base64.b64decode(single_tall[0].data))) as im:
        assert max(im.size) == 1280

    # Gen 30 P1.4: 2-image eval batch stays un-tiled (min_count == 3); 3 images
    # without max_edge auto-tile into ONE tight <=1280px sheet!
    batch_2, _ = eval_tool._process_eval_images(
        [
            {"data_b64": slide_b64, "caption": "slide"},
            {"data_b64": tall_b64, "caption": "doc"},
        ],
        context=None,
        tool_call_id="tc-b1-pair",
    )
    assert len(batch_2) == 2

    batch_blks, _ = eval_tool._process_eval_images(
        [
            {"data_b64": slide_b64, "caption": "slide"},
            {"data_b64": tall_b64, "caption": "doc"},
            {"data_b64": slide_b64, "caption": "slide2"},
        ],
        context=None,
        tool_call_id="tc-b1",
    )
    assert len(batch_blks) == 1
    with Image.open(io.BytesIO(base64.b64decode(batch_blks[0].data))) as im:
        assert max(im.size) <= eval_tool.EVAL_IMAGE_CONTACT_SHEET_MAX_EDGE

    zoom_blk, _ = eval_tool._process_eval_images(
        [{"data_b64": slide_b64, "caption": "explicit", "max_edge": 1280}],
        context=None,
        tool_call_id="tc-b1-zoom",
    )
    with Image.open(io.BytesIO(base64.b64decode(zoom_blk[0].data))) as im:
        assert max(im.size) == 1280

    # H2 tool-level default_max_edge=1280 overrides batch downscaling cleanly!
    h2_blks, _ = eval_tool._process_eval_images(
        [
            {"data_b64": slide_b64, "caption": "h2-1"},
            {"data_b64": slide_b64, "caption": "h2-2"},
        ],
        context=None,
        tool_call_id="tc-h2",
        default_max_edge=1280,
    )
    for blk in h2_blks:
        with Image.open(io.BytesIO(base64.b64decode(blk.data))) as im:
            assert max(im.size) == 1280
