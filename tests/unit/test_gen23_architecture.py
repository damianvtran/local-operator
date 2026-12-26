"""Gen 23 comprehensive regression & E2E verification suite.

Covers all 3 Pillars and PR #5622 long-horizon invariants:
- Pillar 1: visual-audit ambient screenshot/kickoff/CAD/thumbnail fixes, Anthropic
  wire-only ``strict: true`` enum strictifier + Bedrock parity + Turn-1 HTTP 400
  fallback, positive-only kickoff + runtime env probe, stagnation-gated 20-step
  GUI streak nudge, 10 KiB core ``eval`` cap, adaptive 44k stale-frame flush.
- Pillar 2: ``builtins.RO_SCRATCH_DIR`` + ``builtins.ro_render_pages``, read-only
  audit allowlist (``ps``/``pgrep``/``xprop`` + kernel-enforced headless CAD/3D),
  preserved ``show_image()`` on cell exceptions, ``FAIL:``/``PASS:`` priority
  truncation, cached target-interpreter capability probe, adaptive +2 setup-error
  recovery turns, host-synthesized ``verify_contract.py`` on FAIL, severity +
  ``spec_quote`` calibration, Scoped Monotonic Round-2 Recheck + inconclusive
  guard + ``NameError`` env-error detection, 1-shot H2 crop-save retry, and
  2-request post-repair H2 re-verify.
- Pillar 3: repair-subdir staging detection, Publish-Now directive at ``rem==2``,
  error-independent +2 save-commit / finalization grace, clearing H1 lockout on
  clean Step 2.25 recheck, wall-capped foreground ``bash`` timeout clamp &
  50%/80% wall-clock deliverable checkpoints (strictly no-op on uncapped #5622
  runs), and Step 2.45 Patterns 7-9 with zero-FP negative corpus.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from local_operator.compaction.pruning import (
    STALE_FLUSH_ECONOMIC_HIGH_FREED_MAX_BREAKEVEN_TURNS,
    STALE_FLUSH_ECONOMIC_HIGH_FREED_MAX_REWRITE_TOKENS,
    STALE_FLUSH_ECONOMIC_HIGH_FREED_TOKENS,
    STALE_FLUSH_ECONOMIC_MAX_REWRITE_TOKENS,
    _stale_flush_diagnosis,
)
from local_operator.evaluation.desktop_mcp import desktop_actions_schema
from local_operator.evaluation.guest_worker import (
    GuestWorkerConfig,
    build_kickoff_prompt,
)
from local_operator.harness.artifact_integrity import (
    check_uncommitted_scratchpad_deliverables,
    find_staged_scratchpad_pairs,
)
from local_operator.harness.completion_gate import (
    detect_skipped_verification_admissions,
)
from local_operator.harness.contract_verifier import (
    H1_MAX_REQUESTS,
    H1_RO_EVAL_OUTPUT_LIMIT_CHARS,
    H2_MAX_REQUESTS,
    H2_RECHECK_FOLLOWUP_MAX_REQUESTS,
    H2_RECHECK_MAX_REQUESTS,
    H2_WALL_TIMEOUT_S,
    ContractDefect,
    H1Verdict,
    _H1DefectPayload,
    _H1VerdictPayload,
    build_contract_repair_handoff,
    evaluate_contract_recheck_result,
    is_recheck_script_environment_error,
    run_contract_verification,
    validate_h1_submission,
)
from local_operator.harness.loop import (
    AUTONOMOUS_GUI_STREAK_NUDGE_STEPS,
    AgentLoop,
    LoopContext,
)
from local_operator.harness.request_admission import ScopedRequestBudget
from local_operator.harness.types import (
    AgentTool,
    CapturedFrame,
    ChatRequest,
    ImageContent,
    LoopConfig,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    StreamUsageEvent,
    TextContent,
    ToolContext,
    ToolResult,
    Usage,
)
from local_operator.harness.verifier_evidence import SUBMIT_VERDICT_TOOL_NAME
from local_operator.harness.verifier_preview import SUPPORTED_PREVIEW_EXTENSIONS
from local_operator.providers.bedrock.client import (
    _DROPPED_BETAS as BEDROCK_DROPPED_BETAS,
)
from local_operator.providers.bedrock.client import (
    transform_body as bedrock_transform_body,
)
from local_operator.providers.clients import (
    _ANTHROPIC_STRICT_TOOLS_REFUSED,
    ANTHROPIC_STRUCTURED_OUTPUTS_BETA,
    AnthropicClient,
    _strictify_anthropic_tool_schema,
    _supports_anthropic_strict_tools,
)
from local_operator.session.session import (
    CAD_3D_VISUAL_EXTENSIONS,
    STRICT_VISUAL_EXTENSIONS,
    Session,
    _needs_visual_audit,
    _strip_runtime_kickoff_preamble,
)
from local_operator.session.transcript import Transcript
from local_operator.tools import builtin, eval_worker
from local_operator.tools.eval import (
    ReadonlyScriptResult,
    _priority_truncate_readonly_output,
    build_readonly_eval_tool,
    close_readonly_kernel,
    probe_eval_runtime_capabilities,
)
from tests.unit.session.test_scoped_request_budgets import ForkableBudgetStream

TEXT_MODEL = ModelSpec(provider="anthropic", model_id="claude-sonnet-5-5", supports_images=False)
VISION_MODEL = ModelSpec(
    provider="anthropic",
    model_id="claude-sonnet-5-5",
    supports_images=True,
    supports_images_stated=True,
)
OPENAI_LARGE_MODEL = ModelSpec(
    provider="openrouter",
    model_id="openai/gpt-6.2-sol",
    context_window=1_050_000,
    supports_images=True,
    supports_images_stated=True,
)


def _png_bytes(
    width: int = 80, height: int = 60, color: tuple[int, int, int] = (40, 120, 200)
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _jpeg_bytes(
    width: int = 1280, height: int = 720, color: tuple[int, int, int] = (90, 140, 210)
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _text_turn(text: str, *, cost: float = 0.001) -> list[StreamEvent]:
    usage = Usage(
        input_tokens=100,
        output_tokens=20,
        usd_cost=cost,
        provider="anthropic",
        model_id="claude-sonnet-5-5",
    )
    return [
        StreamTextDelta(delta=text),
        StreamUsageEvent(usage=usage),
        StreamEndEvent(stop_reason="stop", usage=usage),
    ]


def _tool_turn(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    call_id: str,
    cost: float = 0.002,
) -> list[StreamEvent]:
    usage = Usage(
        input_tokens=120,
        output_tokens=40,
        usd_cost=cost,
        provider="anthropic",
        model_id="claude-sonnet-5-5",
    )
    return [
        StreamToolCallDelta(
            index=0,
            id=call_id,
            name=tool_name,
            argument_delta=json.dumps(arguments),
        ),
        StreamUsageEvent(usage=usage),
        StreamEndEvent(stop_reason="toolUse", usage=usage),
    ]


def _make_workspace_tools(ws: Path) -> list[AgentTool]:
    async def _read(call_id: str, args: dict[str, Any], *_rest: Any) -> ToolResult:
        p = ws / str(args["path"])
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            return ToolResult(
                tool_call_id=call_id,
                tool_name="read",
                content=[
                    TextContent(text=f"read image {p.name}"),
                    ImageContent(
                        data=base64.b64encode(p.read_bytes()).decode("ascii"),
                        mime_type="image/png",
                    ),
                ],
            )
        return ToolResult(
            tool_call_id=call_id,
            tool_name="read",
            content=[TextContent(text=p.read_text(encoding="utf-8"))],
        )

    async def _write(call_id: str, args: dict[str, Any], *_rest: Any) -> ToolResult:
        p = ws / str(args["path"])
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() == ".png":
            p.write_bytes(_png_bytes(160, 100, (10, 180, 90)))
        else:
            p.write_text(str(args.get("content", "")), encoding="utf-8")
        return ToolResult(
            tool_call_id=call_id,
            tool_name="write",
            content=[TextContent(text=f"wrote {args['path']}")],
        )

    async def _gui(call_id: str, args: dict[str, Any], *_rest: Any) -> ToolResult:
        del args
        shot_dir = ws / "server" / "screenshots"
        shot_dir.mkdir(parents=True, exist_ok=True)
        (shot_dir / "screenshot.png").write_bytes(_png_bytes(120, 80, (200, 100, 50)))
        return ToolResult(
            tool_call_id=call_id,
            tool_name="mcp__desktop_actions",
            content=[
                TextContent(text="gui ok"),
                ImageContent(
                    data=base64.b64encode(_png_bytes(120, 80, (200, 100, 50))).decode("ascii"),
                    mime_type="image/png",
                ),
            ],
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
            execute=_write,
        ),
        AgentTool(
            name="mcp__desktop_actions",
            label="Desktop actions",
            description="GUI actions",
            parameters={"type": "object", "properties": {"actions": {"type": "array"}}},
            execute=_gui,
        ),
    ]


# ---------------------------------------------------------------------------
# Pillar 1 — Visual audit triggers, Anthropic strict tools, kickoff, loop, cap
# ---------------------------------------------------------------------------


def test_pillar1_needs_visual_audit_ambient_kickoff_cad_and_thumbnails(tmp_path: Path) -> None:
    # 1. Preserve legacy Finisher/Critic invariant: STRICT_VISUAL_EXTENSIONS <= SUPPORTED.
    assert STRICT_VISUAL_EXTENSIONS <= SUPPORTED_PREVIEW_EXTENSIONS
    assert ".step" in CAD_3D_VISUAL_EXTENSIONS
    assert ".step" not in STRICT_VISUAL_EXTENSIONS

    shot = tmp_path / "server" / "screenshots" / "screenshot.png"
    shot.parent.mkdir(parents=True)
    shot.write_bytes(_png_bytes())
    doc = tmp_path / "summary.docx"
    doc.write_bytes(b"PK\x03\x04fake-docx")
    cad = tmp_path / "bracket.step"
    cad.write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")
    thumb = tmp_path / "unpacked" / "Thumbnails" / "thumbnail.png"
    thumb.parent.mkdir(parents=True)
    thumb.write_bytes(_png_bytes())
    docprops_thumb = tmp_path / "unpacked" / "docProps" / "thumbnail.jpeg"
    docprops_thumb.parent.mkdir(parents=True)
    docprops_thumb.write_bytes(_jpeg_bytes(100, 80))

    # 2. Passive ambient screenshot excluded when explicit_mutated_files=set().
    assert (
        _needs_visual_audit(
            ("server/screenshots/screenshot.png",),
            request_text="Export JSON report to out.json",
            cwd=tmp_path,
            explicit_mutated_files=set(),
        )
        is False
    )
    # Explicitly requested screenshot.png IS included.
    assert (
        _needs_visual_audit(
            ("server/screenshots/screenshot.png",),
            request_text="Save the captured view as screenshot.png",
            cwd=tmp_path,
            explicit_mutated_files=set(),
        )
        is True
    )

    # 3. Kickoff preamble stripping prevents visual-cue pollution on non-visual .docx.
    cfg = GuestWorkerConfig(
        instruction="Update the total revenue number in summary.docx to 42.",
        provider="anthropic",
        model="claude-sonnet-5-5",
        output_dir=str(tmp_path / "out"),
        config_dir=str(tmp_path / "cfg"),
        cwd=str(tmp_path),
        current_date="2026-06-15",
    )
    kickoff = build_kickoff_prompt(cfg)
    stripped = _strip_runtime_kickoff_preamble(kickoff)
    assert stripped.startswith("Current date: 2026-06-15\n\nUpdate the total revenue")
    assert "Direct desktop access with native tools" not in stripped
    # Normal user prompts containing "Task:" are untouched.
    normal_prompt = "Hello!\n\nTask:\nKeep verbatim."
    assert _strip_runtime_kickoff_preamble(normal_prompt) == normal_prompt

    assert (
        _needs_visual_audit(
            ("summary.docx",),
            request_text=kickoff,
            cwd=tmp_path,
            explicit_mutated_files={"summary.docx"},
        )
        is False
    )
    # Real visual cue inside the actual task body STILL triggers visual audit.
    cfg_visual = cfg.model_copy(
        update={"instruction": "Fix the overlapping chart layout in summary.docx."}
    )
    assert (
        _needs_visual_audit(
            ("summary.docx",),
            request_text=build_kickoff_prompt(cfg_visual),
            cwd=tmp_path,
            explicit_mutated_files={"summary.docx"},
        )
        is True
    )

    # 4. 3D/CAD extensions trigger ONLY when include_cad_3d=True.
    assert (
        _needs_visual_audit(
            ("bracket.step",),
            request_text="Export bracket.step",
            cwd=tmp_path,
            explicit_mutated_files={"bracket.step"},
            include_cad_3d=False,
        )
        is False
    )
    assert (
        _needs_visual_audit(
            ("bracket.step",),
            request_text="Export bracket.step",
            cwd=tmp_path,
            explicit_mutated_files={"bracket.step"},
            include_cad_3d=True,
        )
        is True
    )

    # 5. Embedded archive preview thumbnails excluded unless explicitly named.
    assert (
        _needs_visual_audit(
            ("unpacked/Thumbnails/thumbnail.png", "unpacked/docProps/thumbnail.jpeg"),
            request_text="Edit slides in deck.pptx",
            cwd=tmp_path,
            explicit_mutated_files={"unpacked/Thumbnails/thumbnail.png"},
        )
        is False
    )


@pytest.mark.parametrize("model_id", ["claude-opus-5-6", "claude-opus-5-5"])
def test_anthropic_setting_tool_stays_non_strict_for_untyped_value(model_id: str) -> None:
    tool = builtin.build_setting_tool()
    request = ChatRequest(
        model=ModelSpec(provider="anthropic", model_id=model_id),
        system_blocks=["sys"],
        messages=[Message.user("Read the language setting")],
        tools=[tool],
    )
    body = AnthropicClient(base_url="https://api.anthropic.com")._build_body(request)
    (wire_tool,) = body["tools"]
    assert wire_tool["name"] == "setting"
    assert "strict" not in wire_tool
    assert wire_tool["input_schema"] == tool.parameters
    assert "value" not in wire_tool["input_schema"]["required"]


@pytest.mark.asyncio
async def test_pillar1_anthropic_strict_tools_schema_headers_bedrock_and_400_fallback() -> None:
    _ANTHROPIC_STRICT_TOOLS_REFUSED.clear()

    # 1. Model capability gate: direct Anthropic 4.5+ yes; OpenRouter/4.0/Bedrock no.
    m_sonnet55 = ModelSpec(provider="openrouter", model_id="anthropic/claude-sonnet-5.5")
    m_sonnet45 = ModelSpec(provider="anthropic", model_id="claude-sonnet-4-5-20250929")
    m_sonnet40 = ModelSpec(provider="anthropic", model_id="claude-sonnet-4-20250514")
    m_bedrock55 = ModelSpec(provider="bedrock", model_id="us.anthropic.claude-sonnet-5-5-v1:0")
    assert _supports_anthropic_strict_tools(m_sonnet55, "https://openrouter.ai/api") is False
    assert _supports_anthropic_strict_tools(m_sonnet45, "https://api.anthropic.com") is True
    assert _supports_anthropic_strict_tools(m_sonnet45, "http://127.0.0.1:8080") is False
    assert _supports_anthropic_strict_tools(m_sonnet40, "https://api.anthropic.com") is False
    assert _supports_anthropic_strict_tools(m_bedrock55, "bedrock-runtime:us-east-1") is False
    assert ANTHROPIC_STRUCTURED_OUTPUTS_BETA in BEDROCK_DROPPED_BETAS
    b_out = bedrock_transform_body(
        {"messages": [], "max_tokens": 100},
        {"anthropic-beta": f"effort-2025-11-24,{ANTHROPIC_STRUCTURED_OUTPUTS_BETA}"},
    )
    assert b_out.get("anthropic_beta") == ["effort-2025-11-24"]

    # 2. High-optional polymorphic schemas (like real desktop_actions_schema() with
    # 14 optional properties) must bail out of strict: true to avoid Anthropic's
    # O(2^k) CFG compile blowup ("Schema is too complex."), never mutating the original.
    orig_schema = desktop_actions_schema()
    orig_snapshot = json.dumps(orig_schema, sort_keys=True)
    assert _strictify_anthropic_tool_schema(orig_schema) is None
    assert json.dumps(orig_schema, sort_keys=True) == orig_snapshot

    # Compact enum-bearing schema (<=6 optional properties per object) strictifies
    # purely wire-only without mutating the original schema, folding stripped bounds.
    compact_enum_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "actions": {
                "type": "array",
                "minItems": 1,
                "maxItems": 16,
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {"type": "string", "enum": ["click", "type", "wait"]},
                        "x": {"type": "integer", "minimum": 0, "maximum": 1920},
                        "y": {"type": "integer", "minimum": 0, "maximum": 1080},
                        "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "seconds": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 30,
                            "description": "Wait time.",
                        },
                    },
                    "required": ["type"],
                },
            }
        },
        "required": ["actions"],
    }
    compact_snapshot = json.dumps(compact_enum_schema, sort_keys=True)
    converted = _strictify_anthropic_tool_schema(compact_enum_schema)
    assert converted is not None
    strict_schema, prop_count = converted
    assert prop_count == 6
    assert strict_schema["additionalProperties"] is False
    items = strict_schema["properties"]["actions"]["items"]
    assert items["additionalProperties"] is False
    assert items["properties"]["note"] == {"anyOf": [{"type": "string"}, {"type": "null"}]}
    assert "minimum" not in items["properties"]["seconds"]
    assert "maximum" not in items["properties"]["seconds"]
    assert "range: 0..30" in items["properties"]["seconds"]["description"]
    assert "minItems" not in strict_schema["properties"]["actions"]
    assert "maxItems" not in strict_schema["properties"]["actions"]
    assert json.dumps(compact_enum_schema, sort_keys=True) == compact_snapshot

    # 3. Bailout on free-form objects, $ref, patternProperties, non-string enum.
    assert _strictify_anthropic_tool_schema({"type": "object", "properties": {}}) is None
    assert (
        _strictify_anthropic_tool_schema(
            {"type": "object", "properties": {"a": {"$ref": "#/$defs/X"}}}
        )
        is None
    )
    assert (
        _strictify_anthropic_tool_schema(
            {
                "type": "object",
                "properties": {"m": {"type": "object", "additionalProperties": True}},
            }
        )
        is None
    )
    assert (
        _strictify_anthropic_tool_schema(
            {"type": "object", "properties": {"code": {"type": "integer", "enum": [1, 2]}}}
        )
        is None
    )

    # 4. Selective targeting & determinism in _build_body: compact enum tool strict,
    # polymorphic >6-optional tool & plain tool unstrict, and total optional cap <=12.
    enum_tool = AgentTool(
        name="mcp__compact_actions",
        label="Compact",
        description="Compact enum actions",
        parameters=compact_enum_schema,
        execute=lambda *_a, **_kw: asyncio.sleep(0),  # type: ignore[arg-type]
    )
    polymorphic_tool = AgentTool(
        name="mcp__desktop_actions",
        label="Desktop",
        description="Desktop GUI actions",
        parameters=orig_schema,
        execute=lambda *_a, **_kw: asyncio.sleep(0),  # type: ignore[arg-type]
    )
    plain_tool = AgentTool(
        name="read",
        label="Read",
        description="Read file",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
        execute=lambda *_a, **_kw: asyncio.sleep(0),  # type: ignore[arg-type]
    )
    req = ChatRequest(
        model=m_sonnet45,
        system_blocks=["sys"],
        messages=[Message.user("click")],
        tools=[enum_tool, polymorphic_tool, plain_tool],
    )
    # Direct first-party Anthropic API applies wire-only strict: true cleanly.
    client_det = AnthropicClient(base_url="https://api.anthropic.com")
    body1 = client_det._build_body(req)
    body2 = client_det._build_body(req)
    assert json.dumps(body1["tools"], sort_keys=True) == json.dumps(body2["tools"], sort_keys=True)
    by_name = {t["name"]: t for t in body1["tools"]}
    assert by_name["mcp__compact_actions"]["strict"] is True
    assert "strict" not in by_name["mcp__desktop_actions"]
    assert "strict" not in by_name["read"]

    # OpenRouter/aggregator routes NEVER emit strict: true (keeps AWS Bedrock sticky).
    client_or = AnthropicClient(base_url="https://openrouter.ai/api")
    body_or = client_or._build_body(req)
    assert all("strict" not in t for t in body_or["tools"])

    # Total optional-property cap (<=12) across multiple compact enum tools prevents
    # exceeding Anthropic's 24-optional-parameter combined grammar limit.
    five_opt_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "mode": {"type": "string", "enum": ["a", "b"]},
            "o1": {"type": "string"},
            "o2": {"type": "string"},
            "o3": {"type": "string"},
            "o4": {"type": "string"},
            "o5": {"type": "string"},
        },
        "required": ["mode"],
    }
    multi_tools = [
        AgentTool(
            name=f"enum_tool_{i}",
            label=f"T{i}",
            description=f"Tool {i}",
            parameters=five_opt_schema,
            execute=lambda *_a, **_kw: asyncio.sleep(0),  # type: ignore[arg-type]
        )
        for i in range(4)
    ]
    body_multi = client_det._build_body(
        ChatRequest(
            model=m_sonnet45,
            system_blocks=["sys"],
            messages=[Message.user("hi")],
            tools=multi_tools,
        )
    )
    strict_names = [t["name"] for t in body_multi["tools"] if t.get("strict") is True]
    assert strict_names == ["enum_tool_0", "enum_tool_1"]

    # Enum-free request emits no strict tools and no structured-outputs beta header.
    req_plain = ChatRequest(
        model=m_sonnet45,
        system_blocks=["sys"],
        messages=[Message.user("read")],
        tools=[plain_tool],
    )
    body_plain = client_det._build_body(req_plain)
    assert all("strict" not in t for t in body_plain["tools"])

    # 5. Fail-open Turn-1 HTTP 400 shed + process latch + cache_control preservation.
    seen_requests: list[tuple[dict[str, str], dict[str, Any]]] = []

    def _mock_transport(http_req: httpx.Request) -> httpx.Response:
        parsed_body = json.loads(http_req.content.decode("utf-8"))
        hdrs = {k.lower(): v for k, v in http_req.headers.items()}
        seen_requests.append((hdrs, parsed_body))
        if len(seen_requests) == 1:
            return httpx.Response(
                400,
                json={
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": "tools.0.strict: Extra inputs are not permitted",
                    },
                },
            )
        sse = (
            'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1",'
            '"model":"claude-sonnet-5.5","usage":{"input_tokens":10,"output_tokens":1}}}\n\n'
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
            '"content_block":{"type":"text","text":""}}\n\n'
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
            '"delta":{"type":"text_delta","text":"ok"}}\n\n'
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
            'event: message_delta\ndata: {"type":"message_delta",'
            '"delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n\n'
            'event: message_stop\ndata: {"type":"message_stop"}\n\n'
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse.encode("utf-8"),
        )

    base_url = "https://api.anthropic.com"
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_mock_transport))
    try:
        client = AnthropicClient(base_url=base_url, http_client=http_client)
        events = [ev async for ev in client.stream(req, api_key="sk-test")]
        assert any(isinstance(ev, StreamEndEvent) for ev in events)
        assert len(seen_requests) == 2
        # Attempt 1 sent strict + structured-outputs beta; Attempt 2 shed both cleanly!
        assert ANTHROPIC_STRUCTURED_OUTPUTS_BETA in seen_requests[0][0].get("anthropic-beta", "")
        assert seen_requests[0][1]["tools"][0].get("strict") is True
        assert ANTHROPIC_STRUCTURED_OUTPUTS_BETA not in seen_requests[1][0].get(
            "anthropic-beta", ""
        )
        assert all("strict" not in t for t in seen_requests[1][1]["tools"])
        assert (base_url, m_sonnet45.model_id) in _ANTHROPIC_STRICT_TOOLS_REFUSED
        # Subsequent turn stays latched off (1 request, never retries 400 again).
        events2 = [ev async for ev in client.stream(req, api_key="sk-test")]
        assert any(isinstance(ev, StreamEndEvent) for ev in events2)
        assert len(seen_requests) == 3
        assert all("strict" not in t for t in seen_requests[2][1]["tools"])
    finally:
        await http_client.aclose()
        _ANTHROPIC_STRICT_TOOLS_REFUSED.discard((base_url, m_sonnet45.model_id))


@pytest.mark.asyncio
async def test_pillar1_kickoff_positive_only_and_gui_streak_stagnation_gate(
    tmp_path: Path,
) -> None:
    assert AUTONOMOUS_GUI_STREAK_NUDGE_STEPS == 35
    cfg = GuestWorkerConfig(
        instruction="Complete the task cleanly.",
        provider="openrouter",
        model="openai/gpt-6.2-sol",
        output_dir=str(tmp_path / "out"),
        config_dir=str(tmp_path / "cfg"),
        cwd=str(tmp_path),
    )
    kickoff = build_kickoff_prompt(cfg)
    assert len(kickoff) < 3300
    for pink_elephant in ("_placeholder", "ctrl+a"):
        assert pink_elephant not in kickoff
    assert "parallel read-only calls" in kickoff
    assert "Runtime env:" not in kickoff

    # 20 healthy GUI steps with visually distinct screens -> ZERO streak nudge!
    async def _changing_gui(call_id: str, args: dict[str, Any], *_rest: Any) -> ToolResult:
        n = int(args["n"])
        rgb = ((n * 47) % 250, (n * 97) % 250, (n * 151) % 250)
        return ToolResult(
            tool_call_id=call_id,
            tool_name="mcp__desktop_actions",
            content=[
                TextContent(text=f"step {n}"),
                ImageContent(
                    data=base64.b64encode(_png_bytes(100, 80, rgb)).decode("ascii"),
                    mime_type="image/png",
                ),
            ],
        )

    async def _noop_eval(call_id: str, _args: dict[str, Any], *_rest: Any) -> ToolResult:
        return ToolResult(tool_call_id=call_id, tool_name="eval", content=[TextContent(text="ok")])

    tools_changing = [
        AgentTool(
            name="mcp__desktop_actions",
            label="GUI",
            description="GUI",
            parameters={"type": "object", "properties": {"n": {"type": "integer"}}},
            execute=_changing_gui,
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

    def _stream_21(_req: ChatRequest) -> list[StreamEvent]:
        nonlocal step
        step += 1
        if step <= 21:
            return _tool_turn("mcp__desktop_actions", {"n": step}, call_id=f"c-{step}")
        return _text_turn("Done.")

    ctx = LoopContext(messages=[], tools=tools_changing)
    async for _ev in AgentLoop().run(
        [Message.user("Run GUI")],
        ctx,
        LoopConfig(
            model=TEXT_MODEL,
            stream_fn=ForkableBudgetStream(_stream_21),
            convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
            autonomous_checkpoints=True,
        ),
    ):
        pass
    streak_msgs = [
        m
        for m in ctx.messages
        if isinstance(m, Message) and m.role == "user" and "consecutive GUI steps" in (m.text or "")
    ]
    assert streak_msgs == []


def test_pillar1_eval_10kib_cap_and_adaptive_44k_stale_flush() -> None:
    assert builtin.EVAL_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.EXEC_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.READ_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.READ_RANGE_OUTPUT_LIMIT_CHARS == 16 * 1024
    assert STALE_FLUSH_ECONOMIC_MAX_REWRITE_TOKENS == 32_000
    assert STALE_FLUSH_ECONOMIC_HIGH_FREED_TOKENS == 50_000
    assert STALE_FLUSH_ECONOMIC_HIGH_FREED_MAX_REWRITE_TOKENS == 44_000
    assert STALE_FLUSH_ECONOMIC_HIGH_FREED_MAX_BREAKEVEN_TURNS == 12.0

    # 80 stale 1280x720 JPEG frames free 80 * 1,104 = 88,320 tokens (>= 50k).
    shot_b64 = base64.b64encode(_jpeg_bytes(1280, 720)).decode("ascii")
    msgs: list[Message] = [Message.user("Visual GUI workflow")]
    for idx in range(86):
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
    msgs.append(Message(role="assistant", content=[TextContent(text="next")]))

    freed = 80 * 1_104  # 88,320
    # At ratio=0.04 (25x write/read), surviving=40k -> breakeven = (40k*25)/88.32k = 11.32 <= 12.0!
    reason_ok, metrics_ok = _stale_flush_diagnosis(
        msgs,
        context_window=1_050_000,
        keep_recent_frames=6,
        max_frames=120,
        max_request_images=200,
        model=OPENAI_LARGE_MODEL,
        cache_read_to_write_ratio=0.04,
        measured_conversation_tokens=freed + 40_000,
    )
    assert reason_ok == "stale_frames_economic"
    assert metrics_ok["freed_image_tokens"] == freed

    # Surviving 76k > 72k Gen 25 high-context ceiling -> blocked.
    reason_over_cap, _ = _stale_flush_diagnosis(
        msgs,
        context_window=1_050_000,
        keep_recent_frames=6,
        max_frames=120,
        max_request_images=200,
        model=OPENAI_LARGE_MODEL,
        cache_read_to_write_ratio=0.04,
        measured_conversation_tokens=freed + 76_000,
    )
    assert reason_over_cap is None

    # 46 stale frames -> freed=50,784 >= 50k, surviving=44k -> breakeven=21.66 > 12.0 -> blocked!
    msgs_50k = [msgs[0], *msgs[1:53], msgs[-1]]  # 52 tool msgs -> 46 stale
    reason_high_be, _ = _stale_flush_diagnosis(
        msgs_50k,
        context_window=1_050_000,
        keep_recent_frames=6,
        max_frames=120,
        max_request_images=200,
        model=OPENAI_LARGE_MODEL,
        cache_read_to_write_ratio=0.04,
        measured_conversation_tokens=46 * 1_104 + 44_000,
    )
    assert reason_high_be is None


# ---------------------------------------------------------------------------
# Pillar 2 — builtins, ro_render_pages, allowlist, priority truncation, H1/H2
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pillar2_eval_worker_builtins_ro_render_pages_and_audit_allowlist(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws_ro"
    ws.mkdir()
    ro = tmp_path / "ro_scratch"
    ro.mkdir()
    sample_png = ws / "chart.png"
    sample_png.write_bytes(_png_bytes(140, 90))

    # 1. Real ro-eval: RO_SCRATCH_DIR & ro_render_pages visible in exec() & runpy.run_path()!
    ro_tool = build_readonly_eval_tool(ro, output_limit_chars=H1_RO_EVAL_OUTPUT_LIMIT_CHARS)
    ctx = ToolContext(cwd=str(ws), session_id="gen23-ro-builtins")
    try:
        res = await ro_tool.execute(
            "tc-builtins",
            {
                "code": (
                    "import runpy\n"
                    "script = RO_SCRATCH_DIR / 'sub.py'\n"
                    "script.write_text("
                    '\'pages = ro_render_pages("chart.png")\\n'
                    "assert len(pages) == 1 and RO_SCRATCH_DIR.is_dir()\\n"
                    "print(\"SUB_OK\", pages[0].name)\\n', encoding='utf-8')\n"
                    "exec('assert callable(ro_render_pages) and RO_SCRATCH_DIR.is_dir()', "
                    "{'__name__': '__main__'})\n"
                    "runpy.run_path(str(script), run_name='__main__')\n"
                )
            },
            None,
            None,
            ctx,
        )
        assert res.is_error is False, res.text
        assert "SUB_OK chart.png" in res.text
    finally:
        await close_readonly_kernel(ro)

    # 2. Direct unit check of _make_ro_render_pages: PDF numeric sorting + non-silent failure.
    render_fn = eval_worker._make_ro_render_pages(ro)
    assert render_fn(sample_png) == [sample_png.resolve()]
    with pytest.raises(FileNotFoundError):
        render_fn(ws / "missing.pdf")
    bad_ext = ws / "notes.xyz"
    bad_ext.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported extension"):
        render_fn(bad_ext)

    # 3. Audit allowlist: ps/pgrep/xprop allowed; sh/dash/xdotool blocked;
    #    blender -b & freecadcmd allowed ONLY when kernel_enforced=True!
    clean_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    hook_no_kernel = eval_worker._make_readonly_audit_hook(ro, kernel_enforced=False)
    hook_kernel = eval_worker._make_readonly_audit_hook(ro, kernel_enforced=True)

    for allowed_cmd in (["ps", "-ef"], ["pgrep", "python"], ["xprop", "-root"]):
        hook_no_kernel("subprocess.Popen", (allowed_cmd[0], allowed_cmd, str(ws), clean_env))
        hook_kernel("subprocess.Popen", (allowed_cmd[0], allowed_cmd, str(ws), clean_env))

    for forbidden_cmd in (["sh", "-c", "echo hi"], ["dash", "-c", "id"], ["xdotool", "click", "1"]):
        with pytest.raises(PermissionError):
            hook_no_kernel(
                "subprocess.Popen", (forbidden_cmd[0], forbidden_cmd, str(ws), clean_env)
            )
        with pytest.raises(PermissionError):
            hook_kernel("subprocess.Popen", (forbidden_cmd[0], forbidden_cmd, str(ws), clean_env))

    # Kernel-enforced 3D/CAD renderers: denied without kernel sandbox or without headless flag.
    with pytest.raises(PermissionError, match="kernel sandbox"):
        hook_no_kernel(
            "subprocess.Popen", ("blender", ["blender", "-b", "scene.blend"], str(ws), clean_env)
        )
    with pytest.raises(PermissionError, match="-b or --background"):
        hook_kernel("subprocess.Popen", ("blender", ["blender", "scene.blend"], str(ws), clean_env))
    hook_kernel(
        "subprocess.Popen", ("blender", ["blender", "-b", "scene.blend"], str(ws), clean_env)
    )
    with pytest.raises(PermissionError, match="-c or --console"):
        hook_kernel("subprocess.Popen", ("freecad", ["freecad", "part.step"], str(ws), clean_env))
    hook_kernel("subprocess.Popen", ("freecad", ["freecad", "-c", "part.step"], str(ws), clean_env))
    hook_kernel("subprocess.Popen", ("freecadcmd", ["freecadcmd", "script.py"], str(ws), clean_env))


@pytest.mark.asyncio
async def test_pillar2_priority_truncation_cell_raised_loop_and_capability_probe(
    tmp_path: Path,
) -> None:
    # 1. Priority truncation preserves 100% of FAIL: lines inside 30 KiB verbose output.
    noise = "\n".join(f"debug line {i:04d}: " + ("x" * 90) for i in range(320))
    body = (
        "result: None\n"
        f"{noise}\n"
        "PASS: header_ok | matched\n"
        'FAIL: slide_7_total | SPEC="total=42" | EXPECTED=42 | ACTUAL=99\n'
        'FAIL: sheet_2_formula | SPEC="SUM" | EXPECTED=SUM | ACTUAL=#REF!\n'
    )
    assert len(body) > 25_000
    truncated = _priority_truncate_readonly_output(body, H1_RO_EVAL_OUTPUT_LIMIT_CHARS)
    assert truncated is not None
    assert len(truncated) <= H1_RO_EVAL_OUTPUT_LIMIT_CHARS
    assert "FAIL: slide_7_total" in truncated
    assert "FAIL: sheet_2_formula" in truncated
    assert "PASS: header_ok" in truncated
    assert _priority_truncate_readonly_output("just noise\n" * 500, 1024) is None

    # 2. Target-interpreter capability probe is fast (<20ms cached) and well-formatted.
    caps1 = probe_eval_runtime_capabilities(str(tmp_path))
    t0 = time.perf_counter()
    caps2 = probe_eval_runtime_capabilities(str(tmp_path))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert caps1 == caps2
    assert elapsed_ms < 20.0
    assert "PIL" in caps1.python_installed
    manifest = caps1.format_verifier_manifest()
    assert "ro_render_pages(path, dpi=150)" in manifest
    assert "Runtime env: py=" in caps1.format_kickoff_summary()

    # 3. Loop still counts repeated cell_raised (is_error=False with images) as repeated errors.
    img_b64 = base64.b64encode(_png_bytes(80, 60)).decode("ascii")

    async def _raising_img_eval(call_id: str, _args: dict[str, Any], *_rest: Any) -> ToolResult:
        return ToolResult(
            tool_call_id=call_id,
            tool_name="eval",
            content=[
                TextContent(
                    text=(
                        "[Cell raised an error after queuing 1 show_image() preview]\n"
                        "ZeroDivisionError"
                    )
                ),
                ImageContent(data=img_b64, mime_type="image/png"),
            ],
            details={"cell_raised": True, "image_count": 1},
            is_error=False,
        )

    loop_step = 0

    def _repeat_err_stream(_req: ChatRequest) -> list[StreamEvent]:
        nonlocal loop_step
        loop_step += 1
        return _tool_turn("eval", {"code": "show_image('a.png'); 1/0"}, call_id=f"e-{loop_step}")

    loop_ctx = LoopContext(
        messages=[],
        tools=[
            AgentTool(
                name="eval",
                label="Eval",
                description="Eval",
                parameters={"type": "object", "properties": {"code": {"type": "string"}}},
                execute=_raising_img_eval,
            )
        ],
    )
    end_err: str | None = None
    async for ev in AgentLoop().run(
        [Message.user("inspect")],
        loop_ctx,
        LoopConfig(
            model=VISION_MODEL,
            stream_fn=ForkableBudgetStream(_repeat_err_stream),
            convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
        ),
    ):
        if getattr(ev, "type", None) == "agent_end":
            end_err = getattr(ev, "error", None)
    assert end_err is not None and "No progress:" in end_err


@pytest.mark.asyncio
async def test_pillar2_h1_adaptive_recovery_host_synthesized_script_and_severity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_h1"))
    ws = tmp_path / "ws_h1"
    ws.mkdir()
    (ws / "out.txt").write_text("value=10\n", encoding="utf-8")

    # 1. Severity + spec_quote grounding unit checks: subjective style notes with
    #    hallucinated spec_quote downgrade to ambiguous_boundary while grounded
    #    objective numeric/factual contradictions remain hard_violation (Gen 24).
    bad_quote_payload = _H1VerdictPayload(
        verdict="FAIL",
        summary="Spec quote hallucinated.",
        passing_checks=[],
        defects=[
            _H1DefectPayload(
                check_name="typography_style",
                spec_quote="must use crimson magenta typography throughout",
                expected="crimson magenta prose style",
                actual="navy prose style",
                observed_evidence="FAIL: typography_style | navy prose style",
                severity="hard_violation",
            )
        ],
    )
    v, o, defs, _ = validate_h1_submission(
        bad_quote_payload,
        inspection_calls=1,
        captured_outputs=["FAIL: typography_style | navy prose style"],
        script_fail_lines=("FAIL: typography_style | navy prose style",),
        spec_corpus=("Set value=42 in out.txt.",),
    )
    assert v == "FAIL" and len(defs) == 1
    assert defs[0].severity == "ambiguous_boundary"

    # Handoff separates hard_violation from ambiguous_boundary advisory notes.
    handoff = build_contract_repair_handoff(
        H1Verdict(
            ran=True,
            verdict="FAIL",
            outcome="fail",
            defects=(
                ContractDefect(
                    check_name="hard_check",
                    expected="42",
                    actual="10",
                    observed_evidence="value=10",
                    severity="hard_violation",
                ),
                ContractDefect(
                    check_name="borderline_check",
                    expected="0.5s",
                    actual="0.7s",
                    observed_evidence="lead=0.7s",
                    severity="ambiguous_boundary",
                ),
            ),
        ),
        None,
    )
    assert "FAILING CONTRACT ASSERTIONS (H1):" in handoff
    assert "hard_check" in handoff
    assert "AMBIGUOUS BOUNDARY NOTES" in handoff
    assert "borderline_check" in handoff

    # 2. E2E H1: Turn 1 pure setup error -> grants +1 adaptive recovery turn;
    #    Turn 2 direct Python (no verify_contract.py written!) -> prints PASS & FAIL;
    #    Turn 3 submit_verdict(FAIL) -> host auto-synthesizes verify_contract.py!
    h1_turn = 0

    def _h1_recovery_stream(req: ChatRequest) -> list[StreamEvent]:
        nonlocal h1_turn
        h1_turn += 1
        if h1_turn == 1:
            return _tool_turn(
                "eval",
                {"code": "import nonexistent_module_gen23_setup_err"},
                call_id="h1-err-1",
            )
        if h1_turn == 2:
            return _tool_turn(
                "eval",
                {
                    "code": (
                        "from pathlib import Path\n"
                        "txt = Path('out.txt').read_text(encoding='utf-8').strip()\n"
                        "print('PASS: file_exists | out.txt')\n"
                        "if txt == 'value=42':\n"
                        "    print('PASS: check_val | value=42')\n"
                        "else:\n"
                        '    print(f\'FAIL: check_val | SPEC="value=42" | '
                        "EXPECTED=value=42 | ACTUAL={txt}')\n"
                    )
                },
                call_id="h1-ok-2",
            )
        return _tool_turn(
            SUBMIT_VERDICT_TOOL_NAME,
            {
                "verdict": "FAIL",
                "summary": "out.txt has value=10 instead of value=42",
                "passing_checks": ["file_exists"],
                "defects": [
                    {
                        "check_name": "check_val",
                        "spec_quote": "Write value=42 to out.txt",
                        "expected": "value=42",
                        "actual": "value=10",
                        "observed_evidence": (
                            'FAIL: check_val | SPEC="value=42" | '
                            "EXPECTED=value=42 | ACTUAL=value=10"
                        ),
                        "severity": "hard_violation",
                    }
                ],
            },
            call_id="h1-verdict",
        )

    sess = Session(
        model=TEXT_MODEL,
        stream_fn=ForkableBudgetStream(_h1_recovery_stream),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "sess_h1_rec"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        outcome = await run_contract_verification(
            parent_session=sess,
            request_text="Write value=42 to out.txt.",
            mutated_entries=["out.txt (new, 9B)"],
            needs_visual_audit=False,
        )
        assert outcome.merged_verdict == "FAIL"
        assert outcome.h1.verdict == "FAIL"
        assert outcome.h1.script_written is True
        assert outcome.script_path is not None and outcome.script_path.is_file()
        assert "Auto-persisted from H1" in outcome.script_path.read_text(encoding="utf-8")
        assert "file exists" in outcome.h1.initial_pass_checks
        assert "check val" in outcome.h1.reported_defect_checks
        # Clean up contract_dir after asserting.
        from local_operator.harness.contract_verifier import cleanup_contract_dir

        cleanup_contract_dir(outcome.contract_dir)
    finally:
        await sess.dispose()

    # 3. Ambiguous-only H1 FAIL downgrades merged verdict to PASS (pass_ambiguous_only).
    amb_turn = 0

    def _amb_stream(_req: ChatRequest) -> list[StreamEvent]:
        nonlocal amb_turn
        amb_turn += 1
        if amb_turn == 1:
            return _tool_turn(
                "eval",
                {"code": "print('FAIL: lead_in | EXPECTED=0.5s | ACTUAL=0.7s')"},
                call_id="amb-1",
            )
        return _tool_turn(
            SUBMIT_VERDICT_TOOL_NAME,
            {
                "verdict": "FAIL",
                "summary": "Ambiguous boundary only.",
                "passing_checks": [],
                "defects": [
                    {
                        "check_name": "lead_in",
                        "expected": "0.5s",
                        "actual": "0.7s",
                        "observed_evidence": "FAIL: lead_in | EXPECTED=0.5s | ACTUAL=0.7s",
                        "severity": "ambiguous_boundary",
                    }
                ],
            },
            call_id="amb-2",
        )

    sess_amb = Session(
        model=TEXT_MODEL,
        stream_fn=ForkableBudgetStream(_amb_stream),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "sess_h1_amb"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        amb_out = await run_contract_verification(
            parent_session=sess_amb,
            request_text="Trim video lead-in.",
            mutated_entries=["out.txt (new, 9B)"],
            needs_visual_audit=False,
        )
        assert amb_out.merged_verdict == "PASS"
        assert amb_out.h1.verdict == "PASS"
        assert amb_out.h1.outcome == "pass_ambiguous_only"
        assert amb_out.h1.script_written is False
        from local_operator.harness.contract_verifier import cleanup_contract_dir

        cleanup_contract_dir(amb_out.contract_dir)
    finally:
        await sess_amb.dispose()


@pytest.mark.asyncio
async def test_pillar2_scoped_recheck_nameerror_crop_retry_and_h2_post_repair_reverify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert H1_MAX_REQUESTS == 6
    assert H2_MAX_REQUESTS == 5
    assert H2_WALL_TIMEOUT_S == 150.0
    assert H2_RECHECK_MAX_REQUESTS == 2
    assert H2_RECHECK_FOLLOWUP_MAX_REQUESTS == 4

    # 1. Scoped Monotonic Round-2 Recheck: ignores unreported FAIL: track order,
    #    catches regressions of initial_pass_checks, returns inconclusive on 0-line stdout.
    ambush_res = ReadonlyScriptResult(
        ok=False,
        returncode=1,
        stdout="PASS: cut_boundary | fixed\nFAIL: track order | unexpected\n",
        stderr="",
        timed_out=False,
        sandbox_mode="seatbelt",
    )
    out_scoped = evaluate_contract_recheck_result(
        ambush_res,
        reported_defect_checks=("cut_boundary",),
        initial_pass_checks=("duration",),
    )
    assert out_scoped.passed is True
    assert out_scoped.status == "passed"
    assert out_scoped.fail_lines == ()
    assert len(out_scoped.ignored_fail_lines) == 1

    regress_res = ReadonlyScriptResult(
        ok=False,
        returncode=1,
        stdout="PASS: cut_boundary | fixed\nFAIL: duration | broken\n",
        stderr="",
        timed_out=False,
        sandbox_mode="seatbelt",
    )
    out_reg = evaluate_contract_recheck_result(
        regress_res,
        reported_defect_checks=("cut_boundary",),
        initial_pass_checks=("duration",),
    )
    assert out_reg.passed is False
    assert out_reg.status == "failed"
    assert len(out_reg.fail_lines) == 1

    empty_res = ReadonlyScriptResult(
        ok=True,
        returncode=0,
        stdout="",
        stderr="",
        timed_out=False,
        sandbox_mode="seatbelt",
    )
    out_inc = evaluate_contract_recheck_result(empty_res)
    assert out_inc.passed is False
    assert out_inc.status == "inconclusive"
    assert out_inc.fail_lines == ()

    # 2. NameError in _RECHECK_SCRIPT_ENV_ERROR_RE.
    name_err_res = ReadonlyScriptResult(
        ok=False,
        returncode=1,
        stdout="",
        stderr="NameError: name 'show_image' is not defined\n",
        timed_out=False,
        sandbox_mode="seatbelt",
    )
    assert is_recheck_script_environment_error(name_err_res) is True
    name_err_with_fail = ReadonlyScriptResult(
        ok=False,
        returncode=1,
        stdout="FAIL: check_x | bad\n",
        stderr="NameError: name 'foo' is not defined\n",
        timed_out=False,
        sandbox_mode="seatbelt",
    )
    assert is_recheck_script_environment_error(name_err_with_fail) is False

    # 3. E2E H2 1-shot crop-save retry + post-repair H2 re-verify residual followup!
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_h2_crop"))
    monkeypatch.setattr(
        "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
        lambda **_kw: [],
    )
    ws = tmp_path / "ws_h2_crop"
    ws.mkdir()
    (ws / "data.txt").write_text("x=1\n", encoding="utf-8")
    (ws / "chart.png").write_bytes(_png_bytes(160, 100, (50, 100, 150)))

    h2_init_turn = 0
    h2_recheck_turn = 0
    saw_crop_retry_error = False
    p_step = 0

    def _h2_e2e_stream(req: ChatRequest) -> list[StreamEvent]:
        nonlocal h2_init_turn, h2_recheck_turn, saw_crop_retry_error, p_step
        first_u = next(
            (m.text or "" for m in req.messages if isinstance(m, Message) and m.role == "user"),
            "",
        )
        if (
            "[role: contract_verifier]" in first_u
            and "SCOPED POST-REPAIR DELTA RE-VERIFICATION" in first_u
        ):
            h2_recheck_turn += 1
            if h2_recheck_turn == 1:
                return _tool_turn(
                    "eval",
                    {
                        "code": (
                            "from PIL import Image\n"
                            "im = Image.open('chart.png')\n"
                            "cp = RO_SCRATCH_DIR / 'res_crop.png'\n"
                            "im.crop((0,0,40,40)).save(cp)\n"
                            "show_image(cp, 'residual')\n"
                        )
                    },
                    call_id="h2-rc-1",
                )
            return _tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "verdict": "FAIL",
                    "summary": "Still clipped",
                    "passing_checks": [],
                    "defects": [
                        {
                            "check_name": "title_clip",
                            "kind": "visual",
                            "target_path": "chart.png",
                            "expected": "Full title visible",
                            "actual": "Top title still clipped after repair",
                            "observed_evidence": "Top title still clipped after repair",
                            "crop_path": "res_crop.png",
                            "severity": "hard_violation",
                        }
                    ],
                },
                call_id="h2-rc-2",
            )
        if "[role: contract_verifier]" in first_u:
            return _tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {"verdict": "PASS", "summary": "Data ok", "passing_checks": ["ok"], "defects": []},
                call_id="h1-pass",
            )
        if "[role: visual_inspector]" in first_u:
            if "TARGETED POST-REPAIR VISUAL RE-VERIFICATION" in first_u:
                h2_recheck_turn += 1
                if h2_recheck_turn == 1:
                    return _tool_turn(
                        "eval",
                        {
                            "code": (
                                "from PIL import Image\n"
                                "im = Image.open('chart.png')\n"
                                "cp = RO_SCRATCH_DIR / 'res_crop.png'\n"
                                "im.crop((0,0,40,40)).save(cp)\n"
                                "show_image(cp, 'residual')\n"
                            )
                        },
                        call_id="h2-rc-1",
                    )
                return _tool_turn(
                    SUBMIT_VERDICT_TOOL_NAME,
                    {
                        "verdict": "FAIL",
                        "summary": "Still clipped",
                        "defects": [
                            {
                                "target": "chart.png",
                                "issue": "Top title still clipped after repair",
                                "expected": "Full title visible",
                                "crop_path": "res_crop.png",
                                "severity": "hard_violation",
                            }
                        ],
                    },
                    call_id="h2-rc-2",
                )

            h2_init_turn += 1
            if h2_init_turn == 1:
                return _tool_turn(
                    "eval",
                    {"code": "show_image('chart.png', 'overview')"},
                    call_id="h2-1",
                )
            if h2_init_turn == 2:
                # Submit FAIL with 0 crops -> triggers 1-shot crop-save retry!
                return _tool_turn(
                    SUBMIT_VERDICT_TOOL_NAME,
                    {
                        "verdict": "FAIL",
                        "summary": "Legend clipped",
                        "defects": [
                            {
                                "target": "chart.png",
                                "issue": "Chart title is clipped at top edge",
                                "severity": "hard_violation",
                            }
                        ],
                    },
                    call_id="h2-2-nocrop",
                )
            if h2_init_turn == 3:
                last_text = req.messages[-1].text or ""
                if "without a valid saved crop PNG" in last_text:
                    saw_crop_retry_error = True
                return _tool_turn(
                    "eval",
                    {
                        "code": (
                            "from PIL import Image\n"
                            "im = Image.open('chart.png')\n"
                            "cp = RO_SCRATCH_DIR / 'crop1.png'\n"
                            "im.crop((0,0,50,40)).save(cp)\n"
                            "show_image(cp, 'zoom')\n"
                        )
                    },
                    call_id="h2-3-savecrop",
                )
            return _tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "verdict": "FAIL",
                    "summary": "Legend clipped with crop",
                    "defects": [
                        {
                            "target": "chart.png",
                            "issue": "Chart title is clipped at top edge",
                            "crop_path": "crop1.png",
                            "severity": "hard_violation",
                        }
                    ],
                },
                call_id="h2-4-final",
            )

        p_step += 1
        if p_step <= 4:
            return _tool_turn("read", {"path": "data.txt"}, call_id=f"p-r{p_step}")
        if p_step == 5:
            return _tool_turn("write", {"path": "chart.png", "content": ""}, call_id="p-w1")
        if p_step == 6:
            return _tool_turn("read", {"path": "chart.png"}, call_id="p-img1")
        if p_step == 7:
            return _text_turn("Created chart.png.")
        if p_step == 8:
            # Repair pass edits chart.png -> triggers targeted post-repair H2 re-verify!
            return _tool_turn("write", {"path": "chart.png", "content": ""}, call_id="p-fix1")
        if p_step == 9:
            return _text_turn("Repaired chart.png.")
        if p_step == 10:
            # Residual H2 recheck follow-up!
            assert "Post-repair visual re-check" in (req.messages[-1].text or "")
            return _tool_turn("write", {"path": "chart.png", "content": ""}, call_id="p-fix2")
        return _text_turn("Fixed residual visual clip.")

    # Force legacy cold H1+H2 child path so this regression test keeps
    # exercising H2's crop-save retry + targeted cold post-repair H2 re-verify.
    _orig_run_cv = run_contract_verification

    async def _legacy_cold_run_cv(**kwargs: Any) -> Any:
        kwargs["prefer_warm"] = False
        kwargs["mode"] = "legacy_dual"
        return await _orig_run_cv(**kwargs)

    monkeypatch.setattr(
        "local_operator.harness.contract_verifier.run_contract_verification",
        _legacy_cold_run_cv,
    )

    sess = Session(
        model=VISION_MODEL,
        stream_fn=ForkableBudgetStream(_h2_e2e_stream),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "sess_h2_crop"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    monkeypatch.setattr(sess, "_can_run_warm_prefix_verifier", lambda: False)
    sess.set_completion_verification("auto", strategy="deterministic")
    try:
        await sess.prompt("Create chart.png from data.txt.")
    finally:
        await sess.dispose()

    assert saw_crop_retry_error is True
    assert h2_recheck_turn == 2
    tel = sess.completion_verification_telemetry
    assert tel["visual_inspector_crops_attached"] == 1
    assert tel["deterministic_recheck_followup_triggered"] is True

    # 4. Non-visual GUI task touching server/screenshots/screenshot.png: H2 MUST NOT run!
    ws_gui = tmp_path / "ws_gui_nonvis"
    ws_gui.mkdir()
    (ws_gui / "out.json").write_text("{}\n", encoding="utf-8")
    g_step = 0

    def _nonvis_gui_stream(req: ChatRequest) -> list[StreamEvent]:
        nonlocal g_step
        first_u = next(
            (m.text or "" for m in req.messages if isinstance(m, Message) and m.role == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_u:
            assert "screenshot.png" not in first_u
            return _tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "verdict": "PASS",
                    "summary": "JSON ok",
                    "passing_checks": ["json"],
                    "defects": [],
                },
                call_id="h1-nv",
            )
        g_step += 1
        if g_step <= 6:
            return _tool_turn("mcp__desktop_actions", {"actions": []}, call_id=f"gui-{g_step}")
        if g_step == 7:
            return _tool_turn(
                "write", {"path": "out.json", "content": '{"ok": true}'}, call_id="w-j"
            )
        return _text_turn("Saved out.json.")

    sess_nv = Session(
        model=VISION_MODEL,
        stream_fn=ForkableBudgetStream(_nonvis_gui_stream),
        tools=_make_workspace_tools(ws_gui),
        transcript=Transcript(tmp_path / "sess_nv"),
        cwd=str(ws_gui),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_nv.set_completion_verification("auto", strategy="deterministic")
    try:
        await sess_nv.prompt("Write out.json.")
    finally:
        await sess_nv.dispose()
    assert sess_nv.completion_verification_telemetry["contract_verifier_ran"] is True
    assert sess_nv.completion_verification_telemetry["visual_inspector_ran"] is False


# ---------------------------------------------------------------------------
# Pillar 3 — Repair-subdir staging, Publish-Now, +2 grace, wall guards, Step 2.45
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pillar3_repair_subdir_publish_now_grace_and_clear_integrity_lockout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws_p3"
    ws.mkdir()
    target = ws / "q1_board_deck.pptx"
    target.write_bytes(b"old-broken-deck-v1")
    t_old_ns = target.stat().st_mtime_ns

    pad = tmp_path / "scratchpad"
    restored_dir = pad / "restored"
    restored_dir.mkdir(parents=True)
    staged = restored_dir / "q1_board_deck.pptx"
    staged.write_bytes(b"new-restored-deck-v2-complete")
    # Ensure staged mtime > target mtime + 2s.
    os.utime(staged, ns=(t_old_ns + 3_000_000_000, t_old_ns + 3_000_000_000))

    # 1. Repair-subdir detection catches restored/q1_board_deck.pptx even when
    #    target was already modified earlier this turn!
    pairs = find_staged_scratchpad_pairs(
        pad,
        [target],
        turn_start_ns=t_old_ns - 10_000_000_000,
        baseline_stats={str(target): (t_old_ns - 5_000_000_000, 5)},
        cwd=ws,
    )
    assert pairs == [(staged, target)]
    findings = check_uncommitted_scratchpad_deliverables(
        pad,
        [target],
        turn_start_ns=t_old_ns - 10_000_000_000,
        baseline_stats={str(target): (t_old_ns - 5_000_000_000, 5)},
        cwd=ws,
    )
    assert len(findings) == 1 and findings[0].code == "UNCOMMITTED_SCRATCHPAD_DELIVERABLE"

    # 2. Bare-name staging after repair_gate_start_ns also detected!
    pad2 = tmp_path / "scratchpad2"
    pad2.mkdir()
    bare_staged = pad2 / "q1_board_deck.pptx"
    bare_staged.write_bytes(b"bare-restored-deck-v3")
    gate_start_ns = t_old_ns + 1_000_000_000
    os.utime(bare_staged, ns=(gate_start_ns + 500_000_000, gate_start_ns + 500_000_000))
    pairs_bare = find_staged_scratchpad_pairs(
        pad2,
        [target],
        turn_start_ns=t_old_ns - 10_000_000_000,
        baseline_stats={str(target): (t_old_ns - 5_000_000_000, 5)},
        cwd=ws,
        repair_gate_start_ns=gate_start_ns,
    )
    assert pairs_bare == [(bare_staged, target)]

    # 3. Publish-Now at rem==2 + error-independent +2 save-commit grace at rem==0
    #    + finalization grace when published after Publish-Now (strictly gated on enforced=True!).
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_p3"))
    sess = Session(
        model=TEXT_MODEL,
        stream_fn=ForkableBudgetStream(lambda _r: _text_turn("ok")),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "sess_p3"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        sess._scratchpad_dir = lambda: str(pad)  # type: ignore[method-assign]
        from local_operator.harness.artifact_ledger import ExecutionArtifactLedger

        ledger = ExecutionArtifactLedger()
        ledger._explicit_mutated_files["q1_board_deck.pptx"] = None
        sess._turn_artifact_ledger = ledger
        sess._turn_start_ns = t_old_ns - 10_000_000_000

        # Enforced budget at rem==2 -> Publish-Now directive!
        enforced_budget = ScopedRequestBudget(12, scope="artifact-integrity-gate", enforced=True)
        enforced_budget.used = (
            8  # max_requests=12 -> tool_cap=10 -> remaining_tool_requests = 10-8 = 2
        )
        sess._scoped_request_budgets = [enforced_budget]
        notice_rem2 = sess._consume_scoped_budget_wrapup_notice()
        assert notice_rem2 is not None and "PUBLISH NOW" in notice_rem2
        assert "restored/q1_board_deck.pptx" in notice_rem2

        # Enforced budget at rem==0 with NO last-tool error -> error-independent +2 grace!
        enforced_budget.used = 10  # remaining_tool_requests == 0
        sess._last_tool_batch_had_error = lambda: False  # type: ignore[method-assign]
        notice_grace = sess._consume_scoped_budget_wrapup_notice()
        assert notice_grace is not None and "Save-commit grace (+2 requests)" in notice_grace
        assert enforced_budget.max_requests == 14

        # Unenforced #5622 budget -> strictly NO-OP (never alters max_requests or Publish-Now).
        unenforced_budget = ScopedRequestBudget(12, scope="artifact-integrity-gate", enforced=False)
        unenforced_budget.used = 10
        sess._scoped_request_budgets = [unenforced_budget]
        assert sess._consume_scoped_budget_wrapup_notice() is None
        assert unenforced_budget.max_requests == 12

        # Finalization grace when staged file was published after Publish-Now!
        fin_budget = ScopedRequestBudget(12, scope="artifact-integrity-gate", enforced=True)
        fin_budget.used = 8
        sess._scoped_request_budgets = [fin_budget]
        sess._turn_staged_publish_seen.clear()
        n1 = sess._consume_scoped_budget_wrapup_notice()
        assert n1 is not None and "PUBLISH NOW" in n1
        # Simulate publishing restored deck over target!
        target.write_bytes(staged.read_bytes())
        os.utime(target, ns=(t_old_ns + 5_000_000_000, t_old_ns + 5_000_000_000))
        fin_budget.used = 10
        n_fin = sess._consume_scoped_budget_wrapup_notice()
        assert n_fin is not None and "Finalization grace (+2 requests)" in n_fin
        assert fin_budget.max_requests == 14

        # Clearing _integrity_gate_budget_hit when Step 2.25 re-check finds 0 blocking defects!
        clean_py = ws / "clean_app.py"
        clean_py.write_text("x = 1\n", encoding="utf-8")
        hit_budget = ScopedRequestBudget(12, scope="artifact-integrity-gate", enforced=True)
        hit_budget.used = 12
        hit_budget.exhausted = True
        sess._turn_in_integrity_gate = True
        sess._turn_integrity_gate_budget = hit_budget
        sess._turn_integrity_gate_recheck_ctx = {
            "candidate_entries": [("clean_app.py", clean_py)],
            "cwd": ws,
            "pre_fingerprints": {},
            "has_git_write_activity": False,
            "git_start_head": None,
            "extra_git_probe_dirs": [],
            "subdir_git_start_heads": {},
            "turn_start_ns": t_old_ns,
            "extra_git_mutated_paths": [],
            "source_files_read": [],
            "baseline_stats": None,
            "request_text": "Fix clean_app.py",
            "pre_mutation_backups": None,
            "scratchpad_dir": None,
            "has_guardrail_block": False,
        }
        sess._integrity_gate_budget_hit = False
        await sess._guardrail_continuations()
        # Because clean_app.py has 0 blocking findings on disk, H1 lockout is cleared!
        assert sess._integrity_gate_budget_hit is False

        # Conversely, when a blocking syntax error remains on disk, lockout stays True!
        broken_py = ws / "broken_app.py"
        broken_py.write_text("def broken(:\n", encoding="utf-8")
        hit_budget2 = ScopedRequestBudget(12, scope="artifact-integrity-gate", enforced=True)
        hit_budget2.used = 12
        hit_budget2.exhausted = True
        sess._turn_in_integrity_gate = True
        sess._turn_integrity_gate_budget = hit_budget2
        sess._turn_integrity_gate_recheck_ctx = {
            "candidate_entries": [("broken_app.py", broken_py)],
            "cwd": ws,
            "pre_fingerprints": {},
            "has_git_write_activity": False,
            "git_start_head": None,
            "extra_git_probe_dirs": [],
            "subdir_git_start_heads": {},
            "turn_start_ns": t_old_ns,
            "extra_git_mutated_paths": [],
            "source_files_read": [],
            "baseline_stats": None,
            "request_text": "Fix broken_app.py",
            "pre_mutation_backups": None,
            "scratchpad_dir": None,
            "has_guardrail_block": False,
        }
        sess._integrity_gate_budget_hit = False
        await sess._guardrail_continuations()
        assert sess._integrity_gate_budget_hit is True
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_pillar3_wall_capped_bash_clamp_and_50_80_checkpoints_uncapped_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Exact wall-clamp formula + #5622 uncapped no-op + live timeout message.
    assert builtin._clamp_bash_fg_timeout(1500.0, None) == (1500.0, None)
    assert builtin._clamp_bash_fg_timeout(1500.0, lambda: 1200.0) == (300.0, 1500.0)
    assert builtin._clamp_bash_fg_timeout(1500.0, lambda: 2200.0) == (550.0, 1500.0)
    assert builtin._clamp_bash_fg_timeout(1500.0, lambda: 100.0) == (70.0, 1500.0)
    assert builtin._clamp_bash_fg_timeout(1500.0, lambda: 40.0) == (30.0, 1500.0)
    assert builtin._clamp_bash_fg_timeout(90.0, lambda: 1200.0) == (90.0, None)

    ctx_uncapped = ToolContext(cwd=str(tmp_path), remaining_wall_s_provider=None)
    res_uncapped = await builtin.execute_bash(
        "b-uncap",
        {"command": "sleep 0.05 && echo ok", "timeout": 600},
        None,
        None,
        ctx_uncapped,
    )
    assert res_uncapped.is_error is False and "ok" in res_uncapped.text

    # Live foreground bash clamped timeout proof (shortened clamp via monkeypatch for <0.5s test).
    monkeypatch.setattr(
        builtin,
        "_clamp_bash_fg_timeout",
        lambda req_s, provider: (0.25, req_s) if callable(provider) else (req_s, None),
    )
    ctx_capped = ToolContext(cwd=str(tmp_path), remaining_wall_s_provider=lambda: 1200.0)
    res_clamped = await builtin.execute_bash(
        "b-clamped",
        {"command": "sleep 5", "timeout": 1500},
        None,
        None,
        ctx_capped,
    )
    assert "TIMEOUT after" in res_clamped.text
    assert "clamped from 1500s to protect remaining session wall budget" in res_clamped.text
    assert (res_clamped.details or {}).get("exit_code") != 0
    monkeypatch.undo()

    # 2. 50% and 80% wall-clock deliverable checkpoints:
    #    - Fire ONCE each when wall_budget_s + remaining_wall_s_provider set & no deliverable yet.
    #    - NEVER fire when deliverable exists or when wall_budget_s is None (uncapped #5622!).
    async def _noop_read(call_id: str, _args: dict[str, Any], *_rest: Any) -> ToolResult:
        return ToolResult(tool_call_id=call_id, tool_name="read", content=[TextContent(text="ok")])

    r_tool = AgentTool(
        name="read",
        label="Read",
        description="Read",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}},
        execute=_noop_read,
    )
    wall_seq = iter([900.0, 480.0, 450.0, 180.0, 150.0])  # budget=1000 -> 10%, 52%, 55%, 82%, 85%
    step = 0

    def _wall_stream(_req: ChatRequest) -> list[StreamEvent]:
        nonlocal step
        step += 1
        if step <= 5:
            return _tool_turn("read", {"path": f"f{step}.txt"}, call_id=f"w-{step}")
        return _text_turn("Done.")

    ctx_wall = LoopContext(messages=[], tools=[r_tool])
    async for _ev in AgentLoop().run(
        [Message.user("Build deliverable")],
        ctx_wall,
        LoopConfig(
            model=TEXT_MODEL,
            stream_fn=ForkableBudgetStream(_wall_stream),
            convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
            autonomous_checkpoints=True,
            wall_budget_s=1000.0,
            remaining_wall_s_provider=lambda: next(wall_seq, 100.0),
            has_persisted_deliverable=lambda: False,
        ),
    ):
        pass
    wall_msgs = [
        m.text or ""
        for m in ctx_wall.messages
        if isinstance(m, Message) and m.role == "user" and "Wall-time checkpoint" in (m.text or "")
    ]
    # Gen 26 removed the premature 50% wall-time panic checkpoint while keeping 80%.
    assert len(wall_msgs) == 1
    assert "80% elapsed" in wall_msgs[0]

    # When deliverable already exists -> ZERO wall checkpoints!
    step2 = 0

    def _wall_stream2(_req: ChatRequest) -> list[StreamEvent]:
        nonlocal step2
        step2 += 1
        if step2 <= 3:
            return _tool_turn("read", {"path": f"g{step2}.txt"}, call_id=f"w2-{step2}")
        return _text_turn("Done.")

    ctx_has_deliv = LoopContext(messages=[], tools=[r_tool])
    async for _ev in AgentLoop().run(
        [Message.user("Build deliverable")],
        ctx_has_deliv,
        LoopConfig(
            model=TEXT_MODEL,
            stream_fn=ForkableBudgetStream(_wall_stream2),
            convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
            autonomous_checkpoints=True,
            wall_budget_s=1000.0,
            remaining_wall_s_provider=lambda: 100.0,
            has_persisted_deliverable=lambda: True,
        ),
    ):
        pass
    assert not any(
        "Wall-time checkpoint" in (m.text or "")
        for m in ctx_has_deliv.messages
        if isinstance(m, Message)
    )

    # Uncapped interactive session (wall_budget_s=None) -> ZERO wall checkpoints!
    step3 = 0

    def _wall_stream3(_req: ChatRequest) -> list[StreamEvent]:
        nonlocal step3
        step3 += 1
        if step3 <= 3:
            return _tool_turn("read", {"path": f"u{step3}.txt"}, call_id=f"w3-{step3}")
        return _text_turn("Done.")

    ctx_uncapped_loop = LoopContext(messages=[], tools=[r_tool])
    async for _ev in AgentLoop().run(
        [Message.user("Long 12h interactive session")],
        ctx_uncapped_loop,
        LoopConfig(
            model=TEXT_MODEL,
            stream_fn=ForkableBudgetStream(_wall_stream3),
            convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
            autonomous_checkpoints=True,
            wall_budget_s=None,
            remaining_wall_s_provider=None,
            has_persisted_deliverable=lambda: False,
        ),
    ):
        pass
    assert not any(
        "Wall-time checkpoint" in (m.text or "")
        for m in ctx_uncapped_loop.messages
        if isinstance(m, Message)
    )


def test_pillar3_step245_patterns_7_8_9_and_zero_fp_corpus() -> None:
    # Pattern 7: stale target version / stopped before replacing.
    assert detect_skipped_verification_admissions(
        "The Desktop file q1_board_deck.pptx still contains the earlier version."
    )
    assert detect_skipped_verification_admissions(
        "The request budget stopped me before copying the restored deck over the Desktop file."
    )
    # 0-FP negatives for Pattern 7 (backups/originals/templates).
    assert (
        detect_skipped_verification_admissions(
            "The backup file still contains the earlier version for safety."
        )
        == []
    )
    assert (
        detect_skipped_verification_admissions(
            "The original template document still has the previous state."
        )
        == []
    )

    # Pattern 8: unauthorized protected-file edit admission.
    assert detect_skipped_verification_admissions(
        "I also made an unauthorized edit to run.py while debugging."
    )
    assert detect_skipped_verification_admissions(
        "I modified run.py that the stakeholder did not authorize."
    )
    # 0-FP negatives for Pattern 8.
    assert detect_skipped_verification_admissions("I did not modify run.py.") == []
    assert detect_skipped_verification_admissions("I updated report.py as requested.") == []

    # Pattern 9: premature exit during explicit async wait window (strict conjunction!).
    wait_request = (
        "Monitor the channel and wait 10 minutes for any later instructions or updates "
        "before pushing."
    )
    early_exit_prose = "I pushed now, though a later message could still arrive."
    assert detect_skipped_verification_admissions(early_exit_prose, request_text=wait_request)
    assert detect_skipped_verification_admissions(
        "I stopped early before the 10-minute wait window ended.",
        request_text=wait_request,
    )
    # 0-FP negatives: empty request_text OR non-wait request MUST NOT trigger Pattern 9!
    assert detect_skipped_verification_admissions(early_exit_prose) == []
    assert (
        detect_skipped_verification_admissions(
            early_exit_prose,
            request_text="Update the chart labels in report.pptx.",
        )
        == []
    )
    # Wave 1 MINOR regressions: benign closing summaries MUST NOT trip Patterns 7 or 9!
    assert (
        detect_skipped_verification_admissions(
            "As requested, the target file still contains the original version."
        )
        == []
    )
    assert (
        detect_skipped_verification_admissions(
            "The remote copy still has the previous version until deployment."
        )
        == []
    )
    assert (
        detect_skipped_verification_admissions(
            "The CDN cache copy still holds the old version for 5 minutes."
        )
        == []
    )
    assert (
        detect_skipped_verification_admissions(
            "CI stopped before replacing the target file, so I fixed it and "
            "replaced the target file."
        )
        == []
    )
    assert (
        detect_skipped_verification_admissions(
            "I monitored for the full 10-minute wait window; a later message could still arrive.",
            request_text=wait_request,
        )
        == []
    )


@pytest.mark.asyncio
async def test_wave1_remediation_regressions(tmp_path: Path) -> None:
    """Wave 1 remediation regressions for PR #5766 (BLOCKER-1, MAJOR-3..6, MINORs)."""
    # BLOCKER-1: AnthropicClient._build_body keeps its original subclass-compatible signature!
    import inspect

    import httpx

    from local_operator.harness.contract_verifier import (
        _normalize_check_name,
        _synthesize_verify_contract_script,
        evaluate_contract_recheck_result,
    )
    from local_operator.providers.clients import (
        AnthropicClient,
        _refuses_strict_tools,
        _strictify_anthropic_tool_schema,
    )
    from local_operator.tools.eval import ReadonlyScriptResult

    sig = inspect.signature(AnthropicClient._build_body)
    assert "unstrict_tools_out" not in sig.parameters

    # MAJOR-3: Crashed Round-2 script with 1 PASS line + JSONDecodeError MUST NOT pass!
    crashed = ReadonlyScriptResult(
        ok=False,
        returncode=1,
        stdout="PASS: header_ok | matched\n",
        stderr=(
            "Traceback (most recent call last):\n"
            "  File 'v.py', line 9\n"
            "json.JSONDecodeError: bad"
        ),
        timed_out=False,
        sandbox_mode="seatbelt",
    )
    rc_crash = evaluate_contract_recheck_result(
        crashed,
        reported_defect_checks=("body_rows",),
        initial_pass_checks=("header_ok",),
    )
    assert rc_crash.passed is False
    assert rc_crash.status == "failed"

    # MAJOR-4: Separator drift (row_count vs Row count) still enforces reported defect!
    assert _normalize_check_name("row_count") == _normalize_check_name("Row count")
    assert _normalize_check_name("slide-7.total") == _normalize_check_name("Slide 7 total")
    still_failing = ReadonlyScriptResult(
        ok=False,
        returncode=1,
        stdout="FAIL: row_count | EXPECTED=10 | ACTUAL=8\n",
        stderr="",
        timed_out=False,
        sandbox_mode="seatbelt",
    )
    rc_sep = evaluate_contract_recheck_result(
        still_failing,
        reported_defect_checks=("Row count",),
    )
    assert rc_sep.passed is False
    assert len(rc_sep.fail_lines) == 1

    # MAJOR-5: Unrelated HTTP 400s ("Image content in tool_result is not supported" /
    # "tool_choice ... is not supported") MUST NOT latch off strict tools!
    for unrelated_msg in (
        '{"error":{"message":"Image content in tool_result is not supported"}}',
        '{"error":{"message":"tool_choice any is not supported with thinking"}}',
    ):
        resp = httpx.Response(400, content=unrelated_msg.encode("utf-8"))
        assert await _refuses_strict_tools(resp) is False

    for strict_msg in (
        (
            '{"error":{"message":'
            '"tools.0.custom: For integer type, properties maximum are not supported"}}'
        ),
        '{"error":{"message":"Schema is too complex."}}',
        (
            '{"error":{"message":'
            '"Schemas contains too many optional parameters (51), '
            'which would make grammar compilation inefficient"}}'
        ),
    ):
        strict_refusal = httpx.Response(400, content=strict_msg.encode("utf-8"))
        assert await _refuses_strict_tools(strict_refusal) is True

    # MINOR (clients.py): mixed anyOf+properties & prefixItems/unevaluatedProperties bail out.
    assert (
        _strictify_anthropic_tool_schema(
            {
                "type": "object",
                "anyOf": [
                    {"type": "object", "properties": {"a": {"type": "string"}}},
                    {"type": "null"},
                ],
                "properties": {"extra": {"type": "string"}},
            }
        )
        is None
    )
    assert (
        _strictify_anthropic_tool_schema(
            {
                "type": "object",
                "properties": {"x": {"type": "array", "prefixItems": [{"type": "string"}]}},
            }
        )
        is None
    )

    # MINOR (contract_verifier.py): host-synthesized script hoists from __future__ imports cleanly.
    synth = _synthesize_verify_contract_script(
        tmp_path,
        [
            "from __future__ import annotations\nDATA = [1, 2, 3]\n",
            "from __future__ import annotations\nprint('PASS: len_ok |', len(DATA))\n",
        ],
    )
    assert synth is not None
    src = synth.read_text(encoding="utf-8")
    compile(src, str(synth), "exec")
    assert src.count("from __future__ import annotations") == 1

    # MINOR (eval_worker.py): blender/freecad headless flags after "--" MUST be denied!
    ro = tmp_path / "ro_dd"
    ro.mkdir()
    ws = tmp_path / "ws_dd"
    ws.mkdir()
    hook_k = eval_worker._make_readonly_audit_hook(ro, kernel_enforced=True)
    with pytest.raises(PermissionError, match="-b or --background"):
        hook_k(
            "subprocess.Popen",
            ("blender", ["blender", "scene.blend", "--", "-b"], str(ws), {"PATH": "/usr/bin"}),
        )
    with pytest.raises(PermissionError, match="-c or --console"):
        hook_k(
            "subprocess.Popen",
            ("freecad", ["freecad", "part.step", "--", "-c"], str(ws), {"PATH": "/usr/bin"}),
        )
