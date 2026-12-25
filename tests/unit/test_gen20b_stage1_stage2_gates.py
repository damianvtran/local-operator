"""Unit & session regression tests for Gen 20B (Slice 20C).

Covers:
1. Stage 1 ``G20_CAL2`` anti-author prompt, neutral manifest (no ``[inspected]``),
   backward-compatible ``"checked"`` parsing, and ``<= 420`` worst-case
   ``cl100k_base`` token ceiling.
2. Step 2.35 ordered ahead of Step 2.45 with per-turn ``_turn_post_mutation_verify_triggered``
   latch (zero double-gating when Stage 2 runs; $0 Step 2.45 fallback on Stage 1
   PASS, fail-open, below-threshold, and multi-turn reset), plus retirement of
   Step 2.45 Patterns 1 & 2 while Patterns 3/4/5 stay active.
3. Stage 2 split budgets (``REPAIR=8``, ``VERIFY=4``, preserving #5622 uncapped
   safety) and orthogonal-inspection handoff clause for uncompleted/impossible goals.
4. Generalizable 1-shot mid-turn GUI-thrash advisory hint (``>= 35`` UI calls,
   ``<= 1`` programmatic calls, ``eval``/``bash`` present; ZERO caps or blocks).
5. Step 2.25 budget tightening (``10..14``) + batching/content-preservation
   guidance and Step 2.30 visual semantic-correspondence prompt.
"""

from __future__ import annotations

import json
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
import tiktoken

from local_operator.compaction.cutpoint import RENDERED_INJECTION_KEY
from local_operator.harness.artifact_integrity import (
    INTEGRITY_GATE_BUDGET_MAX_REQUESTS,
    IntegrityFinding,
    check_structural_preservation,
    compute_step225_repair_budget,
)
from local_operator.harness.artifact_ledger import (
    ExecutionArtifactLedger,
    capture_structural_fingerprint,
)
from local_operator.harness.completion_gate import (
    POST_MUTATION_VERIFY_GATE_BUDGET_REQUESTS,
    POST_MUTATION_VERIFY_REPAIR_BUDGET_REQUESTS,
    POST_MUTATION_VERIFY_VERIFY_BUDGET_REQUESTS,
    EvidenceAuditGap,
    EvidenceAuditResult,
    build_evidence_audit_handoff_prompt,
    build_evidence_audit_manifest,
    build_evidence_audit_prompt,
    build_skipped_verification_prompt,
    detect_skipped_verification_admissions,
    format_evidence_audit_deliverable_entry,
    parse_evidence_audit_verdict,
)
from local_operator.harness.request_admission import ScopedRequestBudget
from local_operator.harness.types import (
    AgentTool,
    ChatRequest,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    StreamUsageEvent,
    TextContent,
    ToolResult,
    Usage,
)
from local_operator.session.session import (
    ARTIFACT_INTEGRITY_GATE_MAX_REQUESTS,
    GUI_THRASH_HINT_MAX_PROGRAMMATIC_CALLS,
    GUI_THRASH_HINT_MIN_UI_CALLS,
    Session,
    _build_artifact_integrity_gate_prompt,
    _build_visual_inspection_gate_prompt,
)
from local_operator.session.transcript import Transcript
from tests.unit.session.test_scoped_request_budgets import ForkableBudgetStream

MODEL = ModelSpec(
    provider="anthropic",
    model_id="claude-sonnet-4-6",
    context_window=200_000,
    reasoning_efforts=("low", "medium", "high"),
    reasoning_effort="high",
)


def _text_turn(text: str) -> list[Any]:
    usage = Usage(input_tokens=100, output_tokens=30, cache_read_tokens=80)
    return [
        StreamTextDelta(delta=text),
        StreamUsageEvent(usage=usage),
        StreamEndEvent(stop_reason="stop", usage=usage),
    ]


def _tool_turn(name: str, args: dict[str, Any], *, call_id: str) -> list[Any]:
    usage = Usage(input_tokens=120, output_tokens=20, cache_read_tokens=90)
    return [
        StreamToolCallDelta(
            index=0,
            id=call_id,
            name=name,
            argument_delta=json.dumps(args),
        ),
        StreamUsageEvent(usage=usage),
        StreamEndEvent(stop_reason="toolUse", usage=usage),
    ]


def _make_workspace_tools(
    ws: Path, *, include_eval: bool = False, include_gui: bool = False
) -> list[AgentTool]:
    async def read_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        p = ws / str(args.get("path", "src.txt"))
        text = p.read_text(encoding="utf-8") if p.is_file() else ""
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="read",
            content=[TextContent(text=text)],
        )

    async def write_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        p = ws / str(args.get("path", "out.txt"))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(args.get("content", "")), encoding="utf-8")
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="write",
            content=[TextContent(text="ok")],
        )

    tools: list[AgentTool] = [
        AgentTool(
            name="read",
            description="read file",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            execute=read_exec,
        ),
        AgentTool(
            name="write",
            description="write file",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
            execute=write_exec,
        ),
    ]
    if include_eval:

        async def eval_exec(
            tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
        ) -> ToolResult:
            del args
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="eval",
                content=[TextContent(text="eval ok")],
            )

        tools.append(
            AgentTool(
                name="eval",
                description="run python",
                parameters={
                    "type": "object",
                    "properties": {"code": {"type": "string"}},
                    "required": ["code"],
                },
                execute=eval_exec,
            )
        )
    if include_gui:

        async def gui_exec(
            tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
        ) -> ToolResult:
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="mcp__desktop_actions",
                content=[TextContent(text=f"clicked:{json.dumps(args, sort_keys=True)}")],
            )

        tools.append(
            AgentTool(
                name="mcp__desktop_actions",
                description="gui actions",
                parameters={"type": "object", "properties": {"actions": {"type": "array"}}},
                execute=gui_exec,
            )
        )
    return tools


# ---------------------------------------------------------------------------
# 1. Stage 1 G20_CAL2 prompt, neutral manifest, & "checked" parser
# ---------------------------------------------------------------------------


def test_stage1_neutral_manifest_and_g20_cal2_prompt_within_420_tokens() -> None:
    # Inspected entries are strictly neutral (no [inspected] green badge).
    assert (
        format_evidence_audit_deliverable_entry(
            "Desktop/report.xlsx", 2048, is_visual=False, inspected=True
        )
        == "Desktop/report.xlsx (2048 B)"
    )
    assert (
        format_evidence_audit_deliverable_entry(
            "Desktop/deck.pptx", 4096, is_visual=True, inspected=True
        )
        == "Desktop/deck.pptx (4096 B)"
    )
    assert "[inspected]" not in format_evidence_audit_deliverable_entry(
        "Desktop/deck.pptx", 4096, is_visual=True, inspected=True
    )
    # Uninspected entries keep negative flags intact.
    assert (
        format_evidence_audit_deliverable_entry(
            "Desktop/deck.pptx", 4096, is_visual=True, inspected=False
        )
        == "Desktop/deck.pptx (4096 B) [NOT visually inspected]"
    )
    assert (
        format_evidence_audit_deliverable_entry(
            "Desktop/report.csv", 512, is_visual=False, inspected=False
        )
        == "Desktop/report.csv (512 B) [NOT re-read after edit]"
    )

    enc = tiktoken.get_encoding("cl100k_base")
    base_prompt = build_evidence_audit_prompt("", has_visual_surface=False, has_ask_tool=False)
    worst_prompt = build_evidence_audit_prompt("", has_visual_surface=True, has_ask_tool=True)
    assert len(enc.encode(base_prompt)) <= 395
    assert len(enc.encode(worst_prompt)) <= 415
    assert len(enc.encode(worst_prompt)) <= 420
    assert (
        "You are an independent read-only requirement auditor, NOT the author above."
        in worst_prompt
    )
    assert (
        '"checked":["3-6 short verified requirements"],"verdict":"PASS"|"VERIFY"|"REPAIR"'
        in worst_prompt
    )
    assert "Keep every string field <= 20 words" not in worst_prompt
    assert "Tool-returned images/screenshots are complete visual observations" in worst_prompt
    assert "Visual/GUI surface was active this turn" in worst_prompt
    assert "Do not flag deliberate pauses awaiting user confirmation." in worst_prompt

    manifest = build_evidence_audit_manifest(
        sources=["notes.txt"],
        deliverables=["Desktop/report.xlsx (2048 B)"],
    )
    with_manifest = build_evidence_audit_prompt(
        manifest, has_visual_surface=False, has_ask_tool=False
    )
    idx_schema = with_manifest.index('"checked":[')
    idx_manifest = with_manifest.index("[Turn Artifact Manifest]")
    idx_method = with_manifest.index("Method (audit ONLY raw tool outputs above):")
    assert idx_schema < idx_manifest < idx_method


def test_parse_evidence_audit_verdict_checked_parsing_and_omit_safe() -> None:
    # PASS with populated "checked" (including whitespace collapse, non-string skip,
    # 120-char truncation, and 10-item cap).
    long_item = "Verified   " + ("x" * 160)
    raw_checked = [f"  Item   {i}\nchecked  " for i in range(12)]
    raw_checked[0] = long_item
    raw_checked.insert(1, "")
    raw_checked.insert(2, 123)  # type: ignore[arg-type]
    res_pass = parse_evidence_audit_verdict(
        json.dumps({"checked": raw_checked, "verdict": "PASS", "gaps": []})
    )
    assert res_pass.parse_ok is True
    assert res_pass.verdict == "PASS"
    assert len(res_pass.checked) == 10
    assert len(res_pass.checked[0]) <= 120
    assert res_pass.checked[0].endswith("...")
    assert res_pass.checked[1] == "Item 1 checked"

    # VERIFY and REPAIR both preserve "checked".
    res_verify = parse_evidence_audit_verdict(
        json.dumps(
            {
                "checked": ["Totals updated", "Dates match"],
                "verdict": "VERIFY",
                "gaps": [
                    {
                        "requirement": "Check speaker notes",
                        "status": "UNVERIFIED",
                        "evidence": "No post-edit dump of slide 5 speaker notes appeared.",
                        "target": "deck.pptx",
                        "check": "read slide 5 notes",
                    }
                ],
            }
        )
    )
    assert res_verify.verdict == "VERIFY"
    assert res_verify.checked == ("Totals updated", "Dates match")

    res_repair = parse_evidence_audit_verdict(
        json.dumps(
            {
                "checked": ["Slide 1-3 intact"],
                "verdict": "REPAIR",
                "gaps": [
                    {
                        "requirement": "Update CTO name",
                        "status": "CONTRADICTED",
                        "evidence": "Slide 4 text still reads James Park instead of Jane Doe.",
                        "target": "deck.pptx",
                        "check": "read slide 4 text",
                    }
                ],
            }
        )
    )
    assert res_repair.verdict == "REPAIR"
    assert res_repair.checked == ("Slide 1-3 intact",)

    # Omitted, empty, or malformed "checked" NEVER fails open.
    for payload in (
        {"verdict": "PASS", "gaps": []},
        {"checked": [], "verdict": "PASS", "gaps": []},
        {"checked": "not-a-list", "verdict": "PASS", "gaps": []},
        {
            "verdict": "REPAIR",
            "gaps": [
                {
                    "requirement": "Fix cell B2",
                    "status": "CONTRADICTED",
                    "evidence": "Cell B2 holds 10 instead of required 42 in post-edit output.",
                    "target": "sheet.xlsx",
                    "check": "read cell B2",
                }
            ],
        },
    ):
        res = parse_evidence_audit_verdict(json.dumps(payload))
        assert res.parse_ok is True
        assert res.checked == ()
        assert res.verdict == payload["verdict"]


# ---------------------------------------------------------------------------
# 2. Step 2.35 before Step 2.45 + latch fallback + Pattern 1/2 retirement
# ---------------------------------------------------------------------------


def test_step245_retires_patterns_1_and_2_while_retaining_patterns_3_4_5() -> None:
    # Retired Patterns 1 & 2 prose hedges stay [] regardless of no_ask.
    for retired in (
        "I haven't visually inspected slide 4.",
        "I skipped verifying the CSV rows.",
        "I checked the layout, but haven't re-read the saved XML.",
        "So please check that it rendered cleanly.",
        "Check that it rendered as expected.",
        "So I haven't verified the imported calendar events.",
    ):
        assert detect_skipped_verification_admissions(retired, no_ask=False) == []
        assert detect_skipped_verification_admissions(retired, no_ask=True) == []

    # Gen 22 Pattern 6 catches explicit unverified-deliverable confessions.
    p6 = "I didn't check the rendered PDF."
    assert detect_skipped_verification_admissions(p6, no_ask=False) == [p6]

    # Retained Pattern 3 (unfinished preview/import dialog).
    p3 = "I generated events.ics and opened it in GNOME Calendar's import preview."
    assert detect_skipped_verification_admissions(p3, no_ask=False) == [p3]

    # Retained Pattern 4 (blocked-save / scratchpad strand).
    p4_a = "The target workbook was not overwritten due to a guardrail block."
    p4_b = "The repaired copy is saved at scratchpad://repaired.xlsx."
    assert detect_skipped_verification_admissions(p4_a, no_ask=False) == [p4_a]
    assert detect_skipped_verification_admissions(p4_b, no_ask=False) == [p4_b]

    # Retained Pattern 5 (no_ask=True only).
    p5 = "No tickets were booked, and no payment was submitted."
    assert detect_skipped_verification_admissions(p5, no_ask=False) == []
    assert detect_skipped_verification_admissions(p5, no_ask=True) == [p5]

    prompt = build_skipped_verification_prompt([p3])
    assert "left a requested action or dialog incomplete" in prompt
    assert "Never re-submit, duplicate, or cancel an already-completed order" in prompt


@pytest.mark.asyncio
async def test_step235_runs_before_step245_and_latch_allows_pass_failopen_and_multiturn_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_order_20b"))
    monkeypatch.setattr(
        "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
        lambda **_kw: [],
    )

    # Case A: Step 2.35 (Gen 21B H1) returns proof-gated FAIL on a draft that ALSO
    # matches Step 2.45 Pattern 3 -> Step 2.35 runs FIRST, installs 12-req repair
    # budget (enforced on capped run), and Step 2.45 is SKIPPED!
    ws_a = tmp_path / "ws_a"
    ws_a.mkdir()
    (ws_a / "src.txt").write_text("source\n", encoding="utf-8")
    step_a = 0
    h1_a = 0
    order_a: list[str] = []
    budgets_a: list[ScopedRequestBudget] = []

    def reply_a(req: ChatRequest) -> list[Any]:
        nonlocal step_a, h1_a
        first_u = next(
            (m.text or "" for m in req.messages if getattr(m, "role", None) == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_u:
            h1_a += 1
            if h1_a == 1:
                order_a.append("stage1")
                assert req.model.reasoning_effort == "medium"
                return _tool_turn(
                    "eval", {"code": "print(open('out.txt').read())"}, call_id="a-h1-r"
                )
            return _tool_turn(
                "submit_verdict",
                {
                    "verdict": "FAIL",
                    "summary": "out.txt incomplete",
                    "passing_checks": [],
                    "defects": [
                        {
                            "check_name": "check_import",
                            "expected": "status=complete",
                            "actual": "status=incomplete_draft",
                            "observed_evidence": (
                                "read of out.txt returned: status=incomplete_draft"
                            ),
                            "target_path": "out.txt",
                        }
                    ],
                },
                call_id="a-h1-v",
            )
        step_a += 1
        if step_a <= 5:
            return _tool_turn("read", {"path": "src.txt"}, call_id=f"a-r{step_a}")
        if step_a == 6:
            return _tool_turn(
                "write", {"path": "out.txt", "content": "status=incomplete_draft\n"}, call_id="a-w1"
            )
        if step_a == 7:
            return _text_turn("Updated out.txt and left the import preview open.")
        if step_a == 8:
            order_a.append("stage2")
            return _tool_turn(
                "write", {"path": "out.txt", "content": "status=complete\n"}, call_id="a-v1"
            )
        if step_a == 9:
            return _text_turn("Completed import and verified out.txt.")
        raise AssertionError(f"Step 2.45 must not double-gate after Step 2.35 (step {step_a})")

    sess_a = Session(
        model=MODEL,
        stream_fn=ForkableBudgetStream(reply_a),
        tools=_make_workspace_tools(ws_a),
        transcript=Transcript(tmp_path / "t_a"),
        cwd=str(ws_a),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_a.set_completion_verification("auto", strategy="deterministic")
    sess_a.set_completion_verification_context(remaining_wall_s_provider=lambda: 600.0)
    orig_install_a = sess_a.install_scoped_request_budget

    def _rec_a(budget: ScopedRequestBudget) -> Callable[[], None]:
        budgets_a.append(budget)
        return orig_install_a(budget)

    monkeypatch.setattr(sess_a, "install_scoped_request_budget", _rec_a)
    try:
        await sess_a.prompt("Import out.txt.")
    finally:
        await sess_a.dispose()

    assert order_a == ["stage1", "stage2"]
    assert len(budgets_a) == 1
    assert budgets_a[0].scope == "contract-verify-repair"
    assert budgets_a[0].max_requests == 12
    assert budgets_a[0].enforced is True
    tel_a = sess_a.completion_verification_telemetry
    assert tel_a["contract_repair_triggered"] is True
    assert tel_a["skipped_verification_triggered"] is False

    # Case B: Turn 1 triggers Step 2.35 repair; Turn 2 Step 2.35 returns PASS/fail-open
    # on a draft matching Pattern 4 -> per-turn latch resets cleanly and Step 2.45 fires!
    ws_b = tmp_path / "ws_b"
    ws_b.mkdir()
    (ws_b / "src.txt").write_text("source\n", encoding="utf-8")
    turn_idx = 0
    step_b = 0
    h1_b = 0

    def reply_b(req: ChatRequest) -> list[Any]:
        nonlocal step_b, h1_b
        first_u = next(
            (m.text or "" for m in req.messages if getattr(m, "role", None) == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_u:
            h1_b += 1
            if turn_idx == 1:
                if h1_b == 1:
                    return _tool_turn(
                        "eval", {"code": "print(open('out.txt').read())"}, call_id="b1-h1-r"
                    )
                return _tool_turn(
                    "submit_verdict",
                    {
                        "verdict": "FAIL",
                        "summary": "Turn 1 mismatch",
                        "passing_checks": [],
                        "defects": [
                            {
                                "check_name": "check_t1",
                                "expected": "turn1_final",
                                "actual": "turn1_draft",
                                "observed_evidence": ("read of out.txt showed: turn1_draft"),
                                "target_path": "out.txt",
                            }
                        ],
                    },
                    call_id="b1-h1-v",
                )
            # Turn 2: H1 returns PASS -> Step 2.45 MUST still run as $0 fallback!
            return _tool_turn(
                "submit_verdict",
                {"verdict": "PASS", "summary": "Ok", "passing_checks": [], "defects": []},
                call_id="b2-h1-pass",
            )
        step_b += 1
        if turn_idx == 1:
            if step_b <= 5:
                return _tool_turn("read", {"path": "src.txt"}, call_id=f"b1-r{step_b}")
            if step_b == 6:
                return _tool_turn(
                    "write", {"path": "out.txt", "content": "turn1_draft\n"}, call_id="b1-w1"
                )
            if step_b == 7:
                return _text_turn("Done with turn 1.")
            if step_b == 8:
                return _tool_turn("read", {"path": "out.txt"}, call_id="b1-v1")
            return _text_turn("Turn 1 verified.")
        # Turn 2
        if step_b <= 5:
            return _tool_turn("read", {"path": "src.txt"}, call_id=f"b2-r{step_b}")
        if step_b == 6:
            return _tool_turn("write", {"path": "out.txt", "content": "t2\n"}, call_id="b2-w1")
        if step_b == 7:
            return _text_turn("The target workbook was not overwritten due to a guardrail block.")
        if step_b == 8:
            return _text_turn("Saved target workbook cleanly.")
        raise AssertionError(f"Unexpected Turn 2 step {step_b}")

    budgets_b: list[ScopedRequestBudget] = []
    sess_b = Session(
        model=MODEL,
        stream_fn=ForkableBudgetStream(reply_b),
        tools=_make_workspace_tools(ws_b),
        transcript=Transcript(tmp_path / "t_b"),
        cwd=str(ws_b),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_b.set_completion_verification("auto", strategy="deterministic")
    sess_b.set_completion_verification_context(remaining_wall_s_provider=lambda: 600.0)
    orig_install_b = sess_b.install_scoped_request_budget

    def _rec_b(budget: ScopedRequestBudget) -> Callable[[], None]:
        budgets_b.append(budget)
        return orig_install_b(budget)

    monkeypatch.setattr(sess_b, "install_scoped_request_budget", _rec_b)
    try:
        turn_idx = 1
        step_b = 0
        await sess_b.prompt("Turn 1 task.")
        assert len(budgets_b) == 1
        assert budgets_b[0].scope == "contract-verify-repair"
        assert budgets_b[0].max_requests == 12
        assert budgets_b[0].enforced is True

        turn_idx = 2
        step_b = 0
        await sess_b.prompt("Turn 2 task.")
        assert sess_b.completion_verification_telemetry["skipped_verification_triggered"] is True
        assert any(b.scope == "skipped-verification-gate" for b in budgets_b)
    finally:
        await sess_b.dispose()


# ---------------------------------------------------------------------------
# 3. Stage 2 split budgets (#5622 uncapped) & impossibility recovery clause
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stage2_split_budget_preserves_5622_uncapped_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_5622"))
    ws = tmp_path / "ws_5622"
    ws.mkdir()
    (ws / "src.txt").write_text("source\n", encoding="utf-8")

    # Default Session.__init__ still defaults _completion_verification_mode == "off".
    s_default = Session(
        model=MODEL,
        stream_fn=ForkableBudgetStream(lambda _r: _text_turn("ok")),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_def"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        assert s_default.completion_verification_mode == "off"
    finally:
        await s_default.dispose()

    # Uncapped session with contract FAIL -> installs max_requests=12 with enforced=False!
    monkeypatch.setattr(
        "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
        lambda **_kw: [],
    )
    step = 0
    h1_step = 0
    installed: list[ScopedRequestBudget] = []

    def reply(req: ChatRequest) -> list[Any]:
        nonlocal step, h1_step
        first_u = next(
            (m.text or "" for m in req.messages if getattr(m, "role", None) == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_u:
            h1_step += 1
            if h1_step == 1:
                return _tool_turn(
                    "eval", {"code": "print(open('out.txt').read())"}, call_id="u-h1-r"
                )
            return _tool_turn(
                "submit_verdict",
                {
                    "verdict": "FAIL",
                    "summary": "out.txt wrong",
                    "passing_checks": [],
                    "defects": [
                        {
                            "check_name": "check_out",
                            "expected": "content=verified",
                            "actual": "content=placeholder",
                            "observed_evidence": ("read of out.txt returned: content=placeholder"),
                            "target_path": "out.txt",
                        }
                    ],
                },
                call_id="u-h1-v",
            )
        step += 1
        if step <= 5:
            return _tool_turn("read", {"path": "src.txt"}, call_id=f"u-r{step}")
        if step == 6:
            return _tool_turn(
                "write", {"path": "out.txt", "content": "content=placeholder\n"}, call_id="u-w1"
            )
        if step == 7:
            return _text_turn("Done.")
        if step == 8:
            return _tool_turn("read", {"path": "out.txt"}, call_id="u-v1")
        return _text_turn("Verified.")

    sess = Session(
        model=MODEL,
        stream_fn=ForkableBudgetStream(reply),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_uncapped_verify"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess.set_completion_verification("auto", strategy="deterministic")
    orig_install = sess.install_scoped_request_budget

    def _rec_u(budget: ScopedRequestBudget) -> Callable[[], None]:
        installed.append(budget)
        return orig_install(budget)

    monkeypatch.setattr(sess, "install_scoped_request_budget", _rec_u)
    try:
        await sess.prompt("Write out.txt.")
    finally:
        await sess.dispose()

    assert (
        POST_MUTATION_VERIFY_GATE_BUDGET_REQUESTS
        == POST_MUTATION_VERIFY_REPAIR_BUDGET_REQUESTS
        == 8
    )
    assert POST_MUTATION_VERIFY_VERIFY_BUDGET_REQUESTS == 4
    assert len(installed) == 1
    assert installed[0].scope == "contract-verify-repair"
    assert installed[0].max_requests == 12
    assert installed[0].enforced is False


def test_stage2_repair_handoff_impossibility_orthogonal_inspection_clause() -> None:
    # REPAIR + CONTRADICTED uncompleted goal -> appends orthogonal-inspection clause.
    impossible_result = EvidenceAuditResult(
        verdict="REPAIR",
        gaps=(
            EvidenceAuditGap(
                requirement="Book round-trip train ticket",
                status="CONTRADICTED",
                evidence="Ticket was not booked because agent concluded no matching direct route.",
                target="http://localhost:8080/search",
                check="query route API for connecting options",
            ),
        ),
    )
    prompt_imp = build_evidence_audit_handoff_prompt(impossible_result)
    assert "do NOT merely reconfirm it is uncompleted" in prompt_imp
    assert "orthogonal inspection method" in prompt_imp

    # REPAIR + ordinary value contradiction (not uncompleted/impossible) -> NO extra clause.
    normal_repair = EvidenceAuditResult(
        verdict="REPAIR",
        gaps=(
            EvidenceAuditGap(
                requirement="Update Q2 revenue figure",
                status="CONTRADICTED",
                evidence="Slide 4 still shows $1.2M instead of $1.5M from Q2 table.",
                target="deck.pptx",
                check="read slide 4 text",
            ),
        ),
    )
    prompt_norm = build_evidence_audit_handoff_prompt(normal_repair)
    assert "orthogonal inspection method" not in prompt_norm

    # VERIFY (UNVERIFIED only, even with "not booked" wording) -> NO extra clause.
    verify_only = EvidenceAuditResult(
        verdict="VERIFY",
        gaps=(
            EvidenceAuditGap(
                requirement="Confirm booking completed",
                status="UNVERIFIED",
                evidence="Confirmation page was not booked or checked in tool output.",
                target="http://localhost:8080/bookings",
                check="inspect bookings page",
            ),
        ),
    )
    prompt_ver = build_evidence_audit_handoff_prompt(verify_only)
    assert "orthogonal inspection method" not in prompt_ver


# ---------------------------------------------------------------------------
# 4. Generalizable 1-shot mid-turn GUI-thrash advisory hint (ZERO turn caps)
# ---------------------------------------------------------------------------


def test_artifact_ledger_tracks_programmatic_tool_calls(tmp_path: Path) -> None:
    ledger = ExecutionArtifactLedger(cwd=tmp_path)
    assert ledger.programmatic_tool_calls == 0
    assert ledger.gui_tool_calls == 0

    ledger.record_tool_execution("read", {"path": "a.txt"}, "ok", is_error=False)
    assert ledger.programmatic_tool_calls == 0

    ledger.record_tool_execution("mcp__desktop_actions", {"actions": []}, "ok", is_error=False)
    assert ledger.gui_tool_calls == 1
    assert ledger.programmatic_tool_calls == 0

    ledger.record_tool_execution("bash", {"command": "ls"}, "a.txt", is_error=False)
    ledger.record_tool_execution("eval", {"code": "print(1)"}, "1", is_error=False)
    assert ledger.programmatic_tool_calls == 2

    ledger.clear()
    assert ledger.programmatic_tool_calls == 0
    assert ledger.gui_tool_calls == 0


@pytest.mark.asyncio
async def test_mid_turn_gui_thrash_advisory_hint_oneshot_conditions_and_zero_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_gui_hint"))
    ws = tmp_path / "ws_gui_hint"
    ws.mkdir()

    assert GUI_THRASH_HINT_MIN_UI_CALLS == 35
    assert GUI_THRASH_HINT_MAX_PROGRAMMATIC_CALLS == 1

    # 1. Unit-level boundary matrix on an UNCAPPED session (no scoped budgets!).
    sess = Session(
        model=MODEL,
        stream_fn=ForkableBudgetStream(lambda _r: _text_turn("ok")),
        tools=_make_workspace_tools(ws, include_eval=True, include_gui=True),
        transcript=Transcript(tmp_path / "t_gui_unit"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        ledger = sess._ensure_turn_artifact_ledger()
        # 34 UI calls -> silent.
        for _ in range(34):
            ledger.record_tool_execution(
                "mcp__desktop_actions", {"actions": []}, "ok", is_error=False
            )
        assert sess._consume_scoped_budget_wrapup_notice() is None

        # 1 programmatic call + 35th UI call -> fires ONCE!
        ledger.record_tool_execution("eval", {"code": "1+1"}, "2", is_error=False)
        ledger.record_tool_execution("mcp__desktop_actions", {"actions": []}, "ok", is_error=False)
        hint = sess._consume_scoped_budget_wrapup_notice()
        assert hint is not None
        assert "[Workflow hint: 35+ sequential UI actions" in hint
        assert "eval/bash" in hint
        # Strictly 1-shot within the same turn.
        assert sess._consume_scoped_budget_wrapup_notice() is None

        # Resetting turn state resets the 1-shot latch.
        sess._reset_completion_verification_turn_state()
        ledger2 = sess._ensure_turn_artifact_ledger()
        # 2 programmatic calls + 40 UI calls -> suppressed!
        ledger2.record_tool_execution("eval", {"code": "1"}, "1", is_error=False)
        ledger2.record_tool_execution("eval", {"code": "2"}, "2", is_error=False)
        for _ in range(40):
            ledger2.record_tool_execution(
                "mcp__desktop_actions", {"actions": []}, "ok", is_error=False
            )
        assert sess._consume_scoped_budget_wrapup_notice() is None
    finally:
        await sess.dispose()

    # 2. GUI-only session lacking both eval and bash -> NEVER emits hint!
    sess_gui_only = Session(
        model=MODEL,
        stream_fn=ForkableBudgetStream(lambda _r: _text_turn("ok")),
        tools=_make_workspace_tools(ws, include_eval=False, include_gui=True),
        transcript=Transcript(tmp_path / "t_gui_only"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        ledger_g = sess_gui_only._ensure_turn_artifact_ledger()
        for _ in range(40):
            ledger_g.record_tool_execution(
                "mcp__desktop_actions", {"actions": []}, "ok", is_error=False
            )
        assert sess_gui_only._consume_scoped_budget_wrapup_notice() is None
    finally:
        await sess_gui_only.dispose()

    # 3. End-to-end uncapped live loop: 37 GUI calls -> receives hint ONCE after call 35,
    #    ZERO caps/blocks, all 37 calls execute cleanly!
    gui_steps = 0
    seen_hints: list[tuple[int, dict[str, Any] | None]] = []

    def reply_e2e(req: ChatRequest) -> list[Any]:
        nonlocal gui_steps
        first_u = next(
            (m.text or "" for m in req.messages if getattr(m, "role", None) == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_u:
            return _tool_turn(
                "submit_verdict",
                {
                    "verdict": "PASS",
                    "summary": "37 UI actions ok",
                    "passing_checks": [],
                    "defects": [],
                },
                call_id="gui-h1-pass",
            )
        if "[role: visual_inspector]" in first_u:
            return _tool_turn(
                "submit_verdict",
                {"verdict": "PASS", "summary": "Visual ok", "defects": []},
                call_id="gui-h2-pass",
            )
        if req.purpose == "evidence_audit":
            return _text_turn('{"checked":["37 UI actions completed"],"verdict":"PASS","gaps":[]}')
        last_msg = req.messages[-1] if req.messages else None
        if last_msg is not None and "[Workflow hint: 35+ sequential UI actions" in (
            last_msg.text or ""
        ):
            seen_hints.append((gui_steps, last_msg.provider_payload))
        gui_steps += 1
        if gui_steps <= 37:
            return _tool_turn(
                "mcp__desktop_actions",
                {"actions": [{"type": "click", "x": 10 + gui_steps, "y": 10}]},
                call_id=f"gui-{gui_steps}",
            )
        return _text_turn("Completed all 37 UI steps.")

    sess_e2e = Session(
        model=MODEL,
        stream_fn=ForkableBudgetStream(reply_e2e),
        tools=_make_workspace_tools(ws, include_eval=True, include_gui=True),
        transcript=Transcript(tmp_path / "t_gui_e2e"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_e2e.set_completion_verification("auto", strategy="deterministic")
    try:
        await sess_e2e.prompt("Complete UI workflow.")
    finally:
        await sess_e2e.dispose()

    assert gui_steps == 38
    assert seen_hints == [(35, {RENDERED_INJECTION_KEY: True})]


# ---------------------------------------------------------------------------
# 5. Step 2.25 tightening & content preservation + Step 2.30 semantic check
# ---------------------------------------------------------------------------


def test_step225_budget_content_preservation_and_step230_semantic_prompt(tmp_path: Path) -> None:
    assert ARTIFACT_INTEGRITY_GATE_MAX_REQUESTS == 12
    assert INTEGRITY_GATE_BUDGET_MAX_REQUESTS == 16

    # Budget matrix (Gen 21B): normal=12, 3-4 wiped=14, 5+ wiped or >=2 structural=16.
    assert (
        compute_step225_repair_budget(
            [IntegrityFinding(code="PYTHON_SYNTAX_ERROR", severity="error", path="a.py")]
        )
        == 12
    )
    assert (
        compute_step225_repair_budget(
            [
                IntegrityFinding(
                    code="PPTX_TEMPLATE_WIPED", severity="error", path="d.pptx", affected_count=2
                )
            ]
        )
        == 12
    )
    assert (
        compute_step225_repair_budget(
            [
                IntegrityFinding(
                    code="PPTX_TEMPLATE_WIPED", severity="error", path="d.pptx", affected_count=3
                )
            ]
        )
        == 14
    )
    assert (
        compute_step225_repair_budget(
            [
                IntegrityFinding(
                    code="PPTX_TEMPLATE_WIPED", severity="error", path="d.pptx", affected_count=4
                )
            ]
        )
        == 14
    )
    assert (
        compute_step225_repair_budget(
            [
                IntegrityFinding(
                    code="PPTX_TEMPLATE_WIPED", severity="error", path="d.pptx", affected_count=5
                )
            ]
        )
        == 16
    )
    assert (
        compute_step225_repair_budget(
            [
                IntegrityFinding(code="PPTX_CHART_DROPPED", severity="error", path="d.pptx"),
                IntegrityFinding(code="XLSX_CHART_DROPPED", severity="error", path="m.xlsx"),
            ]
        )
        == 16
    )

    # Step 2.25 gate prompt includes batching & post-restoration content preservation.
    gate_prompt = _build_artifact_integrity_gate_prompt(
        [
            IntegrityFinding(
                code="PPTX_TEMPLATE_WIPED",
                severity="error",
                path="deck.pptx",
                message="Template wiped",
            )
        ]
    )
    assert "one concise script/batch" in gate_prompt
    assert "no stale template values reverted" in gate_prompt

    # PPTX_TEMPLATE_WIPED findings (both Rule 1a count-drop and Rule 1a-rebuild ID-wipe)
    # include the content-preservation remediation guidance.
    def _shape_xml(sid: int, name: str, text: str) -> str:
        return (
            "<p:sp>"
            f'<p:nvSpPr><p:cNvPr id="{sid}" name="{name}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            "<p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>"
            f"<a:p><a:r><a:t>{text}</a:t></a:r></a:p>"
            "</p:txBody></p:sp>"
        )

    def _write_pptx(path: Path, slides: Sequence[str]) -> None:
        sld_ids = "".join(
            f'<p:sldId id="{256 + i}" r:id="rId{i}"/>' for i in range(1, len(slides) + 1)
        )
        rels = "".join(
            f'<Relationship Id="rId{i}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
            f'Target="slides/slide{i}.xml"/>'
            for i in range(1, len(slides) + 1)
        )
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr(
                "ppt/presentation.xml",
                '<?xml version="1.0" encoding="UTF-8"?>'
                "<p:presentation "
                'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                f"<p:sldIdLst>{sld_ids}</p:sldIdLst></p:presentation>",
            )
            zf.writestr(
                "ppt/_rels/presentation.xml.rels",
                '<?xml version="1.0" encoding="UTF-8"?>'
                "<Relationships "
                'xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                f"{rels}</Relationships>",
            )
            for idx, body in enumerate(slides, start=1):
                zf.writestr(
                    f"ppt/slides/slide{idx}.xml",
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                    f"<p:cSld><p:spTree>{body}</p:spTree></p:cSld></p:sld>",
                )

    deck = tmp_path / "deck.pptx"
    rich_slide = "".join(_shape_xml(i + 2, f"Card{i}", f"Metric {i}") for i in range(6))
    _write_pptx(deck, [rich_slide] * 4)
    pre_fp = capture_structural_fingerprint(deck)
    assert pre_fp is not None

    # Rule 1a (count drop)
    wiped_slide = _shape_xml(2, "Blank", "Wiped")
    _write_pptx(deck, [wiped_slide] * 4)
    findings_drop = check_structural_preservation(deck, pre_fp)
    assert any(
        f.code == "PPTX_TEMPLATE_WIPED"
        and "one concise script/batch" in f.remediation_hint
        and "no stale template values reverted" in f.remediation_hint
        for f in findings_drop
    )

    # Rule 1a-rebuild (same shape count, completely new shape IDs/names)
    rebuilt_slide = "".join(_shape_xml(i + 90, f"Redrawn{i}", f"New {i}") for i in range(6))
    _write_pptx(deck, [rebuilt_slide] * 4)
    findings_rebuild = check_structural_preservation(deck, pre_fp)
    assert any(
        f.code == "PPTX_TEMPLATE_WIPED"
        and "one concise script/batch" in f.remediation_hint
        and "no stale template values reverted" in f.remediation_hint
        for f in findings_rebuild
    )

    # Step 2.30 visual inspection prompt includes semantic correspondence.
    vis_prompt = _build_visual_inspection_gate_prompt(["Desktop/comic.png"])
    assert (
        "semantic correspondence (every label, callout, arrow, and legend points to "
        "the right entity/speaker/series)"
    ) in vis_prompt
