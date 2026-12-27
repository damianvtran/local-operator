"""Gen 35 architecture tests: WEV clean-skip, adaptive budget, surrender & $0 preflight."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import pytest
from PIL import Image

from local_operator.evaluation.guest_worker import (
    GuestWorkerConfig,
    build_kickoff_prompt,
)
from local_operator.harness import artifact_integrity as ai
from local_operator.harness import artifact_ledger as al
from local_operator.harness import completion_gate as cg
from local_operator.harness import verifier_preview as vp
from local_operator.harness.request_admission import ScopedRequestBudget
from local_operator.harness.types import (
    AgentTool,
    ChatRequest,
    Message,
    StreamEndEvent,
    StreamEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    StreamUsageEvent,
    TextContent,
    ToolResult,
    Usage,
)
from local_operator.model.configure import ModelSpec
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.tools.eval import build_eval_tool

REPO_ROOT = Path(__file__).resolve().parents[2]

TEXT_MODEL = ModelSpec(
    provider="test",
    model_id="test-text",
    context_window=128_000,
    supports_images=False,
    supports_prompt_cache=True,
)
VISION_MODEL = ModelSpec(
    provider="anthropic",
    model_id="claude-sonnet-5-5",
    context_window=1_000_000,
    supports_images=True,
    supports_prompt_cache=True,
)


def _text_turn(text: str) -> list[StreamEvent]:
    usage = Usage(
        input_tokens=800,
        output_tokens=60,
        context_tokens=860,
        usd_cost=0.002,
        provider="anthropic",
        model_id="claude-sonnet-5-5",
    )
    return [
        StreamTextDelta(delta=text),
        StreamUsageEvent(usage=usage),
        StreamEndEvent(stop_reason="stop", usage=usage),
    ]


def _tool_turn(name: str, args: dict[str, Any], *, call_id: str) -> list[StreamEvent]:
    usage = Usage(
        input_tokens=800,
        output_tokens=80,
        context_tokens=880,
        usd_cost=0.002,
        provider="anthropic",
        model_id="claude-sonnet-5-5",
    )
    return [
        StreamToolCallDelta(index=0, id=call_id, name=name, argument_delta=json.dumps(args)),
        StreamUsageEvent(usage=usage),
        StreamEndEvent(stop_reason="toolUse", usage=usage),
    ]


class _ForkableStream:
    """Minimal stream implementing SessionStreamFn's scoped-budget admission contract."""

    def __init__(self, handler: Callable[[ChatRequest], list[StreamEvent]]) -> None:
        self._handler = handler
        self._scoped_request_budgets: list[ScopedRequestBudget] = []
        self._req_count = 0

    def install_scoped_request_budget(self, budget: ScopedRequestBudget) -> Callable[[], None]:
        self._scoped_request_budgets.append(budget)
        active = True

        def uninstall() -> None:
            nonlocal active
            if active:
                active = False
                try:
                    self._scoped_request_budgets.remove(budget)
                except ValueError:
                    pass

        return uninstall

    async def __call__(self, req: ChatRequest, _signal: Any = None) -> AsyncIterator[StreamEvent]:
        self._req_count += 1
        req_id = f"req-{self._req_count}"
        finishes: list[Callable[[], None]] = []
        rollbacks: list[Callable[[], None]] = []
        try:
            for budget in tuple(self._scoped_request_budgets):
                finish, rollback = budget.admit(req_id)
                finishes.append(finish)
                rollbacks.append(rollback)
        except BaseException:
            for rb in reversed(rollbacks):
                rb()
            raise
        try:
            for ev in self._handler(req):
                yield ev
        finally:
            for fin in reversed(finishes):
                fin()


def _make_png(w: int = 800, h: int = 450, color: tuple[int, int, int] = (30, 80, 160)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_workspace_tools(ws: Path) -> list[AgentTool]:
    async def _write(
        cid: str,
        args: dict[str, Any],
        _sig: Any = None,
        _on_upd: Any = None,
        _ctx: Any = None,
    ) -> ToolResult:
        rel = str(args["path"])
        p = Path(rel) if Path(rel).is_absolute() else (ws / rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(args.get("content", "")), encoding="utf-8")
        return ToolResult(
            tool_call_id=cid,
            content=[TextContent(text=f"wrote {rel}")],
            details={"path": str(p)},
        )

    async def _read(
        cid: str,
        args: dict[str, Any],
        _sig: Any = None,
        _on_upd: Any = None,
        _ctx: Any = None,
    ) -> ToolResult:
        rel = str(args["path"])
        p = Path(rel) if Path(rel).is_absolute() else (ws / rel)
        txt = p.read_text(encoding="utf-8") if p.is_file() else ""
        return ToolResult(
            tool_call_id=cid,
            content=[TextContent(text=txt)],
            details={"path": str(p)},
        )

    async def _bash(
        cid: str,
        args: dict[str, Any],
        _sig: Any = None,
        _on_upd: Any = None,
        _ctx: Any = None,
    ) -> ToolResult:
        return ToolResult(
            tool_call_id=cid,
            content=[TextContent(text="exit 0\n" + str(args.get("command", "")))],
            details={"exit_code": 0},
        )

    return [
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
            name="bash",
            label="Bash",
            description="Run shell",
            parameters={
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
            execute=_bash,
        ),
    ]


def _make_pptx_multi(
    path: Path,
    slide_texts: list[str],
    *,
    chart_xml_by_slide: dict[int, str] | None = None,
) -> Path:
    """Create a valid multi-slide .pptx archive with optional linked chart XML per slide."""
    chart_map = chart_xml_by_slide or {}
    sld_ids: list[str] = []
    pres_rels: list[str] = []
    for idx in range(1, len(slide_texts) + 1):
        rid = f"rId{idx}"
        sld_ids.append(f'<p:sldId id="{255 + idx}" r:id="{rid}"/>')
        pres_rels.append(
            f'<Relationship Id="{rid}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
            f'Target="slides/slide{idx}.xml"/>'
        )
    pres_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<p:sldIdLst>{''.join(sld_ids)}</p:sldIdLst>"
        "</p:presentation>"
    )
    pres_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{''.join(pres_rels)}"
        "</Relationships>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types/>')
        zf.writestr("ppt/presentation.xml", pres_xml)
        zf.writestr("ppt/_rels/presentation.xml.rels", pres_rels_xml)
        for idx, text in enumerate(slide_texts, start=1):
            zf.writestr(
                f"ppt/slides/slide{idx}.xml",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                f"<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>{text}</a:t></a:r></a:p>"
                "</p:txBody></p:sp></p:spTree></p:cSld></p:sld>",
            )
            if idx in chart_map:
                rel_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
                chart_type = (
                    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart"
                )
                zf.writestr(
                    f"ppt/slides/_rels/slide{idx}.xml.rels",
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    f'<Relationships xmlns="{rel_ns}">'
                    f'<Relationship Id="rIdChart1" Type="{chart_type}" '
                    f'Target="../charts/chart{idx}.xml"/>'
                    "</Relationships>",
                )
                zf.writestr(f"ppt/charts/chart{idx}.xml", chart_map[idx])
    return path


# ---------------------------------------------------------------------------
# Pillar 1: Persistent eval restored + kickoff single-pass & todo diet
# ---------------------------------------------------------------------------


def test_gen35_p1_eval_description_reverted_and_kickoff_diet(tmp_path: Path) -> None:
    desc = build_eval_tool().description
    assert len(desc) == 500
    assert len(desc) <= 505
    assert "variables, imports, and helpers persist across calls" in desc
    assert "omit comments/re-imports/temp scripts" in desc
    assert "scratchpad" not in desc
    assert "<=30" not in desc

    for cv_mode in ("auto", "off"):
        cfg = GuestWorkerConfig(
            instruction="Compute summary stats and write report.md.",
            provider="openai",
            model="gpt-6.2-sol",
            output_dir=str(tmp_path / f"out_{cv_mode}"),
            config_dir=str(tmp_path / f"cfg_{cv_mode}"),
            cwd=str(tmp_path),
            completion_verification=cv_mode,
        )
        kickoff = build_kickoff_prompt(cfg)
        bullets = [ln for ln in kickoff.splitlines() if ln.startswith("- **")]
        assert len(bullets) == 4
        assert sum(len(b.split()) for b in bullets) <= 360
        assert len(kickoff) < 3_300
        assert "concise, single-pass, and guard lookups against exceptions" in kickoff
        assert "define reusable helpers once in the persistent `eval` kernel" in kickoff
        assert "reserving `write`/`edit` for real workspace deliverables" in kickoff
        assert "single non-looping `eval`" in kickoff
        assert "Skip `todo` unless >=8 stages" in kickoff
        assert "zero unrequested exclusions/filters/edits" in kickoff
        assert "judge checklist/review items atomically by literal wording" in kickoff
        assert "patch errors via `edit`" not in kickoff


# ---------------------------------------------------------------------------
# Pillar 2.1: allow_fast_exit Clean-Skip (0 extra LLM calls)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen35_p2_allow_fast_exit_clean_skip_zero_llm_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws_clean"
    ws.mkdir()
    calls = 0

    def _handler(_req: ChatRequest) -> list[StreamEvent]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _tool_turn("write", {"path": "out.txt", "content": "hello\n"}, call_id="c1")
        if calls == 2:
            return _tool_turn("read", {"path": "out.txt"}, call_id="c2")
        if calls == 3:
            return _tool_turn("read", {"path": "out.txt"}, call_id="c3")
        return _text_turn("Updated out.txt cleanly.")

    sess = Session(
        model=TEXT_MODEL,
        stream_fn=_ForkableStream(_handler),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_clean"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess.set_completion_verification("auto")
    try:
        await sess.prompt("Write hello to out.txt.")
    finally:
        await sess.dispose()

    # Exactly 4 calls: write + 2 reads + final answer -> 0 WEV LLM calls!
    assert calls == 4
    tel = sess.completion_verification_telemetry
    assert tel["warm_evidence_verify_ran"] is True
    assert tel["warm_evidence_verify_fast_exit"] is True
    assert tel["warm_verify_requests"] == 0
    assert tel["warm_verify_tool_calls"] == 0
    assert sess._turn_warm_evidence_verify_triggered is True
    assert sess._turn_visual_gate_attempted is False
    assert sess._turn_skipped_verification_attempted is False

    # Any host anomaly (including xml_consistency_notes, cad_analytic_digests,
    # changed_slide_notes) flips allow_fast_exit=False and runs WEV!
    for anomaly_field, anomaly_val in (
        ("xml_consistency_notes", ("proj.mlt: 1 <filter> omits sibling property 'ns:filter'",)),
        ("cad_analytic_digests", ("part.step: solids=1, bbox=[80.0, 50.0, 25.0]",)),
        ("changed_slide_notes", ("deck.pptx: changed slides/pages vs baseline: [2]",)),
    ):
        ws_a = tmp_path / f"ws_{anomaly_field}"
        ws_a.mkdir()
        target_png = ws_a / "figure.png"
        target_png.write_bytes(_make_png())
        sess_a = Session(
            model=VISION_MODEL,
            stream_fn=_ForkableStream(lambda _r: _text_turn("Done.")),
            tools=_make_workspace_tools(ws_a),
            transcript=Transcript(tmp_path / f"t_{anomaly_field}"),
            cwd=str(ws_a),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        sess_a.set_completion_verification("auto")
        try:
            ledger_a = sess_a._ensure_turn_artifact_ledger()
            ledger_a.record_tool_execution(
                "write", {"path": "figure.png"}, "ok", details={"path": str(target_png)}
            )
            ledger_a.record_tool_execution(
                "read", {"path": "figure.png"}, "ok", has_image_content=True
            )
            ledger_a.record_tool_execution("read", {"path": "figure.png"}, "ok")
            assert ledger_a.post_last_mutation_read_checks == 2
            sess_a._turn_executed_tool_calls = 4
            sess_a._context.messages.extend(
                [Message.user("Update figure.png"), Message.assistant("Done.")]
            )

            async def _fake_preflight(*_a: Any, **_kw: Any) -> vp.HostPreflightBundle:
                kwargs: dict[str, Any] = {
                    "manifest_path": None,
                    "browser_snapshot_path": None,
                    "browser_summary": "",
                    "digest_text": "",
                    "initial_images": (),
                    "initial_image_labels": (),
                    "hard_preflight_failures": (),
                    anomaly_field: anomaly_val,
                }
                return vp.HostPreflightBundle(**kwargs)

            monkeypatch.setattr(vp, "pre_capture_verifier_artifacts", _fake_preflight)
            msgs = await sess_a._warm_evidence_verify_continuation()
            assert len(msgs) == 1, f"{anomaly_field} must disable clean-skip"
            assert isinstance(msgs[0], Message)
            assert sess_a._turn_warm_evidence_verify_allow_fast_exit is False
            assert sess_a._turn_warm_evidence_verify_budget.max_requests == (
                cg.WARM_EVIDENCE_VERIFY_BUDGET_REQUESTS
            )
            assert anomaly_val[0] in (msgs[0].text or "")
        finally:
            await sess_a.dispose()


# ---------------------------------------------------------------------------
# Pillar 2.2: Adaptive WEV Budget (4 -> 8) + Refusal Copy + #5622 Safety
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen35_p2_adaptive_wev_budget_and_uncapped_safety(tmp_path: Path) -> None:
    assert cg.WARM_EVIDENCE_VERIFY_CLEAN_INITIAL_BUDGET == 4
    assert cg.WARM_EVIDENCE_VERIFY_ADAPTIVE_EXTENSION == 4
    assert cg.WARM_EVIDENCE_VERIFY_ADAPTIVE_MAX_CAP == 8

    # 1. Dedicated WEV refusal copy & _wrapup_notice_sent reset inside grant_repair_progress_grace.
    b = ScopedRequestBudget(4, scope="warm-evidence-verify", enforced=True)
    b.admit("r1")
    assert b.consume_wrapup_notice() is not None
    assert b._wrapup_notice_sent is True
    assert b.grant_repair_progress_grace(4, max_cap=8) == 4
    assert b.max_requests == 8
    assert b._wrapup_notice_sent is False  # Re-armed for extended budget!

    b_ref = ScopedRequestBudget(4, scope="warm-evidence-verify", enforced=True)
    for idx in range(3):
        b_ref.admit(f"req-{idx}")
    refusal = b_ref.tool_refusal_message()
    assert refusal is not None
    assert "Final verification request budget reached" in refusal
    assert "Subagent request budget reached" not in refusal

    # 2. Capped clean-evidence WEV (PLR == 1): read-only spin stays capped at 4!
    ws_cap = tmp_path / "ws_cap"
    ws_cap.mkdir()
    step = 0
    seen_refusal = ""

    def _spin_handler(req: ChatRequest) -> list[StreamEvent]:
        nonlocal step, seen_refusal
        step += 1
        for msg in req.messages:
            if msg.role == "tool" and "Final verification request budget reached" in (
                msg.text or ""
            ):
                seen_refusal = msg.text or ""
        if step == 1:
            return _tool_turn("read", {"path": "data.txt"}, call_id="s1")
        if step == 2:
            return _tool_turn("write", {"path": "data.txt", "content": "v1\n"}, call_id="s2")
        if step == 3:
            return _tool_turn("read", {"path": "data.txt"}, call_id="s3")
        if step == 4:
            return _text_turn("Updated data.txt.")
        # Inside WEV: try read-only checks repeatedly until refusal forces closing reply.
        if not seen_refusal and step <= 8:
            return _tool_turn("read", {"path": "data.txt"}, call_id=f"wev-r{step}")
        return _text_turn("Verified data.txt passed with no changes.")

    sess_cap = Session(
        model=TEXT_MODEL,
        stream_fn=_ForkableStream(_spin_handler),
        tools=_make_workspace_tools(ws_cap),
        transcript=Transcript(tmp_path / "t_cap"),
        cwd=str(ws_cap),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_cap.set_completion_verification("auto")
    # Explicitly cap run so budget.enforced == True.
    sess_cap.set_completion_verification_context(remaining_wall_s_provider=lambda: 600.0)
    try:
        await sess_cap.prompt("Write v1 to data.txt.")
    finally:
        await sess_cap.dispose()

    assert seen_refusal != ""
    assert "Final verification request budget reached (3 of 4 requests used)" in seen_refusal
    assert sess_cap.completion_verification_telemetry["warm_verify_requests"] == 4

    # 3. Capped clean-evidence WEV: genuine workspace edit during WEV extends 4 -> 8!
    ws_ext = tmp_path / "ws_ext"
    ws_ext.mkdir()
    step_e = 0
    max_reqs_seen: list[int] = []

    def _ext_handler(_req: ChatRequest) -> list[StreamEvent]:
        nonlocal step_e
        step_e += 1
        if sess_ext._turn_warm_evidence_verify_budget is not None:
            max_reqs_seen.append(sess_ext._turn_warm_evidence_verify_budget.max_requests)
        if step_e == 1:
            return _tool_turn("read", {"path": "data.txt"}, call_id="e1")
        if step_e == 2:
            return _tool_turn("write", {"path": "data.txt", "content": "bug\n"}, call_id="e2")
        if step_e == 3:
            return _tool_turn("read", {"path": "data.txt"}, call_id="e3")
        if step_e == 4:
            return _text_turn("Done.")
        if step_e == 5:
            # WEV Request 1: read-only check (still max_requests == 4).
            return _tool_turn("read", {"path": "data.txt"}, call_id="e5")
        if step_e == 6:
            # WEV Request 2: real workspace fix -> triggers adaptive extension 4 -> 8!
            return _tool_turn("write", {"path": "data.txt", "content": "fixed\n"}, call_id="e6")
        if step_e == 7:
            # WEV Request 3: tools still allowed because budget extended to 8!
            return _tool_turn("read", {"path": "data.txt"}, call_id="e7")
        return _text_turn("Fixed data.txt and verified.")

    sess_ext = Session(
        model=TEXT_MODEL,
        stream_fn=_ForkableStream(_ext_handler),
        tools=_make_workspace_tools(ws_ext),
        transcript=Transcript(tmp_path / "t_ext"),
        cwd=str(ws_ext),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_ext.set_completion_verification("auto")
    sess_ext.set_completion_verification_context(remaining_wall_s_provider=lambda: 600.0)
    try:
        await sess_ext.prompt("Fix data.txt.")
    finally:
        await sess_ext.dispose()

    assert 4 in max_reqs_seen
    assert 8 in max_reqs_seen
    assert (ws_ext / "data.txt").read_text(encoding="utf-8") == "fixed\n"

    # 4. Capped clean-evidence WEV: 0-tool rubber-stamp on Request 1 still triggers 1-shot nudge!
    ws_rub = tmp_path / "ws_rub"
    ws_rub.mkdir()
    step_r = 0

    def _rub_handler(_req: ChatRequest) -> list[StreamEvent]:
        nonlocal step_r
        step_r += 1
        if step_r == 1:
            return _tool_turn("read", {"path": "a.txt"}, call_id="r1")
        if step_r == 2:
            return _tool_turn("write", {"path": "a.txt", "content": "x\n"}, call_id="r2")
        if step_r == 3:
            return _tool_turn("read", {"path": "a.txt"}, call_id="r3")
        if step_r == 4:
            return _text_turn("Done.")
        if step_r == 5:
            # Rubber-stamp WEV Request 1 with 0 tools.
            return _text_turn("Everything looks fine.")
        if step_r == 6:
            return _tool_turn("read", {"path": "a.txt"}, call_id="r6")
        return _text_turn("Verified a.txt on disk.")

    sess_rub = Session(
        model=TEXT_MODEL,
        stream_fn=_ForkableStream(_rub_handler),
        tools=_make_workspace_tools(ws_rub),
        transcript=Transcript(tmp_path / "t_rub"),
        cwd=str(ws_rub),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_rub.set_completion_verification("auto")
    sess_rub.set_completion_verification_context(remaining_wall_s_provider=lambda: 600.0)
    try:
        await sess_rub.prompt("Write a.txt.")
    finally:
        await sess_rub.dispose()

    assert sess_rub.completion_verification_telemetry["warm_verify_nudge_sent"] is True

    # 5. #5622 Uncapped session: budget.enforced == False -> tools are NEVER refused!
    b_uncapped = ScopedRequestBudget(4, scope="warm-evidence-verify", enforced=False)
    for idx in range(12):
        b_uncapped.admit(f"u-{idx}")
    assert b_uncapped.reserve_final_handoff_reached() is False
    assert b_uncapped.tool_refusal_message() is None
    assert b_uncapped.grant_repair_progress_grace(4, max_cap=8) == 0


# ---------------------------------------------------------------------------
# Pillar 2.3: Artifact Ledger 5 False-Reset Fixes (B1-B5)
# ---------------------------------------------------------------------------


def test_gen35_p2_artifact_ledger_five_false_reset_fixes(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (ws / "deliverable.txt").write_text("v1\n", encoding="utf-8")

    # Helper to create a ledger after 1 workspace write + 2 reads (PLR == 2).
    def _fresh_verified_ledger() -> al.ExecutionArtifactLedger:
        led = al.ExecutionArtifactLedger(cwd=ws, scratchpad_dir=scratch)
        led.record_tool_execution(
            "write",
            {"path": "deliverable.txt"},
            "ok",
            details={"path": str(ws / "deliverable.txt")},
        )
        led.record_tool_execution("read", {"path": "deliverable.txt"}, "v1")
        led.record_tool_execution("read", {"path": "deliverable.txt"}, "v1")
        assert led.post_last_mutation_read_checks == 2
        return led

    # --- B1: Scratchpad & non-prompt /tmp write/edit preserve PLR; prompt /tmp resets ---
    led1 = _fresh_verified_ledger()
    seq_before = led1.last_mutation_seq
    led1.record_tool_execution(
        "write",
        {"path": str(scratch / "helper.py")},
        "ok",
        details={"path": str(scratch / "helper.py")},
    )
    assert led1.post_last_mutation_read_checks == 2
    assert led1.last_mutation_seq == seq_before

    non_prompt_tmp = tmp_path / "scratch_other.json"
    led1.record_tool_execution(
        "edit",
        {"path": str(non_prompt_tmp)},
        "ok",
        details={"path": str(non_prompt_tmp)},
        prompt_paths=(),
    )
    assert led1.post_last_mutation_read_checks == 2

    # Explicit prompt-requested temp deliverable MUST still reset PLR!
    prompt_tmp = tmp_path / "requested_report.txt"
    led1.record_tool_execution(
        "write",
        {"path": str(prompt_tmp)},
        "ok",
        details={"path": str(prompt_tmp)},
        prompt_paths=(str(prompt_tmp),),
    )
    assert led1.post_last_mutation_read_checks == 0
    assert led1.last_mutation_seq > seq_before

    # --- B2: Preceding cd + $LOCAL_OPERATOR_SCRATCHPAD / $TMPDIR expansion ---
    assert al._is_inspectable_python_or_status_bash(
        'cd "$LOCAL_OPERATOR_SCRATCHPAD" && python3 -c "print(1)" > rel.json',
        cwd=ws,
        scratchpad_dir=scratch,
    )
    assert al._is_inspectable_python_or_status_bash(
        'cd "$TMPDIR" && ls > listing.txt',
        cwd=ws,
        scratchpad_dir=scratch,
    )
    # Pytest tmp_path workspace protection MUST hold: writing inside ws fails closed!
    assert not al._is_inspectable_python_or_status_bash(
        f'cd "{ws}" && echo hi > deliverable.txt',
        cwd=ws,
        scratchpad_dir=scratch,
    )
    assert not al._is_temp_or_scratchpad_path(
        "deliverable.txt", cwd=ws, base_cwd=ws, scratchpad_dir=scratch
    )
    # Full ledger execution: cd "$LOCAL_OPERATOR_SCRATCHPAD" && wmctrl -l > win.txt
    # must resolve win.txt inside scratchpad (not workspace), preserving & incrementing PLR!
    deliv_path = ws / "deliverable.txt"
    led_cd = al.ExecutionArtifactLedger(cwd=ws, scratchpad_dir=scratch)
    led_cd.record_tool_execution(
        "write", {"path": str(deliv_path)}, "ok", details={"path": str(deliv_path)}
    )
    led_cd.record_tool_execution(
        "read", {"path": str(deliv_path)}, "ok", details={"path": str(deliv_path)}
    )
    st_out = deliv_path.stat()
    st_ws = ws.stat()
    led_cd.record_tool_execution(
        "bash",
        {"command": 'cd "$LOCAL_OPERATOR_SCRATCHPAD" && wmctrl -l > win.txt'},
        "ok",
        pre_step_stats={str(deliv_path.resolve()): (st_out.st_mtime_ns, st_out.st_size)},
        pre_step_dir_mtimes={str(ws.resolve()): st_ws.st_mtime_ns},
    )
    assert led_cd.post_last_mutation_read_checks == 2
    assert all(
        not (Path(p).name == "win.txt" and Path(p).resolve().is_relative_to(ws.resolve()))
        for p in led_cd.mutated_files
    )

    # --- B3: Recursive quote-aware read-only $(...) command substitution ---
    for ok_sub_cmd in (
        "xprop -id $(xdotool getactivewindow)",
        "xdotool getwindowname $(xdotool getactivewindow)",
        "xdotool getwindowgeometry --shell $(xdotool getactivewindow)",
        "echo $(ls)",
    ):
        assert al._is_verification_shell_command(
            ok_sub_cmd, cwd=ws, scratchpad_dir=scratch
        ), f"Expected allowlisted $(...) command to pass: {ok_sub_cmd}"
        assert al._is_inspectable_python_or_status_bash(
            ok_sub_cmd, cwd=ws, scratchpad_dir=scratch
        ), f"Expected allowlisted $(...) command to be inspectable: {ok_sub_cmd}"

    # Mutating / backtick / arithmetic / placeholder-injection substitutions MUST fail closed!
    for bad_sub_cmd in (
        "echo $(rm -rf /)",
        "cat $(curl -X POST http://127.0.0.1:8000)",
        "echo `ls`",
        'cd /tmp && rm -f $(echo "deliverable.txt")',
        'python3 -c "$(cat /tmp/mutate.py)"',
        'awk "$(cat /tmp/mut.awk)" f',
        "sed $(echo -i) 's/a/b/' f",
        "find . $(echo -delete)",
        "curl $(echo -XPOST) http://x",
        "curl $(echo -o) out.pdf http://x",
        "git ls-remote $(echo --upload-pack=pwn) origin",
        "xprop $(echo -set) _NET_WM_NAME x",
        "xprop -name -id $(echo -set)",
        "xdotool getactivewindow $(echo windowkill)",
        "ruff check $(echo --fix) .",
        "exiftool $(echo -Artist=x) a.jpg",
        "python3 <<EOF\n$(cat /tmp/mutate.py)\nEOF",
        'VAR=$(echo -i) && sed "$VAR" "s/a/b/" f',
    ):
        assert not al._is_verification_shell_command(
            bad_sub_cmd, cwd=ws, scratchpad_dir=scratch
        ), f"Expected $(...) bypass to fail verification: {bad_sub_cmd}"
        assert not al._is_inspectable_python_or_status_bash(
            bad_sub_cmd, cwd=ws, scratchpad_dir=scratch
        ), f"Expected $(...) bypass to fail inspectable: {bad_sub_cmd}"

    # --- B4: Guarded git ls-remote, wmctrl, xprop, xdotool, fc-*, temp-only rm ---
    for ok_cmd in (
        "git ls-remote origin",
        "wmctrl -l",
        "wmctrl -lpGx",
        "xprop -root _NET_ACTIVE_WINDOW",
        "xdotool getactivewindow",
        "xdotool search --onlyvisible --name Browser",
        "fc-list : family",
        "fc-match sans",
    ):
        assert al._is_verification_shell_command(
            ok_cmd, cwd=ws, scratchpad_dir=scratch
        ), f"Expected read-only/temp-verify command to pass: {ok_cmd}"

    # Temp-only rm is neutral cleanup: never mints verification credit alone, passes
    # alongside a real verification segment, and preserves PLR without incrementing.
    for ok_rm_cmd in (
        'rm -f "$LOCAL_OPERATOR_SCRATCHPAD/preview.png"',
        'rm -f "$LOCAL_OPERATOR_SCRATCHPAD"/*.png',
        f"rm -f {tmp_path}/tmp_preview_123.png",
    ):
        assert al._is_temp_only_rm_cleanup_command(
            ok_rm_cmd, cwd=ws, scratchpad_dir=scratch
        ), f"Expected temp-only rm cleanup to be recognized: {ok_rm_cmd}"
        assert not al._is_verification_shell_command(
            ok_rm_cmd, cwd=ws, scratchpad_dir=scratch
        ), f"Standalone rm must not count as verification: {ok_rm_cmd}"
        assert not al._is_inspectable_python_or_status_bash(
            ok_rm_cmd, cwd=ws, scratchpad_dir=scratch
        ), f"Standalone rm must not count as inspectable: {ok_rm_cmd}"
        assert al._is_verification_shell_command(
            f"{ok_rm_cmd} && ls -la deliverable.txt", cwd=ws, scratchpad_dir=scratch
        ), f"Temp-only rm paired with real verification must pass: {ok_rm_cmd}"

    for bad_cmd in (
        "git ls-remote --upload-pack=evil origin",
        "git ls-remote -u evil origin",
        "wmctrl -c WindowTitle",
        "wmctrl -a WindowTitle",
        "xprop -set _FOO bar",
        "xprop -remove _FOO",
        "xdotool search --name Browser windowactivate",
        "xdotool getactivewindow click 1",
        "xdotool key Return",
        "node script.js",
        "rm -f deliverable.txt",
        f"rm -f {ws}/deliverable.txt",
        f"rm -rf {scratch}",
        "rm -rf /tmp",
        "rm -rf /tmp/*",
        f"rm -f {scratch}/../ws/*.txt",
        "cd /tmp/does_not_exist_99999; rm -rf important.txt",
    ):
        assert not al._is_verification_shell_command(
            bad_cmd, cwd=ws, scratchpad_dir=scratch
        ), f"Expected mutating/unsafe command to fail closed: {bad_cmd}"
        assert not al._is_inspectable_python_or_status_bash(
            bad_cmd, cwd=ws, scratchpad_dir=scratch
        ), f"Expected mutating/unsafe command to fail inspectable: {bad_cmd}"
        assert not al._is_temp_only_rm_cleanup_command(
            bad_cmd, cwd=ws, scratchpad_dir=scratch
        ), f"Expected unsafe command to fail temp-rm cleanup: {bad_cmd}"

    # Neutral rm ledger semantics: write -> rm /tmp/a -> rm /tmp/b keeps PLR == 0;
    # write -> read -> read -> rm /tmp/a preserves PLR == 2 without resetting!
    led_rm_zero = al.ExecutionArtifactLedger(cwd=ws, scratchpad_dir=scratch)
    led_rm_zero.record_tool_execution(
        "write",
        {"path": "deliverable.txt"},
        "ok",
        details={"path": str(ws / "deliverable.txt")},
    )
    led_rm_zero.record_tool_execution(
        "bash", {"command": f"rm -f {tmp_path}/tmp_a.bak"}, "exit 0", details={"exit_code": 0}
    )
    led_rm_zero.record_tool_execution(
        "bash", {"command": f"rm -f {tmp_path}/tmp_b.bak"}, "exit 0", details={"exit_code": 0}
    )
    assert led_rm_zero.post_last_mutation_read_checks == 0

    led_rm_keep = _fresh_verified_ledger()
    led_rm_keep.record_tool_execution(
        "bash", {"command": f"rm -f {tmp_path}/tmp_a.bak"}, "exit 0", details={"exit_code": 0}
    )
    assert led_rm_keep.post_last_mutation_read_checks == 2

    # Ancestor-of-cwd rm protection (direct ancestor AND matching glob prefix).
    nested_cwd = tmp_path / "project" / "subdir"
    nested_cwd.mkdir(parents=True)
    assert not al._is_temp_only_rm_args(
        ["-rf", str(tmp_path / "project")], cwd=nested_cwd, scratchpad_dir=scratch
    )
    assert not al._is_temp_only_rm_args(
        ["-rf", str(tmp_path / "proj*")], cwd=nested_cwd, scratchpad_dir=scratch
    )
    assert not al._is_temp_only_rm_cleanup_command(
        f"rm -rf {tmp_path}/project", cwd=nested_cwd, scratchpad_dir=scratch
    )
    assert not al._is_temp_only_rm_cleanup_command(
        f"rm -rf {tmp_path}/proj*", cwd=nested_cwd, scratchpad_dir=scratch
    )
    assert not al._is_temp_only_rm_cleanup_command(
        "cd /tmp/does_not_exist_99999; rm -rf important.txt",
        cwd=nested_cwd,
        scratchpad_dir=scratch,
    )

    # Trailing rm-only segment must NOT mint B5 +1 verification credit.
    assert not al._has_trailing_verification_segment(
        f"python3 build.py && rm -f {tmp_path}/intermediate.tmp",
        cwd=ws,
        scratchpad_dir=scratch,
    )

    # B2: libreoffice --outdir . after cd /tmp resolves under /tmp (apply_cwd=True)
    # and preserves PLR without phantom workspace ./deck.pdf; TMPDIR expands cleanly.
    deck_path = ws / "deck.pptx"
    deck_path.write_bytes(b"PK")
    soffice_cmd = f"cd /tmp && libreoffice --headless --convert-to pdf --outdir . {deck_path}"
    soffice_cands = al._extract_bash_path_candidates(soffice_cmd, cwd=ws, scratchpad_dir=scratch)
    tmp_resolved = Path("/tmp").resolve()
    assert (str(tmp_resolved / "deck.pdf"), True) in soffice_cands
    assert all(cand != "./deck.pdf" for cand, _w in soffice_cands)

    led_lo = al.ExecutionArtifactLedger(cwd=ws, scratchpad_dir=scratch)
    led_lo.record_tool_execution(
        "write", {"path": str(deck_path)}, "ok", details={"path": str(deck_path)}
    )
    led_lo.record_tool_execution(
        "read", {"path": str(deck_path)}, "ok", details={"path": str(deck_path)}
    )
    led_lo.record_tool_execution(
        "bash",
        {"command": soffice_cmd},
        "exit 0",
        details={"exit_code": 0},
    )
    assert led_lo.post_last_mutation_read_checks == 2
    assert all(
        not (Path(p).name == "deck.pdf" and Path(p).resolve().is_relative_to(ws.resolve()))
        for p in led_lo.mutated_files
    )

    tmpdir_cmd = f'libreoffice --headless --convert-to pdf --outdir "$TMPDIR" {deck_path}'
    tmpdir_cands = al._extract_bash_path_candidates(tmpdir_cmd, cwd=ws, scratchpad_dir=scratch)
    assert (os.path.join(tempfile.gettempdir(), "deck.pdf"), True) in tmpdir_cands

    # --- B4 subprocess: strictly output-free dynamic-arg bins & read-only git ---
    assert not al._eval_has_external_or_subprocess_mutation(
        "import subprocess\nsubprocess.run(['ffprobe', '-v', 'error', str(video_path)])\n",
        cwd=ws,
        scratchpad_dir=scratch,
    )
    assert not al._eval_has_external_or_subprocess_mutation(
        "import subprocess\nsubprocess.run(['git', 'diff', target_ref])\n",
        cwd=ws,
        scratchpad_dir=scratch,
    )
    assert not al._eval_has_external_or_subprocess_mutation(
        "import subprocess\nsubprocess.run(['git', 'diff', f'{base}..{head}'])\n",
        cwd=ws,
        scratchpad_dir=scratch,
    )
    assert al._eval_has_external_or_subprocess_mutation(
        "import subprocess\nsubprocess.run(['node', str(script_path)])\n",
        cwd=ws,
        scratchpad_dir=scratch,
    )
    assert al._eval_has_external_or_subprocess_mutation(
        "import subprocess\nsubprocess.run(['pdftotext', str(src_pdf), str(out_txt)])\n",
        cwd=ws,
        scratchpad_dir=scratch,
    )
    assert al._eval_has_external_or_subprocess_mutation(
        "import subprocess\nsubprocess.run(['git', 'diff', '-o', str(out_file), target_ref])\n",
        cwd=ws,
        scratchpad_dir=scratch,
    )
    for bad_git_fstr in (
        "import subprocess\nsubprocess.run(['git', 'diff', f'--output={out_p}', target_ref])\n",
        "import subprocess\nsubprocess.run(['git', 'diff', f'-o{out_p}', target_ref])\n",
        "import subprocess\nsubprocess.run(['git', 'diff', f'--exec={x}', target_ref])\n",
        "import subprocess\nsubprocess.run(['git', 'diff', f'--upload-pack={x}', target_ref])\n",
    ):
        assert al._eval_has_external_or_subprocess_mutation(
            bad_git_fstr, cwd=ws, scratchpad_dir=scratch
        ), f"Expected flag-prefixed JoinedStr git arg to fail closed: {bad_git_fstr}"

    # --- B5: Compound cmd && verify trailing credit capped at +1 ---
    led5 = al.ExecutionArtifactLedger(cwd=ws, scratchpad_dir=scratch)
    led5.record_tool_execution(
        "bash",
        {"command": "python3 build.py && ls -la && stat deliverable.txt"},
        "exit 0",
        details={"exit_code": 0},
    )
    assert led5.post_last_mutation_read_checks == 1  # Capped at +1!

    led5_trivial = al.ExecutionArtifactLedger(cwd=ws, scratchpad_dir=scratch)
    led5_trivial.record_tool_execution(
        "bash", {"command": "python3 build.py && echo done"}, "exit 0", details={"exit_code": 0}
    )
    assert led5_trivial.post_last_mutation_read_checks == 0

    led5_or = al.ExecutionArtifactLedger(cwd=ws, scratchpad_dir=scratch)
    led5_or.record_tool_execution(
        "bash", {"command": "python3 build.py || ls -la"}, "exit 0", details={"exit_code": 0}
    )
    assert led5_or.post_last_mutation_read_checks == 0

    led5_bg = al.ExecutionArtifactLedger(cwd=ws, scratchpad_dir=scratch)
    led5_bg.record_tool_execution(
        "bash", {"command": "python3 build.py & ls -la"}, "exit 0", details={"exit_code": 0}
    )
    assert led5_bg.post_last_mutation_read_checks == 0


# ---------------------------------------------------------------------------
# Pillar 3.1 & 3.3: Expanded Early-Surrender + Top-of-Prompt ACTION REQUIRED
# ---------------------------------------------------------------------------


def test_gen35_p3_early_surrender_and_action_required_prompt() -> None:
    positives = [
        "I did not pay.",
        "I didn't pay yet.",
        "I have not paid for the ticket.",
        "Did not checkout.",
        "No payment was made.",
        "No tickets were issued.",
        "Order #42 still shows Pending Payment.",
        "The order still shows **Pending Payment**.",
        "The booking remains Pending Confirmation.",
        'I haven\'t beaten "Final Boss".',
        "I haven't completed \"Stage 3\". I've stopped there.",
        "I don't think I can finish the remaining tasks.",
        "The roughest spot is the left sleeve seam. I left it as it is.",
        "A visible halo remains on the collar. Made no further edits.",
        "The visible seam on slide 3 was not fixed. I made no further edits.",
        "I fixed the header, but a visible seam remains on slide 3. I made no further edits.",
    ]
    for txt in positives:
        hits = cg.detect_early_surrender_admissions(
            txt, no_ask=True, remaining_wall_s=900.0, remaining_usd=5.0
        )
        assert hits, f"Expected early surrender match for: {txt}"

    negatives = [
        "No errors occurred.",
        "No orders remain Pending Payment.",
        "I did not place the order because no real payment should be charged.",
        "Checkout failed with HTTP 500 internal server error.",
        "The endpoint returned an empty API response.",
        "The pre-existing seam was visible. I left it as it is.",
        "Originally still pending payment, now confirmed.",
        "There are no remaining defects. I made no further edits.",
        "I fixed the visible seam on slide 3. I made no further edits.",
        "I resolved the minor mismatch in totals. Made no further edits.",
    ]
    for txt in negatives:
        hits = cg.detect_early_surrender_admissions(
            txt, no_ask=True, remaining_wall_s=900.0, remaining_usd=5.0
        )
        assert hits == [], f"Unexpected FP for: {txt} -> {hits}"

    # #5622 gates: interactive or uncapped or tight budget -> always []
    assert (
        cg.detect_early_surrender_admissions(
            "I did not pay.", no_ask=False, remaining_wall_s=900.0, remaining_usd=5.0
        )
        == []
    )
    assert (
        cg.detect_early_surrender_admissions(
            "I did not pay.", no_ask=True, remaining_wall_s=None, remaining_usd=5.0
        )
        == []
    )
    assert (
        cg.detect_early_surrender_admissions(
            "I did not pay.", no_ask=True, remaining_wall_s=599.0, remaining_usd=5.0
        )
        == []
    )
    assert (
        cg.detect_early_surrender_admissions(
            "I did not pay.", no_ask=True, remaining_wall_s=900.0, remaining_usd=1.99
        )
        == []
    )

    # Top-of-prompt ACTION REQUIRED placement + new $0 evidence sections + delta-only reply.
    prompt_adm = cg.build_warm_evidence_verify_prompt(
        mutated_entries=["order.json"],
        flagged_admissions=["I did not pay."],
        xml_consistency_notes=["proj.mlt: filter 'f1' omits sibling property 'ns:filter'"],
        cad_analytic_digests=["part.step: solids=1, bbox=[80.0, 50.0, 25.0]"],
        changed_slide_notes=["deck.pptx: changed slides/pages vs baseline: [2]"],
        allow_zero_tool_fast_exit=False,
    )
    idx_action = prompt_adm.find("ACTION REQUIRED — UNCOMPLETED WORK / ACKNOWLEDGED DEFECT:")
    idx_mutated = prompt_adm.find("Mutated deliverables:")
    assert 0 < idx_action < idx_mutated
    assert "XML sibling-property consistency note(s)" in prompt_adm
    assert "CAD B-Rep geometry digest" in prompt_adm
    assert "Changed slides/pages vs baseline" in prompt_adm
    assert "1-2 sentence delta only" in prompt_adm
    assert "never fail item A for a bug belonging to item B" in prompt_adm

    prompt_min = cg.build_warm_evidence_verify_prompt(
        mutated_entries=["out.xlsx"],
        structural_diff="- out.xlsx: added columns",
        allow_zero_tool_fast_exit=False,
    )
    assert len(prompt_min) <= 1_700


# ---------------------------------------------------------------------------
# Pillar 3.2: UNCOMMITTED_SCRATCHPAD_DELIVERABLE FP Fix vs True Positives
# ---------------------------------------------------------------------------


def test_gen35_p3_scratchpad_read_only_input_fp_fix_preserves_true_positives(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    raw_dir = ws / "raw_materials"
    raw_dir.mkdir(parents=True)
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    # Baseline untouched raw input asset.
    logo_in = raw_dir / "Logo.png"
    logo_in.write_bytes(_make_png(100, 100, (10, 20, 30)))
    base_time_s = time.time() - 60.0
    os.utime(logo_in, (base_time_s, base_time_s))
    turn_start_ns = int((base_time_s + 10.0) * 1_000_000_000)

    # Turn 5: intermediate resized preview extracted into scratchpad with same bare name.
    scratch_logo = scratch / "logo.png"
    scratch_logo.write_bytes(_make_png(50, 50, (200, 100, 50)))
    t_turn5_s = base_time_s + 20.0
    os.utime(scratch_logo, (t_turn5_s, t_turn5_s))

    # Turn 15: actual workspace deliverable written later.
    project_mlt = ws / "project.mlt"
    project_mlt.write_text("<mlt/>", encoding="utf-8")
    t_turn15_s = base_time_s + 40.0
    os.utime(project_mlt, (t_turn15_s, t_turn15_s))

    st_logo = logo_in.stat()
    baseline_stats = {str(logo_in): (st_logo.st_mtime_ns, st_logo.st_size)}

    # 1. FP eliminated via chronological subsumption + read-only input framing -> 0 findings!
    findings_fp = ai.check_uncommitted_scratchpad_deliverables(
        scratch,
        [project_mlt, logo_in],
        turn_start_ns=turn_start_ns,
        baseline_stats=baseline_stats,
        cwd=ws,
        request_text="Build project.mlt using raw_materials/Logo.png as a reference overlay.",
    )
    assert findings_fp == []

    # 2. True Positive A (t080): untouched target predictions.csv -> FIRES!
    ws_tp = tmp_path / "ws_tp"
    ws_tp.mkdir()
    scratch_tp = tmp_path / "scratch_tp"
    scratch_tp.mkdir()
    pred_ws = ws_tp / "predictions.csv"
    pred_ws.write_text("id,y\n1,0\n", encoding="utf-8")
    os.utime(pred_ws, (base_time_s, base_time_s))
    pred_sc = scratch_tp / "predictions.csv"
    pred_sc.write_text("id,y\n1,42\n", encoding="utf-8")
    os.utime(pred_sc, (t_turn15_s, t_turn15_s))
    st_p = pred_ws.stat()
    findings_tp1 = ai.check_uncommitted_scratchpad_deliverables(
        scratch_tp,
        [pred_ws],
        turn_start_ns=turn_start_ns,
        baseline_stats={str(pred_ws): (st_p.st_mtime_ns, st_p.st_size)},
        cwd=ws_tp,
        request_text="Update predictions.csv with final values.",
    )
    assert len(findings_tp1) == 1
    assert findings_tp1[0].code == "UNCOMMITTED_SCRATCHPAD_DELIVERABLE"

    # 3. True Positive B: earlier file + newer scratch predictions.csv + edit prompt -> FIRES!
    early_note = ws_tp / "notes.md"
    early_note.write_text("# log\n", encoding="utf-8")
    os.utime(early_note, (t_turn5_s, t_turn5_s))
    findings_tp2 = ai.check_uncommitted_scratchpad_deliverables(
        scratch_tp,
        [early_note, pred_ws],
        turn_start_ns=turn_start_ns,
        baseline_stats={str(pred_ws): (st_p.st_mtime_ns, st_p.st_size)},
        cwd=ws_tp,
        request_text="Update predictions.csv with final values.",
    )
    assert len(findings_tp2) == 1

    # 4. True Positive C: explicit_repair / guardrail block / repair-gate -> STILL FIRE!
    repaired_logo = scratch / "repaired_Logo.png"
    repaired_logo.write_bytes(_make_png(60, 60, (1, 2, 3)))
    os.utime(repaired_logo, (t_turn5_s, t_turn5_s))
    findings_tp3 = ai.check_uncommitted_scratchpad_deliverables(
        scratch,
        [project_mlt, logo_in],
        turn_start_ns=turn_start_ns,
        baseline_stats=baseline_stats,
        cwd=ws,
        request_text="Build project.mlt.",
    )
    assert len(findings_tp3) == 1
    assert findings_tp3[0].location == "repaired_Logo.png"


# ---------------------------------------------------------------------------
# Pillar 4.1: .step/.stp $0 Native CAD Render + B-Rep Analytic Digest
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen35_p4_step_cad_preflight_and_graceful_degradation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    step_file = tmp_path / "bracket.step"
    step_file.write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")

    # 1. Unavailable CAD engine -> graceful degradation, 0 hard failures.
    monkeypatch.setattr(vp, "_find_cad_step_cli", lambda _p: None)
    monkeypatch.setattr(
        vp,
        "_run_isolated_subprocess",
        lambda *_a, **_kw: (0, b'LOP_STEP_JSON:{"status":"unavailable"}\n', b"", False),
    )
    vdir_u = tmp_path / "v_unavail"
    bundle_u = await vp.pre_capture_verifier_artifacts(
        vdir_u, candidate_paths=[step_file], cwd=tmp_path, needs_visual_audit=True
    )
    assert bundle_u.hard_preflight_failures == ()
    assert bundle_u.cad_analytic_digests == ()
    assert bundle_u.artifacts[0].render_status == "unavailable"

    # 2. Valid STEP with freecadcmd banner + LOP_STEP_JSON sentinel + 4-view render.
    monkeypatch.setattr(vp, "_find_cad_step_cli", lambda _p: "/usr/bin/freecadcmd")

    def _fake_step_ok(
        _argv: list[str], *, cwd: Path, env: dict[str, str], timeout_s: float
    ) -> tuple[int, bytes, bytes, bool]:
        stl_out = Path(env["LOP_STEP_STL"])
        stl_out.write_bytes(b"solid s\nendsolid s\n")
        payload = {
            "status": "ok",
            "engine": "freecad",
            "solids": 1,
            "valid": True,
            "bbox": [80.0, 50.0, 25.0],
            "volume": 42150.5,
            "area": 12000.0,
            "faces": 34,
            "face_types": {"Plane": 18, "Cylinder": 12, "Cone": 2, "Torus": 2},
            "cyls": [[12.0, "Z", 2], [6.0, "Z", 4]],
            "tess_ok": True,
        }
        banner = "FreeCAD 0.21 startup banner\nLOP_STEP_JSON:" + json.dumps(payload) + "\n"
        return 0, banner.encode("utf-8"), b"", False

    monkeypatch.setattr(vp, "_run_isolated_subprocess", _fake_step_ok)
    monkeypatch.setattr(
        vp,
        "_probe_and_render_cad_subprocess",
        lambda *_a, **_kw: (
            [],
            [],
            "mesh verts=100, faces=50",
            [("Front", _make_png(400, 300)), ("Iso", _make_png(400, 300))],
        ),
    )
    vdir_ok = tmp_path / "v_ok"
    bundle_ok = await vp.pre_capture_verifier_artifacts(
        vdir_ok, candidate_paths=[step_file], cwd=tmp_path, needs_visual_audit=True
    )
    assert bundle_ok.hard_preflight_failures == ()
    assert len(bundle_ok.cad_analytic_digests) == 1
    dig = bundle_ok.cad_analytic_digests[0]
    assert "bracket.step: solids=1" in dig
    assert "bbox=[80.0, 50.0, 25.0]" in dig
    assert "Ø12.0(Z)x2" in dig
    assert bundle_ok.artifacts[0].render_status == "ok"
    assert len(bundle_ok.initial_images) == 1
    assert "4-view STEP CAD" in bundle_ok.initial_image_labels[0]
    manifest = json.loads((vdir_ok / "preflight_manifest.json").read_text(encoding="utf-8"))
    assert manifest["cad_analytic_digests"] == [dig]

    # 3. Corrupt STEP -> blocking CAD_GEOMETRY_INVALID.
    monkeypatch.setattr(
        vp,
        "_run_isolated_subprocess",
        lambda *_a, **_kw: (
            0,
            b'LOP_STEP_JSON:{"status":"invalid","solids":0}\n',
            b"",
            False,
        ),
    )
    vdir_bad = tmp_path / "v_bad"
    bundle_bad = await vp.pre_capture_verifier_artifacts(
        vdir_bad, candidate_paths=[step_file], cwd=tmp_path, needs_visual_audit=True
    )
    assert any("CAD_GEOMETRY_INVALID" in hf for hf in bundle_bad.hard_preflight_failures)

    # 4. Timeout -> non-blocking CAD_GEOMETRY_PROBE_TIMEOUT (0 hard failures).
    monkeypatch.setattr(
        vp,
        "_run_isolated_subprocess",
        lambda *_a, **_kw: (124, b"", b"", True),
    )
    vdir_to = tmp_path / "v_to"
    bundle_to = await vp.pre_capture_verifier_artifacts(
        vdir_to, candidate_paths=[step_file], cwd=tmp_path, needs_visual_audit=True
    )
    assert bundle_to.hard_preflight_failures == ()
    assert any(
        f.get("code") == "CAD_GEOMETRY_PROBE_TIMEOUT"
        for f in bundle_to.artifacts[0].validation_findings
    )

    # 5. freecadcmd env crash (step_probe.py traceback + X11 Invalid MIT-MAGIC-COOKIE-1 key)
    # MUST NOT emit blocking CAD_GEOMETRY_INVALID and MUST fall back cleanly to sys.executable!
    monkeypatch.setattr(vp, "_find_cad_step_cli", lambda _p: "/usr/bin/freecadcmd")
    crash_stderr = (
        b'Traceback (most recent call last):\n  File "/tmp/step_probe.py", line 1, in <module>\n'
        b"ImportError: libGL.so.1: cannot open shared object file\n"
        b"Invalid MIT-MAGIC-COOKIE-1 key\n"
    )
    seen_argvs: list[list[str]] = []

    def _fake_freecad_crash_then_unavail(
        argv: list[str], *, cwd: Path, env: dict[str, str], timeout_s: float
    ) -> tuple[int, bytes, bytes, bool]:
        seen_argvs.append(list(argv))
        if argv[0] == "/usr/bin/freecadcmd":
            return 1, b"", crash_stderr, False
        return 0, b'LOP_STEP_JSON:{"status":"unavailable"}\n', b"", False

    monkeypatch.setattr(vp, "_run_isolated_subprocess", _fake_freecad_crash_then_unavail)
    vdir_crash = tmp_path / "v_crash"
    bundle_crash = await vp.pre_capture_verifier_artifacts(
        vdir_crash, candidate_paths=[step_file], cwd=tmp_path, needs_visual_audit=True
    )
    assert bundle_crash.hard_preflight_failures == ()
    assert bundle_crash.artifacts[0].render_status == "unavailable"
    assert len(seen_argvs) == 2
    assert seen_argvs[0][0] == "/usr/bin/freecadcmd"
    assert seen_argvs[1][0] == sys.executable

    # Even if sys.executable also crashes without a sentinel, degrade gracefully (0 hard failures).
    monkeypatch.setattr(
        vp,
        "_run_isolated_subprocess",
        lambda *_a, **_kw: (1, b"", crash_stderr, False),
    )
    vdir_crash2 = tmp_path / "v_crash2"
    bundle_crash2 = await vp.pre_capture_verifier_artifacts(
        vdir_crash2, candidate_paths=[step_file], cwd=tmp_path, needs_visual_audit=True
    )
    assert bundle_crash2.hard_preflight_failures == ()
    assert bundle_crash2.artifacts[0].render_status == "unavailable"

    # When freecadcmd crashes, sys.executable fallback succeeds if OCP/trimesh emits ok JSON.
    def _fake_freecad_crash_then_ok(
        argv: list[str], *, cwd: Path, env: dict[str, str], timeout_s: float
    ) -> tuple[int, bytes, bytes, bool]:
        if argv[0] == "/usr/bin/freecadcmd":
            return 1, b"", crash_stderr, False
        payload = {"status": "ok", "engine": "ocp", "solids": 1, "bbox": [10.0, 20.0, 5.0]}
        return 0, ("LOP_STEP_JSON:" + json.dumps(payload) + "\n").encode("utf-8"), b"", False

    monkeypatch.setattr(vp, "_run_isolated_subprocess", _fake_freecad_crash_then_ok)
    vdir_fb = tmp_path / "v_fb"
    bundle_fb = await vp.pre_capture_verifier_artifacts(
        vdir_fb, candidate_paths=[step_file], cwd=tmp_path, needs_visual_audit=True
    )
    assert bundle_fb.hard_preflight_failures == ()
    assert len(bundle_fb.cad_analytic_digests) == 1
    assert "solids=1" in bundle_fb.cad_analytic_digests[0]


# ---------------------------------------------------------------------------
# Pillar 4.2: Diff-Prioritized High-Res Multi-Slide / Page Preview
# ---------------------------------------------------------------------------


def test_gen35_p4_diff_prioritized_slide_and_pdf_preview(tmp_path: Path) -> None:
    slides_base = [f"Slide {i}" for i in range(1, 11)]
    chart_before = "<c:chartSpace xmlns:c='urn:c'><c:val>10</c:val></c:chartSpace>"
    chart_after = "<c:chartSpace xmlns:c='urn:c'><c:val>99</c:val></c:chartSpace>"

    bak_pptx = _make_pptx_multi(
        tmp_path / "deck_bak.pptx", slides_base, chart_xml_by_slide={2: chart_before}
    )
    # 1. Chart-only edit on Slide 2 -> detected as changed index (2,)!
    post_pptx_1 = _make_pptx_multi(
        tmp_path / "deck_post1.pptx", slides_base, chart_xml_by_slide={2: chart_after}
    )
    assert vp._find_changed_page_indices(post_pptx_1, bak_pptx) == (2,)

    # 1b. Reordered <p:sldIdLst>: slide3.xml at visual position 1 (<p:sldId id="258" r:id="rId3"/>
    # first, then rId1, rId2); editing ONLY slide3.xml must return (1,) NOT (3,)!
    def _make_reordered_pptx(p: Path, slide3_text: str) -> Path:
        pres_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            "<p:sldIdLst>"
            '<p:sldId id="258" r:id="rId3"/>'
            '<p:sldId id="256" r:id="rId1"/>'
            '<p:sldId id="257" r:id="rId2"/>'
            "</p:sldIdLst></p:presentation>"
        )
        slide_rel_type = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide"
        pres_rels_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'<Relationship Id="rId1" Type="{slide_rel_type}" Target="slides/slide1.xml"/>'
            f'<Relationship Id="rId2" Type="{slide_rel_type}" Target="slides/slide2.xml"/>'
            f'<Relationship Id="rId3" Type="{slide_rel_type}" Target="slides/slide3.xml"/>'
            "</Relationships>"
        )
        with zipfile.ZipFile(p, "w") as zf:
            zf.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types/>')
            zf.writestr("ppt/presentation.xml", pres_xml)
            zf.writestr("ppt/_rels/presentation.xml.rels", pres_rels_xml)
            for idx, text in ((1, "First XML"), (2, "Second XML"), (3, slide3_text)):
                zf.writestr(
                    f"ppt/slides/slide{idx}.xml",
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                    f"<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>{text}</a:t></a:r></a:p>"
                    "</p:txBody></p:sp></p:spTree></p:cSld></p:sld>",
                )
        return p

    reord_bak = _make_reordered_pptx(tmp_path / "reord_bak.pptx", "Visual Slide One")
    reord_post = _make_reordered_pptx(tmp_path / "reord_post.pptx", "Visual Slide One Edited")
    assert vp._find_changed_page_indices(reord_post, reord_bak) == (1,)

    # Render 10 synthetic raster pages for sheet builder tests.
    pages_dir = tmp_path / "pages"
    pages_dir.mkdir()
    saved_pages: list[Path] = []
    for i in range(1, 11):
        p = pages_dir / f"page-{i:03d}.png"
        p.write_bytes(_make_png(1280, 720, (i * 20, 60, 120)))
        saved_pages.append(p)

    # 1-2 changed slides on >6-slide deck -> full-res individual 1280px image!
    notes_1: list[str] = []
    art_1 = tmp_path / "art1"
    art_1.mkdir()
    sheets_1, cands_1 = vp._build_preflight_page_sheets(
        saved_pages,
        art_dir=art_1,
        display_path="deck.pptx",
        changed_pages=(2,),
        changed_note_out=notes_1,
    )
    assert len(sheets_1) == 1
    assert len(cands_1) == 1
    assert "p2/10 [changed]" in cands_1[0][1]
    assert notes_1 and "[2]" in notes_1[0]
    with Image.open(io.BytesIO(base64.b64decode(cands_1[0][0].data))) as im1:
        assert max(im1.size) == 1280

    # 3-8 changed slides (5 changed) -> 2x2 grid_cols=2 (620px cells, canvas_w=1270)!
    notes_5: list[str] = []
    art_5 = tmp_path / "art5"
    art_5.mkdir()
    sheets_5, cands_5 = vp._build_preflight_page_sheets(
        saved_pages,
        art_dir=art_5,
        display_path="deck.pptx",
        changed_pages=(2, 4, 5, 8, 9),
        changed_note_out=notes_5,
    )
    assert len(sheets_5) == 2
    assert all("[changed]" in lbl for _img, lbl in cands_5)
    assert notes_5 and "[2, 4, 5, 8, 9]" in notes_5[0]
    with Image.open(io.BytesIO(base64.b64decode(cands_5[0][0].data))) as im5:
        assert im5.size[0] == 1270  # 2 cols * 620 + 20 margin + 10 gap!

    # >8 changed slides (9 changed) -> first 8 in two 2x2 sheets + remainder note!
    notes_9: list[str] = []
    art_9 = tmp_path / "art9"
    art_9.mkdir()
    sheets_9, cands_9 = vp._build_preflight_page_sheets(
        saved_pages,
        art_dir=art_9,
        display_path="deck.pptx",
        changed_pages=(1, 2, 3, 4, 5, 6, 7, 8, 9),
        changed_note_out=notes_9,
    )
    assert len(sheets_9) == 2
    assert notes_9 and "inspect remaining if needed" in notes_9[0]

    # 0 changed slides -> standard fallback, zero changed_slide_notes.
    notes_0: list[str] = []
    art_0 = tmp_path / "art0"
    art_0.mkdir()
    _sheets_0, cands_0 = vp._build_preflight_page_sheets(
        saved_pages,
        art_dir=art_0,
        display_path="deck.pptx",
        changed_pages=(),
        changed_note_out=notes_0,
    )
    assert notes_0 == []
    assert all("[changed]" not in lbl for _img, lbl in cands_0)

    # total_pages > len(saved_pages): label shows p18/25 [changed] (NOT p18/18 [changed])!
    saved_18: list[Path] = list(saved_pages)
    for i in range(11, 19):
        p = pages_dir / f"page-{i:03d}.png"
        p.write_bytes(_make_png(1280, 720, (i * 10, 80, 140)))
        saved_18.append(p)
    art_25 = tmp_path / "art25"
    art_25.mkdir()
    _sheets_25, cands_25 = vp._build_preflight_page_sheets(
        saved_18,
        art_dir=art_25,
        display_path="deck25.pptx",
        changed_pages=(18,),
        total_pages=25,
    )
    assert len(cands_25) == 1
    assert cands_25[0][1] == "deck25.pptx p18/25 [changed]"

    # .odp page diff: page 3 modified vs backup -> (3,)
    def _write_odp(p: Path, pages: list[str]) -> Path:
        body = "".join(
            f"<draw:page draw:name='p{i}'><text:p>{t}</text:p></draw:page>"
            for i, t in enumerate(pages, 1)
        )
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            "<office:document-content "
            'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
            'xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" '
            'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
            f"<office:body><office:presentation>{body}</office:presentation></office:body>"
            "</office:document-content>"
        )
        with zipfile.ZipFile(p, "w") as zf:
            zf.writestr("content.xml", xml)
        return p

    odp_bak = _write_odp(tmp_path / "bak.odp", ["A", "B", "C", "D"])
    odp_post = _write_odp(tmp_path / "post.odp", ["A", "B", "C-edited", "D"])
    assert vp._find_changed_page_indices(odp_post, odp_bak) == (3,)

    # .pdf page diff: page 2 modified vs backup -> (2,)
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, NameObject

    def _write_pdf(p: Path, page_texts: list[str]) -> Path:
        writer = PdfWriter()
        for txt in page_texts:
            page = writer.add_blank_page(width=612, height=792)
            stream = DecodedStreamObject()
            stream.set_data(f"BT ({txt}) Tj ET".encode("ascii"))
            page[NameObject("/Contents")] = writer._add_object(stream)
        with p.open("wb") as fh:
            writer.write(fh)
        return p

    pdf_bak = _write_pdf(tmp_path / "bak.pdf", ["Page One", "Page Two", "Page Three"])
    pdf_post = _write_pdf(tmp_path / "post.pdf", ["Page One", "Page Two Updated", "Page Three"])
    assert vp._find_changed_page_indices(pdf_post, pdf_bak) == (2,)


# ---------------------------------------------------------------------------
# Pillar 4.3: Generic $0 XML Sibling-Filter Consistency Check & WEV Wiring
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen35_p4_xml_sibling_filter_consistency_and_wev_wiring(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fake-clip")

    mlt_missing = tmp_path / "timeline.mlt"
    mlt_missing.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        '<mlt version="7.22.0">'
        '  <producer id="p0" in="0" out="100">'
        f'    <property name="resource">{clip.name}</property>'
        '    <filter id="f0">'
        '      <property name="mlt_service">affine</property>'
        '      <property name="custom:filter">affineSizePosition</property>'
        "    </filter>"
        '    <filter id="f1">'
        '      <property name="mlt_service">brightness</property>'
        "    </filter>"
        "  </producer>"
        '  <playlist id="pl0"><entry producer="p0" in="0" out="100"/></playlist>'
        "</mlt>",
        encoding="utf-8",
    )

    findings = ai.check_artifact_integrity(mlt_missing)
    xml_f = [f for f in findings if f.code == "XML_SIBLING_FILTER_PROPERTY_MISSING"]
    assert len(xml_f) == 1
    assert xml_f[0].blocking is False
    assert xml_f[0].severity == "warning"
    assert xml_f[0].location == "filter 'f1'"
    assert "custom:filter" in xml_f[0].message

    # Baseline subtraction: pre-existing filter 'f1' lacking custom:filter -> 0 findings!
    mlt_bak = tmp_path / "timeline_bak.mlt"
    mlt_bak.write_text(mlt_missing.read_text(encoding="utf-8"), encoding="utf-8")
    findings_sub = ai.check_artifact_integrity(mlt_missing, backup_path=mlt_bak)
    assert [f for f in findings_sub if f.code == "XML_SIBLING_FILTER_PROPERTY_MISSING"] == []

    # Baseline-proven 100% convention: backup had 1 filter with custom:filter,
    # post adds 2 filters without it (1/3 < majority, yet 100% baseline-proven) -> fires!
    mlt_bak1 = tmp_path / "timeline_bak1.mlt"
    mlt_bak1.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        "<mlt>"
        '  <producer id="p0" in="0" out="100">'
        f'    <property name="resource">{clip.name}</property>'
        '    <filter id="f0"><property name="custom:filter">a</property></filter>'
        "  </producer>"
        '  <playlist id="pl0"><entry producer="p0" in="0" out="100"/></playlist>'
        "</mlt>",
        encoding="utf-8",
    )
    mlt_post3 = tmp_path / "timeline_post3.mlt"
    mlt_post3.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        "<mlt>"
        '  <producer id="p0" in="0" out="100">'
        f'    <property name="resource">{clip.name}</property>'
        '    <filter id="f0"><property name="custom:filter">a</property></filter>'
        '    <filter id="f1"><property name="mlt_service">b</property></filter>'
        '    <filter id="f2"><property name="mlt_service">c</property></filter>'
        "  </producer>"
        '  <playlist id="pl0"><entry producer="p0" in="0" out="100"/></playlist>'
        "</mlt>",
        encoding="utf-8",
    )
    findings_bp = ai.check_artifact_integrity(mlt_post3, backup_path=mlt_bak1)
    xml_bp = [f for f in findings_bp if f.code == "XML_SIBLING_FILTER_PROPERTY_MISSING"]
    assert len(xml_bp) == 1
    assert xml_bp[0].affected_count == 2

    # Generic .xml file via check_text_syntax also catches missing sibling filter property.
    xml_text = (
        '<?xml version="1.0"?><doc>'
        '<filter id="a"><property name="app:filter">x</property></filter>'
        '<filter id="b"><property name="kind">y</property></filter>'
        "</doc>"
    )
    syn_f = ai.check_text_syntax("pipeline.xml", xml_text)
    assert len(syn_f) == 1
    assert syn_f[0].code == "XML_SIBLING_FILTER_PROPERTY_MISSING"
    assert syn_f[0].blocking is False

    # End-to-end Session Step 2.35 wiring: .mlt-only edit with 2 reads STILL triggers WEV
    # (does NOT clean-skip!) and surfaces xml_consistency_notes in the WEV prompt.
    sess = Session(
        model=TEXT_MODEL,
        stream_fn=_ForkableStream(lambda _r: _text_turn("Updated timeline.mlt.")),
        tools=_make_workspace_tools(tmp_path),
        transcript=Transcript(tmp_path / "t_mlt_wev"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess.set_completion_verification("auto")
    try:
        led = sess._ensure_turn_artifact_ledger()
        led.record_tool_execution(
            "write", {"path": "timeline.mlt"}, "ok", details={"path": str(mlt_missing)}
        )
        led.record_tool_execution("read", {"path": "timeline.mlt"}, "ok")
        led.record_tool_execution("read", {"path": "timeline.mlt"}, "ok")
        assert led.post_last_mutation_read_checks == 2
        sess._turn_executed_tool_calls = 4
        sess._context.messages.extend(
            [Message.user("Add brightness filter to timeline.mlt"), Message.assistant("Done.")]
        )
        msgs = await sess._warm_evidence_verify_continuation()
        assert len(msgs) == 1
        assert isinstance(msgs[0], Message)
        assert sess._turn_warm_evidence_verify_allow_fast_exit is False
        assert "XML sibling-property consistency note(s)" in (msgs[0].text or "")
        assert "custom:filter" in (msgs[0].text or "")
    finally:
        await sess.dispose()


# ---------------------------------------------------------------------------
# Static Repo Invariants: # i18n: ignore counts & zero benchmark/app leakage
# ---------------------------------------------------------------------------


def test_gen35_static_invariants_i18n_and_zero_benchmark_leakage() -> None:
    session_src = (REPO_ROOT / "local_operator" / "session" / "session.py").read_text(
        encoding="utf-8"
    )
    loop_src = (REPO_ROOT / "local_operator" / "harness" / "loop.py").read_text(encoding="utf-8")
    assert len(re.findall(r"#\s*i18n:\s*ignore\b", session_src)) == 28
    assert len(re.findall(r"#\s*i18n:\s*ignore\b", loop_src)) == 9

    forbidden = re.compile(
        r"\b(?:osworld|trippza|eventix|shotcut|overleaf|gimp|nippets|"
        r"eventhub|streamview|teamchat)\b",
        re.IGNORECASE,
    )
    for surface in (
        build_eval_tool().description,
        cg.build_warm_evidence_verify_prompt(
            mutated_entries=["out.step"],
            flagged_admissions=["I did not pay."],
            xml_consistency_notes=["a.xml: filter omits ns:filter"],
            cad_analytic_digests=["out.step: solids=1, bbox=[10,10,10]"],
            changed_slide_notes=["deck.pptx: changed slides [2]"],
        ),
        (REPO_ROOT / "local_operator" / "evaluation" / "guest_worker.py").read_text(
            encoding="utf-8"
        ),
        (REPO_ROOT / "local_operator" / "tools" / "eval.py").read_text(encoding="utf-8"),
        (REPO_ROOT / "local_operator" / "harness" / "request_admission.py").read_text(
            encoding="utf-8"
        ),
        vp._STEP_PREFLIGHT_SCRIPT,
        vp._probe_and_render_step_subprocess.__doc__ or "",
        vp._find_changed_page_indices.__doc__ or "",
        ai._check_xml_sibling_filter_consistency.__doc__ or "",
        cg.detect_early_surrender_admissions.__doc__ or "",
    ):
        assert forbidden.search(surface) is None
