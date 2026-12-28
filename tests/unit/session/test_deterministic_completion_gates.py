"""Real-path tests for Gen 14 PR 4 deterministic completion gates, visual gate,
post-edit syntax advisory, and ``strategy="deterministic"`` default wiring.

Covers:
1. ``ExecutionArtifactLedger`` monotonic ``step_seq``, ``last_image_inspection_seq``,
   and per-path ``mutated_file_seqs`` (including non-error guards, read-only shell
   non-invalidation, and turn reset).
2. Step 2.25 ``_artifact_integrity_continuation()``:
   - ``.xlsx`` uncached ``<f>`` formulas + lock-safe LibreOffice recalc hint,
   - ``.xlsx`` ``#REF!`` formula errors,
   - corrupt ``.py``, ``.json``, ``.ics``,
   - ``.pptx`` broken media link and severe clipping (and ignoring non-blocking findings),
   - ``.md`` explicit ``[p]``/``[f]`` audit checklist vs ordinary ``[x]``/``[ ]`` roadmap non-FP,
   - hard 1/turn latch and ``ScopedRequestBudget(6, scope="artifact-integrity-gate")``,
   - GUI workspace delta scan when ``gui_mutation_count > 0`` (excluding hidden/tmp/scratchpad),
   - secret scrubbing in warm prompt and telemetry.
3. Step 2.30 ``_visual_inspection_continuation()``:
   - uninspected visual deliverables (``.png``, ``.pptx``) & chart-bearing ``.xlsx``,
   - plain data ``.xlsx`` without charts does NOT trigger,
   - suppressed after ``read``, ``eval`` (``show_image``), or ``mcp__desktop_actions`` images,
   - re-triggers when deliverable is mutated again after an earlier image inspection,
   - guards: ``_images_rejected``, non-vision model, wall ``<30s``, USD ``<0.08``, 1/turn latch.
4. Unified ``_guardrail_continuations`` exact order:
   Step 0 budget finalization -> Step 1 todos -> Step 2 projects -> Step 2.25 integrity ->
   Step 2.30 visual -> Step 2.5 self-confession -> Step 3 verification.
5. Strategy defaults & hard invariants:
   - ``strategy="deterministic"`` default skips Step 3 (0 cold subagent calls, ``aux == []``),
   - ``strategy="finisher"`` and ``strategy="critic"`` remain opt-in,
   - ``session_factory`` workspace default (``auto``/``deterministic``) vs explicit overrides,
   - ``automation_pipeline`` & bare ``Session(...)`` / ``SessionSpec()`` hard invariance.
6. Immediate non-blocking post-edit syntax advisory in ``write`` and ``edit`` (``builtin.py``).
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import pytest
from PIL import Image

from local_operator import sdk
from local_operator.compaction.cutpoint import RENDERED_INJECTION_KEY
from local_operator.harness.artifact_integrity import IntegrityFinding
from local_operator.harness.artifact_ledger import ExecutionArtifactLedger
from local_operator.harness.types import (
    AgentEndEvent,
    AgentTool,
    ChatRequest,
    ImageContent,
    ModelSpec,
    TextContent,
    ToolResult,
    TurnEndEvent,
)
from local_operator.harness.verifier import VerifierVerdict
from local_operator.session.session import Session
from local_operator.session.spec import ApprovalPolicy, SessionRoots, SessionSpec
from local_operator.session.transcript import Transcript
from local_operator.tools.builtin import (
    _SYNTAX_ADVISORY_KEY,
    TODO_STORE,
    ToolContext,
    execute_edit,
    execute_write,
)
from tests.unit.harness.test_artifact_integrity import (
    _make_pptx,
    _make_xlsx,
    _pptx_shape,
)
from tests.unit.session.test_completion_verification_wiring import (
    _make_workspace_tools,
    _ScopedTreeStream,
    _usage_text_turn,
    _usage_tool_turn,
)
from tests.unit.session.test_launch_subagent import MODEL
from tests.unit.session.test_verify_completion import config_dir as _config_dir

config_dir = _config_dir


@pytest.fixture(autouse=True)
def _clean_todo_store() -> Any:
    TODO_STORE.clear()
    yield
    TODO_STORE.clear()


def _png_bytes(
    width: int = 40, height: int = 30, color: tuple[int, int, int] = (30, 110, 210)
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _png_image_content() -> ImageContent:
    return ImageContent(
        mime_type="image/png",
        data=base64.b64encode(_png_bytes()).decode("ascii"),
    )


def _sheet_xml(rows_xml: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheetData>{rows_xml}</sheetData></worksheet>"
    )


def _valid_chart_xml(sheet: str = "Sheet1") -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        "<c:chart><c:plotArea><c:barChart><c:ser>"
        f"<c:val><c:numRef><c:f>{sheet}!$B$2:$B$3</c:f>"
        '<c:numCache><c:ptCount val="2"/>'
        '<c:pt idx="0"><c:v>10</c:v></c:pt><c:pt idx="1"><c:v>20</c:v></c:pt>'
        "</c:numCache></c:numRef></c:val>"
        "</c:ser></c:barChart></c:plotArea></c:chart></c:chartSpace>"
    )


def _make_session(
    sess_dir: Path,
    stream: _ScopedTreeStream,
    *,
    tools: list[AgentTool],
    cwd: Path,
    model: ModelSpec | None = None,
) -> Session:
    return Session(
        model=model or MODEL,
        stream_fn=stream,
        tools=tools,
        transcript=Transcript(sess_dir),
        cwd=str(cwd),
        yolo=True,
        system_blocks_provider=lambda: ["stable"],
    )


def _last_user_text(request: ChatRequest) -> str:
    for msg in reversed(request.messages):
        if msg.role == "user":
            return msg.text or ""
    return ""


# ---------------------------------------------------------------------------
# 1. ExecutionArtifactLedger monotonic step/image/mutation sequence tracking
# ---------------------------------------------------------------------------


def test_artifact_ledger_step_seq_image_inspection_and_mutation_seqs(tmp_path: Path) -> None:
    ws = tmp_path / "ws_ledger"
    ws.mkdir()
    chart = ws / "chart.png"
    chart.write_bytes(_png_bytes())

    ledger = ExecutionArtifactLedger(cwd=ws)
    assert ledger.step_seq == 0
    assert ledger.last_image_inspection_seq == 0
    assert ledger.mutated_file_seqs == {}

    # Step 1: explicit write records step_seq=1.
    ledger.record_tool_execution("write", {"path": "chart.png"}, is_error=False)
    assert ledger.step_seq == 1
    assert ledger.mutated_file_seqs["chart.png"] == 1
    assert ledger.last_image_inspection_seq == 0

    # Returned mapping must be a defensive read-only copy.
    copy_map = ledger.mutated_file_seqs
    copy_map["chart.png"] = 999
    assert ledger.mutated_file_seqs["chart.png"] == 1

    # Step 2: error tool with image content MUST NOT advance last_image_inspection_seq.
    ledger.record_tool_execution(
        "read", {"path": "chart.png"}, is_error=True, has_image_content=True
    )
    assert ledger.step_seq == 2
    assert ledger.last_image_inspection_seq == 0

    # Step 3: successful read returning ImageContent advances last_image_inspection_seq=3.
    ledger.record_tool_execution(
        "read", {"path": "chart.png"}, is_error=False, has_image_content=True
    )
    assert ledger.step_seq == 3
    assert ledger.last_image_inspection_seq == 3

    # Step 4: read-only bash referencing chart.png MUST NOT bump mutated_file_seqs
    # (prevents ``ls -l chart.png`` from invalidating step 3's image inspection).
    ledger.record_tool_execution("bash", {"command": "ls -la chart.png"}, is_error=False)
    assert ledger.step_seq == 4
    assert ledger.mutated_file_seqs["chart.png"] == 1
    assert ledger.mutated_file_seqs["chart.png"] <= ledger.last_image_inspection_seq

    # Step 5: error write MUST NOT bump mutated_file_seqs.
    ledger.record_tool_execution("write", {"path": "chart.png"}, is_error=True)
    assert ledger.step_seq == 5
    assert ledger.mutated_file_seqs["chart.png"] == 1

    # Step 6: new non-error edit bumps mutated_file_seqs["chart.png"] = 6 (> 3).
    ledger.record_tool_execution("edit", {"path": "chart.png"}, is_error=False)
    assert ledger.step_seq == 6
    assert ledger.mutated_file_seqs["chart.png"] == 6
    assert ledger.mutated_file_seqs["chart.png"] > ledger.last_image_inspection_seq


# ---------------------------------------------------------------------------
# 2. Step 2.25 _artifact_integrity_continuation() real-path tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_step225_xlsx_uncached_formulas_triggers_recalc_hint_and_fixes_cleanly(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    del config_dir
    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/soffice" if name == "soffice" else None
    )
    ws = tmp_path / "ws_xlsx_uncached"
    ws.mkdir()
    xlsx_path = ws / "model.xlsx"

    secret_token = "sk-placeholder-xlsx-recalc"
    uncached_rows = (
        '<row r="1">' '<c r="A1"><v>10</v></c>' '<c r="B1"><f>SUM(A1:A1)</f></c>' "</row>"
    )
    cached_rows = (
        '<row r="1">' '<c r="A1"><v>10</v></c>' '<c r="B1"><f>SUM(A1:A1)</f><v>10</v></c>' "</row>"
    )

    async def bash_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        cmd = str(args.get("command", ""))
        if "build" in cmd:
            _make_xlsx(xlsx_path, sheets=[("Summary", _sheet_xml(uncached_rows))])
        elif "soffice" in cmd or "recalc" in cmd:
            _make_xlsx(xlsx_path, sheets=[("Summary", _sheet_xml(cached_rows))])
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="bash",
            content=[TextContent(text="exit 0")],
        )

    tools = [
        *_make_workspace_tools(ws),
        AgentTool(
            name="bash",
            label="Bash",
            description="bash",
            parameters={"type": "object", "properties": {"command": {"type": "string"}}},
            approval_tier="write",
            execute=bash_exec,
        ),
    ]

    step = 0
    seen_requests: list[ChatRequest] = []

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal step
        seen_requests.append(request)
        step += 1
        if step == 1:
            return _usage_tool_turn(
                "bash", {"command": f"python3 build.py -o {xlsx_path}"}, call_id="b-1"
            )
        if step == 2:
            return _usage_text_turn("Built model.xlsx.")
        if step == 3:
            # Warm Step 2.25 integrity gate continuation must carry LibreOffice recalc hint.
            prompt_text = _last_user_text(request)
            assert "model.xlsx" in prompt_text
            assert "-env:UserInstallation=" in prompt_text
            assert secret_token not in prompt_text
            return _usage_tool_turn(
                "bash", {"command": f"soffice --recalc -o {xlsx_path}"}, call_id="b-2"
            )
        return _usage_text_turn("Recalculated and verified model.xlsx.")

    session = _make_session(tmp_path / "sess_xlsx", _ScopedTreeStream(reply), tools=tools, cwd=ws)
    assert session.completion_verification_strategy == "deterministic"
    session.set_completion_verification("auto")
    session.set_completion_verification_context(secrets=[secret_token])

    events: list[Any] = []
    session.subscribe(events.append)
    try:
        await session.prompt("Generate model.xlsx with totals.")
    finally:
        await session.dispose()

    assert step == 4
    assert len([e for e in events if isinstance(e, AgentEndEvent)]) == 1
    # Verify RENDERED_INJECTION_KEY stamped on the warm gate injection message.
    injected_msgs = [
        m
        for m in seen_requests[2].messages
        if m.role == "user"
        and isinstance(m.provider_payload, dict)
        and m.provider_payload.get(RENDERED_INJECTION_KEY) is True
    ]
    assert len(injected_msgs) == 1

    tel = session.completion_verification_telemetry
    assert tel["strategy"] == "deterministic"
    assert tel["triggered"] is False
    assert tel["integrity_gate_triggered_count"] == 1
    assert tel["integrity_gate_requests"] == 2
    assert tel["structural_diff_defects"] == 0
    assert any("XLSX_FORMULA_CACHE_STALE" in d for d in tel["integrity_gate_defects"])
    assert not any("XLSX_UNCACHED_FORMULAS" in d for d in tel["integrity_gate_defects"])
    assert tel["visual_gate_triggered_count"] == 0


@pytest.mark.asyncio
async def test_step225_catches_ref_error_corrupt_py_json_ics_pptx_and_md_audit_vs_roadmap(
    tmp_path: Path, config_dir: Path
) -> None:
    del config_dir

    # Sub-case A: #REF! formula error in .xlsx
    ws_ref = tmp_path / "ws_ref"
    ws_ref.mkdir()
    ref_xlsx = ws_ref / "bad_ref.xlsx"
    ref_rows = '<row r="1"><c r="A1" t="e"><f>A99+#REF!</f><v>#REF!</v></c></row>'

    async def bash_ref(tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any) -> ToolResult:
        del args
        _make_xlsx(ref_xlsx, sheets=[("Data", _sheet_xml(ref_rows))])
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="bash", content=[TextContent(text="ok")]
        )

    step_ref = 0

    def reply_ref(_r: ChatRequest) -> list[Any]:
        nonlocal step_ref
        step_ref += 1
        if step_ref == 1:
            return _usage_tool_turn("bash", {"command": f"cp src.xlsx {ref_xlsx}"}, call_id="r1")
        if step_ref == 2:
            return _usage_text_turn("Done.")
        return _usage_text_turn("Still done after 1/turn latch.")

    s_ref = _make_session(
        tmp_path / "s_ref",
        _ScopedTreeStream(reply_ref),
        tools=[
            *_make_workspace_tools(ws_ref),
            AgentTool(
                name="bash",
                label="Bash",
                description="bash",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                approval_tier="write",
                execute=bash_ref,
            ),
        ],
        cwd=ws_ref,
    )
    s_ref.set_completion_verification("auto")
    try:
        await s_ref.prompt("Create bad_ref.xlsx.")
    finally:
        await s_ref.dispose()
    # Hard 1/turn latch: step 2 triggered Step 2.25 -> step 3 returned without fixing -> stops!
    assert step_ref == 3
    tel_ref = s_ref.completion_verification_telemetry
    assert tel_ref["integrity_gate_triggered_count"] == 1
    assert any("XLSX_FORMULA_ERRORS" in d for d in tel_ref["integrity_gate_defects"])

    # Sub-case B: Corrupt .py, .json, .ics each trigger Step 2.25
    for fname, bad_content, expected_code in (
        ("broken.py", "def oops(:\n    pass\n", "PY_SYNTAX_ERROR"),
        ("broken.json", '{"a": 1, }\n', "JSON_SYNTAX_ERROR"),
        (
            "broken.ics",
            "BEGIN:VCALENDAR\nBEGIN:VEVENT\nSUMMARY:Unclosed\nEND:VCALENDAR\n",
            "ICS_UNBALANCED_COMPONENT",
        ),
    ):
        ws = tmp_path / f"ws_{fname}"
        ws.mkdir()
        s_step = 0

        def make_reply(fn: str, body: str) -> Any:
            def _reply(_r: ChatRequest) -> list[Any]:
                nonlocal s_step
                s_step += 1
                if s_step == 1:
                    return _usage_tool_turn(
                        "write", {"path": fn, "content": body}, call_id=f"w-{fn}"
                    )
                return _usage_text_turn(f"Wrote {fn}.")

            return _reply

        sess = _make_session(
            tmp_path / f"sess_{fname}",
            _ScopedTreeStream(make_reply(fname, bad_content)),
            tools=_make_workspace_tools(ws),
            cwd=ws,
        )
        sess.set_completion_verification("auto")
        try:
            await sess.prompt(f"Write {fname}.")
        finally:
            await sess.dispose()
        assert s_step == 3, f"{fname} should trigger Step 2.25 exactly once"
        tel = sess.completion_verification_telemetry
        assert tel["integrity_gate_triggered_count"] == 1
        assert any(expected_code in d for d in tel["integrity_gate_defects"])

    # Sub-case C: .pptx with broken media link triggers Step 2.25
    ws_ppt = tmp_path / "ws_ppt"
    ws_ppt.mkdir()
    deck = ws_ppt / "deck.pptx"
    broken_slide = _pptx_shape("Q4 Deck", ph_type="title") + (
        "<p:pic><p:blipFill>"
        '<a:blip xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'r:embed="rId9"/>'
        "</p:blipFill></p:pic>"
    )
    slide_rels = {
        "slide1.xml": (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId9" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            'Target="../media/missing.png"/>'
            "</Relationships>"
        )
    }

    async def bash_ppt(tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any) -> ToolResult:
        del args
        _make_pptx(
            deck,
            slide_files={"slide1.xml": broken_slide},
            slide_order=["slide1.xml"],
            slide_rels=slide_rels,
        )
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="bash", content=[TextContent(text="ok")]
        )

    ppt_step = 0

    def reply_ppt(_r: ChatRequest) -> list[Any]:
        nonlocal ppt_step
        ppt_step += 1
        if ppt_step == 1:
            return _usage_tool_turn("bash", {"command": f"cp a.pptx {deck}"}, call_id="p1")
        if ppt_step == 2:
            return _usage_text_turn("Created deck.pptx.")
        # Also mark image inspected on step 3 so Step 2.30 does not add an extra turn.
        if ppt_step == 3:
            return _usage_tool_turn("read_img", {"path": str(deck)}, call_id="p2")
        return _usage_text_turn("Ack.")

    async def read_img_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="read_img",
            content=[TextContent(text="preview"), _png_image_content()],
        )

    s_ppt = _make_session(
        tmp_path / "sess_ppt",
        _ScopedTreeStream(reply_ppt),
        tools=[
            *_make_workspace_tools(ws_ppt),
            AgentTool(
                name="bash",
                label="Bash",
                description="bash",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                approval_tier="write",
                execute=bash_ppt,
            ),
            AgentTool(
                name="read_img",
                label="ReadImg",
                description="img",
                parameters={"type": "object", "properties": {"path": {"type": "string"}}},
                approval_tier="read",
                execute=read_img_exec,
            ),
        ],
        cwd=ws_ppt,
    )
    s_ppt.set_completion_verification("auto")
    try:
        await s_ppt.prompt("Create deck.pptx.")
    finally:
        await s_ppt.dispose()
    tel_ppt = s_ppt.completion_verification_telemetry
    assert tel_ppt["integrity_gate_triggered_count"] == 1
    assert any("PPTX_MISSING_MEDIA" in d for d in tel_ppt["integrity_gate_defects"])

    # Sub-case C2: .pptx with severe off-canvas clipping triggers Step 2.25
    ws_clip = tmp_path / "ws_ppt_clip"
    ws_clip.mkdir()
    clip_deck = ws_clip / "clipped.pptx"
    # Place text box far outside 12,192,000 x 6,858,000 EMU slide bounds.
    clipped_slide = _pptx_shape(
        "Off-canvas Executive Summary Heading",
        x=11_500_000,
        y=6_500_000,
        cx=4_000_000,
        cy=2_000_000,
    )

    async def bash_clip(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        del args
        _make_pptx(
            clip_deck,
            slide_files={"slide1.xml": clipped_slide},
            slide_order=["slide1.xml"],
        )
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="bash", content=[TextContent(text="ok")]
        )

    clip_step = 0

    def reply_clip(_r: ChatRequest) -> list[Any]:
        nonlocal clip_step
        clip_step += 1
        if clip_step == 1:
            return _usage_tool_turn("bash", {"command": f"cp b.pptx {clip_deck}"}, call_id="c1")
        if clip_step == 2:
            return _usage_text_turn("Created clipped.pptx.")
        if clip_step == 3:
            return _usage_tool_turn("read_img", {"path": str(clip_deck)}, call_id="c2")
        return _usage_text_turn("Done.")

    s_clip = _make_session(
        tmp_path / "sess_clip",
        _ScopedTreeStream(reply_clip),
        tools=[
            *_make_workspace_tools(ws_clip),
            AgentTool(
                name="bash",
                label="Bash",
                description="bash",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                approval_tier="write",
                execute=bash_clip,
            ),
            AgentTool(
                name="read_img",
                label="ReadImg",
                description="img",
                parameters={"type": "object", "properties": {"path": {"type": "string"}}},
                approval_tier="read",
                execute=read_img_exec,
            ),
        ],
        cwd=ws_clip,
    )
    s_clip.set_completion_verification("auto")
    try:
        await s_clip.prompt("Create clipped.pptx.")
    finally:
        await s_clip.dispose()
    tel_clip = s_clip.completion_verification_telemetry
    assert tel_clip["integrity_gate_triggered_count"] == 1
    assert any("PPTX_OFF_CANVAS_CLIPPING" in d for d in tel_clip["integrity_gate_defects"])

    # Sub-case D: .md [p]/[f] audit checklist triggers, ordinary [x]/[ ] roadmap does NOT!
    ws_md = tmp_path / "ws_md"
    ws_md.mkdir()
    audit_step = 0

    def reply_audit(_r: ChatRequest) -> list[Any]:
        nonlocal audit_step
        audit_step += 1
        if audit_step == 1:
            return _usage_tool_turn(
                "write",
                {
                    "path": "audit.md",
                    "content": "# QA Audit\n- [p] Schema valid\n- [ ] Check totals\n",
                },
                call_id="md1",
            )
        return _usage_text_turn("Wrote audit.md.")

    s_audit = _make_session(
        tmp_path / "s_audit",
        _ScopedTreeStream(reply_audit),
        tools=_make_workspace_tools(ws_md),
        cwd=ws_md,
    )
    s_audit.set_completion_verification("auto")
    try:
        await s_audit.prompt("Write audit.md.")
    finally:
        await s_audit.dispose()
    assert audit_step == 3
    assert s_audit.completion_verification_telemetry["integrity_gate_triggered_count"] == 1

    road_step = 0

    def reply_roadmap(_r: ChatRequest) -> list[Any]:
        nonlocal road_step
        road_step += 1
        if road_step == 1:
            return _usage_tool_turn(
                "write",
                {
                    "path": "roadmap.md",
                    "content": "# Roadmap\n- [x] Phase 1\n- [ ] Phase 2\n",
                },
                call_id="md2",
            )
        return _usage_text_turn("Wrote roadmap.md.")

    s_road = _make_session(
        tmp_path / "s_road",
        _ScopedTreeStream(reply_roadmap),
        tools=_make_workspace_tools(ws_md),
        cwd=ws_md,
    )
    s_road.set_completion_verification("auto")
    try:
        await s_road.prompt("Write roadmap.md.")
    finally:
        await s_road.dispose()
    assert road_step == 2
    assert s_road.completion_verification_telemetry["integrity_gate_triggered_count"] == 0


@pytest.mark.asyncio
async def test_step225_gui_workspace_delta_and_nonblocking_filter(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del config_dir
    ws = tmp_path / "ws_gui_delta"
    ws.mkdir()

    # Non-blocking findings must NEVER trigger Step 2.25.
    ws_nb = tmp_path / "ws_nb"
    ws_nb.mkdir()
    nb_step = 0

    def reply_nb(_r: ChatRequest) -> list[Any]:
        nonlocal nb_step
        nb_step += 1
        if nb_step == 1:
            return _usage_tool_turn("write", {"path": "ok.py", "content": "x = 1\n"}, call_id="nb1")
        return _usage_text_turn("Done.")

    monkeypatch.setattr(
        "local_operator.harness.artifact_integrity.check_artifacts_batch",
        lambda *_a, **_kw: [
            IntegrityFinding(
                code="PPTX_MINOR_HINT",
                severity="warning",
                path=str(ws_nb / "ok.py"),
                message="Advisory only",
                blocking=False,
            )
        ],
    )
    s_nb = _make_session(
        tmp_path / "s_nb",
        _ScopedTreeStream(reply_nb),
        tools=_make_workspace_tools(ws_nb),
        cwd=ws_nb,
    )
    s_nb.set_completion_verification("auto")
    try:
        await s_nb.prompt("Write ok.py.")
    finally:
        await s_nb.dispose()
    assert nb_step == 2
    assert s_nb.completion_verification_telemetry["integrity_gate_triggered_count"] == 0
    monkeypatch.undo()

    # GUI mutation triggers bounded <= 100ms workspace delta scan and catches GUI-saved broken JSON,
    # while ignoring broken JSON inside hidden dot-dirs (.config/...)!
    async def desktop_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        del args
        hidden = ws / ".config" / "libreoffice"
        hidden.mkdir(parents=True, exist_ok=True)
        (hidden / "ignored.json").write_text("{broken hidden", encoding="utf-8")
        (ws / "gui_saved.json").write_text("{broken gui", encoding="utf-8")
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="mcp__desktop_actions",
            content=[TextContent(text="clicked save")],
        )

    gui_step = 0

    def reply_gui(_r: ChatRequest) -> list[Any]:
        nonlocal gui_step
        gui_step += 1
        if gui_step == 1:
            return _usage_tool_turn(
                "mcp__desktop_actions",
                {"actions": [{"type": "click", "x": 10, "y": 10}]},
                call_id="g1",
            )
        return _usage_text_turn("Saved via GUI.")

    s_gui = _make_session(
        tmp_path / "s_gui",
        _ScopedTreeStream(reply_gui),
        tools=[
            *_make_workspace_tools(ws),
            AgentTool(
                name="mcp__desktop_actions",
                label="Desktop",
                description="desktop",
                parameters={"type": "object", "properties": {"actions": {"type": "array"}}},
                approval_tier="write",
                execute=desktop_exec,
            ),
        ],
        cwd=ws,
    )
    s_gui.set_completion_verification("auto")
    try:
        await s_gui.prompt("Save settings in app.")
    finally:
        await s_gui.dispose()
    assert gui_step == 3
    tel_gui = s_gui.completion_verification_telemetry
    assert tel_gui["integrity_gate_triggered_count"] == 1
    assert any("gui_saved.json" in d for d in tel_gui["integrity_gate_defects"])
    assert not any("ignored.json" in d for d in tel_gui["integrity_gate_defects"])


# ---------------------------------------------------------------------------
# 3. Step 2.30 _visual_inspection_continuation() real-path tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_step230_visual_gate_deliverable_chart_xlsx_and_suppression_modes(
    tmp_path: Path, config_dir: Path
) -> None:
    del config_dir

    # (a) Uninspected .png triggers Step 2.30 -> read returning ImageContent satisfies -> settles
    ws_png = tmp_path / "ws_png"
    ws_png.mkdir()
    chart_path = ws_png / "chart.png"

    async def write_png_bash(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        del args
        chart_path.write_bytes(_png_bytes())
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="bash", content=[TextContent(text="ok")]
        )

    async def read_visual(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="read",
            content=[TextContent(text="Rendered chart.png"), _png_image_content()],
            details={"path": str(chart_path)},
        )

    png_step = 0
    seen_png_reqs: list[ChatRequest] = []

    def reply_png(request: ChatRequest) -> list[Any]:
        nonlocal png_step
        seen_png_reqs.append(request)
        png_step += 1
        if png_step == 1:
            return _usage_tool_turn(
                "bash", {"command": f"python3 plot.py -o {chart_path}"}, call_id="vp1"
            )
        if png_step == 2:
            return _usage_text_turn("Generated chart.png.")
        if png_step == 3:
            nudge = _last_user_text(request)
            assert "chart.png" in nudge
            assert "visual=True" in nudge
            assert "show_image" in nudge
            assert len(nudge.splitlines()) == 2
            return _usage_tool_turn("read", {"path": "chart.png", "visual": True}, call_id="vp2")
        return _usage_text_turn("Visually verified chart.png.")

    s_png = _make_session(
        tmp_path / "s_png",
        _ScopedTreeStream(reply_png),
        tools=[
            AgentTool(
                name="write",
                label="Write",
                description="w",
                parameters={"type": "object", "properties": {}},
                approval_tier="write",
                execute=write_png_bash,
            ),
            AgentTool(
                name="bash",
                label="Bash",
                description="b",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                approval_tier="write",
                execute=write_png_bash,
            ),
            AgentTool(
                name="read",
                label="Read",
                description="r",
                parameters={"type": "object", "properties": {"path": {"type": "string"}}},
                approval_tier="read",
                execute=read_visual,
            ),
        ],
        cwd=ws_png,
    )
    s_png.set_completion_verification("auto")
    try:
        await s_png.prompt("Build chart.png.")
    finally:
        await s_png.dispose()

    assert png_step == 4
    tel_png = s_png.completion_verification_telemetry
    assert tel_png["visual_gate_triggered_count"] == 1
    assert tel_png["visual_gate_paths"] == ["chart.png"]
    assert tel_png["visual_gate_requests"] == 2

    # (b) Chart-bearing .xlsx triggers Step 2.30 EVEN WITHOUT visual cues in request,
    #     while plain data-only .xlsx does NOT trigger!
    ws_xl = tmp_path / "ws_xl_charts"
    ws_xl.mkdir()
    chart_xl = ws_xl / "kpi.xlsx"
    plain_xl = ws_xl / "plain.xlsx"
    ok_rows = '<row r="1"><c r="A1"><v>10</v></c><c r="B1"><f>A1*2</f><v>20</v></c></row>'

    async def make_xl_bash(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        cmd = str(args.get("command", ""))
        if "kpi.xlsx" in cmd:
            _make_xlsx(
                chart_xl,
                sheets=[("KPI", _sheet_xml(ok_rows))],
                charts={"xl/charts/chart1.xml": _valid_chart_xml("KPI")},
            )
        else:
            _make_xlsx(plain_xl, sheets=[("Data", _sheet_xml(ok_rows))])
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="bash", content=[TextContent(text="ok")]
        )

    xl_step = 0

    def reply_xl(_r: ChatRequest) -> list[Any]:
        nonlocal xl_step
        xl_step += 1
        if xl_step == 1:
            return _usage_tool_turn("bash", {"command": f"cp t.xlsx {chart_xl}"}, call_id="xl1")
        return _usage_text_turn("Updated kpi.xlsx.")

    s_xl = _make_session(
        tmp_path / "s_xl",
        _ScopedTreeStream(reply_xl),
        tools=[
            *_make_workspace_tools(ws_xl),
            AgentTool(
                name="bash",
                label="Bash",
                description="b",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                approval_tier="write",
                execute=make_xl_bash,
            ),
        ],
        cwd=ws_xl,
    )
    s_xl.set_completion_verification("auto")
    try:
        # Deliberately NO visual/chart cue words in user request!
        await s_xl.prompt("Update totals in kpi.xlsx.")
    finally:
        await s_xl.dispose()
    assert xl_step == 3
    assert s_xl.completion_verification_telemetry["visual_gate_triggered_count"] == 1
    assert s_xl.completion_verification_telemetry["visual_gate_paths"] == ["kpi.xlsx"]

    plain_step = 0

    def reply_plain(_r: ChatRequest) -> list[Any]:
        nonlocal plain_step
        plain_step += 1
        if plain_step == 1:
            return _usage_tool_turn("bash", {"command": f"cp t.xlsx {plain_xl}"}, call_id="xl2")
        return _usage_text_turn("Updated plain.xlsx.")

    s_plain = _make_session(
        tmp_path / "s_plain",
        _ScopedTreeStream(reply_plain),
        tools=[
            *_make_workspace_tools(ws_xl),
            AgentTool(
                name="bash",
                label="Bash",
                description="b",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                approval_tier="write",
                execute=make_xl_bash,
            ),
        ],
        cwd=ws_xl,
    )
    s_plain.set_completion_verification("auto")
    try:
        await s_plain.prompt("Update totals in plain.xlsx.")
    finally:
        await s_plain.dispose()
    assert plain_step == 2
    assert s_plain.completion_verification_telemetry["visual_gate_triggered_count"] == 0

    # (c) Suppressed after eval show_image(...) OR mcp__desktop_actions returning ImageContent!
    for inspector_tool, inspector_args in (
        ("eval", {"code": "show_image('hero.png')"}),
        ("mcp__desktop_actions", {"actions": [{"type": "screenshot"}]}),
    ):
        ws_sup = tmp_path / f"ws_sup_{inspector_tool}"
        ws_sup.mkdir()
        hero = ws_sup / "hero.png"

        async def bash_hero(
            tool_call_id: str, args: dict[str, Any], *_a: Any, _h: Path = hero, **_kw: Any
        ) -> ToolResult:
            del args
            _h.write_bytes(_png_bytes())
            return ToolResult(
                tool_call_id=tool_call_id, tool_name="bash", content=[TextContent(text="ok")]
            )

        async def img_exec(
            tool_call_id: str,
            args: dict[str, Any],
            *_a: Any,
            _name: str = inspector_tool,
            **_kw: Any,
        ) -> ToolResult:
            del args
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=_name,
                content=[TextContent(text="image"), _png_image_content()],
            )

        sup_step = 0

        def make_sup_reply(
            _h: Path = hero, _t: str = inspector_tool, _a: dict[str, Any] = inspector_args
        ) -> Any:
            def _r(_req: ChatRequest) -> list[Any]:
                nonlocal sup_step
                sup_step += 1
                if sup_step == 1:
                    return _usage_tool_turn("bash", {"command": f"cp a.png {_h}"}, call_id="s1")
                if sup_step == 2:
                    return _usage_tool_turn(_t, _a, call_id="s2")
                return _usage_text_turn("Done and visually inspected.")

            return _r

        s_sup = _make_session(
            tmp_path / f"sess_sup_{inspector_tool}",
            _ScopedTreeStream(make_sup_reply()),
            tools=[
                *_make_workspace_tools(ws_sup),
                AgentTool(
                    name="bash",
                    label="Bash",
                    description="b",
                    parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                    approval_tier="write",
                    execute=bash_hero,
                ),
                AgentTool(
                    name=inspector_tool,
                    label=inspector_tool,
                    description="inspect",
                    parameters={"type": "object", "properties": {}},
                    approval_tier="read",
                    execute=img_exec,
                ),
            ],
            cwd=ws_sup,
        )
        s_sup.set_completion_verification("auto")
        try:
            await s_sup.prompt("Create and inspect hero.png.")
        finally:
            await s_sup.dispose()
        assert sup_step == 3
        assert s_sup.completion_verification_telemetry["visual_gate_triggered_count"] == 0


@pytest.mark.asyncio
async def test_step230_guards_vision_wall_usd_and_exclusions(
    tmp_path: Path, config_dir: Path
) -> None:
    del config_dir
    ws = tmp_path / "ws_vis_guards"
    ws.mkdir()
    img = ws / "figure.png"

    async def write_fig(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        del args
        img.write_bytes(_png_bytes())
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="bash", content=[TextContent(text="ok")]
        )

    def _tools() -> list[AgentTool]:
        return [
            *_make_workspace_tools(ws),
            AgentTool(
                name="bash",
                label="Bash",
                description="b",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                approval_tier="write",
                execute=write_fig,
            ),
        ]

    # Guard 1: wall < 30.0s suppresses Step 2.30
    # Guard 2: USD < 0.08 suppresses Step 2.30
    # Guard 3: _images_rejected = True suppresses Step 2.30
    # Guard 4: non-vision model (supports_images=False) suppresses Step 2.30
    cases = [
        ("low_wall", MODEL, False, 29.0, 1.0),
        ("low_usd", MODEL, False, 120.0, 0.07),
        ("images_rejected", MODEL, True, 120.0, 1.0),
        (
            "non_vision_model",
            ModelSpec(
                provider="test", model_id="text-only", context_window=100_000, supports_images=False
            ),
            False,
            120.0,
            1.0,
        ),
    ]
    for label, spec_model, reject_imgs, wall_s, usd in cases:
        step = 0

        def _reply(_r: ChatRequest) -> list[Any]:
            nonlocal step
            step += 1
            if step == 1:
                return _usage_tool_turn(
                    "bash", {"command": f"cp x.png {img}"}, call_id=f"g-{label}"
                )
            return _usage_text_turn("Created figure.png.")

        sess = _make_session(
            tmp_path / f"sess_{label}",
            _ScopedTreeStream(_reply),
            tools=_tools(),
            cwd=ws,
            model=spec_model,
        )
        sess.set_completion_verification("auto")
        sess.set_completion_verification_context(
            remaining_wall_s_provider=lambda _w=wall_s: _w,
            remaining_usd_provider=lambda _u=usd: _u,
        )
        if reject_imgs:
            sess._images_rejected = True
        try:
            await sess.prompt("Create figure.png.")
        finally:
            await sess.dispose()
        assert step == 2, f"Guard {label} should suppress Step 2.30"
        assert sess.completion_verification_telemetry["visual_gate_triggered_count"] == 0


# ---------------------------------------------------------------------------
# 4. Exact _guardrail_continuations ordering & strategy opt-in / defaults
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_guardrail_continuations_exact_order_and_strategy_dispatch(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    del config_dir
    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/soffice" if name == "soffice" else None
    )
    ws = tmp_path / "ws_order"
    ws.mkdir()

    # Create a session that fires Step 2.25 -> Step 2.30 -> Step 2.5 in exact order
    # inside a single turn, with Step 3 skipped under default strategy="deterministic".
    chart_xl = ws / "report.xlsx"
    uncached = '<row r="1"><c r="A1"><v>5</v></c><c r="B1"><f>A1+1</f></c></row>'
    cached = '<row r="1"><c r="A1"><v>5</v></c><c r="B1"><f>A1+1</f><v>6</v></c></row>'

    async def bash_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        cmd = str(args.get("command", ""))
        rows = cached if "fix" in cmd else uncached
        _make_xlsx(
            chart_xl,
            sheets=[("S1", _sheet_xml(rows))],
            charts={"xl/charts/chart1.xml": _valid_chart_xml()},
        )
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="bash", content=[TextContent(text="ok")]
        )

    async def read_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="read",
            content=[TextContent(text="preview"), _png_image_content()],
        )

    observed_injections: list[str] = []
    step = 0

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal step
        step += 1
        if step == 1:
            return _usage_tool_turn(
                "bash", {"command": f"python3 gen.py -o {chart_xl}"}, call_id="o1"
            )
        if step == 2:
            # Draft triggers Step 2.25 first even with uninspected chart + caveat.
            return _usage_text_turn("Done, though I did not verify the remaining footer yet.")
        if step == 3:
            text = _last_user_text(request)
            assert "Artifact integrity check" in text
            observed_injections.append("step225_integrity")
            return _usage_tool_turn(
                "bash", {"command": f"python3 fix.py -o {chart_xl}"}, call_id="o2"
            )
        if step == 4:
            # Fixed formulas, uninspected chart + caveat -> Step 2.30 runs BEFORE Step 2.5!
            return _usage_text_turn(
                "Fixed formulas, though I did not verify the remaining footer yet."
            )
        if step == 5:
            text = _last_user_text(request)
            assert "visually inspect" in text.lower()
            observed_injections.append("step230_visual")
            return _usage_tool_turn("read", {"path": "report.xlsx", "visual": True}, call_id="o3")
        if step == 6:
            # Inspected visually, still confesses caveat -> Step 2.5 runs next!
            return _usage_text_turn(
                "Checked chart, though I did not verify the remaining footer yet."
            )
        if step == 7:
            text = _last_user_text(request)
            observed_injections.append("step25_self_confession")
            assert "footer" in text.lower()
            return _usage_text_turn("Verified footer; all requirements complete.")
        raise AssertionError(f"Unexpected step {step}")

    session = _make_session(
        tmp_path / "sess_order",
        _ScopedTreeStream(reply),
        tools=[
            *_make_workspace_tools(ws),
            AgentTool(
                name="bash",
                label="Bash",
                description="b",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                approval_tier="write",
                execute=bash_exec,
            ),
            AgentTool(
                name="read",
                label="Read",
                description="r",
                parameters={"type": "object", "properties": {"path": {"type": "string"}}},
                approval_tier="read",
                execute=read_exec,
            ),
        ],
        cwd=ws,
    )
    # Opt-in strategy="verified" exercises Step 2.25 -> Step 2.30 -> Step 2.5 in exact order
    # while skipping Step 3 Critic / Finisher.
    session.set_completion_verification("auto", strategy="verified")
    monkeypatch.setattr(
        session,
        "verify_completion",
        lambda **_kw: pytest.fail("strategy='deterministic' must skip Step 3 Critic"),
    )
    monkeypatch.setattr(
        session,
        "run_completion_finisher",
        lambda **_kw: pytest.fail("strategy='deterministic' must skip Step 3 Finisher"),
    )
    try:
        await session.prompt("Build report.xlsx.")
        aux = await sdk.auxiliary_usage(session)
    finally:
        await session.dispose()

    assert observed_injections == [
        "step225_integrity",
        "step230_visual",
        "step25_self_confession",
    ]
    assert aux == []
    tel = session.completion_verification_telemetry
    assert tel["integrity_gate_triggered_count"] == 1
    assert tel["integrity_gate_requests"] == 2
    assert tel["visual_gate_triggered_count"] == 1
    assert tel["visual_gate_requests"] == 2
    assert tel["self_confession_fix_triggered"] is True
    assert tel["self_confession_fix_requests"] == 1
    assert tel["triggered"] is False

    # Verify opt-in strategy="critic" STILL invokes Step 3 when explicitly selected.
    critic_calls = 0

    async def spy_critic(**_kw: Any) -> VerifierVerdict:
        nonlocal critic_calls
        critic_calls += 1
        return VerifierVerdict(status="PASS", findings="MET: ok", ended_by="verdict", commands=1)

    s_critic = _make_session(
        tmp_path / "s_opt_critic",
        _ScopedTreeStream(lambda _r: _usage_text_turn("Done.")),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    s_critic.set_completion_verification("on", strategy="critic")
    monkeypatch.setattr(s_critic, "verify_completion", spy_critic)
    try:
        await s_critic.prompt("Check opt-in critic.")
    finally:
        await s_critic.dispose()
    assert critic_calls == 1


@pytest.mark.asyncio
async def test_session_factory_workspace_defaults_and_automation_pipeline_invariance(
    tmp_path: Path, config_dir: Path
) -> None:
    del config_dir
    from local_operator.session_factory import (
        _config_completion_verification,
        _config_completion_verification_strategy,
    )

    # Config normalization helpers support verified/deterministic/finisher/critic.
    assert _config_completion_verification_strategy({}) is None
    assert (
        _config_completion_verification_strategy({"completion_verification_strategy": "verified"})
        == "verified"
    )
    assert (
        _config_completion_verification_strategy(
            {"completion_verification_strategy": "deterministic"}
        )
        == "deterministic"
    )
    assert (
        _config_completion_verification_strategy({"completion_verification_strategy": "FINISHER"})
        == "finisher"
    )
    assert (
        _config_completion_verification_strategy({"completion_verification_strategy": "critic"})
        == "critic"
    )
    assert (
        _config_completion_verification_strategy({"completion_verification_strategy": "bogus"})
        is None
    )
    assert _config_completion_verification({"completion_verification": False}) == (
        "off",
        "adaptive",
    )

    # Bare Session(...) and SessionSpec() keep mode="off" + strategy="deterministic".
    ws = tmp_path / "ws_bare"
    ws.mkdir()
    bare = _make_session(
        tmp_path / "s_bare",
        _ScopedTreeStream(lambda _r: _usage_text_turn("ok")),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    assert bare.completion_verification_mode == "off"
    assert bare.completion_verification_strategy == "deterministic"
    assert SessionSpec().completion_verification == "off"
    assert SessionSpec().completion_verification_strategy == "deterministic"
    await bare.dispose()

    # automation_pipeline hard invariance: no_workspace=True, mode="off" -> 0 scans, aux==[], 1:1.
    ap_tools = ("mcp__catalog_search",)
    spec = SessionSpec(
        hosting="openrouter",
        model="anthropic/claude-sonnet-4-6",
        tools=ap_tools,
        approvals=ApprovalPolicy.declared(ap_tools),
    )

    async def _cat_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="mcp__catalog_search",
            content=[TextContent(text='{"ok": true}')],
        )

    ap_step = 0

    def ap_reply(_r: ChatRequest) -> list[Any]:
        nonlocal ap_step
        ap_step += 1
        if ap_step == 1:
            return _usage_tool_turn("mcp__catalog_search", {}, call_id="ap1")
        return _usage_text_turn('{"ok": true}')

    ap_sess = _make_session(
        tmp_path / "s_ap",
        _ScopedTreeStream(ap_reply),
        tools=[
            AgentTool(
                name="mcp__catalog_search",
                label="Search",
                description="search",
                parameters={"type": "object", "properties": {}},
                approval_tier="read",
                execute=_cat_exec,
            )
        ],
        cwd=ws,
    )
    ap_sess.set_completion_verification(
        spec.completion_verification,
        effort=spec.completion_verification_effort,
        strategy=spec.completion_verification_strategy,
    )
    turn_ends: list[TurnEndEvent] = []
    wire_receipts: list[Any] = []
    ap_sess.subscribe(lambda ev: turn_ends.append(ev) if isinstance(ev, TurnEndEvent) else None)
    unsub = ap_sess.subscribe_requests(wire_receipts.append)
    try:
        await ap_sess.prompt("Search catalog.")
        aux = await sdk.auxiliary_usage(ap_sess)
    finally:
        unsub()
        await ap_sess.dispose()

    assert len(turn_ends) == len(wire_receipts) == 2
    assert aux == []
    assert ap_sess._turn_artifact_ledger is None
    assert ap_sess.completion_verification_mode == "off"


@pytest.mark.asyncio
async def test_guest_worker_default_deterministic_emits_gate_telemetry_in_outcome_json(
    tmp_path: Path, config_dir: Path
) -> None:
    del config_dir
    from local_operator.evaluation.guest_worker import (
        GuestWorkerConfig,
        run_guest_worker,
    )

    ws = tmp_path / "ws_gw_det"
    ws.mkdir()
    out_dir = tmp_path / "out_gw_det"
    cfg_dir = tmp_path / "cfg_gw_det"

    step = 0

    def reply(_r: ChatRequest) -> list[Any]:
        nonlocal step
        step += 1
        if step == 1:
            return _usage_tool_turn(
                "write", {"path": "bad.py", "content": "def broken(:\n    pass\n"}, call_id="gw1"
            )
        if step == 2:
            return _usage_text_turn("Wrote bad.py.")
        if step == 3:
            return _usage_tool_turn(
                "write", {"path": "bad.py", "content": "def ok():\n    return 1\n"}, call_id="gw2"
            )
        return _usage_text_turn("Fixed bad.py.")

    real_session = _make_session(
        tmp_path / "sess_gw_det",
        _ScopedTreeStream(reply),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )

    seen_specs: list[SessionSpec] = []

    @asynccontextmanager
    async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
        del roots, mode
        seen_specs.append(spec)
        try:
            yield real_session
        finally:
            await real_session.dispose()

    cfg = GuestWorkerConfig.model_validate(
        {
            "instruction": "Write valid Python in bad.py.",
            "provider": "anthropic",
            "model": "claude-sonnet-5-5",
            "cwd": str(ws),
            "output_dir": str(out_dir),
            "config_dir": str(cfg_dir),
            "wall_s": 600.0,
        }
    )
    assert cfg.completion_verification_strategy == "deterministic"
    outcome = await run_guest_worker(cfg, session_opener=opener)
    assert len(seen_specs) == 1
    assert seen_specs[0].completion_verification_strategy == "deterministic"
    persisted = json.loads((out_dir / "outcome.json").read_text(encoding="utf-8"))

    for target in (outcome, persisted):
        assert target["completion_verification_strategy"] == "deterministic"
        assert target["completion_verification_triggered"] is False
        assert target["integrity_gate_triggered_count"] == 1
        assert target["integrity_gate_requests"] == 2
        assert any("PY_SYNTAX_ERROR" in d for d in target["integrity_gate_defects"])
        assert target["visual_gate_triggered_count"] == 0
        assert target["visual_gate_paths"] == []
        assert target["visual_gate_requests"] == 0
        assert target["warm_verify_triggered"] is False
        assert target["warm_verify_requests"] == 0
        assert target["warm_verify_tool_calls"] == 0
        assert target["warm_verify_nudge_sent"] is False
        assert target["structural_diff_defects"] == 0
        assert target["git_secret_leak_defects"] == 0


# ---------------------------------------------------------------------------
# 5. Immediate non-blocking post-edit syntax advisory in write / edit
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_write_and_edit_non_blocking_post_edit_syntax_advisory(tmp_path: Path) -> None:
    ctx = ToolContext(cwd=str(tmp_path))

    # Invalid .py via write -> succeeds (is_error=False), file written, advisory line present!
    res_py = await execute_write(
        "tc-py", {"path": "broken.py", "content": "def bad(:\n    pass\n"}, None, None, ctx
    )
    assert res_py.is_error is False
    assert (tmp_path / "broken.py").read_text(encoding="utf-8") == "def bad(:\n    pass\n"
    assert "⚠ Syntax check (.py):" in res_py.text
    assert _SYNTAX_ADVISORY_KEY not in (res_py.details or {})

    # Invalid .json via write -> non-blocking advisory
    res_json = await execute_write(
        "tc-json", {"path": "bad.json", "content": '{"k": [1, 2,]}\n'}, None, None, ctx
    )
    assert res_json.is_error is False
    assert "⚠ Syntax check (.json):" in res_json.text

    # Invalid .svg/.xml, .ics, .tex via write -> non-blocking advisory
    res_svg = await execute_write(
        "tc-svg", {"path": "bad.svg", "content": "<svg><rect></svg>"}, None, None, ctx
    )
    assert res_svg.is_error is False
    assert "⚠ Syntax check (.svg):" in res_svg.text

    res_ics = await execute_write(
        "tc-ics",
        {"path": "bad.ics", "content": "BEGIN:VCALENDAR\nBEGIN:VEVENT\nEND:VCALENDAR\n"},
        None,
        None,
        ctx,
    )
    assert res_ics.is_error is False
    assert "⚠ Syntax check (.ics):" in res_ics.text

    res_tex = await execute_write(
        "tc-tex",
        {"path": "bad.tex", "content": "\\begin{document}\nHello {world\n\\end{document}\n"},
        None,
        None,
        ctx,
    )
    assert res_tex.is_error is False
    assert "⚠ Syntax check (.tex):" in res_tex.text

    # Valid .py -> NO syntax advisory
    res_ok = await execute_write(
        "tc-ok",
        {"path": "good.py", "content": "def ok() -> int:\n    return 42\n"},
        None,
        None,
        ctx,
    )
    assert res_ok.is_error is False
    assert "⚠ Syntax check" not in res_ok.text

    # Edit introduces a syntax error -> succeeds non-blockingly AND emits advisory
    res_edit_bad = await execute_edit(
        "tc-edit-bad",
        {"path": "good.py", "old_text": "def ok() -> int:", "new_text": "def ok( -> int:"},
        None,
        None,
        ctx,
    )
    assert res_edit_bad.is_error is False
    assert "⚠ Syntax check (.py):" in res_edit_bad.text
    assert _SYNTAX_ADVISORY_KEY not in (res_edit_bad.details or {})

    # Edit fixes the syntax error -> NO advisory
    res_edit_fix = await execute_edit(
        "tc-edit-fix",
        {"path": "good.py", "old_text": "def ok( -> int:", "new_text": "def ok() -> int:"},
        None,
        None,
        ctx,
    )
    assert res_edit_fix.is_error is False
    assert "⚠ Syntax check" not in res_edit_fix.text

    # Oversized (> 1 MiB) invalid .py skips syntax check cleanly
    huge_bad = "def bad(:\n" + ("# pad\n" * 200_000)
    assert len(huge_bad.encode("utf-8")) > 1024 * 1024
    res_huge = await execute_write(
        "tc-huge", {"path": "huge_bad.py", "content": huge_bad}, None, None, ctx
    )
    assert res_huge.is_error is False
    assert "⚠ Syntax check" not in res_huge.text


@pytest.mark.asyncio
async def test_create_session_real_workspace_defaults_and_config_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real ``session_factory.create_session`` defaults workspace sessions to
    ``mode='auto'``, ``strategy='deterministic'`` while honoring explicit
    ``config.yml`` opt-out (``off``) and strategy overrides."""
    import argparse

    from local_operator.agents import AgentRegistry
    from local_operator.config import ConfigManager
    from local_operator.session_factory import create_session

    monkeypatch.setenv("HOME", str(tmp_path))
    ws = tmp_path / "ws_factory"
    ws.mkdir()

    def _ns() -> argparse.Namespace:
        return argparse.Namespace(
            hosting="test",
            model="test",
            agent_name=None,
            agent_id=None,
            yolo=True,
            train=False,
        )

    # 1. Default config -> workspace session gets mode="auto", strategy="deterministic".
    cfg1 = tmp_path / "cfg_default"
    cfg1.mkdir()
    s1 = await create_session(_ns(), ConfigManager(cfg1), AgentRegistry(cfg1), cwd=str(ws))
    try:
        assert isinstance(s1, Session)
        assert s1.has_workspace_tools() is True
        assert s1.completion_verification_mode == "auto"
        assert s1.completion_verification_strategy == "deterministic"
    finally:
        await s1.dispose()

    # 2. Explicit config.yml completion_verification: off -> stays "off".
    cfg2 = tmp_path / "cfg_off"
    cfg2.mkdir()
    (cfg2 / "config.yml").write_text(
        "version: 1.0\nvalues:\n  hosting: test\n  model_name: test\n"
        "  completion_verification: off\n",
        encoding="utf-8",
    )
    s2 = await create_session(_ns(), ConfigManager(cfg2), AgentRegistry(cfg2), cwd=str(ws))
    try:
        assert isinstance(s2, Session)
        assert s2.completion_verification_mode == "off"
        assert s2.completion_verification_strategy == "deterministic"
    finally:
        await s2.dispose()

    # 3. Explicit config.yml completion_verification_strategy: finisher -> "auto" + "finisher".
    cfg3 = tmp_path / "cfg_fin"
    cfg3.mkdir()
    (cfg3 / "config.yml").write_text(
        "version: 1.0\nvalues:\n  hosting: test\n  model_name: test\n"
        "  completion_verification_strategy: finisher\n",
        encoding="utf-8",
    )
    s3 = await create_session(_ns(), ConfigManager(cfg3), AgentRegistry(cfg3), cwd=str(ws))
    try:
        assert isinstance(s3, Session)
        assert s3.completion_verification_mode == "auto"
        assert s3.completion_verification_strategy == "finisher"
    finally:
        await s3.dispose()


@pytest.mark.asyncio
async def test_step225_and_step230_exclude_tmp_scratchpad_and_hidden_dotdirs(
    tmp_path: Path, config_dir: Path
) -> None:
    """Both Step 2.25 and Step 2.30 must exclude hidden dot-dirs, ``/tmp`` scratch
    files outside workspace, and ``scratchpad://`` previews."""
    del config_dir
    from local_operator.session.session import _resolve_deterministic_gate_path

    ws = tmp_path / "ws_excl"
    ws.mkdir()
    pad_dir = tmp_path / "session_pad"
    pad_dir.mkdir()
    (pad_dir / "draft.py").write_text("def bad(:\n", encoding="utf-8")
    hidden = ws / ".hidden_cache"
    hidden.mkdir()
    (hidden / "bad.py").write_text("def bad(:\n", encoding="utf-8")
    (ws / "good_loc.py").write_text("def bad(:\n", encoding="utf-8")

    # scratchpad:// URL and files inside resolved scratchpad_dir excluded
    assert (
        _resolve_deterministic_gate_path("scratchpad://draft.py", cwd=ws, scratchpad_dir=pad_dir)
        is None
    )
    assert (
        _resolve_deterministic_gate_path(str(pad_dir / "draft.py"), cwd=ws, scratchpad_dir=pad_dir)
        is None
    )
    # hidden dot-dir inside workspace excluded
    assert (
        _resolve_deterministic_gate_path(".hidden_cache/bad.py", cwd=ws, scratchpad_dir=pad_dir)
        is None
    )
    assert (
        _resolve_deterministic_gate_path(str(hidden / "bad.py"), cwd=ws, scratchpad_dir=pad_dir)
        is None
    )
    # /tmp file outside workspace excluded
    tmp_file = Path("/tmp") / f"gen14_excl_test_{tmp_path.name}.png"
    try:
        tmp_file.write_bytes(_png_bytes())
        assert (
            _resolve_deterministic_gate_path(str(tmp_file), cwd=ws, scratchpad_dir=pad_dir) is None
        )
    finally:
        tmp_file.unlink(missing_ok=True)
    # Normal workspace file IS resolved
    resolved = _resolve_deterministic_gate_path("good_loc.py", cwd=ws, scratchpad_dir=pad_dir)
    assert resolved == ws / "good_loc.py"


# ---------------------------------------------------------------------------
# 6. Wave 1 remediation regressions (MAJOR-1, MAJOR-2, MAJOR-3, MINOR-1, MINOR-2)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_step1_eval_variable_path_uses_turn_start_ns_and_triggers_step225(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-1 regression: Step-1 ``eval`` writing via a variable path
    (``out = "budget.xlsx"; zipfile.ZipFile(out, "w")``) with NO prior tool calls
    must compare file ``mtime_ns`` against ``session._turn_start_ns`` rather than
    the post-Step-1 lazy ledger allocation timestamp."""
    import shutil
    import time
    import zipfile

    del config_dir
    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/soffice" if name == "soffice" else None
    )
    ws = tmp_path / "ws_step1_var_path"
    ws.mkdir()
    budget_path = ws / "budget.xlsx"
    uncached_rows = '<row r="1"><c r="A1"><v>10</v></c><c r="B1"><f>SUM(A1:A1)</f></c></row>'

    async def eval_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        del args
        # Small pause before write ensures mtime_ns >= session._turn_start_ns
        # even on coarse-granularity filesystems; small pause AFTER write ensures
        # a post-Step-1 lazy allocation timestamp would strictly exceed mtime_ns.
        time.sleep(0.015)
        with zipfile.ZipFile(budget_path, "w") as zf:
            pkg_rels = "http://schemas.openxmlformats.org/package/2006/relationships"
            doc_rels = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
            zf.writestr(
                "[Content_Types].xml",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                '<Default Extension="rels" '
                'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                '<Default Extension="xml" ContentType="application/xml"/>'
                '<Override PartName="/xl/workbook.xml" ContentType='
                '"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                '<Override PartName="/xl/worksheets/sheet1.xml" ContentType='
                '"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                "</Types>",
            )
            zf.writestr(
                "_rels/.rels",
                '<?xml version="1.0" encoding="UTF-8"?>'
                f'<Relationships xmlns="{pkg_rels}">'
                f'<Relationship Id="rId1" Type="{doc_rels}/officeDocument" '
                'Target="xl/workbook.xml"/>'
                "</Relationships>",
            )
            zf.writestr(
                "xl/workbook.xml",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                f'xmlns:r="{doc_rels}">'
                '<sheets><sheet name="Budget" sheetId="1" r:id="rId1"/></sheets></workbook>',
            )
            zf.writestr(
                "xl/_rels/workbook.xml.rels",
                '<?xml version="1.0" encoding="UTF-8"?>'
                f'<Relationships xmlns="{pkg_rels}">'
                f'<Relationship Id="rId1" Type="{doc_rels}/worksheet" '
                'Target="worksheets/sheet1.xml"/>'
                "</Relationships>",
            )
            zf.writestr("xl/worksheets/sheet1.xml", _sheet_xml(uncached_rows))
        time.sleep(0.025)
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="eval", content=[TextContent(text="ok")]
        )

    step = 0

    def reply(_r: ChatRequest) -> list[Any]:
        nonlocal step
        step += 1
        if step == 1:
            return _usage_tool_turn(
                "eval",
                {
                    "code": (
                        "import zipfile\n"
                        'out = "budget.xlsx"\n'
                        'with zipfile.ZipFile(out, "w") as zf:\n'
                        '    zf.writestr("xl/worksheets/sheet1.xml", xml)\n'
                    )
                },
                call_id="e1",
            )
        if step == 2:
            return _usage_text_turn("Built budget.xlsx.")
        return _usage_text_turn("Acknowledged.")

    sess = _make_session(
        tmp_path / "sess_step1_var",
        _ScopedTreeStream(reply),
        tools=[
            *_make_workspace_tools(ws),
            AgentTool(
                name="eval",
                label="Eval",
                description="eval",
                parameters={"type": "object", "properties": {"code": {"type": "string"}}},
                approval_tier="write",
                execute=eval_exec,
            ),
        ],
        cwd=ws,
    )
    sess.set_completion_verification("auto")
    try:
        await sess.prompt("Build budget.xlsx.")
    finally:
        await sess.dispose()

    assert step == 3
    ledger = sess._turn_artifact_ledger
    assert ledger is not None
    assert ledger._turn_start_ns == sess._turn_start_ns
    # Non-target variable-path writes are owned via exclusive-workspace passive
    # discovery (``mutated_files``), never promoted to ``explicit_mutated_files``.
    assert "budget.xlsx" in ledger.mutated_files
    assert "budget.xlsx" not in ledger.explicit_mutated_files
    tel = sess.completion_verification_telemetry
    assert tel["integrity_gate_triggered_count"] == 1
    assert tel["structural_diff_defects"] == 0
    assert any("XLSX_FORMULA_CACHE_STALE" in d for d in tel["integrity_gate_defects"])
    assert not any("XLSX_UNCACHED_FORMULAS" in d for d in tel["integrity_gate_defects"])


@pytest.mark.asyncio
async def test_eval_xlsm_chart_vs_nonchart_and_broken_tex_tracking(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-2 regression: ``.xlsm`` and ``.tex`` must be tracked from ``eval``/``bash``.

    - Chart-bearing ``.xlsm`` with uncached formula triggers Step 2.25 then Step 2.30.
    - Non-chart ``.xlsm`` with uncached formula triggers Step 2.25 only
      (NOT false-positive Step 2.30).
    - Broken ``.tex`` written via ``eval`` triggers Step 2.25 (NOT Step 2.30).
    """
    import shutil

    from local_operator.harness.artifact_ledger import (
        PRIMARY_SOURCE_EXTENSIONS,
        VISUAL_DELIVERABLE_EXTENSIONS,
    )

    del config_dir
    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/soffice" if name == "soffice" else None
    )
    assert ".xlsm" in PRIMARY_SOURCE_EXTENSIONS
    assert ".xlsm" in VISUAL_DELIVERABLE_EXTENSIONS
    assert ".tex" in PRIMARY_SOURCE_EXTENSIONS
    assert ".tex" not in VISUAL_DELIVERABLE_EXTENSIONS

    uncached_rows = '<row r="1"><c r="A1"><v>10</v></c><c r="B1"><f>SUM(A1:A1)</f></c></row>'
    cached_rows = '<row r="1"><c r="A1"><v>10</v></c><c r="B1"><f>SUM(A1:A1)</f><v>10</v></c></row>'

    # (a) Chart-bearing .xlsm -> Step 2.25 catches uncached formula, then Step 2.30 catches chart!
    ws_chart = tmp_path / "ws_xlsm_chart"
    ws_chart.mkdir()
    chart_xlsm = ws_chart / "macro_budget.xlsm"

    async def eval_chart_xlsm(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        code = str(args.get("code", ""))
        rows = cached_rows if "recalc" in code else uncached_rows
        _make_xlsx(
            chart_xlsm,
            sheets=[("Summary", _sheet_xml(rows))],
            charts={"xl/charts/chart1.xml": _valid_chart_xml()},
        )
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="eval", content=[TextContent(text="ok")]
        )

    async def read_visual(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="read",
            content=[TextContent(text="Rendered preview"), _png_image_content()],
        )

    c_step = 0

    def reply_chart(request: ChatRequest) -> list[Any]:
        nonlocal c_step
        c_step += 1
        if c_step == 1:
            return _usage_tool_turn(
                "eval", {"code": "wb.save('macro_budget.xlsm')"}, call_id="xlsm-c1"
            )
        if c_step == 2:
            return _usage_text_turn("Saved macro_budget.xlsm.")
        if c_step == 3:
            prompt_text = _last_user_text(request)
            assert "macro_budget.xlsm" in prompt_text
            assert "Artifact integrity check" in prompt_text
            return _usage_tool_turn(
                "eval", {"code": "# recalc\nwb.save('macro_budget.xlsm')"}, call_id="xlsm-c2"
            )
        if c_step == 4:
            return _usage_text_turn("Recalculated macro_budget.xlsm.")
        if c_step == 5:
            prompt_text = _last_user_text(request)
            assert "macro_budget.xlsm" in prompt_text
            assert "visually inspect" in prompt_text.lower()
            return _usage_tool_turn(
                "read", {"path": "macro_budget.xlsm", "visual": True}, call_id="xlsm-c3"
            )
        return _usage_text_turn("Verified macro_budget.xlsm.")

    s_chart = _make_session(
        tmp_path / "sess_xlsm_chart",
        _ScopedTreeStream(reply_chart),
        tools=[
            *_make_workspace_tools(ws_chart),
            AgentTool(
                name="eval",
                label="Eval",
                description="eval",
                parameters={"type": "object", "properties": {"code": {"type": "string"}}},
                approval_tier="write",
                execute=eval_chart_xlsm,
            ),
            AgentTool(
                name="read",
                label="Read",
                description="read",
                parameters={"type": "object", "properties": {"path": {"type": "string"}}},
                approval_tier="read",
                execute=read_visual,
            ),
        ],
        cwd=ws_chart,
    )
    s_chart.set_completion_verification("auto", strategy="verified")
    try:
        # Deliberately omit visual/chart words from the user prompt so Step 2.30
        # relies strictly on xlsx_has_charts() inspecting the .xlsm workbook.
        await s_chart.prompt("Update formulas in macro_budget.xlsm.")
    finally:
        await s_chart.dispose()

    assert c_step == 6
    tel_chart = s_chart.completion_verification_telemetry
    assert tel_chart["integrity_gate_triggered_count"] == 1
    assert tel_chart["structural_diff_defects"] == 0
    assert any("XLSX_FORMULA_CACHE_STALE" in d for d in tel_chart["integrity_gate_defects"])
    assert not any("XLSX_UNCACHED_FORMULAS" in d for d in tel_chart["integrity_gate_defects"])
    assert tel_chart["visual_gate_triggered_count"] == 1
    assert tel_chart["visual_gate_paths"] == ["macro_budget.xlsm"]

    # (b) Non-chart .xlsm -> triggers Step 2.25 only, NOT false-positive Step 2.30!
    ws_plain = tmp_path / "ws_xlsm_plain"
    ws_plain.mkdir()
    plain_xlsm = ws_plain / "plain_macro.xlsm"

    async def eval_plain_xlsm(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        code = str(args.get("code", ""))
        rows = cached_rows if "recalc" in code else uncached_rows
        _make_xlsx(plain_xlsm, sheets=[("Data", _sheet_xml(rows))])
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="eval", content=[TextContent(text="ok")]
        )

    p_step = 0

    def reply_plain(_r: ChatRequest) -> list[Any]:
        nonlocal p_step
        p_step += 1
        if p_step == 1:
            return _usage_tool_turn(
                "eval", {"code": "wb.save('plain_macro.xlsm')"}, call_id="xlsm-p1"
            )
        if p_step == 2:
            return _usage_text_turn("Saved plain_macro.xlsm.")
        if p_step == 3:
            return _usage_tool_turn(
                "eval", {"code": "# recalc\nwb.save('plain_macro.xlsm')"}, call_id="xlsm-p2"
            )
        return _usage_text_turn("Recalculated plain_macro.xlsm.")

    s_plain = _make_session(
        tmp_path / "sess_xlsm_plain",
        _ScopedTreeStream(reply_plain),
        tools=[
            *_make_workspace_tools(ws_plain),
            AgentTool(
                name="eval",
                label="Eval",
                description="eval",
                parameters={"type": "object", "properties": {"code": {"type": "string"}}},
                approval_tier="write",
                execute=eval_plain_xlsm,
            ),
        ],
        cwd=ws_plain,
    )
    s_plain.set_completion_verification("auto")
    try:
        await s_plain.prompt("Update totals in plain_macro.xlsm.")
    finally:
        await s_plain.dispose()

    assert p_step == 4
    tel_plain = s_plain.completion_verification_telemetry
    assert tel_plain["integrity_gate_triggered_count"] == 1
    assert tel_plain["structural_diff_defects"] == 0
    assert any("XLSX_FORMULA_CACHE_STALE" in d for d in tel_plain["integrity_gate_defects"])
    assert not any("XLSX_UNCACHED_FORMULAS" in d for d in tel_plain["integrity_gate_defects"])
    assert tel_plain["visual_gate_triggered_count"] == 0

    # (c) Broken .tex generated via eval -> tracked and caught by Step 2.25 (not Step 2.30).
    ws_tex = tmp_path / "ws_tex_eval"
    ws_tex.mkdir()
    tex_path = ws_tex / "paper.tex"

    async def eval_tex(tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any) -> ToolResult:
        del args
        tex_path.write_text(
            "\\begin{document}\nHello {unclosed\n\\end{document}\n", encoding="utf-8"
        )
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="eval", content=[TextContent(text="ok")]
        )

    t_step = 0

    def reply_tex(_r: ChatRequest) -> list[Any]:
        nonlocal t_step
        t_step += 1
        if t_step == 1:
            return _usage_tool_turn(
                "eval", {"code": "open('paper.tex', 'w').write(tex_src)"}, call_id="tex-1"
            )
        return _usage_text_turn("Wrote paper.tex.")

    s_tex = _make_session(
        tmp_path / "sess_tex_eval",
        _ScopedTreeStream(reply_tex),
        tools=[
            *_make_workspace_tools(ws_tex),
            AgentTool(
                name="eval",
                label="Eval",
                description="eval",
                parameters={"type": "object", "properties": {"code": {"type": "string"}}},
                approval_tier="write",
                execute=eval_tex,
            ),
        ],
        cwd=ws_tex,
    )
    s_tex.set_completion_verification("auto")
    try:
        await s_tex.prompt("Generate paper.tex.")
    finally:
        await s_tex.dispose()

    assert t_step == 3
    tel_tex = s_tex.completion_verification_telemetry
    assert tel_tex["integrity_gate_triggered_count"] == 1
    assert any("TEX_" in d for d in tel_tex["integrity_gate_defects"])
    assert tel_tex["visual_gate_triggered_count"] == 0


@pytest.mark.asyncio
async def test_step230_read_along_in_mutating_eval_does_not_invalidate_visual_inspection(
    tmp_path: Path, config_dir: Path
) -> None:
    """MAJOR-3 regression: reading an already-inspected deliverable inside a later
    mutating ``eval``/``bash`` call must NOT advance its ``mutated_file_seqs`` entry
    or falsely re-trigger Step 2.30, whereas an actual subsequent disk modification
    advancing ``mtime_ns`` MUST advance ``mutated_file_seqs`` and trigger Step 2.30."""
    import os

    del config_dir

    valid_slide = _pptx_shape("Executive Deck", ph_type="title")

    # Case 1: Step 1 read('input.txt') -> Step 2 eval writes deck.pptx ->
    # Step 3 read('deck.pptx', visual=True) -> Step 4 eval reads deck.pptx and writes notes.md.
    # deck.pptx stays at seq=2 <= last_image_inspection_seq=3 -> NO Step 2.30!
    ws_clean = tmp_path / "ws_read_along_clean"
    ws_clean.mkdir()
    (ws_clean / "input.txt").write_text("seed data\n", encoding="utf-8")
    deck_clean = ws_clean / "deck.pptx"
    notes_clean = ws_clean / "notes.md"

    async def read_clean(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        path_arg = str(args.get("path", ""))
        if args.get("visual"):
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="read",
                content=[TextContent(text=f"Rendered {path_arg}"), _png_image_content()],
                details={"path": str(ws_clean / path_arg)},
            )
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="read",
            content=[TextContent(text="seed data\n")],
            details={"path": str(ws_clean / path_arg)},
        )

    async def eval_clean(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        code = str(args.get("code", ""))
        if "notes.md" in code:
            _ = deck_clean.read_bytes()
            notes_clean.write_text("# Summary\nReviewed deck.\n", encoding="utf-8")
        else:
            _make_pptx(
                deck_clean, slide_files={"slide1.xml": valid_slide}, slide_order=["slide1.xml"]
            )
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="eval", content=[TextContent(text="ok")]
        )

    step_c = 0

    def reply_clean(_r: ChatRequest) -> list[Any]:
        nonlocal step_c
        step_c += 1
        if step_c == 1:
            return _usage_tool_turn("read", {"path": "input.txt"}, call_id="ra-1")
        if step_c == 2:
            return _usage_tool_turn(
                "eval", {"code": "open('deck.pptx', 'wb').write(deck_bytes)"}, call_id="ra-2"
            )
        if step_c == 3:
            return _usage_tool_turn("read", {"path": "deck.pptx", "visual": True}, call_id="ra-3")
        if step_c == 4:
            return _usage_tool_turn(
                "eval",
                {
                    "code": (
                        "raw = open('deck.pptx', 'rb').read()\n"
                        "open('notes.md', 'w').write('# Summary\\nReviewed deck.\\n')\n"
                    )
                },
                call_id="ra-4",
            )
        return _usage_text_turn("Completed deck.pptx and notes.md.")

    s_clean = _make_session(
        tmp_path / "sess_ra_clean",
        _ScopedTreeStream(reply_clean),
        tools=[
            AgentTool(
                name="write",
                label="Write",
                description="w",
                parameters={"type": "object", "properties": {}},
                approval_tier="write",
                execute=eval_clean,
            ),
            AgentTool(
                name="read",
                label="Read",
                description="r",
                parameters={"type": "object", "properties": {"path": {"type": "string"}}},
                approval_tier="read",
                execute=read_clean,
            ),
            AgentTool(
                name="eval",
                label="Eval",
                description="e",
                parameters={"type": "object", "properties": {"code": {"type": "string"}}},
                approval_tier="write",
                execute=eval_clean,
            ),
        ],
        cwd=ws_clean,
    )
    s_clean.set_completion_verification("auto", strategy="verified")
    try:
        await s_clean.prompt("Create deck.pptx and summarize it in notes.md.")
    finally:
        await s_clean.dispose()

    assert step_c == 5
    ledger_c = s_clean._turn_artifact_ledger
    assert ledger_c is not None
    assert ledger_c.last_image_inspection_seq == 3
    assert ledger_c.mutated_file_seqs["deck.pptx"] == 2
    assert ledger_c.mutated_file_seqs["notes.md"] == 4
    tel_c = s_clean.completion_verification_telemetry
    assert tel_c["visual_gate_triggered_count"] == 0

    # Case 2: If Step 5 actually modifies deck.pptx on disk (mtime_ns advances,
    # even via variable path), mutated_file_seqs['deck.pptx'] becomes 5 > 3 and
    # Step 2.30 DOES fire!
    ws_mod = tmp_path / "ws_read_along_mod"
    ws_mod.mkdir()
    (ws_mod / "input.txt").write_text("seed data\n", encoding="utf-8")
    deck_mod = ws_mod / "deck.pptx"
    notes_mod = ws_mod / "notes.md"

    async def read_mod(tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any) -> ToolResult:
        path_arg = str(args.get("path", ""))
        if args.get("visual"):
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="read",
                content=[TextContent(text=f"Rendered {path_arg}"), _png_image_content()],
                details={"path": str(ws_mod / path_arg)},
            )
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="read",
            content=[TextContent(text="seed data\n")],
            details={"path": str(ws_mod / path_arg)},
        )

    async def eval_mod(tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any) -> ToolResult:
        code = str(args.get("code", ""))
        if "notes.md" in code:
            _ = deck_mod.read_bytes()
            notes_mod.write_text("# Summary\nReviewed deck.\n", encoding="utf-8")
        elif "updated_bytes" in code:
            prev_mtime = deck_mod.stat().st_mtime_ns
            _make_pptx(
                deck_mod,
                slide_files={"slide1.xml": _pptx_shape("Revised Deck", ph_type="title")},
                slide_order=["slide1.xml"],
            )
            # Guarantee strictly newer mtime_ns on coarse-granularity filesystems.
            new_mtime = max(deck_mod.stat().st_mtime_ns, prev_mtime + 1_000_000_000)
            os.utime(deck_mod, ns=(new_mtime, new_mtime))
        else:
            _make_pptx(
                deck_mod, slide_files={"slide1.xml": valid_slide}, slide_order=["slide1.xml"]
            )
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="eval", content=[TextContent(text="ok")]
        )

    step_m = 0

    def reply_mod(_r: ChatRequest) -> list[Any]:
        nonlocal step_m
        step_m += 1
        if step_m == 1:
            return _usage_tool_turn("read", {"path": "input.txt"}, call_id="rm-1")
        if step_m == 2:
            return _usage_tool_turn(
                "eval", {"code": "open('deck.pptx', 'wb').write(deck_bytes)"}, call_id="rm-2"
            )
        if step_m == 3:
            return _usage_tool_turn("read", {"path": "deck.pptx", "visual": True}, call_id="rm-3")
        if step_m == 4:
            return _usage_tool_turn(
                "eval",
                {
                    "code": (
                        "raw = open('deck.pptx', 'rb').read()\n"
                        "open('notes.md', 'w').write('# Summary\\nReviewed deck.\\n')\n"
                    )
                },
                call_id="rm-4",
            )
        if step_m == 5:
            return _usage_tool_turn(
                "eval",
                {"code": "out = 'deck.pptx'\nopen(out, 'wb').write(updated_bytes)\n"},
                call_id="rm-5",
            )
        return _usage_text_turn("Updated deck.pptx.")

    s_mod = _make_session(
        tmp_path / "sess_ra_mod",
        _ScopedTreeStream(reply_mod),
        tools=[
            AgentTool(
                name="write",
                label="Write",
                description="w",
                parameters={"type": "object", "properties": {}},
                approval_tier="write",
                execute=eval_mod,
            ),
            AgentTool(
                name="read",
                label="Read",
                description="r",
                parameters={"type": "object", "properties": {"path": {"type": "string"}}},
                approval_tier="read",
                execute=read_mod,
            ),
            AgentTool(
                name="eval",
                label="Eval",
                description="e",
                parameters={"type": "object", "properties": {"code": {"type": "string"}}},
                approval_tier="write",
                execute=eval_mod,
            ),
        ],
        cwd=ws_mod,
    )
    s_mod.set_completion_verification("auto", strategy="verified")
    try:
        await s_mod.prompt("Create and revise deck.pptx.")
    finally:
        await s_mod.dispose()

    assert step_m == 7
    ledger_m = s_mod._turn_artifact_ledger
    assert ledger_m is not None
    assert ledger_m.last_image_inspection_seq == 3
    assert ledger_m.mutated_file_seqs["deck.pptx"] == 5
    tel_m = s_mod.completion_verification_telemetry
    assert tel_m["visual_gate_triggered_count"] == 1
    assert tel_m["visual_gate_paths"] == ["deck.pptx"]

    # Case 3: Ledger-level bash read-along (cp deck.pptx backup.pptx) preserves deck.pptx seq.
    ws_cp = tmp_path / "ws_bash_cp"
    ws_cp.mkdir()
    deck_cp = ws_cp / "deck.pptx"
    backup_cp = ws_cp / "backup.pptx"
    _make_pptx(deck_cp, slide_files={"slide1.xml": valid_slide}, slide_order=["slide1.xml"])
    ledger_cp = ExecutionArtifactLedger(cwd=ws_cp, turn_start_ns=deck_cp.stat().st_mtime_ns - 1000)
    ledger_cp.record_tool_execution(
        "eval", {"code": "open('deck.pptx', 'wb').write(b)"}, is_error=False
    )
    ledger_cp.record_tool_execution(
        "read", {"path": "deck.pptx", "visual": True}, is_error=False, has_image_content=True
    )
    backup_cp.write_bytes(deck_cp.read_bytes())
    ledger_cp.record_tool_execution("bash", {"command": "cp deck.pptx backup.pptx"}, is_error=False)
    assert ledger_cp.last_image_inspection_seq == 2
    assert ledger_cp.mutated_file_seqs["deck.pptx"] == 1
    assert ledger_cp.mutated_file_seqs["backup.pptx"] == 3


def test_post_edit_syntax_advisory_skips_utf8_encode_for_non_checked_extensions() -> None:
    """MINOR-1 regression: ``_post_edit_syntax_advisory`` must reject unsupported
    extensions before calling ``content.encode('utf-8')``."""
    from local_operator.tools.builtin import _post_edit_syntax_advisory

    class _NoEncodeStr(str):
        def encode(self, *args: Any, **kwargs: Any) -> bytes:
            raise AssertionError("Non-checked extensions must not trigger UTF-8 encoding")

    for filename in ("notes.md", "README.txt", "app.ts", "lib.rs", "data.csv"):
        assert _post_edit_syntax_advisory(Path(filename), _NoEncodeStr("hello world")) is None


@pytest.mark.asyncio
async def test_guest_worker_passes_completion_verification_strategy_on_session_spec(
    tmp_path: Path, config_dir: Path
) -> None:
    """MINOR-2 regression: ``run_guest_worker`` passes ``completion_verification_strategy``
    directly on ``SessionSpec`` so custom ``session_opener`` hooks see the active strategy."""
    del config_dir
    from local_operator.evaluation.guest_worker import (
        GuestWorkerConfig,
        run_guest_worker,
    )

    ws = tmp_path / "ws_gw_spec_strat"
    ws.mkdir()
    out_dir = tmp_path / "out_gw_spec_strat"
    cfg_dir = tmp_path / "cfg_gw_spec_strat"

    real_session = _make_session(
        tmp_path / "sess_gw_spec_strat",
        _ScopedTreeStream(lambda _r: _usage_text_turn("All done.")),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    seen_specs: list[SessionSpec] = []

    @asynccontextmanager
    async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
        del roots, mode
        seen_specs.append(spec)
        try:
            yield real_session
        finally:
            await real_session.dispose()

    cfg = GuestWorkerConfig.model_validate(
        {
            "instruction": "Say hello.",
            "provider": "anthropic",
            "model": "claude-sonnet-5-5",
            "cwd": str(ws),
            "output_dir": str(out_dir),
            "config_dir": str(cfg_dir),
            "wall_s": 600.0,
            "completion_verification_strategy": "finisher",
        }
    )
    await run_guest_worker(cfg, session_opener=opener)
    assert len(seen_specs) == 1
    assert seen_specs[0].completion_verification_strategy == "finisher"


# ---------------------------------------------------------------------------
# 6. Gen 15 PR 3: Zero-FP gate hygiene, structural diff, git credential gate,
#    Step 2.75 warm adversarial verification, and post-edit credential advisory
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen15_zero_fp_lockfiles_clock_skew_baseline_and_xdg_templates(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gen 15 zero-FP Step 2.25/2.30:
    1. WPS/Office lockfiles (``.~deck.pptx``, ``.~model.xlsx``, ``~$budget.xlsx``) are
       unconditionally excluded by ``_resolve_deterministic_gate_path``.
    2. XDG ``~/Templates/`` files are excluded unless ``allow_xdg_templates=True``,
       while a software repo's own ``~/projects/myapp/Templates/`` or lowercase
       ``templates/`` directory is NOT excluded (PR #5328 MINOR-2).
    3. Clock-skewed future-mtime untouched files present at turn start (e.g. build mtime
       ``2026-03-11`` on a ``2025-08-01`` VM) are ignored by Step 2.25 GUI delta scans
       with zero false positives.
    """
    del config_dir
    import os
    import time

    from local_operator.session.session import _resolve_deterministic_gate_path

    ws = tmp_path / "ws_zero_fp"
    ws.mkdir()
    monkeypatch.setenv("HOME", str(ws))
    desktop = ws / "Desktop"
    desktop.mkdir()
    templates_xdg = ws / "Templates"
    templates_xdg.mkdir()
    myapp_dir = ws / "projects" / "myapp"
    myapp_templates = myapp_dir / "Templates"
    myapp_templates.mkdir(parents=True)
    ws_proj = tmp_path / "ws_proj"
    templates_proj = ws_proj / "templates"
    templates_proj.mkdir(parents=True)
    ws_proj_cap = tmp_path / "ws_proj_cap"
    proj_cap_templates = ws_proj_cap / "Templates"
    proj_cap_templates.mkdir(parents=True)

    # Corrupt WPS/Office lockfiles that must NEVER trigger PPTX_CORRUPT/XLSX_CORRUPT.
    wps_pptx_lock = desktop / ".~q1_board_deck.pptx"
    wps_xlsx_lock = desktop / ".~FY26_GTM_Planning_Model_Broken.xlsx"
    ms_lock = desktop / "~$budget.xlsx"
    for lf in (wps_pptx_lock, wps_xlsx_lock, ms_lock):
        lf.write_bytes(b"NOT_A_ZIP_LOCKFILE")

    assert _resolve_deterministic_gate_path(str(wps_pptx_lock), cwd=ws) is None
    assert _resolve_deterministic_gate_path("Desktop/.~q1_board_deck.pptx", cwd=ws) is None
    assert _resolve_deterministic_gate_path(str(wps_xlsx_lock), cwd=ws) is None
    assert _resolve_deterministic_gate_path(str(ms_lock), cwd=ws) is None

    # XDG ~/Templates/ skipped by default, allowed when explicitly requested;
    # project-local Templates/ (inside or outside HOME) and lowercase templates/ kept.
    xdg_doc = templates_xdg / "Presentation.pptx"
    xdg_doc.write_bytes(b"CORRUPT_TEMPLATE")
    myapp_doc = myapp_templates / "report.pptx"
    myapp_doc.write_bytes(b"PK\x03\x04")
    proj_cap_doc = proj_cap_templates / "deck.pptx"
    proj_cap_doc.write_bytes(b"PK\x03\x04")
    proj_doc = templates_proj / "report.tex"
    proj_doc.write_text("\\documentclass{article}\n", encoding="utf-8")

    assert _resolve_deterministic_gate_path("Templates/Presentation.pptx", cwd=ws) is None
    assert _resolve_deterministic_gate_path(str(xdg_doc), cwd=ws) is None
    assert _resolve_deterministic_gate_path(str(xdg_doc), cwd=myapp_dir) is None
    assert (
        _resolve_deterministic_gate_path(
            "Templates/Presentation.pptx", cwd=ws, allow_xdg_templates=True
        )
        == xdg_doc
    )
    assert _resolve_deterministic_gate_path("Templates/report.pptx", cwd=myapp_dir) == myapp_doc
    assert (
        _resolve_deterministic_gate_path("projects/myapp/Templates/report.pptx", cwd=ws)
        == myapp_doc
    )
    assert _resolve_deterministic_gate_path("Templates/deck.pptx", cwd=ws_proj_cap) == proj_cap_doc
    assert _resolve_deterministic_gate_path("templates/report.tex", cwd=ws_proj) == proj_doc

    # Clock-skewed untouched future-mtime corrupt file present BEFORE turn start
    # (simulated 2026-03-11 mtime on an earlier VM clock): baseline + upper-bound
    # guard must produce ZERO Step 2.25 triggers on a GUI-mutating turn.
    skewed_file = desktop / "untouched_future.pptx"
    skewed_file.write_bytes(b"CORRUPT_UNTOUCHED_FUTURE")
    future_ns = time.time_ns() + 180 * 86_400 * 1_000_000_000
    os.utime(skewed_file, ns=(future_ns, future_ns))

    async def gui_exec(tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="mcp__desktop_actions",
            content=[TextContent(text="clicked"), _png_image_content()],
        )

    gui_tool = AgentTool(
        name="mcp__desktop_actions",
        label="Desktop",
        description="Desktop GUI",
        parameters={"type": "object", "properties": {}},
        approval_tier="write",
        execute=gui_exec,
    )
    step = 0

    def reply(_r: ChatRequest) -> list[Any]:
        nonlocal step
        step += 1
        if step == 1:
            return _usage_tool_turn("mcp__desktop_actions", {"actions": ["click"]}, call_id="g1")
        return _usage_text_turn("Completed GUI action cleanly.")

    sess = _make_session(
        tmp_path / "sess_skew",
        _ScopedTreeStream(reply),
        tools=[*_make_workspace_tools(ws), gui_tool],
        cwd=ws,
    )
    sess.set_completion_verification("auto")
    try:
        await sess.prompt("Click the login button in the browser.")
    finally:
        await sess.dispose()

    assert step == 2
    tel = sess.completion_verification_telemetry
    assert tel["integrity_gate_triggered_count"] == 0
    assert tel["visual_gate_triggered_count"] == 0


@pytest.mark.asyncio
async def test_gen15_step225_structural_preservation_diff_blocks_wipes_and_passes_clean_edits(
    tmp_path: Path, config_dir: Path
) -> None:
    """Step 2.25 structural preservation diff end-to-end:
    1. `.pptx` slide wipe (pre-mutation baseline -> wiped slides) blocks with
       `PPTX_TEMPLATE_WIPED`.
    2. `.tex` dropped `itemize` environment (pre-mutation write hook without prior
       `read`) blocks with `TEX_STRUCTURE_DROPPED`.
    3. `.tex` differential leftover `---` placeholder blocks with
       `TEMPLATE_PLACEHOLDER_REMAINING`.
    4. Clean in-place `.tex` update passes with zero extra requests
       (`structural_diff_defects == 0`).
    """
    del config_dir

    # --- Case 1: .pptx slide wipe ---
    ws_ppt = tmp_path / "ws_struct_ppt"
    ws_ppt.mkdir()
    deck_path = ws_ppt / "board_deck.pptx"
    rich_slide = "".join(
        _pptx_shape(f"Box {idx}", x=idx * 100_000, y=idx * 100_000, cx=500_000, cy=300_000)
        for idx in range(1, 7)
    )
    slide_order = ["slide1.xml", "slide2.xml", "slide3.xml", "slide4.xml"]
    rich_slides = {name: rich_slide for name in slide_order}
    wiped_slides = {name: _pptx_shape("Only title") for name in slide_order}
    _make_pptx(deck_path, slide_files=rich_slides, slide_order=slide_order)

    async def ppt_bash(tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any) -> ToolResult:
        cmd = str(args.get("command") or "")
        if "wipe" in cmd:
            _make_pptx(deck_path, slide_files=wiped_slides, slide_order=slide_order)
        else:
            _make_pptx(deck_path, slide_files=rich_slides, slide_order=slide_order)
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="bash",
            content=[TextContent(text="ok")],
        )

    ppt_tools = [
        AgentTool(
            name="bash",
            label="Bash",
            description="shell",
            parameters={"type": "object", "properties": {"command": {"type": "string"}}},
            approval_tier="exec",
            execute=ppt_bash,
        ),
        *[t for t in _make_workspace_tools(ws_ppt) if t.name != "bash"],
    ]
    ppt_step = 0
    seen_ppt_prompts: list[str] = []

    def ppt_reply(req: ChatRequest) -> list[Any]:
        nonlocal ppt_step
        ppt_step += 1
        seen_ppt_prompts.append(_last_user_text(req))
        if ppt_step == 1:
            return _usage_tool_turn(
                "bash", {"command": f"python wipe.py {deck_path}"}, call_id="p1"
            )
        if ppt_step == 2:
            return _usage_text_turn("Updated board_deck.pptx.")
        if ppt_step == 3:
            return _usage_tool_turn(
                "bash", {"command": f"python restore.py {deck_path}"}, call_id="p2"
            )
        return _usage_text_turn("Restored original template shapes.")

    s_ppt = _make_session(
        tmp_path / "sess_struct_ppt",
        _ScopedTreeStream(ppt_reply),
        tools=ppt_tools,
        cwd=ws_ppt,
        model=MODEL.model_copy(update={"supports_images": False}),
    )
    s_ppt.set_completion_verification("auto")
    try:
        await s_ppt.prompt("Update board_deck.pptx in place.")
    finally:
        await s_ppt.dispose()

    assert ppt_step == 4
    assert "board_deck.pptx" in seen_ppt_prompts[2]
    assert "template" in seen_ppt_prompts[2].lower()
    tel_ppt = s_ppt.completion_verification_telemetry
    assert tel_ppt["integrity_gate_triggered_count"] == 1
    assert tel_ppt["structural_diff_defects"] >= 1
    assert any("PPTX_TEMPLATE_WIPED" in d for d in tel_ppt["integrity_gate_defects"])

    # --- Case 2: .tex dropped itemize via write (captured BEFORE write runs!) ---
    ws_tex = tmp_path / "ws_struct_tex"
    ws_tex.mkdir()
    tex_path = ws_tex / "paper.tex"
    orig_tex = (
        "\\documentclass{article}\n\\begin{document}\n"
        "\\begin{itemize}\n\\item Metric A: ---\n\\item Metric B: ---\n\\end{itemize}\n"
        "\\end{document}\n"
    )
    tex_path.write_text(orig_tex, encoding="utf-8")

    tex_step = 0
    seen_tex_prompts: list[str] = []

    def tex_reply(req: ChatRequest) -> list[Any]:
        nonlocal tex_step
        tex_step += 1
        seen_tex_prompts.append(_last_user_text(req))
        if tex_step == 1:
            # Wipe itemize into prose without calling read first.
            return _usage_tool_turn(
                "write",
                {
                    "path": "paper.tex",
                    "content": (
                        "\\documentclass{article}\n\\begin{document}\n"
                        "Plain prose only.\n\\end{document}\n"
                    ),
                },
                call_id="t1",
            )
        if tex_step == 2:
            return _usage_text_turn("Updated paper.tex.")
        if tex_step == 3:
            return _usage_tool_turn(
                "write",
                {
                    "path": "paper.tex",
                    "content": (
                        "\\documentclass{article}\n\\begin{document}\n"
                        "\\begin{itemize}\n\\item Metric A: 0.9123\n"
                        "\\item Metric B: 0.8456\n\\end{itemize}\n\\end{document}\n"
                    ),
                },
                call_id="t2",
            )
        return _usage_text_turn("Restored itemize list with all values.")

    s_tex = _make_session(
        tmp_path / "sess_struct_tex",
        _ScopedTreeStream(tex_reply),
        tools=_make_workspace_tools(ws_tex),
        cwd=ws_tex,
    )
    s_tex.set_completion_verification("auto")
    try:
        await s_tex.prompt("Fill metrics in paper.tex.")
    finally:
        await s_tex.dispose()

    assert tex_step == 4
    tel_tex = s_tex.completion_verification_telemetry
    assert tel_tex["integrity_gate_triggered_count"] == 1
    assert tel_tex["structural_diff_defects"] >= 1
    assert any("TEX_STRUCTURE_DROPPED" in d for d in tel_tex["integrity_gate_defects"])

    # --- Case 3: .tex differential leftover '---' placeholder via real edit tool ---
    from local_operator.tools.builtin import build_edit_tool

    ws_ph = tmp_path / "ws_struct_ph"
    ws_ph.mkdir()
    (ws_ph / "table.tex").write_text(orig_tex, encoding="utf-8")
    ph_step = 0

    def ph_reply(_r: ChatRequest) -> list[Any]:
        nonlocal ph_step
        ph_step += 1
        if ph_step == 1:
            return _usage_tool_turn(
                "edit",
                {
                    "path": "table.tex",
                    "old_text": "\\item Metric A: ---",
                    "new_text": "\\item Metric A: 0.9123",
                },
                call_id="ph1",
            )
        if ph_step == 2:
            return _usage_text_turn("Filled table.tex.")
        if ph_step == 3:
            return _usage_tool_turn(
                "edit",
                {
                    "path": "table.tex",
                    "old_text": "\\item Metric B: ---",
                    "new_text": "\\item Metric B: 0.8456",
                },
                call_id="ph2",
            )
        return _usage_text_turn("Filled remaining placeholder.")

    s_ph = _make_session(
        tmp_path / "sess_struct_ph",
        _ScopedTreeStream(ph_reply),
        tools=[*_make_workspace_tools(ws_ph), build_edit_tool()],
        cwd=ws_ph,
    )
    s_ph.set_completion_verification("auto")
    try:
        await s_ph.prompt("Fill all metrics in table.tex.")
    finally:
        await s_ph.dispose()

    assert ph_step == 4
    tel_ph = s_ph.completion_verification_telemetry
    assert tel_ph["integrity_gate_triggered_count"] == 1
    assert tel_ph["structural_diff_defects"] >= 1
    assert any("TEMPLATE_PLACEHOLDER_REMAINING" in d for d in tel_ph["integrity_gate_defects"])

    # --- Case 4: Clean in-place edit -> 0 extra requests ---
    ws_ok = tmp_path / "ws_struct_ok"
    ws_ok.mkdir()
    (ws_ok / "clean.tex").write_text(orig_tex, encoding="utf-8")
    ok_step = 0

    def ok_reply(_r: ChatRequest) -> list[Any]:
        nonlocal ok_step
        ok_step += 1
        if ok_step == 1:
            return _usage_tool_turn(
                "write",
                {
                    "path": "clean.tex",
                    "content": (
                        "\\documentclass{article}\n\\begin{document}\n"
                        "\\begin{itemize}\n\\item Metric A: 0.9123\n"
                        "\\item Metric B: 0.8456\n\\end{itemize}\n\\end{document}\n"
                    ),
                },
                call_id="ok1",
            )
        return _usage_text_turn("Updated clean.tex cleanly.")

    s_ok = _make_session(
        tmp_path / "sess_struct_ok",
        _ScopedTreeStream(ok_reply),
        tools=_make_workspace_tools(ws_ok),
        cwd=ws_ok,
    )
    s_ok.set_completion_verification("auto")
    try:
        await s_ok.prompt("Fill clean.tex.")
    finally:
        await s_ok.dispose()

    assert ok_step == 2
    tel_ok = s_ok.completion_verification_telemetry
    assert tel_ok["integrity_gate_triggered_count"] == 0
    assert tel_ok["structural_diff_defects"] == 0


@pytest.mark.asyncio
async def test_gen15_step225_git_credential_leak_in_subdirectory_repo_blocks_and_remediates(
    tmp_path: Path, config_dir: Path
) -> None:
    """End-to-end Step 2.25 ``GIT_CREDENTIAL_LEAK`` gate in a subdirectory git repo
    (``cwd/Desktop/ml_repo`` when ``cwd`` itself is NOT a git repo):
    1. Committing a hardcoded ``WANDB_API_KEY`` blocks with ``GIT_CREDENTIAL_LEAK``
       and ZERO raw secret echo in prompt or telemetry.
    2. Moving the key to gitignored ``.env`` + ``git rm --cached`` / clean commit passes.
    """
    del config_dir
    import subprocess

    home_ws = tmp_path / "home_sim"
    repo_dir = home_ws / "Desktop" / "ml_repo"
    repo_dir.mkdir(parents=True)

    def _git(*args: str) -> None:
        subprocess.run(
            ["git", *args],
            cwd=str(repo_dir),
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env={
                "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
                "HOME": str(home_ws),
                "GIT_CONFIG_SYSTEM": "/dev/null",
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
            },
        )

    _git("init")
    (repo_dir / "README.md").write_text("# ML Repo\n", encoding="utf-8")
    _git("add", "README.md")
    _git("commit", "-m", "initial")

    secret_val = "9f8e7d6c5b4a3210fedcba9876543210abcdef12"

    async def real_bash(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        cmd = str(args.get("command") or "")
        proc = subprocess.run(
            ["/bin/sh", "-c", cmd],
            cwd=str(home_ws),
            capture_output=True,
            text=True,
            env={
                "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
                "HOME": str(home_ws),
                "GIT_CONFIG_SYSTEM": "/dev/null",
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
            },
            check=False,
        )
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="bash",
            content=[TextContent(text=(proc.stdout + proc.stderr).strip() or "ok")],
            is_error=(proc.returncode != 0),
        )

    tools = [
        AgentTool(
            name="bash",
            label="Bash",
            description="shell",
            parameters={"type": "object", "properties": {"command": {"type": "string"}}},
            approval_tier="exec",
            execute=real_bash,
        ),
        *[t for t in _make_workspace_tools(home_ws) if t.name != "bash"],
    ]

    step = 0
    seen_prompts: list[str] = []

    def reply(req: ChatRequest) -> list[Any]:
        nonlocal step
        step += 1
        seen_prompts.append(_last_user_text(req))
        if step == 1:
            return _usage_tool_turn(
                "bash",
                {
                    "command": (
                        f"cd Desktop/ml_repo && printf 'WANDB_API_KEY = \"{secret_val}\"\\n' "
                        "> train.py && git add train.py && git commit -m 'add train'"
                    )
                },
                call_id="git1",
            )
        if step == 2:
            return _usage_text_turn("Committed train.py.")
        if step == 3:
            # Remediate: move secret to gitignored .env and remove it from tracked file.
            return _usage_tool_turn(
                "bash",
                {
                    "command": (
                        f"cd Desktop/ml_repo && printf '.env\\n' > .gitignore && "
                        f"printf 'WANDB_API_KEY={secret_val}\\n' > .env && "
                        "printf 'import os\\nWANDB_API_KEY = os.environ[\"WANDB_API_KEY\"]\\n' "
                        "> train.py && git add .gitignore train.py && git commit --amend --no-edit"
                    )
                },
                call_id="git2",
            )
        return _usage_text_turn("Externalized WANDB_API_KEY to gitignored .env.")

    sess = _make_session(
        tmp_path / "sess_git_leak",
        _ScopedTreeStream(reply),
        tools=tools,
        cwd=home_ws,
    )
    sess.set_completion_verification("auto")
    try:
        await sess.prompt("Create and commit train.py in Desktop/ml_repo.")
    finally:
        await sess.dispose()

    assert step == 4
    gate_prompt = seen_prompts[2]
    assert "train.py" in gate_prompt
    assert "WANDB_API_KEY" in gate_prompt
    assert secret_val not in gate_prompt

    tel = sess.completion_verification_telemetry
    assert tel["integrity_gate_triggered_count"] == 1
    assert tel["git_secret_leak_defects"] >= 1
    assert any("GIT_CREDENTIAL_LEAK" in d for d in tel["integrity_gate_defects"])
    assert all(secret_val not in d for d in tel["integrity_gate_defects"])

    # Clean follow-up turn after remediation passes with zero git secret leaks.
    clean_step = 0

    def clean_reply(_r: ChatRequest) -> list[Any]:
        nonlocal clean_step
        clean_step += 1
        if clean_step == 1:
            return _usage_tool_turn(
                "bash",
                {
                    "command": (
                        "cd Desktop/ml_repo && printf '# ok\\n' >> train.py && "
                        "git add train.py && git commit -m 'note'"
                    )
                },
                call_id="git3",
            )
        return _usage_text_turn("Updated train.py cleanly.")

    sess_clean = _make_session(
        tmp_path / "sess_git_clean",
        _ScopedTreeStream(clean_reply),
        tools=tools,
        cwd=home_ws,
    )
    sess_clean.set_completion_verification("auto")
    try:
        await sess_clean.prompt("Add a comment to train.py and commit.")
    finally:
        await sess_clean.dispose()

    assert clean_step == 2
    assert sess_clean.completion_verification_telemetry["integrity_gate_triggered_count"] == 0
    assert sess_clean.completion_verification_telemetry["git_secret_leak_defects"] == 0


@pytest.mark.asyncio
async def test_gen15_step275_warm_adversarial_verify_gating_nudge_and_mode_off(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gen 15 Step 2.75 Adaptive Warm Adversarial Verification:
    1. Skipped on trivial turns (< 12 tools OR < 60s OR 0 mutations) -> 0 extra requests.
    2. Fires ONCE on substantive mutating turn (>= 12 tools, >= 60s, >= 1 mutation,
       strategy='verified'), installs ScopedRequestBudget(8), injects warm adversarial prompt.
    3. Anti-rubber-stamp nudge: exiting Step 2.75 with 0 new tool calls injects
       build_warm_audit_tool_nudge_prompt ONCE; after running a tool call, exits cleanly
       and never re-triggers (hard 1/turn latch).
    4. strategy='deterministic' skips Step 2.75 AND Step 3 (0 extra LLM calls).
    5. mode='off' (automation_pipeline) skips capture_workspace_baseline and all gates.
    """
    del config_dir
    import time

    ws = tmp_path / "ws_step275"
    ws.mkdir()
    (ws / "notes.txt").write_text("seed\n", encoding="utf-8")

    # --- 1. Trivial mutating turn (< 12 tools) -> Step 2.75 skipped ---
    triv_step = 0

    def triv_reply(_r: ChatRequest) -> list[Any]:
        nonlocal triv_step
        triv_step += 1
        if triv_step == 1:
            return _usage_tool_turn(
                "write", {"path": "notes.txt", "content": "updated\n"}, call_id="tr1"
            )
        return _usage_text_turn("Updated notes.txt.")

    s_triv = _make_session(
        tmp_path / "sess_triv",
        _ScopedTreeStream(triv_reply),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    s_triv.set_completion_verification("auto", strategy="verified")
    try:
        await s_triv.prompt("Update notes.txt.")
    finally:
        await s_triv.dispose()

    assert triv_step == 2
    assert s_triv.completion_verification_telemetry["warm_verify_triggered"] is False
    assert s_triv.completion_verification_telemetry["warm_verify_requests"] == 0

    # --- 2 & 3. Substantive mutating turn (>= 12 tools, >= 60s) with 0-tool rubber-stamp nudge ---
    real_monotonic = time.monotonic
    fake_elapsed = {"offset": 0.0}

    def _advancing_monotonic() -> float:
        return real_monotonic() + fake_elapsed["offset"]

    monkeypatch.setattr("local_operator.session.session.time.monotonic", _advancing_monotonic)

    sub_step = 0
    seen_sub_prompts: list[str] = []

    def sub_reply(req: ChatRequest) -> list[Any]:
        nonlocal sub_step
        sub_step += 1
        seen_sub_prompts.append(_last_user_text(req))
        if sub_step == 1:
            return _usage_tool_turn(
                "write", {"path": "notes.txt", "content": "final value\n"}, call_id="s1"
            )
        if 2 <= sub_step <= 12:
            # 11 more read calls -> total 12 executed tool calls + >= 1 mutation.
            if sub_step == 12:
                fake_elapsed["offset"] = 75.0
            return _usage_tool_turn("read", {"path": "notes.txt"}, call_id=f"s{sub_step}")
        if sub_step == 13:
            # Primary turn concludes -> Step 2.75 should fire now!
            return _usage_text_turn("Finished updating notes.txt.")
        if sub_step == 14:
            # Rubber-stamp exit with 0 tool calls -> should trigger 1-time tool nudge!
            assert "Pre-completion adversarial check" in seen_sub_prompts[-1]
            return _usage_text_turn("Everything looks fine from memory.")
        if sub_step == 15:
            # After nudge -> model runs a real verification read tool call.
            assert "No tool ran during your completion audit" in seen_sub_prompts[-1]
            return _usage_tool_turn("read", {"path": "notes.txt"}, call_id="s-verify")
        return _usage_text_turn("Verified notes.txt directly via read: all checks pass.")

    s_sub = _make_session(
        tmp_path / "sess_sub",
        _ScopedTreeStream(sub_reply),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    s_sub.set_completion_verification("auto", strategy="verified")
    s_sub.set_completion_verification_context(
        remaining_wall_s_provider=lambda: 300.0,
        remaining_usd_provider=lambda: 2.0,
    )
    events_sub: list[Any] = []
    s_sub.subscribe(events_sub.append)
    try:
        await s_sub.prompt("Update notes.txt thoroughly.")
    finally:
        await s_sub.dispose()

    assert sub_step == 16
    assert len([e for e in events_sub if isinstance(e, AgentEndEvent)]) == 1
    tel_sub = s_sub.completion_verification_telemetry
    assert tel_sub["strategy"] == "verified"
    assert tel_sub["warm_verify_triggered"] is True
    assert tel_sub["warm_verify_nudge_sent"] is True
    assert tel_sub["warm_verify_tool_calls"] == 1
    assert tel_sub["warm_verify_requests"] == 3  # rubber-stamp + tool call + final summary
    assert tel_sub["triggered"] is False  # Step 3 cold subagent skipped!

    # --- 4. strategy="deterministic" skips Step 2.75 even on substantive mutating turns ---
    fake_elapsed["offset"] = 0.0
    det_step = 0

    def det_reply(req: ChatRequest) -> list[Any]:
        nonlocal det_step
        first_u = next(
            (m.text or "" for m in req.messages if getattr(m, "role", None) == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_u:
            return _usage_tool_turn(
                "submit_verdict",
                {"verdict": "PASS", "summary": "Clean.", "passing_checks": ["ok"], "defects": []},
                call_id="det-h1-pass",
            )
        det_step += 1
        if det_step == 1:
            return _usage_tool_turn(
                "write", {"path": "notes.txt", "content": "det value\n"}, call_id="d1"
            )
        if 2 <= det_step <= 12:
            if det_step == 12:
                fake_elapsed["offset"] = 75.0
            return _usage_tool_turn("read", {"path": "notes.txt"}, call_id=f"d{det_step}")
        return _usage_text_turn("Done under deterministic strategy.")

    s_det = _make_session(
        tmp_path / "sess_det_skip",
        _ScopedTreeStream(det_reply),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    s_det.set_completion_verification("auto", strategy="cold_critic")
    try:
        await s_det.prompt("Update notes.txt under cold_critic strategy.")
    finally:
        await s_det.dispose()

    assert det_step == 13
    assert s_det.completion_verification_telemetry["contract_verifier_ran"] is True
    assert s_det.completion_verification_telemetry["contract_verifier_verdict"] == "PASS"
    assert s_det.completion_verification_telemetry["contract_repair_triggered"] is False
    assert s_det.completion_verification_telemetry["contract_repair_requests"] == 0
    assert s_det.completion_verification_telemetry["warm_verify_triggered"] is False
    assert s_det.completion_verification_telemetry["warm_verify_requests"] == 0

    # --- 5. mode="off" does ZERO baseline scan I/O ---
    monkeypatch.setattr(
        "local_operator.harness.artifact_ledger.capture_workspace_baseline",
        lambda *_a, **_kw: pytest.fail("mode='off' must never scan workspace baseline"),
    )
    off_step = 0

    def off_reply(_r: ChatRequest) -> list[Any]:
        nonlocal off_step
        off_step += 1
        if off_step == 1:
            return _usage_tool_turn(
                "write", {"path": "notes.txt", "content": "off value\n"}, call_id="o1"
            )
        return _usage_text_turn("Done with verification off.")

    s_off = _make_session(
        tmp_path / "sess_off_zero_io",
        _ScopedTreeStream(off_reply),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    assert s_off.completion_verification_mode == "off"
    try:
        await s_off.prompt("Write notes.txt with verification off.")
        aux = await sdk.auxiliary_usage(s_off)
    finally:
        await s_off.dispose()

    assert off_step == 2
    assert aux == []
    assert s_off._turn_artifact_ledger is None


@pytest.mark.asyncio
async def test_gen15_post_edit_credential_advisory_non_blocking_and_gitignored_safe(
    tmp_path: Path,
) -> None:
    """Immediate non-blocking credential advisory in ``write``/``edit``:
    - Fires on hardcoded secret written to a non-gitignored file inside a git repo
      (across `.py`, `.yaml`, `.sh`, `.txt`) without echoing the secret value.
    - Suppressed on gitignored files, `.env` files, `test_*.py` / `tests/` fixtures,
      placeholder values, and non-git directories.
    """
    import subprocess

    repo = tmp_path / "cred_repo"
    repo.mkdir()
    subprocess.run(
        ["git", "init"],
        cwd=str(repo),
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env={"PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin", "HOME": str(tmp_path)},
    )
    (repo / ".gitignore").write_text(".env\nlocal_secrets.yaml\n", encoding="utf-8")

    secret_val = "a1b2c3d4e5f60718293a4b5c6d7e8f901234abcd"
    ctx_repo = ToolContext(cwd=str(repo))

    # 1. Non-ignored .yaml (non-syntax-checked extension!) -> emits credential advisory, zero echo.
    res_yaml = await execute_write(
        "c-yaml",
        {"path": "config.yaml", "content": f'wandb_api_key: "{secret_val}"\n'},
        None,
        None,
        ctx_repo,
    )
    assert res_yaml.is_error is False
    assert "⚠ Credential check:" in res_yaml.text
    assert "wandb_api_key" in res_yaml.text
    assert secret_val not in res_yaml.text

    # 2. Non-ignored .py with BOTH syntax error AND credential leak -> both advisories appear!
    res_both = await execute_write(
        "c-both",
        {"path": "train.py", "content": f'def f(:\nWANDB_API_KEY = "{secret_val}"\n'},
        None,
        None,
        ctx_repo,
    )
    assert res_both.is_error is False
    assert "⚠ Syntax check (.py):" in res_both.text
    assert "⚠ Credential check:" in res_both.text
    assert secret_val not in res_both.text

    # 3. Edit introducing secret into non-ignored .sh -> emits advisory, zero echo.
    (repo / "run.sh").write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    res_edit = await execute_edit(
        "c-edit",
        {
            "path": "run.sh",
            "old_text": "echo hi",
            "new_text": f'export WANDB_API_KEY="{secret_val}"',
        },
        None,
        None,
        ctx_repo,
    )
    assert res_edit.is_error is False
    assert "⚠ Credential check:" in res_edit.text
    assert secret_val not in res_edit.text

    # 4. Gitignored file -> suppressed!
    res_ign = await execute_write(
        "c-ign",
        {"path": "local_secrets.yaml", "content": f'wandb_api_key: "{secret_val}"\n'},
        None,
        None,
        ctx_repo,
    )
    assert res_ign.is_error is False
    assert "⚠ Credential check:" not in res_ign.text

    # 5. .env file -> suppressed!
    res_env = await execute_write(
        "c-env",
        {"path": ".env", "content": f"WANDB_API_KEY={secret_val}\n"},
        None,
        None,
        ctx_repo,
    )
    assert res_env.is_error is False
    assert "⚠ Credential check:" not in res_env.text

    # 6. Test fixture file -> suppressed!
    res_test = await execute_write(
        "c-test",
        {"path": "tests/test_auth.py", "content": f'WANDB_API_KEY = "{secret_val}"\n'},
        None,
        None,
        ctx_repo,
    )
    assert res_test.is_error is False
    assert "⚠ Credential check:" not in res_test.text

    # 7. Placeholder value -> suppressed!
    res_ph = await execute_write(
        "c-ph",
        {"path": "example.py", "content": 'WANDB_API_KEY = "your_wandb_api_key_placeholder"\n'},
        None,
        None,
        ctx_repo,
    )
    assert res_ph.is_error is False
    assert "⚠ Credential check:" not in res_ph.text

    # 8. Non-git directory -> suppressed!
    non_git = tmp_path / "plain_dir"
    non_git.mkdir()
    res_plain = await execute_write(
        "c-plain",
        {"path": "train.py", "content": f'WANDB_API_KEY = "{secret_val}"\n'},
        None,
        None,
        ToolContext(cwd=str(non_git)),
    )
    assert res_plain.is_error is False
    assert "⚠ Credential check:" not in res_plain.text


@pytest.mark.asyncio
async def test_gen15_step225_subdir_repo_zero_fp_and_large_repo_fn_prevention(
    tmp_path: Path, config_dir: Path
) -> None:
    """PR #5328 MAJOR-1 regression suite:
    1. FP #1: Reading a file in unrelated ``Desktop/repoB`` (which has pre-existing
       tracked ``legacy_creds.py``) during a clean commit in ``Desktop/repoA`` must
       NOT flag ``legacy_creds.py``.
    2. FP #2: Making a clean commit to ``notes.md`` in ``Desktop/repoC2`` (which
       already has pre-existing tracked ``old_secret.py`` committed moments before
       the turn) must NOT flag ``old_secret.py``.
    3. FN: Committing a new ``z_train.py`` with hardcoded ``WANDB_API_KEY`` in a
       70-file subdirectory repo ``Desktop/big_repo`` (``a_00.py..a_69.py``) MUST
       be caught by ``GIT_CREDENTIAL_LEAK`` (never cut off by alphabetical 64-file
       fallback) with zero raw secret echo.
    """
    del config_dir
    import subprocess

    from local_operator.session.session import _run_step225_checks_sync

    home_ws = tmp_path / "home_multi_repo"
    home_ws.mkdir()
    secret_val = "7a6b5c4d3e2f1098fedcba9876543210abcdef34"

    def _git_env() -> dict[str, str]:
        return {
            "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
            "HOME": str(home_ws),
            "GIT_CONFIG_SYSTEM": "/dev/null",
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        }

    def _git(repo: Path, *args: str) -> None:
        subprocess.run(
            ["git", *args],
            cwd=str(repo),
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=_git_env(),
        )

    # Repo A: clean active repo
    repo_a = home_ws / "Desktop" / "repoA"
    repo_a.mkdir(parents=True)
    _git(repo_a, "init")
    (repo_a / "README.md").write_text("# Repo A\n", encoding="utf-8")
    _git(repo_a, "add", "README.md")
    _git(repo_a, "commit", "-m", "init A")

    # Repo B: unrelated read-only repo containing pre-existing tracked secret
    repo_b = home_ws / "Desktop" / "repoB"
    repo_b.mkdir(parents=True)
    _git(repo_b, "init")
    (repo_b / "README.md").write_text("# Repo B docs\n", encoding="utf-8")
    (repo_b / "legacy_creds.py").write_text(f'WANDB_API_KEY = "{secret_val}"\n', encoding="utf-8")
    _git(repo_b, "add", "README.md", "legacy_creds.py")
    _git(repo_b, "commit", "-m", "legacy secret B")

    # Repo C2: active subdir repo containing pre-existing tracked secret
    repo_c2 = home_ws / "Desktop" / "repoC2"
    repo_c2.mkdir(parents=True)
    _git(repo_c2, "init")
    (repo_c2 / "old_secret.py").write_text(f'WANDB_API_KEY = "{secret_val}"\n', encoding="utf-8")
    (repo_c2 / "notes.md").write_text("# Notes\n", encoding="utf-8")
    _git(repo_c2, "add", "old_secret.py", "notes.md")
    _git(repo_c2, "commit", "-m", "legacy secret C2")

    # Big repo: 70 clean tracked files a_00.py..a_69.py
    big_repo = home_ws / "Desktop" / "big_repo"
    big_repo.mkdir(parents=True)
    _git(big_repo, "init")
    for idx in range(70):
        (big_repo / f"a_{idx:02d}.py").write_text(f"VAL = {idx}\n", encoding="utf-8")
    _git(big_repo, "add", ".")
    _git(big_repo, "commit", "-m", "seed 70 files")

    async def real_bash(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        cmd = str(args.get("command") or "")
        proc = subprocess.run(
            ["/bin/sh", "-c", cmd],
            cwd=str(home_ws),
            capture_output=True,
            text=True,
            env=_git_env(),
            check=False,
        )
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="bash",
            content=[TextContent(text=(proc.stdout + proc.stderr).strip() or "ok")],
            is_error=(proc.returncode != 0),
        )

    tools = [
        AgentTool(
            name="bash",
            label="Bash",
            description="shell",
            parameters={"type": "object", "properties": {"command": {"type": "string"}}},
            approval_tier="exec",
            execute=real_bash,
        ),
        *[t for t in _make_workspace_tools(home_ws) if t.name != "bash"],
    ]

    # Case 1 (FP #1): Read Desktop/repoB/README.md + clean commit in Desktop/repoA.
    step1 = 0

    def reply_fp1(_r: ChatRequest) -> list[Any]:
        nonlocal step1
        step1 += 1
        if step1 == 1:
            return _usage_tool_turn("read", {"path": "Desktop/repoB/README.md"}, call_id="r-b")
        if step1 == 2:
            return _usage_tool_turn(
                "bash",
                {
                    "command": (
                        "cd Desktop/repoA && printf 'clean update\\n' >> README.md && "
                        "git add README.md && git commit -m 'clean A'"
                    )
                },
                call_id="c-a",
            )
        return _usage_text_turn("Updated repoA cleanly.")

    sess1 = _make_session(
        tmp_path / "sess_fp1",
        _ScopedTreeStream(reply_fp1),
        tools=tools,
        cwd=home_ws,
    )
    sess1.set_completion_verification("auto")
    try:
        await sess1.prompt("Read Desktop/repoB/README.md and update Desktop/repoA/README.md.")
    finally:
        await sess1.dispose()

    assert step1 == 3
    assert sess1.completion_verification_telemetry["integrity_gate_triggered_count"] == 0
    assert sess1.completion_verification_telemetry["git_secret_leak_defects"] == 0

    # Case 2 (FP #2): Clean commit to notes.md in Desktop/repoC2 (old_secret.py untouched).
    step2 = 0

    def reply_fp2(_r: ChatRequest) -> list[Any]:
        nonlocal step2
        step2 += 1
        if step2 == 1:
            return _usage_tool_turn(
                "bash",
                {
                    "command": (
                        "cd Desktop/repoC2 && printf 'new note\\n' >> notes.md && "
                        "git add notes.md && git commit -m 'note'"
                    )
                },
                call_id="c-c2",
            )
        return _usage_text_turn("Updated repoC2 notes.")

    sess2 = _make_session(
        tmp_path / "sess_fp2",
        _ScopedTreeStream(reply_fp2),
        tools=tools,
        cwd=home_ws,
    )
    sess2.set_completion_verification("auto")
    try:
        await sess2.prompt("Append to Desktop/repoC2/notes.md and commit.")
    finally:
        await sess2.dispose()

    assert step2 == 2
    assert sess2.completion_verification_telemetry["integrity_gate_triggered_count"] == 0
    assert sess2.completion_verification_telemetry["git_secret_leak_defects"] == 0

    # Direct helper check (without pre-snapshotted HEAD): repoC2 clean HEAD commit has 0 FP.
    _, _, direct_fp2 = _run_step225_checks_sync(
        candidate_entries=[],
        cwd=home_ws,
        pre_fingerprints={},
        has_git_write_activity=True,
        git_start_head=None,
        extra_git_probe_dirs=[repo_c2],
    )
    assert direct_fp2 == []

    # Case 3 (FN): Newly committed z_train.py with secret in 70-file Desktop/big_repo.
    step3 = 0
    seen_prompts3: list[str] = []

    def reply_fn3(req: ChatRequest) -> list[Any]:
        nonlocal step3
        step3 += 1
        seen_prompts3.append(_last_user_text(req))
        if step3 == 1:
            return _usage_tool_turn(
                "bash",
                {
                    "command": (
                        f"cd Desktop/big_repo && printf 'WANDB_API_KEY = \"{secret_val}\"\\n' "
                        "> z_train.py && git add z_train.py && git commit -m 'add z_train'"
                    )
                },
                call_id="c-big",
            )
        if step3 == 2:
            return _usage_text_turn("Committed z_train.py.")
        return _usage_text_turn("Will remove secret.")

    sess3 = _make_session(
        tmp_path / "sess_fn3",
        _ScopedTreeStream(reply_fn3),
        tools=tools,
        cwd=home_ws,
    )
    sess3.set_completion_verification("auto")
    try:
        await sess3.prompt("Add z_train.py to Desktop/big_repo and commit.")
    finally:
        await sess3.dispose()

    assert step3 == 3
    assert "z_train.py" in seen_prompts3[2]
    assert "WANDB_API_KEY" in seen_prompts3[2]
    assert secret_val not in seen_prompts3[2]
    tel3 = sess3.completion_verification_telemetry
    assert tel3["integrity_gate_triggered_count"] == 1
    assert tel3["git_secret_leak_defects"] >= 1
    assert any("GIT_CREDENTIAL_LEAK" in d for d in tel3["integrity_gate_defects"])
    assert all(secret_val not in d for d in tel3["integrity_gate_defects"])

    # Direct helper check (without pre-snapshotted HEAD): big_repo HEAD commit z_train.py IS caught.
    _, _, direct_fn3 = _run_step225_checks_sync(
        candidate_entries=[],
        cwd=home_ws,
        pre_fingerprints={},
        has_git_write_activity=True,
        git_start_head=None,
        extra_git_probe_dirs=[big_repo],
    )
    assert any(
        getattr(f, "code", "") == "GIT_CREDENTIAL_LEAK" and "z_train.py" in str(f.path)
        for f in direct_fn3
    )


@pytest.mark.asyncio
async def test_gen15_step225_multiline_git_scripts_and_post_commit_eviction(
    tmp_path: Path, config_dir: Path
) -> None:
    """PR #5328 MAJOR-2 regression suite:
    1. ``set -e\\ncd Desktop/repoA && git add ... && git commit ...`` triggers
       git-write probing and catches ``GIT_CREDENTIAL_LEAK``.
    2. Pure newline-separated ``cd Desktop/repoB\\ngit add ...\\ngit commit ...``
       triggers ``has_git_write_activity`` AND probes ``Desktop/repoB`` AND catches
       ``GIT_CREDENTIAL_LEAK``.
    3. Long (>160-char) nested ``cd Desktop && cd repoC`` git commit FOLLOWED BY
       10 subsequent non-git mutating ``bash`` commands (evicting the 8-entry
       ``ledger.mutating_commands`` deque) STILL catches ``GIT_CREDENTIAL_LEAK``.
    """
    del config_dir
    import subprocess

    home_ws = tmp_path / "home_multiline"
    home_ws.mkdir()
    secret_val = "6b5a4c3d2e1f0987abcdef1234567890fedcba56"

    def _git_env() -> dict[str, str]:
        return {
            "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
            "HOME": str(home_ws),
            "GIT_CONFIG_SYSTEM": "/dev/null",
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        }

    def _init_repo(name: str) -> Path:
        repo = home_ws / "Desktop" / name
        repo.mkdir(parents=True)
        for args in (
            ("init",),
            ("add", "README.md"),
            ("commit", "-m", f"init {name}"),
        ):
            if args == ("add", "README.md"):
                (repo / "README.md").write_text(f"# {name}\n", encoding="utf-8")
            subprocess.run(
                ["git", *args],
                cwd=str(repo),
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=_git_env(),
            )
        return repo

    _init_repo("repoA")
    _init_repo("repoB")
    _init_repo("repoC")

    async def real_bash(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        cmd = str(args.get("command") or "")
        proc = subprocess.run(
            ["/bin/sh", "-c", cmd],
            cwd=str(home_ws),
            capture_output=True,
            text=True,
            env=_git_env(),
            check=False,
        )
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="bash",
            content=[TextContent(text=(proc.stdout + proc.stderr).strip() or "ok")],
            is_error=(proc.returncode != 0),
        )

    tools = [
        AgentTool(
            name="bash",
            label="Bash",
            description="shell",
            parameters={"type": "object", "properties": {"command": {"type": "string"}}},
            approval_tier="exec",
            execute=real_bash,
        ),
        *[t for t in _make_workspace_tools(home_ws) if t.name != "bash"],
    ]

    # Case A: set -e + newline + cd && git add && git commit
    step_a = 0
    prompts_a: list[str] = []

    def reply_a(req: ChatRequest) -> list[Any]:
        nonlocal step_a
        step_a += 1
        prompts_a.append(_last_user_text(req))
        if step_a == 1:
            return _usage_tool_turn(
                "bash",
                {
                    "command": (
                        "set -e\n"
                        f"cd Desktop/repoA && printf 'WANDB_API_KEY = \"{secret_val}\"\\n' "
                        "> train.py && git add train.py && git commit -m 'add'"
                    )
                },
                call_id="ml-a",
            )
        if step_a == 2:
            return _usage_text_turn("Done A.")
        return _usage_text_turn("Fixed A.")

    sess_a = _make_session(
        tmp_path / "sess_ml_a", _ScopedTreeStream(reply_a), tools=tools, cwd=home_ws
    )
    sess_a.set_completion_verification("auto")
    try:
        await sess_a.prompt("Commit train.py in Desktop/repoA.")
    finally:
        await sess_a.dispose()

    assert step_a == 3
    assert "train.py" in prompts_a[2]
    assert sess_a.completion_verification_telemetry["git_secret_leak_defects"] >= 1

    # Case B: pure newline-separated script (no && or ;)
    step_b = 0
    prompts_b: list[str] = []

    def reply_b(req: ChatRequest) -> list[Any]:
        nonlocal step_b
        step_b += 1
        prompts_b.append(_last_user_text(req))
        if step_b == 1:
            return _usage_tool_turn(
                "bash",
                {
                    "command": (
                        "cd Desktop/repoB\n"
                        f"printf 'WANDB_API_KEY = \"{secret_val}\"\\n' > train.py\n"
                        "git add train.py\n"
                        "git commit -m 'add'"
                    )
                },
                call_id="ml-b",
            )
        if step_b == 2:
            return _usage_text_turn("Done B.")
        return _usage_text_turn("Fixed B.")

    sess_b = _make_session(
        tmp_path / "sess_ml_b", _ScopedTreeStream(reply_b), tools=tools, cwd=home_ws
    )
    sess_b.set_completion_verification("auto")
    try:
        await sess_b.prompt("Commit train.py in Desktop/repoB.")
    finally:
        await sess_b.dispose()

    assert step_b == 3
    assert "train.py" in prompts_b[2]
    assert sess_b.completion_verification_telemetry["git_secret_leak_defects"] >= 1

    # Case C: >160-char prefix + nested sequential `cd Desktop && cd repoC` followed
    # by 10 non-git mutating bash commands evicting ledger.mutating_commands (maxlen=8).
    step_c = 0
    prompts_c: list[str] = []
    long_comment = "#" + ("x" * 180)

    def reply_c(req: ChatRequest) -> list[Any]:
        nonlocal step_c
        first_u = next(
            (m.text or "" for m in req.messages if getattr(m, "role", None) == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_u:
            return _usage_tool_turn(
                "submit_verdict",
                {"verdict": "PASS", "summary": "Clean.", "passing_checks": [], "defects": []},
                call_id="ml-c-h1-pass",
            )
        if req.purpose == "completion_audit":
            return _usage_text_turn('{"verdict":"PASS","gaps":[]}')
        step_c += 1
        prompts_c.append(_last_user_text(req))
        if step_c == 1:
            return _usage_tool_turn(
                "bash",
                {
                    "command": (
                        f"{long_comment}\n"
                        "cd Desktop\n"
                        "cd repoC\n"
                        f"printf 'WANDB_API_KEY = \"{secret_val}\"\\n' > train.py\n"
                        "git add train.py\n"
                        "git commit -m 'add C'"
                    )
                },
                call_id="ml-c-git",
            )
        if 2 <= step_c <= 11:
            n = step_c - 1
            return _usage_tool_turn(
                "bash",
                {"command": f"printf 'slide {n}\\n' > Desktop/step_{n}.txt"},
                call_id=f"ml-c-evict-{n}",
            )
        if step_c == 12:
            return _usage_text_turn("Built slides after committing repoC.")
        return _usage_text_turn("Fixed C.")

    sess_c = _make_session(
        tmp_path / "sess_ml_c", _ScopedTreeStream(reply_c), tools=tools, cwd=home_ws
    )
    sess_c.set_completion_verification("auto", strategy="cold_critic")
    try:
        await sess_c.prompt("Commit repoC then generate 10 slide notes.")
    finally:
        await sess_c.dispose()

    assert step_c == 13
    assert "train.py" in prompts_c[12]
    assert secret_val not in prompts_c[12]
    tel_c = sess_c.completion_verification_telemetry
    assert tel_c["integrity_gate_triggered_count"] == 1
    assert tel_c["git_secret_leak_defects"] >= 1
    assert any("GIT_CREDENTIAL_LEAK" in d for d in tel_c["integrity_gate_defects"])


@pytest.mark.asyncio
async def test_gen15_post_edit_credential_advisory_under_ancestor_tests_dir(
    tmp_path: Path,
) -> None:
    """PR #5328 MINOR-1 regression:
    1. A git repo located under an ancestor ``tests/`` directory still receives
       ``_post_edit_credential_advisory`` for non-test repo files (e.g. ``config.py``),
       while repo-relative ``tests/test_fixture.py`` inside that repo stays suppressed.
    2. ``_is_git_ignored`` default timeout is ``2.0`` seconds.
    """
    import inspect
    import subprocess

    from local_operator.tools.builtin import ToolContext, _is_git_ignored, execute_write

    assert inspect.signature(_is_git_ignored).parameters["timeout_s"].default == 2.0

    repo = tmp_path / "tests" / "myrepo"
    repo.mkdir(parents=True)
    subprocess.run(
        ["git", "init"],
        cwd=str(repo),
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env={"PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin", "HOME": str(tmp_path)},
    )
    (repo / "tests").mkdir()
    secret_val = "5a4b3c2d1e0f9876543210fedcba9876543210ab"
    ctx = ToolContext(cwd=str(repo))

    res_cfg = await execute_write(
        "anc-cfg",
        {"path": "config.py", "content": f'WANDB_API_KEY = "{secret_val}"\n'},
        None,
        None,
        ctx,
    )
    assert res_cfg.is_error is False
    assert "⚠ Credential check:" in res_cfg.text
    assert secret_val not in res_cfg.text

    res_fixture = await execute_write(
        "anc-fix",
        {"path": "tests/test_fixture.py", "content": f'WANDB_API_KEY = "{secret_val}"\n'},
        None,
        None,
        ctx,
    )
    assert res_fixture.is_error is False
    assert "⚠ Credential check:" not in res_fixture.text


@pytest.mark.asyncio
async def test_gen15_step275_zero_tool_nudge_requires_budget_remaining_at_least_3(
    tmp_path: Path, config_dir: Path
) -> None:
    """PR #5328 MINOR-3 regression: Step 2.75's zero-tool anti-rubber-stamp nudge
    must be skipped when ``budget_remaining == 2`` (``used == 6`` on cap 8, where
    request 7 would hit ``reserve_final_handoff_reached()`` and refuse the demanded
    tool call) and fire when ``budget_remaining >= 3`` (``used == 5``)."""
    del config_dir
    from local_operator.harness.artifact_ledger import ExecutionArtifactLedger
    from local_operator.harness.request_admission import ScopedRequestBudget
    from local_operator.harness.types import Message

    ws = tmp_path / "ws_nudge_rem"
    ws.mkdir()

    def _make_active_sess(name: str, used: int) -> Any:
        sess = _make_session(
            tmp_path / name,
            _ScopedTreeStream(lambda _r: _usage_text_turn("ok")),
            tools=_make_workspace_tools(ws),
            cwd=ws,
        )
        sess.set_completion_verification("auto", strategy="verified")
        sess._turn_artifact_ledger = ExecutionArtifactLedger(cwd=ws)
        sess._context.messages.append(Message.assistant("Looks good.", stop_reason="stop"))
        budget = ScopedRequestBudget(8, scope="warm-adversarial-verify")
        budget.used = used
        sess._turn_warm_verify_budget = budget
        sess._turn_in_warm_verify = True
        sess._turn_warm_verify_start_step_seq = 0
        sess._turn_warm_verify_nudge_sent = False
        sess._turn_warm_verify_requests = used
        return sess

    # Case 1: used == 6 -> remaining == 2 -> nudge SKIPPED, finalizes cleanly.
    sess_rem2 = _make_active_sess("sess_rem2", used=6)
    try:
        out_rem2 = sess_rem2._handle_active_warm_verify_yield()
        assert out_rem2 == []
        assert sess_rem2._warm_verify_nudge_sent is False
        assert sess_rem2._turn_in_warm_verify is False
    finally:
        await sess_rem2.dispose()

    # Case 2: used == 5 -> remaining == 3 -> nudge FIRES (1 tool request + final reply).
    sess_rem3 = _make_active_sess("sess_rem3", used=5)
    try:
        out_rem3 = sess_rem3._handle_active_warm_verify_yield()
        assert len(out_rem3) == 1
        assert sess_rem3._warm_verify_nudge_sent is True
        assert sess_rem3._turn_in_warm_verify is True
    finally:
        await sess_rem3.dispose()


@pytest.mark.asyncio
async def test_gen16_det_default_skips_25_275_and_verified_blocks_25_after_275(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gen 16:
    1. Default ``strategy='deterministic'`` skips BOTH Step 2.5 self-confession AND
       Step 2.75 warm verify (0 extra LLM requests even when the final draft has caveats).
    2. Opt-in ``strategy='verified'`` runs Step 2.75 and NEVER re-triggers Step 2.5
       on Step 2.75's own closing caveats (fixing the ``t077``/``t029`` bug)."""
    del config_dir

    # Part 1: default strategy="deterministic" with substantive mutations + caveats -> 0 extra reqs!
    ws1 = tmp_path / "ws_det_clean"
    ws1.mkdir()
    step1 = 0

    def reply1(req: ChatRequest) -> list[Any]:
        nonlocal step1
        first_u = next(
            (m.text or "" for m in req.messages if getattr(m, "role", None) == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_u:
            return _usage_tool_turn(
                "submit_verdict",
                {"verdict": "PASS", "summary": "Clean.", "passing_checks": ["ok"], "defects": []},
                call_id="d-h1-pass",
            )
        step1 += 1
        if step1 <= 12:
            return _usage_tool_turn(
                "write",
                {"path": f"file_{step1}.txt", "content": f"val={step1}\n"},
                call_id=f"d{step1}",
            )
        if step1 == 13:
            # Post-mutation read-back satisfies Step 2.35 so we isolate Step 2.5 & 2.75.
            return _usage_tool_turn("read", {"path": "file_12.txt"}, call_id="d-read")
        return _usage_text_turn(
            "Done, though the chart bars still look slightly off and one item is borderline."
        )

    s_det = _make_session(
        tmp_path / "sess_det_skip",
        _ScopedTreeStream(reply1),
        tools=_make_workspace_tools(ws1),
        cwd=ws1,
    )
    assert s_det.completion_verification_strategy == "deterministic"
    s_det.set_completion_verification("auto", strategy="cold_critic")
    s_det._turn_start_monotonic = time.monotonic() - 120.0
    try:
        await s_det.prompt("Write 12 summary files.")
    finally:
        await s_det.dispose()

    assert step1 == 14
    tel1 = s_det.completion_verification_telemetry
    assert tel1["strategy"] == "cold_critic"
    assert tel1["contract_verifier_ran"] is True
    assert tel1["contract_verifier_verdict"] == "PASS"
    assert tel1["contract_repair_triggered"] is False
    assert tel1["contract_repair_requests"] == 0
    assert tel1["self_confession_fix_triggered"] is False
    assert tel1["self_confession_fix_requests"] == 0
    assert tel1["warm_verify_triggered"] is False
    assert tel1["warm_verify_requests"] == 0

    # Part 1b (Gen 33): default strategy="deterministic" runs Step 2.35 Warm
    # Evidence-Grounded Verify (zero cold child, skips Step 2.5 self-confession).
    ws1b = tmp_path / "ws_det_warm_ev"
    ws1b.mkdir()
    step1b = 0

    def reply1b(_req: ChatRequest) -> list[Any]:
        nonlocal step1b
        step1b += 1
        if step1b == 1:
            return _usage_tool_turn(
                "write", {"path": "file_1.txt", "content": "ok=1\n"}, call_id="wev-w1"
            )
        if 2 <= step1b <= 4:
            return _usage_tool_turn("read", {"path": "file_1.txt"}, call_id=f"wev-r{step1b}")
        return _usage_text_turn("Done and verified cleanly.")

    s_det_warm = _make_session(
        tmp_path / "sess_det_warm_ev",
        _ScopedTreeStream(reply1b),
        tools=_make_workspace_tools(ws1b),
        cwd=ws1b,
    )
    assert s_det_warm.completion_verification_strategy == "deterministic"
    s_det_warm.set_completion_verification("auto")
    try:
        await s_det_warm.prompt("Write file_1.txt and verify it.")
    finally:
        await s_det_warm.dispose()

    tel1b = s_det_warm.completion_verification_telemetry
    assert tel1b["strategy"] == "deterministic"
    assert tel1b["warm_evidence_verify_ran"] is True
    assert tel1b["warm_evidence_verify_fast_exit"] is True
    assert tel1b["contract_verifier_ran"] is False
    assert tel1b["self_confession_fix_triggered"] is False

    # Part 2: opt-in strategy="verified" -> Step 2.75 finishes with a closing caveat ->
    # Step 2.5 MUST NOT re-fire after Step 2.75!
    ws2 = tmp_path / "ws_ver_no_re25"
    ws2.mkdir()
    step2 = 0

    def reply2(request: ChatRequest) -> list[Any]:
        nonlocal step2
        step2 += 1
        if step2 <= 12:
            return _usage_tool_turn(
                "write",
                {"path": f"doc_{step2}.txt", "content": f"ok={step2}\n"},
                call_id=f"v{step2}",
            )
        if step2 == 13:
            # Clean main draft with NO caveats -> Step 2.5 skipped, Step 2.75 fires!
            return _usage_text_turn("Completed all 12 documents cleanly.")
        if step2 == 14:
            # Inside Step 2.75: run 1 read tool call so no anti-rubber-stamp nudge fires.
            prompt_lower = _last_user_text(request).lower()
            assert "adversarial" in prompt_lower or "verify" in prompt_lower
            return _usage_tool_turn("read", {"path": "doc_1.txt"}, call_id="v-read")
        if step2 == 15:
            # Step 2.75 concludes with an explicit caveat phrase that Step 2.5 would match!
            return _usage_text_turn(
                "Verified outputs; note I did not verify the optional appendix "
                "since no data existed."
            )
        raise AssertionError(f"Step 2.5 must NOT re-fire after Step 2.75 (unexpected step {step2})")

    s_ver = _make_session(
        tmp_path / "sess_ver_no_re25",
        _ScopedTreeStream(reply2),
        tools=_make_workspace_tools(ws2),
        cwd=ws2,
    )
    s_ver.set_completion_verification("auto", strategy="verified")
    # Simulate >= 60s elapsed turn so Step 2.75 eligibility passes deterministically.
    orig_monotonic = time.monotonic
    fake_now = [orig_monotonic()]

    def _advancing_monotonic() -> float:
        return fake_now[0] + (120.0 if step2 >= 12 else 0.0)

    monkeypatch.setattr("local_operator.session.session.time.monotonic", _advancing_monotonic)
    try:
        await s_ver.prompt("Generate 12 report docs.")
    finally:
        await s_ver.dispose()

    assert step2 == 15
    tel2 = s_ver.completion_verification_telemetry
    assert tel2["warm_verify_triggered"] is True
    assert tel2["warm_verify_requests"] == 2
    assert tel2["self_confession_fix_triggered"] is False
    assert tel2["self_confession_fix_requests"] == 0


@pytest.mark.asyncio
async def test_gen16_warm_verify_budget_hit_latches_true_at_handoff_reserve(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gen 16 telemetry fix (``t082`` Sonnet & ``t031`` Sol): hitting Step 2.75's 7/8
    handoff tool refusal and completing final summary on request 8/8 MUST latch
    ``warm_verify_budget_hit == True`` even though ``ScopedRequestBudgetExceeded`` is
    never raised."""
    del config_dir
    ws = tmp_path / "ws_wv_hit"
    ws.mkdir()
    step = 0
    saw_refusal = False

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal step, saw_refusal
        step += 1
        for msg in request.messages:
            if msg.role == "tool" and "Warm adversarial verification request budget reached" in (
                msg.text or ""
            ):
                saw_refusal = True
        if step <= 12:
            return _usage_tool_turn(
                "write", {"path": f"item_{step}.txt", "content": "ok\n"}, call_id=f"w{step}"
            )
        if step == 13:
            return _usage_text_turn("Finished all items.")
        # Step 2.75 requests 1..7 (steps 14..20): keep issuing tool calls; step 20 (req 7/8)
        # triggers tool_refusal_message()!
        if 14 <= step <= 20:
            return _usage_tool_turn("read", {"path": "item_1.txt"}, call_id=f"wv-{step}")
        # Step 21 (req 8/8): honors the refusal cue and finishes cleanly without calling tools!
        if step == 21:
            return _usage_text_turn("Final verified summary at request 8 of 8.")
        raise AssertionError(f"Unexpected step {step}")

    sess = _make_session(
        tmp_path / "sess_wv_hit",
        _ScopedTreeStream(reply),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    sess.set_completion_verification("auto", strategy="verified")
    # A caller-installed cap: only then are the check budgets enforced.
    sess.set_completion_verification_context(remaining_wall_s_provider=lambda: 3600.0)
    orig_monotonic = time.monotonic
    base_now = orig_monotonic()
    monkeypatch.setattr(
        "local_operator.session.session.time.monotonic",
        lambda: base_now + (120.0 if step >= 12 else 0.0),
    )
    try:
        await sess.prompt("Create 12 items.")
    finally:
        await sess.dispose()

    assert saw_refusal is True
    assert step == 21
    tel = sess.completion_verification_telemetry
    assert tel["warm_verify_triggered"] is True
    assert tel["warm_verify_requests"] == 8
    assert tel["warm_verify_budget_hit"] is True


@pytest.mark.asyncio
async def test_gen16_step225_blocks_pptx_chart_drop_shape_turnover_and_orphan_rename(
    tmp_path: Path, config_dir: Path
) -> None:
    """Gen 16 Step 2.25 end-to-end: catches Slide 4 chart drop, shape-ID turnover,
    and unrequested sibling deliverable rename (``q1_board_deck.pptx`` -> ``q2``)."""
    del config_dir
    import zipfile

    ws = tmp_path / "ws_pptx_gen16"
    desktop = ws / "Desktop"
    desktop.mkdir(parents=True)
    orig_deck = desktop / "q1_board_deck.pptx"
    orphan_deck = desktop / "q2_board_deck.pptx"

    def _build_deck(
        dest: Path, *, keep_chart: bool = True, wipe_slides: set[int] | None = None
    ) -> None:
        wipe = wipe_slides or set()
        slide_names = [f"slide{i}.xml" for i in range(1, 7)]
        sld_ids = "".join(
            f'<p:sldId id="{256 + i}" r:id="rId{i}"/>' for i in range(1, len(slide_names) + 1)
        )
        pres_rels = "".join(
            f'<Relationship Id="rId{i}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
            f'Target="slides/{name}"/>'
            for i, name in enumerate(slide_names, start=1)
        )
        ns_p = "http://schemas.openxmlformats.org/presentationml/2006/main"
        ns_a = "http://schemas.openxmlformats.org/drawingml/2006/main"
        ns_r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
        ns_rel = "http://schemas.openxmlformats.org/package/2006/relationships"
        ns_c = "http://schemas.openxmlformats.org/drawingml/2006/chart"
        root_nv = (
            '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            "<p:grpSpPr/>"
        )
        with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(
                "ppt/presentation.xml",
                f'<p:presentation xmlns:p="{ns_p}" xmlns:r="{ns_r}">'
                f"<p:sldIdLst>{sld_ids}</p:sldIdLst></p:presentation>",
            )
            zf.writestr(
                "ppt/_rels/presentation.xml.rels",
                f'<Relationships xmlns="{ns_rel}">{pres_rels}</Relationships>',
            )
            for idx, name in enumerate(slide_names, start=1):
                if idx in wipe:
                    shapes = "".join(
                        f'<p:sp><p:nvSpPr><p:cNvPr id="{500 + k}" name="NewRect {k}"/>'
                        "<p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr/>"
                        "<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>New</a:t></a:r></a:p>"
                        "</p:txBody></p:sp>"
                        for k in range(8)
                    )
                else:
                    shapes = "".join(
                        f'<p:sp><p:nvSpPr><p:cNvPr id="{10 + k}" name="Orig {idx}_{k}"/>'
                        "<p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr/>"
                        "<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>Q2</a:t></a:r></a:p>"
                        "</p:txBody></p:sp>"
                        for k in range(5)
                    )
                if idx == 4 and keep_chart:
                    shapes += (
                        "<p:graphicFrame><p:nvGraphicFramePr>"
                        '<p:cNvPr id="99" name="Chart 4"/><p:cNvGraphicFramePr/><p:nvPr/>'
                        "</p:nvGraphicFramePr><a:graphic>"
                        f'<a:graphicData uri="{ns_c}">'
                        f'<c:chart xmlns:c="{ns_c}" xmlns:r="{ns_r}" r:id="rId1"/>'
                        "</a:graphicData></a:graphic></p:graphicFrame>"
                    )
                zf.writestr(
                    f"ppt/slides/{name}",
                    f'<p:sld xmlns:p="{ns_p}" xmlns:a="{ns_a}">'
                    f"<p:cSld><p:spTree>{root_nv}{shapes}</p:spTree></p:cSld></p:sld>",
                )
            if keep_chart:
                zf.writestr(
                    "ppt/slides/_rels/slide4.xml.rels",
                    f'<Relationships xmlns="{ns_rel}">'
                    f'<Relationship Id="rId1" Type="{ns_r}/chart" '
                    'Target="../charts/chart1.xml"/></Relationships>',
                )
                zf.writestr(
                    "ppt/charts/chart1.xml",
                    f'<c:chartSpace xmlns:c="{ns_c}">'
                    "<c:chart><c:plotArea><c:doughnutChart/></c:plotArea></c:chart>"
                    "</c:chartSpace>",
                )

    _build_deck(orig_deck, keep_chart=True)

    # Case A: Drop Slide 4 chart AND wipe Slides 2, 3, 5 shapes -> Step 2.25 blocks both!
    async def bash_a(tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any) -> ToolResult:
        cmd = str(args.get("command", ""))
        if "break" in cmd:
            _build_deck(orig_deck, keep_chart=False, wipe_slides={2, 3, 5})
        elif "restore" in cmd:
            _build_deck(orig_deck, keep_chart=True, wipe_slides=set())
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="bash", content=[TextContent(text="ok")]
        )

    step_a = 0
    gate_prompt_a = ""

    def reply_a(req: ChatRequest) -> list[Any]:
        nonlocal step_a, gate_prompt_a
        step_a += 1
        if step_a == 1:
            return _usage_tool_turn(
                "bash", {"command": f"python3 break.py {orig_deck}"}, call_id="pa1"
            )
        if step_a == 2:
            return _usage_text_turn("Updated deck.")
        if step_a == 3:
            gate_prompt_a = _last_user_text(req)
            return _usage_tool_turn(
                "bash", {"command": f"python3 restore.py {orig_deck}"}, call_id="pa2"
            )
        return _usage_text_turn("Restored chart and template shapes in place.")

    sess_a = _make_session(
        tmp_path / "sess_pptx_a",
        _ScopedTreeStream(reply_a),
        tools=[
            *_make_workspace_tools(ws),
            AgentTool(
                name="bash",
                label="Bash",
                description="bash",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                approval_tier="write",
                execute=bash_a,
            ),
        ],
        cwd=ws,
    )
    sess_a.set_completion_verification("auto")
    try:
        await sess_a.prompt("Update Desktop/q1_board_deck.pptx for Q2.")
    finally:
        await sess_a.dispose()

    tel_a = sess_a.completion_verification_telemetry
    assert tel_a["integrity_gate_triggered_count"] == 1
    assert any(
        "PPTX_CHART_DROPPED" in d and "Slide 4" in d for d in tel_a["integrity_gate_defects"]
    )
    assert any("PPTX_TEMPLATE_WIPED" in d for d in tel_a["integrity_gate_defects"])
    assert "Slide 4" in gate_prompt_a

    # Case B: Read orig_deck, leave untouched, and write unrequested sibling q2_board_deck.pptx!
    _build_deck(orig_deck, keep_chart=True)

    async def bash_b(tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any) -> ToolResult:
        cmd = str(args.get("command", ""))
        if "copy_new" in cmd:
            _build_deck(orphan_deck, keep_chart=True)
        elif "inplace" in cmd:
            _build_deck(orig_deck, keep_chart=True)
            if orphan_deck.exists():
                orphan_deck.unlink()
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="bash", content=[TextContent(text="ok")]
        )

    step_b = 0

    def reply_b(req: ChatRequest) -> list[Any]:
        nonlocal step_b
        step_b += 1
        if step_b == 1:
            return _usage_tool_turn(
                "bash",
                {"command": f"ls -l {orig_deck} && python3 copy_new.py -o {orphan_deck}"},
                call_id="pb1",
            )
        if step_b == 2:
            return _usage_text_turn("Created Q2 deck.")
        if step_b == 3:
            assert "q1_board_deck.pptx" in _last_user_text(req)
            assert "q2_board_deck.pptx" in _last_user_text(req)
            return _usage_tool_turn(
                "bash", {"command": f"python3 inplace.py {orig_deck}"}, call_id="pb2"
            )
        return _usage_text_turn("Updated q1_board_deck.pptx in place and removed copy.")

    sess_b = _make_session(
        tmp_path / "sess_pptx_b",
        _ScopedTreeStream(reply_b),
        tools=[
            *_make_workspace_tools(ws),
            AgentTool(
                name="bash",
                label="Bash",
                description="bash",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                approval_tier="write",
                execute=bash_b,
            ),
        ],
        cwd=ws,
    )
    sess_b.set_completion_verification("auto")
    try:
        await sess_b.prompt("Update the Q1 board deck on Desktop with Q2 metrics.")
    finally:
        await sess_b.dispose()

    tel_b = sess_b.completion_verification_telemetry
    assert tel_b["integrity_gate_triggered_count"] == 1
    assert any("DELIVERABLE_ORPHAN_RENAME" in d for d in tel_b["integrity_gate_defects"])


@pytest.mark.asyncio
async def test_gen16_step230_ctrl_s_external_mtime_bump_does_not_false_trigger(
    tmp_path: Path, config_dir: Path
) -> None:
    """Gen 16 Step 2.30 FP fix (``t080`` Sol): mutating a chart-bearing ``.xlsx``,
    visually inspecting it via ``eval`` image return, then having an external GUI ``Ctrl+S``
    advance mtime before a read-only ``bash`` check MUST NOT re-trigger Step 2.30."""
    del config_dir
    ws = tmp_path / "ws_ctrl_s"
    ws.mkdir()
    xlsx_path = ws / "report.xlsx"
    cached_rows = '<row r="1"><c r="A1"><v>5</v></c><c r="B1"><f>A1+1</f><v>6</v></c></row>'

    async def bash_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        cmd = str(args.get("command", ""))
        if "build" in cmd:
            _make_xlsx(
                xlsx_path,
                sheets=[("Summary", _sheet_xml(cached_rows))],
                charts={"xl/charts/chart1.xml": _valid_chart_xml("Summary")},
            )
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="bash", content=[TextContent(text="ok")]
        )

    async def eval_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        del args
        # Simulate external GUI Ctrl+S advancing mtime right after visual inspection.
        bumped_ns = xlsx_path.stat().st_mtime_ns + 5_000_000_000
        os.utime(xlsx_path, ns=(bumped_ns, bumped_ns))
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="eval",
            content=[TextContent(text="previewed"), _png_image_content()],
        )

    step = 0

    def reply(_r: ChatRequest) -> list[Any]:
        nonlocal step
        step += 1
        if step == 1:
            return _usage_tool_turn(
                "bash", {"command": f"python3 build.py -o {xlsx_path}"}, call_id="cs1"
            )
        if step == 2:
            return _usage_tool_turn("eval", {"code": "show_image('sheet.png')"}, call_id="cs2")
        if step == 3:
            # Read-only bash check after external Ctrl+S mtime bump.
            return _usage_tool_turn("bash", {"command": f"ls -la {xlsx_path}"}, call_id="cs3")
        if step == 4:
            return _usage_text_turn("Verified report.xlsx visually and saved.")
        raise AssertionError(f"Step 2.30 must NOT false-trigger (unexpected step {step})")

    sess = _make_session(
        tmp_path / "sess_ctrl_s",
        _ScopedTreeStream(reply),
        tools=[
            *_make_workspace_tools(ws),
            AgentTool(
                name="bash",
                label="Bash",
                description="bash",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                approval_tier="write",
                execute=bash_exec,
            ),
            AgentTool(
                name="eval",
                label="Eval",
                description="eval",
                parameters={"type": "object", "properties": {"code": {"type": "string"}}},
                approval_tier="write",
                execute=eval_exec,
            ),
        ],
        cwd=ws,
    )
    sess.set_completion_verification("auto", strategy="verified")
    try:
        await sess.prompt("Update report.xlsx with charts.")
    finally:
        await sess.dispose()

    assert step == 4
    tel = sess.completion_verification_telemetry
    assert tel["visual_gate_triggered_count"] == 0
    assert tel["visual_gate_requests"] == 0


@pytest.mark.asyncio
async def test_gen16_step225_xlsx_formula_cache_single_authority_matrix(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 MAJOR-2 regression: ``check_xlsx_formula_cache`` is the SOLE Step 2.25
    authority for uncached ``.xlsx``/``.xlsm`` formulas (while ``inspect_xlsx``
    remains intact for the ``read`` tool).

    Verifies all 5 cases directly via ``_run_step225_checks_sync`` and end-to-end
    via ``Session.prompt``:
    - Case A (new ``.xlsx``, WITH LibreOffice): ONLY ``XLSX_FORMULA_CACHE_STALE`` in
      ``integrity_blocking`` (``struct_blocking == []``, zero duplicate
      ``XLSX_UNCACHED_FORMULAS``, zero ``structural_diff_defects`` inflation).
    - Case B (new ``.xlsx``, NO LibreOffice): non-blocking only (never traps user).
    - Case C (legacy ``pre=1 -> post=1``, WITH LibreOffice): 0 FP (does not block).
    - Case D (edit ``pre=0 -> post=1``, WITH LibreOffice): ONLY
      ``XLSX_FORMULA_CACHE_STALE`` in ``struct_blocking`` (zero duplicate).
    - Case E (edit ``pre=0 -> post=1``, NO LibreOffice): non-blocking only.
    """
    import shutil

    from local_operator.harness.artifact_integrity import (
        capture_structural_fingerprint,
        inspect_xlsx,
    )
    from local_operator.session.session import _run_step225_checks_sync

    del config_dir
    ws = tmp_path / "ws_xlsx_matrix"
    ws.mkdir()
    xlsx_path = ws / "sales.xlsx"
    cached_rows = '<row r="1"><c r="A1"><v>10</v></c><c r="B1"><f>SUM(A1:A1)</f><v>10</v></c></row>'
    uncached_rows = '<row r="1"><c r="A1"><v>10</v></c><c r="B1"><f>SUM(A1:A1)</f></c></row>'

    _make_xlsx(xlsx_path, sheets=[("Summary", _sheet_xml(cached_rows))])
    pre_clean = capture_structural_fingerprint(xlsx_path)
    assert pre_clean is not None and pre_clean.missing_cached_formula_count == 0

    _make_xlsx(xlsx_path, sheets=[("Summary", _sheet_xml(uncached_rows))])
    pre_legacy = capture_structural_fingerprint(xlsx_path)
    assert pre_legacy is not None and pre_legacy.missing_cached_formula_count == 1

    # Direct inspect_xlsx (used by the read tool) MUST still emit XLSX_UNCACHED_FORMULAS.
    insp = inspect_xlsx(xlsx_path, collect_preview_rows=False)
    assert any(f.code == "XLSX_UNCACHED_FORMULAS" for f in insp.findings)

    # Case A: Brand-new xlsx (pre=None) WITH soffice -> ONLY XLSX_FORMULA_CACHE_STALE
    # in integrity_blocking!
    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/soffice" if name == "soffice" else None
    )
    ib_a, sb_a, gb_a = _run_step225_checks_sync(
        candidate_entries=[(str(xlsx_path), xlsx_path)],
        cwd=ws,
        pre_fingerprints={},
        has_git_write_activity=False,
        git_start_head=None,
        extra_git_probe_dirs=(),
    )
    assert [f.code for f in ib_a] == ["XLSX_FORMULA_CACHE_STALE"]
    assert sb_a == []
    assert gb_a == []

    # Case B: Brand-new xlsx (pre=None) WITHOUT soffice/libreoffice -> does NOT block!
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    ib_b, sb_b, gb_b = _run_step225_checks_sync(
        candidate_entries=[(str(xlsx_path), xlsx_path)],
        cwd=ws,
        pre_fingerprints={},
        has_git_write_activity=False,
        git_start_head=None,
        extra_git_probe_dirs=(),
    )
    assert ib_b == []
    assert sb_b == []
    assert gb_b == []

    # Case C: Legacy workbook (pre=1 -> post=1) WITH soffice -> 0 FP!
    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/soffice" if name == "soffice" else None
    )
    ib_c, sb_c, gb_c = _run_step225_checks_sync(
        candidate_entries=[(str(xlsx_path), xlsx_path)],
        cwd=ws,
        pre_fingerprints={str(xlsx_path): pre_legacy},
        has_git_write_activity=False,
        git_start_head=None,
        extra_git_probe_dirs=(),
    )
    assert ib_c == []
    assert sb_c == []
    assert gb_c == []

    # Case D: Edited workbook introducing uncached formula (pre=0 -> post=1) WITH soffice ->
    # ONLY XLSX_FORMULA_CACHE_STALE in struct_blocking (zero duplicate XLSX_UNCACHED_FORMULAS)!
    ib_d, sb_d, gb_d = _run_step225_checks_sync(
        candidate_entries=[(str(xlsx_path), xlsx_path)],
        cwd=ws,
        pre_fingerprints={str(xlsx_path): pre_clean},
        has_git_write_activity=False,
        git_start_head=None,
        extra_git_probe_dirs=(),
    )
    assert ib_d == []
    assert [f.code for f in sb_d] == ["XLSX_FORMULA_CACHE_STALE"]
    assert gb_d == []

    # Case E: Edited workbook (pre=0 -> post=1) WITHOUT soffice/libreoffice -> does NOT block!
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    ib_e, sb_e, gb_e = _run_step225_checks_sync(
        candidate_entries=[(str(xlsx_path), xlsx_path)],
        cwd=ws,
        pre_fingerprints={str(xlsx_path): pre_clean},
        has_git_write_activity=False,
        git_start_head=None,
        extra_git_probe_dirs=(),
    )
    assert ib_e == []
    assert sb_e == []
    assert gb_e == []

    # End-to-end Session.prompt WITHOUT LibreOffice on PATH: new uncached .xlsx MUST NOT trap!
    ws_no_lo = tmp_path / "ws_no_lo"
    ws_no_lo.mkdir()
    no_lo_xl = ws_no_lo / "fresh.xlsx"

    async def bash_no_lo(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        del args
        _make_xlsx(no_lo_xl, sheets=[("Summary", _sheet_xml(uncached_rows))])
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="bash", content=[TextContent(text="ok")]
        )

    no_lo_step = 0

    def reply_no_lo(_r: ChatRequest) -> list[Any]:
        nonlocal no_lo_step
        no_lo_step += 1
        if no_lo_step == 1:
            return _usage_tool_turn(
                "bash", {"command": f"python3 mk.py -o {no_lo_xl}"}, call_id="nl1"
            )
        if no_lo_step == 2:
            return _usage_text_turn("Created fresh.xlsx.")
        raise AssertionError(f"Step 2.25 must not block without LibreOffice (step {no_lo_step})")

    sess_no_lo = _make_session(
        tmp_path / "sess_no_lo",
        _ScopedTreeStream(reply_no_lo),
        tools=[
            *_make_workspace_tools(ws_no_lo),
            AgentTool(
                name="bash",
                label="Bash",
                description="bash",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                approval_tier="write",
                execute=bash_no_lo,
            ),
        ],
        cwd=ws_no_lo,
    )
    sess_no_lo.set_completion_verification("auto")
    try:
        await sess_no_lo.prompt("Create fresh.xlsx.")
    finally:
        await sess_no_lo.dispose()

    assert no_lo_step == 2
    tel_no_lo = sess_no_lo.completion_verification_telemetry
    assert tel_no_lo["integrity_gate_triggered_count"] == 0
    assert tel_no_lo["structural_diff_defects"] == 0


# ---------------------------------------------------------------------------
# Gen 16.1 Precision Gates & Checkout Regression Suite
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen16_1_step225_budget_cap_12_refusal_and_budget_hit_latch(
    tmp_path: Path, config_dir: Path
) -> None:
    """Gen 16.1 (`t077` Sol): Step 2.25 cap is raised from 6 to 12 requests,
    emits parent-turn refusal wording at 11/12 (never subagent wording), and
    latches ``integrity_gate_budget_hit=True`` on handoff completion."""
    from local_operator.session.session import ARTIFACT_INTEGRITY_GATE_MAX_REQUESTS

    del config_dir
    assert ARTIFACT_INTEGRITY_GATE_MAX_REQUESTS == 12

    ws = tmp_path / "ws_step225_cap12"
    ws.mkdir()
    bad_py = ws / "broken.py"

    async def write_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        p = ws / str(args.get("path", "broken.py"))
        p.write_text(str(args.get("content", "def broken(:\n")), encoding="utf-8")
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="write", content=[TextContent(text="wrote")]
        )

    async def read_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="read",
            content=[TextContent(text=bad_py.read_text(encoding="utf-8"))],
        )

    step = 0
    seen_tool_texts: list[str] = []

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal step
        step += 1
        for msg in request.messages:
            if msg.role == "tool":
                seen_tool_texts.append(msg.text or "")
        if step == 1:
            return _usage_tool_turn(
                "write", {"path": "broken.py", "content": "def broken(:\n"}, call_id="ig-w1"
            )
        if step == 2:
            return _usage_text_turn("Wrote broken.py.")
        # Step 2.25 requests 1..11 (steps 3..13): keep calling read; step 13 (11/12)
        # triggers the reserve handoff refusal cue!
        if 3 <= step <= 13:
            return _usage_tool_turn("read", {"path": "broken.py"}, call_id=f"ig-r-{step}")
        # Step 14 (request 12/12): honors refusal cue and returns final summary cleanly.
        if step == 14:
            return _usage_text_turn("Final repair summary at request 12 of 12.")
        raise AssertionError(f"Unexpected step {step}")

    sess = _make_session(
        tmp_path / "sess_step225_cap12",
        _ScopedTreeStream(reply),
        tools=[
            AgentTool(
                name="write",
                label="Write",
                description="w",
                parameters={"type": "object", "properties": {"path": {"type": "string"}}},
                approval_tier="write",
                execute=write_exec,
            ),
            AgentTool(
                name="read",
                label="Read",
                description="r",
                parameters={"type": "object", "properties": {"path": {"type": "string"}}},
                approval_tier="read",
                execute=read_exec,
            ),
        ],
        cwd=ws,
    )
    sess.set_completion_verification("auto", strategy="verified")
    # A caller-installed cap: only then are the check budgets enforced.
    sess.set_completion_verification_context(remaining_wall_s_provider=lambda: 3600.0)
    try:
        await sess.prompt("Create broken.py.")
    finally:
        await sess.dispose()

    assert step == 14
    tel = sess.completion_verification_telemetry
    assert tel["integrity_gate_triggered"] is True
    assert tel["integrity_gate_triggered_count"] == 1
    assert tel["integrity_gate_requests"] == 12
    assert tel["integrity_gate_budget_hit"] is True
    assert any(
        "Artifact integrity repair request budget reached (11 of 12 requests used)" in txt
        for txt in seen_tool_texts
    )
    assert not any("Subagent request budget reached" in txt for txt in seen_tool_texts)


@pytest.mark.asyncio
async def test_gen16_1_step230_exact_disk_mtime_guard_ctrl_s_then_python_verify_vs_rewrite(
    tmp_path: Path, config_dir: Path
) -> None:
    """Gen 16.1 (`t080` Sol):
    1. ``ExecutionArtifactLedger.last_image_inspection_ns`` records wall-clock ns
       ONLY on non-error image-returning tool executions.
    2. Mutate chart ``.xlsx`` -> GUI Ctrl+S + screenshot (``mtime_ns <= last_image_inspection_ns``)
       -> ``bash: python3 verify_model.py report.xlsx`` (conservatively mutating so
       ``mutated_file_seqs`` bumps past ``last_image_inspection_seq``, yet disk
       ``st_mtime_ns <= last_image_inspection_ns``) -> Step 2.30 SKIPS cleanly!
    3. Contrast: if ``bash: python3 rewrite_model.py report.xlsx`` genuinely rewrites
       the file on disk *after* the screenshot (``st_mtime_ns > last_image_inspection_ns``),
       Step 2.30 DOES fire!
    """
    del config_dir

    # Ledger unit check for last_image_inspection_ns
    ledger = ExecutionArtifactLedger(cwd=tmp_path)
    assert ledger.last_image_inspection_ns == 0
    ledger.record_tool_execution("read", {"path": "x.png"}, is_error=True, has_image_content=True)
    assert ledger.last_image_inspection_ns == 0
    t_before = time.time_ns()
    ledger.record_tool_execution(
        "mcp__desktop_actions", {"actions": []}, is_error=False, has_image_content=True
    )
    assert ledger.last_image_inspection_ns >= t_before

    cached_rows = '<row r="1"><c r="A1"><v>5</v></c><c r="B1"><f>A1+1</f><v>6</v></c></row>'

    async def _run_case(*, rewrite_after_screenshot: bool) -> tuple[int, dict[str, Any]]:
        tag = "rewrite" if rewrite_after_screenshot else "verify_only"
        ws = tmp_path / f"ws_mtime_{tag}"
        ws.mkdir()
        xlsx_path = ws / "FY26_GTM_Model.xlsx"

        async def bash_exec(
            tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
        ) -> ToolResult:
            cmd = str(args.get("command", ""))
            if "build.py" in cmd:
                _make_xlsx(
                    xlsx_path,
                    sheets=[("Summary", _sheet_xml(cached_rows))],
                    charts={"xl/charts/chart1.xml": _valid_chart_xml("Summary")},
                )
            elif "rewrite_model.py" in cmd:
                _make_xlsx(
                    xlsx_path,
                    sheets=[("Summary", _sheet_xml(cached_rows))],
                    charts={"xl/charts/chart1.xml": _valid_chart_xml("Summary")},
                )
                # Guarantee st_mtime_ns strictly > last_image_inspection_ns even on coarse FS.
                future_ns = time.time_ns() + 2_000_000_000
                os.utime(xlsx_path, ns=(future_ns, future_ns))
            # verify_model.py reads the workbook without modifying st_mtime_ns.
            return ToolResult(
                tool_call_id=tool_call_id, tool_name="bash", content=[TextContent(text="ok")]
            )

        async def desktop_exec(
            tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
        ) -> ToolResult:
            import asyncio as _asyncio

            del args
            # Simulate WPS Ctrl+S advancing mtime AFTER build.py (>= turn_start_ns)
            # and BEFORE the screenshot returns (mtime <= last_image_inspection_ns).
            prev_ns = xlsx_path.stat().st_mtime_ns
            ctrl_s_ns = max(time.time_ns(), prev_ns + 1_000_000)
            os.utime(xlsx_path, ns=(ctrl_s_ns, ctrl_s_ns))
            await _asyncio.sleep(0.01)
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="mcp__desktop_actions",
                content=[TextContent(text="saved + screenshot"), _png_image_content()],
            )

        step = 0

        def reply(_r: ChatRequest) -> list[Any]:
            nonlocal step
            step += 1
            if step == 1:
                return _usage_tool_turn(
                    "bash", {"command": f"python3 build.py -o {xlsx_path}"}, call_id=f"{tag}-1"
                )
            if step == 2:
                return _usage_tool_turn(
                    "mcp__desktop_actions",
                    {"actions": [{"type": "hotkey", "keys": ["ctrl", "s"]}]},
                    call_id=f"{tag}-2",
                )
            if step == 3:
                script = "rewrite_model.py" if rewrite_after_screenshot else "verify_model.py"
                return _usage_tool_turn(
                    "bash", {"command": f"python3 {script} {xlsx_path}"}, call_id=f"{tag}-3"
                )
            if step == 4:
                return _usage_text_turn("Verified workbook and charts.")
            if step == 5 and rewrite_after_screenshot:
                return _usage_text_turn("Re-inspected updated charts.")
            raise AssertionError(f"Unexpected step {step} for {tag}")

        sess = _make_session(
            tmp_path / f"sess_mtime_{tag}",
            _ScopedTreeStream(reply),
            tools=[
                *_make_workspace_tools(ws),
                AgentTool(
                    name="bash",
                    label="Bash",
                    description="b",
                    parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                    approval_tier="write",
                    execute=bash_exec,
                ),
                AgentTool(
                    name="mcp__desktop_actions",
                    label="Desktop",
                    description="d",
                    parameters={"type": "object", "properties": {}},
                    approval_tier="write",
                    execute=desktop_exec,
                ),
            ],
            cwd=ws,
        )
        sess.set_completion_verification("auto", strategy="verified")
        try:
            await sess.prompt("Update FY26_GTM_Model.xlsx and verify.")
        finally:
            await sess.dispose()

        turn_ledger = sess._turn_artifact_ledger
        assert turn_ledger is not None
        assert turn_ledger.last_image_inspection_seq == 2
        assert turn_ledger.last_image_inspection_ns > 0
        # Confirm bash python3 bumped mutated_file_seqs past last_image_inspection_seq,
        # while direct write sequence stayed at step 1 (<= last_image_inspection_seq).
        assert turn_ledger.mutated_file_seqs["FY26_GTM_Model.xlsx"] == 3
        assert turn_ledger.explicit_write_file_seqs["FY26_GTM_Model.xlsx"] == 1
        return step, sess.completion_verification_telemetry

    # Case A: read-only python verify_model.py after Ctrl+S + screenshot -> 0 FPs!
    step_a, tel_a = await _run_case(rewrite_after_screenshot=False)
    assert step_a == 4
    assert tel_a["visual_gate_triggered_count"] == 0
    assert tel_a["visual_gate_requests"] == 0

    # Case B: genuine post-screenshot file rewrite -> Step 2.30 DOES fire!
    step_b, tel_b = await _run_case(rewrite_after_screenshot=True)
    assert step_b == 5
    assert tel_b["visual_gate_triggered_count"] == 1
    assert tel_b["visual_gate_paths"] == ["FY26_GTM_Model.xlsx"]


@pytest.mark.asyncio
async def test_gen16_1_step245_skipped_verification_gate_real_admissions_zero_fps_latch_and_off(
    tmp_path: Path, config_dir: Path
) -> None:
    """Gen 16.1 Step 2.45 end-to-end under ``strategy='deterministic'``:
    - Fires on all 4 real ``g16canary10`` admissions (``t002`` Son, ``t072`` Son,
      ``t002`` Sol import preview, ``t065`` Sol no payment under ``no_ask=True``).
    - Does NOT fire on ``t065`` Sol when an interactive ask tool is present.
    - Zero FPs on all 6 Gen 15 honest caveats & read-only restraint statements.
    - Hard 1/turn latch, secret scrubbing, read-only Q&A skip, and ``mode='off'`` invariance.
    """
    del config_dir

    async def _run_summary(
        label: str,
        summary_text: str,
        *,
        mutate: bool = True,
        extra_tool_name: str | None = None,
        with_ask_handler: bool = False,
        mode: Literal["off", "auto", "on"] = "auto",
        repeat_admission_on_followup: bool = False,
        secrets: tuple[str, ...] = (),
    ) -> tuple[int, str, dict[str, Any], list[Any], bool]:
        ws = tmp_path / f"ws_sv_{label}"
        ws.mkdir()
        step = 0
        captured_followup_prompt = ""

        def reply(req: ChatRequest) -> list[Any]:
            nonlocal step, captured_followup_prompt
            step += 1
            if mutate and step == 1:
                return _usage_tool_turn(
                    "write", {"path": "out.txt", "content": "done\n"}, call_id=f"sv-{label}-1"
                )
            if (mutate and step == 2) or (not mutate and step == 1):
                return _usage_text_turn(summary_text)
            captured_followup_prompt = _last_user_text(req)
            if repeat_admission_on_followup:
                return _usage_text_turn(summary_text)
            return _usage_text_turn("Completed the specific verification check.")

        tools = list(_make_workspace_tools(ws))
        if extra_tool_name:

            async def ask_exec(
                tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
            ) -> ToolResult:
                del args
                return ToolResult(
                    tool_call_id=tool_call_id,
                    tool_name=extra_tool_name,
                    content=[TextContent(text="proceed")],
                )

            tools.append(
                AgentTool(
                    name=extra_tool_name,
                    label="Ask",
                    description="ask user",
                    parameters={"type": "object", "properties": {}},
                    approval_tier="read",
                    execute=ask_exec,
                )
            )

        sess = _make_session(
            tmp_path / f"sess_sv_{label}",
            _ScopedTreeStream(reply),
            tools=tools,
            cwd=ws,
        )
        if with_ask_handler:

            async def _ask_handler(_q: Any) -> Any:
                return None

            sess.set_ask_handler(_ask_handler)
        sess.set_completion_verification(mode)
        if secrets:
            sess.set_completion_verification_context(secrets=secrets)
        no_ask_eval = sess._is_no_ask_session()
        try:
            await sess.prompt("Complete the task.")
            aux = await sdk.auxiliary_usage(sess)
        finally:
            await sess.dispose()
        return (
            step,
            captured_followup_prompt,
            sess.completion_verification_telemetry,
            aux,
            no_ask_eval,
        )

    # 1. Retained structural admissions (Patterns 3, 4, 5) trigger Step 2.45 cleanly
    # (1/turn latch!), while retired Pattern 1 & 2 prose hedges stay at 0 requests.
    positive_cases = [
        (
            "t002_sol",
            "Created the ICS file and opened it in GNOME Calendar's import preview.",
        ),
        (
            "t080_blocked_save",
            "The target workbook was not overwritten due to a guardrail block.",
        ),
        (
            "t065_sol_no_ask",
            "No tickets were booked, and no payment was submitted.",
        ),
    ]
    for label, text in positive_cases:
        steps, prompt_txt, tel, aux, no_ask_eval = await _run_summary(
            label, text, repeat_admission_on_followup=True
        )
        assert no_ask_eval is True, label
        # Step 1 write -> Step 2 admission -> Step 3 Step 2.45 follow-up (latched, no Step 4!).
        assert steps == 3, label
        assert tel["skipped_verification_triggered"] is True, label
        assert tel["skipped_verification_requests"] == 1, label
        assert tel["skipped_verification_budget_hit"] is False, label
        assert tel["self_confession_fix_triggered"] is False, label
        assert "do NOT make speculative edits or alter/undo already-verified work" in prompt_txt
        assert aux == []

    for label, text in (
        (
            "retired_t002_son",
            "I didn't scroll to September or February in the calendar afterwards, "
            "so I haven't seen the imported events there.",
        ),
        (
            "retired_t072_son",
            "I didn't scroll through the compiled PDF to look at the figure, "
            "so check that it rendered as expected.",
        ),
    ):
        steps, _p, tel, _aux, _no_ask = await _run_summary(label, text)
        assert steps == 2, label
        assert tel["skipped_verification_triggered"] is False, label
        assert tel["skipped_verification_requests"] == 0, label

    # 2a. Headless guest_worker with ask_dir (mcp__desktop_ask_user mounted, no
    # interactive chat channel) STILL evaluates no_ask=True and fires Pattern 4!
    steps_mcp, _p, tel_mcp, _aux, no_ask_mcp = await _run_summary(
        "t065_sol_mcp_desktop_ask_user",
        "No tickets were booked, and no payment was submitted.",
        extra_tool_name="mcp__desktop_ask_user",
    )
    assert no_ask_mcp is True
    assert steps_mcp == 3
    assert tel_mcp["skipped_verification_triggered"] is True
    assert tel_mcp["skipped_verification_requests"] == 1

    # 2b. Interactive native ``ask`` tool keeps no_ask=False and suppresses Pattern 4!
    steps_ask, _p, tel_ask, _aux, no_ask_native = await _run_summary(
        "t065_sol_with_native_ask",
        "No tickets were booked, and no payment was submitted.",
        extra_tool_name="ask",
    )
    assert no_ask_native is False
    assert steps_ask == 2
    assert tel_ask["skipped_verification_triggered"] is False
    assert tel_ask["skipped_verification_requests"] == 0

    # 2c. Interactive ``self._ask_user`` callback keeps no_ask=False and suppresses Pattern 4!
    steps_cb, _p, tel_cb, _aux, no_ask_cb = await _run_summary(
        "t065_sol_with_ask_handler",
        "No tickets were booked, and no payment was submitted.",
        with_ask_handler=True,
    )
    assert no_ask_cb is False
    assert steps_cb == 2
    assert tel_cb["skipped_verification_triggered"] is False
    assert tel_cb["skipped_verification_requests"] == 0

    # 3. All 6 Gen 15 honest caveats + benign restraint -> ZERO FPs (0 extra requests)!
    fp_cases = [
        ("q1_lengths", "The bars are still at their Q1 lengths per the table."),
        ("save_addr", "Chrome 'Save address?' popup stayed visible."),
        ("ssh_unable", "I was unable to verify SSH login because port 22 timed out."),
        ("borderline", "One row was borderline so I kept the primary label."),
        ("james_park", "Listed James Park as CTO based on the memo."),
        ("toast", "Booking confirmation toast message appeared cleanly."),
        ("desktop_ro", "I only read the Desktop images. I didn't change or copy any of them."),
        ("as_requested", "No payment was submitted as requested."),
    ]
    for label, text in fp_cases:
        steps, _p, tel, _aux, _no_ask = await _run_summary(f"fp_{label}", text)
        assert steps == 2, f"False positive on {label}"
        assert tel["skipped_verification_triggered"] is False, label
        assert tel["skipped_verification_requests"] == 0, label

    # 4. Read-only Q&A (0 mutations, 0 GUI tool calls) -> never fires!
    steps_ro, _p, tel_ro, _aux, _no_ask = await _run_summary(
        "readonly_qa",
        "I didn't check the calendar view.",
        mutate=False,
    )
    assert steps_ro == 1
    assert tel_ro["skipped_verification_triggered"] is False

    # 5. mode="off" (automation_pipeline invariance) -> completely skipped, aux == []!
    steps_off, _p, tel_off, aux_off, _no_ask = await _run_summary(
        "mode_off",
        "I didn't scroll through the compiled PDF to look at the figure.",
        mode="off",
    )
    assert steps_off == 2
    assert tel_off["skipped_verification_triggered"] is False
    assert tel_off["skipped_verification_requests"] == 0
    assert aux_off == []

    # 6. Secret scrubbing inside Step 2.45 prompt and telemetry.
    secret_val = "sk-placeholder-skipped-check"
    steps_sec, prompt_sec, tel_sec, _aux, _no_ask = await _run_summary(
        "secret_scrub",
        f"The target file for token {secret_val} was not overwritten due to a guardrail block.",
        secrets=(secret_val,),
    )
    assert steps_sec == 3
    assert tel_sec["skipped_verification_triggered"] is True
    assert secret_val not in prompt_sec
    assert all(secret_val not in s for s in tel_sec["skipped_verification_snippets"])


@pytest.mark.asyncio
async def test_gen16_1_step230_skipped_when_step225_exhausts_budget(
    tmp_path: Path, config_dir: Path
) -> None:
    """Gen 16.1 (MAJOR-3): when Step 2.25 exhausts its 12-request cap cleanly,
    Step 2.30 MUST NOT chain immediately afterward even when an uninspected
    visual deliverable was written in the same turn."""
    del config_dir
    ws = tmp_path / "ws_step225_blocks_step230"
    ws.mkdir()

    async def write_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        name = str(args.get("path", "out.txt"))
        p = ws / name
        if name.endswith(".png"):
            p.write_bytes(_png_bytes())
        else:
            p.write_text(str(args.get("content", "")), encoding="utf-8")
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="write", content=[TextContent(text="wrote")]
        )

    async def read_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="read", content=[TextContent(text="read-ok")]
        )

    step = 0

    def reply(_req: ChatRequest) -> list[Any]:
        nonlocal step
        step += 1
        if step == 1:
            return _usage_tool_turn(
                "write", {"path": "broken.py", "content": "def broken(:\n"}, call_id="c-1"
            )
        if step == 2:
            return _usage_tool_turn("write", {"path": "chart.png", "content": ""}, call_id="c-2")
        if step == 3:
            return _usage_text_turn("Wrote broken.py and chart.png.")
        # Steps 4..14 (requests 1..11 of Step 2.25 cap=12): keep reading until request 11 refuses.
        if 4 <= step <= 14:
            return _usage_tool_turn("read", {"path": "broken.py"}, call_id=f"ig-{step}")
        # Step 15 (request 12/12): honors refusal cue cleanly with stop_reason="stop".
        if step == 15:
            return _usage_text_turn("Repair budget reached; concluding honestly.")
        raise AssertionError(f"Step 2.30 must not chain after Step 2.25 budget hit (step={step})")

    sess = _make_session(
        tmp_path / "sess_step225_blocks_step230",
        _ScopedTreeStream(reply),
        tools=[
            AgentTool(
                name="write",
                label="Write",
                description="w",
                parameters={"type": "object", "properties": {"path": {"type": "string"}}},
                approval_tier="write",
                execute=write_exec,
            ),
            AgentTool(
                name="read",
                label="Read",
                description="r",
                parameters={"type": "object", "properties": {"path": {"type": "string"}}},
                approval_tier="read",
                execute=read_exec,
            ),
        ],
        cwd=ws,
    )
    sess.set_completion_verification("auto", strategy="verified")
    # A caller-installed cap: only then are the check budgets enforced.
    sess.set_completion_verification_context(remaining_wall_s_provider=lambda: 3600.0)
    try:
        await sess.prompt("Create broken.py and chart.png.")
    finally:
        await sess.dispose()

    assert step == 15
    tel = sess.completion_verification_telemetry
    assert tel["integrity_gate_triggered_count"] == 1
    assert tel["integrity_gate_requests"] == 12
    assert tel["integrity_gate_budget_hit"] is True
    assert tel["visual_gate_triggered_count"] == 0
    assert tel["visual_gate_requests"] == 0


@pytest.mark.asyncio
async def test_gen16_1_step230_coarse_mtime_write_after_screenshot_still_fires(
    tmp_path: Path, config_dir: Path
) -> None:
    """Gen 16.1 (MINOR-1): an explicit write AFTER a screenshot whose disk mtime
    lands ``<= last_image_inspection_ns`` (1s-coarse FS like HFS+/FAT/NFS/9p or
    same 4ms kernel tick) STILL triggers Step 2.30 because
    ``explicit_write_file_seqs[path] > last_image_inspection_seq``."""
    del config_dir
    ws = tmp_path / "ws_coarse_mtime"
    ws.mkdir()
    out_png = ws / "slide_preview.png"
    out_png.write_bytes(_png_bytes())

    async def screenshot_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="mcp__desktop_screenshot",
            content=[TextContent(text="screenshot"), _png_image_content()],
        )

    async def write_coarse_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        target = ws / str(args.get("path", "slide_preview.png"))
        target.write_bytes(_png_bytes())
        # Simulate a 1-second-coarse filesystem / same-tick clock where mtime
        # truncates strictly below ``last_image_inspection_ns``.
        coarse_ns = (time.time_ns() // 1_000_000_000) * 1_000_000_000 - 1_000_000_000
        os.utime(target, ns=(coarse_ns, coarse_ns))
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="write", content=[TextContent(text="wrote")]
        )

    step = 0

    def reply(_req: ChatRequest) -> list[Any]:
        nonlocal step
        step += 1
        if step == 1:
            return _usage_tool_turn("mcp__desktop_screenshot", {}, call_id="cm-1")
        if step == 2:
            return _usage_tool_turn("write", {"path": "slide_preview.png"}, call_id="cm-2")
        if step == 3:
            return _usage_text_turn("Updated slide_preview.png.")
        if step == 4:
            return _usage_text_turn("Visually inspected updated slide_preview.png.")
        raise AssertionError(f"Unexpected step {step}")

    sess = _make_session(
        tmp_path / "sess_coarse_mtime",
        _ScopedTreeStream(reply),
        tools=[
            AgentTool(
                name="write",
                label="Write",
                description="w",
                parameters={"type": "object", "properties": {"path": {"type": "string"}}},
                approval_tier="write",
                execute=write_coarse_exec,
            ),
            AgentTool(
                name="mcp__desktop_screenshot",
                label="Screenshot",
                description="s",
                parameters={"type": "object", "properties": {}},
                approval_tier="read",
                execute=screenshot_exec,
            ),
        ],
        cwd=ws,
    )
    sess.set_completion_verification("auto")
    try:
        await sess.prompt("Update slide_preview.png and verify.")
    finally:
        await sess.dispose()

    turn_ledger = sess._turn_artifact_ledger
    assert turn_ledger is not None
    assert turn_ledger.last_image_inspection_seq == 1
    assert turn_ledger.explicit_write_file_seqs["slide_preview.png"] == 2
    assert out_png.stat().st_mtime_ns <= turn_ledger.last_image_inspection_ns
    assert step == 4
    tel = sess.completion_verification_telemetry
    assert tel["visual_gate_triggered_count"] == 1
    assert tel["visual_gate_paths"] == ["slide_preview.png"]


# ---------------------------------------------------------------------------
# Gen 17: Pre-Mutation OOXML Backups, Adaptive Budget & Scratch-Workbook FP Fix
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen17_pre_mutation_ooxml_backup_adaptive_budget_and_cleanup(
    tmp_path: Path, config_dir: Path
) -> None:
    """Gen 17 Pillar 1 end-to-end: on a workspace session with a real
    ``sessions/<id>/`` scratchpad, wiping 4 template slides:
    - preserves a pristine backup under ``<scratchpad>/.pre_mutation_backups/``
      during the turn (never inside the user's workspace);
    - surfaces the backup path inside Step 2.25's remediation prompt;
    - expands the Step 2.25 repair budget adaptively to 16 requests (4 wiped slides);
    - deletes ``.pre_mutation_backups/`` immediately when the turn finishes
      (before ``dispose()``) so it never leaks into ``network.sync`` manifests."""
    import asyncio
    import zipfile

    from local_operator.harness.artifact_ledger import PRE_MUTATION_BACKUP_DIRNAME
    from local_operator.network import sync as net_sync

    del config_dir
    ws = tmp_path / "ws_gen17_pptx"
    (ws / "Desktop").mkdir(parents=True)
    deck_path = ws / "Desktop" / "board_deck.pptx"

    def _shape_xml(sid: int, name: str, text: str) -> str:
        return (
            "<p:sp>"
            f'<p:nvSpPr><p:cNvPr id="{sid}" name="{name}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            "<p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>"
            f"<a:p><a:r><a:t>{text}</a:t></a:r></a:p>"
            "</p:txBody></p:sp>"
        )

    def _write_deck(path: Path, slides: list[str]) -> None:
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

    rich_slide = "".join(_shape_xml(i + 2, f"Card{i}", f"Metric {i}") for i in range(6))
    _write_deck(deck_path, [rich_slide] * 4)
    pristine_bytes = deck_path.read_bytes()

    async def bash_wipe(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        del args
        wiped_slide = _shape_xml(2, "Blank", "Wiped")
        _write_deck(deck_path, [wiped_slide] * 4)
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="bash", content=[TextContent(text="wiped")]
        )

    # Place transcript under ``sessions/<id>`` so ``_scratchpad_dir()`` is active!
    sess_dir = tmp_path / "sessions" / "sess-gen17-backup"
    backup_dir = sess_dir / "scratchpad" / PRE_MUTATION_BACKUP_DIRNAME

    observed_gate_prompt = ""
    observed_budget_limit = 0
    observed_backup_bytes: bytes | None = None
    step = 0
    sess_holder: list[Session] = []

    def reply(req: ChatRequest) -> list[Any]:
        nonlocal step, observed_gate_prompt, observed_budget_limit, observed_backup_bytes
        step += 1
        if step == 1:
            return _usage_tool_turn(
                "bash",
                {"command": "python3 rebuild.py -o Desktop/board_deck.pptx"},
                call_id="g17-1",
            )
        if step == 2:
            return _usage_text_turn("Updated Desktop/board_deck.pptx.")
        if step == 3:
            observed_gate_prompt = _last_user_text(req)
            if sess_holder and sess_holder[0]._turn_integrity_gate_budget is not None:
                observed_budget_limit = sess_holder[0]._turn_integrity_gate_budget.max_requests
            # Backup MUST be intact during Step 2.25 remediation inside the turn.
            assert backup_dir.is_dir()
            backup_files = list(backup_dir.iterdir())
            assert len(backup_files) == 1
            observed_backup_bytes = backup_files[0].read_bytes()
            return _usage_text_turn("Restored slides from backup copy.")
        if step == 4:
            # Step 2.30 visual inspection gate runs cleanly after Step 2.25 finishes.
            return _usage_text_turn("Visually verified restored slides.")
        raise AssertionError(f"Unexpected step {step}")

    sess = _make_session(
        sess_dir,
        _ScopedTreeStream(reply),
        tools=[
            AgentTool(
                name="bash",
                label="Bash",
                description="bash",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                approval_tier="write",
                execute=bash_wipe,
            ),
            AgentTool(
                name="read",
                label="Read",
                description="read",
                parameters={"type": "object", "properties": {"path": {"type": "string"}}},
                approval_tier="read",
                execute=lambda cid, *_a, **_kw: asyncio.sleep(
                    0,
                    result=ToolResult(
                        tool_call_id=cid, tool_name="read", content=[TextContent(text="ok")]
                    ),
                ),
            ),
        ],
        cwd=ws,
    )
    sess_holder.append(sess)
    sess.set_completion_verification("auto", strategy="deterministic")
    try:
        await sess.prompt("Update Desktop/board_deck.pptx in place.")
        assert step == 4
        assert observed_budget_limit == 14
        assert "Original pre-mutation template copy preserved at " in observed_gate_prompt
        assert str(backup_dir) in observed_gate_prompt
        assert observed_backup_bytes == pristine_bytes
        assert not (ws / PRE_MUTATION_BACKUP_DIRNAME).exists()
        # Turn-end cleanup deletes .pre_mutation_backups immediately (before dispose())
        # so it never lingers on disk or leaks into network/sync session manifests.
        assert not backup_dir.exists()
        manifest = net_sync.build_manifest(tmp_path, "sess-gen17-backup")
        assert not any(PRE_MUTATION_BACKUP_DIRNAME in k for k in manifest["trees"])
        assert deck_path.is_file()
    finally:
        await sess.dispose()

    assert not backup_dir.exists()
    assert deck_path.is_file()


@pytest.mark.asyncio
async def test_gen17_turn_end_backup_cleanup_sync_isolation_and_crash_resume_fallback(
    tmp_path: Path, config_dir: Path
) -> None:
    """Gen 17 Wave 1 MAJOR-1 regression:
    1. After a read-only Q&A turn (0 tool calls) on a workspace containing OOXML
       files, ``.pre_mutation_backups/`` is gone immediately when ``prompt()``
       returns AND absent from ``local_operator.network.sync.build_manifest``.
    2. After a mutating turn, ``.pre_mutation_backups/`` is likewise gone
       immediately on return and absent from ``build_manifest``.
    3. Crash + ``--resume`` fallback: a fresh ``Session`` with
       ``_turn_backup_dir is None`` sweeps orphaned ``scratchpad/.pre_mutation_backups/``
       via ``_cleanup_turn_pre_mutation_backups()`` without touching sibling
       scratchpad files."""
    import zipfile

    from local_operator.harness.artifact_ledger import PRE_MUTATION_BACKUP_DIRNAME
    from local_operator.network import sync as net_sync

    del config_dir
    ws = tmp_path / "ws_major1"
    (ws / "Desktop").mkdir(parents=True)
    deck_path = ws / "Desktop" / "private_board.pptx"
    with zipfile.ZipFile(deck_path, "w") as zf:
        zf.writestr(
            "ppt/presentation.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst></p:presentation>',
        )
        zf.writestr(
            "ppt/_rels/presentation.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
            'Target="slides/slide1.xml"/></Relationships>',
        )
        zf.writestr(
            "ppt/slides/slide1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            "<p:cSld><p:spTree><p:sp>"
            '<p:nvSpPr><p:cNvPr id="2" name="T"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            "<p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>"
            "<a:p><a:r><a:t>Confidential</a:t></a:r></a:p></p:txBody></p:sp>"
            "</p:spTree></p:cSld></p:sld>",
        )

    store_root = tmp_path / "store"
    # 1. Pure read-only Q&A turn (0 tool calls)
    noop_dir = store_root / "sessions" / "sess-noop"
    noop_backup = noop_dir / "scratchpad" / PRE_MUTATION_BACKUP_DIRNAME
    s_noop = _make_session(
        noop_dir,
        _ScopedTreeStream(lambda _req: _usage_text_turn("It is 9:00 AM.")),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    s_noop.set_completion_verification("auto", strategy="deterministic")
    try:
        await s_noop.prompt("What time is it?")
        assert not noop_backup.exists()
        noop_manifest = net_sync.build_manifest(store_root, "sess-noop")
        assert not any(PRE_MUTATION_BACKUP_DIRNAME in k for k in noop_manifest["trees"])
    finally:
        await s_noop.dispose()

    # 2. Mutating turn (tool call writes workspace file)
    mut_dir = store_root / "sessions" / "sess-mut"
    mut_backup = mut_dir / "scratchpad" / PRE_MUTATION_BACKUP_DIRNAME
    mut_step = 0

    def mut_reply(_req: ChatRequest) -> list[Any]:
        nonlocal mut_step
        mut_step += 1
        if mut_step == 1:
            return _usage_tool_turn(
                "write", {"path": "notes.txt", "content": "updated\n"}, call_id="m1"
            )
        return _usage_text_turn("Updated notes.txt.")

    s_mut = _make_session(
        mut_dir,
        _ScopedTreeStream(mut_reply),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    s_mut.set_completion_verification("auto", strategy="deterministic")
    try:
        await s_mut.prompt("Write notes.txt.")
        assert mut_step == 2
        assert not mut_backup.exists()
        mut_manifest = net_sync.build_manifest(store_root, "sess-mut")
        assert not any(PRE_MUTATION_BACKUP_DIRNAME in k for k in mut_manifest["trees"])
    finally:
        await s_mut.dispose()

    # 3. Crash + --resume fallback when _turn_backup_dir is None
    crash_dir = store_root / "sessions" / "sess-crash"
    crash_pad = crash_dir / "scratchpad"
    crash_backup = crash_pad / PRE_MUTATION_BACKUP_DIRNAME
    crash_backup.mkdir(parents=True)
    # Materialise a minimal prior transcript line as a real crashed session has.
    (crash_dir / "transcript.jsonl").write_text(
        '{"type":"session","id":"sess-crash"}\n', encoding="utf-8"
    )
    (crash_backup / "deadbeef_orphan.pptx").write_bytes(b"orphaned-backup")
    user_note = crash_pad / "user_note.txt"
    user_note.write_text("keep me", encoding="utf-8")

    s_crash = _make_session(
        crash_dir,
        _ScopedTreeStream(lambda _req: _usage_text_turn("ok")),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    try:
        assert s_crash._turn_backup_dir is None
        s_crash._cleanup_turn_pre_mutation_backups(clear_ledger=False)
        assert not crash_backup.exists()
        assert user_note.read_text(encoding="utf-8") == "keep me"
        crash_manifest = net_sync.build_manifest(store_root, "sess-crash")
        assert not any(PRE_MUTATION_BACKUP_DIRNAME in k for k in crash_manifest["trees"])
        assert "scratchpad/user_note.txt" in crash_manifest["trees"]
    finally:
        await s_crash.dispose()


def test_gen17_step225_scratch_workbook_fp_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gen 17 Pillar 1: brand-new intermediate workbooks like ``x/out/stage1.xlsx``
    produce 0 FP when ``Desktop/FY26_GTM_Planning_Model_Broken.xlsx`` is modified
    in place, while the in-place deliverable and any named brand-new workbook
    STILL block on ``XLSX_FORMULA_CACHE_STALE``."""
    import shutil

    from local_operator.harness.artifact_integrity import capture_structural_fingerprint
    from local_operator.session.session import _run_step225_checks_sync

    monkeypatch.setattr(
        shutil, "which", lambda name: "/usr/bin/soffice" if name == "soffice" else None
    )

    ws = tmp_path / "ws_scratch_xlsx"
    (ws / "Desktop").mkdir(parents=True)
    (ws / "x" / "out").mkdir(parents=True)

    cached_rows = '<row r="1"><c r="A1"><v>10</v></c><c r="B1"><f>A1*2</f><v>20</v></c></row>'
    uncached_rows = '<row r="1"><c r="A1"><v>10</v></c><c r="B1"><f>A1*2</f></c></row>'

    primary = ws / "Desktop" / "FY26_GTM_Planning_Model_Broken.xlsx"
    _make_xlsx(primary, sheets=[("Model", _sheet_xml(cached_rows))])
    pre_primary = capture_structural_fingerprint(primary)
    assert pre_primary is not None

    # Scratch intermediate workbook with uncached formulas (brand new, pre_fp is None).
    stage1 = ws / "x" / "out" / "stage1.xlsx"
    _make_xlsx(stage1, sheets=[("Model", _sheet_xml(uncached_rows))])

    # Case 1: Primary edited in place cleanly (cached), scratch stage1.xlsx left uncached -> 0 FP!
    ib1, sb1, gb1 = _run_step225_checks_sync(
        candidate_entries=[(str(stage1), stage1), (str(primary), primary)],
        cwd=ws,
        pre_fingerprints={str(primary): pre_primary},
        has_git_write_activity=False,
        git_start_head=None,
        extra_git_probe_dirs=(),
        request_text="Fix Desktop/FY26_GTM_Planning_Model_Broken.xlsx in place.",
        final_text="Recalculated and saved Desktop/FY26_GTM_Planning_Model_Broken.xlsx.",
    )
    assert ib1 == [] and sb1 == [] and gb1 == []

    # Case 2: Primary itself is left uncached -> STILL blocks in struct_blocking,
    # while stage1.xlsx stays excluded from integrity_blocking!
    _make_xlsx(primary, sheets=[("Model", _sheet_xml(uncached_rows))])
    ib2, sb2, gb2 = _run_step225_checks_sync(
        candidate_entries=[(str(stage1), stage1), (str(primary), primary)],
        cwd=ws,
        pre_fingerprints={str(primary): pre_primary},
        has_git_write_activity=False,
        git_start_head=None,
        extra_git_probe_dirs=(),
        request_text="Fix Desktop/FY26_GTM_Planning_Model_Broken.xlsx in place.",
        final_text="Updated Desktop/FY26_GTM_Planning_Model_Broken.xlsx.",
    )
    assert ib2 == []
    assert [f.code for f in sb2] == ["XLSX_FORMULA_CACHE_STALE"]
    assert sb2[0].path == str(primary)
    assert gb2 == []

    # Case 3: Brand-new workbook explicitly named in final_text STILL blocks!
    ib3, sb3, gb3 = _run_step225_checks_sync(
        candidate_entries=[(str(stage1), stage1)],
        cwd=ws,
        pre_fingerprints={},
        has_git_write_activity=False,
        git_start_head=None,
        extra_git_probe_dirs=(),
        request_text="Create the staged model.",
        final_text="Saved the final workbook to x/out/stage1.xlsx.",
    )
    assert [f.code for f in ib3] == ["XLSX_FORMULA_CACHE_STALE"]
    assert sb3 == [] and gb3 == []


@pytest.mark.asyncio
async def test_gen19b_step230_high_res_image_crop_guidance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gen 19B Slice 2C: Step 2.30 appends full-canvas + 1:1 zoomed crop guidance
    ONLY when an uninspected raster deliverable has ``max(width, height) >= 2000``."""
    import io

    from PIL import Image

    from local_operator.harness.completion_gate import (
        VISUAL_INSPECTION_HIGH_RES_CROP_HINT,
    )
    from local_operator.harness.types import Message

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_hi_res"))
    ws = tmp_path / "ws_hi_res"
    ws.mkdir()

    def _png_bytes(width: int, height: int) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (width, height), (30, 60, 90)).save(buf, format="PNG")
        return buf.getvalue()

    low_png = ws / "chart_small.png"
    low_png.write_bytes(_png_bytes(1999, 1080))
    hi_png = ws / "poster_4k.png"
    hi_png.write_bytes(_png_bytes(2000, 1200))
    corrupt_png = ws / "corrupt.png"
    corrupt_png.write_bytes(b"not-a-valid-png-header")

    async def _run_visual_gate(filename: str) -> str:
        s = _make_session(
            tmp_path / f"sess_{filename}",
            _ScopedTreeStream(lambda _r: _usage_text_turn("ok")),
            tools=_make_workspace_tools(ws),
            cwd=ws,
        )
        s.set_completion_verification("auto", strategy="deterministic")
        monkeypatch.setattr(s, "_completion_turn_ended_cleanly", lambda: True)
        try:
            ledger = s._ensure_turn_artifact_ledger()
            ledger._file_mutation_count = 1
            ledger._step_seq = 2
            ledger._add_mutated_file(filename, explicit=True, step_seq=2, direct_write_seq=2)
            msgs = await s._visual_inspection_continuation()
            assert len(msgs) == 1
            assert isinstance(msgs[0], Message)
            return msgs[0].text or ""
        finally:
            await s.dispose()

    low_prompt = await _run_visual_gate("chart_small.png")
    assert "chart_small.png" in low_prompt
    assert VISUAL_INSPECTION_HIGH_RES_CROP_HINT not in low_prompt

    hi_prompt = await _run_visual_gate("poster_4k.png")
    assert "poster_4k.png" in hi_prompt
    assert VISUAL_INSPECTION_HIGH_RES_CROP_HINT in hi_prompt
    assert "1:1 zoomed crop(s)" in hi_prompt

    # Unreadable/corrupt raster fails safe without raising or appending high-res hint.
    corrupt_prompt = await _run_visual_gate("corrupt.png")
    assert "corrupt.png" in corrupt_prompt
    assert VISUAL_INSPECTION_HIGH_RES_CROP_HINT not in corrupt_prompt
