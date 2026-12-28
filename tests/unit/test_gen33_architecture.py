"""Gen 33 architecture regression & E2E verification suite.

Covers all 4 Gen 33 pillars:
- Pillar 1: Step 2.35 Warm Evidence-Grounded Adversarial Verification (default
  ``strategy="deterministic"``), anti-rubber-stamp 1-shot nudge & clean fast-exit,
  opt-in ``strategy="cold_critic"``, ``#5622`` uncapped safety, operator steer
  supremacy, and the 3 latent Cold Verifier / CDP browser bug fixes.
- Pillar 2: Expanded ``$0`` Pre-Mutation Structural Diff (``.xlsx`` added cols,
  relocated blocks, chart XML deltas; ``.pptx`` tables + unembedded media; ``.odp``
  slide/table/shape diff; ``.tex``/``.md`` lazy & baseline markup backups + renamed
  ``\\item``/bullet labels; sibling-created baseline resolution) and blocking ``$0``
  integrity findings (``ODP_UNEMBEDDED_MEDIA``, ``PPTX_UNEMBEDDED_MEDIA``,
  ``XLSX_CHART_BROKEN_SERIES_REF``, ``XLSX_CHART_BROKEN_XML``).
- Pillar 3: Concise ``eval`` wire description, true ``25:1`` (``0.04``) custom
  Anthropic proxy flush calibration (zero ambient env reads), late-run &
  verification-phase economic stale-flush suppression, and non-GUI high-image
  economic compaction + multi-image ``read``/``eval`` reclamation.
- Pillar 4: Early-Surrender Guard (``detect_early_surrender_admissions``) with
  strict ``#5622`` uncapped & external-blocker isolation.
"""

from __future__ import annotations

import base64
import io
import json
import re
import zipfile
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from local_operator.compaction import pruning
from local_operator.harness import artifact_integrity as ai
from local_operator.harness import artifact_ledger as al
from local_operator.harness import completion_gate as cg
from local_operator.harness import contract_verifier as cv
from local_operator.harness import verifier_browser as vb
from local_operator.harness.types import (
    AgentTool,
    CapturedFrame,
    ChatRequest,
    ImageContent,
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
from local_operator.session.session import Session, _is_custom_anthropic_proxy_base_url
from local_operator.session.transcript import Transcript
from local_operator.tools.eval import build_eval_tool

REPO_ROOT = Path(__file__).resolve().parents[2]

VISION_MODEL = ModelSpec(
    provider="anthropic",
    model_id="claude-sonnet-5-5",
    context_window=1_000_000,
    supports_images=True,
    supports_prompt_cache=True,
)
TEXT_MODEL = ModelSpec(
    provider="anthropic",
    model_id="claude-sonnet-5-5",
    context_window=1_000_000,
    supports_images=False,
    supports_prompt_cache=True,
)


def _make_png(
    width: int = 320, height: int = 240, color: tuple[int, int, int] = (40, 80, 140)
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_jpeg(width: int = 1280, height: int = 720) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (30, 60, 90)).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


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
    """Minimal forkable stream helper supporting ``install_scoped_request_budget``."""

    def __init__(self, handler: Callable[[ChatRequest], list[StreamEvent]]) -> None:
        self._handler = handler
        self._scoped_request_budgets: list[Any] = []
        self.requests: list[ChatRequest] = []

    def install_scoped_request_budget(self, budget: Any) -> Callable[[], None]:
        self._scoped_request_budgets.append(budget)

        def _uninstall() -> None:
            if budget in self._scoped_request_budgets:
                self._scoped_request_budgets.remove(budget)

        return _uninstall

    def fork_for_subagent(self, **_kw: Any) -> _ForkableStream:
        return _ForkableStream(self._handler)

    async def __call__(
        self, request: ChatRequest, _signal: Any = None
    ) -> AsyncIterator[StreamEvent]:
        self.requests.append(request)
        for budget in list(self._scoped_request_budgets):
            budget.used = int(getattr(budget, "used", 0) or 0) + 1
        for event in self._handler(request):
            yield event


def _make_workspace_tools(ws: Path, *, include_gui: bool = False) -> list[AgentTool]:
    async def _read(call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any) -> ToolResult:
        p = ws / str(args.get("path") or "")
        if p.suffix.lower() == ".png" and p.is_file():
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            return ToolResult(
                tool_call_id=call_id,
                tool_name="read",
                content=[
                    TextContent(text=f"Image {p.name}"),
                    ImageContent(data=b64, mime_type="image/png"),
                ],
                details={"path": str(p)},
            )
        txt = p.read_text(encoding="utf-8") if p.is_file() else ""
        return ToolResult(
            tool_call_id=call_id,
            tool_name="read",
            content=[TextContent(text=txt)],
            details={"path": str(p)},
        )

    async def _write(call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any) -> ToolResult:
        p = ws / str(args.get("path") or "")
        p.parent.mkdir(parents=True, exist_ok=True)
        content = str(args.get("content") or "")
        if p.suffix.lower() == ".png":
            p.write_bytes(_make_png())
        else:
            p.write_text(content, encoding="utf-8")
        return ToolResult(
            tool_call_id=call_id,
            tool_name="write",
            content=[TextContent(text=f"Wrote {p.name}")],
            details={"path": str(p)},
        )

    async def _bash(call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=call_id,
            tool_name="bash",
            content=[TextContent(text="ok")],
            details={"exit_code": 0},
        )

    tools = [
        AgentTool(name="read", description="read", approval_tier="read", execute=_read),
        AgentTool(name="write", description="write", approval_tier="write", execute=_write),
        AgentTool(name="bash", description="bash", approval_tier="exec", execute=_bash),
    ]
    if include_gui:
        shot_b64 = base64.b64encode(_make_png(400, 300)).decode("ascii")

        async def _gui(call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any) -> ToolResult:
            del args
            return ToolResult(
                tool_call_id=call_id,
                tool_name="mcp__desktop_actions",
                content=[
                    TextContent(text="gui ok"),
                    ImageContent(data=shot_b64, mime_type="image/png"),
                ],
            )

        tools.append(
            AgentTool(
                name="mcp__desktop_actions",
                description="gui",
                approval_tier="exec",
                execute=_gui,
            )
        )
    return tools


# ---------------------------------------------------------------------------
# Minimal Office/ODF archive builders for Pillar 2 tests
# ---------------------------------------------------------------------------


def _build_xlsx(
    path: Path,
    *,
    sheets: Mapping[str, Sequence[tuple[str, str | int | float]]],
    charts: Mapping[str, str] | None = None,
) -> Path:
    shared: list[str] = []
    shared_idx: dict[str, int] = {}

    def _ss(s: str) -> int:
        if s not in shared_idx:
            shared_idx[s] = len(shared)
            shared.append(s)
        return shared_idx[s]

    wb_sheets_xml: list[str] = []
    wb_rels_xml: list[str] = []
    sheet_xmls: dict[str, str] = {}
    for idx, (s_name, cells) in enumerate(sheets.items(), start=1):
        wb_sheets_xml.append(
            f'<sheet name="{s_name}" sheetId="{idx}" '
            f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            f'r:id="rId{idx}"/>'
        )
        wb_rels_xml.append(
            f'<Relationship Id="rId{idx}" '
            f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{idx}.xml"/>'
        )
        by_row: dict[int, list[tuple[str, str | int | float]]] = {}
        for ref, val in cells:
            m = re.match(r"^[A-Za-z]+(\d+)$", ref)
            assert m is not None
            by_row.setdefault(int(m.group(1)), []).append((ref, val))
        rows_xml: list[str] = []
        for r_num in sorted(by_row):
            c_xml: list[str] = []
            for ref, val in by_row[r_num]:
                if isinstance(val, str):
                    c_xml.append(f'<c r="{ref}" t="s"><v>{_ss(val)}</v></c>')
                else:
                    c_xml.append(f'<c r="{ref}"><v>{val}</v></c>')
            rows_xml.append(f'<row r="{r_num}">' + "".join(c_xml) + "</row>")
        sheet_xmls[f"xl/worksheets/sheet{idx}.xml"] = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            "<sheetData>" + "".join(rows_xml) + "</sheetData></worksheet>"
        )

    ss_items = "".join(f"<si><t>{s}</t></si>" for s in shared)
    ss_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"{ss_items}</sst>"
    )
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheets>" + "".join(wb_sheets_xml) + "</sheets></workbook>"
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(wb_rels_xml)
        + "</Relationships>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/sharedStrings.xml", ss_xml)
        for member, xml_text in sheet_xmls.items():
            zf.writestr(member, xml_text)
        for chart_name, chart_xml in (charts or {}).items():
            zf.writestr(chart_name, chart_xml)
    return path


def _build_pptx(
    path: Path,
    *,
    slides: list[dict[str, int]],
    external_media_targets: list[tuple[str, str]] | None = None,
) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        sld_ids: list[str] = []
        pres_rels: list[str] = []
        for idx, spec in enumerate(slides, start=1):
            sld_ids.append(
                f'<p:sldId id="{255 + idx}" '
                f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
                f'r:id="rId{idx}"/>'
            )
            pres_rels.append(
                f'<Relationship Id="rId{idx}" '
                f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
                f'Target="slides/slide{idx}.xml"/>'
            )
            shapes = "".join(
                f'<p:sp><p:nvSpPr><p:cNvPr id="{i + 2}" name="S{i}"/></p:nvSpPr>'
                f"<p:txBody><a:p><a:r><a:t>Text {i}</a:t></a:r></a:p></p:txBody></p:sp>"
                for i in range(spec.get("shapes", 1))
            )
            pics = "".join(
                f'<p:pic><p:nvPicPr><p:cNvPr id="{100 + i}" name="P{i}"/></p:nvPicPr></p:pic>'
                for i in range(spec.get("images", 0))
            )
            tables = "".join(
                "<p:graphicFrame><a:graphic><a:graphicData><a:tbl><a:tr><a:tc/></a:tr></a:tbl>"
                "</a:graphicData></a:graphic></p:graphicFrame>"
                for _ in range(spec.get("tables", 0))
            )
            slide_xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                f"<p:cSld><p:spTree>{shapes}{pics}{tables}</p:spTree></p:cSld></p:sld>"
            )
            zf.writestr(f"ppt/slides/slide{idx}.xml", slide_xml)
        zf.writestr(
            "ppt/presentation.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            "<p:sldIdLst>" + "".join(sld_ids) + "</p:sldIdLst></p:presentation>",
        )
        zf.writestr(
            "ppt/_rels/presentation.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(pres_rels)
            + "</Relationships>",
        )
        if external_media_targets:
            rels_rows: list[str] = []
            img_rel_type = (
                "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
            )
            pkg_rel_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
            for r_i, (target, mode) in enumerate(external_media_targets, start=1):
                mode_attr = f' TargetMode="{mode}"' if mode else ""
                rels_rows.append(
                    f'<Relationship Id="rIdM{r_i}" '
                    f'Type="{img_rel_type}" '
                    f'Target="{target}"{mode_attr}/>'
                )
            zf.writestr(
                "ppt/slides/_rels/slide1.xml.rels",
                '<?xml version="1.0" encoding="UTF-8"?>'
                f'<Relationships xmlns="{pkg_rel_ns}">' + "".join(rels_rows) + "</Relationships>",
            )
    return path


def _build_odp(
    path: Path,
    *,
    slides: list[dict[str, int]],
    image_hrefs: list[str] | None = None,
) -> Path:
    pages: list[str] = []
    for idx, spec in enumerate(slides, start=1):
        frames = "".join("<draw:frame/>" for _ in range(spec.get("shapes", 1)))
        charts = "".join("<draw:object/>" for _ in range(spec.get("charts", 0)))
        tables = "".join("<table:table/>" for _ in range(spec.get("tables", 0)))
        imgs = ""
        if idx == 1 and image_hrefs:
            imgs = "".join(
                f'<draw:frame><draw:image xlink:href="{href}"/></draw:frame>'
                for href in image_hrefs
            )
        else:
            imgs = "".join(
                f'<draw:image xlink:href="Pictures/p{i}.png"/>'
                for i in range(spec.get("images", 0))
            )
        pages.append(f'<draw:page draw:name="page{idx}">{frames}{charts}{tables}{imgs}</draw:page>')
    content_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<office:document-content "
        'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" '
        'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
        'xmlns:xlink="http://www.w3.org/1999/xlink">'
        "<office:body><office:presentation>"
        + "".join(pages)
        + "</office:presentation></office:body></office:document-content>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("content.xml", content_xml)
        for idx, spec in enumerate(slides, start=1):
            if idx != 1 or not image_hrefs:
                for i in range(spec.get("images", 0)):
                    zf.writestr(f"Pictures/p{i}.png", _make_png(16, 16))
        for href in image_hrefs or ():
            if href.startswith("Pictures/"):
                zf.writestr(href, _make_png(16, 16))
    return path


# ===========================================================================
# Pillar 1 — Warm Evidence-Grounded Verify + 3 Cold Critic / Browser Bug Fixes
# ===========================================================================


@pytest.mark.asyncio
async def test_gen33_p1_warm_evidence_verify_fast_exit_nudge_diff_images_and_steer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_p1"))
    monkeypatch.setattr(
        "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
        lambda **_kw: [],
    )

    # 1. Clean turn with >=3 post-last-mutation read checks -> 1-turn fast exit, 0 cold child!
    ws_fast = tmp_path / "ws_fast"
    ws_fast.mkdir()
    (ws_fast / "notes.txt").write_text("init\n", encoding="utf-8")
    step_fast = 0
    seen_fast_prompt = ""

    def _fast_handler(req: ChatRequest) -> list[StreamEvent]:
        nonlocal step_fast, seen_fast_prompt
        step_fast += 1
        if step_fast == 1:
            return _tool_turn(
                "write", {"path": "notes.txt", "content": "updated\n"}, call_id="f-w1"
            )
        if 2 <= step_fast <= 4:
            return _tool_turn("read", {"path": "notes.txt"}, call_id=f"f-r{step_fast}")
        if step_fast == 5:
            return _text_turn("Updated notes.txt cleanly.")
        seen_fast_prompt = req.messages[-1].text or ""
        return _text_turn("Verified clean with zero drift.")

    s_fast = Session(
        model=TEXT_MODEL,
        stream_fn=_ForkableStream(_fast_handler),
        tools=_make_workspace_tools(ws_fast),
        transcript=Transcript(tmp_path / "t_fast"),
        cwd=str(ws_fast),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    assert s_fast.completion_verification_mode == "off"
    assert s_fast.completion_verification_strategy == "deterministic"
    s_fast.set_completion_verification("auto")
    try:
        await s_fast.prompt("Update notes.txt.")
    finally:
        await s_fast.dispose()

    # Gen 35 P2.1: allow_fast_exit=True clean-skips Step 2.35 with 0 extra LLM calls.
    assert step_fast == 5
    assert seen_fast_prompt == ""
    tel_f = s_fast.completion_verification_telemetry
    assert tel_f["warm_evidence_verify_ran"] is True
    assert tel_f["warm_evidence_verify_fast_exit"] is True
    assert tel_f["contract_verifier_ran"] is False
    assert tel_f["warm_verify_nudge_sent"] is False
    assert tel_f["warm_verify_requests"] == 0

    # 2. Unverified final edit (<3 post-last-mutation reads) + structural diff ->
    #    1-shot anti-rubber-stamp nudge fires when model exits with 0 tools!
    ws_nudge = tmp_path / "ws_nudge"
    ws_nudge.mkdir()
    tex_file = ws_nudge / "paper.tex"
    tex_file.write_text(
        "\\section{Setup}\n\\begin{itemize}\n\\item Learning rate: 1e-3\n\\end{itemize}\n",
        encoding="utf-8",
    )
    step_nudge = 0
    wev_prompts: list[str] = []
    installed_budgets: list[Any] = []

    def _nudge_handler(req: ChatRequest) -> list[StreamEvent]:
        nonlocal step_nudge
        step_nudge += 1
        if step_nudge == 1:
            return _tool_turn("read", {"path": "paper.tex"}, call_id="n-r1")
        if step_nudge == 2:
            return _tool_turn("read", {"path": "paper.tex"}, call_id="n-r2")
        if step_nudge == 3:
            # Rename \item label after reading -> resets post_last_mutation_read_checks to 0!
            return _tool_turn(
                "write",
                {
                    "path": "paper.tex",
                    "content": (
                        "\\section{Setup}\n\\begin{itemize}\n"
                        "\\item Peak learning rate: 1e-3\n\\end{itemize}\n"
                    ),
                },
                call_id="n-w1",
            )
        if step_nudge == 4:
            return _text_turn("Updated paper.tex.")
        if step_nudge == 5:
            wev_prompts.append(req.messages[-1].text or "")
            # Rubber-stamp with 0 tools -> must trigger 1-shot nudge!
            return _text_turn("Looks good.")
        if step_nudge == 6:
            wev_prompts.append(req.messages[-1].text or "")
            return _tool_turn("read", {"path": "paper.tex"}, call_id="n-verify")
        return _text_turn("Checked paper.tex and confirmed.")

    s_nudge = Session(
        model=TEXT_MODEL,
        stream_fn=_ForkableStream(_nudge_handler),
        tools=_make_workspace_tools(ws_nudge),
        transcript=Transcript(tmp_path / "sessions" / "t_nudge"),
        cwd=str(ws_nudge),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    s_nudge.set_completion_verification("auto")
    orig_install = s_nudge.install_scoped_request_budget

    def _rec_budget(b: Any) -> Callable[[], None]:
        installed_budgets.append(b)
        return orig_install(b)

    monkeypatch.setattr(s_nudge, "install_scoped_request_budget", _rec_budget)
    try:
        await s_nudge.prompt("Update paper.tex.")
    finally:
        await s_nudge.dispose()

    assert step_nudge == 7
    assert len(wev_prompts) == 2
    assert "renamed item labels" in wev_prompts[0]
    assert "Learning rate" in wev_prompts[0]
    assert "No tool ran during final verification" in wev_prompts[1]
    assert len(installed_budgets) == 1
    assert installed_budgets[0].scope == "warm-evidence-verify"
    assert installed_budgets[0].max_requests == 10
    # Uncapped #5622 session: WEV is the one gate whose budget is ENFORCED anyway
    # (S2, operator-approved 2026-12-28) — it bounds the gate, not the turn's work.
    assert installed_budgets[0].enforced is True
    tel_n = s_nudge.completion_verification_telemetry
    assert tel_n["warm_evidence_verify_ran"] is True
    assert tel_n["warm_evidence_verify_fast_exit"] is False
    assert tel_n["warm_evidence_verify_structural_diff_chars"] > 0
    assert tel_n["warm_verify_nudge_sent"] is True
    assert tel_n["warm_verify_tool_calls"] == 1
    assert tel_n["contract_verifier_ran"] is False

    # 3. Visual deliverable attaches host-rendered contact sheet AND deletes ephemeral tmp dir!
    ws_vis = tmp_path / "ws_vis"
    ws_vis.mkdir()
    created_tmp_dirs: list[Path] = []
    orig_create = cv.create_contract_dir

    def _track_create(*a: Any, **kw: Any) -> tuple[Path, Path, Path]:
        res = orig_create(*a, **kw)
        created_tmp_dirs.append(res[0])
        return res

    monkeypatch.setattr(cv, "create_contract_dir", _track_create)
    step_vis = 0
    saw_attached_image = False

    def _vis_handler(req: ChatRequest) -> list[StreamEvent]:
        nonlocal step_vis, saw_attached_image
        step_vis += 1
        if step_vis <= 2:
            return _tool_turn("bash", {"command": "echo hi"}, call_id=f"v-b{step_vis}")
        if step_vis == 3:
            return _tool_turn("write", {"path": "chart.png", "content": ""}, call_id="v-w")
        if step_vis == 4:
            return _text_turn("Created chart.png.")
        last_msg = req.messages[-1]
        if any(isinstance(b, ImageContent) for b in last_msg.content):
            saw_attached_image = True
        if step_vis == 5:
            return _tool_turn("read", {"path": "chart.png"}, call_id="v-check")
        return _text_turn("Inspected chart.png.")

    s_vis = Session(
        model=VISION_MODEL,
        stream_fn=_ForkableStream(_vis_handler),
        tools=_make_workspace_tools(ws_vis),
        transcript=Transcript(tmp_path / "t_vis"),
        cwd=str(ws_vis),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    s_vis.set_completion_verification("auto")
    try:
        await s_vis.prompt("Create chart.png.")
    finally:
        await s_vis.dispose()

    assert saw_attached_image is True
    assert created_tmp_dirs and all(not d.exists() for d in created_tmp_dirs)
    assert s_vis.completion_verification_telemetry["warm_evidence_verify_images_attached"] >= 1
    assert s_vis.completion_verification_telemetry["visual_gate_triggered_count"] == 0

    # 4. Pure-GUI turn attaches fallback_screen_image & disables fast-exit!
    ws_gui = tmp_path / "ws_gui"
    ws_gui.mkdir()
    step_gui = 0
    gui_saw_screen = False

    def _gui_handler(req: ChatRequest) -> list[StreamEvent]:
        nonlocal step_gui, gui_saw_screen
        step_gui += 1
        if step_gui <= 3:
            return _tool_turn("mcp__desktop_actions", {"actions": []}, call_id=f"g-{step_gui}")
        if step_gui == 4:
            return _text_turn("Done clicking.")
        if any(isinstance(b, ImageContent) for b in req.messages[-1].content):
            gui_saw_screen = True
        if step_gui == 5:
            return _tool_turn("mcp__desktop_actions", {"actions": []}, call_id="g-check")
        return _text_turn("Confirmed on live screen.")

    s_gui = Session(
        model=VISION_MODEL,
        stream_fn=_ForkableStream(_gui_handler),
        tools=_make_workspace_tools(ws_gui, include_gui=True),
        transcript=Transcript(tmp_path / "t_gui"),
        cwd=str(ws_gui),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    s_gui.set_completion_verification("auto")
    try:
        await s_gui.prompt("Complete UI task.")
    finally:
        await s_gui.dispose()

    assert gui_saw_screen is True
    assert s_gui.completion_verification_telemetry["warm_evidence_verify_images_attached"] == 1
    assert s_gui.completion_verification_telemetry["warm_evidence_verify_fast_exit"] is False

    # 5. Operator steer cancels Step 2.35 cleanly before injecting!
    s_steer = Session(
        model=TEXT_MODEL,
        stream_fn=_ForkableStream(lambda _r: _text_turn("Done.")),
        tools=_make_workspace_tools(ws_fast),
        transcript=Transcript(tmp_path / "t_steer"),
        cwd=str(ws_fast),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    s_steer.set_completion_verification("auto")
    try:
        ledger = s_steer._ensure_turn_artifact_ledger()
        ledger.record_tool_execution(
            "write", {"path": "notes.txt"}, "ok", details={"path": "notes.txt"}
        )
        s_steer._turn_executed_tool_calls = 4
        s_steer._context.messages.extend([Message.user("Update"), Message.assistant("Done.")])
        monkeypatch.setattr(s_steer, "_has_queued_operator_steer", lambda: True)
        assert await s_steer._warm_evidence_verify_continuation() == []
        assert s_steer.completion_verification_telemetry["warm_evidence_verify_ran"] is False
    finally:
        await s_steer.dispose()


def test_gen33_p1_cold_verifier_three_latent_bug_fixes(tmp_path: Path) -> None:
    # Bug (a): Screenshot-grounded FAIL with initial_images_count=1 and empty
    # captured_outputs (pure-GUI, mutated_paths=()) is NOT downgraded to PASS!
    gui_payload = cv._UnifiedVerdictPayload.model_validate(
        {
            "verdict": "FAIL",
            "summary": "Attached screen shows only level 1/12 completed.",
            "passing_checks": [],
            "defects": [
                {
                    "kind": "contract",
                    "check_name": "all_levels_completed",
                    "expected": "12/12 levels completed",
                    "actual": "1/12 levels completed",
                    "observed_evidence": (
                        "Attached screen capture displays level selector at 1/12 "
                        "with levels 2-12 locked."
                    ),
                    "target_path": "screen",
                    "severity": "hard_violation",
                }
            ],
        }
    )
    val_gui = cv.validate_unified_submission(
        gui_payload,
        inspection_calls=0,
        images_inspected=0,
        initial_images_count=1,
        captured_outputs=(),
        script_fail_lines=(),
        mutated_paths=(),
    )
    assert val_gui.verdict == "FAIL"
    assert len(val_gui.contract_defects) == 1

    # Text-only (total_visual_coverage=0) STILL downgrades ungrounded defects!
    val_text_only = cv.validate_unified_submission(
        gui_payload,
        inspection_calls=1,
        images_inspected=0,
        initial_images_count=0,
        captured_outputs=("unrelated text",),
        script_fail_lines=(),
        mutated_paths=("out.txt",),
    )
    assert val_text_only.verdict == "PASS"
    assert val_text_only.outcome == "pass_unproved_fail_downgraded"

    # Bug (b): 2/2 crashed evals (successful_inspection_calls=0) NEVER stamp "pass"!
    pass_payload = cv._UnifiedVerdictPayload.model_validate(
        {
            "verdict": "PASS",
            "summary": "Looks fine.",
            "passing_checks": ["checked"],
            "defects": [],
        }
    )
    val_retry = cv.validate_unified_submission(
        pass_payload,
        inspection_calls=1,
        successful_inspection_calls=0,
        images_inspected=0,
        captured_outputs=("Traceback: NameError",),
        script_fail_lines=(),
        any_inspection_error=True,
        allow_retry=True,
    )
    assert val_retry.outcome == "needs_empirical_check"
    assert val_retry.needs_retry_prompt is not None and "crashed" in val_retry.needs_retry_prompt

    val_final = cv.validate_unified_submission(
        pass_payload,
        inspection_calls=0,
        successful_inspection_calls=0,
        images_inspected=0,
        captured_outputs=("Traceback: ImportError",),
        script_fail_lines=(),
        any_inspection_error=True,
        allow_retry=False,
    )
    assert val_final.verdict == "PASS"
    assert val_final.outcome == "fail_open_crashed_inspection"

    holder = cv._new_cold_verdict_holder()
    holder["submitted"] = True
    holder["verdict"] = "PASS"
    holder["outcome"] = "fail_open_crashed_inspection"
    assembled = cv._assemble_cold_unified_outcome(
        holder=holder,
        meta={"requests": 2, "cost_usd": 0.01, "ended_by": "stop"},
        contract_dir=tmp_path,
        h1_dir=tmp_path,
        h2_dir=tmp_path,
        needs_visual_audit=False,
        initial_images_count=0,
        secrets=(),
    )
    assert assembled.h1.outcome == "fail_open_crashed_inspection"

    # Bug (c): same_origin_get > 3,000 chars spills full secret-scrubbed body to RO_SCRATCH_DIR!
    assert vb.MAX_SAME_ORIGIN_GET_BODY_CHARS == 3_000
    assert vb.MAX_SAME_ORIGIN_GET_CAPTURE_CHARS == 131_072
    assert "const MAX_BODY = 131072;" in vb._READ_ONLY_SAME_ORIGIN_GET_JS_TEMPLATE

    secret = "sk-super-secret-calendar-token-9999"
    big_events = [
        {"id": i, "title": f"Event {i}", "note": f"token={secret}" if i == 120 else "ok"}
        for i in range(250)
    ]
    raw_json = json.dumps({"events": big_events})
    assert len(raw_json) > 12_000

    spill_dir = tmp_path / "ro_scratch"
    spill_dir.mkdir()
    formatted, payload = vb._format_same_origin_get_result(
        "http://127.0.0.1:8080/api/events",
        {"status": 200, "contentType": "application/json", "body": raw_json, "truncated": False},
        secrets=(secret,),
        spill_dir=spill_dir,
    )
    assert payload["truncated"] is True
    assert len(payload["body"]) <= vb.MAX_SAME_ORIGIN_GET_BODY_CHARS
    assert secret not in formatted
    assert "RO_SCRATCH_DIR / 'same_origin_get_" in formatted
    spill_path = Path(payload["spill_path"])
    assert spill_path.is_file() and spill_path.suffix == ".json"
    spilled_text = spill_path.read_text(encoding="utf-8")
    assert secret not in spilled_text
    parsed_spill = json.loads(spilled_text)
    assert len(parsed_spill["events"]) == 250

    # spill_dir=None stays 100% byte-compatible with no spill file created.
    fmt_none, pay_none = vb._format_same_origin_get_result(
        "http://127.0.0.1:8080/api/events",
        {"status": 200, "contentType": "application/json", "body": raw_json, "truncated": False},
        secrets=(secret,),
        spill_dir=None,
    )
    assert "spill_path" not in pay_none
    assert "RO_SCRATCH_DIR" not in fmt_none


def test_gen33_p1_ledger_post_last_mutation_read_checks(tmp_path: Path) -> None:
    ledger = al.ExecutionArtifactLedger(cwd=tmp_path)
    ledger.record_tool_execution("write", {"path": "a.txt"}, "ok", details={"path": "a.txt"})
    assert ledger.post_last_mutation_read_checks == 0
    for _ in range(3):
        ledger.record_tool_execution("read", {"path": "a.txt"}, "data")
    assert ledger.post_mutation_read_checks == 3
    assert ledger.post_last_mutation_read_checks == 3

    # A new mutation resets post_last_mutation_read_checks to 0 while cumulative stays 3!
    ledger.record_tool_execution("write", {"path": "a.txt"}, "ok", details={"path": "a.txt"})
    assert ledger.post_mutation_read_checks == 3
    assert ledger.post_last_mutation_read_checks == 0

    ledger.record_tool_execution("read", {"path": "a.txt"}, "data")
    assert ledger.post_last_mutation_read_checks == 1


# ===========================================================================
# Pillar 2 — Expanded Structural Diff, Markup Backups & Blocking Integrity
# ===========================================================================


def test_gen33_p2_xlsx_structural_diff_and_chart_integrity(tmp_path: Path) -> None:
    pre_chart = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        "<c:chart><c:plotArea><c:barChart><c:ser>"
        "<c:tx><c:v>Revenue</c:v></c:tx>"
        '<c:dPt><c:idx val="0"/></c:dPt><c:dPt><c:idx val="1"/></c:dPt>'
        "<c:val><c:numRef><c:f>Data!$B$2:$B$3</c:f>"
        '<c:numCache><c:ptCount val="2"/><c:pt idx="0"><c:v>10</c:v></c:pt>'
        '<c:pt idx="1"><c:v>20</c:v></c:pt></c:numCache></c:numRef></c:val>'
        "</c:ser></c:barChart></c:plotArea></c:chart></c:chartSpace>"
    )
    post_chart_bad = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        "<c:chart><c:plotArea><c:barChart><c:ser>"
        '<c:dPt><c:idx val="5"/></c:dPt>'
        "<c:val><c:numRef><c:f>MissingSheet!$B$2:$B$3</c:f>"
        '<c:numCache><c:ptCount val="2"/><c:pt idx="0"><c:v>10</c:v></c:pt>'
        '<c:pt idx="1"><c:v>20</c:v></c:pt></c:numCache></c:numRef></c:val>'
        "</c:ser></c:barChart></c:plotArea></c:chart></c:chartSpace>"
    )
    pre_cells: list[tuple[str, str | int]] = [
        ("A1", "Metric"),
        ("B1", "Q1"),
        ("A23", "Alpha"),
        ("A24", "Beta"),
        ("A25", "Gamma"),
        ("B23", 10),
        ("B24", 20),
        ("B25", 30),
    ]
    post_cells: list[tuple[str, str | int]] = [
        ("A1", "Metric"),
        ("B1", "Q1"),
        ("K2", "Alpha"),
        ("K3", "Beta"),
        ("K4", "Gamma"),
        ("L2", 10),
        ("O2", 99),
    ]
    pre_xlsx = _build_xlsx(
        tmp_path / "pre.xlsx",
        sheets={"Data": pre_cells},
        charts={"xl/charts/chart1.xml": pre_chart},
    )
    post_xlsx = _build_xlsx(
        tmp_path / "model.xlsx",
        sheets={"Data": post_cells},
        charts={"xl/charts/chart1.xml": post_chart_bad},
    )

    diff = ai.build_structural_preservation_diff(
        {str(post_xlsx): pre_xlsx}, [post_xlsx], cwd=tmp_path
    )
    assert "added cols outside baseline bounds" in diff
    assert "relocated block: 3 labels moved" in diff
    assert "series titles <c:tx> 1->0" in diff
    assert "<c:dPt> 2->1" in diff
    assert "broken ref" in diff

    findings = ai.check_artifact_integrity(post_xlsx, backup_path=pre_xlsx)
    codes = {f.code for f in findings if f.blocking}
    assert "XLSX_CHART_BROKEN_SERIES_REF" in codes
    assert "XLSX_CHART_BROKEN_XML" in codes

    # Baseline subtraction: pre-existing broken chart produces 0% FP!
    same_findings = ai.check_artifact_integrity(post_xlsx, backup_path=post_xlsx)
    assert not any(
        f.code in ("XLSX_CHART_BROKEN_SERIES_REF", "XLSX_CHART_BROKEN_XML") for f in same_findings
    )


def test_gen33_p2_pptx_odp_unembedded_media_tables_and_sibling_backup(tmp_path: Path) -> None:
    # 1. PPTX table drop + external local media link -> diff + blocking PPTX_UNEMBEDDED_MEDIA.
    pre_pptx = _build_pptx(tmp_path / "pre.pptx", slides=[{"shapes": 2, "tables": 1}])
    post_pptx = _build_pptx(
        tmp_path / "deck.pptx",
        slides=[{"shapes": 2, "tables": 0}],
        external_media_targets=[
            ("file:///tmp/chart.png", "External"),
            ("https://example.com/ok.png", "External"),
        ],
    )
    diff_pptx = ai.build_structural_preservation_diff(
        {str(post_pptx): pre_pptx}, [post_pptx], cwd=tmp_path
    )
    assert "tables 1->0" in diff_pptx
    assert "added unembedded media links: 1" in diff_pptx

    pptx_findings = ai.check_artifact_integrity(post_pptx, backup_path=pre_pptx)
    assert any(f.code == "PPTX_UNEMBEDDED_MEDIA" and f.blocking for f in pptx_findings)
    # https:// alone NEVER flags!
    https_only = _build_pptx(
        tmp_path / "https_only.pptx",
        slides=[{"shapes": 1}],
        external_media_targets=[("https://example.com/ok.png", "External")],
    )
    assert not any(
        f.code == "PPTX_UNEMBEDDED_MEDIA" for f in ai.check_artifact_integrity(https_only)
    )
    # Baseline subtraction suppresses pre-existing template external links.
    assert not any(
        f.code == "PPTX_UNEMBEDDED_MEDIA"
        for f in ai.check_artifact_integrity(post_pptx, backup_path=post_pptx)
    )

    # 2. ODP slide/shape/table diff + ODP_UNEMBEDDED_MEDIA + sibling-created backup resolution!
    odp_dir = tmp_path / "odp_case"
    odp_dir.mkdir()
    orig_odp = _build_odp(
        odp_dir / "slides.odp",
        slides=[{"shapes": 4, "images": 1, "tables": 1}, {"shapes": 2}],
    )
    bak_odp = _build_odp(
        tmp_path / "bak_slides.odp",
        slides=[{"shapes": 4, "images": 1, "tables": 1}, {"shapes": 2}],
    )
    sib_odp = _build_odp(
        odp_dir / "slides_updated.odp",
        slides=[{"shapes": 1, "tables": 0}],
        image_hrefs=["file:///home/user/chart.png", "https://example.com/ok.png"],
    )
    # orig_odp untouched, sib_odp created as sibling -> unambiguous match!
    diff_odp = ai.build_structural_preservation_diff(
        {str(orig_odp): bak_odp}, [sib_odp], cwd=odp_dir
    )
    assert "(vs sibling baseline slides.odp)" in diff_odp
    assert "slides 2->1" in diff_odp
    assert "tables 1->0" in diff_odp

    odp_findings = ai.check_artifact_integrity(sib_odp, backup_path=bak_odp)
    assert any(f.code == "ODP_UNEMBEDDED_MEDIA" and f.blocking for f in odp_findings)
    assert not any(
        f.code == "ODP_UNEMBEDDED_MEDIA"
        for f in ai.check_artifact_integrity(sib_odp, backup_path=sib_odp)
    )

    # Ambiguous sibling directory (2 unrelated backups) fails closed!
    ambig_dir = tmp_path / "ambig"
    ambig_dir.mkdir()
    b1 = _build_odp(ambig_dir / "alpha.odp", slides=[{"shapes": 3}])
    b2 = _build_odp(ambig_dir / "beta.odp", slides=[{"shapes": 3}])
    new_sib = _build_odp(ambig_dir / "gamma.odp", slides=[{"shapes": 1}])
    assert (
        ai.build_structural_preservation_diff(
            {str(b1): bak_odp, str(b2): bak_odp}, [new_sib], cwd=ambig_dir
        )
        == ""
    )


def test_gen33_p2_markup_backups_isolated_from_office_cap_and_renamed_labels(
    tmp_path: Path,
) -> None:
    assert al.PRE_MUTATION_BACKUP_EXTENSIONS == frozenset(
        {".pptx", ".xlsx", ".xlsm", ".docx", ".odp", ".ods", ".odt"}
    )
    assert al.PRE_MUTATION_BACKUP_MAX_COUNT == 4

    ws = tmp_path / "ws_mk"
    ws.mkdir()
    pad = tmp_path / "pad"
    pad.mkdir()

    # Create 4 Office files + 1 .tex + 1 .md -> markup backups NEVER evict Office backups!
    for i in range(4):
        _build_pptx(ws / f"deck_{i}.pptx", slides=[{"shapes": 1}])
    tex = ws / "notes.tex"
    tex.write_text(
        "\\section{Config}\n\\begin{itemize}\n"
        "\\item \\textbf{Learning rate}: 1e-3\n"
        "\\item Batch size: 32\n"
        "\\end{itemize}\n",
        encoding="utf-8",
    )
    md = ws / "guide.md"
    md.write_text("# Spec\n- **Target port**: 8080\n- Retry count: 3\n", encoding="utf-8")

    office_out: dict[str, Path] = {}
    markup_out: dict[str, Path] = {}
    al.capture_workspace_baseline(
        ws,
        backup_dir=pad / al.PRE_MUTATION_BACKUP_DIRNAME,
        backups_out=office_out,
        markup_backups_out=markup_out,
    )
    assert len(office_out) == 4
    assert len(markup_out) == 2

    # Mutate .tex & .md labels -> structural diff reports renamed item labels!
    tex.write_text(
        "\\section{Config}\n\\begin{itemize}\n"
        "\\item \\textbf{Peak learning rate}: 1e-3\n"
        "\\item Batch size: 32\n"
        "\\end{itemize}\n",
        encoding="utf-8",
    )
    md.write_text("# Spec\n- **Target server port**: 8080\n- Retry count: 3\n", encoding="utf-8")
    diff = ai.build_structural_preservation_diff(markup_out, [tex, md], cwd=ws)
    assert "renamed item labels: 'Learning rate'->'Peak learning rate'" in diff
    assert "renamed item labels: 'Target port'->'Target server port'" in diff


# ===========================================================================
# Pillar 3 — Cost Dominance (Eval Diet, 25:1 Proxy Ratio, Flush Suppression,
#            High-Image Compaction Tier & Multi-Image Read/Eval Trigger)
# ===========================================================================


@pytest.mark.asyncio
async def test_gen33_p3_eval_diet_custom_proxy_ratio_and_flush_suppression(
    tmp_path: Path,
) -> None:
    # 1. Concise eval description preserves all substring pins & shrinks <= 505 chars.
    eval_tool = build_eval_tool()
    desc = eval_tool.description
    assert len(desc) <= 505
    assert "variables, imports, and helpers persist across calls" in desc
    assert "Use for Python computation" in desc
    assert ">=3 without max_edge" in desc
    assert "top-level await" in desc
    assert "show_image" in desc
    assert "Prefer over bash" not in desc

    # 2. Custom Anthropic proxy base_url -> exact 0.04 (25:1); first-party stays 0.08 (12.5:1)!
    assert _is_custom_anthropic_proxy_base_url("http://127.0.0.1:18080") is True
    assert _is_custom_anthropic_proxy_base_url("https://proxy.internal/v1") is True
    assert _is_custom_anthropic_proxy_base_url("https://api.anthropic.com") is False
    assert _is_custom_anthropic_proxy_base_url(None) is False

    async def _measure_ratio(base_url: str | None, tag: str) -> float | None:
        m = ModelSpec(
            provider="anthropic",
            model_id="claude-sonnet-5-5",
            context_window=1_000_000,
            base_url=base_url,
            supports_images=True,
            supports_prompt_cache=True,
        )
        sess = Session(
            model=m,
            stream_fn=_ForkableStream(lambda _r: _text_turn("ok")),
            tools=[],
            transcript=Transcript(tmp_path / f"t_ratio_{tag}"),
            cwd=str(tmp_path),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        try:
            sess._last_usage = Usage(
                input_tokens=10_000,
                cache_read_tokens=50_000,
                output_tokens=200,
                context_tokens=60_200,
                provider="anthropic",
                model_id="claude-sonnet-5-5",
            )
            sync_r = sess._wire_route_cache_ratio()
            async_r = await sess._stale_flush_cache_ratio()
            assert sync_r == pytest.approx(async_r)
            return async_r
        finally:
            await sess.dispose()

    assert await _measure_ratio("http://127.0.0.1:18080", "proxy") == pytest.approx(0.04)
    assert await _measure_ratio(None, "direct") == pytest.approx(0.08)
    assert await _measure_ratio("https://api.anthropic.com", "direct_url") == pytest.approx(0.08)

    # 3. _should_suppress_economic_stale_flush blocks verify/late-run, keeps uncapped & hard caps!
    sess_sup = Session(
        model=VISION_MODEL,
        stream_fn=_ForkableStream(lambda _r: _text_turn("ok")),
        tools=[],
        transcript=Transcript(tmp_path / "t_sup"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        # Uncapped #5622 session during normal work -> False!
        assert sess_sup._should_suppress_economic_stale_flush() is False

        # Active warm-evidence-verify phase -> True!
        sess_sup._turn_in_warm_evidence_verify = True
        assert sess_sup._should_suppress_economic_stale_flush() is True
        sess_sup._turn_in_warm_evidence_verify = False

        # Late capped wall (<240s) -> True; ample wall (>=240s) -> False!
        sess_sup.set_completion_verification_context(remaining_wall_s_provider=lambda: 180.0)
        assert sess_sup._should_suppress_economic_stale_flush() is True
        sess_sup.set_completion_verification_context(remaining_wall_s_provider=lambda: 300.0)
        assert sess_sup._should_suppress_economic_stale_flush() is False

        # Late capped USD (<$0.60) -> True; ample USD (>=$0.60) -> False!
        sess_sup.set_completion_verification_context(
            remaining_wall_s_provider=lambda: 1000.0,
            remaining_usd_provider=lambda: 0.45,
        )
        assert sess_sup._should_suppress_economic_stale_flush() is True
        sess_sup.set_completion_verification_context(
            remaining_wall_s_provider=lambda: 1000.0,
            remaining_usd_provider=lambda: 1.50,
        )
        assert sess_sup._should_suppress_economic_stale_flush() is False
    finally:
        await sess_sup.dispose()


def test_gen33_p3_high_image_compaction_tier_and_multi_image_eval_trigger() -> None:
    assert pruning.STALE_FLUSH_HIGH_IMAGE_MIN_CONV_TOKENS == 60_000
    assert pruning.STALE_FLUSH_HIGH_IMAGE_MIN_STALE_IMAGES == 24
    assert pruning.STALE_FLUSH_HIGH_IMAGE_MIN_FREED_TOKENS == 35_000
    assert pruning.STALE_TOOL_READ_IMAGES_TRIGGER == 12
    assert pruning.STALE_TOOL_READ_IMAGES_KEEP == 4

    # 1. Multi-image eval cells (10 msgs x 3 imgs = 30 imgs > 12) trigger reclamation!
    shot_b64 = base64.b64encode(_make_jpeg(1400, 900)).decode("ascii")
    multi_msgs: list[Message] = [Message.user("Inspect pages")]
    # Add one annotated frame so _reclaimable_frame_positions enters provenance mode.
    multi_msgs.append(
        Message.tool_result(
            ToolResult(
                tool_call_id="cap-0",
                tool_name="desktop",
                content=[
                    ImageContent(
                        data=shot_b64,
                        mime_type="image/jpeg",
                        captured_frame=CapturedFrame(
                            producer_scope="mcp:desktop",
                            stream_id="screen",
                            revision_id="r0",
                        ),
                    )
                ],
            )
        )
    )
    for i in range(10):
        multi_msgs.append(
            Message.tool_result(
                ToolResult(
                    tool_call_id=f"ev-{i}",
                    tool_name="eval",
                    content=[
                        TextContent(text=f"batch {i}"),
                        ImageContent(data=shot_b64, mime_type="image/jpeg"),
                        ImageContent(data=shot_b64, mime_type="image/jpeg"),
                        ImageContent(data=shot_b64, mime_type="image/jpeg"),
                    ],
                )
            )
        )
    excess = pruning._excess_tool_read_image_positions(multi_msgs)
    # 10 messages - 4 kept = 6 messages * 3 images = 18 reclaimable image blocks!
    assert len(excess) == 18

    # 2. Sonnet 058-shaped (41 read imgs + ~8k piggyback logs @ 94.3k conv ctx, ratio=0.04).
    big_b64 = base64.b64encode(_make_jpeg(1500, 800)).decode("ascii")  # ~1,600 tok on Claude
    sonnet_msgs: list[Message] = [Message.user("Inspect 41 document images")]
    # Include older verbose bash logs (~8k piggyback tokens) mirroring real Sonnet 058 history
    # (59.2k freed imgs + ~8k piggyback = ~67.2k freed -> ~27.1k surviving -> be ~10.1 <= 12.0).
    for b_i in range(8):
        sonnet_msgs.append(Message.assistant(f"inspect step {b_i}"))
        sonnet_msgs.append(
            Message.tool_result(
                ToolResult(
                    tool_call_id=f"log-{b_i}",
                    tool_name="bash",
                    content=[TextContent(text=f"LOG_{b_i}: " + ("entry=ok " * 600))],
                )
            )
        )
    for i in range(41):
        sonnet_msgs.append(Message.assistant(f"read page {i}"))
        sonnet_msgs.append(
            Message.tool_result(
                ToolResult(
                    tool_call_id=f"rd-{i}",
                    tool_name="read",
                    content=[
                        TextContent(text=f"page {i}"),
                        ImageContent(data=big_b64, mime_type="image/jpeg"),
                    ],
                )
            )
        )
    # Add one annotated capture so excess-read reclamation keeps 4 and reclaims 37!
    sonnet_msgs.insert(
        1,
        Message.tool_result(
            ToolResult(
                tool_call_id="cap-s",
                tool_name="desktop",
                content=[
                    ImageContent(
                        data=big_b64,
                        mime_type="image/jpeg",
                        captured_frame=CapturedFrame(
                            producer_scope="mcp:desktop",
                            stream_id="screen",
                            revision_id="rs0",
                        ),
                    )
                ],
            )
        ),
    )
    reason_058, diag_058 = pruning._stale_flush_diagnosis(
        sonnet_msgs,
        max_frames=110,
        max_request_images=125,
        context_window=1_000_000,
        cache_read_to_write_ratio=0.04,
        model=VISION_MODEL,
        measured_conversation_tokens=94_300,
    )
    assert reason_058 == "stale_frames_economic"
    assert diag_058["stale_frames"] == 37

    # 3. Sol 106-shaped (37 eval show_image imgs @ 96.7k conv ctx, ratio=0.10) -> FIRES!
    sol_model = ModelSpec(
        provider="openai",
        model_id="gpt-5.4",
        context_window=1_050_000,
        supports_images=True,
        supports_prompt_cache=True,
    )
    sol_b64 = base64.b64encode(_make_jpeg(1600, 1200)).decode("ascii")  # 1,600 OpenAI patch tok
    sol_msgs: list[Message] = [Message.user("Inspect 37 plots")]
    for i in range(37):
        sol_msgs.append(
            Message.tool_result(
                ToolResult(
                    tool_call_id=f"si-{i}",
                    tool_name="eval",
                    content=[
                        TextContent(text=f"plot {i}"),
                        ImageContent(
                            data=sol_b64,
                            mime_type="image/jpeg",
                            captured_frame=CapturedFrame(
                                producer_scope="builtin:eval",
                                stream_id="show_image",
                                revision_id=f"rev-{i}",
                            ),
                        ),
                    ],
                )
            )
        )
    reason_106, diag_106 = pruning._stale_flush_diagnosis(
        sol_msgs,
        max_frames=110,
        max_request_images=125,
        context_window=1_050_000,
        cache_read_to_write_ratio=0.10,
        model=sol_model,
        measured_conversation_tokens=96_700,
    )
    assert reason_106 == "stale_frames_economic"
    assert diag_106["stale_frames"] >= 33

    # 4. Unprofitable late marginal (55k surviving / 50k freed @ 0.04) stays BLOCKED!
    reason_block, _ = pruning._stale_flush_diagnosis(
        sonnet_msgs,
        max_frames=110,
        max_request_images=125,
        context_window=1_000_000,
        cache_read_to_write_ratio=0.04,
        model=VISION_MODEL,
        measured_conversation_tokens=diag_058["freed_image_tokens"] + 55_000,
    )
    assert reason_block is None


# ===========================================================================
# Pillar 4 — Early-Surrender Guard & Static Guards
# ===========================================================================


@pytest.mark.asyncio
async def test_gen33_p4_early_surrender_guard_and_step245_fallback(tmp_path: Path) -> None:
    assert cg.EARLY_SURRENDER_MIN_WALL_S == 600.0
    assert cg.EARLY_SURRENDER_MIN_USD == 2.0

    # True positives on capped no_ask runs with ample budget.
    hits_a = cg.detect_early_surrender_admissions(
        "I haven't beaten Level 2 yet, so I'm stopping here for now.",
        no_ask=True,
        remaining_wall_s=2484.0,
        remaining_usd=5.0,
    )
    assert hits_a

    hits_b = cg.detect_early_surrender_admissions(
        "Progress summary: I only completed 1/12 levels.",
        no_ask=True,
        remaining_wall_s=1200.0,
        remaining_usd=4.0,
    )
    assert hits_b

    # Strict #5622 & negative exemptions -> MUST return []!
    sample = "I haven't beaten Level 2 yet, so I'm stopping here."
    assert cg.detect_early_surrender_admissions(sample, no_ask=False, remaining_wall_s=2400.0) == []
    assert cg.detect_early_surrender_admissions(sample, no_ask=True, remaining_wall_s=None) == []
    assert cg.detect_early_surrender_admissions(sample, no_ask=True, remaining_wall_s=599.0) == []
    assert (
        cg.detect_early_surrender_admissions(
            sample, no_ask=True, remaining_wall_s=2400.0, remaining_usd=1.99
        )
        == []
    )
    for exempt in (
        "Stopping here because the server returned HTTP 403 Forbidden.",
        "I only completed 1/12 items as requested.",
        "Permission denied on target directory; pausing here.",
        "I haven't finished the remaining steps because we are out of time.",
        "Initially I didn't finish the final step, now completed cleanly.",
    ):
        assert (
            cg.detect_early_surrender_admissions(
                exempt, no_ask=True, remaining_wall_s=2400.0, remaining_usd=5.0
            )
            == []
        ), f"False positive on: {exempt}"

    # Step 2.45 fallback on <3 tool calls catches early surrender when capped & no_ask!
    ws = tmp_path / "ws_surr"
    ws.mkdir()
    step = 0

    def _surr_handler(_req: ChatRequest) -> list[StreamEvent]:
        nonlocal step
        step += 1
        if step == 1:
            return _tool_turn("write", {"path": "log.txt", "content": "1/12\n"}, call_id="s-w1")
        if step == 2:
            return _text_turn("I only completed 1/12 stages so I am stopping here.")
        return _text_turn("Completed all 12/12 stages.")

    sess = Session(
        model=TEXT_MODEL,
        stream_fn=_ForkableStream(_surr_handler),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_surr"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess.set_completion_verification("auto")
    sess.set_completion_verification_context(
        remaining_wall_s_provider=lambda: 1800.0,
        remaining_usd_provider=lambda: 5.0,
    )
    try:
        await sess.prompt("Complete all 12 stages.")
    finally:
        await sess.dispose()

    assert step == 3
    tel = sess.completion_verification_telemetry
    assert tel["early_surrender_triggered"] is True
    assert tel["skipped_verification_triggered"] is True


# ===========================================================================
# Wave 1 Remediation Regressions (M1-M4, m1-m4, B1 symlink safety, telemetry)
# ===========================================================================


def test_gen33_w1_m1_pptx_opc_root_relative_embedded_media(tmp_path: Path) -> None:
    """M1: Valid ECMA-376 OPC root-relative Target='/ppt/media/image1.png' must not FP."""
    valid_root_rel = tmp_path / "opc_root_rel.pptx"
    with zipfile.ZipFile(valid_root_rel, "w") as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" '
            'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/></Types>',
        )
        zf.writestr(
            "ppt/presentation.xml",
            "<p:presentation "
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"/>',
        )
        zf.writestr(
            "ppt/slides/slide1.xml",
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"/>',
        )
        zf.writestr(
            "ppt/slides/_rels/slide1.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            'Target="/ppt/media/image1.png"/></Relationships>',
        )
        zf.writestr("ppt/media/image1.png", _make_png(16, 16))

    assert ai.check_unembedded_archive_media(valid_root_rel) == []

    # Missing absolute path, file://, Windows drive, escaping ../, and TargetMode="External"
    # MUST still be caught as blocking PPTX_UNEMBEDDED_MEDIA.
    bad_pptx = tmp_path / "bad_media.pptx"
    with zipfile.ZipFile(bad_pptx, "w") as zf:
        zf.writestr(
            "ppt/slides/slide1.xml",
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"/>',
        )
        zf.writestr(
            "ppt/slides/_rels/slide1.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            'Target="/tmp/unembedded.png"/>'
            '<Relationship Id="rId2" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            'Target="file:///tmp/photo.png"/>'
            '<Relationship Id="rId3" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            'Target="C:\\Users\\a\\pic.png"/>'
            '<Relationship Id="rId4" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            'Target="../../escape.png"/>'
            '<Relationship Id="rId5" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            'Target="/ppt/media/image1.png" TargetMode="External"/>'
            "</Relationships>",
        )
        zf.writestr("ppt/media/image1.png", _make_png(16, 16))

    findings = ai.check_unembedded_archive_media(bad_pptx)
    assert len(findings) == 1
    assert findings[0].code == "PPTX_UNEMBEDDED_MEDIA"
    assert findings[0].blocking is True
    assert findings[0].affected_count == 5


def test_gen33_w1_m2_xlsx_chart_prefers_formula_over_stale_numcache(tmp_path: Path) -> None:
    """M2: Authoritative <c:f> overrides stale <c:numCache><c:ptCount> (fixes both FP & FN)."""

    def _pie_chart(f_range: str, cache_pt_count: int, dpt_indices: list[int]) -> str:
        dpts = "".join(f'<c:dPt><c:idx val="{i}"/></c:dPt>' for i in dpt_indices)
        pts = "".join(
            f'<c:pt idx="{i}"><c:v>{(i + 1) * 10}</c:v></c:pt>' for i in range(cache_pt_count)
        )
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
            "<c:chart><c:plotArea><c:pieChart><c:ser>"
            "<c:tx><c:v>Revenue</c:v></c:tx>"
            f"{dpts}"
            f"<c:val><c:numRef><c:f>{f_range}</c:f>"
            f'<c:numCache><c:ptCount val="{cache_pt_count}"/>{pts}</c:numCache>'
            "</c:numRef></c:val>"
            "</c:ser></c:pieChart></c:plotArea></c:chart></c:chartSpace>"
        )

    base_cells: list[tuple[str, str | int]] = [("A1", "Cat"), ("B1", "Val"), ("B2", 10)]
    pre = _build_xlsx(
        tmp_path / "pre_pie.xlsx",
        sheets={"Data": base_cells},
        charts={"xl/charts/chart1.xml": _pie_chart("Data!$B$2:$B$5", 4, [0, 1, 2, 3])},
    )
    # Valid expansion B2:B6 (5 pts) + 5 dPts with stale numCache ptCount=4 -> ZERO findings!
    post_expand = _build_xlsx(
        tmp_path / "post_expand.xlsx",
        sheets={"Data": base_cells},
        charts={"xl/charts/chart1.xml": _pie_chart("Data!$B$2:$B$6", 4, [0, 1, 2, 3, 4])},
    )
    assert ai.inspect_xlsx_chart_integrity(post_expand, backup_path=pre) == []

    # Broken shrink B2:B4 (3 pts) + dangling dPt idx=4 with stale numCache ptCount=5 -> CAUGHT!
    post_shrink = _build_xlsx(
        tmp_path / "post_shrink.xlsx",
        sheets={"Data": base_cells},
        charts={"xl/charts/chart1.xml": _pie_chart("Data!$B$2:$B$4", 5, [0, 1, 2, 3, 4])},
    )
    shrink_findings = ai.inspect_xlsx_chart_integrity(post_shrink)
    assert any(f.code == "XLSX_CHART_BROKEN_XML" and f.blocking for f in shrink_findings)

    # Fallback when formula has no parseable 1-D range (e.g. literal / empty <c:f>):
    import xml.etree.ElementTree as ET

    lit_elem = ET.fromstring(
        '<c:val xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        '<c:numLit><c:ptCount val="3"/>'
        '<c:pt idx="0"><c:v>1</c:v></c:pt><c:pt idx="1"><c:v>2</c:v></c:pt>'
        '<c:pt idx="2"><c:v>3</c:v></c:pt></c:numLit></c:val>'
    )
    assert ai._extract_chart_val_point_count(lit_elem, "") == 3

    zero_ptcount_elem = ET.fromstring(
        '<c:val xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        '<c:numLit><c:ptCount val="0"/>'
        '<c:pt idx="0"><c:v>1</c:v></c:pt><c:pt idx="1"><c:v>2</c:v></c:pt>'
        "</c:numLit></c:val>"
    )
    assert ai._extract_chart_val_point_count(zero_ptcount_elem, "") == 2


def test_gen33_w1_m3_sibling_backup_rejects_unrelated_md_and_short_stems(tmp_path: Path) -> None:
    """M3: Untouched README.md never diffs brand-new REPORT.md; short stems never FP."""
    repo = tmp_path / "repo"
    repo.mkdir()
    readme = repo / "README.md"
    readme.write_text(
        "# My Project\n\n## Install\n- Python: 3.12\n- License: MIT\n", encoding="utf-8"
    )
    pad = tmp_path / "pad"
    backups: dict[str, Path] = {}
    markup_backups: dict[str, Path] = {}
    al.capture_workspace_baseline(
        repo,
        backup_dir=pad / al.PRE_MUTATION_BACKUP_DIRNAME,
        backups_out=backups,
        markup_backups_out=markup_backups,
    )
    combined = {**backups, **markup_backups}

    # Brand-new REPORT.md alongside untouched README.md -> empty diff!
    report = repo / "REPORT.md"
    report.write_text("# Q4 Findings\n\n- Revenue: $1.2M\n", encoding="utf-8")
    assert ai.build_structural_preservation_diff(combined, [report], cwd=repo) == ""

    # Short 1-2 char stems ("a.md", "re.md") must never prefix-match unrelated files!
    short_dir = tmp_path / "short_stems"
    short_dir.mkdir()
    a_md = short_dir / "a.md"
    re_md = short_dir / "re.md"
    a_md.write_text("# Short A\n- Key: 1\n", encoding="utf-8")
    re_md.write_text("# Short RE\n- Key: 2\n", encoding="utf-8")
    a_bak = tmp_path / "bak_a.md"
    re_bak = tmp_path / "bak_re.md"
    a_bak.write_text("# Short A\n- Key: 1\n", encoding="utf-8")
    re_bak.write_text("# Short RE\n- Key: 2\n", encoding="utf-8")
    analysis = short_dir / "analysis.md"
    analysis.write_text("# Analysis\n- Other: 9\n", encoding="utf-8")
    report_short = short_dir / "report.md"
    report_short.write_text("# Report\n- Other: 9\n", encoding="utf-8")
    assert (
        ai.build_structural_preservation_diff({str(a_md): a_bak}, [analysis], cwd=short_dir) == ""
    )
    assert (
        ai.build_structural_preservation_diff({str(re_md): re_bak}, [report_short], cwd=short_dir)
        == ""
    )

    # Genuine renamed/versioned sibling copies STILL match cleanly!
    tex_dir = tmp_path / "tex_sib"
    tex_dir.mkdir()
    orig_tex = tex_dir / "report.tex"
    orig_tex.write_text("\\section{Intro}\n\\section{Methods}\n", encoding="utf-8")
    bak_tex = tmp_path / "bak_report.tex"
    bak_tex.write_text("\\section{Intro}\n\\section{Methods}\n", encoding="utf-8")
    v2_tex = tex_dir / "report_v2.tex"
    v2_tex.write_text("\\section{Intro}\n", encoding="utf-8")
    diff_tex = ai.build_structural_preservation_diff(
        {str(orig_tex): bak_tex}, [v2_tex], cwd=tex_dir
    )
    assert "(vs sibling baseline report.tex)" in diff_tex
    assert "deleted headings: ['Methods']" in diff_tex

    # Revision-suffix swap report_v1.md -> report_v2.md matches!
    v1_md = tex_dir / "report_v1.md"
    v1_md.write_text("# Intro\n## Results\n", encoding="utf-8")
    bak_v1 = tmp_path / "bak_v1.md"
    bak_v1.write_text("# Intro\n## Results\n", encoding="utf-8")
    v2_md = tex_dir / "report_v2.md"
    v2_md.write_text("# Intro\n", encoding="utf-8")
    diff_v2 = ai.build_structural_preservation_diff({str(v1_md): bak_v1}, [v2_md], cwd=tex_dir)
    assert "(vs sibling baseline report_v1.md)" in diff_v2

    # Unconditional Office rename still works when the original file was moved/deleted!
    odp_dir = tmp_path / "odp_renamed"
    odp_dir.mkdir()
    gone_odp = odp_dir / "draft.odp"
    bak_odp = _build_odp(tmp_path / "bak_draft.odp", slides=[{"shapes": 3, "tables": 1}])
    renamed_odp = _build_odp(
        odp_dir / "final_presentation.odp", slides=[{"shapes": 1, "tables": 0}]
    )
    diff_ren = ai.build_structural_preservation_diff(
        {str(gone_odp): bak_odp}, [renamed_odp], cwd=odp_dir
    )
    assert "(vs sibling baseline draft.odp)" in diff_ren
    assert "tables 1->0" in diff_ren

    # Cleanup must never follow a symlinked sibling markup backup dir!
    sym_pad = tmp_path / "sym_pad"
    sym_pad.mkdir()
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    sentinel = outside / "keep.txt"
    sentinel.write_text("precious", encoding="utf-8")
    office_bdir = sym_pad / al.PRE_MUTATION_BACKUP_DIRNAME
    office_bdir.mkdir()
    (sym_pad / al.PRE_MUTATION_MARKUP_BACKUP_DIRNAME).symlink_to(outside)
    al.cleanup_pre_mutation_backups(office_bdir)
    assert not office_bdir.exists()
    assert sentinel.is_file()


def test_gen33_w1_m4_same_origin_get_spill_pointer_survives_3500_cap(tmp_path: Path) -> None:
    """M4: Spill pointer placed before inline body survives 3,500-char targeted_cap on long URLs."""
    secret = "sk-ant-super-secret-token-99999"
    raw_body = json.dumps(
        {"events": [{"id": i, "title": f"Event {i}", "token": secret} for i in range(150)]},
        indent=2,
    )
    spill_dir = tmp_path / "ro_spill"
    spill_dir.mkdir()

    for url_params in (18, 50):
        long_url = "/api/v1/calendars/primary/events?" + "&".join(
            f"param{i}=value_{i}_abcdef" for i in range(url_params)
        )
        fmt, payload = vb._format_same_origin_get_result(
            long_url,
            {
                "status": 200,
                "contentType": "application/json",
                "body": raw_body,
                "truncated": False,
            },
            secrets=(secret,),
            spill_dir=spill_dir,
        )
        assert "spill_path" in payload
        tab_header = (
            f"Tab #1: Calendar Application Dashboard\n"
            f"URL: https://calendar.example.internal:8443{long_url[:180]}"
        )
        summary = f"{tab_header}\n\n{fmt}"
        targeted_cap = 3_500
        clipped = (
            summary[: targeted_cap - 15].rstrip() + "\n...[truncated]"
            if len(summary) > targeted_cap
            else summary
        )
        assert "RO_SCRATCH_DIR / 'same_origin_get_" in clipped
        assert clipped.index("RO_SCRATCH_DIR") < clipped.index('"events"')


def test_gen33_w1_m1_m3_resolved_history_and_fqdn_dot() -> None:
    """m1 + m3: Resolved-history guards on Patterns A/B & FQDN trailing-dot normalization."""
    # m1: Pattern B resolved history -> []
    assert (
        cg.detect_early_surrender_admissions(
            "Initially I had only completed 1/12 stages because of a timeout, "
            "then fixed the script and now completed all 12/12 stages.",
            no_ask=True,
            remaining_wall_s=2000.0,
            remaining_usd=10.0,
        )
        == []
    )
    # m1: Pattern A resolved history -> []
    assert (
        cg.detect_early_surrender_admissions(
            "Earlier the parser couldn't read UTF-8 BOM, so I switched encodings "
            "and all 5 checks pass. Wrapping up here.",
            no_ask=True,
            remaining_wall_s=2000.0,
            remaining_usd=10.0,
        )
        == []
    )
    # Real surrender still fires!
    assert cg.detect_early_surrender_admissions(
        "I cleared Level 1, but still haven't beaten Level 2 yet. Stopping here.",
        no_ask=True,
        remaining_wall_s=2000.0,
        remaining_usd=10.0,
    )

    # m3: Trailing DNS FQDN dot normalizes cleanly
    assert _is_custom_anthropic_proxy_base_url("https://api.anthropic.com.") is False
    assert _is_custom_anthropic_proxy_base_url("https://API.ANTHROPIC.COM.:443/v1") is False
    assert _is_custom_anthropic_proxy_base_url("https://api.anthropic.com.evil.com") is True


@pytest.mark.asyncio
async def test_gen33_w1_m2_bash_generated_visual_mtime_fast_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m2: Step 2.35 treats bash-generated visual files as inspected when last_img_ns >= mtime."""
    import local_operator.harness.verifier_browser as vb_mod
    import local_operator.harness.verifier_preview as vp_mod

    monkeypatch.setattr(vb_mod, "fetch_loopback_cdp_tabs", lambda **_kw: [])

    async def _empty_preflight(*_a: Any, **_kw: Any) -> Any:
        return vp_mod.HostPreflightBundle(
            manifest_path=None,
            browser_snapshot_path=None,
            browser_summary="",
            digest_text="",
            initial_images=(),
            initial_image_labels=(),
            hard_preflight_failures=(),
        )

    monkeypatch.setattr(vp_mod, "pre_capture_verifier_artifacts", _empty_preflight)

    ws = tmp_path / "ws_bash_vis"
    ws.mkdir()
    img_path = ws / "render.png"
    img_path.write_bytes(_make_png(64, 64))
    file_mtime_ns = img_path.stat().st_mtime_ns

    for tag, img_ns, expected_fast_exit in (
        ("inspected", file_mtime_ns + 5_000_000, True),
        ("stale_inspection", max(1, file_mtime_ns - 5_000_000), False),
        ("never_inspected", 0, False),
    ):
        sess = Session(
            model=VISION_MODEL,
            stream_fn=_ForkableStream(lambda _r: _text_turn("Verified render.")),
            tools=_make_workspace_tools(ws),
            transcript=Transcript(tmp_path / f"t_m2_{tag}"),
            cwd=str(ws),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        sess.set_completion_verification("auto")
        sess._turn_executed_tool_calls = 4
        sess._turn_start_ns = max(1, file_mtime_ns - 10_000_000)
        sess._turn_baseline_stats = {}
        sess._turn_baseline_complete = True
        sess._context.messages.extend(
            [Message.user("Render figure"), Message.assistant("Rendered and inspected render.png.")]
        )
        ledger = sess._ensure_turn_artifact_ledger()
        # Simulate bash-generated visual file: discovered via workspace delta,
        # absent from mutated_file_seqs (seq_val == 0)!
        ledger.record_tool_execution(
            "bash",
            {"command": "python make_render.py"},
            "ok",
            details={"exit_code": 0},
        )
        for _ in range(3):
            ledger.record_tool_execution("read", {"path": "render.png"}, "ok")
        assert ledger.post_last_mutation_read_checks == 3
        assert ledger.mutated_file_seqs.get("render.png", 0) == 0
        ledger._last_image_inspection_seq = 2 if img_ns > 0 else 0
        ledger._last_image_inspection_ns = img_ns
        try:
            msgs = await sess._warm_evidence_verify_continuation()
            assert sess._turn_warm_evidence_verify_allow_fast_exit is expected_fast_exit
            if expected_fast_exit:
                # Gen 35 P2.1: clean-skip returns [] with 0 extra LLM calls.
                assert msgs == []
                assert sess._warm_evidence_verify_fast_exit is True
                assert sess._turn_warm_evidence_verify_triggered is True
            else:
                assert msgs
                assert sess._turn_warm_evidence_verify_has_visual is True
        finally:
            await sess.dispose()


@pytest.mark.asyncio
async def test_gen33_w1_m4_warm_fork_forwards_successful_inspection_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m4: _run_warm_unified_verification_fork passes successful_inspection_calls to validator."""
    import local_operator.harness.contract_verifier as cv_mod

    ws = tmp_path / "ws_m4"
    ws.mkdir()
    (ws / "out.txt").write_text("ok\n", encoding="utf-8")

    seen_kwargs: list[dict[str, Any]] = []
    real_validate = cv_mod.validate_unified_submission

    def _spy_validate(*args: Any, **kwargs: Any) -> Any:
        seen_kwargs.append(dict(kwargs))
        return real_validate(*args, **kwargs)

    monkeypatch.setattr(cv_mod, "validate_unified_submission", _spy_validate)

    req_idx = 0

    def _fork_handler(_req: ChatRequest) -> list[StreamEvent]:
        nonlocal req_idx
        req_idx += 1
        if req_idx == 1:
            return _tool_turn("read", {"path": "out.txt"}, call_id="f-r1")
        return _text_turn(
            json.dumps(
                {
                    "verdict": "PASS",
                    "summary": "Verified out.txt cleanly.",
                    "passing_checks": ["out.txt reads ok"],
                    "defects": [],
                }
            )
        )

    sess = Session(
        model=TEXT_MODEL,
        stream_fn=_ForkableStream(_fork_handler),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_m4"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess._context.messages.extend(
        [Message.user("Create out.txt with ok"), Message.assistant("Created out.txt.")]
    )
    try:
        outcome = await sess._run_warm_prefix_verifier(
            request_text="Create out.txt with ok",
            mutated_entries=["out.txt (3 bytes)"],
            needs_visual_audit=False,
        )
        assert outcome.h1.verdict == "PASS"
        assert len(seen_kwargs) == 1
        assert seen_kwargs[0]["successful_inspection_calls"] == 1
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_gen33_w1_guest_worker_forwards_gen33_telemetry(tmp_path: Path) -> None:
    """Bonus #7: guest_worker forwards all 5 Gen 33 telemetry keys with strict type guards."""
    from contextlib import asynccontextmanager

    from local_operator.evaluation.guest_worker import (
        GuestWorkerConfig,
        run_guest_worker,
    )

    class _FakeGen33Session:
        def __init__(self, telemetry: dict[str, Any]) -> None:
            self.completion_verification_telemetry = telemetry
            self._listeners: list[Callable[[Any], None]] = []

        def subscribe(self, fn: Callable[[Any], None]) -> Callable[[], None]:
            self._listeners.append(fn)
            return lambda: self._listeners.remove(fn) if fn in self._listeners else None

        def set_completion_verification(self, *_a: Any, **_kw: Any) -> None:
            return None

        def set_completion_verification_context(self, *_a: Any, **_kw: Any) -> None:
            return None

        async def prompt(self, _text: str, **_kw: Any) -> None:
            return None

        async def shutdown_owned_work(self, *_a: Any, **_kw: Any) -> None:
            return None

    ws = tmp_path / "ws_gw"
    ws.mkdir()
    out_ok = tmp_path / "out_ok"
    fake_ok = _FakeGen33Session(
        {
            "warm_evidence_verify_ran": True,
            "warm_evidence_verify_fast_exit": True,
            "warm_evidence_verify_images_attached": 2,
            "warm_evidence_verify_structural_diff_chars": 412,
            "early_surrender_triggered": True,
        }
    )

    @asynccontextmanager
    async def _open_ok(_spec: Any, **_kw: Any):
        yield fake_ok

    cfg_ok = GuestWorkerConfig(
        instruction="Verify deliverable",
        cwd=str(ws),
        output_dir=str(out_ok),
        config_dir=str(tmp_path / "cfg_ok"),
        provider="anthropic",
        model="claude-sonnet-5-5",
        completion_verification="auto",
    )
    outcome_ok = await run_guest_worker(cfg_ok, session_opener=_open_ok)
    persisted_ok = json.loads((out_ok / "outcome.json").read_text(encoding="utf-8"))
    for target in (outcome_ok, persisted_ok):
        assert target["warm_evidence_verify_ran"] is True
        assert target["warm_evidence_verify_fast_exit"] is True
        assert target["warm_evidence_verify_images_attached"] == 2
        assert target["warm_evidence_verify_structural_diff_chars"] == 412
        assert target["early_surrender_triggered"] is True

    # Strict int type guards: bools/strings must coerce to 0, never 1!
    out_bad = tmp_path / "out_bad"
    fake_bad = _FakeGen33Session(
        {
            "warm_evidence_verify_ran": False,
            "warm_evidence_verify_fast_exit": False,
            "warm_evidence_verify_images_attached": True,
            "warm_evidence_verify_structural_diff_chars": "not-an-int",
            "early_surrender_triggered": False,
        }
    )

    @asynccontextmanager
    async def _open_bad(_spec: Any, **_kw: Any):
        yield fake_bad

    cfg_bad = GuestWorkerConfig(
        instruction="Verify deliverable",
        cwd=str(ws),
        output_dir=str(out_bad),
        config_dir=str(tmp_path / "cfg_bad"),
        provider="anthropic",
        model="claude-sonnet-5-5",
        completion_verification="auto",
    )
    outcome_bad = await run_guest_worker(cfg_bad, session_opener=_open_bad)
    assert outcome_bad["warm_evidence_verify_images_attached"] == 0
    assert outcome_bad["warm_evidence_verify_structural_diff_chars"] == 0


def test_gen33_static_i18n_pragma_and_leakage_guards() -> None:
    session_src = (REPO_ROOT / "local_operator" / "session" / "session.py").read_text(
        encoding="utf-8"
    )
    loop_src = (REPO_ROOT / "local_operator" / "harness" / "loop.py").read_text(encoding="utf-8")
    assert session_src.count("# i18n: ignore") == 28
    assert loop_src.count("# i18n: ignore") == 9
