"""Gen 29 principal harness architecture unit & regression tests.

Covers all three Gen 29 pillars, zero-FP boundaries, and Damian's #5622
uncapped long-horizon invariants:
- Pillar 1 (Cache & Context Economics): wire-pinned dispatched reminders across
  all ``supports_prompt_cache=True`` routes (Anthropic + OpenAI + Gemini 4+),
  recalibrated ``OPENAI_IMAGE_TOKEN_ESTIMATE = 1140``, 2-image contact-sheet
  auto-tiling in ``eval`` & parallel ``read`` (with ``max_edge`` & CV zoom
  exemptions), 4 KiB main-loop ``bash``/``eval`` stdout cap (8 KiB CV/``read``),
  and shared static Cold Verifier ``prompt_cache_key`` (``lop-cv-<16hex>``).
- Pillar 2 (Cold Verifier Precision, Pre-Mutation Baselines & Repair Lifecycle):
  ``pre_mutation_backups`` threaded into CV prompt & ``preflight_manifest.json``,
  pure-stdlib $0 XLSX baseline diff rules (``XLSX_INPUT_CELLS_OVERWRITTEN_WITH_FORMULAS``
  & ``XLSX_SUMMARY_ROW_DELETED``), strengthened ``PPTX_TEMPLATE_WIPED`` Rule 1(b)
  (any slide-count delta + ``<50%`` retention + redesign exemption), expanded
  staging dirs & ``_filter_non_target_working_copies``, soft-detach poll
  repair-budget extension (no-op on unenforced ``#5622``), bounded directory
  entry snapshot tracking ``bash`` edits/creates/``rm`` deletes, strictly
  wall-capped time-exhaustion skip, incomplete-inspection defect filter,
  ``turn_browser_only`` parallel fix + adaptive truncation/multi-artifact
  ``UNVERIFIED`` turn + deep CV directives, best-effort disclaimer gate,
  concise ``read``/``edit`` docs, and solo/all-placeholder MCP ``screenshot``
  coercion.
- Pillar 3 (Visual-Progress-Aware GUI Checkpoints & Wait-Dominated Mixed-Batch
  Circuit Breaker): ``gui_visually_stalled`` gating step 40, step 65/120, and
  ``GUI_THRASH_ADVISORY_HINT``; ``_is_wait_dominated_call`` & ``mad >= 8.0``
  reset guard; strict ``#5622`` uncapped-session no-op invariant.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import io
import json
import zipfile
from collections import deque
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from local_operator.compaction import pruning
from local_operator.harness import artifact_integrity as ai
from local_operator.harness import artifact_ledger as al
from local_operator.harness import contract_verifier as cv
from local_operator.harness import loop as loop_mod
from local_operator.harness import request_admission as ra
from local_operator.harness import subagent as subagent_mod
from local_operator.harness import verifier_preview as vp
from local_operator.harness.completion_gate import GUI_THRASH_ADVISORY_HINT
from local_operator.harness.loop import (
    AgentLoop,
    LoopConfig,
    LoopContext,
    _NoProgressGuard,
    autonomous_checkpoint_prompt,
)
from local_operator.harness.types import (
    AgentTool,
    ChatRequest,
    ImageContent,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolCall,
    ToolResult,
    Usage,
)
from local_operator.mcp import tool_bridge as tb
from local_operator.session.session import (
    Session,
    _assistant_reported_time_exhaustion,
    _filter_non_target_working_copies,
    _scan_contract_repair_dir,
)
from local_operator.session.transcript import Transcript
from local_operator.tools import builtin
from local_operator.tools import eval as eval_tool

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Shared lightweight test fixtures & builders
# ---------------------------------------------------------------------------


def _make_png(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (width, height), color)
    draw = ImageDraw.Draw(img)
    draw.rectangle((4, 4, max(8, width // 3), max(8, height // 3)), fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_frame_b64(
    color: tuple[int, int, int],
    *,
    width: int = 128,
    height: int = 96,
    tiny_dot: tuple[int, int, int] | None = None,
) -> str:
    img = Image.new("RGB", (width, height), color)
    if tiny_dot is not None:
        draw = ImageDraw.Draw(img)
        draw.rectangle((width - 8, height - 8, width - 2, height - 2), fill=tiny_dot)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _tool_turn(
    calls: list[tuple[str, dict[str, Any], str]],
) -> list[Any]:
    events: list[Any] = [
        StreamToolCallDelta(
            index=idx,
            id=cid,
            name=name,
            argument_delta=json.dumps(args),
        )
        for idx, (name, args, cid) in enumerate(calls)
    ]
    events.append(
        StreamEndEvent(stop_reason="tool_use", usage=Usage(input_tokens=100, output_tokens=20))
    )
    return events


def _prose_turn(text: str) -> list[Any]:
    return [
        StreamTextDelta(delta=text),
        StreamEndEvent(stop_reason="stop", usage=Usage(input_tokens=100, output_tokens=20)),
    ]


class _ForkableCaptureStream:
    """Minimal forkable stream recording cache_lineage_id passed to ``fork()``."""

    def __init__(
        self,
        handler: Callable[[ChatRequest], list[Any]],
        *,
        fork_log: list[dict[str, Any]] | None = None,
        cache_lineage_id: str | None = None,
    ) -> None:
        self._handler = handler
        self.fork_log: list[dict[str, Any]] = fork_log if fork_log is not None else []
        self._cache_lineage_id = cache_lineage_id
        self.requests: list[ChatRequest] = []
        self._scoped_request_budgets: list[Any] = []

    def fork(
        self,
        session_key: str,
        *,
        inherit_route_state: bool = False,
        primary_selector: str | None = None,
        cache_lineage_id: str | None = None,
    ) -> _ForkableCaptureStream:
        self.fork_log.append(
            {
                "session_key": session_key,
                "inherit_route_state": inherit_route_state,
                "primary_selector": primary_selector,
                "cache_lineage_id": cache_lineage_id,
            }
        )
        return _ForkableCaptureStream(
            self._handler,
            fork_log=self.fork_log,
            cache_lineage_id=cache_lineage_id,
        )

    def __call__(self, request: ChatRequest, _signal: Any = None) -> AsyncIterator[Any]:
        self.requests.append(request)
        events = self._handler(request)

        async def _gen() -> AsyncIterator[Any]:
            for ev in events:
                yield ev

        return _gen()

    async def close(self) -> None:
        return None


def _build_xlsx(
    path: Path,
    *,
    sheets: dict[str, list[list[Any]]],
) -> None:
    """Write a minimal valid OOXML ``.xlsx`` using pure stdlib ``zipfile``.

    Cell values:
    - ``str`` starting with ``"="`` -> formula cell ``<f>...</f><v>0</v>``
    - ``int`` / ``float`` -> numeric literal cell ``<v>...</v>``
    - other ``str`` -> sharedString cell ``t="s"``
    - ``None`` -> skipped blank cell
    """
    shared: list[str] = []
    shared_idx: dict[str, int] = {}

    def _ss_index(text: str) -> int:
        if text not in shared_idx:
            shared_idx[text] = len(shared)
            shared.append(text)
        return shared_idx[text]

    sheet_items = list(sheets.items())
    sheet_xmls: dict[str, str] = {}
    wb_sheet_tags: list[str] = []
    wb_rels_tags: list[str] = []
    ct_overrides: list[str] = []

    for idx, (s_name, rows) in enumerate(sheet_items, start=1):
        rid = f"rId{idx}"
        target = f"worksheets/sheet{idx}.xml"
        wb_sheet_tags.append(
            f'<sheet name="{s_name}" sheetId="{idx}" '
            f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            f'r:id="{rid}"/>'
        )
        wb_rels_tags.append(
            f'<Relationship Id="{rid}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="{target}"/>'
        )
        ct_overrides.append(
            f'<Override PartName="/xl/{target}" '
            'ContentType="application/vnd.openxmlformats-officedocument.'
            'spreadsheetml.worksheet+xml"/>'
        )
        row_xmls: list[str] = []
        for r_idx, row in enumerate(rows, start=1):
            c_xmls: list[str] = []
            for c_idx, val in enumerate(row, start=1):
                if val is None:
                    continue
                col_let = chr(ord("A") + c_idx - 1)
                ref = f"{col_let}{r_idx}"
                if isinstance(val, str) and val.startswith("="):
                    c_xmls.append(f'<c r="{ref}"><f>{val[1:]}</f><v>0</v></c>')
                elif isinstance(val, (int, float)) and not isinstance(val, bool):
                    c_xmls.append(f'<c r="{ref}"><v>{val}</v></c>')
                else:
                    s_id = _ss_index(str(val))
                    c_xmls.append(f'<c r="{ref}" t="s"><v>{s_id}</v></c>')
            if c_xmls:
                row_xmls.append(f'<row r="{r_idx}">{"".join(c_xmls)}</row>')
        sheet_xmls[f"xl/{target}"] = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f"<sheetData>{''.join(row_xmls)}</sheetData>"
            "</worksheet>"
        )

    ss_items = "".join(f"<si><t>{s}</t></si>" for s in shared)
    ss_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        f'count="{len(shared)}" uniqueCount="{len(shared)}">{ss_items}</sst>'
    )
    wb_rels_tags.append(
        f'<Relationship Id="rId{len(sheet_items) + 1}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" '
        'Target="sharedStrings.xml"/>'
    )
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheets>{''.join(wb_sheet_tags)}</sheets></workbook>"
    )
    wb_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{''.join(wb_rels_tags)}</Relationships>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/></Relationships>'
    )
    ct_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/sharedStrings.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.'
        'spreadsheetml.sharedStrings+xml"/>'
        f"{''.join(ct_overrides)}</Types>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", ct_xml)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels_xml)
        zf.writestr("xl/sharedStrings.xml", ss_xml)
        for member, content in sheet_xmls.items():
            zf.writestr(member, content)


def _pptx_shape(shape_id: int, name: str, text: str) -> str:
    return (
        "<p:sp>"
        f'<p:nvSpPr><p:cNvPr id="{shape_id}" name="{name}"/>'
        "<p:cNvSpPr/><p:nvPr/></p:nvSpPr>"
        '<p:spPr><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
        f"<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>{text}</a:t></a:r></a:p></p:txBody>"
        "</p:sp>"
    )


def _build_pptx(
    path: Path,
    slides: list[list[tuple[int, str, str]]],
    *,
    libreoffice_app: bool = False,
) -> None:
    root_nv = (
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>'
    )
    sld_ids: list[str] = []
    pres_rels: list[str] = []
    ct_overrides: list[str] = []
    slide_xmls: dict[str, str] = {}
    for idx, shapes in enumerate(slides, start=1):
        rid = f"rId{idx}"
        sld_ids.append(
            f'<p:sldId id="{255 + idx}" '
            f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            f'r:id="{rid}"/>'
        )
        pres_rels.append(
            f'<Relationship Id="{rid}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
            f'Target="slides/slide{idx}.xml"/>'
        )
        ct_overrides.append(
            f'<Override PartName="/ppt/slides/slide{idx}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        )
        body = "".join(_pptx_shape(sid, name, text) for sid, name, text in shapes)
        slide_xmls[f"ppt/slides/slide{idx}.xml"] = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            f"<p:cSld><p:spTree>{root_nv}{body}</p:spTree></p:cSld></p:sld>"
        )
    pres_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        f"<p:sldIdLst>{''.join(sld_ids)}</p:sldIdLst></p:presentation>"
    )
    pres_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{''.join(pres_rels)}</Relationships>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="ppt/presentation.xml"/></Relationships>'
    )
    ct_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/ppt/presentation.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.'
        'presentationml.presentation.main+xml"/>'
        f"{''.join(ct_overrides)}</Types>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", ct_xml)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("ppt/presentation.xml", pres_xml)
        zf.writestr("ppt/_rels/presentation.xml.rels", pres_rels_xml)
        for member, content in slide_xmls.items():
            zf.writestr(member, content)
        if libreoffice_app:
            zf.writestr(
                "docProps/app.xml",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/'
                'extended-properties">'
                "<Application>LibreOffice/24.2.7.2$Linux_X86_64</Application>"
                "</Properties>",
            )


# ---------------------------------------------------------------------------
# Group 1 (Pillar 1): Reminder Pinning, Vision Calibration, 2-Image Tiling,
#                     4 KiB Stdout, Static CV prompt_cache_key
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen29_p1_1_preserves_dispatched_reminders_on_all_cached_routes(
    tmp_path: Path,
) -> None:
    cases = [
        (
            ModelSpec(
                provider="anthropic",
                model_id="claude-sonnet-5-5",
                context_window=200_000,
                supports_prompt_cache=True,
            ),
            True,
        ),
        (
            ModelSpec(
                provider="openai",
                model_id="gpt-6.2-sol",
                context_window=400_000,
                supports_prompt_cache=True,
            ),
            True,
        ),
        (
            ModelSpec(
                provider="google-vertex",
                model_id="gemini-4-neon",
                context_window=1_000_000,
                supports_prompt_cache=False,
            ),
            True,
        ),
        (
            ModelSpec(
                provider="local",
                model_id="llama-local",
                context_window=32_000,
                supports_prompt_cache=False,
            ),
            False,
        ),
    ]
    for idx, (spec, expected) in enumerate(cases):
        sess = Session(
            model=spec,
            stream_fn=_ForkableCaptureStream(lambda _r: _prose_turn("ok")),
            tools=[],
            transcript=Transcript(tmp_path / f"s_{idx}"),
            cwd=str(tmp_path),
            system_blocks_provider=lambda: ["stable"],
        )
        try:
            assert sess._preserves_dispatched_reminders() is expected
        finally:
            await sess.dispose()


@pytest.mark.asyncio
async def test_gen29_p1_2_p1_3_vision_calibration_2img_tiling_and_4kib_stdout() -> None:
    # P1.2 constants (updated for Gen 30: eval min_count == 3, read stays 2)
    assert pruning.OPENAI_IMAGE_TOKEN_ESTIMATE == 1140
    assert eval_tool.EVAL_IMAGE_CONTACT_SHEET_MIN_COUNT == 3
    assert loop_mod.READ_BATCH_CONTACT_SHEET_MIN_COUNT == 2
    assert ">=3 without max_edge" in eval_tool.build_eval_tool().description
    assert ">=3 auto-tile" in eval_tool.build_readonly_eval_tool(Path("/tmp")).description

    # P1.3 stdout limits (Gen 30 P1.1: 8 KiB main loop; 6 KiB eval error; 8 KiB read & CV ro-eval)
    assert builtin.EXEC_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.BASH_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.EVAL_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.EVAL_ERROR_OUTPUT_LIMIT_CHARS == 6 * 1024
    assert builtin.READ_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert cv.UNIFIED_RO_EVAL_OUTPUT_LIMIT_CHARS == 8 * 1024

    # Gen 30 P1.4: 2-image eval stays un-tiled (min_count == 3), 3-image eval
    # without max_edge auto-tiles into 1 tight <=1280px contact sheet; explicit
    # max_edge AND tool default_max_edge (Cold Verifier) stay un-tiled!
    img_b64 = base64.b64encode(_make_png(1600, 900, (20, 90, 180))).decode("ascii")
    blocks_2, _lines_2 = eval_tool._process_eval_images(
        [
            {"data_b64": img_b64, "caption": "a"},
            {"data_b64": img_b64, "caption": "b"},
        ],
        None,
        tool_call_id="ev-2",
    )
    assert len(blocks_2) == 2

    blocks_3, lines_3 = eval_tool._process_eval_images(
        [
            {"data_b64": img_b64, "caption": "a"},
            {"data_b64": img_b64, "caption": "b"},
            {"data_b64": img_b64, "caption": "c"},
        ],
        None,
        tool_call_id="ev-3",
    )
    assert len(blocks_3) == 1
    assert any("contact sheet: 3 images tiled" in ln for ln in lines_3)

    blocks_2_cv, _ = eval_tool._process_eval_images(
        [
            {"data_b64": img_b64, "caption": "a"},
            {"data_b64": img_b64, "caption": "b"},
        ],
        None,
        tool_call_id="ev-2-cv",
        default_max_edge=cv.H2_IMAGE_MAX_EDGE,
    )
    assert len(blocks_2_cv) == 2

    # Parallel read(img): 2 un-zoomed tile; explicit max_edge exempts from tiling!
    loop = AgentLoop()
    calls_max = [
        ToolCall(id="r1", name="read", arguments={"path": "/tmp/a.png", "max_edge": 1280}),
        ToolCall(id="r2", name="read", arguments={"path": "/tmp/b.png"}),
    ]
    res_max = [
        ToolResult(
            tool_call_id="r1",
            tool_name="read",
            content=[TextContent(text="a"), ImageContent(data=img_b64, mime_type="image/png")],
            details={"path": "/tmp/a.png"},
        ),
        ToolResult(
            tool_call_id="r2",
            tool_name="read",
            content=[TextContent(text="b"), ImageContent(data=img_b64, mime_type="image/png")],
            details={"path": "/tmp/b.png"},
        ),
    ]
    ctx_max = LoopContext(
        messages=[Message(role="assistant", content=[], tool_calls=calls_max)],
        tools=[],
    )
    out_max = await loop._maybe_tile_read_image_batch(ctx_max, res_max)
    assert [sum(1 for b in r.content if isinstance(b, ImageContent)) for r in out_max] == [1, 1]


@pytest.mark.asyncio
async def test_gen29_p1_4_cv_static_prompt_cache_key_and_child_surface_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Default ChildSurface leaves prompt_cache_key=None so normal subagents keep UUID keys.
    assert subagent_mod.ChildSurface().prompt_cache_key is None

    k1 = cv._build_static_verifier_prompt_cache_key(
        agent_role=cv.CONTRACT_VERIFIER_ROLE,
        system_prompt=cv.COLD_VERIFIER_SYSTEM_INSTRUCTIONS,
        tool_names=["eval", "submit_verdict"],
    )
    k2 = cv._build_static_verifier_prompt_cache_key(
        agent_role=cv.CONTRACT_VERIFIER_ROLE,
        system_prompt=cv.COLD_VERIFIER_SYSTEM_INSTRUCTIONS,
        tool_names=["submit_verdict", "eval"],
    )
    k_web = cv._build_static_verifier_prompt_cache_key(
        agent_role=cv.CONTRACT_VERIFIER_ROLE,
        system_prompt=cv.COLD_VERIFIER_SYSTEM_INSTRUCTIONS,
        tool_names=["eval", "submit_verdict", "browser_inspect"],
    )
    assert k1.startswith("lop-cv-") and len(k1) == len("lop-cv-") + 16
    assert k1 == k2  # order-invariant
    assert k1 != k_web  # browser_inspect separates std vs web cache buckets

    # End-to-end: two consecutive cold verifier runs with identical tool surface share the
    # exact same static lop-cv-<16hex> cache_lineage_id, while adding a browser tab uses k_web.
    ws = tmp_path / "ws_cache_key"
    ws.mkdir()
    (ws / "out.txt").write_text("ok\n", encoding="utf-8")

    def _fake_browser(**_kw: Any) -> AgentTool:
        async def _exec(cid: str, _a: dict[str, Any], *_r: Any) -> ToolResult:
            return ToolResult(
                tool_call_id=cid, tool_name="browser_inspect", content=[TextContent(text="ok")]
            )

        return AgentTool(name="browser_inspect", label="BI", description="bi", execute=_exec)

    monkeypatch.setattr(cv, "build_browser_inspect_tool", _fake_browser)

    turn_counter = {"n": 0}

    def _handler(req: ChatRequest) -> list[Any]:
        turn_counter["n"] += 1
        has_eval = any(
            isinstance(m, Message) and m.role == "tool" and m.tool_name == "eval"
            for m in req.messages
        )
        if not has_eval:
            return _tool_turn(
                [("eval", {"code": "print('R1 PASS: ok')"}, f"e-{turn_counter['n']}")]
            )
        return _tool_turn(
            [
                (
                    "submit_verdict",
                    {"verdict": "PASS", "summary": "ok", "passing_checks": ["R1"], "defects": []},
                    f"sv-{turn_counter['n']}",
                )
            ]
        )

    stream = _ForkableCaptureStream(_handler)
    model = ModelSpec(
        provider="openai",
        model_id="gpt-6.2-sol",
        context_window=400_000,
        supports_prompt_cache=True,
    )
    sess = Session(
        model=model,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess_ck"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        o1 = await cv.run_cold_adversarial_verification(
            parent_session=sess,
            request_text="Task A: check out.txt",
            mutated_entries=["out.txt (3 B)"],
        )
        o2 = await cv.run_cold_adversarial_verification(
            parent_session=sess,
            request_text="Task B: completely different prompt",
            mutated_entries=["out.txt (3 B)"],
        )
        o3 = await cv.run_cold_adversarial_verification(
            parent_session=sess,
            request_text="Task C: with browser",
            mutated_entries=["out.txt (3 B)"],
            open_browser_tabs=[{"index": "0", "title": "App", "url": "http://127.0.0.1:8000/"}],
        )
        assert o1.merged_verdict == o2.merged_verdict == o3.merged_verdict == "PASS"
        assert o1.h1.requests == 2 and o2.h1.requests == 2 and o3.h1.requests == 2
        assert len(stream.fork_log) == 3
        assert stream.fork_log[0]["cache_lineage_id"] == k1
        assert stream.fork_log[1]["cache_lineage_id"] == k1
        assert stream.fork_log[2]["cache_lineage_id"] == k_web
        cv.cleanup_contract_dir(o1.contract_dir)
        cv.cleanup_contract_dir(o2.contract_dir)
        cv.cleanup_contract_dir(o3.contract_dir)
    finally:
        await sess.dispose()


# ---------------------------------------------------------------------------
# Group 2 (P2.1): pre_mutation_backups, $0 XLSX Baseline Diff, Strengthened
#                 PPTX_TEMPLATE_WIPED Rule 1(b), Working-Copy Exclusion
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen29_p2_1_backups_in_prompt_and_preflight_manifest(tmp_path: Path) -> None:
    orig = tmp_path / "budget.xlsx"
    backup = tmp_path / "backup_budget.xlsx"
    _build_xlsx(
        backup,
        sheets={
            "Model": [
                ["Item", "Q1", "Q2"],
                ["Alpha", 100, 200],
                ["Beta", 300, 400],
                ["Gamma", 500, 600],
                ["Total", "=SUM(B2:B4)", "=SUM(C2:C4)"],
            ]
        },
    )
    # Overwrite all 6 input cells with formulas AND delete Total row!
    _build_xlsx(
        orig,
        sheets={
            "Model": [
                ["Item", "Q1", "Q2"],
                ["Alpha", "=10*10", "=20*10"],
                ["Beta", "=30*10", "=40*10"],
                ["Gamma", "=50*10", "=60*10"],
            ]
        },
    )
    h1_dir = tmp_path / "h1"
    h1_dir.mkdir()
    prompt = cv.build_h1_blind_prompt(
        request_text="Update Alpha Q1 to 150.",
        h1_dir=h1_dir,
        mutated_entries=["budget.xlsx"],
        pre_mutation_backups={str(orig): backup},
    )
    assert "Read-only pre-mutation backups" in prompt
    assert str(backup) in prompt

    bundle = await vp.pre_capture_verifier_artifacts(
        h1_dir,
        candidate_paths=[orig],
        cwd=tmp_path,
        request_text="Update Alpha Q1 to 150.",
        pre_mutation_backups={str(orig): backup},
        needs_visual_audit=False,
    )
    assert bundle.manifest_path is not None
    manifest = json.loads(bundle.manifest_path.read_text(encoding="utf-8"))
    assert manifest["pre_mutation_backups"] == {str(orig): str(backup)}
    hard_joined = "\n".join(bundle.hard_preflight_failures)
    assert "XLSX_INPUT_CELLS_OVERWRITTEN_WITH_FORMULAS" in hard_joined
    assert "XLSX_SUMMARY_ROW_DELETED" in hard_joined


def test_gen29_p2_1_xlsx_baseline_diff_positive_and_zero_fp_guards(tmp_path: Path) -> None:
    backup = tmp_path / "orig.xlsx"
    target = tmp_path / "edited.xlsx"
    base_rows = [
        ["Region", "Q1", "Q2", "Notes"],
        ["North", 10, 20, None],
        ["South", 30, 40, None],
        ["East", 50, 60, None],
        ["West", 70, 80, None],
        ["Total", 160, 200, None],
    ]
    _build_xlsx(backup, sheets={"Sales": base_rows})
    pre_fp = ai.capture_structural_fingerprint(backup)
    assert pre_fp is not None

    # 1. Positive: overwriting 4/8 numeric input cells with formulas -> blocking!
    _build_xlsx(
        target,
        sheets={
            "Sales": [
                ["Region", "Q1", "Q2", "Notes"],
                ["North", "=5+5", "=10+10", None],
                ["South", "=15+15", "=20+20", None],
                ["East", 50, 60, None],
                ["West", 70, 80, None],
                ["Total", "=SUM(B2:B5)", "=SUM(C2:C5)", None],
            ]
        },
    )
    f_over = ai.check_structural_preservation(target, pre_fp, backup_path=backup)
    codes_over = {f.code for f in f_over if f.blocking}
    assert "XLSX_INPUT_CELLS_OVERWRITTEN_WITH_FORMULAS" in codes_over
    assert "XLSX_SUMMARY_ROW_DELETED" not in codes_over

    # 2. Zero-FP: explicit request to convert static numbers to formulas -> exempt!
    assert (
        ai.check_structural_preservation(
            target,
            pre_fp,
            backup_path=backup,
            request_text="Convert all hardcoded numeric values to formulas.",
        )
        == []
    )

    # 3. Zero-FP: adding formulas to blank column D + converting hardcoded Total row to =SUM(...)
    _build_xlsx(
        target,
        sheets={
            "Sales": [
                ["Region", "Q1", "Q2", "RowTotal"],
                ["North", 10, 20, "=B2+C2"],
                ["South", 30, 40, "=B3+C3"],
                ["East", 50, 60, "=B4+C4"],
                ["West", 70, 80, "=B5+C5"],
                ["Total", "=SUM(B2:B5)", "=SUM(C2:C5)", "=SUM(D2:D5)"],
            ]
        },
    )
    assert ai.check_structural_preservation(target, pre_fp, backup_path=backup) == []

    # 4. Zero-FP: inserting 2 rows at top shifts rows (<50% row alignment) & keeps Total -> 0 FP!
    _build_xlsx(
        target,
        sheets={
            "Sales": [
                ["Banner", None, None, None],
                ["Subtitle", None, None, None],
                ["Region", "Q1", "Q2", "Notes"],
                ["North", "=5+5", "=10+10", None],
                ["South", "=15+15", "=20+20", None],
                ["East", "=25+25", "=30+30", None],
                ["West", "=35+35", "=40+40", None],
                ["Total", "=SUM(B4:B7)", "=SUM(C4:C7)", None],
            ]
        },
    )
    assert ai.check_structural_preservation(target, pre_fp, backup_path=backup) == []

    # 5. Positive: deleting the Total summary row -> blocking XLSX_SUMMARY_ROW_DELETED!
    _build_xlsx(
        target,
        sheets={
            "Sales": [
                ["Region", "Q1", "Q2", "Notes"],
                ["North", 10, 20, None],
                ["South", 30, 40, None],
                ["East", 50, 60, None],
                ["West", 70, 80, None],
            ]
        },
    )
    f_del = ai.check_structural_preservation(target, pre_fp, backup_path=backup)
    assert {f.code for f in f_del if f.blocking} == {"XLSX_SUMMARY_ROW_DELETED"}

    # 6. Zero-FP: explicit request to remove total row -> exempt!
    assert (
        ai.check_structural_preservation(
            target,
            pre_fp,
            backup_path=backup,
            request_text="Delete the total row at the bottom of the sheet.",
        )
        == []
    )

    # 7. Preflight hard-code promotion recognizes both new XLSX codes.
    assert "XLSX_INPUT_CELLS_OVERWRITTEN_WITH_FORMULAS" in cv._PROMOTABLE_PREFLIGHT_HARD_CODES
    assert "XLSX_SUMMARY_ROW_DELETED" in cv._PROMOTABLE_PREFLIGHT_HARD_CODES
    cand = cv.ContractDefect(
        check_name="summary_row",
        spec_quote="Keep total row",
        expected="Total row present",
        actual="Summary total row was deleted from Sales",
        observed_evidence="Sales sheet missing Total row",
        target_path="edited.xlsx",
        severity="ambiguous_boundary",
    )
    assert cv._defect_matches_preflight_hard_code(
        cand,
        ("XLSX_SUMMARY_ROW_DELETED (edited.xlsx): Pre-existing summary/total row(s) were deleted",),
    )


def test_gen29_p2_1_pptx_rule1b_slide_delta_50pct_redesign_and_libreoffice(tmp_path: Path) -> None:
    deck = tmp_path / "deck.pptx"
    orig_slides = [
        [(10 + k, f"Slot 1_{k}", f"S1 item {k}") for k in range(5)],
        [(20 + k, f"Slot 2_{k}", f"S2 item {k}") for k in range(5)],
        [(30 + k, f"Slot 3_{k}", f"S3 item {k}") for k in range(5)],
    ]
    _build_pptx(deck, orig_slides)
    pre_fp = ai.capture_structural_fingerprint(deck)
    assert pre_fp is not None

    # 1. Positive with slide-count delta (3 -> 4 slides): original slides 1 & 2 wiped (0/5 IDs).
    wiped_plus_one = [
        [(500 + k, f"SynthA {k}", f"New {k}") for k in range(5)],
        [(600 + k, f"SynthB {k}", f"New {k}") for k in range(5)],
        orig_slides[2],
        [(700 + k, f"Added {k}", f"Extra {k}") for k in range(5)],
    ]
    _build_pptx(deck, wiped_plus_one)
    f_wiped = ai.check_structural_preservation(deck, pre_fp)
    assert any(f.code == "PPTX_TEMPLATE_WIPED" and f.blocking for f in f_wiped)

    # 2. Zero-FP: explicit redesign request exempts Rule 1(b).
    assert (
        ai.check_structural_preservation(
            deck, pre_fp, request_text="Redesign the presentation from scratch with a new layout."
        )
        == []
    )

    # 3. Positive < 50% retention on 2-slide deck (2/5 = 40% preserved on both slides).
    deck2 = tmp_path / "deck2.pptx"
    two_orig = [orig_slides[0], orig_slides[1]]
    _build_pptx(deck2, two_orig)
    pre2 = ai.capture_structural_fingerprint(deck2)
    assert pre2 is not None
    two_40pct = [
        orig_slides[0][:2] + [(800 + k, f"R1_{k}", "x") for k in range(3)],
        orig_slides[1][:2] + [(810 + k, f"R2_{k}", "x") for k in range(3)],
    ]
    _build_pptx(deck2, two_40pct)
    assert any(
        f.code == "PPTX_TEMPLATE_WIPED" and f.blocking
        for f in ai.check_structural_preservation(deck2, pre2)
    )

    # 4. Zero-FP: 3/5 = 60% preserved -> passes!
    two_60pct = [
        orig_slides[0][:3] + [(820 + k, f"R1_{k}", "x") for k in range(2)],
        orig_slides[1][:3] + [(830 + k, f"R2_{k}", "x") for k in range(2)],
    ]
    _build_pptx(deck2, two_60pct)
    assert ai.check_structural_preservation(deck2, pre2) == []

    # 5. Zero-FP: inserting cover slide at index 0 shifts original slides -> best-match pairs!
    inserted_cover = [
        [(900 + k, f"Cover {k}", "Cover") for k in range(5)],
        orig_slides[0],
        orig_slides[1],
        orig_slides[2],
    ]
    _build_pptx(deck, inserted_cover)
    assert ai.check_structural_preservation(deck, pre_fp) == []

    # 6. Zero-FP: LibreOffice Impress round-trip save + added slide -> preserved!
    lo_slides = [
        [(1000 + k, f"Slot 1_{k}", f"LO1 {k}") for k in range(5)],
        [(1100 + k, f"Slot 2_{k}", f"LO2 {k}") for k in range(5)],
        [(1200 + k, f"Slot 3_{k}", f"LO3 {k}") for k in range(5)],
        [(1300 + k, f"NewSlide {k}", f"LO4 {k}") for k in range(5)],
    ]
    _build_pptx(deck, lo_slides, libreoffice_app=True)
    assert ai.check_structural_preservation(deck, pre_fp) == []


def test_gen29_p2_1_staging_dirs_and_non_target_working_copy_filter(tmp_path: Path) -> None:
    for dname in (
        "scr",
        "wip",
        "unpacked",
        "repack",
        "backup",
        "backups",
        "bak",
        "orig",
        "original",
    ):
        assert dname in al.INTERMEDIATE_STAGING_DIR_NAMES

    target = tmp_path / "deck.pptx"
    working = tmp_path / "q.pptx"
    target.write_bytes(b"v1-original")
    st_before = target.stat()
    baseline = {"deck.pptx": (st_before.st_mtime_ns, st_before.st_size)}

    # Case 1: deck.pptx NOT modified in place -> q.pptx kept so sibling mismatch fires!
    working.write_bytes(b"broken-copy")
    entries = [("deck.pptx", target), ("q.pptx", working)]
    kept_unmod = _filter_non_target_working_copies(
        entries,
        cwd=tmp_path,
        request_text="Update deck.pptx with Q3 slides.",
        baseline_stats=baseline,
    )
    assert [p for _r, p in kept_unmod] == [target, working]

    # Case 2: deck.pptx modified in place -> unmentioned new working copy q.pptx dropped!
    target.write_bytes(b"v2-updated-in-place-with-more-bytes")
    kept_mod = _filter_non_target_working_copies(
        entries,
        cwd=tmp_path,
        request_text="Update deck.pptx with Q3 slides.",
        baseline_stats=baseline,
    )
    assert [p for _r, p in kept_mod] == [target]

    # Case 3: explicit copy/save-as request -> q.pptx preserved!
    kept_copy = _filter_non_target_working_copies(
        entries,
        cwd=tmp_path,
        request_text="Update deck.pptx and save a copy as q.pptx.",
        baseline_stats=baseline,
    )
    assert [p for _r, p in kept_copy] == [target, working]

    # Case 4: stem mentioned in prompt -> preserved!
    named_extra = tmp_path / "summary_v2.pptx"
    named_extra.write_bytes(b"extra")
    kept_named = _filter_non_target_working_copies(
        [("deck.pptx", target), ("summary_v2.pptx", named_extra)],
        cwd=tmp_path,
        request_text="Update deck.pptx and generate summary_v2.",
        baseline_stats=baseline,
    )
    assert [p for _r, p in kept_named] == [target, named_extra]


# ---------------------------------------------------------------------------
# Group 3 (P2.2): Soft-Detach Poll Budget Safety, Dir-Entry Bash Tracking,
#                 Wall-Capped Time-Exhaustion Skip, Incomplete-Inspection Filter
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen29_p2_2_soft_detach_poll_extension_and_5622_safety(tmp_path: Path) -> None:
    assert ra.SOFT_DETACH_POLL_MAX_EXTENSIONS == 12

    # Unenforced (#5622) budget -> strictly a no-op!
    unenforced = ra.ScopedRequestBudget(12, scope="contract-verify-repair", enforced=False)
    assert unenforced.grant_soft_detach_poll_extension() is False
    assert unenforced.max_requests == 12

    # Enforced budget -> grants up to 12 extensions, then caps cleanly.
    enforced = ra.ScopedRequestBudget(12, scope="contract-verify-repair", enforced=True)
    for i in range(1, 13):
        assert enforced.grant_soft_detach_poll_extension() is True
        assert enforced.max_requests == 12 + i
    assert enforced.grant_soft_detach_poll_extension() is False
    assert enforced.max_requests == 24

    # Session wiring: live soft-detached watcher + poll extends budget when rem_wall >= 45s.
    sess = Session(
        model=ModelSpec(provider="anthropic", model_id="claude-sonnet-5-5", context_window=200_000),
        stream_fn=_ForkableCaptureStream(lambda _r: _prose_turn("ok")),
        tools=[],
        transcript=Transcript(tmp_path / "sess_sd"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
    )
    live_task = asyncio.create_task(asyncio.sleep(60))
    try:
        sess._soft_detached_watchers = {42424: live_task}
        budget = ra.ScopedRequestBudget(12, scope="contract-verify-repair", enforced=True)
        budget.used = 10  # rem_tools == 0 before extension!
        sess._scoped_request_budgets.append(budget)
        sess._context.messages = [
            Message.user("Fix render"),
            Message(
                role="assistant",
                content=[],
                tool_calls=[
                    ToolCall(
                        id="poll-1",
                        name="bash",
                        arguments={"command": "sleep 60 && ps -p 42424 && tail -n 30 /tmp/fg.log"},
                    )
                ],
            ),
            Message(
                role="tool",
                tool_call_id="poll-1",
                tool_name="bash",
                content=[TextContent(text="42424 running")],
            ),
        ]
        sess._remaining_wall_s = lambda: 180.0  # type: ignore[method-assign]
        assert sess._has_live_soft_detached_pid() is True
        assert sess._last_tool_batch_was_soft_detach_or_poll() is True
        sess._consume_scoped_budget_wrapup_notice()
        assert budget.max_requests == 13
        assert budget.remaining_tool_requests == 1

        # When rem_wall < 45s, do NOT extend!
        sess._remaining_wall_s = lambda: 30.0  # type: ignore[method-assign]
        sess._consume_scoped_budget_wrapup_notice()
        assert budget.max_requests == 13

        # When watcher completes, do NOT extend!
        sess._remaining_wall_s = lambda: 180.0  # type: ignore[method-assign]
        live_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await live_task
        assert sess._has_live_soft_detached_pid() is False
        sess._consume_scoped_budget_wrapup_notice()
        assert budget.max_requests == 13
    finally:
        if not live_task.done():
            live_task.cancel()
            try:
                await live_task
            except asyncio.CancelledError:
                pass
        await sess.dispose()


@pytest.mark.asyncio
async def test_gen29_p2_2_dir_entries_bash_tracking_and_time_exhaustion_skip(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws_track"
    ws.mkdir()
    a_file = ws / "output.txt"
    a_file.write_text("v1", encoding="utf-8")
    snap0 = _scan_contract_repair_dir(ws)

    # Read-only / hidden / lock / staging noise do NOT flip dir snapshot.
    (ws / ".hidden_cache").write_text("x", encoding="utf-8")
    (ws / "foo.tmp").write_text("x", encoding="utf-8")
    (ws / ".~lock.output.txt#").write_text("x", encoding="utf-8")
    assert _scan_contract_repair_dir(ws) == snap0

    # bash create flips snapshot.
    created = ws / "rendered.mp4"
    created.write_bytes(b"mp4-bytes")
    snap1 = _scan_contract_repair_dir(ws)
    assert snap1 != snap0

    # bash rm delete flips snapshot.
    created.unlink()
    assert _scan_contract_repair_dir(ws) == snap0
    a_file.unlink()
    assert _scan_contract_repair_dir(ws) != snap0

    # Target stat cap widened 24 -> 48.
    sess = Session(
        model=ModelSpec(provider="openai", model_id="gpt-6.2-sol", context_window=400_000),
        stream_fn=_ForkableCaptureStream(lambda _r: _prose_turn("ok")),
        tools=[],
        transcript=Transcript(tmp_path / "sess_te"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        for i in range(40):
            (ws / f"f_{i:02d}.txt").write_text(f"d{i}", encoding="utf-8")
        fake_ledger = type(
            "L",
            (),
            {
                "explicit_mutated_files": [str(ws / f"f_{i:02d}.txt") for i in range(40)],
                "mutated_files": [],
            },
        )()
        stats = sess._snapshot_contract_repair_target_stats((), (), fake_ledger)
        assert len(stats) == 40

        # Wall-capped time-exhaustion skip: strictly inert when rem_wall is None (#5622)!
        assert _assistant_reported_time_exhaustion("I ran out of time before finishing.") is True
        assert _assistant_reported_time_exhaustion("All checks passed cleanly.") is False
        sess._context.messages = [
            Message.user("Do work"),
            Message.assistant("Sorry, insufficient time remaining to finish rendering."),
        ]
        sess._remaining_wall_s = lambda: None  # type: ignore[method-assign]
        assert sess._should_skip_late_wall_time_exhaustion() is False
        sess._remaining_wall_s = lambda: 250.0  # type: ignore[method-assign]
        assert sess._should_skip_late_wall_time_exhaustion() is False
        sess._remaining_wall_s = lambda: 150.0  # type: ignore[method-assign]
        assert sess._should_skip_late_wall_time_exhaustion() is True
    finally:
        await sess.dispose()


def test_gen29_p2_2_incomplete_inspection_defect_filter() -> None:
    # Admits incomplete inspection with zero concrete contradiction -> dropped -> PASS!
    payload_inc = cv._UnifiedVerdictPayload(
        verdict="FAIL",
        summary="Budget exhausted before checking calendar timezone.",
        passing_checks=["R1"],
        defects=[
            cv._UnifiedDefectPayload(
                kind="contract",
                check_name="calendar_utc_check",
                spec_quote="Event must be at 14:00 UTC",
                expected="14:00 UTC",
                actual=(
                    "Could not verify calendar event because output was truncated "
                    "before printing UTC timestamp."
                ),
                observed_evidence=(
                    "Inspection turn limit reached; not yet verified in backend store."
                ),
                severity="hard_violation",
            )
        ],
    )
    res_inc = cv.validate_unified_submission(
        payload_inc,
        inspection_calls=2,
        images_inspected=0,
        captured_outputs=("R1 PASS: ok\n[output truncated]",),
        script_fail_lines=(),
        any_output_truncated=True,
    )
    assert res_inc.verdict == "PASS"
    assert res_inc.outcome == "pass_unproved_fail_downgraded"
    assert any(r.startswith("incomplete_inspection_defect:") for r in res_inc.rejected_reasons)

    # Real contradiction quoting concrete observed value -> preserved as FAIL!
    payload_real = cv._UnifiedVerdictPayload(
        verdict="FAIL",
        summary="Wrong total.",
        passing_checks=[],
        defects=[
            cv._UnifiedDefectPayload(
                kind="contract",
                check_name="total_check",
                spec_quote="Total must equal 500",
                expected="500",
                actual="Could not verify secondary sheet, but primary sheet returned 420.",
                observed_evidence="FAIL: total_check | EXPECTED=500 | ACTUAL=420",
                severity="hard_violation",
            )
        ],
    )
    res_real = cv.validate_unified_submission(
        payload_real,
        inspection_calls=1,
        images_inspected=0,
        captured_outputs=("FAIL: total_check | EXPECTED=500 | ACTUAL=420",),
        script_fail_lines=("FAIL: total_check | EXPECTED=500 | ACTUAL=420",),
    )
    assert res_real.verdict == "FAIL"
    assert len(res_real.contract_defects) == 1


# ---------------------------------------------------------------------------
# Group 4 (P2.3 & P2.4): Parallel turn_browser_only Bonus, Adaptive Truncation
#                        & Multi-Artifact UNVERIFIED Turn, Deep CV Directives,
#                        Best-Effort Disclaimer Gate, Tool Docs, MCP Coercion
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen29_p2_3_parallel_browser_bonus_and_truncation_unverified_bonus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cv.COLD_VERIFIER_MAX_REQUESTS == 9
    assert cv.MAX_BROWSER_INSPECT_BONUS_TURNS == 1
    assert cv.parse_contract_script_unverified_lines(
        "R1 PASS: a\nR2 UNVERIFIED: second file pending\nUNVERIFIED: tab check"
    ) == ("second file pending", "tab check")

    # Verify all 5 deep verification directives live in COLD_VERIFIER_SYSTEM_INSTRUCTIONS.
    instr = cv.COLD_VERIFIER_SYSTEM_INSTRUCTIONS
    assert "Backend & timezone truth" in instr
    assert "Output format & formula fidelity" in instr
    assert "Visual, keyframe & geometry parity" in instr
    assert "Application plumbing integrity" in instr
    assert "Best-effort vendor disclaimers" in instr

    ws = tmp_path / "ws_p23"
    ws.mkdir()
    (ws / "a.txt").write_text("alpha\n", encoding="utf-8")
    (ws / "b.txt").write_text("beta\n", encoding="utf-8")

    def _fake_browser(**_kw: Any) -> AgentTool:
        async def _exec(cid: str, _a: dict[str, Any], *_r: Any) -> ToolResult:
            return ToolResult(
                tool_call_id=cid,
                tool_name="browser_inspect",
                content=[TextContent(text="Tab 0: loaded")],
            )

        return AgentTool(name="browser_inspect", label="BI", description="bi", execute=_exec)

    monkeypatch.setattr(cv, "build_browser_inspect_tool", _fake_browser)

    # Case 1: Turn 1 runs eval + browser_inspect IN PARALLEL -> any(...) grants +1 browser bonus!
    # Effective inspection turns == 3 (Turns 1..3 run without refusal; Turn 4 refused).
    turns_1 = {"n": 0, "refused": None}

    def _handler_parallel(req: ChatRequest) -> list[Any]:
        turns_1["n"] += 1
        t = turns_1["n"]
        if any(
            isinstance(b, TextContent) and "budget reached" in (b.text or "").lower()
            for m in req.messages
            if isinstance(m, Message) and m.role == "tool"
            for b in m.content
        ):
            if turns_1["refused"] is None:
                turns_1["refused"] = t - 1
            return _tool_turn(
                [
                    (
                        "submit_verdict",
                        {
                            "verdict": "PASS",
                            "summary": "ok",
                            "passing_checks": ["R1"],
                            "defects": [],
                        },
                        f"sv-{t}",
                    )
                ]
            )
        if t == 1:
            return _tool_turn(
                [
                    ("eval", {"code": "print('R1 PASS: a ok')"}, "e-1"),
                    ("browser_inspect", {"target": "0"}, "b-1"),
                ]
            )
        return _tool_turn([("eval", {"code": f"print('R{t} PASS: ok')"}, f"e-{t}")])

    model = ModelSpec(provider="openai", model_id="gpt-6.2-sol", context_window=400_000)
    sess1 = Session(
        model=model,
        stream_fn=_ForkableCaptureStream(_handler_parallel),
        tools=[],
        transcript=Transcript(tmp_path / "sess_p23_1"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        out1 = await cv.run_cold_adversarial_verification(
            parent_session=sess1,
            request_text="Verify a.txt and tab.",
            mutated_entries=["a.txt (6 B)"],
            open_browser_tabs=[{"index": "0", "title": "App", "url": "http://127.0.0.1:8080/"}],
        )
        assert out1.merged_verdict == "PASS"
        assert (
            turns_1["refused"] == 5
        )  # Gen 32: base=4, batched eval + browser_inspect gets 0 bonus -> Turn 5 refused
        assert out1.h1.requests <= cv.COLD_VERIFIER_MAX_REQUESTS
        cv.cleanup_contract_dir(out1.contract_dir)
    finally:
        await sess1.dispose()

    # Case 2: Multi-artifact Turn-1 eval emitting R2 UNVERIFIED grants +1 turn (Turn 4 refused).
    turns_2 = {"n": 0, "refused": None}

    def _handler_unv(req: ChatRequest) -> list[Any]:
        turns_2["n"] += 1
        t = turns_2["n"]
        if any(
            isinstance(b, TextContent) and "budget reached" in (b.text or "").lower()
            for m in req.messages
            if isinstance(m, Message) and m.role == "tool"
            for b in m.content
        ):
            if turns_2["refused"] is None:
                turns_2["refused"] = t - 1
            return _tool_turn(
                [
                    (
                        "submit_verdict",
                        {
                            "verdict": "PASS",
                            "summary": "ok",
                            "passing_checks": ["R1", "R2"],
                            "defects": [],
                        },
                        f"sv-u-{t}",
                    )
                ]
            )
        if t == 1:
            return _tool_turn(
                [
                    (
                        "eval",
                        {"code": "print('R1 PASS: a ok\\nR2 UNVERIFIED: check b.txt next')"},
                        "eu-1",
                    )
                ]
            )
        return _tool_turn([("eval", {"code": f"print('R{t} PASS: ok')"}, f"eu-{t}")])

    sess2 = Session(
        model=model,
        stream_fn=_ForkableCaptureStream(_handler_unv),
        tools=[],
        transcript=Transcript(tmp_path / "sess_p23_2"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        out2 = await cv.run_cold_adversarial_verification(
            parent_session=sess2,
            request_text="Verify a.txt and b.txt.",
            mutated_entries=["a.txt (6 B)", "b.txt (5 B)"],
        )
        assert out2.merged_verdict == "PASS"
        assert (
            turns_2["refused"] == 5
        )  # Gen 32: base=4, multi-target Turn-1 UNVERIFIED bonus removed -> Turn 5 refused
        cv.cleanup_contract_dir(out2.contract_dir)
    finally:
        await sess2.dispose()

    # Case 3: Genuine 8 KiB truncation on final base inspection turn (Turn 2) grants
    # +1 truncation recovery bonus (Turn 4 refused, <= 6 requests).
    turns_3 = {"n": 0, "refused": None}

    def _handler_trunc(req: ChatRequest) -> list[Any]:
        turns_3["n"] += 1
        t = turns_3["n"]
        if any(
            isinstance(b, TextContent) and "budget reached" in (b.text or "").lower()
            for m in req.messages
            if isinstance(m, Message) and m.role == "tool"
            for b in m.content
        ):
            if turns_3["refused"] is None:
                turns_3["refused"] = t - 1
            return _tool_turn(
                [
                    (
                        "submit_verdict",
                        {
                            "verdict": "PASS",
                            "summary": "ok",
                            "passing_checks": ["R1"],
                            "defects": [],
                        },
                        f"sv-t-{t}",
                    )
                ]
            )
        if t == 4:
            return _tool_turn([("eval", {"code": "print('x' * 20000)"}, "et-4")])
        return _tool_turn([("eval", {"code": f"print('R{t} PASS: ok')"}, f"et-{t}")])

    sess3 = Session(
        model=model,
        stream_fn=_ForkableCaptureStream(_handler_trunc),
        tools=[],
        transcript=Transcript(tmp_path / "sess_p23_3"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        out3 = await cv.run_cold_adversarial_verification(
            parent_session=sess3,
            request_text="Verify a.txt.",
            mutated_entries=["a.txt (6 B)"],
        )
        assert out3.merged_verdict == "PASS"
        # base 4 + 1 final-base truncation bonus = 5 -> Turn 6 refused
        assert turns_3["refused"] == 6
        cv.cleanup_contract_dir(out3.contract_dir)
    finally:
        await sess3.dispose()

    # Case 4: Single artifact with UNVERIFIED (no truncation/browser) -> NO bonus (Turn 3 refused)!
    turns_4 = {"n": 0, "refused": None}

    def _handler_single(req: ChatRequest) -> list[Any]:
        turns_4["n"] += 1
        t = turns_4["n"]
        if any(
            isinstance(b, TextContent) and "budget reached" in (b.text or "").lower()
            for m in req.messages
            if isinstance(m, Message) and m.role == "tool"
            for b in m.content
        ):
            if turns_4["refused"] is None:
                turns_4["refused"] = t - 1
            return _tool_turn(
                [
                    (
                        "submit_verdict",
                        {
                            "verdict": "PASS",
                            "summary": "ok",
                            "passing_checks": ["R1"],
                            "defects": [],
                        },
                        f"sv-s-{t}",
                    )
                ]
            )
        if t == 1:
            return _tool_turn(
                [("eval", {"code": "print('R1 PASS: a ok\\nR2 UNVERIFIED: check again')"}, "es-1")]
            )
        return _tool_turn([("eval", {"code": f"print('R{t} PASS: ok')"}, f"es-{t}")])

    sess4 = Session(
        model=model,
        stream_fn=_ForkableCaptureStream(_handler_single),
        tools=[],
        transcript=Transcript(tmp_path / "sess_p23_4"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        out4 = await cv.run_cold_adversarial_verification(
            parent_session=sess4,
            request_text="Verify a.txt.",
            mutated_entries=["a.txt (6 B)"],
        )
        assert out4.merged_verdict == "PASS"
        assert (
            turns_4["refused"] == 5
        )  # single artifact + no truncation -> base 4 -> Turn 5 refused!
        cv.cleanup_contract_dir(out4.contract_dir)
    finally:
        await sess4.dispose()


def test_gen29_p2_4_best_effort_disclaimer_tool_docs_and_placeholder_coercion() -> None:
    # 1. Best-effort disclaimer downgraded to ambiguous_boundary -> PASS!
    p_be = cv._UnifiedVerdictPayload(
        verdict="FAIL",
        summary="Seat preference not guaranteed by vendor.",
        passing_checks=["R1"],
        defects=[
            cv._UnifiedDefectPayload(
                kind="contract",
                check_name="soft_preference_disclaimer",
                spec_quote="Request quiet room preference",
                expected="Quiet room preference requested",
                actual=(
                    "Vendor booking page notes quiet room is a best-effort request "
                    "only and not guaranteed."
                ),
                observed_evidence=(
                    "UI banner: Special requests are subject to availability and not guaranteed."
                ),
                severity="hard_violation",
            )
        ],
    )
    v_be = cv.validate_unified_submission(
        p_be,
        inspection_calls=1,
        images_inspected=0,
        captured_outputs=(
            "UI banner: Special requests are subject to availability and not guaranteed.",
        ),
        script_fail_lines=(),
    )
    assert v_be.verdict == "PASS"
    assert v_be.outcome == "pass_ambiguous_only"
    assert any(r.startswith("best_effort_disclaimer:") for r in v_be.rejected_reasons)

    # 2. Hard submission miss still stays FAIL even if disclaimer text appears!
    p_hard = cv._UnifiedVerdictPayload(
        verdict="FAIL",
        summary="Booking not submitted.",
        passing_checks=[],
        defects=[
            cv._UnifiedDefectPayload(
                kind="contract",
                check_name="booking_submitted",
                spec_quote="Submit booking with quiet room request",
                expected="Booking confirmed",
                actual="Booking was not submitted because vendor says preference is best-effort.",
                observed_evidence=(
                    "FAIL: booking_submitted | no confirmation id; best-effort note shown"
                ),
                severity="hard_violation",
            )
        ],
    )
    v_hard = cv.validate_unified_submission(
        p_hard,
        inspection_calls=1,
        images_inspected=0,
        captured_outputs=("FAIL: booking_submitted | no confirmation id; best-effort note shown",),
        script_fail_lines=("FAIL: booking_submitted | no confirmation id; best-effort note shown",),
    )
    assert v_hard.verdict == "FAIL"
    assert v_hard.contract_defects[0].severity == "hard_violation"

    # 3. Tool descriptions updated concisely.
    read_desc = builtin.build_read_tool().description
    edit_desc = builtin.build_edit_tool().description
    assert "no OCR scripts needed" in read_desc
    assert "standard app routing/auth/checkout plumbing intact" in edit_desc

    # 4. Solo/all-placeholder MCP coercion ONLY when "screenshot" in enum & no extra required keys.
    gui_schema: dict[str, Any] = {
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["type"],
                "properties": {
                    "type": {"type": "string", "enum": ["click", "wait", "screenshot"]},
                    "x": {"type": "integer"},
                },
            },
        }
    }
    res_coerced = tb.clean_outbound_args(
        {"actions": [{"type": "wait_placeholder"}]}, gui_schema, required=["actions"]
    )
    assert res_coerced.cleaned["actions"] == [{"type": "screenshot"}]

    # Extra required field on item -> must NOT coerce!
    strict_schema = json.loads(json.dumps(gui_schema))
    strict_schema["actions"]["items"]["required"] = ["type", "x"]
    res_strict = tb.clean_outbound_args(
        {"actions": [{"type": "wait_placeholder"}]}, strict_schema, required=["actions"]
    )
    assert res_strict.cleaned["actions"] == [{"type": "wait_placeholder"}]
    assert res_strict.normalizations == ()


# ---------------------------------------------------------------------------
# Group 5 (Pillar 3): Visual-Progress GUI Checkpoints & Wait-Dominated Mixed
#                     Batch Circuit Breaker + #5622 Uncapped Safety
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen29_p3_1_visual_progress_gates_checkpoints_and_gui_thrash(
    tmp_path: Path,
) -> None:
    guard = _NoProgressGuard(history=deque(maxlen=64))
    # Zero visual frames observed -> stalled=True (preserves text-only loop protection).
    assert guard.gui_visually_stalled is True

    # 6 distinct actively changing screenshots -> gui_visually_stalled == False!
    colors = [
        (10, 20, 30),
        (200, 10, 40),
        (30, 220, 50),
        (40, 50, 230),
        (240, 210, 10),
        (180, 30, 220),
    ]
    for idx, col in enumerate(colors):
        call = ToolCall(id=f"c-{idx}", name="mcp__desktop_actions", arguments={"step": idx})
        res = ToolResult(
            tool_call_id=f"c-{idx}",
            tool_name="mcp__desktop_actions",
            content=[ImageContent(data=_make_frame_b64(col), mime_type="image/png")],
        )
        guard.observe_batch([call], [res], [False], check_unchanged=False)
    assert guard.gui_visual_frames_observed == 5
    assert guard.gui_visually_stalled is False

    # 2 identical frames -> visual_stagnation_streak == 2 -> stalled == True!
    same_b64 = _make_frame_b64(colors[-1])
    guard.observe_batch(
        [ToolCall(id="c-dup", name="mcp__desktop_actions", arguments={"step": 99})],
        [
            ToolResult(
                tool_call_id="c-dup",
                tool_name="mcp__desktop_actions",
                content=[ImageContent(data=same_b64, mime_type="image/png")],
            )
        ],
        [False],
        check_unchanged=False,
    )
    assert guard.visual_stagnation_streak == 2
    assert guard.gui_visually_stalled is True

    guard.reset()
    assert guard.gui_visual_frames_observed == 0
    assert len(guard.recent_gui_visual_changed) == 0
    assert guard.visual_oscillation_events == 0
    assert guard.gui_visually_stalled is True

    # autonomous_checkpoint_prompt wording differs cleanly on gui_visually_stalled!
    calm = autonomous_checkpoint_prompt(65, gui_steps=60, gui_visually_stalled=False)
    pivot = autonomous_checkpoint_prompt(65, gui_steps=60, gui_visually_stalled=True)
    assert "visual progress is active" in calm and "Stop clicking" not in calm
    assert "Stop clicking" in pivot

    # Session GUI_THRASH_ADVISORY_HINT gated on context.gui_visually_stalled!
    async def _noop_exec(cid: str, _a: dict[str, Any], *_r: Any) -> ToolResult:
        return ToolResult(tool_call_id=cid, tool_name="bash", content=[TextContent(text="ok")])

    bash_tool = AgentTool(name="bash", label="Shell", description="bash", execute=_noop_exec)
    sess = Session(
        model=ModelSpec(provider="openai", model_id="gpt-6.2-sol", context_window=400_000),
        stream_fn=_ForkableCaptureStream(lambda _r: _prose_turn("ok")),
        tools=[bash_tool],
        transcript=Transcript(tmp_path / "sess_thrash"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        sess._turn_artifact_ledger = type(
            "Ledger", (), {"gui_tool_calls": 40, "programmatic_tool_calls": 0}
        )()
        sess._context.gui_visually_stalled = False
        assert sess._consume_scoped_budget_wrapup_notice() is None
        assert sess._turn_gui_thrash_hint_sent is False

        sess._context.gui_visually_stalled = True
        assert sess._consume_scoped_budget_wrapup_notice() == GUI_THRASH_ADVISORY_HINT
        assert sess._turn_gui_thrash_hint_sent is True
    finally:
        await sess.dispose()

    # Full AgentLoop Step-40 early GUI checkpoint: suppressed when visuals actively progress!
    async def _run_42_gui_steps(*, changing: bool) -> list[Any]:
        idx_box = {"n": 0}

        async def _exec_gui(cid: str, _args: dict[str, Any], *_r: Any) -> ToolResult:
            idx_box["n"] += 1
            i = idx_box["n"]
            col = ((i * 47) % 256, (i * 89) % 256, (i * 131) % 256) if changing else (90, 90, 90)
            return ToolResult(
                tool_call_id=cid,
                tool_name="mcp__desktop_actions",
                content=[ImageContent(data=_make_frame_b64(col), mime_type="image/png")],
            )

        gui_tool = AgentTool(
            name="mcp__desktop_actions", label="GUI", description="gui", execute=_exec_gui
        )
        shell_tool = AgentTool(name="bash", label="Shell", description="bash", execute=_noop_exec)
        step_box = {"n": 0}

        def _handler(_req: ChatRequest) -> list[Any]:
            step_box["n"] += 1
            if step_box["n"] <= 42:
                return _tool_turn(
                    [("mcp__desktop_actions", {"step": step_box["n"]}, f"g-{step_box['n']}")]
                )
            return _prose_turn("done")

        ctx = LoopContext(
            system_blocks=["sys"],
            messages=[],
            tools=[gui_tool, shell_tool],
        )
        cfg = LoopConfig(
            model=ModelSpec(provider="openai", model_id="gpt-6.2-sol", context_window=400_000),
            stream_fn=_ForkableCaptureStream(_handler),
            convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
            autonomous_checkpoints=True,
        )
        loop = AgentLoop()
        async for _ev in loop.run([Message.user("Click through app")], ctx, cfg):
            pass
        return ctx.messages

    msgs_active = await _run_42_gui_steps(changing=True)
    assert not any(
        isinstance(m, Message)
        and m.role == "user"
        and "GUI efficiency check (step 40)" in (m.text or "")
        for m in msgs_active
    )
    msgs_stalled = await _run_42_gui_steps(changing=False)
    assert any(
        isinstance(m, Message)
        and m.role == "user"
        and "GUI efficiency check (step 40)" in (m.text or "")
        for m in msgs_stalled
    )


@pytest.mark.asyncio
async def test_gen29_p3_2_wait_dominated_mixed_batch_breaker_and_5622_invariant() -> None:
    assert loop_mod.WAIT_DOMINATED_MIN_SECONDS == 30.0
    assert loop_mod.WAIT_DOMINATED_MAX_TRIVIAL_ACTIONS == 2
    assert loop_mod.WAIT_RESET_SIGNIFICANT_MAD == 8.0

    # 1. Classification unit checks.
    mixed_wait = ToolCall(
        id="w1",
        name="mcp__desktop_actions",
        arguments={
            "actions": [
                {"type": "wait", "seconds": 30},
                {"type": "wait", "seconds": 30},
                {"type": "wait", "seconds": 30},
                {"type": "wait", "seconds": 30},
                {"type": "wait", "seconds": 30},
                {"type": "click", "x": 100, "y": 50},
                {"type": "screenshot"},
            ]
        },
    )
    assert loop_mod._is_wait_dominated_call(mixed_wait) is True
    assert loop_mod._is_pure_passive_wait_call(mixed_wait) is False

    short_wait = ToolCall(
        id="w2",
        name="mcp__desktop_actions",
        arguments={"actions": [{"type": "wait", "seconds": 10}, {"type": "click", "x": 1, "y": 1}]},
    )
    assert loop_mod._is_wait_dominated_call(short_wait) is False

    many_clicks = ToolCall(
        id="w3",
        name="mcp__desktop_actions",
        arguments={
            "actions": [
                {"type": "wait", "seconds": 40},
                {"type": "click", "x": 1, "y": 1},
                {"type": "click", "x": 2, "y": 2},
                {"type": "click", "x": 3, "y": 3},
            ]
        },
    )
    assert loop_mod._is_wait_dominated_call(many_clicks) is False

    typing_batch = ToolCall(
        id="w4",
        name="mcp__desktop_actions",
        arguments={"actions": [{"type": "wait", "seconds": 40}, {"type": "type", "text": "hello"}]},
    )
    assert loop_mod._is_wait_dominated_call(typing_batch) is False

    # 2. _NoProgressGuard: subtle clock/spinner tick (mad < 8.0) does NOT reset wait accumulator;
    #    major navigation (mad >= 8.0) DOES reset!
    guard = _NoProgressGuard(history=deque(maxlen=64))
    f0 = _make_frame_b64((100, 100, 100), tiny_dot=(100, 100, 100))
    f_tick = _make_frame_b64((100, 100, 100), tiny_dot=(240, 240, 240))
    f_major = _make_frame_b64((220, 40, 20))

    # Establish prior visual frame.
    guard.observe_batch(
        [
            ToolCall(
                id="init", name="mcp__desktop_actions", arguments={"actions": [{"type": "click"}]}
            )
        ],
        [
            ToolResult(
                tool_call_id="init",
                tool_name="mcp__desktop_actions",
                content=[ImageContent(data=f0, mime_type="image/png")],
            )
        ],
        [False],
        check_unchanged=False,
    )
    b1 = guard.observe_batch(
        [mixed_wait],
        [
            ToolResult(
                tool_call_id="w1",
                tool_name="mcp__desktop_actions",
                content=[ImageContent(data=f_tick, mime_type="image/png")],
            )
        ],
        [False],
        check_unchanged=False,
    )
    assert guard.cumulative_fruitless_wait_s == pytest.approx(150.0)
    assert b1.wait_circuit_soft_warn is True

    # Second mixed wait hits 300s >= 240s!
    guard.observe_batch(
        [mixed_wait],
        [
            ToolResult(
                tool_call_id="w1",
                tool_name="mcp__desktop_actions",
                content=[ImageContent(data=f0, mime_type="image/png")],
            )
        ],
        [False],
        check_unchanged=False,
    )
    assert guard.cumulative_fruitless_wait_s == pytest.approx(300.0)

    # Major visual navigation resets wait accumulator!
    guard.observe_batch(
        [mixed_wait],
        [
            ToolResult(
                tool_call_id="w1",
                tool_name="mcp__desktop_actions",
                content=[ImageContent(data=f_major, mime_type="image/png")],
            )
        ],
        [False],
        check_unchanged=False,
    )
    assert guard.cumulative_fruitless_wait_s == 0.0

    # 3. Full AgentLoop test: wall-capped run blocks 3rd wait-dominated mixed batch, while
    #    uncapped (#5622, remaining_wall_s_provider=None) NEVER fires soft warn or hard block!
    async def _run_wait_loop(capped: bool) -> tuple[list[Any], int]:
        executed = {"count": 0}

        async def _exec_gui(cid: str, _args: dict[str, Any], *_r: Any) -> ToolResult:
            executed["count"] += 1
            frame = f_tick if executed["count"] % 2 else f0
            return ToolResult(
                tool_call_id=cid,
                tool_name="mcp__desktop_actions",
                content=[ImageContent(data=frame, mime_type="image/png")],
            )

        gui_tool = AgentTool(
            name="mcp__desktop_actions",
            label="GUI",
            description="gui",
            execute=_exec_gui,
        )
        step = {"n": 0}

        def _handler(_req: ChatRequest) -> list[Any]:
            step["n"] += 1
            if step["n"] <= 3:
                return _tool_turn(
                    [
                        (
                            "mcp__desktop_actions",
                            dict(mixed_wait.arguments),
                            f"mw-{step['n']}",
                        )
                    ]
                )
            return _prose_turn("done")

        ctx = LoopContext(system_blocks=["sys"], messages=[], tools=[gui_tool])
        cfg = LoopConfig(
            model=ModelSpec(provider="openai", model_id="gpt-6.2-sol", context_window=400_000),
            stream_fn=_ForkableCaptureStream(_handler),
            convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
            autonomous_checkpoints=True,
            remaining_wall_s_provider=(lambda: 400.0) if capped else None,
        )
        loop = AgentLoop()
        async for _ev in loop.run([Message.user("wait")], ctx, cfg):
            pass
        return ctx.messages, executed["count"]

    capped_msgs, capped_execs = await _run_wait_loop(capped=True)
    assert capped_execs == 2  # 3rd wait-dominated batch hard-blocked at 300s >= 240s!
    assert any(
        isinstance(m, Message)
        and m.role == "user"
        and loop_mod.WAIT_CIRCUIT_BREAKER_SOFT_PROMPT in (m.text or "")
        for m in capped_msgs
    )
    assert any(
        isinstance(m, Message)
        and m.role == "tool"
        and loop_mod.WAIT_CIRCUIT_BREAKER_HARD_PROMPT in (m.text or "")
        for m in capped_msgs
    )

    uncapped_msgs, uncapped_execs = await _run_wait_loop(capped=False)
    assert uncapped_execs == 3  # #5622: uncapped session executes all 3 undisturbed!
    assert not any(
        isinstance(m, Message)
        and (
            loop_mod.WAIT_CIRCUIT_BREAKER_SOFT_PROMPT in (m.text or "")
            or loop_mod.WAIT_CIRCUIT_BREAKER_HARD_PROMPT in (m.text or "")
        )
        for m in uncapped_msgs
    )


# ---------------------------------------------------------------------------
# Group 6: Static Guard Rails (Pragma Pins, CPython 3.10 AST)
# ---------------------------------------------------------------------------


def test_gen29_static_pragma_pins_and_eval_worker_py310_ast() -> None:
    session_src = (REPO_ROOT / "local_operator" / "session" / "session.py").read_text(
        encoding="utf-8"
    )
    loop_src = (REPO_ROOT / "local_operator" / "harness" / "loop.py").read_text(encoding="utf-8")
    assert session_src.count("# i18n: ignore") == 28
    assert loop_src.count("# i18n: ignore") == 9

    worker_src = (REPO_ROOT / "local_operator" / "tools" / "eval_worker.py").read_text(
        encoding="utf-8"
    )
    ast.parse(worker_src, feature_version=(3, 10))


# ---------------------------------------------------------------------------
# Group 7: Wave 1 Review Remediation Regression Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen29_wave1_major1_soft_detach_refused_poll_and_exited_pid_no_extension(
    tmp_path: Path,
) -> None:
    sess = Session(
        model=ModelSpec(provider="anthropic", model_id="claude-sonnet-5-5", context_window=200_000),
        stream_fn=_ForkableCaptureStream(lambda _r: _prose_turn("ok")),
        tools=[],
        transcript=Transcript(tmp_path / "sess_w1_m1"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
    )
    live_task = asyncio.create_task(asyncio.sleep(60))
    dead_done_task: asyncio.Task[None] = asyncio.create_task(asyncio.sleep(0))
    reg_done_task: asyncio.Task[None] = asyncio.create_task(asyncio.sleep(0))
    try:
        await dead_done_task
        sess._register_soft_detached_pid(77777, reg_done_task)
        await reg_done_task
        # Give the done callback a tick to run and record 77777 in _exited_soft_detached_pids.
        await asyncio.sleep(0)

        sess._soft_detached_watchers = {42424: live_task, 55555: dead_done_task}
        sess._remaining_wall_s = lambda: 180.0  # type: ignore[method-assign]

        budget = ra.ScopedRequestBudget(12, scope="contract-verify-repair", enforced=True)
        # Repro: used == max_requests - 1 -> reserve_final_handoff_reached() is True,
        # tool_gate refuses the poll call with a synthetic is_error=True result.
        budget.used = 11
        assert budget.reserve_final_handoff_reached() is True
        sess._scoped_request_budgets.append(budget)
        sess._context.messages = [
            Message.user("Fix render"),
            Message(
                role="assistant",
                content=[],
                tool_calls=[
                    ToolCall(
                        id="poll-refused",
                        name="bash",
                        arguments={
                            "command": (
                                "sleep 30 && ps -p 42424 "
                                "&& tail -n 20 /tmp/fg_detached_42424.log"
                            )
                        },
                    )
                ],
            ),
            Message(
                role="tool",
                tool_call_id="poll-refused",
                tool_name="bash",
                is_error=True,
                content=[TextContent(text="Tool execution refused: final handoff reserved.")],
                provider_payload={"details": {"__synthetic": True}},
            ),
        ]
        assert sess._has_live_soft_detached_pid() is True
        assert sess._last_tool_batch_was_soft_detach_or_poll() is False
        sess._consume_scoped_budget_wrapup_notice()
        assert budget.max_requests == 12
        assert budget._soft_detach_poll_extensions == 0

        # Polling an already-exited watcher in _soft_detached_watchers (task.done())
        # while another watcher is live must NOT extend budget.
        budget.used = 10
        sess._context.messages = [
            Message.user("Fix render"),
            Message(
                role="assistant",
                content=[],
                tool_calls=[
                    ToolCall(
                        id="poll-dead-1",
                        name="bash",
                        arguments={"command": "tail -n 20 /tmp/fg_detached_55555.log"},
                    )
                ],
            ),
            Message(
                role="tool",
                tool_call_id="poll-dead-1",
                tool_name="bash",
                content=[TextContent(text="done")],
            ),
        ]
        assert sess._last_tool_batch_was_soft_detach_or_poll() is False
        sess._consume_scoped_budget_wrapup_notice()
        assert budget.max_requests == 12

        # Polling a previously registered-and-exited PID (popped via done callback)
        # while another watcher is live must also NOT extend budget.
        sess._context.messages = [
            Message.user("Fix render"),
            Message(
                role="assistant",
                content=[],
                tool_calls=[
                    ToolCall(
                        id="poll-dead-2",
                        name="bash",
                        arguments={"command": "tail -n 20 /tmp/fg_detached_77777.log"},
                    )
                ],
            ),
            Message(
                role="tool",
                tool_call_id="poll-dead-2",
                tool_name="bash",
                content=[TextContent(text="done")],
            ),
        ]
        assert sess._last_tool_batch_was_soft_detach_or_poll() is False
        sess._consume_scoped_budget_wrapup_notice()
        assert budget.max_requests == 12

        # Healthy non-error poll against the live PID still extends cleanly.
        sess._context.messages = [
            Message.user("Fix render"),
            Message(
                role="assistant",
                content=[],
                tool_calls=[
                    ToolCall(
                        id="poll-live-ok",
                        name="bash",
                        arguments={"command": "tail -n 20 /tmp/fg_detached_42424.log"},
                    )
                ],
            ),
            Message(
                role="tool",
                tool_call_id="poll-live-ok",
                tool_name="bash",
                content=[TextContent(text="rendering frame 40/100")],
            ),
        ]
        assert sess._last_tool_batch_was_soft_detach_or_poll() is True
        sess._consume_scoped_budget_wrapup_notice()
        assert budget.max_requests == 13
    finally:
        if not live_task.done():
            live_task.cancel()
            try:
                await live_task
            except asyncio.CancelledError:
                pass
        await sess.dispose()


def test_gen29_wave1_major2_pptx_rule1b_slide_deletion_vs_wipe(tmp_path: Path) -> None:
    def _make_slides(n: int, id_base: int = 10) -> list[list[tuple[int, str, str]]]:
        return [
            [(id_base + s * 10 + k, f"Slot {s + 1}_{k}", f"S{s + 1} item {k}") for k in range(5)]
            for s in range(n)
        ]

    # 6-slide baseline deck
    deck6 = tmp_path / "deck6.pptx"
    orig6 = _make_slides(6, id_base=10)
    _build_pptx(deck6, orig6)
    pre6 = ai.capture_structural_fingerprint(deck6)
    assert pre6 is not None

    # 1. 6 -> 4 intact (legitimately deleted last 2 slides; 4/4 surviving intact) -> 0 findings!
    _build_pptx(deck6, orig6[:4])
    assert ai.check_structural_preservation(deck6, pre6) == []

    # 2. 6 -> 4 LibreOffice saved, 2 deleted, 4/4 surviving intact -> 0 findings!
    lo_orig6 = _make_slides(6, id_base=200)
    deck6_lo = tmp_path / "deck6_lo.pptx"
    _build_pptx(deck6_lo, lo_orig6, libreoffice_app=True)
    pre6_lo = ai.capture_structural_fingerprint(deck6_lo)
    assert pre6_lo is not None
    _build_pptx(deck6_lo, lo_orig6[:4], libreoffice_app=True)
    assert ai.check_structural_preservation(deck6_lo, pre6_lo) == []

    # 3. 6 -> 4 with 2 slides deleted AND 2 of the 4 surviving slides wiped -> MUST catch!
    wiped_6_to_4 = [
        orig6[0],
        orig6[1],
        [(700 + k, f"Synth3_{k}", "rewritten") for k in range(5)],
        [(800 + k, f"Synth4_{k}", "rewritten") for k in range(5)],
    ]
    _build_pptx(deck6, wiped_6_to_4)
    f_6_4_wiped = ai.check_structural_preservation(deck6, pre6)
    wiped_findings = [f for f in f_6_4_wiped if f.code == "PPTX_TEMPLATE_WIPED" and f.blocking]
    assert len(wiped_findings) == 1
    assert wiped_findings[0].affected_count == 2

    # 4. 6 -> 4 with 2 slides deleted and only 1 surviving slide wiped -> 0 findings (<2 surviving).
    one_wiped_6_to_4 = [
        orig6[0],
        orig6[1],
        orig6[2],
        [(900 + k, f"Synth4_{k}", "rewritten") for k in range(5)],
    ]
    _build_pptx(deck6, one_wiped_6_to_4)
    assert ai.check_structural_preservation(deck6, pre6) == []

    # 4-slide baseline deck
    deck4 = tmp_path / "deck4.pptx"
    orig4 = _make_slides(4, id_base=100)
    _build_pptx(deck4, orig4)
    pre4 = ai.capture_structural_fingerprint(deck4)
    assert pre4 is not None

    # 5. 4 -> 5 with 2 surviving slides wiped + 1 added -> MUST catch!
    wiped_4_to_5 = [
        [(1100 + k, f"W1_{k}", "new") for k in range(5)],
        [(1200 + k, f"W2_{k}", "new") for k in range(5)],
        orig4[2],
        orig4[3],
        [(1300 + k, f"Added_{k}", "extra") for k in range(5)],
    ]
    _build_pptx(deck4, wiped_4_to_5)
    assert any(
        f.code == "PPTX_TEMPLATE_WIPED" and f.blocking
        for f in ai.check_structural_preservation(deck4, pre4)
    )

    # 6. 4 -> 4 with 2 slides wiped -> MUST catch!
    wiped_4_to_4 = [
        [(1400 + k, f"W1_{k}", "new") for k in range(5)],
        [(1500 + k, f"W2_{k}", "new") for k in range(5)],
        orig4[2],
        orig4[3],
    ]
    _build_pptx(deck4, wiped_4_to_4)
    assert any(
        f.code == "PPTX_TEMPLATE_WIPED" and f.blocking
        for f in ai.check_structural_preservation(deck4, pre4)
    )

    # 7. 4 -> 4 with only 1 slide wiped -> 0 findings!
    one_wiped_4_to_4 = [
        [(1600 + k, f"W1_{k}", "new") for k in range(5)],
        orig4[1],
        orig4[2],
        orig4[3],
    ]
    _build_pptx(deck4, one_wiped_4_to_4)
    assert ai.check_structural_preservation(deck4, pre4) == []


def test_gen29_wave1_major3_cv_defect_filters_preserve_real_failures() -> None:
    # --- Part A: _is_incomplete_inspection_defect ---
    # 1. Missing deliverable on disk must NEVER be dropped (even with truncation/error flags).
    assert (
        cv._is_incomplete_inspection_defect(
            actual="Could not inspect summary.pdf because the file does not exist on disk",
            observed_evidence="os.path.exists('summary.pdf') is False",
            any_output_truncated=False,
            any_inspection_error=False,
        )
        is False
    )
    assert (
        cv._is_incomplete_inspection_defect(
            actual="Could not inspect summary.pdf because the file does not exist on disk",
            observed_evidence="os.path.exists('summary.pdf') is False",
            any_output_truncated=True,
            any_inspection_error=True,
        )
        is False
    )

    # 2. Corrupt PDF / non-zero exit code must NEVER be dropped (even with inspection error flag).
    assert (
        cv._is_incomplete_inspection_defect(
            actual="Unable to verify valid PDF rendering because pdftoppm failed with Syntax Error",
            observed_evidence="pdftoppm exited with returncode 1 on report.pdf",
            any_output_truncated=False,
            any_inspection_error=True,
        )
        is False
    )

    # 3. Other concrete missing/corrupt/exception signals must NEVER be dropped.
    concrete_cases = [
        ("Could not inspect receipt.pdf", "FileNotFoundError: No such file or directory"),
        ("Could not inspect workbook.xlsx", "zipfile.BadZipFile: File is not a zip file"),
        ("Unable to verify payload.json", "Traceback (most recent call last): JSONDecodeError"),
        ("Could not inspect report.pdf", "pdfinfo exit code 1; ERROR: corrupt PDF header"),
        ("Could not verify export.csv", "missing file export.csv (0 bytes / empty file)"),
        ("Could not verify output", "Path('out.txt').exists() == False"),
    ]
    for act, ev in concrete_cases:
        assert (
            cv._is_incomplete_inspection_defect(
                actual=act,
                observed_evidence=ev,
                any_output_truncated=True,
                any_inspection_error=True,
            )
            is False
        ), f"Should preserve concrete failure: {act!r} / {ev!r}"

    # 4. Generic inability to verify without truncation/error flag or budget phrasing stays FAIL.
    assert (
        cv._is_incomplete_inspection_defect(
            actual="Could not verify required deliverable on disk.",
            observed_evidence="Deliverable not verified during check.",
            any_output_truncated=False,
            any_inspection_error=False,
        )
        is False
    )

    # 5. End-to-end validate_unified_submission preserves Wave 1 missing-file & corrupt-PDF repros.
    for check_name, act, ev in [
        (
            "summary_pdf_exists",
            "Could not inspect summary.pdf because the file does not exist on disk",
            "os.path.exists('summary.pdf') is False",
        ),
        (
            "report_pdf_render",
            "Unable to verify valid PDF rendering because pdftoppm failed with Syntax Error",
            "pdftoppm exited with returncode 1 on report.pdf",
        ),
    ]:
        payload = cv._UnifiedVerdictPayload(
            verdict="FAIL",
            summary="Artifact missing or corrupt.",
            passing_checks=[],
            defects=[
                cv._UnifiedDefectPayload(
                    kind="contract",
                    check_name=check_name,
                    spec_quote="Produce valid PDF deliverable",
                    expected="Valid rendered PDF on disk",
                    actual=act,
                    observed_evidence=ev,
                    severity="hard_violation",
                )
            ],
        )
        res = cv.validate_unified_submission(
            payload,
            inspection_calls=1,
            images_inspected=0,
            captured_outputs=(ev,),
            script_fail_lines=(),
            any_inspection_error=True,
        )
        assert res.verdict == "FAIL"
        assert len(res.contract_defects) == 1

    # --- Part B: _is_best_effort_disclaimer_defect ---
    # 1. Expected text asking for disclaimer copy must NEVER trigger downgrade when missing!
    assert (
        cv._is_best_effort_disclaimer_defect(
            check_name="footer_disclaimer",
            expected="Footer includes 'Subject to availability'",
            actual="Footer text is 'Draft v1'",
            observed_evidence="Observed footer element text: 'Draft v1'",
        )
        is False
    )

    # 2. Hard submission/constraint miss in EITHER actual OR observed_evidence stays hard_violation!
    hard_miss_cases = [
        (
            "Booking was never submitted even though vendor notes subject to availability.",
            "Form remained open on confirmation page.",
        ),
        (
            "Vendor banner states quiet room is subject to availability.",
            "Did not submit reservation; 0 confirmations recorded in orders table.",
        ),
        (
            "Special request is a best-effort preference only.",
            "Reservation failed to complete; no booking confirmation present.",
        ),
        (
            "Preference is not guaranteed by vendor.",
            "Booking state: unsubmitted; checkbox remained unselected.",
        ),
        (
            "Banner says request only / subject to availability.",
            "Required room note field was omitted and absent from submitted payload.",
        ),
    ]
    for act, ev in hard_miss_cases:
        assert (
            cv._is_best_effort_disclaimer_defect(
                check_name="booking_check",
                expected="Booking submitted with quiet room preference",
                actual=act,
                observed_evidence=ev,
            )
            is False
        ), f"Must NOT downgrade hard miss: {act!r} / {ev!r}"

    # 3. Genuine vendor best-effort disclaimer with completed booking still downgrades cleanly.
    assert (
        cv._is_best_effort_disclaimer_defect(
            check_name="room_pref",
            expected="Quiet room requested",
            actual="Vendor states quiet room preference is subject to availability.",
            observed_evidence="Confirmation #8821 saved; banner notes best-effort only.",
        )
        is True
    )


def test_gen29_wave1_major4_time_exhaustion_regex_precision() -> None:
    benign_or_negated = [
        "I finished all edits without running out of time.",
        "Completed the build without running out of time or hitting limits.",
        "We did not run out of time on the migration.",
        "Didn't run out of time before saving.",
        "I avoided running out of time by batching the queries.",
        "Finished the export before running out of time.",
        "We never ran out of time during the render.",
        (
            "I fixed the bug where the worker timed out waiting for the socket "
            "and verified all tests pass."
        ),
        (
            "The first mirror timed out waiting for headers, so I switched mirrors "
            "and completed the build."
        ),
        "I fixed the issue where time limit reached raised an unhandled exception.",
    ]
    for msg in benign_or_negated:
        assert _assistant_reported_time_exhaustion(msg) is False, f"False positive on: {msg!r}"

    genuine_exhaustion = [
        "I ran out of time before completing the booking.",
        "Insufficient time remaining to finish the render.",
        "There is not enough time remaining to complete the export.",
        "We're out of time before completing the remaining slides.",
        "Time budget exhausted before I could verify the remaining sheets.",
        "I cannot finish the render within the remaining time.",
        "Timed out waiting for the video render and could not finish the output.",
    ]
    for msg in genuine_exhaustion:
        assert _assistant_reported_time_exhaustion(msg) is True, f"Missed real exhaustion: {msg!r}"


def test_gen29_wave1_minor1_xlsx_summary_row_rename_vs_delete(tmp_path: Path) -> None:
    backup = tmp_path / "orig_sum.xlsx"
    target = tmp_path / "edited_sum.xlsx"
    _build_xlsx(
        backup,
        sheets={
            "Sales": [
                ["Region", "Q1", "Q2"],
                ["North", 10, 20],
                ["South", 30, 40],
                ["Total", "=SUM(B2:B3)", "=SUM(C2:C3)"],
            ]
        },
    )
    pre_fp = ai.capture_structural_fingerprint(backup)
    assert pre_fp is not None

    # 1. Renaming "Total" -> "Grand Total" with =SUM(...) intact -> 0 findings!
    _build_xlsx(
        target,
        sheets={
            "Sales": [
                ["Region", "Q1", "Q2"],
                ["North", 10, 20],
                ["South", 30, 40],
                ["Grand Total", "=SUM(B2:B3)", "=SUM(C2:C3)"],
            ]
        },
    )
    assert ai.check_structural_preservation(target, pre_fp, backup_path=backup) == []

    # 2. Renaming "Total" -> "Grand Total" with >=2 numeric values intact -> 0 findings!
    _build_xlsx(
        target,
        sheets={
            "Sales": [
                ["Region", "Q1", "Q2"],
                ["North", 10, 20],
                ["South", 30, 40],
                ["Grand Total", 40, 60],
            ]
        },
    )
    assert ai.check_structural_preservation(target, pre_fp, backup_path=backup) == []

    # 3. Renaming "Total" -> "Grand Total" but wiping all formulas & numbers -> MUST fire!
    _build_xlsx(
        target,
        sheets={
            "Sales": [
                ["Region", "Q1", "Q2"],
                ["North", 10, 20],
                ["South", 30, 40],
                ["Grand Total", None, None],
            ]
        },
    )
    f_empty = ai.check_structural_preservation(target, pre_fp, backup_path=backup)
    assert {f.code for f in f_empty if f.blocking} == {"XLSX_SUMMARY_ROW_DELETED"}

    # 4. Deleting "Total" completely -> MUST still fire!
    _build_xlsx(
        target,
        sheets={
            "Sales": [
                ["Region", "Q1", "Q2"],
                ["North", 10, 20],
                ["South", 30, 40],
            ]
        },
    )
    f_del = ai.check_structural_preservation(target, pre_fp, backup_path=backup)
    assert {f.code for f in f_del if f.blocking} == {"XLSX_SUMMARY_ROW_DELETED"}


def test_gen29_wave1_minor2_visual_oscillation_latch_recovers() -> None:
    guard = _NoProgressGuard(history=deque(maxlen=64))
    frame_a = _make_frame_b64((15, 25, 220))
    frame_b = _make_frame_b64((230, 210, 20))

    # 10 alternating A/B frames trigger visual oscillation.
    for i in range(10):
        call = ToolCall(id=f"osc-{i}", name="mcp__desktop_actions", arguments={"step": i})
        res = ToolResult(
            tool_call_id=f"osc-{i}",
            tool_name="mcp__desktop_actions",
            content=[ImageContent(data=frame_a if i % 2 == 0 else frame_b, mime_type="image/png")],
        )
        guard.observe_batch([call], [res], [False], check_unchanged=False)
    assert guard.visual_oscillation_events == 1
    assert guard.gui_visually_stalled is True

    # Continued A/B oscillation (4 more A/B frames) must NOT prematurely clear the latch.
    for i in range(10, 14):
        call = ToolCall(id=f"osc-{i}", name="mcp__desktop_actions", arguments={"step": i})
        res = ToolResult(
            tool_call_id=f"osc-{i}",
            tool_name="mcp__desktop_actions",
            content=[ImageContent(data=frame_a if i % 2 == 0 else frame_b, mime_type="image/png")],
        )
        guard.observe_batch([call], [res], [False], check_unchanged=False)
    assert guard.visual_oscillation_events == 1
    assert guard.gui_visually_stalled is True

    # Recovery Path A: 4 consecutive distinct changing frames clear the oscillation latch!
    recovery_colors = [(20, 210, 40), (210, 30, 180), (40, 220, 230), (245, 120, 20)]
    for idx, col in enumerate(recovery_colors):
        call = ToolCall(id=f"rec-{idx}", name="mcp__desktop_actions", arguments={"rec": idx})
        res = ToolResult(
            tool_call_id=f"rec-{idx}",
            tool_name="mcp__desktop_actions",
            content=[ImageContent(data=_make_frame_b64(col), mime_type="image/png")],
        )
        guard.observe_batch([call], [res], [False], check_unchanged=False)
    assert guard.visual_oscillation_events == 0
    assert guard.gui_visually_stalled is False

    # Recovery Path B: non-GUI work call (bash) also clears a latched oscillation immediately.
    guard.visual_oscillation_events = 1
    assert guard.gui_visually_stalled is True
    guard.observe_batch(
        [ToolCall(id="work-1", name="bash", arguments={"command": "echo done"})],
        [ToolResult(tool_call_id="work-1", tool_name="bash", content=[TextContent(text="done")])],
        [False],
        check_unchanged=False,
    )
    assert guard.visual_oscillation_events == 0
    assert guard.gui_visually_stalled is False


def test_gen29_wave1_nit2_h1_prompt_guards_nonexistent_backups(tmp_path: Path) -> None:
    h1_dir = tmp_path / "h1_nit2"
    h1_dir.mkdir()
    missing_backup = tmp_path / "does_not_exist.xlsx"
    existing_backup = tmp_path / "real_backup.xlsx"
    existing_backup.write_bytes(b"real")

    # All backups missing -> header omitted completely!
    prompt_none = cv.build_h1_blind_prompt(
        request_text="Update report.xlsx",
        h1_dir=h1_dir,
        mutated_entries=["report.xlsx"],
        pre_mutation_backups={str(tmp_path / "report.xlsx"): missing_backup},
    )
    assert "Read-only pre-mutation backups" not in prompt_none
    assert str(missing_backup) not in prompt_none

    # Mix of existing and missing -> header emitted with ONLY existing backup!
    prompt_mixed = cv.build_h1_blind_prompt(
        request_text="Update report.xlsx",
        h1_dir=h1_dir,
        mutated_entries=["report.xlsx"],
        pre_mutation_backups={
            str(tmp_path / "missing.xlsx"): missing_backup,
            str(tmp_path / "report.xlsx"): existing_backup,
        },
    )
    assert "Read-only pre-mutation backups" in prompt_mixed
    assert str(existing_backup) in prompt_mixed
    assert str(missing_backup) not in prompt_mixed
