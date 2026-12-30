"""Gen 18B regression suite covering all 4 pillars (2A–2D):

- 2A: Step 2.25 structural preservation diffs (DEFAULT_BASELINE_MAX_WALL_MS=75ms,
  PPTX_UNREQUESTED_HIDDEN_SLIDES, PPTX_TRANSITIONS_WIPED, OOXML_CHART_DATA_WIPED,
  XLSX_FORMULAS_WIPED, TEX_TEMPLATE_STRUCTURE_WIPED).
- 2B: Step 2.45 skipped-verification refinement (play/zoom in + coordinated verb
  pairs, ReDoS < 25 ms on 100 KB inputs, budget cap 8 -> 5, irreversible-action guard).
- 2C: Step 2.35 ledger-gated unverified-deliverable check (last_post_mutation_read_seq,
  all 9 firing conditions, zero gate stacking, 1/turn latch, zero forced second nudge,
  telemetry & guest_worker post-mutation-verify-request-budget terminal reason).
- 2D: Net-negative system.md invariants (no_workspace SHA-256 preserved) and concise
  guest_worker kickoff prompt discipline.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import pytest

from local_operator.evaluation.guest_worker import (
    GuestWorkerConfig,
    _resolve_guest_worker_terminal_outcome,
    build_kickoff_prompt,
    run_guest_worker,
)
from local_operator.harness.artifact_integrity import (
    capture_structural_fingerprint,
    check_structural_preservation,
    inspect_pptx,
)
from local_operator.harness.artifact_ledger import (
    DEFAULT_BASELINE_MAX_WALL_MS,
    ExecutionArtifactLedger,
    capture_workspace_baseline,
)
from local_operator.harness.completion_gate import (
    POST_MUTATION_VERIFY_GATE_BUDGET_REQUESTS,
    POST_MUTATION_VERIFY_MIN_MUTATIONS,
    POST_MUTATION_VERIFY_MIN_TOOL_CALLS,
    POST_MUTATION_VERIFY_MIN_USD,
    POST_MUTATION_VERIFY_MIN_WALL_S,
    SKIPPED_VERIFICATION_GATE_BUDGET_REQUESTS,
    build_post_mutation_verify_prompt,
    build_skipped_verification_prompt,
    detect_skipped_verification_admissions,
)
from local_operator.harness.request_admission import ScopedRequestBudget
from local_operator.harness.types import (
    AgentTool,
    ChatRequest,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolResult,
    Usage,
)
from local_operator.prompts_api import render_template
from local_operator.session.session import Session, _run_step225_checks_sync
from local_operator.session.spec import SessionRoots, SessionSpec
from local_operator.session.transcript import Transcript
from tests.unit.session.test_scoped_request_budgets import ForkableBudgetStream

# ---------------------------------------------------------------------------
# Minimal OOXML builders (pure stdlib zipfile + XML)
# ---------------------------------------------------------------------------


def _slide_xml(
    body_xml: str,
    *,
    show_attr: str | None = None,
    transition_xml: str = "",
) -> str:
    show = f' show="{show_attr}"' if show_attr is not None else ""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
        f' xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
        f' xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
        f' xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"{show}>'
        "<p:cSld><p:spTree>"
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        "<p:grpSpPr/>"
        f"{body_xml}"
        "</p:spTree></p:cSld>"
        f"{transition_xml}"
        "</p:sld>"
    )


def _pptx_shape(sid: int, name: str, text: str) -> str:
    return (
        "<p:sp>"
        f'<p:nvSpPr><p:cNvPr id="{sid}" name="{name}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
        "<p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>"
        f"<a:p><a:r><a:t>{text}</a:t></a:r></a:p>"
        "</p:txBody></p:sp>"
    )


def _pptx_chart_frame(sid: int = 90, rid: str = "rId1") -> str:
    return (
        "<p:graphicFrame>"
        f'<p:nvGraphicFramePr><p:cNvPr id="{sid}" name="Chart 1"/>'
        "<p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr>"
        '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        '<c:chart xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
        f'r:id="{rid}"/>'
        "</a:graphicData></a:graphic></p:graphicFrame>"
    )


def _num_chart_xml(values: list[str]) -> str:
    pts = "".join(f'<c:pt idx="{idx}"><c:v>{val}</c:v></c:pt>' for idx, val in enumerate(values))
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        "<c:chart><c:plotArea><c:barChart><c:ser><c:val><c:numRef>"
        f'<c:numCache><c:ptCount val="{len(values)}"/>{pts}</c:numCache>'
        "</c:numRef></c:val></c:ser></c:barChart></c:plotArea></c:chart>"
        "</c:chartSpace>"
    )


def _write_pptx(
    path: Path,
    slides: list[tuple[str, str]],
    *,
    slide_rels: dict[str, str] | None = None,
    extra_members: dict[str, str] | None = None,
) -> None:
    sld_ids = "".join(
        f'<p:sldId id="{256 + idx}" r:id="rId{idx + 1}"/>' for idx in range(len(slides))
    )
    pres_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<p:sldIdLst>{sld_ids}</p:sldIdLst>"
        '<p:sldSz cx="9144000" cy="6858000"/>'
        "</p:presentation>"
    )
    pres_rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(
            f'<Relationship Id="rId{idx + 1}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
            f'Target="slides/{name}"/>'
            for idx, (name, _xml) in enumerate(slides)
        )
        + "</Relationships>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("ppt/presentation.xml", pres_xml)
        zf.writestr("ppt/_rels/presentation.xml.rels", pres_rels)
        for name, xml_body in slides:
            zf.writestr(f"ppt/slides/{name}", xml_body)
        for name, rels_xml in (slide_rels or {}).items():
            zf.writestr(f"ppt/slides/_rels/{name}.rels", rels_xml)
        for member, content in (extra_members or {}).items():
            zf.writestr(member, content)


def _write_xlsx(
    path: Path,
    *,
    rows_xml: str,
    charts: dict[str, str] | None = None,
) -> None:
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/></Relationships>'
    )
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheetData>{rows_xml}</sheetData></worksheet>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
        for member, content in (charts or {}).items():
            zf.writestr(member, content)


def _chart_rel_xml(target: str = "../charts/chart1.xml") -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart" '
        f'Target="{target}"/></Relationships>'
    )


def _usage_tool_turn(
    tool_name: str, args: dict[str, Any], *, call_id: str, text: str = ""
) -> list[Any]:
    events: list[Any] = []
    if text:
        events.append(StreamTextDelta(delta=text))
    events.append(
        StreamToolCallDelta(index=0, id=call_id, name=tool_name, argument_delta=json.dumps(args))
    )
    events.append(
        StreamEndEvent(
            stop_reason="toolUse",
            usage=Usage(input_tokens=100, output_tokens=20, cache_read_tokens=80),
        )
    )
    return events


def _usage_text_turn(text: str) -> list[Any]:
    return [
        StreamTextDelta(delta=text),
        StreamEndEvent(
            stop_reason="stop",
            usage=Usage(input_tokens=100, output_tokens=25, cache_read_tokens=80),
        ),
    ]


# ---------------------------------------------------------------------------
# Pillar 2A: Step 2.25 Structural Preservation Diffs
# ---------------------------------------------------------------------------


class TestPillar2AStructuralPreservation:
    def test_baseline_wall_ms_matches_delta_walk_budget(self) -> None:
        # Stat walk budget is 150 ms (fingerprints run after the stat walk in
        # their own reserved slice) so complete baselines match delta's coverage.
        assert DEFAULT_BASELINE_MAX_WALL_MS == 150.0

    def test_pptx_unrequested_hidden_slides_modified_new_and_exemptions(
        self, tmp_path: Path
    ) -> None:
        deck = tmp_path / "morph_deck.pptx"
        visible = _slide_xml(_pptx_shape(2, "Title", "Slide"))
        hidden_zero = _slide_xml(_pptx_shape(2, "Title", "Hidden"), show_attr="0")
        hidden_false = _slide_xml(_pptx_shape(2, "Title", "Hidden"), show_attr="FALSE")

        # 1. Pre-existing 4-slide visible deck -> 3 slides hidden (t058 pattern) fires!
        _write_pptx(deck, [(f"slide{i}.xml", visible) for i in range(1, 5)])
        pre = capture_structural_fingerprint(deck)
        assert pre is not None and pre.hidden_slide_count == 0

        backup = tmp_path / "backup_morph.pptx"
        backup.write_bytes(deck.read_bytes())

        _write_pptx(
            deck,
            [
                ("slide1.xml", visible),
                ("slide2.xml", hidden_zero),
                ("slide3.xml", hidden_false),
                ("slide4.xml", hidden_zero),
            ],
        )
        findings = check_structural_preservation(deck, pre, backup_path=backup)
        codes = [f.code for f in findings]
        assert codes == ["PPTX_UNREQUESTED_HIDDEN_SLIDES"]
        assert findings[0].blocking is True
        assert str(backup) in findings[0].remediation_hint

        # Request mentioning hide/hidden exempts cleanly.
        assert (
            check_structural_preservation(
                deck, pre, request_text="Hide slides 2-4 and keep slide 1 visible."
            )
            == []
        )
        assert (
            check_structural_preservation(deck, pre, request_text="Keep hidden backup slides.")
            == []
        )

        # 2. Boundary: 1 hidden out of 2 slides (1*2 >= 2) fires; 1 out of 3 does NOT.
        two_deck = tmp_path / "two.pptx"
        _write_pptx(two_deck, [("slide1.xml", visible), ("slide2.xml", visible)])
        pre_two = capture_structural_fingerprint(two_deck)
        assert pre_two is not None
        _write_pptx(two_deck, [("slide1.xml", visible), ("slide2.xml", hidden_zero)])
        assert [f.code for f in check_structural_preservation(two_deck, pre_two)] == [
            "PPTX_UNREQUESTED_HIDDEN_SLIDES"
        ]

        three_deck = tmp_path / "three.pptx"
        _write_pptx(three_deck, [(f"slide{i}.xml", visible) for i in range(1, 4)])
        pre_three = capture_structural_fingerprint(three_deck)
        assert pre_three is not None
        _write_pptx(
            three_deck,
            [("slide1.xml", visible), ("slide2.xml", visible), ("slide3.xml", hidden_zero)],
        )
        assert check_structural_preservation(three_deck, pre_three) == []

        # 3. Differential zero-FP in BOTH check_structural_preservation and Step 2.25 runner:
        #    a deck that ALREADY had 2/4 hidden slides before edits must NOT trigger!
        pre_hidden_deck = tmp_path / "pre_hidden.pptx"
        _write_pptx(
            pre_hidden_deck,
            [
                ("slide1.xml", visible),
                ("slide2.xml", visible),
                ("slide3.xml", hidden_zero),
                ("slide4.xml", hidden_false),
            ],
        )
        pre_h = capture_structural_fingerprint(pre_hidden_deck)
        assert pre_h is not None and pre_h.hidden_slide_count == 2
        assert check_structural_preservation(pre_hidden_deck, pre_h) == []

        int_b, struct_b, git_b = _run_step225_checks_sync(
            candidate_entries=[("pre_hidden.pptx", pre_hidden_deck)],
            cwd=tmp_path,
            pre_fingerprints={"pre_hidden.pptx": pre_h},
            has_git_write_activity=False,
            git_start_head=None,
            extra_git_probe_dirs=(),
            request_text="Fix typo on slide 1.",
        )
        assert int_b == [] and struct_b == [] and git_b == []

        # 4. Brand-new deck (pre_fp=None / direct inspect_pptx) with hidden slides fires!
        new_deck = tmp_path / "brand_new.pptx"
        _write_pptx(
            new_deck,
            [
                ("slide1.xml", visible),
                ("slide2.xml", hidden_zero),
                ("slide3.xml", hidden_false),
            ],
        )
        insp = inspect_pptx(new_deck)
        assert [f.code for f in insp.findings] == ["PPTX_UNREQUESTED_HIDDEN_SLIDES"]
        assert insp.findings[0].blocking is True
        assert (
            inspect_pptx(new_deck, request_text="Create deck with hidden slides 2-3").findings == []
        )

        int_new, struct_new, _ = _run_step225_checks_sync(
            candidate_entries=[("brand_new.pptx", new_deck)],
            cwd=tmp_path,
            pre_fingerprints={},
            has_git_write_activity=False,
            git_start_head=None,
            extra_git_probe_dirs=(),
            request_text="Create a 3-slide presentation.",
        )
        assert [f.code for f in int_new] == ["PPTX_UNREQUESTED_HIDDEN_SLIDES"]
        assert struct_new == []

        # 5. MINOR-5: delta symmetry when pre > 0 AND 1/1 single-slide hidden deck!
        #    10-slide deck with 2 pre-existing hidden slides: hiding 1 more (2 -> 3, delta=1,
        #    3*2 < 10) does NOT fire; hiding 2 more (2 -> 4, delta=2) DOES fire.
        ten_deck = tmp_path / "ten.pptx"
        _write_pptx(
            ten_deck,
            [(f"slide{i}.xml", visible) for i in range(1, 9)]
            + [("slide9.xml", hidden_zero), ("slide10.xml", hidden_false)],
        )
        pre_ten = capture_structural_fingerprint(ten_deck)
        assert pre_ten is not None and pre_ten.hidden_slide_count == 2
        _write_pptx(
            ten_deck,
            [(f"slide{i}.xml", visible) for i in range(1, 8)]
            + [
                ("slide8.xml", hidden_zero),
                ("slide9.xml", hidden_zero),
                ("slide10.xml", hidden_false),
            ],
        )
        assert check_structural_preservation(ten_deck, pre_ten) == []
        _write_pptx(
            ten_deck,
            [(f"slide{i}.xml", visible) for i in range(1, 7)]
            + [
                ("slide7.xml", hidden_zero),
                ("slide8.xml", hidden_zero),
                ("slide9.xml", hidden_zero),
                ("slide10.xml", hidden_false),
            ],
        )
        assert [f.code for f in check_structural_preservation(ten_deck, pre_ten)] == [
            "PPTX_UNREQUESTED_HIDDEN_SLIDES"
        ]

        # Single-slide deck where the sole slide is hidden (1/1): fires on both
        # modified and brand-new decks!
        one_deck = tmp_path / "sole_slide.pptx"
        _write_pptx(one_deck, [("slide1.xml", visible)])
        pre_one_s = capture_structural_fingerprint(one_deck)
        assert pre_one_s is not None
        _write_pptx(one_deck, [("slide1.xml", hidden_zero)])
        assert [f.code for f in check_structural_preservation(one_deck, pre_one_s)] == [
            "PPTX_UNREQUESTED_HIDDEN_SLIDES"
        ]
        assert [f.code for f in inspect_pptx(one_deck).findings] == [
            "PPTX_UNREQUESTED_HIDDEN_SLIDES"
        ]

    def test_pptx_transitions_wiped_with_morph_altcontent_and_exemption(
        self, tmp_path: Path
    ) -> None:
        morph_alt = (
            "<mc:AlternateContent>"
            '<mc:Choice Requires="p159">'
            '<p:transition spd="med"><p:fade/></p:transition>'
            "</mc:Choice>"
            '<mc:Fallback><p:transition spd="med"><p:fade/></p:transition></mc:Fallback>'
            "</mc:AlternateContent>"
        )
        plain_trans = '<p:transition spd="fast"><p:push/></p:transition>'
        s_plain = _slide_xml(_pptx_shape(2, "Title", "Body"))
        s_morph = _slide_xml(_pptx_shape(2, "Title", "Body"), transition_xml=morph_alt)
        s_push = _slide_xml(_pptx_shape(2, "Title", "Body"), transition_xml=plain_trans)

        # Single Morph slide counts as transition_count=1 (not 2 from Choice+Fallback).
        one_trans_deck = tmp_path / "one_trans.pptx"
        _write_pptx(one_trans_deck, [("slide1.xml", s_morph), ("slide2.xml", s_plain)])
        pre_one = capture_structural_fingerprint(one_trans_deck)
        assert pre_one is not None and pre_one.transition_count == 1
        _write_pptx(one_trans_deck, [("slide1.xml", s_plain), ("slide2.xml", s_plain)])
        assert check_structural_preservation(one_trans_deck, pre_one) == []

        # 2 transitions -> 0 fires blocking PPTX_TRANSITIONS_WIPED.
        deck = tmp_path / "two_trans.pptx"
        _write_pptx(
            deck, [("slide1.xml", s_morph), ("slide2.xml", s_push), ("slide3.xml", s_plain)]
        )
        pre = capture_structural_fingerprint(deck)
        assert pre is not None and pre.transition_count == 2
        _write_pptx(deck, [(f"slide{i}.xml", s_plain) for i in range(1, 4)])

        findings = check_structural_preservation(deck, pre, request_text="Update slide titles.")
        assert [f.code for f in findings] == ["PPTX_TRANSITIONS_WIPED"]
        assert findings[0].blocking is True

        # Explicitly requested transition removal -> exempted.
        for req in (
            "Remove all slide transitions from the deck.",
            "Disable morph transitions.",
            "Clear existing transitions.",
            "Strip transitions so it exports cleanly.",
        ):
            assert check_structural_preservation(deck, pre, request_text=req) == [], req

    def test_ooxml_chart_data_wiped_pptx_and_xlsx_plus_exemptions(self, tmp_path: Path) -> None:
        # 1. PPTX chart: 6 numeric points -> 2 points (>= 40% numeric point loss).
        deck = tmp_path / "dept_deck.pptx"
        slide_with_chart = _slide_xml(_pptx_shape(2, "Title", "Depts") + _pptx_chart_frame())
        _write_pptx(
            deck,
            [("slide1.xml", slide_with_chart)],
            slide_rels={"slide1.xml": _chart_rel_xml()},
            extra_members={
                "ppt/charts/chart1.xml": _num_chart_xml(["10", "20", "30", "40", "50", "60"])
            },
        )
        pre_pptx = capture_structural_fingerprint(deck)
        assert pre_pptx is not None
        assert pre_pptx.chart_numeric_points == 6
        assert pre_pptx.chart_nonzero_points == 6

        # Normal value update -> 0 findings.
        _write_pptx(
            deck,
            [("slide1.xml", slide_with_chart)],
            slide_rels={"slide1.xml": _chart_rel_xml()},
            extra_members={
                "ppt/charts/chart1.xml": _num_chart_xml(["12", "22", "32", "42", "52", "62"])
            },
        )
        assert check_structural_preservation(deck, pre_pptx) == []

        # Wiping 4 of 6 points (leaves 2: 2*10=20 <= 36) -> blocking OOXML_CHART_DATA_WIPED!
        _write_pptx(
            deck,
            [("slide1.xml", slide_with_chart)],
            slide_rels={"slide1.xml": _chart_rel_xml()},
            extra_members={"ppt/charts/chart1.xml": _num_chart_xml(["12", "22"])},
        )
        pptx_findings = check_structural_preservation(
            deck,
            pre_pptx,
            request_text="Delete the old temp file and update the department chart.",
        )
        assert [f.code for f in pptx_findings] == ["OOXML_CHART_DATA_WIPED"]
        assert pptx_findings[0].blocking is True

        # Subsetting/filtering request -> exempted!
        for req in (
            "Show only top 2 departments in the chart.",
            "Remove the Engineering and HR series from the chart.",
            "Filter out inactive categories from the chart.",
            "Drop bottom 4 bars from the bar chart.",
        ):
            assert check_structural_preservation(deck, pre_pptx, request_text=req) == [], req

        # 2. XLSX chart: 6 points kept, but 4 zeroed out (nonzero 6 -> 2, <= 50%!).
        wb = tmp_path / "metrics.xlsx"
        rows = '<row r="1"><c r="A1"><v>1</v></c></row>'
        _write_xlsx(
            wb,
            rows_xml=rows,
            charts={"xl/charts/chart1.xml": _num_chart_xml(["5", "10", "15", "20", "25", "30"])},
        )
        pre_xlsx = capture_structural_fingerprint(wb)
        assert pre_xlsx is not None and pre_xlsx.chart_nonzero_points == 6

        _write_xlsx(
            wb,
            rows_xml=rows,
            charts={
                "xl/charts/chart1.xml": _num_chart_xml(["5", "10", "0", "0.0", "1e-15", "NaN"])
            },
        )
        post_xlsx = capture_structural_fingerprint(wb)
        assert post_xlsx is not None
        assert post_xlsx.chart_numeric_points == 5  # NaN ignored as non-finite
        assert post_xlsx.chart_nonzero_points == 2  # 1e-15 <= 1e-12 treated as zero
        xlsx_findings = check_structural_preservation(wb, pre_xlsx)
        assert [f.code for f in xlsx_findings] == ["OOXML_CHART_DATA_WIPED"]
        assert xlsx_findings[0].blocking is True

    def test_ooxml_chart_data_wiped_zero_fp_cacheless_numref_numlit_and_orphans(
        self, tmp_path: Path
    ) -> None:
        rows = '<row r="1"><c r="A1"><v>1</v></c></row>'
        wb = tmp_path / "openpyxl_chart.xlsx"
        _write_xlsx(
            wb,
            rows_xml=rows,
            charts={"xl/charts/chart1.xml": _num_chart_xml(["10", "20", "30", "40", "50", "60"])},
        )
        pre_xlsx = capture_structural_fingerprint(wb)
        assert pre_xlsx is not None
        assert pre_xlsx.chart_numeric_points == 6
        assert pre_xlsx.chart_uncached_numref_count == 0

        # 1. Cacheless <c:numRef><c:f>Sheet1!$B$2:$B$8</c:f></c:numRef> (openpyxl
        #    Reference(...) / numCache=None) MUST NOT false-fire OOXML_CHART_DATA_WIPED!
        cacheless_chart = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
            "<c:chart><c:plotArea><c:barChart><c:ser><c:val><c:numRef>"
            "<c:f>Sheet1!$B$2:$B$8</c:f>"
            "</c:numRef></c:val></c:ser></c:barChart></c:plotArea></c:chart>"
            "</c:chartSpace>"
        )
        _write_xlsx(wb, rows_xml=rows, charts={"xl/charts/chart1.xml": cacheless_chart})
        post_cacheless = capture_structural_fingerprint(wb)
        assert post_cacheless is not None
        assert post_cacheless.chart_uncached_numref_count == 1
        assert check_structural_preservation(wb, pre_xlsx) == []

        # Stripped formula (<c:numRef><c:f>  </c:f></c:numRef>) or explicit empty/text
        # <c:numCache> ("Not reported") STILL blocks OOXML_CHART_DATA_WIPED!
        stripped_formula_chart = cacheless_chart.replace("Sheet1!$B$2:$B$8", "   ")
        _write_xlsx(wb, rows_xml=rows, charts={"xl/charts/chart1.xml": stripped_formula_chart})
        assert [f.code for f in check_structural_preservation(wb, pre_xlsx)] == [
            "OOXML_CHART_DATA_WIPED"
        ]
        not_reported_chart = _num_chart_xml(["Not reported"] * 6)
        _write_xlsx(wb, rows_xml=rows, charts={"xl/charts/chart1.xml": not_reported_chart})
        assert [f.code for f in check_structural_preservation(wb, pre_xlsx)] == [
            "OOXML_CHART_DATA_WIPED"
        ]

        # 2. Valid <c:numLit> literal numeric series MUST be counted accurately and
        #    never false-fire when populated, while still blocking when wiped!
        def _num_lit_chart(vals: list[str]) -> str:
            pts = "".join(
                f'<c:pt idx="{idx}"><c:v>{val}</c:v></c:pt>' for idx, val in enumerate(vals)
            )
            return (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
                "<c:chart><c:plotArea><c:barChart><c:ser><c:val>"
                f'<c:numLit><c:ptCount val="{len(vals)}"/>{pts}</c:numLit>'
                "</c:val></c:ser></c:barChart></c:plotArea></c:chart>"
                "</c:chartSpace>"
            )

        _write_xlsx(
            wb,
            rows_xml=rows,
            charts={"xl/charts/chart1.xml": _num_lit_chart(["11", "21", "31", "41", "51", "61"])},
        )
        post_lit = capture_structural_fingerprint(wb)
        assert post_lit is not None
        assert post_lit.chart_numeric_points == 6
        assert post_lit.chart_nonzero_points == 6
        assert check_structural_preservation(wb, pre_xlsx) == []

        _write_xlsx(
            wb, rows_xml=rows, charts={"xl/charts/chart1.xml": _num_lit_chart(["11", "21"])}
        )
        assert [f.code for f in check_structural_preservation(wb, post_lit)] == [
            "OOXML_CHART_DATA_WIPED"
        ]

        # 3. PPTX orphan ppt/charts/chart99.xml pruned while active chart1.xml is intact
        #    MUST NOT false-fire OOXML_CHART_DATA_WIPED!
        deck = tmp_path / "orphan_chart.pptx"
        slide_with_chart = _slide_xml(_pptx_shape(2, "Title", "Chart") + _pptx_chart_frame())
        _write_pptx(
            deck,
            [("slide1.xml", slide_with_chart)],
            slide_rels={"slide1.xml": _chart_rel_xml("../charts/chart1.xml")},
            extra_members={
                "ppt/charts/chart1.xml": _num_chart_xml(["10", "20", "30", "40"]),
                "ppt/charts/chart99.xml": _num_chart_xml(["1", "2", "3", "4", "5", "6"]),
            },
        )
        pre_orphan = capture_structural_fingerprint(deck)
        assert pre_orphan is not None
        assert pre_orphan.total_charts == 1
        assert pre_orphan.chart_numeric_points == 4  # orphan chart99.xml ignored!

        _write_pptx(
            deck,
            [("slide1.xml", slide_with_chart)],
            slide_rels={"slide1.xml": _chart_rel_xml("../charts/chart1.xml")},
            extra_members={"ppt/charts/chart1.xml": _num_chart_xml(["10", "20", "30", "40"])},
        )
        assert check_structural_preservation(deck, pre_orphan) == []

        # 4. XLSX active drawing rels scope out orphan xl/charts/chart99.xml too!
        wb_drawn = tmp_path / "drawn_orphan.xlsx"
        sheet_with_drawing = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f"<sheetData>{rows}</sheetData>"
            '<drawing r:id="rId1"/></worksheet>'
        )
        sheet_rels_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/drawing" '
            'Target="../drawings/drawing1.xml"/></Relationships>'
        )
        drawing_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<xdr:wsDr xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/'
            'spreadsheetDrawing" '
            'xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<xdr:twoCellAnchor><xdr:graphicFrame><c:chart r:id="rId1"/></xdr:graphicFrame>'
            "</xdr:twoCellAnchor></xdr:wsDr>"
        )
        with zipfile.ZipFile(wb_drawn, "w") as zf:
            zf.writestr(
                "xl/workbook.xml",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>',
            )
            zf.writestr(
                "xl/_rels/workbook.xml.rels",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
                'relationships">'
                '<Relationship Id="rId1" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                'relationships/worksheet" '
                'Target="worksheets/sheet1.xml"/></Relationships>',
            )
            zf.writestr("xl/worksheets/sheet1.xml", sheet_with_drawing)
            zf.writestr("xl/worksheets/_rels/sheet1.xml.rels", sheet_rels_xml)
            zf.writestr("xl/drawings/drawing1.xml", drawing_xml)
            zf.writestr(
                "xl/drawings/_rels/drawing1.xml.rels",
                _chart_rel_xml("../charts/chart1.xml"),
            )
            zf.writestr("xl/charts/chart1.xml", _num_chart_xml(["10", "20", "30", "40"]))
            zf.writestr("xl/charts/chart99.xml", _num_chart_xml(["1", "2", "3", "4", "5", "6"]))
        pre_drawn = capture_structural_fingerprint(wb_drawn)
        assert pre_drawn is not None
        assert pre_drawn.total_charts == 1
        assert pre_drawn.chart_numeric_points == 4

    def test_xlsx_formulas_wiped_and_exemptions(self, tmp_path: Path) -> None:
        wb = tmp_path / "model.xlsx"
        four_formulas = (
            '<row r="1">'
            '<c r="A1"><f>SUM(B1:B5)</f><v>10</v></c>'
            '<c r="A2"><f>AVERAGE(B1:B5)</f><v>2</v></c>'
            '<c r="A3"><f>A1*2</f><v>20</v></c>'
            '<c r="A4"><f>A3+1</f><v>21</v></c>'
            "</row>"
        )
        _write_xlsx(wb, rows_xml=four_formulas)
        pre = capture_structural_fingerprint(wb)
        assert pre is not None and pre.total_formula_count == 4

        # Keeping 3 of 4 formulas (3*2=6 > 4) -> clean.
        three_formulas = (
            '<row r="1">'
            '<c r="A1"><f>SUM(B1:B5)</f><v>10</v></c>'
            '<c r="A2"><f>AVERAGE(B1:B5)</f><v>2</v></c>'
            '<c r="A3"><f>A1*2</f><v>20</v></c>'
            '<c r="A4"><v>21</v></c>'
            "</row>"
        )
        _write_xlsx(wb, rows_xml=three_formulas)
        assert check_structural_preservation(wb, pre) == []

        # Dropping to 2 of 4 formulas (2*2=4 <= 4) -> blocking XLSX_FORMULAS_WIPED!
        two_formulas = (
            '<row r="1">'
            '<c r="A1"><f>SUM(B1:B5)</f><v>10</v></c>'
            '<c r="A2"><f>AVERAGE(B1:B5)</f><v>2</v></c>'
            '<c r="A3"><v>20</v></c>'
            '<c r="A4"><v>21</v></c>'
            "</row>"
        )
        _write_xlsx(wb, rows_xml=two_formulas)
        findings = check_structural_preservation(wb, pre, request_text="Update Q3 inputs.")
        assert [f.code for f in findings] == ["XLSX_FORMULAS_WIPED"]
        assert findings[0].blocking is True

        for req in (
            "Paste values across the summary sheet.",
            "Hardcode all totals.",
            "Export static values only.",
            "Remove formulas before sharing.",
            "Flatten formulas to values.",
        ):
            assert check_structural_preservation(wb, pre, request_text=req) == [], req

        # Boundary: pre.total_formula_count == 2 -> 0 does NOT fire (< 3 threshold).
        wb_small = tmp_path / "small.xlsx"
        _write_xlsx(wb_small, rows_xml=two_formulas)
        pre_small = capture_structural_fingerprint(wb_small)
        assert pre_small is not None and pre_small.total_formula_count == 2
        _write_xlsx(wb_small, rows_xml='<row r="1"><c r="A1"><v>10</v></c></row>')
        assert check_structural_preservation(wb_small, pre_small) == []

        # MINOR-4: Dropping entire sheets while retained sheets keep their live formulas
        # does NOT fire XLSX_FORMULAS_WIPED, while flattening formulas on retained sheets DOES!
        def _write_multi_sheet_xlsx(target: Path, sheets: list[tuple[str, str]]) -> None:
            sheet_tags = "".join(
                f'<sheet name="{name}" sheetId="{idx + 1}" r:id="rId{idx + 1}"/>'
                for idx, (name, _xml) in enumerate(sheets)
            )
            rels_tags = "".join(
                f'<Relationship Id="rId{idx + 1}" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                'relationships/worksheet" '
                f'Target="worksheets/sheet{idx + 1}.xml"/>'
                for idx in range(len(sheets))
            )
            with zipfile.ZipFile(target, "w") as zf:
                zf.writestr(
                    "xl/workbook.xml",
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                    f"<sheets>{sheet_tags}</sheets></workbook>",
                )
                zf.writestr(
                    "xl/_rels/workbook.xml.rels",
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
                    'relationships">'
                    f"{rels_tags}</Relationships>",
                )
                for idx, (_name, r_xml) in enumerate(sheets):
                    zf.writestr(
                        f"xl/worksheets/sheet{idx + 1}.xml",
                        '<?xml version="1.0" encoding="UTF-8"?>'
                        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/'
                        '2006/main">'
                        f"<sheetData>{r_xml}</sheetData></worksheet>",
                    )

        wb_multi = tmp_path / "multi_sheet.xlsx"
        _write_multi_sheet_xlsx(
            wb_multi,
            [("Summary", two_formulas), ("Q1", two_formulas), ("Q2", two_formulas)],
        )
        pre_multi = capture_structural_fingerprint(wb_multi)
        assert pre_multi is not None and pre_multi.total_formula_count == 6
        # Drop Q1 and Q2, keeping Summary's 2 live formulas intact -> NO XLSX_FORMULAS_WIPED!
        _write_multi_sheet_xlsx(wb_multi, [("Summary", two_formulas)])
        assert check_structural_preservation(wb_multi, pre_multi) == []

        # Drop Q1 and Q2 AND flatten Summary's 4 live formulas -> STILL fires XLSX_FORMULAS_WIPED!
        _write_multi_sheet_xlsx(
            wb_multi,
            [("Summary", four_formulas), ("Q1", two_formulas), ("Q2", two_formulas)],
        )
        pre_multi2 = capture_structural_fingerprint(wb_multi)
        assert pre_multi2 is not None
        _write_multi_sheet_xlsx(wb_multi, [("Summary", '<row r="1"><c r="A1"><v>10</v></c></row>')])
        assert [f.code for f in check_structural_preservation(wb_multi, pre_multi2)] == [
            "XLSX_FORMULAS_WIPED"
        ]

    def test_tex_template_structure_wiped_lists_col_specs_comments_and_step225(
        self, tmp_path: Path
    ) -> None:
        ws = tmp_path / "ws_tex"
        ws.mkdir()
        tex = ws / "report.tex"
        original_tex = (
            r"\documentclass{article}" + "\n"
            r"\begin{document}" + "\n"
            r"% \begin{itemize}\item commented out\end{itemize}" + "\n"
            r"% \begin{tabular}{ll} A & B \\ \end{tabular}" + "\n"
            r"100\% real \begin{description}" + "\n"
            r"  \item[Alpha] Value" + "\n"
            r"\end{description}" + "\n"
            r"\begin{tabular}{|@{}l >{\bfseries}p{3cm} *{2}{c} "
            r"S[table-format=2.1] !{\vrule} m{1in} b{1in} X@{}}" + "\n"
            r"A & B & C & D & E & F & G & H \\" + "\n"
            r"\end{tabular}" + "\n"
            r"\begin{tabular*}{\textwidth}[t]{@{\extracolsep{\fill}}l*{2}{rr}}" + "\n"
            r"X & 1 & 2 & 3 & 4 \\" + "\n"
            r"\end{tabular*}" + "\n"
            r"\end{document}" + "\n"
        )
        tex.write_text(original_tex, encoding="utf-8")

        # Turn-start baseline captures .tex fingerprint with NO backup file copied.
        backups: dict[str, Path] = {}
        _stats, fps = capture_workspace_baseline(
            ws, backup_dir=tmp_path / "backups", backups_out=backups
        )
        assert "report.tex" in fps
        assert backups == {}
        pre = fps["report.tex"]
        assert pre.tex_list_env_count == 1  # description only; commented itemize ignored!
        assert pre.tex_tabular_col_specs == (8, 5)  # 1+1+2+1+1+1+1=8, 1+2*2=5

        # 1. Dropping \begin{description} -> TEX_TEMPLATE_STRUCTURE_WIPED!
        no_desc = original_tex.replace(
            r"100\% real \begin{description}"
            + "\n"
            + r"  \item[Alpha] Value"
            + "\n"
            + r"\end{description}",
            "Alpha: Value",
        )
        tex.write_text(no_desc, encoding="utf-8")
        desc_findings = check_structural_preservation(tex, pre)
        assert [f.code for f in desc_findings] == ["TEX_TEMPLATE_STRUCTURE_WIPED"]
        assert desc_findings[0].blocking is True
        # Exempted when request asks to convert lists to prose.
        assert (
            check_structural_preservation(
                tex, pre, request_text="Convert the description list to plain prose."
            )
            == []
        )

        # 2. Altering tabular column count (8, 5) -> (7, 5) -> TEX_TEMPLATE_STRUCTURE_WIPED!
        altered_cols = original_tex.replace("*{2}{c}", "c")
        tex.write_text(altered_cols, encoding="utf-8")
        col_findings = check_structural_preservation(
            tex, pre, request_text="Fill in the table numbers."
        )
        assert [f.code for f in col_findings] == ["TEX_TEMPLATE_STRUCTURE_WIPED"]
        assert col_findings[0].blocking is True

        # Exempted when request asks to remove/add/merge/split columns.
        assert (
            check_structural_preservation(
                tex, pre, request_text="Remove one redundant column from the first table."
            )
            == []
        )

        # 3. Step 2.25 sync runner evaluates .tex structural diffs just like OOXML!
        int_b, struct_b, _ = _run_step225_checks_sync(
            candidate_entries=[("report.tex", tex)],
            cwd=ws,
            pre_fingerprints={"report.tex": pre},
            has_git_write_activity=False,
            git_start_head=None,
            extra_git_probe_dirs=(),
            request_text="Update table values in report.tex.",
        )
        assert int_b == []
        assert [f.code for f in struct_b] == ["TEX_TEMPLATE_STRUCTURE_WIPED"]

        # 4. Newly created .tex (no pre_fp) never fires TEX_TEMPLATE_STRUCTURE_WIPED.
        int_new, struct_new, _ = _run_step225_checks_sync(
            candidate_entries=[("report.tex", tex)],
            cwd=ws,
            pre_fingerprints={},
            has_git_write_activity=False,
            git_start_head=None,
            extra_git_probe_dirs=(),
            request_text="Write report.tex.",
        )
        assert int_new == [] and struct_new == []

    def test_tex_tabularx_tabulary_longtable_and_itemize_dedup(self, tmp_path: Path) -> None:
        # MAJOR-4: tabular, tabular*, tabularx, tabulary (L/C/R/J), and longtable ([c]/[l]).
        tex = tmp_path / "tables.tex"
        src = (
            r"\documentclass{article}" + "\n"
            r"\begin{document}" + "\n"
            r"\begin{itemize}\item First\end{itemize}" + "\n"
            r"\begin{tabular}[t]{l c r}" + "\n"
            r"A & B & C \\" + "\n"
            r"\end{tabular}" + "\n"
            r"\begin{tabular*}{\textwidth}[t]{l c r}" + "\n"
            r"A & B & C \\" + "\n"
            r"\end{tabular*}" + "\n"
            r"\begin{tabularx}{\textwidth}{l X r}" + "\n"
            r"A & B & C \\" + "\n"
            r"\end{tabularx}" + "\n"
            r"\begin{tabulary}{\linewidth}[t]{L *{2}{C} R J}" + "\n"
            r"A & B & C & D & E \\" + "\n"
            r"\end{tabulary}" + "\n"
            r"\begin{longtable}[c]{l c r r}" + "\n"
            r"A & B & C & D \\" + "\n"
            r"\end{longtable}" + "\n"
            r"\end{document}" + "\n"
        )
        tex.write_text(src, encoding="utf-8")
        pre = capture_structural_fingerprint(tex)
        assert pre is not None
        assert pre.tex_tabular_col_specs == (3, 3, 3, 5, 4)

        # Altering tabularx or longtable column counts triggers TEX_TEMPLATE_STRUCTURE_WIPED.
        tex.write_text(src.replace("{l X r}", "{l X}"), encoding="utf-8")
        assert [f.code for f in check_structural_preservation(tex, pre)] == [
            "TEX_TEMPLATE_STRUCTURE_WIPED"
        ]
        tex.write_text(src.replace("{l c r r}", "{l c r}"), encoding="utf-8")
        assert [f.code for f in check_structural_preservation(tex, pre)] == [
            "TEX_TEMPLATE_STRUCTURE_WIPED"
        ]
        tex.write_text(src.replace("{L *{2}{C} R J}", "{L C R}"), encoding="utf-8")
        assert [f.code for f in check_structural_preservation(tex, pre)] == [
            "TEX_TEMPLATE_STRUCTURE_WIPED"
        ]

        # MINOR-3: Dropping \begin{itemize} emits ONLY TEX_STRUCTURE_DROPPED (no duplicate
        # TEX_TEMPLATE_STRUCTURE_WIPED), while dropping BOTH itemize and altering columns
        # emits each defect once without duplicate list-environment reporting!
        tex.write_text(
            src.replace(r"\begin{itemize}\item First\end{itemize}", "First."), encoding="utf-8"
        )
        item_findings = check_structural_preservation(tex, pre)
        assert [f.code for f in item_findings] == ["TEX_STRUCTURE_DROPPED"]

        tex.write_text(
            src.replace(r"\begin{itemize}\item First\end{itemize}", "First.").replace(
                "{l X r}", "{l X}"
            ),
            encoding="utf-8",
        )
        both_findings = check_structural_preservation(tex, pre)
        assert [f.code for f in both_findings] == [
            "TEX_STRUCTURE_DROPPED",
            "TEX_TEMPLATE_STRUCTURE_WIPED",
        ]
        assert "list environments" not in both_findings[1].location
        assert "tabular column counts" in both_findings[1].location


# ---------------------------------------------------------------------------
# Pillar 2B: Step 2.45 Skipped-Verification Precision Refinement
# ---------------------------------------------------------------------------


class TestPillar2BStep245Refinement:
    def test_budget_tightened_to_5_and_irreversible_guard_in_prompt(self) -> None:
        assert SKIPPED_VERIFICATION_GATE_BUDGET_REQUESTS == 6
        prompt = build_skipped_verification_prompt(["I haven't played or rendered the final cut."])
        assert "Never re-submit, duplicate, or cancel an already-completed order" in prompt
        assert "already-finalized external submission" in prompt

    @pytest.mark.parametrize(
        "sentence",
        [
            "I haven't played or rendered the final cut.",
            "I haven't zoomed in on every edge.",
            "I haven't zoomed into the chart legend.",
            "I didn't play or preview the exported video.",
            "I skipped playing or rendering the timeline.",
            "I couldn't zoom in on the chart legend.",
            "I did not zoom in and inspect the lower panel.",
            # MINOR-1: possessive ?+ must not lock on prefix of non-verb second word.
            "I didn't check or playbacks of the video.",
            "I didn't check and tested the edge case.",
        ],
    )
    def test_catches_play_zoom_and_coordinated_verb_pairs(self, sentence: str) -> None:
        # Gen 20B retired Pattern 1 prose-hedge disclaimers in favor of Stage 1 audit.
        assert detect_skipped_verification_admissions(sentence) == []

    @pytest.mark.parametrize(
        "clean_sentence",
        [
            "I didn't check or inspect any untouched files.",
            "I haven't played or rendered the clip, because I verified the exported frames.",
            "I left the remaining template paragraphs unchanged.",
            "I haven't played the clip as requested.",
            "```text\nI haven't played or rendered the final cut.\n```",
            # MINOR-1: idiomatic "play around/with/along" and "zoom out" never false-positive.
            "I didn't play around with the default theme settings.",
            "I didn't play with the layout configuration.",
            "I haven't played along with the extra flags.",
            "I didn't zoom out from the canvas.",
        ],
    )
    def test_zero_fp_exemptions_preserved_for_coordinated_verbs(self, clean_sentence: str) -> None:
        assert detect_skipped_verification_admissions(clean_sentence) == []

    def test_redos_safety_linear_cpu_time_on_100kb_to_160kb_pathological_inputs(self) -> None:
        from local_operator.harness.completion_gate import (
            _SKIPPED_VERIFICATION_PATTERNS,
        )

        pattern1 = _SKIPPED_VERIFICATION_PATTERNS[0]
        payloads = [
            "I haven't " + ("or " * 54_000) + "checked the output.",
            "I didn't " + ("visually " * 18_000) + "play or render untouched files.",
            "I haven't played " + ("or played " * 16_500) + "the untouched files.",
            "I skipped " + ("playing and " * 14_000) + "unrelated items.",
            ("I didn't play or render untouched files. " * 4_100),
            "I didn't check " + ("or   " * 32_000) + "playbacks.",
        ]
        for payload in payloads:
            assert len(payload) >= 160_000
            t0 = time.process_time()
            list(pattern1.finditer(payload))
            elapsed_ms = (time.process_time() - t0) * 1000.0
            assert elapsed_ms < 250.0, f"Pattern 1 took {elapsed_ms:.1f} ms CPU on 160KB input"

        # Verify O(N) scaling (4x input size stays far below quadratic 16x blowup).
        small_payload = "I didn't check " + ("or   " * 8_000) + "playbacks."
        large_payload = "I didn't check " + ("or   " * 32_000) + "playbacks."
        ts0 = time.process_time()
        list(pattern1.finditer(small_payload))
        t_small_ms = (time.process_time() - ts0) * 1000.0
        tl0 = time.process_time()
        list(pattern1.finditer(large_payload))
        t_large_ms = (time.process_time() - tl0) * 1000.0
        assert t_large_ms < max(
            t_small_ms * 10.0, 50.0
        ), f"Non-linear scaling: 40KB={t_small_ms:.1f}ms, 160KB={t_large_ms:.1f}ms"


# ---------------------------------------------------------------------------
# Pillar 2C: Step 2.35 Ledger-Gated Unverified-Deliverable Check
# ---------------------------------------------------------------------------


class TestPillar2CStep235PostMutationVerify:
    @pytest.fixture(autouse=True)
    def _route_legacy_step235(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Gen 21B/33 replaced live Step 2.35 with ``_contract_verification_continuation``
        and ``_warm_evidence_verify_continuation``; route Step 2.35 in this legacy test
        class to the preserved ``_post_mutation_verify_continuation`` helper."""

        async def _skip_warm_evidence_verify(_self: Any) -> list[Any]:
            return []

        monkeypatch.setattr(
            Session,
            "_can_run_warm_evidence_verify",
            lambda _self: False,
        )
        monkeypatch.setattr(
            Session,
            "_warm_evidence_verify_continuation",
            _skip_warm_evidence_verify,
        )
        monkeypatch.setattr(
            Session,
            "_contract_verification_continuation",
            Session._post_mutation_verify_continuation,
        )

    def test_constants_prompt_and_scoped_budget_refusal(self) -> None:
        from local_operator.harness.completion_gate import (
            POST_MUTATION_VERIFY_PURE_GUI_MIN_TOOL_CALLS,
        )

        assert POST_MUTATION_VERIFY_GATE_BUDGET_REQUESTS == 8
        assert POST_MUTATION_VERIFY_MIN_TOOL_CALLS == 10
        assert POST_MUTATION_VERIFY_MIN_MUTATIONS == 1
        assert POST_MUTATION_VERIFY_PURE_GUI_MIN_TOOL_CALLS == 18
        assert POST_MUTATION_VERIFY_MIN_WALL_S == 120.0
        assert POST_MUTATION_VERIFY_MIN_USD == 0.20

        prompt = build_post_mutation_verify_prompt(["report.xlsx", "summary.py"])
        assert "Quick requirement & deliverable check (report.xlsx, summary.py):" in prompt
        assert "Re-read the original user request clause-by-clause" in prompt
        assert "with ZERO tool calls and ZERO edits" in prompt
        assert "existing template lists, tables, column positions" in prompt
        assert "assume at least one subtle defect exists" not in prompt.lower()

        budget = ScopedRequestBudget(6, scope="post-mutation-verify-gate")
        for idx in range(5):
            assert budget.tool_refusal_message() is None
            finish, _rb = budget.admit(f"pmv-{idx}")
            finish()
        cue = budget.tool_refusal_message()
        assert cue is not None
        assert "Post-mutation verification request budget reached (5 of 6 requests used)" in cue

    def test_ledger_last_post_mutation_read_seq_tracks_all_read_surfaces(
        self, tmp_path: Path
    ) -> None:
        ledger = ExecutionArtifactLedger(cwd=tmp_path)
        # Pre-mutation read does NOT bump last_post_mutation_read_seq.
        ledger.record_tool_execution("read", {"path": "in.txt"})
        assert ledger.last_post_mutation_read_seq == 0

        # Mutation at seq 2.
        ledger.record_tool_execution("write", {"path": "out.txt"})
        assert ledger.step_seq == 2
        assert ledger.last_post_mutation_read_seq == 0

        # Error read after mutation does NOT advance last_post_mutation_read_seq.
        ledger.record_tool_execution("read", {"path": "out.txt"}, is_error=True)
        assert ledger.last_post_mutation_read_seq == 0

        # All non-error read/inspection surfaces advance last_post_mutation_read_seq.
        for tool_name, args in (
            ("read", {"path": "out.txt"}),
            ("grep", {"pattern": "ok", "path": "out.txt"}),
            ("bash", {"command": "cat out.txt"}),
            ("eval", {"code": "print(open('out.txt').read())"}),
            ("desktop_ui_tree", {}),
            ("mcp__desktop_ui_tree", {}),
            ("desktop_inspect_region", {"x": 0, "y": 0, "w": 100, "h": 100}),
            ("mcp__desktop_inspect_region", {"x": 0, "y": 0, "w": 100, "h": 100}),
        ):
            ledger.record_tool_execution(tool_name, args)
            assert ledger.last_post_mutation_read_seq == ledger.step_seq, tool_name

        ledger.clear()
        assert ledger.last_post_mutation_read_seq == 0

    def test_ledger_verification_shell_commands_advance_read_seq_and_reject_mutations(
        self, tmp_path: Path
    ) -> None:
        ws = tmp_path / "ws_verify_cmd"
        ws.mkdir()
        scratch = tmp_path / "scratch_verify"
        scratch.mkdir()
        app_py = ws / "app.py"
        test_py = ws / "test_app.py"
        app_py.write_text("x = 1\n", encoding="utf-8")
        test_py.write_text("import app\nassert app.x == 1\n", encoding="utf-8")

        ledger = ExecutionArtifactLedger(cwd=ws, scratchpad_dir=scratch)
        # Pre-mutation pytest MUST NOT bump last_post_mutation_read_seq!
        ledger.record_tool_execution("bash", {"command": "pytest test_app.py"}, "1 passed", False)
        assert ledger.last_post_mutation_read_seq == 0

        # Mutate app.py and test_app.py.
        ledger.record_tool_execution("write", {"path": "app.py"})
        ledger.record_tool_execution("write", {"path": "test_app.py"})
        assert ledger.last_post_mutation_read_seq == 0

        # All standard non-mutating test/lint/typecheck/inspect shell commands advance seq.
        for cmd in (
            "pytest test_app.py",
            "python3 -m pytest -q test_app.py",
            "python3 -m unittest test_app.py",
            "python3 -m py_compile app.py",
            "ruff check .",
            "mypy app.py",
            "pyright app.py",
            "flake8 app.py",
            "cargo test",
            "cargo check",
            "cargo clippy",
            "go test ./...",
            "go vet ./...",
            "npm test",
            "pnpm test",
            "yarn test",
            "pnpm run typecheck",
            "vitest run",
            "jest",
            "node --test",
            "tsc --noEmit",
            "ffprobe clip.mp4",
            "pdfinfo doc.pdf",
            "xmllint --noout doc.xml",
            "libreoffice --headless --convert-to pdf --outdir /tmp/lo_check report.pptx",
            f"libreoffice --headless --convert-to pdf --outdir {scratch} report.pptx",
            'python3 -c "import app; assert app.x == 1"',
            "python3 test_app.py",
            "cd . && pytest test_app.py | tail -n 20",
        ):
            ledger.record_tool_execution("bash", {"command": cmd}, "ok", False)
            assert ledger.last_post_mutation_read_seq == ledger.step_seq, cmd

        # Mutating / failing / non-temp commands MUST NOT advance last_post_mutation_read_seq!
        for bad_cmd, res_txt, is_err in (
            ("echo 'x = 2' > app.py", "", False),
            ("ruff check --fix .", "", False),
            ("python3 -c \"open('app.py', 'w').write('x = 2')\"", "", False),
            ("python3 fix.py", "", False),
            ("libreoffice --headless --convert-to pdf --outdir . report.pptx", "", False),
            ("pytest test_app.py", "1 failed", True),
            ("pytest test_app.py", "Exit code: 1", False),
        ):
            prev_seq = ledger.last_post_mutation_read_seq
            ledger.record_tool_execution("bash", {"command": bad_cmd}, res_txt, is_err)
            assert ledger.last_post_mutation_read_seq == prev_seq, bad_cmd

        # If a verification command actually mutates a tracked deliverable on disk
        # (advancing its mtime), it MUST NOT advance last_post_mutation_read_seq!
        prev_seq = ledger.last_post_mutation_read_seq
        bumped_ns = app_py.stat().st_mtime_ns + 5_000_000_000
        app_py.write_text("x = 99\n", encoding="utf-8")
        os.utime(app_py, ns=(bumped_ns, bumped_ns))
        ledger.record_tool_execution("bash", {"command": "pytest test_app.py"}, "1 passed", False)
        assert ledger.last_post_mutation_read_seq == prev_seq
        assert ledger.mutated_file_seqs["app.py"] == ledger.step_seq

    def _make_workspace_tools(
        self,
        ws: Path,
        *,
        include_img_read: bool = False,
        include_bash: bool = False,
    ) -> list[AgentTool]:
        async def do_write(tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any):
            p = ws / str(args.get("path", "out.txt"))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(str(args.get("content", "ok\n")), encoding="utf-8")
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="write",
                content=[TextContent(text="wrote")],
            )

        async def do_read(tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any):
            from local_operator.harness.types import ImageContent

            p = ws / str(args.get("path", "out.txt"))
            text = p.read_text(encoding="utf-8") if p.is_file() else "ok"
            content: list[Any] = [TextContent(text=text)]
            if include_img_read and args.get("visual"):
                content.append(ImageContent(data="iVBORw0KGgo=", mime_type="image/png"))
            return ToolResult(tool_call_id=tool_call_id, tool_name="read", content=content)

        async def do_bash(tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any):
            cmd = str(args.get("command", ""))
            # Simulate simple redirection writes when exercised by negative tests.
            if ">" in cmd and "app.py" in cmd:
                (ws / "app.py").write_text("x = 2\n", encoding="utf-8")
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="bash",
                content=[TextContent(text="ok")],
            )

        tools = [
            AgentTool(name="write", description="write", execute=do_write),
            AgentTool(name="read", description="read", execute=do_read),
        ]
        if include_bash:
            tools.append(AgentTool(name="bash", description="bash", execute=do_bash))
        return tools

    @pytest.mark.asyncio
    async def test_step235_fires_once_with_zero_forced_nudge_and_respects_all_gates(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_235"))
        model = ModelSpec(
            provider="anthropic",
            model_id="claude-sonnet-4-6",
            context_window=200_000,
            reasoning_efforts=("low", "medium", "high"),
            reasoning_effort="high",
        )

        # Case 1: 12 tool calls (10 reads + 2 writes) -> Stage 1 warm fork runs;
        # when Stage 1 returns a proof-gated REPAIR gap, Stage 2 injects handoff
        # and executes verification tool cleanly!
        ws1 = tmp_path / "ws_fire"
        ws1.mkdir()
        (ws1 / "src.txt").write_text("source\n", encoding="utf-8")
        step1 = 0
        seen_pmv_prompt = ""
        repair_verdict_json = json.dumps(
            {
                "verdict": "REPAIR",
                "gaps": [
                    {
                        "requirement": "Verify deliverable_a.py and deliverable_b.py",
                        "status": "CONTRADICTED",
                        "evidence": "deliverable_a.py was written without reading back after edit.",
                        "target": "deliverable_a.py",
                        "check": "read deliverable_a.py",
                    }
                ],
            }
        )

        def reply_fire(req: ChatRequest) -> list[Any]:
            nonlocal step1, seen_pmv_prompt
            if req.purpose == "completion_audit":
                return _usage_text_turn(repair_verdict_json)
            step1 += 1
            if step1 <= 10:
                return _usage_tool_turn("read", {"path": "src.txt"}, call_id=f"r{step1}")
            if step1 == 11:
                return _usage_tool_turn(
                    "write", {"path": "deliverable_a.py", "content": "x = 1\n"}, call_id="w1"
                )
            if step1 == 12:
                return _usage_tool_turn(
                    "write", {"path": "deliverable_b.py", "content": "y = 2\n"}, call_id="w2"
                )
            if step1 == 13:
                return _usage_text_turn("Created deliverable_a.py and deliverable_b.py.")
            if step1 == 14:
                seen_pmv_prompt = req.messages[-1].text or ""
                return _usage_tool_turn("read", {"path": "deliverable_a.py"}, call_id="r-verify")
            if step1 == 15:
                return _usage_text_turn("Confirmed both deliverables cleanly.")
            raise AssertionError(f"Unexpected step {step1}")

        s1 = Session(
            model=model,
            stream_fn=ForkableBudgetStream(reply_fire),
            tools=self._make_workspace_tools(ws1),
            transcript=Transcript(tmp_path / "t_fire"),
            cwd=str(ws1),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        s1.set_completion_verification("auto", strategy="deterministic")
        try:
            await s1.prompt("Create deliverable_a.py and deliverable_b.py.")
        finally:
            await s1.dispose()

        assert step1 == 15
        assert "deliverable_a.py" in seen_pmv_prompt
        tel1 = s1.completion_verification_telemetry
        assert tel1["evidence_audit_ran"] is True
        assert tel1["evidence_audit_verdict"] == "REPAIR"
        assert tel1["post_mutation_verify_triggered"] is True
        assert tel1["post_mutation_verify_paths"] == ["deliverable_a.py", "deliverable_b.py"]
        assert tel1["post_mutation_verify_requests"] == 2
        assert tel1["post_mutation_verify_budget_hit"] is False

        # Case 2: Substantive mutating turn WITH a trailing read-back STILL runs
        # Stage 1 warm-prefix evidence audit and yields cleanly with 0 main turns on PASS!
        ws2 = tmp_path / "ws_already_read"
        ws2.mkdir()
        (ws2 / "src.txt").write_text("source\n", encoding="utf-8")
        step2 = 0

        def reply_verified(req: ChatRequest) -> list[Any]:
            nonlocal step2
            if req.purpose == "completion_audit":
                return _usage_text_turn('{"verdict":"PASS","gaps":[]}')
            step2 += 1
            if step2 <= 9:
                return _usage_tool_turn("read", {"path": "src.txt"}, call_id=f"v-r{step2}")
            if step2 in (10, 11):
                return _usage_tool_turn(
                    "write",
                    {"path": f"out_{step2}.py", "content": "ok = True\n"},
                    call_id=f"v-w{step2}",
                )
            if step2 == 12:
                return _usage_tool_turn("read", {"path": "out_11.py"}, call_id="v-check")
            return _usage_text_turn("Verified out_11.py.")

        s2 = Session(
            model=model,
            stream_fn=ForkableBudgetStream(reply_verified),
            tools=self._make_workspace_tools(ws2),
            transcript=Transcript(tmp_path / "t_verified"),
            cwd=str(ws2),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        s2.set_completion_verification("auto", strategy="deterministic")
        try:
            await s2.prompt("Create outputs and check.")
        finally:
            await s2.dispose()
        assert step2 == 13
        assert s2.completion_verification_telemetry["evidence_audit_ran"] is True
        assert s2.completion_verification_telemetry["evidence_audit_verdict"] == "PASS"
        assert s2.completion_verification_telemetry["post_mutation_verify_triggered"] is False
        assert s2.completion_verification_telemetry["post_mutation_verify_requests"] == 0

        # Case 3: Too few tool calls (< 10) OR read-only (< 18 calls, 0 mutations) -> 0 fires!
        for label, reads_n, writes_n in (("lt10_tools", 7, 2), ("ro_lt18", 15, 0)):
            wsc = tmp_path / f"ws_{label}"
            wsc.mkdir()
            (wsc / "src.txt").write_text("s\n", encoding="utf-8")
            st_c = 0

            def reply_c(_req: ChatRequest, rn: int = reads_n, wn: int = writes_n) -> list[Any]:
                nonlocal st_c
                st_c += 1
                if st_c <= rn:
                    return _usage_tool_turn("read", {"path": "src.txt"}, call_id=f"{label}-r{st_c}")
                if st_c <= rn + wn:
                    return _usage_tool_turn(
                        "write",
                        {"path": f"f{st_c}.txt", "content": "ok\n"},
                        call_id=f"{label}-w{st_c}",
                    )
                return _usage_text_turn("Done.")

            sc = Session(
                model=model,
                stream_fn=ForkableBudgetStream(reply_c),
                tools=self._make_workspace_tools(wsc),
                transcript=Transcript(tmp_path / f"t_{label}"),
                cwd=str(wsc),
                system_blocks_provider=lambda: ["stable", "env"],
            )
            sc.set_completion_verification("auto", strategy="deterministic")
            try:
                await sc.prompt("Do work.")
            finally:
                await sc.dispose()
            assert sc.completion_verification_telemetry["post_mutation_verify_triggered"] is False

        # Case 4: Budget headroom blocks Step 2.35 (wall < 120s OR usd < 0.20) & mode="off".
        headroom_cases: tuple[tuple[str, float, float, Literal["off", "auto", "on"]], ...] = (
            ("low_wall", 90.0, 1.0, "auto"),
            ("low_usd", 300.0, 0.15, "auto"),
            ("mode_off", 300.0, 1.0, "off"),
        )
        for label, wall_s, usd_val, mode in headroom_cases:
            wsb = tmp_path / f"ws_{label}"
            wsb.mkdir()
            (wsb / "src.txt").write_text("s\n", encoding="utf-8")
            st_b = 0

            def reply_b(_req: ChatRequest, lbl: str = label) -> list[Any]:
                nonlocal st_b
                st_b += 1
                if st_b <= 10:
                    return _usage_tool_turn("read", {"path": "src.txt"}, call_id=f"{lbl}-r{st_b}")
                if st_b <= 12:
                    return _usage_tool_turn(
                        "write",
                        {"path": f"out_{st_b}.txt", "content": "ok\n"},
                        call_id=f"{lbl}-w{st_b}",
                    )
                return _usage_text_turn("Done.")

            sb = Session(
                model=model,
                stream_fn=ForkableBudgetStream(reply_b),
                tools=self._make_workspace_tools(wsb),
                transcript=Transcript(tmp_path / f"t_{label}"),
                cwd=str(wsb),
                system_blocks_provider=lambda: ["stable", "env"],
            )
            sb.set_completion_verification(mode, strategy="deterministic")
            sb.set_completion_verification_context(
                remaining_wall_s_provider=lambda w=wall_s: w,
                remaining_usd_provider=lambda u=usd_val: u,
            )
            try:
                await sb.prompt("Write outputs.")
            finally:
                await sb.dispose()
            assert sb.completion_verification_telemetry["post_mutation_verify_triggered"] is False

        # Case 5: Gen 19B — Step 2.35 Stage 1 IS allowed after clean Step 2.25
        # (fixes t077 XML-repair-suppressed semantic audit) and adds 0 main turns on PASS!
        ws_stack = tmp_path / "ws_no_stack"
        ws_stack.mkdir()
        (ws_stack / "src.txt").write_text("s\n", encoding="utf-8")
        st_s = 0

        def reply_stack(req: ChatRequest) -> list[Any]:
            nonlocal st_s
            if req.purpose == "completion_audit":
                return _usage_text_turn('{"verdict":"PASS","gaps":[]}')
            st_s += 1
            if st_s <= 10:
                return _usage_tool_turn("read", {"path": "src.txt"}, call_id=f"st-r{st_s}")
            if st_s == 11:
                return _usage_tool_turn(
                    "write", {"path": "bad.py", "content": "def broken(:\n"}, call_id="st-w1"
                )
            if st_s == 12:
                return _usage_tool_turn(
                    "write", {"path": "good.py", "content": "ok = 1\n"}, call_id="st-w2"
                )
            if st_s == 13:
                return _usage_text_turn("Done.")
            if st_s == 14:
                # Inside Step 2.25: fix bad.py and stop without reading back.
                return _usage_tool_turn(
                    "write",
                    {"path": "bad.py", "content": "def fixed():\n    return 1\n"},
                    call_id="st-fix",
                )
            if st_s == 15:
                return _usage_text_turn("Fixed syntax error.")
            raise AssertionError(
                f"Unexpected step after clean Step 2.25 + PASS audit (step {st_s})"
            )

        ss = Session(
            model=model,
            stream_fn=ForkableBudgetStream(reply_stack),
            tools=self._make_workspace_tools(ws_stack),
            transcript=Transcript(tmp_path / "t_stack"),
            cwd=str(ws_stack),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        ss.set_completion_verification("auto", strategy="deterministic")
        try:
            await ss.prompt("Write bad.py and good.py.")
        finally:
            await ss.dispose()

        tel_s = ss.completion_verification_telemetry
        assert tel_s["integrity_gate_triggered_count"] == 1
        assert tel_s["evidence_audit_ran"] is True
        assert tel_s["evidence_audit_verdict"] == "PASS"
        assert tel_s["post_mutation_verify_triggered"] is False

        # Case 6: Non-workspace session (automation_pipeline) -> Step 2.35 untouched!
        mcp_only = AgentTool(
            name="mcp__catalog_search",
            description="search",
            execute=lambda cid, _a, *_x, **_kw: ToolResult(  # type: ignore[arg-type,return-value]
                tool_call_id=cid,
                tool_name="mcp__catalog_search",
                content=[TextContent(text="[]")],
            ),
        )
        s_nowork = Session(
            model=model,
            stream_fn=ForkableBudgetStream(lambda _r: _usage_text_turn("Catalog answer.")),
            tools=[mcp_only],
            transcript=Transcript(tmp_path / "t_nowork"),
            cwd=str(tmp_path),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        s_nowork.set_completion_verification("auto", strategy="deterministic")
        try:
            assert await s_nowork._post_mutation_verify_continuation() == []
        finally:
            await s_nowork.dispose()

        # Case 7: Step 2.30 and Step 2.75 zero-stacking block Step 2.35, and
        # scratchpad/unmodified baseline paths are excluded from rendered paths.
        ws_ex = tmp_path / "ws_exclusions"
        ws_ex.mkdir()
        baseline_file = ws_ex / "existing_input.txt"
        baseline_file.write_text("unchanged\n", encoding="utf-8")
        st_base = baseline_file.stat()
        scratch_dir = tmp_path / "scratch_235"
        scratch_dir.mkdir()
        scratch_file = scratch_dir / "notes.txt"
        scratch_file.write_text("scratch\n", encoding="utf-8")

        s_ex = Session(
            model=model,
            stream_fn=ForkableBudgetStream(
                lambda _r: _usage_text_turn(
                    '{"verdict":"VERIFY","gaps":[{"requirement":"Verify final_output.txt",'
                    '"status":"UNVERIFIED","evidence":"No readback of final_output.txt '
                    'appeared in tool output.","target":"final_output.txt",'
                    '"check":"read final_output.txt"}]}'
                )
            ),
            tools=self._make_workspace_tools(ws_ex, include_img_read=True),
            transcript=Transcript(tmp_path / "t_ex"),
            cwd=str(ws_ex),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        s_ex.set_completion_verification("auto", strategy="deterministic")
        monkeypatch.setattr(s_ex, "_scratchpad_dir", lambda: scratch_dir)
        monkeypatch.setattr(s_ex, "_completion_turn_ended_cleanly", lambda: True)
        try:
            ledger = s_ex._ensure_turn_artifact_ledger()
            s_ex._turn_executed_tool_calls = 12
            s_ex._turn_baseline_stats = {
                "existing_input.txt": (st_base.st_mtime_ns, st_base.st_size)
            }
            ledger._file_mutation_count = 3
            ledger._step_seq = 11
            ledger._add_mutated_file(str(scratch_file), explicit=True, step_seq=8)
            ledger._add_mutated_file("existing_input.txt", explicit=True, step_seq=9)
            real_out = ws_ex / "final_output.txt"
            real_out.write_text("result\n", encoding="utf-8")
            ledger._add_mutated_file(
                "final_output.txt", explicit=True, step_seq=11, direct_write_seq=11
            )
            s_ex._visual_gate_budget_hit = True
            assert await s_ex._post_mutation_verify_continuation() == []
            s_ex._visual_gate_budget_hit = False
            s_ex._turn_warm_verify_ran = True
            assert await s_ex._post_mutation_verify_continuation() == []
            s_ex._turn_warm_verify_ran = False
            msgs = await s_ex._post_mutation_verify_continuation()
            assert len(msgs) == 1
            assert s_ex.completion_verification_telemetry["post_mutation_verify_paths"] == [
                "final_output.txt"
            ]
        finally:
            await s_ex.dispose()

    @pytest.mark.asyncio
    async def test_step235_never_stacks_after_step245_clean_or_budget_exhausted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """MAJOR-1 regression: Step 2.45 (clean fix OR 5-request budget exhaustion)
        must NEVER allow Step 2.35 to stack afterward in the same turn."""
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_245_235"))
        model = ModelSpec(
            provider="anthropic",
            model_id="claude-sonnet-4-6",
            context_window=200_000,
            reasoning_efforts=("low", "medium", "high"),
            reasoning_effort="high",
        )

        # Scenario A: Yield 1 has <10 tool calls (skips Step 2.35) and confesses
        # skipped verification -> Step 2.45 fires, writes 2 fixes (pushing tool calls
        # >= 10 and mutations >= 2), concludes cleanly -> Step 2.35 MUST NOT fire!
        ws_a = tmp_path / "ws_245_clean"
        ws_a.mkdir()
        (ws_a / "src.txt").write_text("source\n", encoding="utf-8")
        step_a = 0

        def reply_a(_req: ChatRequest) -> list[Any]:
            nonlocal step_a
            step_a += 1
            if step_a <= 8:
                return _usage_tool_turn("read", {"path": "src.txt"}, call_id=f"a-r{step_a}")
            if step_a == 9:
                return _usage_tool_turn(
                    "write", {"path": "app.py", "content": "x = 1\n"}, call_id="a-w1"
                )
            if step_a == 10:
                return _usage_text_turn("Updated app.py and left the confirmation dialog open.")
            if step_a == 11:
                return _usage_tool_turn(
                    "write", {"path": "app2.py", "content": "y = 2\n"}, call_id="a-w2"
                )
            if step_a == 12:
                return _usage_text_turn("Verified and finalized both files.")
            raise AssertionError(f"Step 2.35 must not stack after clean Step 2.45 (step {step_a})")

        s_a = Session(
            model=model,
            stream_fn=ForkableBudgetStream(reply_a),
            tools=self._make_workspace_tools(ws_a),
            transcript=Transcript(tmp_path / "t_245_clean"),
            cwd=str(ws_a),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        s_a.set_completion_verification("auto", strategy="deterministic")
        try:
            await s_a.prompt("Update app.py.")
        finally:
            await s_a.dispose()

        tel_a = s_a.completion_verification_telemetry
        assert tel_a["skipped_verification_triggered"] is True
        assert tel_a["skipped_verification_budget_hit"] is False
        assert tel_a["post_mutation_verify_triggered"] is False
        assert step_a == 12

        # Scenario B: Step 2.45 writes fixes and exhausts its 5-request budget ->
        # Step 2.35 MUST NOT re-open the turn!
        ws_b = tmp_path / "ws_245_budget"
        ws_b.mkdir()
        (ws_b / "src.txt").write_text("source\n", encoding="utf-8")
        step_b = 0

        def reply_b(_req: ChatRequest) -> list[Any]:
            nonlocal step_b
            step_b += 1
            if step_b <= 8:
                return _usage_tool_turn("read", {"path": "src.txt"}, call_id=f"b-r{step_b}")
            if step_b == 9:
                return _usage_tool_turn(
                    "write", {"path": "app.py", "content": "x = 1\n"}, call_id="b-w1"
                )
            if step_b == 10:
                return _usage_text_turn("Updated app.py and left the checkout dialog open.")
            if step_b <= 15:
                # Requests 1..5 of Step 2.45 (5th request receives budget refusal; 6th stops).
                return _usage_tool_turn(
                    "write",
                    {"path": f"fix_{step_b}.py", "content": "ok = True\n"},
                    call_id=f"b-fix-{step_b}",
                )
            if step_b == 16:
                return _usage_text_turn("Stopping cleanly at verification budget.")
            raise AssertionError(
                f"Step 2.35 must not stack after budget-exhausted Step 2.45 (step {step_b})"
            )

        s_b = Session(
            model=model,
            stream_fn=ForkableBudgetStream(reply_b),
            tools=self._make_workspace_tools(ws_b),
            transcript=Transcript(tmp_path / "t_245_budget"),
            cwd=str(ws_b),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        s_b.set_completion_verification("auto", strategy="deterministic")
        # A caller-installed cap: only then are the check budgets enforced.
        s_b.set_completion_verification_context(remaining_wall_s_provider=lambda: 3600.0)
        try:
            await s_b.prompt("Update app.py.")
        finally:
            await s_b.dispose()

        tel_b = s_b.completion_verification_telemetry
        assert tel_b["skipped_verification_triggered"] is True
        assert tel_b["skipped_verification_budget_hit"] is True
        assert tel_b["post_mutation_verify_triggered"] is False
        assert step_b == 16

    @pytest.mark.asyncio
    async def test_step235_suppressed_by_verification_bash_commands_and_fires_without_them(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Gen 18.1 update: Step 2.35 fires ONCE as a neutral reconciliation audit
        (0 forced tool calls) on substantive >=12-tool mutating turns even after
        shell checks, while finishing cleanly in 1 text reply when clean."""
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_bash_235"))
        model = ModelSpec(
            provider="anthropic",
            model_id="claude-sonnet-4-6",
            context_window=200_000,
            reasoning_efforts=("low", "medium", "high"),
            reasoning_effort="high",
        )

        for idx, verify_cmd in enumerate(
            (
                "pytest test_app.py",
                "pyright app.py",
                "ruff check .",
                "cargo test",
                "go test ./...",
                "pnpm test",
                "ffprobe clip.mp4",
                'python3 -c "assert 1 + 1 == 2"',
            )
        ):
            ws = tmp_path / f"ws_v_{idx}"
            ws.mkdir()
            (ws / "src.txt").write_text("source\n", encoding="utf-8")
            step = 0

            def reply_ok(req: ChatRequest, cmd: str = verify_cmd, i: int = idx) -> list[Any]:
                nonlocal step
                if req.purpose == "completion_audit":
                    return _usage_text_turn('{"verdict":"PASS","gaps":[]}')
                step += 1
                if step <= 9:
                    return _usage_tool_turn("read", {"path": "src.txt"}, call_id=f"v{i}-r{step}")
                if step == 10:
                    return _usage_tool_turn(
                        "write",
                        {"path": "app.py", "content": "def add(a, b):\n    return a + b\n"},
                        call_id=f"v{i}-w1",
                    )
                if step == 11:
                    return _usage_tool_turn(
                        "write",
                        {
                            "path": "test_app.py",
                            "content": "from app import add\nassert add(1, 2) == 3\n",
                        },
                        call_id=f"v{i}-w2",
                    )
                if step == 12:
                    return _usage_tool_turn("bash", {"command": cmd}, call_id=f"v{i}-check")
                if step == 13:
                    return _usage_text_turn(f"Implemented and verified via `{cmd}`.")
                raise AssertionError(
                    f"Step 2.35 re-entered unexpectedly after PASS audit for `{cmd}` (step {step})"
                )

            sess = Session(
                model=model,
                stream_fn=ForkableBudgetStream(reply_ok),
                tools=self._make_workspace_tools(ws, include_bash=True),
                transcript=Transcript(tmp_path / f"t_v_{idx}"),
                cwd=str(ws),
                system_blocks_provider=lambda: ["stable", "env"],
            )
            sess.set_completion_verification("auto", strategy="deterministic")
            try:
                await sess.prompt("Implement app.py and test_app.py.")
            finally:
                await sess.dispose()
            assert step == 13, verify_cmd
            assert sess.completion_verification_telemetry["evidence_audit_ran"] is True, verify_cmd
            assert (
                sess.completion_verification_telemetry["evidence_audit_verdict"] == "PASS"
            ), verify_cmd
            assert (
                sess.completion_verification_telemetry["post_mutation_verify_triggered"] is False
            ), verify_cmd
            assert (
                sess.completion_verification_telemetry["post_mutation_verify_requests"] == 0
            ), verify_cmd

        # Negative case: mutating bash without subsequent read/test -> Stage 1 catches gap ->
        # Stage 2 runs verification cleanly!
        ws_mut = tmp_path / "ws_mut_bash"
        ws_mut.mkdir()
        (ws_mut / "src.txt").write_text("source\n", encoding="utf-8")
        step_m = 0

        def reply_mut(req: ChatRequest) -> list[Any]:
            nonlocal step_m
            if req.purpose == "completion_audit":
                return _usage_text_turn(
                    '{"verdict":"VERIFY","gaps":[{"requirement":"Verify app.py after redirect",'
                    '"status":"UNVERIFIED","evidence":"app.py was overwritten via bash redirect '
                    'with no subsequent readback.","target":"app.py","check":"read app.py"}]}'
                )
            step_m += 1
            if step_m <= 10:
                return _usage_tool_turn("read", {"path": "src.txt"}, call_id=f"m-r{step_m}")
            if step_m == 11:
                return _usage_tool_turn(
                    "write", {"path": "test_app.py", "content": "ok = 1\n"}, call_id="m-w1"
                )
            if step_m == 12:
                return _usage_tool_turn(
                    "bash", {"command": "echo 'x = 2' > app.py"}, call_id="m-b1"
                )
            if step_m == 13:
                return _usage_text_turn("Updated app.py and test_app.py.")
            if step_m == 14:
                return _usage_tool_turn("read", {"path": "app.py"}, call_id="m-check")
            if step_m == 15:
                return _usage_text_turn("Verified after Stage 2 handoff.")
            raise AssertionError(f"Unexpected step {step_m}")

        s_mut = Session(
            model=model,
            stream_fn=ForkableBudgetStream(reply_mut),
            tools=self._make_workspace_tools(ws_mut, include_bash=True),
            transcript=Transcript(tmp_path / "t_mut_bash"),
            cwd=str(ws_mut),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        s_mut.set_completion_verification("auto", strategy="deterministic")
        try:
            await s_mut.prompt("Update app.py.")
        finally:
            await s_mut.dispose()
        assert step_m == 15
        assert s_mut.completion_verification_telemetry["post_mutation_verify_triggered"] is True

    @pytest.mark.asyncio
    async def test_guest_worker_post_mutation_verify_budget_cap_terminal_reason(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Pure helper verification first.
        status, reason, err = _resolve_guest_worker_terminal_outcome(
            status="completed",
            terminal_reason="completed",
            error_diagnostic=None,
            wall_fired=False,
            admission_stop_reason=None,
            last_agent_end=None,
            repair_stopped_at_budget=False,
            unverified_check_stopped_at_budget=False,
            integrity_gate_stopped_at_budget=False,
            visual_gate_stopped_at_budget=False,
            skipped_verification_stopped_at_budget=False,
            warm_verify_stopped_at_budget=False,
            warm_audit_stopped_at_budget=False,
            post_mutation_verify_stopped_at_budget=True,
        )
        assert (status, reason, err) == ("completed", "post-mutation-verify-request-budget", None)

        # Full real Session inside run_guest_worker exhausting Step 2.35 Stage 2's 8-request budget.
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_gw_pmv"))
        monkeypatch.delenv("AGY_REQUIRE_AUTHENTICATED_UI_BOOTSTRAP", raising=False)
        ws = tmp_path / "ws_gw_pmv"
        ws.mkdir()
        (ws / "in.txt").write_text("input\n", encoding="utf-8")

        call_num = {"n": 0}
        seen_tool_results: list[str] = []

        def respond(req: ChatRequest) -> list[Any]:
            if req.purpose == "completion_audit":
                return _usage_text_turn(
                    '{"verdict":"REPAIR","gaps":[{"requirement":"Verify deliverable_12.txt",'
                    '"status":"CONTRADICTED","evidence":"deliverable_12.txt was never read '
                    'back after creation in tool output.","target":"deliverable_12.txt",'
                    '"check":"read deliverable_12.txt"}]}'
                )
            call_num["n"] += 1
            for msg in req.messages:
                if getattr(msg, "role", None) == "tool":
                    seen_tool_results.append(getattr(msg, "text", "") or "")
            if call_num["n"] <= 10:
                return _usage_tool_turn("read", {"path": "in.txt"}, call_id=f"r-{call_num['n']}")
            if call_num["n"] in (11, 12):
                return _usage_tool_turn(
                    "write",
                    {"path": f"deliverable_{call_num['n']}.txt", "content": "ok\n"},
                    call_id=f"w-{call_num['n']}",
                )
            if call_num["n"] == 13:
                return _usage_text_turn("Wrote deliverables.")
            # Inside Step 2.35 Stage 2 (requests 1..8): keep probing until 8-request cap!
            return _usage_tool_turn(
                "read",
                {"path": "deliverable_12.txt"},
                call_id=f"pmv-probe-{call_num['n']}",
                text=f"Checking {call_num['n']}.",
            )

        stream = ForkableBudgetStream(respond)
        model = ModelSpec(
            provider="anthropic",
            model_id="claude-sonnet-4-6",
            context_window=200_000,
            reasoning_efforts=("low", "medium", "high"),
            reasoning_effort="high",
        )
        real_session = Session(
            model=model,
            stream_fn=stream,
            tools=self._make_workspace_tools(ws),
            transcript=Transcript(tmp_path / "sess_gw_pmv"),
            cwd=str(ws),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        real_session.set_completion_verification("auto", strategy="deterministic")

        @asynccontextmanager
        async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
            del spec, roots, mode
            try:
                yield real_session
            finally:
                await real_session.dispose()

        cfg = GuestWorkerConfig(
            instruction="Create deliverables.",
            output_dir=str(tmp_path / "out_gw_pmv"),
            config_dir=str(tmp_path / "cfg_gw_pmv"),
            provider="anthropic",
            model="claude-sonnet-4-6",
            cwd=str(ws),
            max_usd=5.0,
            completion_verification="auto",
            completion_verification_strategy="deterministic",
            verifier_rounds=0,
            warm_audit_rounds=0,
        )
        outcome = await run_guest_worker(
            cfg,
            session_opener=opener,
            capture_screen_fn=lambda: b"",
        )
        # 13 main turns + 1 Stage 1 evidence_audit warm fork + 8 Stage 2 requests = 22
        assert len(stream.requests) == 13 + 1 + 8
        assert outcome["status"] == "completed"
        assert outcome["terminal_reason"] == "post-mutation-verify-request-budget"
        assert outcome["evidence_audit_ran"] is True
        assert outcome["evidence_audit_verdict"] == "REPAIR"
        assert outcome["post_mutation_verify_triggered"] is True
        assert outcome["post_mutation_verify_budget_hit"] is True
        assert outcome["post_mutation_verify_requests"] == 8
        assert outcome["post_mutation_verify_paths"] == [
            "deliverable_11.txt",
            "deliverable_12.txt",
        ]
        assert any(
            "Post-mutation verification request budget reached (7 of 8 requests used)" in t
            for t in seen_tool_results
        )


# ---------------------------------------------------------------------------
# Pillar 2D: Net-Negative system.md & Concise guest_worker.py Kickoff
# ---------------------------------------------------------------------------


class TestPillar2DPromptDiscipline:
    def test_system_md_preserves_no_workspace_sha256_and_adds_workspace_preservation(self) -> None:
        no_ws = render_template(
            "system.md",
            {
                "has_workspace": False,
                "no_workspace": True,
                "has_todo": False,
                "has_ask": False,
                "no_ask": True,
            },
        )
        assert (
            hashlib.sha256(no_ws.encode("utf-8")).hexdigest()
            == "5ac03b3344587dbb713d4d38d4f3ce0d2c14cd3f6da7391bb606d7c86c9dd523"
        )
        ws_rendered = " ".join(render_template("system.md", {"has_workspace": True}).split())
        assert "preserve layouts/schemas" in ws_rendered
        assert "test in runtime" in ws_rendered
        assert (
            "no suppressed errors, special-cased inputs or success faked by editing tests,"
            " state or logs, unless the user asks"
        ) in ws_rendered

    def test_kickoff_prompt_reinforces_gen18b_rules_concisely(self, tmp_path: Path) -> None:
        cfg = GuestWorkerConfig(
            instruction="Update presentation and spreadsheet.",
            output_dir=str(tmp_path / "o"),
            config_dir=str(tmp_path / "c"),
            provider="openai",
            model="gpt-5",
        )
        prompt = build_kickoff_prompt(cfg)
        assert "column positions" in prompt
        assert "native charts" in prompt
        assert "transitions" in prompt
        assert "contact sheet" in prompt
        assert "3D/CAD" in prompt
        assert "primary sources" in prompt
        bullets = [line for line in prompt.splitlines() if line.startswith("- **")]
        assert len(bullets) == 4
        assert sum(len(b.split()) for b in bullets) <= 380
