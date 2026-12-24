"""Real-path tests for pure-stdlib artifact integrity validation and OOXML/ICS extractors."""

from __future__ import annotations

import zipfile
from collections.abc import Mapping
from pathlib import Path

from pypdf import PdfWriter

from local_operator.harness.artifact_integrity import (
    OOXML_MAX_ENTRIES,
    OoxmlSafetyError,
    StructuralFingerprint,
    capture_structural_fingerprint,
    check_artifact_integrity,
    check_artifacts_batch,
    check_git_tracked_credentials,
    check_orphan_deliverable_renames,
    check_structural_preservation,
    check_text_for_credential_leaks,
    check_text_syntax,
    check_xlsx_formula_cache,
    format_libreoffice_recalc_hint,
    inspect_docx,
    inspect_ics,
    inspect_pptx,
    inspect_xlsx,
    safe_parse_xml_bytes,
    xlsx_has_charts,
)

# ---------------------------------------------------------------------------
# Helpers that build real OOXML ZIP/XML and PDF files on disk
# ---------------------------------------------------------------------------


def _write_zip(
    path: Path,
    members: Mapping[str, bytes | str],
    *,
    compress: int = zipfile.ZIP_DEFLATED,
) -> Path:
    with zipfile.ZipFile(path, "w", compression=compress) as zf:
        for name, data in members.items():
            raw = data.encode("utf-8") if isinstance(data, str) else data
            zf.writestr(name, raw)
    return path


def _make_xlsx(
    path: Path,
    *,
    sheets: list[tuple[str, str]],
    shared_strings: list[str] | None = None,
    charts: dict[str, str] | None = None,
) -> Path:
    sheet_tags = "\n".join(
        f'<sheet name="{name}" sheetId="{idx}" r:id="rId{idx}"/>'
        for idx, (name, _xml) in enumerate(sheets, start=1)
    )
    rel_tags = "\n".join(
        f'<Relationship Id="rId{idx}" '
        f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        f'Target="worksheets/sheet{idx}.xml"/>'
        for idx in range(1, len(sheets) + 1)
    )
    members: dict[str, bytes | str] = {
        "[Content_Types].xml": (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>'
        ),
        "xl/workbook.xml": (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f"<sheets>{sheet_tags}</sheets></workbook>"
        ),
        "xl/_rels/workbook.xml.rels": (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f"{rel_tags}</Relationships>"
        ),
    }
    for idx, (_name, sheet_xml) in enumerate(sheets, start=1):
        members[f"xl/worksheets/sheet{idx}.xml"] = sheet_xml
    if shared_strings is not None:
        si_tags = "".join(f"<si><t>{s}</t></si>" for s in shared_strings)
        members["xl/sharedStrings.xml"] = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f"{si_tags}</sst>"
        )
    if charts:
        for chart_name, chart_xml in charts.items():
            members[chart_name] = chart_xml
    return _write_zip(path, members)


def _pptx_shape(
    text: str,
    *,
    x: int = 914400,
    y: int = 914400,
    cx: int = 4000000,
    cy: int = 1000000,
    ph_type: str | None = None,
) -> str:
    ph_xml = f'<p:ph type="{ph_type}"/>' if ph_type else ""
    paras = "".join(f"<a:p><a:r><a:t>{line}</a:t></a:r></a:p>" for line in text.split("\n"))
    return (
        "<p:sp>"
        f'<p:nvSpPr><p:cNvPr id="2" name="Box"/><p:cNvSpPr/><p:nvPr>{ph_xml}</p:nvPr></p:nvSpPr>'
        "<p:spPr>"
        f'<a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        "</p:spPr>"
        f"<p:txBody><a:bodyPr/><a:lstStyle/>{paras}</p:txBody>"
        "</p:sp>"
    )


def _make_pptx(
    path: Path,
    *,
    slide_files: dict[str, str],
    slide_order: list[str],
    slide_rels: dict[str, str] | None = None,
    extra_members: dict[str, bytes | str] | None = None,
    sld_cx: int = 12192000,
    sld_cy: int = 6858000,
) -> Path:
    sld_ids = "\n".join(
        f'<p:sldId id="{256 + i}" r:id="rId{i}"/>' for i in range(1, len(slide_order) + 1)
    )
    pres_rels = "\n".join(
        f'<Relationship Id="rId{i}" '
        f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
        f'Target="slides/{fname}"/>'
        for i, fname in enumerate(slide_order, start=1)
    )
    members: dict[str, bytes | str] = {
        "ppt/presentation.xml": (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f"<p:sldIdLst>{sld_ids}</p:sldIdLst>"
            f'<p:sldSz cx="{sld_cx}" cy="{sld_cy}"/>'
            "</p:presentation>"
        ),
        "ppt/_rels/presentation.xml.rels": (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f"{pres_rels}</Relationships>"
        ),
    }
    for fname, body_xml in slide_files.items():
        members[f"ppt/slides/{fname}"] = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            f"<p:cSld><p:spTree>{body_xml}</p:spTree></p:cSld></p:sld>"
        )
    if slide_rels:
        for fname, rel_xml in slide_rels.items():
            members[f"ppt/slides/_rels/{fname}.rels"] = rel_xml
    if extra_members:
        members.update(extra_members)
    return _write_zip(path, members)


def _make_docx(
    path: Path,
    *,
    body_xml: str,
    rels_xml: str | None = None,
    extra_members: dict[str, bytes | str] | None = None,
) -> Path:
    members: dict[str, bytes | str] = {
        "word/document.xml": (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            f"<w:body>{body_xml}</w:body></w:document>"
        )
    }
    if rels_xml is not None:
        members["word/_rels/document.xml.rels"] = rels_xml
    if extra_members:
        members.update(extra_members)
    return _write_zip(path, members)


# ---------------------------------------------------------------------------
# LibreOffice recalc hint & XLSX tests
# ---------------------------------------------------------------------------


def test_format_libreoffice_recalc_hint_quotes_spaces_and_isolates_profile() -> None:
    hint = format_libreoffice_recalc_hint("/tmp/Q4 Financial Model.xlsx")
    assert '-env:UserInstallation=file://"$tmpdir/prof"' in hint
    assert "'/tmp/Q4 Financial Model.xlsx'" in hint
    assert "--convert-to xlsx" in hint
    assert "mv -- \"$tmpdir\"/'Q4 Financial Model.xlsx' '/tmp/Q4 Financial Model.xlsx'" in hint
    assert 'rm -rf "$tmpdir"' in hint


def test_format_libreoffice_recalc_hint_uppercase_xlsx_xlsm_and_metachars() -> None:
    upper = format_libreoffice_recalc_hint("/tmp/Report.XLSX")
    assert "--convert-to xlsx" in upper
    assert 'mv -- "$tmpdir"/Report.xlsx /tmp/Report.XLSX' in upper

    xlsm = format_libreoffice_recalc_hint("/tmp/my macros.xlsm")
    assert "--convert-to 'xlsm:Calc MS Excel 2007 VBA XML'" in xlsm
    assert "mv -- \"$tmpdir\"/'my macros.xlsm' '/tmp/my macros.xlsm'" in xlsm

    upper_xlsm = format_libreoffice_recalc_hint("/tmp/Budget.XLSM")
    assert "--convert-to 'xlsm:Calc MS Excel 2007 VBA XML'" in upper_xlsm
    assert 'mv -- "$tmpdir"/Budget.xlsm /tmp/Budget.XLSM' in upper_xlsm

    tricky = format_libreoffice_recalc_hint("/tmp/-$HOME `id` O'Brien.xlsm")
    assert "--convert-to 'xlsm:Calc MS Excel 2007 VBA XML'" in tricky
    assert 'mv -- "$tmpdir"/' in tricky
    # Must remain single-quoted so neither $HOME nor `id` can expand.
    assert "$(basename" not in tricky
    assert '"$HOME"' not in tricky


def test_xlsx_clean_cached_formulas_and_populated_chart_have_zero_findings(tmp_path: Path) -> None:
    sheet_xml = (
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
        '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>10</v></c></row>'
        '<row r="3"><c r="A3" t="s"><v>3</v></c><c r="B3"><v>20</v></c></row>'
        '<row r="4"><c r="A4" t="s"><v>4</v></c>'
        '<c r="B4"><f>SUM(B2:B3)</f><v>30</v></c>'
        '<c r="C4" t="str"><f>IF(B4=0,"","")</f><v/></c></row>'
        "</sheetData></worksheet>"
    )
    chart_xml = (
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        "<c:chart><c:plotArea><c:barChart><c:ser><c:val><c:numRef>"
        "<c:f>Summary!$B$2:$B$3</c:f>"
        '<c:numCache><c:ptCount val="2"/><c:pt idx="0"><c:v>10</c:v></c:pt></c:numCache>'
        "</c:numRef></c:val></c:ser></c:barChart></c:plotArea></c:chart></c:chartSpace>"
    )
    wb = _make_xlsx(
        tmp_path / "clean.xlsx",
        sheets=[("Summary", sheet_xml)],
        shared_strings=["Item", "Amount", "Alpha", "Beta", "Total"],
        charts={"xl/charts/chart1.xml": chart_xml},
    )

    assert xlsx_has_charts(wb) is True
    assert check_artifact_integrity(wb) == []
    insp = inspect_xlsx(wb)
    assert len(insp.sheets) == 1
    assert insp.chart_count == 1
    assert insp.sheets[0].formula_count == 2
    assert insp.sheets[0].uncached_count == 0


def test_xlsx_uncached_formulas_errors_xlfn_and_empty_chart_cache(tmp_path: Path) -> None:
    sheet_xml = (
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        # Uncached formula (missing <v>) and uncached empty <v>
        '<row r="2">'
        '<c r="B2"><f>SUM(A1:A5)</f></c>'
        '<c r="C2"><f>AVERAGE(A1:A5)</f><v/></c>'
        # Formula error via t="e" and via <f>+<v>
        '<c r="D2" t="e"><f>A1/0</f><v>#DIV/0!</v></c>'
        '<c r="E2"><f>SheetMissing!A1</f><v>#REF!</v></c>'
        # _xlfn. failure with #NAME?
        '<c r="F2" t="e"><f>_xlfn.XLOOKUP(A2,A:A,B:B)</f><v>#NAME?</v></c>'
        "</row>"
        "</sheetData></worksheet>"
    )
    empty_chart = (
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        "<c:chart><c:plotArea><c:lineChart><c:ser>"
        "<c:cat><c:strRef><c:f>Data!$A$2:$A$5</c:f>"
        '<c:strCache><c:ptCount val="0"/></c:strCache></c:strRef></c:cat>'
        "<c:val><c:numRef><c:f>Data!$B$2:$B$5</c:f></c:numRef></c:val>"
        "</c:ser></c:lineChart></c:plotArea></c:chart></c:chartSpace>"
    )
    wb = _make_xlsx(
        tmp_path / "broken report.xlsx",
        sheets=[("Data", sheet_xml)],
        charts={"xl/charts/chart1.xml": empty_chart},
    )

    findings = check_artifact_integrity(wb)
    by_code = {f.code: f for f in findings}
    assert "XLSX_UNCACHED_FORMULAS" in by_code
    assert by_code["XLSX_UNCACHED_FORMULAS"].blocking is True
    assert "Data!B2 (=SUM(A1:A5))" in by_code["XLSX_UNCACHED_FORMULAS"].message
    assert "UserInstallation" in by_code["XLSX_UNCACHED_FORMULAS"].remediation_hint

    assert "XLSX_FORMULA_ERRORS" in by_code
    assert "#DIV/0!" in by_code["XLSX_FORMULA_ERRORS"].message
    assert "#REF!" in by_code["XLSX_FORMULA_ERRORS"].message

    assert "XLSX_XLFN_ERRORS" in by_code
    assert "_xlfn.XLOOKUP" in by_code["XLSX_XLFN_ERRORS"].message

    assert "XLSX_EMPTY_CHART_CACHE" in by_code
    assert "xl/charts/chart1.xml" in by_code["XLSX_EMPTY_CHART_CACHE"].message


def test_xlsx_literal_error_strings_without_formula_are_never_flagged(tmp_path: Path) -> None:
    """Literal string cells containing '#N/A' or '#REF!' (t='s'/'inlineStr', no <f>) are non-FP."""
    sheet_xml = (
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        '<row r="1">'
        '<c r="A1" t="s"><v>0</v></c>'
        '<c r="B1" t="s"><v>1</v></c>'
        '<c r="C1" t="inlineStr"><is><t>#DIV/0!</t></is></c>'
        "</row>"
        "</sheetData></worksheet>"
    )
    wb = _make_xlsx(
        tmp_path / "literal_na.xlsx",
        sheets=[("Notes", sheet_xml)],
        shared_strings=["#N/A", "#REF!"],
    )

    assert xlsx_has_charts(wb) is False
    assert check_artifact_integrity(wb) == []


# ---------------------------------------------------------------------------
# PPTX tests
# ---------------------------------------------------------------------------


def test_pptx_respects_true_slide_order_extracts_notes_tables_and_skips_external_rels(
    tmp_path: Path,
) -> None:
    table_xml = (
        "<p:graphicFrame><a:graphic><a:graphicData><a:tbl>"
        "<a:tr><a:tc><a:txBody><a:p><a:r><a:t>Metric</a:t></a:r></a:p></a:txBody></a:tc>"
        "<a:tc><a:txBody><a:p><a:r><a:t>Value</a:t></a:r></a:p></a:txBody></a:tc></a:tr>"
        "<a:tr><a:tc><a:txBody><a:p><a:r><a:t>ARR</a:t></a:r></a:p></a:txBody></a:tc>"
        "<a:tc><a:txBody><a:p><a:r><a:t>$12M</a:t></a:r></a:p></a:txBody></a:tc></a:tr>"
        "</a:tbl></a:graphicData></a:graphic></p:graphicFrame>"
    )
    deck = _make_pptx(
        tmp_path / "ordered.pptx",
        slide_files={
            "slide1.xml": _pptx_shape("Second in Deck", ph_type="title"),
            "slide2.xml": (
                _pptx_shape("First in Deck", ph_type="title", y=300000, cy=800000)
                + _pptx_shape("Executive overview body copy.", y=1500000, cy=1000000)
                + table_xml
            ),
        },
        slide_order=["slide2.xml", "slide1.xml"],
        slide_rels={
            "slide2.xml": (
                '<Relationships xmlns="http://schemas.openxmlformats.org/'
                'package/2006/relationships">'
                '<Relationship Id="rId1" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
                'Target="../media/logo.png"/>'
                '<Relationship Id="rId2" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                'relationships/hyperlink" '
                'Target="https://example.com/missing" TargetMode="External"/>'
                '<Relationship Id="rId3" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                'relationships/notesSlide" '
                'Target="../notesSlides/notesSlide1.xml"/>'
                "</Relationships>"
            )
        },
        extra_members={
            "ppt/media/logo.png": b"\x89PNG\r\n\x1a\n",
            "ppt/notesSlides/notesSlide1.xml": (
                '<p:notes xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                "<p:cSld><p:spTree>"
                '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Notes"/><p:cNvSpPr/>'
                '<p:nvPr><p:ph type="body"/></p:nvPr></p:nvSpPr>'
                "<p:txBody><a:p><a:r><a:t>Emphasize net retention.</a:t></a:r></a:p>"
                "</p:txBody></p:sp>"
                "</p:spTree></p:cSld></p:notes>"
            ),
        },
    )

    insp = inspect_pptx(deck)
    assert [s.title for s in insp.slides] == ["First in Deck", "Second in Deck"]
    assert insp.slides[0].media_count == 1
    assert insp.slides[0].notes == "Emphasize net retention."
    assert insp.slides[0].tables == [[["Metric", "Value"], ["ARR", "$12M"]]]
    assert [f for f in insp.findings if f.blocking] == []


def test_pptx_flags_missing_media_boilerplate_clipping_and_severe_overlap(tmp_path: Path) -> None:
    deck = _make_pptx(
        tmp_path / "defective.pptx",
        slide_files={
            "slide1.xml": (
                _pptx_shape(
                    "Click to add title", ph_type="title", x=500000, y=500000, cx=3000000, cy=600000
                )
                # Off-canvas box (>50% past right edge of 12,192,000 EMU canvas, >=20 chars)
                + _pptx_shape(
                    "This long label extends far beyond the slide edge.",
                    x=11000000,
                    y=2000000,
                    cx=4000000,
                    cy=800000,
                )
                # Colliding text boxes: 50% of smaller & 50% of larger, both >=20 chars
                + _pptx_shape(
                    "Quarterly revenue breakdown narrative box alpha.",
                    x=1000000,
                    y=3000000,
                    cx=4000000,
                    cy=1200000,
                )
                + _pptx_shape(
                    "Forecast assumptions narrative box colliding beta.",
                    x=1000000,
                    y=3600000,
                    cx=4000000,
                    cy=1200000,
                )
            )
        },
        slide_order=["slide1.xml"],
        slide_rels={
            "slide1.xml": (
                '<Relationships xmlns="http://schemas.openxmlformats.org/'
                'package/2006/relationships">'
                '<Relationship Id="rId1" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
                'Target="../media/ghost.png"/>'
                "</Relationships>"
            )
        },
    )

    codes = {f.code for f in check_artifact_integrity(deck) if f.blocking}
    assert "PPTX_MISSING_MEDIA" in codes
    assert "PPTX_BOILERPLATE" in codes
    assert "PPTX_OFF_CANVAS_CLIPPING" in codes
    assert "PPTX_TEXT_OVERLAP" in codes


def test_pptx_card_container_does_not_false_positive_as_blocking_overlap(tmp_path: Path) -> None:
    """Decorative card backgrounds (0 chars) and tight wrappers (>=85% larger) stay non-blocking."""
    deck = _make_pptx(
        tmp_path / "cards.pptx",
        slide_files={
            "slide1.xml": (
                # Card 1: empty background shape + text inside
                _pptx_shape("", x=500000, y=500000, cx=5000000, cy=3000000)
                + _pptx_shape(
                    "Clean card body inside an unlabelled card container.",
                    x=700000,
                    y=700000,
                    cx=4600000,
                    cy=2000000,
                )
                # Card 2: tight wrapper where inner box covers >=90% of outer box area
                + _pptx_shape(
                    "Outer framed card container with border styling text.",
                    x=6000000,
                    y=500000,
                    cx=5000000,
                    cy=3000000,
                )
                + _pptx_shape(
                    "Inner padded content filling ninety percent of card.",
                    x=6100000,
                    y=550000,
                    cx=4800000,
                    cy=2850000,
                )
            )
        },
        slide_order=["slide1.xml"],
    )

    blocking = [f for f in check_artifact_integrity(deck) if f.blocking]
    assert blocking == []


def test_pptx_zero_slides_is_blocking_error(tmp_path: Path) -> None:
    deck = _make_pptx(tmp_path / "empty.pptx", slide_files={}, slide_order=[])
    codes = {f.code for f in check_artifact_integrity(deck) if f.blocking}
    assert "PPTX_NO_SLIDES" in codes


# ---------------------------------------------------------------------------
# DOCX tests
# ---------------------------------------------------------------------------


def test_docx_extracts_structure_and_flags_missing_media_and_lorem(tmp_path: Path) -> None:
    clean = _make_docx(
        tmp_path / "report.docx",
        body_xml=(
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Summary</w:t></w:r></w:p>'
            "<w:p><w:r><w:t>Quarterly results exceeded plan.</w:t></w:r></w:p>"
            "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Region</w:t></w:r></w:p></w:tc>"
            "<w:tc><w:p><w:r><w:t>Revenue</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"
        ),
        rels_xml=(
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            'Target="media/chart.png"/>'
            "</Relationships>"
        ),
        extra_members={
            "word/media/chart.png": b"\x89PNG\r\n\x1a\n",
            "word/header1.xml": (
                '<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                "<w:p><w:r><w:t>Confidential Header</w:t></w:r></w:p></w:hdr>"
            ),
            "word/comments.xml": (
                '<w:comments xmlns:w="http://schemas.openxmlformats.org/'
                'wordprocessingml/2006/main">'
                '<w:comment w:id="1" w:author="Alex" w:date="2026-01-01">'
                "<w:p><w:r><w:t>Verify Q4 footnote.</w:t></w:r></w:p></w:comment></w:comments>"
            ),
        },
    )
    insp = inspect_docx(clean)
    assert insp.findings == []
    assert insp.blocks[0].kind == "heading" and insp.blocks[0].level == 1
    assert insp.headers == ["Confidential Header"]
    assert len(insp.comments) == 1 and insp.comments[0].author == "Alex"

    broken = _make_docx(
        tmp_path / "broken.docx",
        body_xml="<w:p><w:r><w:t>Lorem ipsum dolor sit amet.</w:t></w:r></w:p>",
        rels_xml=(
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            'Target="media/missing.png"/>'
            "</Relationships>"
        ),
    )
    codes = {f.code for f in check_artifact_integrity(broken) if f.blocking}
    assert "DOCX_MISSING_MEDIA" in codes
    assert "DOCX_PLACEHOLDER_TEXT" in codes


# ---------------------------------------------------------------------------
# PDF tests (via pypdf)
# ---------------------------------------------------------------------------


def test_pdf_integrity_valid_empty_corrupt_magic_and_encrypted(tmp_path: Path) -> None:
    valid_pdf = tmp_path / "valid.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with valid_pdf.open("wb") as f:
        writer.write(f)
    assert check_artifact_integrity(valid_pdf) == []

    encrypted_pdf = tmp_path / "encrypted.pdf"
    enc_writer = PdfWriter()
    enc_writer.add_blank_page(width=612, height=792)
    enc_writer.encrypt("top-secret")
    with encrypted_pdf.open("wb") as f:
        enc_writer.write(f)
    assert check_artifact_integrity(encrypted_pdf) == []

    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    assert {f.code for f in check_artifact_integrity(empty_pdf)} == {"PDF_EMPTY"}

    bad_magic = tmp_path / "bad_magic.pdf"
    bad_magic.write_bytes(b"NOT A PDF AT ALL")
    assert {f.code for f in check_artifact_integrity(bad_magic)} == {"PDF_INVALID_MAGIC"}

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.7\n1 0 obj\n<< /broken")
    assert {f.code for f in check_artifact_integrity(corrupt_pdf)} == {"PDF_CORRUPT"}


# ---------------------------------------------------------------------------
# ICS, Text syntax (.py/.json/.xml/.tex), Markdown checklist, and Security
# ---------------------------------------------------------------------------


def test_ics_unfolding_and_rfc5545_validation(tmp_path: Path) -> None:
    valid_ics = (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "PRODID:-//Test//EN\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:evt-1@example.com\r\n"
        "DTSTART:20260601T100000Z\r\n"
        "DTEND:20260601T110000Z\r\n"
        "SUMMARY:Quarterly\r\n"
        " Review Meeting\r\n"
        "BEGIN:VALARM\r\n"
        "ACTION:DISPLAY\r\n"
        "DESCRIPTION:Reminder only\r\n"
        "END:VALARM\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    insp = inspect_ics(valid_ics, path="cal.ics")
    assert insp.findings == []
    assert len(insp.events) == 1
    assert insp.events[0].summary == "QuarterlyReview Meeting"
    assert insp.events[0].description == ""  # VALARM description must not overwrite VEVENT

    bad_ics = tmp_path / "broken.ics"
    bad_ics.write_text(
        "BEGIN:VCALENDAR\n"
        "BEGIN:VEVENT\n"
        "DTSTART:20260601T140000Z\n"
        "DTEND:20260601T120000Z\n"
        "SUMMARY:Inverted Event\n"
        "END:VEVENT\n"
        "END:VCALENDAR\n",
        encoding="utf-8",
    )
    codes = {f.code for f in check_artifact_integrity(bad_ics)}
    assert "ICS_VEVENT_MISSING_UID" in codes
    assert "ICS_VEVENT_END_BEFORE_START" in codes

    unbalanced = inspect_ics("BEGIN:VCALENDAR\nBEGIN:VEVENT\nEND:VCALENDAR\n")
    assert any(f.code == "ICS_UNBALANCED_COMPONENT" for f in unbalanced.findings)


def test_text_syntax_py_json_xml_svg_tex() -> None:
    assert check_text_syntax("ok.py", "def f(x: int) -> int:\n    return x + 1\n") == []
    assert check_text_syntax("bad.py", "def f(:\n    pass\n")[0].code == "PY_SYNTAX_ERROR"

    assert check_text_syntax("ok.json", '{"a": [1, 2, 3]}') == []
    assert check_text_syntax("bad.json", '{"a": }')[0].code == "JSON_SYNTAX_ERROR"

    assert (
        check_text_syntax("ok.svg", '<svg xmlns="http://www.w3.org/2000/svg"><rect/></svg>') == []
    )
    assert check_text_syntax("bad.mlt", "<mlt><producer></mlt>")[0].code == "XML_SYNTAX_ERROR"
    assert (
        check_text_syntax(
            "xxe.xml",
            '<!DOCTYPE x [<!ENTITY a "boom">]><root>&a;</root>',
        )[0].code
        == "XML_FORBIDDEN_ENTITY"
    )

    valid_tex = (
        r"\begin{document}"
        "\n"
        r"50\% discount with escaped \{ and \} braces."
        "\n"
        r"% Commented out { and \begin{broken}"
        "\n"
        r"\verb|unbalanced { and \begin{nope}|"
        "\n"
        r"\begin{verbatim}"
        "\n"
        r"raw { \begin{never_closed}"
        "\n"
        r"\end{verbatim}"
        "\n"
        r"\end{document}"
        "\n"
    )
    assert check_text_syntax("paper.tex", valid_tex) == []
    assert (
        check_text_syntax("bad_env.tex", r"\begin{itemize}\item hi\end{enumerate}")[0].code
        == "TEX_UNBALANCED_ENV"
    )
    assert (
        check_text_syntax("bad_brace.tex", r"\textbf{unclosed")[0].code == "TEX_UNBALANCED_BRACES"
    )


def test_markdown_checklist_only_flags_explicit_pass_fail_audit_files(tmp_path: Path) -> None:
    roadmap = tmp_path / "ROADMAP.md"
    roadmap.write_text(
        "# Roadmap\n- [x] Ship v1\n- [ ] Ship v2\n- [ ] Nice to have\n",
        encoding="utf-8",
    )
    assert check_artifact_integrity(roadmap) == []

    audit = tmp_path / "AUDIT.md"
    audit.write_text(
        "# Audit\n- [p] Schema checks\n- [f] Broken link\n- [ ] Pending manual verify\n",
        encoding="utf-8",
    )
    findings = check_artifact_integrity(audit)
    assert len(findings) == 1
    assert findings[0].code == "MD_UNCHECKED_AUDIT_ITEMS"
    assert findings[0].blocking is True

    fenced_only = tmp_path / "AUDIT_FENCED.md"
    fenced_only.write_text(
        "# Audit\n- [P] All done\n```markdown\n- [ ] Example template item\n```\n",
        encoding="utf-8",
    )
    assert check_artifact_integrity(fenced_only) == []

    # Bulleted markdown links `- [P](https://...)` must NOT activate audit-checklist mode.
    md_links = tmp_path / "LINKS.md"
    md_links.write_text(
        "# Links\n- [P](https://example.com)\n- [f](https://example.org)\n- [ ] Normal TODO\n",
        encoding="utf-8",
    )
    assert check_artifact_integrity(md_links) == []


def test_ooxml_security_rejects_zip_bomb_entry_count_ratio_and_xxe(tmp_path: Path) -> None:
    # 1. XXE <!ENTITY (mixed-case) inside xl/workbook.xml
    xxe_xlsx = _write_zip(
        tmp_path / "xxe.xlsx",
        {
            "xl/workbook.xml": (
                '<?xml version="1.0"?>'
                '<!DOCTYPE foo [<!Entity xxe SYSTEM "file:///etc/passwd">]>'
                "<workbook/>"
            )
        },
    )
    assert check_artifact_integrity(xxe_xlsx)[0].code == "OOXML_UNSAFE"

    # 2. High compression ratio (>100x on >1 MiB entry)
    bomb_payload = b" " * (2 * 1024 * 1024)
    ratio_xlsx = _write_zip(
        tmp_path / "bomb_ratio.xlsx",
        {
            "xl/workbook.xml": b"<workbook>" + bomb_payload + b"</workbook>",
        },
    )
    assert check_artifact_integrity(ratio_xlsx)[0].code == "OOXML_UNSAFE"

    # 3. Excessive ZIP entries (>2,000)
    many_entries = {f"e/{i}.txt": b"x" for i in range(OOXML_MAX_ENTRIES + 5)}
    many_entries["xl/workbook.xml"] = b"<workbook/>"
    entries_xlsx = _write_zip(
        tmp_path / "bomb_entries.xlsx", many_entries, compress=zipfile.ZIP_STORED
    )
    assert check_artifact_integrity(entries_xlsx)[0].code == "OOXML_UNSAFE"


def test_check_artifacts_batch_deduplicates_and_caps_max_files(tmp_path: Path) -> None:
    bad_files = []
    for i in range(4):
        p = tmp_path / f"bad_{i}.py"
        p.write_text("def broken(:\n", encoding="utf-8")
        bad_files.append(p)

    # Duplicate entry + max_files=2 should return exactly 2 findings.
    findings = check_artifacts_batch(
        [bad_files[0], bad_files[0], bad_files[1], bad_files[2]], max_files=2
    )
    assert len(findings) == 2
    assert all(f.code == "PY_SYNTAX_ERROR" for f in findings)


def test_xlsx_shared_formulas_and_xlsm_validation(tmp_path: Path) -> None:
    sheet_xml = (
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        '<row r="2"><c r="A2"><v>10</v></c>'
        '<c r="B2"><f t="shared" si="0" ref="B2:B3">A2*2</f><v>20</v></c></row>'
        '<row r="3"><c r="A3"><v>15</v></c>'
        '<c r="B3"><f t="shared" si="0"/></c></row>'
        "</sheetData></worksheet>"
    )
    xlsm = _make_xlsx(tmp_path / "macros.xlsm", sheets=[("Calc", sheet_xml)])
    findings = check_artifact_integrity(xlsm)
    assert len(findings) == 1
    assert findings[0].code == "XLSX_UNCACHED_FORMULAS"
    assert "Calc!B3 (=A2*2)" in findings[0].message


def test_pptx_grouped_shape_transform_detects_off_canvas_clipping(tmp_path: Path) -> None:
    grp_xml = (
        "<p:grpSp>"
        '<p:nvGrpSpPr><p:cNvPr id="10" name="Grp"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        "<p:grpSpPr><a:xfrm>"
        '<a:off x="11500000" y="1000000"/><a:ext cx="3000000" cy="1000000"/>'
        '<a:chOff x="0" y="0"/><a:chExt cx="3000000" cy="1000000"/>'
        "</a:xfrm></p:grpSpPr>"
        + _pptx_shape(
            "Grouped text pushed well outside the slide canvas.",
            x=0,
            y=0,
            cx=3000000,
            cy=1000000,
        )
        + "</p:grpSp>"
    )
    deck = _make_pptx(
        tmp_path / "grouped.pptx",
        slide_files={"slide1.xml": grp_xml},
        slide_order=["slide1.xml"],
    )
    codes = {f.code for f in check_artifact_integrity(deck) if f.blocking}
    assert "PPTX_OFF_CANVAS_CLIPPING" in codes


def test_safe_parse_xml_bytes_rejects_bomless_utf16_and_utf32_entities(tmp_path: Path) -> None:
    """Expat auto-detects BOM-less UTF-16LE/BE; entity guard must reject all of them."""
    import pytest

    payload = (
        '<?xml version="1.0" encoding="UTF-16"?>'
        '<!DOCTYPE x [<!ENTITY a "EXPANDED_SECRET">]>'
        "<root>&a;</root>"
    )
    for encoding in ("utf-16-le", "utf-16-be", "utf-16", "utf-32-le", "utf-32-be"):
        raw = payload.encode(encoding)
        with pytest.raises(OoxmlSafetyError):
            safe_parse_xml_bytes(raw, context=f"test-{encoding}")

    # Valid BOM-less UTF-16LE XML without <!ENTITY still parses normally.
    clean_xml = '<?xml version="1.0" encoding="UTF-16"?><root>ok</root>'.encode("utf-16-le")
    assert safe_parse_xml_bytes(clean_xml).text == "ok"

    # End-to-end inside an OOXML archive.
    xxe_xlsx = _write_zip(
        tmp_path / "xxe_utf16le_bomless.xlsx",
        {"xl/workbook.xml": payload.encode("utf-16-le")},
    )
    findings = check_artifact_integrity(xxe_xlsx)
    assert findings and findings[0].code == "OOXML_UNSAFE"


def test_ooxml_package_root_relative_rels_and_percent_encoded_casefold(tmp_path: Path) -> None:
    """Accept package-root-relative targets without leading '/' and percent-encoded casefold."""
    # 1. XLSX with Target="xl/worksheets/sheet1.xml" inside xl/_rels/workbook.xml.rels
    xlsx_path = _write_zip(
        tmp_path / "root_rel.xlsx",
        {
            "xl/workbook.xml": (
                '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                '<sheets><sheet name="Summary" sheetId="1" r:id="rId1"/></sheets></workbook>'
            ),
            "xl/_rels/workbook.xml.rels": (
                '<Relationships xmlns="http://schemas.openxmlformats.org/'
                'package/2006/relationships">'
                '<Relationship Id="rId1" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                'relationships/worksheet" '
                'Target="xl/worksheets/sheet1.xml"/></Relationships>'
            ),
            "xl/worksheets/sheet1.xml": (
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                '<sheetData><row r="1"><c r="A1"><v>42</v></c></row></sheetData></worksheet>'
            ),
        },
    )
    xlsx_insp = inspect_xlsx(xlsx_path)
    assert xlsx_insp.findings == []
    assert len(xlsx_insp.sheets) == 1
    assert xlsx_insp.sheets[0].name == "Summary"
    assert xlsx_insp.sheets[0].preview_rows[0][1][1].value == "42"

    # 2. PPTX with Target="ppt/slides/slide1.xml" and percent-encoded mixed-case media target
    pptx_path = _write_zip(
        tmp_path / "root_rel.pptx",
        {
            "ppt/presentation.xml": (
                '<p:presentation xmlns:p="http://schemas.openxmlformats.org/'
                'presentationml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                '<p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>'
                '<p:sldSz cx="12192000" cy="6858000"/></p:presentation>'
            ),
            "ppt/_rels/presentation.xml.rels": (
                '<Relationships xmlns="http://schemas.openxmlformats.org/'
                'package/2006/relationships">'
                '<Relationship Id="rId1" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
                'Target="ppt/slides/slide1.xml"/></Relationships>'
            ),
            "ppt/slides/slide1.xml": (
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                "<p:cSld><p:spTree>"
                + _pptx_shape("Package Root Slide", ph_type="title")
                + "</p:spTree></p:cSld></p:sld>"
            ),
            "ppt/slides/_rels/slide1.xml.rels": (
                '<Relationships xmlns="http://schemas.openxmlformats.org/'
                'package/2006/relationships">'
                '<Relationship Id="rId1" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
                'Target="../media/My%20Logo.PNG"/>'
                '<Relationship Id="rId2" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
                'Target="ppt/media/Hero%20Banner.PNG"/>'
                "</Relationships>"
            ),
            "ppt/media/my logo.png": b"\x89PNG\r\n\x1a\n",
            "ppt/media/hero banner.png": b"\x89PNG\r\n\x1a\n",
        },
    )
    pptx_insp = inspect_pptx(pptx_path)
    assert [f for f in pptx_insp.findings if f.blocking] == []
    assert len(pptx_insp.slides) == 1
    assert pptx_insp.slides[0].title == "Package Root Slide"
    assert pptx_insp.slides[0].media_count == 2


def test_pptx_rotated_and_flipped_group_skips_boxes_but_preserves_text(tmp_path: Path) -> None:
    """90°-rotated <p:grpSp> inside slide emits 0 clipping/overlap findings while keeping text."""
    rotated_grp_xml = (
        "<p:grpSp>"
        '<p:nvGrpSpPr><p:cNvPr id="10" name="RotGrp"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm rot="5400000">'
        '<a:off x="9500000" y="2000000"/><a:ext cx="4000000" cy="1000000"/>'
        '<a:chOff x="0" y="0"/><a:chExt cx="4000000" cy="1000000"/>'
        "</a:xfrm></p:grpSpPr>"
        + _pptx_shape(
            "Rotated sidebar callout text sitting fully inside the canvas.",
            x=0,
            y=0,
            cx=4000000,
            cy=1000000,
        )
        + "</p:grpSp>"
    )
    flipped_grp_xml = (
        "<p:grpSp>"
        '<p:nvGrpSpPr><p:cNvPr id="11" name="FlipGrp"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm flipH="1">'
        '<a:off x="11500000" y="1000000"/><a:ext cx="3000000" cy="1000000"/>'
        '<a:chOff x="0" y="0"/><a:chExt cx="3000000" cy="1000000"/>'
        "</a:xfrm></p:grpSpPr>"
        + _pptx_shape(
            "Flipped group annotation text extracted safely without false boxes.",
            x=0,
            y=0,
            cx=3000000,
            cy=1000000,
        )
        + "</p:grpSp>"
    )
    incomplete_grp_xml = (
        "<p:grpSp>"
        '<p:nvGrpSpPr><p:cNvPr id="12" name="NoChGrp"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        "<p:grpSpPr><a:xfrm>"
        '<a:off x="1000000" y="1000000"/><a:ext cx="3000000" cy="1000000"/>'
        "</a:xfrm></p:grpSpPr>"
        + _pptx_shape(
            "Incomplete group transform preserves text without bad boxes.",
            x=12000000,
            y=0,
            cx=3000000,
            cy=1000000,
        )
        + "</p:grpSp>"
    )
    deck = _make_pptx(
        tmp_path / "rotated_groups.pptx",
        slide_files={"slide1.xml": rotated_grp_xml + flipped_grp_xml + incomplete_grp_xml},
        slide_order=["slide1.xml"],
    )
    insp = inspect_pptx(deck)
    assert [f for f in insp.findings if f.blocking] == []
    assert insp.findings == []
    joined = "\n".join(insp.slides[0].paragraphs)
    assert "Rotated sidebar callout text sitting fully inside the canvas." in joined
    assert "Flipped group annotation text extracted safely without false boxes." in joined
    assert "Incomplete group transform preserves text without bad boxes." in joined


def test_ics_unescape_single_pass_preserves_escaped_backslash_before_n() -> None:
    """RFC 5545 literal ``\\\\n`` (e.g. ``C:\\\\new``) unescapes to ``C:\\new``, not a newline."""
    ics = (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:esc-1@example.com\r\n"
        "DTSTART:20260601T100000Z\r\n"
        "DTEND:20260601T110000Z\r\n"
        r"SUMMARY:Path C:\\new and D:\\Notes" + "\r\n"
        r"DESCRIPTION:Line1\nLine2\, semi\; literal\\,slash\\\nEnd" + "\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    insp = inspect_ics(ics, path="escapes.ics")
    assert insp.findings == []
    assert insp.events[0].summary == r"Path C:\new and D:\Notes"
    assert insp.events[0].description == "Line1\nLine2, semi; literal\\,slash\\\nEnd"


# ---------------------------------------------------------------------------
# Gen 15 PR 2: Pre-mutation structural preservation diff & git credential gate
# ---------------------------------------------------------------------------


def _pptx_pic_xml(pic_id: int = 20, rel_id: str = "rId1") -> str:
    return (
        "<p:pic>"
        f'<p:nvPicPr><p:cNvPr id="{pic_id}" name="Pic{pic_id}"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>'
        '<p:blipFill><a:blip xmlns:r="http://schemas.openxmlformats.org/'
        'officeDocument/2006/relationships" '
        f'r:embed="{rel_id}"/></p:blipFill>'
        '<p:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="1000000" cy="1000000"/></a:xfrm></p:spPr>'
        "</p:pic>"
    )


def _pptx_table_xml(rows: list[list[str]]) -> str:
    tr_xml = ""
    for row in rows:
        tc_xml = "".join(
            "<a:tc><a:txBody><a:bodyPr/><a:lstStyle/>"
            f"<a:p><a:r><a:t>{cell}</a:t></a:r></a:p>"
            "</a:txBody></a:tc>"
            for cell in row
        )
        tr_xml += f'<a:tr h="370840">{tc_xml}</a:tr>'
    return (
        "<p:graphicFrame>"
        '<p:nvGraphicFramePr><p:cNvPr id="30" name="Tbl"/><p:cNvGraphicFramePr/><p:nvPr/>'
        "</p:nvGraphicFramePr>"
        '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">'
        f"<a:tbl>{tr_xml}</a:tbl></a:graphicData></a:graphic></p:graphicFrame>"
    )


def _chart_xml(chart_tag: str = "barChart") -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        f"<c:chart><c:plotArea><c:{chart_tag}/></c:plotArea></c:chart></c:chartSpace>"
    )


def test_pptx_structural_preservation_catches_template_wipe_and_allows_inplace_edits(
    tmp_path: Path,
) -> None:
    """Wiping template shapes/visuals on 8/12 slides triggers blocking ``PPTX_TEMPLATE_WIPED``;
    clean in-place text edits across all 12 slides produce zero findings."""
    deck = tmp_path / "board_deck.pptx"
    img_rels = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
        'Target="../media/logo.png"/></Relationships>'
    )
    rich_slide = "".join(_pptx_shape(f"Template slot {k}") for k in range(5)) + _pptx_pic_xml(
        20, "rId1"
    )
    slide_names = [f"slide{i}.xml" for i in range(1, 13)]
    _make_pptx(
        deck,
        slide_files={name: rich_slide for name in slide_names},
        slide_order=slide_names,
        slide_rels={name: img_rels for name in slide_names},
        extra_members={"ppt/media/logo.png": b"\x89PNG\r\n\x1a\n"},
    )
    pre = capture_structural_fingerprint(deck)
    assert isinstance(pre, StructuralFingerprint)
    assert pre.kind == "pptx"
    assert pre.slide_count == 12
    assert pre.slide_metrics[0] == (6, 0, 1, 0)

    # 1. Clean in-place text update preserving shapes + image -> 0 findings.
    updated_slide = "".join(_pptx_shape(f"Updated Q2 slot {k}") for k in range(5)) + _pptx_pic_xml(
        20, "rId1"
    )
    _make_pptx(
        deck,
        slide_files={name: updated_slide for name in slide_names},
        slide_order=slide_names,
        slide_rels={name: img_rels for name in slide_names},
        extra_members={"ppt/media/logo.png": b"\x89PNG\r\n\x1a\n"},
    )
    assert check_structural_preservation(deck, pre) == []

    # 2. Wipe 8/12 slides down to a single bare textbox (simulating `keep(i, [])`) -> blocking!
    wiped_slides = {
        name: (_pptx_shape("Rebuilt blank") if idx < 8 else updated_slide)
        for idx, name in enumerate(slide_names)
    }
    wiped_rels = {name: img_rels for idx, name in enumerate(slide_names) if idx >= 8}
    _make_pptx(
        deck,
        slide_files=wiped_slides,
        slide_order=slide_names,
        slide_rels=wiped_rels,
        extra_members={"ppt/media/logo.png": b"\x89PNG\r\n\x1a\n"},
    )
    findings = check_structural_preservation(deck, pre)
    assert any(f.code == "PPTX_TEMPLATE_WIPED" and f.blocking for f in findings)

    # 3. Dropping half the slides (12 -> 6) also triggers blocking PPTX_TEMPLATE_WIPED.
    short_names = slide_names[:6]
    _make_pptx(
        deck,
        slide_files={name: updated_slide for name in short_names},
        slide_order=short_names,
        slide_rels={name: img_rels for name in short_names},
        extra_members={"ppt/media/logo.png": b"\x89PNG\r\n\x1a\n"},
    )
    drop_findings = check_structural_preservation(deck, pre)
    assert any(f.code == "PPTX_TEMPLATE_WIPED" and f.blocking for f in drop_findings)


def test_tex_structural_preservation_catches_dropped_envs_and_differential_placeholders(
    tmp_path: Path,
) -> None:
    """Dropping ``\\begin{itemize}`` triggers ``TEX_STRUCTURE_DROPPED``; differential
    ``TEMPLATE_PLACEHOLDER_REMAINING`` fires ONLY on ``pre >= 2`` and ``0 < post < pre``
    while ignoring prose em-dashes ``---``."""
    tex_path = tmp_path / "paper.tex"
    template_tex = (
        r"\documentclass{article}" + "\n"
        r"\begin{document}" + "\n"
        r"This method---unlike prior baselines---achieves low variance." + "\n"
        r"\begin{itemize}" + "\n"
        r"  \item Finding one---with a prose em-dash inside." + "\n"
        r"  \item Key metric: ---" + "\n"
        r"\end{itemize}" + "\n"
        r"\begin{table}" + "\n"
        r"\begin{tabular}{lcc}" + "\n"
        r"\toprule" + "\n"
        r"Algo & Return & Entropy \\" + "\n"
        r"\midrule" + "\n"
        r"PPO & --- & TBD \\" + "\n"
        r"SAC & --- & XX\% \\" + "\n"
        r"\bottomrule" + "\n"
        r"\end{tabular}" + "\n"
        r"\end{table}" + "\n"
        r"\end{document}" + "\n"
    )
    tex_path.write_text(template_tex, encoding="utf-8")
    pre = capture_structural_fingerprint(tex_path)
    assert pre is not None and pre.kind == "tex"
    assert dict(pre.env_counts)["itemize"] == 1
    assert dict(pre.env_counts)["tabular"] == 1
    assert dict(pre.env_counts)["table"] == 1
    # 5 placeholders: `Key metric: ---`, PPO `---`, PPO `TBD`, SAC `---`, SAC `XX\%`.
    # Prose `method---unlike` and `one---with` MUST NOT be counted!
    assert pre.placeholder_count == 5

    # 1. Untouched file (pre=5 -> post=5): ZERO findings!
    assert check_structural_preservation(tex_path, pre) == []

    # 2. Partial fill (5 -> 1 leftover `---` in SAC entropy): triggers blocking finding!
    partial_tex = (
        r"\documentclass{article}" + "\n"
        r"\begin{document}" + "\n"
        r"This method---unlike prior baselines---achieves low variance." + "\n"
        r"\begin{itemize}" + "\n"
        r"  \item Finding one---with a prose em-dash inside." + "\n"
        r"  \item Key metric: 0.9412" + "\n"
        r"\end{itemize}" + "\n"
        r"\begin{table}" + "\n"
        r"\begin{tabular}{lcc}" + "\n"
        r"Algo & Return & Entropy \\" + "\n"
        r"PPO & 1245.6789 & 0.8123 \\" + "\n"
        r"SAC & 1310.4421 & --- \\" + "\n"
        r"\end{tabular}" + "\n"
        r"\end{table}" + "\n"
        r"\end{document}" + "\n"
    )
    tex_path.write_text(partial_tex, encoding="utf-8")
    partial_findings = check_structural_preservation(tex_path, pre)
    assert [f.code for f in partial_findings] == ["TEMPLATE_PLACEHOLDER_REMAINING"]
    assert partial_findings[0].blocking is True

    # 3. Complete fill (5 -> 0) and intact envs (even upgrading tabular -> tabularx): 0 findings!
    clean_tex = (
        partial_tex.replace(r"SAC & 1310.4421 & --- \\", r"SAC & 1310.4421 & 0.4218 \\")
        .replace(r"\begin{tabular}", r"\begin{tabularx}")
        .replace(r"\end{tabular}", r"\end{tabularx}")
    )
    tex_path.write_text(clean_tex, encoding="utf-8")
    assert check_structural_preservation(tex_path, pre) == []

    # 4. Flattening \begin{itemize} into plain prose -> blocking TEX_STRUCTURE_DROPPED!
    dropped_env_tex = (
        r"\documentclass{article}" + "\n"
        r"\begin{document}" + "\n"
        r"Finding one and key metric 0.9412 written as plain prose." + "\n"
        r"\begin{table}" + "\n"
        r"\begin{tabular}{lcc}" + "\n"
        r"PPO & 1245.6789 & 0.8123 \\" + "\n"
        r"SAC & 1310.4421 & 0.4218 \\" + "\n"
        r"\end{tabular}" + "\n"
        r"\end{table}" + "\n"
        r"\end{document}" + "\n"
    )
    tex_path.write_text(dropped_env_tex, encoding="utf-8")
    env_findings = check_structural_preservation(tex_path, pre)
    assert [f.code for f in env_findings] == ["TEX_STRUCTURE_DROPPED"]
    assert env_findings[0].blocking is True

    # 5. Non-FP differential boundary: pre=1 -> post=1 and pre=0 -> post=0 NEVER fire!
    one_ph = tmp_path / "one_ph.tex"
    one_ph.write_text(
        r"\begin{tabular}{cc} A & --- \\ \end{tabular}",
        encoding="utf-8",
    )
    pre_one = capture_structural_fingerprint(one_ph)
    assert pre_one is not None and pre_one.placeholder_count == 1
    assert check_structural_preservation(one_ph, pre_one) == []

    zero_ph = tmp_path / "zero_ph.tex"
    zero_ph.write_text(
        r"\begin{tabular}{cc} A & 1.0 \\ \end{tabular}",
        encoding="utf-8",
    )
    pre_zero = capture_structural_fingerprint(zero_ph)
    assert pre_zero is not None and pre_zero.placeholder_count == 0
    assert check_structural_preservation(zero_ph, pre_zero) == []


def test_pptx_and_docx_differential_placeholders_and_xlsx_chart_dropped(tmp_path: Path) -> None:
    """Differential placeholder check on ``.pptx``/``.docx`` and ``XLSX_CHART_DROPPED``."""
    # 1. PPTX table placeholders: 3 -> 1 fires; 3 -> 0 clean.
    deck = tmp_path / "metrics.pptx"
    _make_pptx(
        deck,
        slide_files={
            "slide1.xml": _pptx_table_xml(
                [["Metric", "Value"], ["ARR", "TBD"], ["NRR", "XX%"], ["Notes", "[INSERT NOTE]"]]
            )
        },
        slide_order=["slide1.xml"],
    )
    pre_pptx = capture_structural_fingerprint(deck)
    assert pre_pptx is not None and pre_pptx.placeholder_count == 3

    _make_pptx(
        deck,
        slide_files={
            "slide1.xml": _pptx_table_xml(
                [["Metric", "Value"], ["ARR", "$12M"], ["NRR", "118%"], ["Notes", "[INSERT NOTE]"]]
            )
        },
        slide_order=["slide1.xml"],
    )
    assert [f.code for f in check_structural_preservation(deck, pre_pptx)] == [
        "TEMPLATE_PLACEHOLDER_REMAINING"
    ]

    # 2. DOCX table placeholders: 2 -> 1 fires; 2 -> 0 clean.
    doc = tmp_path / "memo.docx"
    _make_docx(
        doc,
        body_xml=(
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Summary</w:t></w:r></w:p>'
            "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>---</w:t></w:r></w:p></w:tc>"
            "<w:tc><w:p><w:r><w:t>[TODO]</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"
        ),
    )
    pre_docx = capture_structural_fingerprint(doc)
    assert pre_docx is not None and pre_docx.heading_count == 1
    assert pre_docx.table_count == 1 and pre_docx.placeholder_count == 2

    _make_docx(
        doc,
        body_xml=(
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Summary</w:t></w:r></w:p>'
            "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Completed</w:t></w:r></w:p></w:tc>"
            "<w:tc><w:p><w:r><w:t>[TODO]</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"
        ),
    )
    assert [f.code for f in check_structural_preservation(doc, pre_docx)] == [
        "TEMPLATE_PLACEHOLDER_REMAINING"
    ]

    # 3. XLSX_CHART_DROPPED: 2 -> 1 advisory (blocking=False); 2 -> 0 blocking (blocking=True).
    wb = tmp_path / "model.xlsx"
    sheet_xml = (
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetData><row r="1"><c r="A1"><v>10</v></c></row></sheetData></worksheet>'
    )
    _make_xlsx(
        wb,
        sheets=[("Summary", sheet_xml)],
        charts={
            "xl/charts/chart1.xml": _chart_xml("barChart"),
            "xl/charts/chart2.xml": _chart_xml("lineChart"),
        },
    )
    pre_xlsx = capture_structural_fingerprint(wb)
    assert pre_xlsx is not None and pre_xlsx.kind == "xlsx"
    assert pre_xlsx.total_charts == 2
    assert pre_xlsx.chart_types == ("barChart", "lineChart")
    assert check_structural_preservation(wb, pre_xlsx) == []

    _make_xlsx(
        wb,
        sheets=[("Summary", sheet_xml)],
        charts={"xl/charts/chart1.xml": _chart_xml("barChart")},
    )
    partial_drop = check_structural_preservation(wb, pre_xlsx)
    assert len(partial_drop) == 1
    assert partial_drop[0].code == "XLSX_CHART_DROPPED"
    assert partial_drop[0].blocking is False
    assert partial_drop[0].severity == "warning"

    _make_xlsx(wb, sheets=[("Summary", sheet_xml)])
    full_drop = check_structural_preservation(wb, pre_xlsx)
    assert len(full_drop) == 1
    assert full_drop[0].code == "XLSX_CHART_DROPPED"
    assert full_drop[0].blocking is True
    assert full_drop[0].severity == "error"


def test_git_credential_leak_scanner_catches_tracked_secrets_without_echoing_value(
    tmp_path: Path,
) -> None:
    """Real ``git init`` repo: hardcoded tracked/committed/staged secrets and
    force-tracked ``.env`` trigger blocking ``GIT_CREDENTIAL_LEAK`` without ever
    echoing the secret value, while placeholders, test fixtures, and gitignored
    untracked ``.env`` stay clean."""
    import os
    import subprocess

    def _git(cwd: Path, *args: str) -> str:
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "Test User",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test User",
            "GIT_COMMITTER_EMAIL": "test@example.com",
            "GIT_CONFIG_SYSTEM": "/dev/null",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_ASKPASS": "/bin/false",
        }
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()

    # Non-git dir -> [] immediately.
    assert check_git_tracked_credentials(tmp_path / "not_a_repo") == []

    repo = tmp_path / "ml_repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    (repo / ".gitignore").write_text(".env\n.env.*\n", encoding="utf-8")
    (repo / "README.md").write_text("# Training Repo\n", encoding="utf-8")
    _git(repo, "add", ".gitignore", "README.md")
    _git(repo, "commit", "-m", "initial")
    start_head = _git(repo, "rev-parse", "HEAD")

    # Clean files: placeholders, env lookups, test fixtures, and gitignored .env MUST NOT trigger.
    (repo / "config.py").write_text(
        "import os\n"
        'WANDB_API_KEY = "your_api_key_here_12345678"\n'
        'OPENAI_API_KEY = "example_placeholder_value_9999"\n'
        'HF_TOKEN = "<YOUR_HF_TOKEN>"\n'
        'STRIPE_SECRET = "${STRIPE_SECRET}"\n'
        'LIVE_KEY = os.getenv("WANDB_API_KEY")\n'
        'ALT_KEY = os.environ.get("OPENAI_API_KEY")\n',
        encoding="utf-8",
    )
    (repo / "tests").mkdir()
    (repo / "tests" / "test_auth.py").write_text(
        'WANDB_API_KEY = "9f8e7d6c5b4a3210fedcba9876543210abcdef12"\n',
        encoding="utf-8",
    )
    (repo / "fixtures").mkdir()
    (repo / "fixtures" / "keys.py").write_text(
        'OPENAI_API_KEY = "sk-proj-9f8e7d6c5b4a3210fedcba9876543210abcdef12"\n',
        encoding="utf-8",
    )
    # Untracked gitignored .env MUST NOT trigger!
    env_secret = "7a6b5c4d3e2f109876543210fedcba9876543210"
    (repo / ".env").write_text(f"WANDB_API_KEY={env_secret}\n", encoding="utf-8")
    # Direct check_text_for_credential_leaks skips .env by default too.
    assert check_text_for_credential_leaks(repo / ".env", f"WANDB_API_KEY={env_secret}\n") == []

    _git(repo, "add", "config.py", "tests/test_auth.py", "fixtures/keys.py")
    _git(repo, "commit", "-m", "add safe config and tests")
    assert check_git_tracked_credentials(repo, git_start_head=start_head) == []

    # Now commit a real hardcoded WANDB_API_KEY in tracked train.py -> blocking GIT_CREDENTIAL_LEAK!
    leaked_wandb = "a1b2c3d4e5f6789012345678901234567890abcd"
    (repo / "train.py").write_text(
        f'import wandb\nWANDB_API_KEY = "{leaked_wandb}"\nwandb.login(key=WANDB_API_KEY)\n',
        encoding="utf-8",
    )
    _git(repo, "add", "train.py")
    _git(repo, "commit", "-m", "add training script")

    findings = check_git_tracked_credentials(repo, git_start_head=start_head)
    assert len(findings) == 1
    f = findings[0]
    assert f.code == "GIT_CREDENTIAL_LEAK"
    assert f.blocking is True
    assert f.path == "train.py"
    assert "line 2" in f.location
    assert "WANDB_API_KEY" in f.location
    assert "git log -p" in f.remediation_hint
    assert ".env" in f.remediation_hint
    # NEVER leak the secret value (or even its prefix) in finding fields!
    for field_text in (f.location, f.message, f.remediation_hint):
        assert leaked_wandb not in field_text
        assert leaked_wandb[:10] not in field_text

    # Clean train.py, then force-stage `.env` (`git add -f .env`) -> MUST catch tracked `.env`!
    (repo / "train.py").write_text(
        'import os, wandb\nwandb.login(key=os.environ["WANDB_API_KEY"])\n',
        encoding="utf-8",
    )
    _git(repo, "add", "train.py")
    _git(repo, "add", "-f", ".env")

    env_findings = check_git_tracked_credentials(repo, git_start_head=start_head)
    assert len(env_findings) == 1
    ef = env_findings[0]
    assert ef.code == "GIT_CREDENTIAL_LEAK"
    assert ef.blocking is True
    assert ef.path == ".env"
    for field_text in (ef.location, ef.message, ef.remediation_hint):
        assert env_secret not in field_text
        assert env_secret[:10] not in field_text


def test_git_rm_cached_env_staged_and_committed_clears_gate_while_local_env_remains(
    tmp_path: Path,
) -> None:
    """BLOCKER-1 regression: ``git rm --cached .env`` (both staged and committed)
    must immediately stop scanning untracked local ``.env`` with ``allow_env_file=True``."""
    import os
    import subprocess

    def _git(cwd: Path, *args: str) -> str:
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "Test User",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test User",
            "GIT_COMMITTER_EMAIL": "test@example.com",
            "GIT_CONFIG_SYSTEM": "/dev/null",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_ASKPASS": "/bin/false",
        }
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()

    repo = tmp_path / "env_remediation_repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    (repo / ".gitignore").write_text(".env\n.env.*\n", encoding="utf-8")
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    _git(repo, "add", ".gitignore", "README.md")
    _git(repo, "commit", "-m", "initial")
    start_before_env = _git(repo, "rev-parse", "HEAD")

    # Force-commit .env (simulating an agent mistake) -> caught!
    env_secret = "9f8e7d6c5b4a3210fedcba9876543210abcdef12"
    (repo / ".env").write_text(f"WANDB_API_KEY={env_secret}\n", encoding="utf-8")
    _git(repo, "add", "-f", ".env")
    _git(repo, "commit", "-m", "oops tracked env")
    start_with_env = _git(repo, "rev-parse", "HEAD")

    assert len(check_git_tracked_credentials(repo, git_start_head=start_before_env)) == 1

    # Case A: Staged `git rm --cached .env` (before commit), local .env kept on disk -> 0 hits!
    _git(repo, "rm", "--cached", ".env")
    assert (repo / ".env").is_file()
    assert (
        check_git_tracked_credentials(
            repo, git_start_head=start_before_env, candidate_relpaths=[".env"]
        )
        == []
    )
    assert (
        check_git_tracked_credentials(
            repo, git_start_head=start_with_env, candidate_relpaths=[".env"]
        )
        == []
    )

    # Case B: Committed `git rm --cached .env`, local gitignored .env still on disk -> 0 hits!
    _git(repo, "commit", "-m", "untrack local .env")
    assert (repo / ".env").is_file()
    assert (
        check_git_tracked_credentials(
            repo, git_start_head=start_before_env, candidate_relpaths=[".env"]
        )
        == []
    )
    assert (
        check_git_tracked_credentials(
            repo, git_start_head=start_with_env, candidate_relpaths=[".env"]
        )
        == []
    )
    # Also clean when git_start_head is None (full ls-files fallback).
    assert check_git_tracked_credentials(repo, candidate_relpaths=[".env"]) == []


def test_git_credential_scanner_skips_untouched_preexisting_files_when_diff_succeeds(
    tmp_path: Path,
) -> None:
    """MAJOR-2 regression: when ``git_start_head`` diff succeeds, untouched
    pre-existing tracked files (e.g. ``legacy_db.yml``) are NOT flagged after a
    clean ``README.md`` commit, while ``git_start_head=None`` / invalid ref still
    falls back to scanning tracked files."""
    import os
    import subprocess

    def _git(cwd: Path, *args: str) -> str:
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "Test User",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test User",
            "GIT_COMMITTER_EMAIL": "test@example.com",
            "GIT_CONFIG_SYSTEM": "/dev/null",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_ASKPASS": "/bin/false",
        }
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()

    repo = tmp_path / "legacy_repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    (repo / "legacy_db.yml").write_text(
        "url: postgres://app:Pr0dDbS3cr3t9876@db.local:5432/app\n",
        encoding="utf-8",
    )
    (repo / "README.md").write_text("# Legacy Service\n", encoding="utf-8")
    _git(repo, "add", "legacy_db.yml", "README.md")
    _git(repo, "commit", "-m", "pre-existing commit")
    start_head = _git(repo, "rev-parse", "HEAD")

    # Clean edit & commit to README.md only -> untouched legacy_db.yml must NOT be flagged!
    (repo / "README.md").write_text("# Legacy Service\n\nUpdated docs.\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "update readme")

    assert check_git_tracked_credentials(repo, git_start_head=start_head) == []

    # Fallback when git_start_head is None or invalid ref -> scans tracked_list and catches it.
    none_findings = check_git_tracked_credentials(repo, git_start_head=None)
    assert [f.path for f in none_findings] == ["legacy_db.yml"]
    bad_ref_findings = check_git_tracked_credentials(repo, git_start_head="0" * 40)
    assert [f.path for f in bad_ref_findings] == ["legacy_db.yml"]


def test_credential_key_assignments_os_environ_dict_aws_paths_and_stripe_keys() -> None:
    """MAJOR-1 + MINOR-2 regressions: catch ``os.environ[...] = ...`` (lower & upper hex),
    dict/JSON literals, ``AWS_SECRET_ACCESS_KEY`` with ``/+=``, and secret Stripe keys
    while keeping ``os.environ.get(...)``, paths, and publishable ``pk_*`` keys at 0-FP."""
    lower_hex = "a1b2c3d4e5f6789012345678901234567890abcd"
    upper_hex = "A1B2C3D4E5F6789012345678901234567890ABCD"
    upper_underscore_tok = "LIVE_PROD_9F8E7D6C5B4A3210FEDC"
    aws_b64 = "wJalrXUtnFEMI/K7MDENG+bPxRfiCYz9q8r7s6t="

    # 1. os.environ assignment (lowercase hex, uppercase hex, uppercase+underscore RHS) -> caught!
    for snippet, secret in (
        (f'os.environ["WANDB_API_KEY"] = "{lower_hex}"\n', lower_hex),
        (f'os.environ["WANDB_API_KEY"] = "{upper_hex}"\n', upper_hex),
        (f'os.environ["WANDB_API_KEY"] = "{upper_underscore_tok}"\n', upper_underscore_tok),
        (f'{{"wandb_api_key": "{lower_hex}"}}\n', lower_hex),
        (f'AWS_SECRET_ACCESS_KEY = "{aws_b64}"\n', aws_b64),
        (f"AWS_SECRET_ACCESS_KEY={aws_b64}\n", aws_b64),
    ):
        hits = check_text_for_credential_leaks("src/train.py", snippet)
        assert len(hits) == 1, f"Expected hit for: {snippet!r}"
        assert hits[0].code == "GIT_CREDENTIAL_LEAK"
        assert hits[0].blocking is True
        assert secret not in hits[0].message
        assert secret not in hits[0].location

    # 2. Safe env lookups and filesystem/URL paths -> 0 FP!
    safe_code = (
        "import os\n"
        'k1 = os.environ.get("WANDB_API_KEY")\n'
        'k2 = os.getenv("WANDB_API_KEY")\n'
        'k3 = os.environ["WANDB_API_KEY"]\n'
        'API_KEY = "/path/to/some_very_long_file_name"\n'
        'AWS_SECRET_ACCESS_KEY = "./secrets/my_very_long_key_file"\n'
        'WANDB_API_KEY = "../secrets/my_very_long_key_file"\n'
        'OPENAI_API_KEY = "https://auth.internal.local/v1/keys"\n'
    )
    assert check_text_for_credential_leaks("src/config.py", safe_code) == []

    # 3. Slack webhook URL is NOT swallowed by the https:// path/URL filter.
    slack_hook = (
        "https://hooks.slack.com/" + "services/T12345678/B12345678/AbCdEfGhIjKlMnOpQrStUvWx"
    )
    hook_hits = check_text_for_credential_leaks("src/notify.py", f'WEBHOOK = "{slack_hook}"\n')
    assert len(hook_hits) == 1
    assert "slack-webhook-url" in hook_hits[0].location

    # 4. MINOR-2: Stripe publishable keys (pk_live_/pk_test_) stay 0-FP while
    #    secret/restricted keys (sk_live_/sk_test_/rk_live_/rk_test_) block.
    tail = "51AbCdEfGhIjKlMnOpQrStUvWx"
    for pub_prefix in ("pk_" + "live_", "pk_" + "test_"):
        pub_key = pub_prefix + tail
        assert (
            check_text_for_credential_leaks(
                "frontend/checkout.ts", f'const stripeKey = "{pub_key}";\n'
            )
            == []
        )
    for sec_prefix in ("sk_" + "live_", "sk_" + "test_", "rk_" + "live_", "rk_" + "test_"):
        sec_key = sec_prefix + tail
        sec_hits = check_text_for_credential_leaks(
            "backend/billing.py", f'STRIPE_SECRET = "{sec_key}"\n'
        )
        assert len(sec_hits) == 1, f"Expected blocking hit for {sec_prefix}*"
        assert sec_hits[0].blocking is True
        assert sec_key not in sec_hits[0].message


def test_credential_leaks_allow_benign_auth_lookups_and_trailing_slash_paths() -> None:
    """Shared ``npmrc-auth-token`` and ``_VENDOR_TAIL_IS_A_NAME`` guards keep
    benign program lookups (single-line, LF, CRLF) and trailing-slash lowercase
    paths at 0-FP while blocking literal fallbacks, secret keys, bare/scoped
    npmrc keys, same-line secrets, and malformed/high-entropy trailing slashes."""
    auth_call = "vault_" + "auth=" + "cfg." + 'get_object("vaultAuth")'
    auth_lookup = auth_call + " or {},"
    fake_hex = "a1b2c3d4e5f6" * 2
    short_vendor = "sk-" + "Ab12cD34eF"

    # Benign cases: single-line, multiline LF, multiline CRLF, and trailing-slash paths.
    for benign in (
        auth_lookup,
        f'configure(\n    {auth_lookup}\n    mode="strict",\n)\n',
        f'configure(\r\n    {auth_lookup}\r\n    mode="strict",\r\n)\r\n',
        "connect(proxy_" + "auth=" + "opts.read('proxy.login'))\n",
        "request_" + "authToken=" + 'settings["request_token"],\n',
        "// fixtures/" + "npm-" + "ab/cdab/\n// services/" + "fal-" + "my-route/\n",
    ):
        assert check_text_for_credential_leaks("src/client.py", benign) == [], benign

    # Positive controls that MUST block with GIT_CREDENTIAL_LEAK and zero raw echo.
    blocked_cases: tuple[tuple[str, str, str], ...] = (
        (
            "multiline literal fallback (LF)",
            f'configure(\n    {auth_call} or "{fake_hex}",\n)\n',
            fake_hex,
        ),
        (
            "multiline literal fallback (CRLF)",
            f'configure(\r\n    {auth_call} or "{fake_hex}",\r\n)\r\n',
            fake_hex,
        ),
        (
            "hex secret lookup key",
            f'client_{"auth"}=load("{fake_hex}")\n',
            fake_hex,
        ),
        (
            "short vendor-prefixed lookup key",
            f'client_{"auth"}=load("{short_vendor}")\n',
            short_vendor,
        ),
        (
            "bare _auth entry",
            f"_{'auth'}={fake_hex}\n",
            fake_hex,
        ),
        (
            "registry-scoped _authToken entry",
            f"//registry.example.org/:_{'authToken'}={fake_hex}\n",
            fake_hex,
        ),
        (
            "same-line benign lookup followed by real secret",
            f'{auth_lookup} other_{"auth"}="{fake_hex}"\n',
            fake_hex,
        ),
        (
            "trailing-slash uppercase vendor token",
            f"// {'fal-'}Ab/cdab/\n",
            "fal-" + "Ab/cdab/",
        ),
        (
            "trailing-slash digit vendor token",
            f"// {'fal-'}ab1/cdab/\n",
            "fal-" + "ab1/cdab/",
        ),
        (
            "double trailing slash vendor token",
            f"// {'npm-'}ab/cdab//\n",
            "npm-" + "ab/cdab//",
        ),
        (
            "16-char unbroken lowercase vendor token with trailing slash",
            f"// {'pk-'}abcdefghijklmnop/\n",
            "pk-" + "abcdefghijklmnop/",
        ),
        (
            "trailing slash followed by equals-value",
            f"// {'fal-'}ab/cdab/=AbCdEf123456\n",
            "AbCdEf123456",
        ),
    )
    for label, snippet, secret_fragment in blocked_cases:
        findings = check_text_for_credential_leaks("src/client.py", snippet)
        assert len(findings) == 1, f"Expected GIT_CREDENTIAL_LEAK for {label}"
        finding = findings[0]
        assert finding.code == "GIT_CREDENTIAL_LEAK", label
        assert finding.blocking is True, label
        assert secret_fragment not in finding.message, label
        assert secret_fragment not in finding.location, label


def test_docx_fingerprint_counts_placeholders_inside_headings(tmp_path: Path) -> None:
    """MINOR-3 regression: ``_fingerprint_docx`` counts placeholders inside headings
    as well as body paragraphs without altering ``heading_count``."""
    doc = tmp_path / "heading_template.docx"
    _make_docx(
        doc,
        body_xml=(
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr>'
            "<w:r><w:t>[INSERT TITLE]</w:t></w:r></w:p>"
            '<w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr>'
            "<w:r><w:t>TODO</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>Normal body paragraph.</w:t></w:r></w:p>"
        ),
    )
    pre = capture_structural_fingerprint(doc)
    assert pre is not None and pre.kind == "docx"
    assert pre.heading_count == 2
    assert pre.placeholder_count == 2

    # Fill only one heading placeholder -> differential TEMPLATE_PLACEHOLDER_REMAINING fires!
    _make_docx(
        doc,
        body_xml=(
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr>'
            "<w:r><w:t>Q1 Operating Review</w:t></w:r></w:p>"
            '<w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr>'
            "<w:r><w:t>TODO</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>Normal body paragraph.</w:t></w:r></w:p>"
        ),
    )
    findings = check_structural_preservation(doc, pre)
    assert [f.code for f in findings] == ["TEMPLATE_PLACEHOLDER_REMAINING"]
    assert findings[0].blocking is True


def test_run_git_text_isolates_system_gitconfig(tmp_path: Path, monkeypatch: object) -> None:
    """MINOR-1 regression: ``_run_git_text`` sets ``GIT_CONFIG_SYSTEM=/dev/null``."""
    import subprocess

    from local_operator.harness import artifact_integrity

    captured_env: dict[str, str] = {}

    def _fake_run(cmd: object, **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        env = kwargs.get("env")
        if isinstance(env, dict):
            captured_env.update({str(k): str(v) for k, v in env.items()})
        return subprocess.CompletedProcess(args=["git"], returncode=0, stdout=b"ok\n", stderr=b"")

    monkeypatch.setattr(subprocess, "run", _fake_run)  # type: ignore[attr-defined]
    out = artifact_integrity._run_git_text(tmp_path, ("status",))
    assert out == "ok\n"
    assert captured_env.get("GIT_CONFIG_SYSTEM") == "/dev/null"
    assert captured_env.get("GIT_TERMINAL_PROMPT") == "0"
    from local_operator.guardrails import git_launcher

    askpass = captured_env.get("GIT_ASKPASS")
    assert askpass == git_launcher.askpass_false()
    assert askpass and askpass.startswith("/")


def _pptx_unique_shape(
    shape_id: int,
    name: str,
    text: str,
    *,
    tx_box: bool = False,
    prst: str | None = None,
    ph_type: str | None = None,
    ph_idx: str | None = None,
) -> str:
    cnv_sp_pr = '<p:cNvSpPr txBox="1"/>' if tx_box else "<p:cNvSpPr/>"
    ph_attrs: list[str] = []
    if ph_type:
        ph_attrs.append(f'type="{ph_type}"')
    if ph_idx:
        ph_attrs.append(f'idx="{ph_idx}"')
    ph_xml = f"<p:ph {' '.join(ph_attrs)}/>" if ph_attrs else ""
    prst_xml = f'<a:prstGeom prst="{prst}"><a:avLst/></a:prstGeom>' if prst else ""
    return (
        "<p:sp>"
        f'<p:nvSpPr><p:cNvPr id="{shape_id}" name="{name}"/>{cnv_sp_pr}'
        f"<p:nvPr>{ph_xml}</p:nvPr></p:nvSpPr>"
        "<p:spPr>"
        '<a:xfrm><a:off x="914400" y="914400"/><a:ext cx="4000000" cy="1000000"/></a:xfrm>'
        f"{prst_xml}"
        "</p:spPr>"
        f"<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>{text}</a:t></a:r></a:p></p:txBody>"
        "</p:sp>"
    )


def _pptx_chart_frame(shape_id: int, name: str, rel_id: str) -> str:
    return (
        "<p:graphicFrame>"
        "<p:nvGraphicFramePr>"
        f'<p:cNvPr id="{shape_id}" name="{name}"/>'
        "<p:cNvGraphicFramePr/><p:nvPr/>"
        "</p:nvGraphicFramePr>"
        '<p:xfrm><a:off x="914400" y="1828800"/><a:ext cx="5000000" cy="3000000"/></p:xfrm>'
        "<a:graphic>"
        '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        '<c:chart xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        f'r:id="{rel_id}"/>'
        "</a:graphicData></a:graphic>"
        "</p:graphicFrame>"
    )


def test_pptx_chart_dropped_and_shape_id_turnover_preservation(tmp_path: Path) -> None:
    """Gen 16 Step 2.25: dropping a native PowerPoint chart on Slide 4 triggers blocking
    ``PPTX_CHART_DROPPED``, and wiping/redrawing >= 2 slides with fresh shape IDs
    (keeping shape count high) triggers deduplicated blocking ``PPTX_TEMPLATE_WIPED``."""
    deck = tmp_path / "board_deck_21.pptx"
    slide_names = [f"slide{i}.xml" for i in range(1, 22)]
    chart_rel = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart" '
        'Target="../charts/chart1.xml"/></Relationships>'
    )
    root_nv = (
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        "<p:grpSpPr/>"
    )

    def _template_slide(idx_1: int, *, include_chart: bool = False, prefix: str = "Q1") -> str:
        shapes = [
            _pptx_unique_shape(10 + k, f"Slot {idx_1}_{k}", f"{prefix} slide {idx_1} item {k}")
            for k in range(6)
        ]
        if include_chart:
            shapes.append(_pptx_chart_frame(99, "Doughnut Chart 1", "rId1"))
        return root_nv + "".join(shapes)

    orig_slides = {
        name: _template_slide(idx, include_chart=(idx == 4), prefix="Q1")
        for idx, name in enumerate(slide_names, start=1)
    }
    _make_pptx(
        deck,
        slide_files=orig_slides,
        slide_order=slide_names,
        slide_rels={"slide4.xml": chart_rel},
        extra_members={"ppt/charts/chart1.xml": _chart_xml("doughnutChart")},
    )
    pre = capture_structural_fingerprint(deck)
    assert pre is not None and pre.kind == "pptx"
    assert pre.slide_count == 21
    assert pre.total_charts == 1
    assert pre.slide_metrics[3][1] == 1
    assert len(pre.slide_shape_ids) == 21
    assert all(ident.split("|", 4)[1] != "1" for ident in pre.slide_shape_ids[0])
    assert len(pre.slide_shape_ids[0]) == 6
    assert "graphicFrame|99|chart||Doughnut Chart 1" in pre.slide_shape_ids[3]
    assert pre.is_libreoffice_saved is False

    # 1. In-place text & chart XML updates preserving shape IDs -> 0 findings!
    inplace_slides = {
        name: _template_slide(idx, include_chart=(idx == 4), prefix="Q2")
        for idx, name in enumerate(slide_names, start=1)
    }
    _make_pptx(
        deck,
        slide_files=inplace_slides,
        slide_order=slide_names,
        slide_rels={"slide4.xml": chart_rel},
        extra_members={"ppt/charts/chart1.xml": _chart_xml("doughnutChart")},
    )
    assert check_structural_preservation(deck, pre) == []

    # 2. Drop Slide 4 native chart via python-pptx `el.getparent().remove(el)` —
    #    XML <p:graphicFrame> is removed while the orphaned `/chart` relationship
    #    STILL remains in `slide4.xml.rels` -> MUST fire blocking PPTX_CHART_DROPPED!
    no_chart_slides = dict(inplace_slides)
    no_chart_slides["slide4.xml"] = _template_slide(4, include_chart=False, prefix="Q2") + "".join(
        _pptx_unique_shape(300 + k, f"SectorPolygon {k}", "", prst="rect") for k in range(8)
    )
    _make_pptx(
        deck,
        slide_files=no_chart_slides,
        slide_order=slide_names,
        slide_rels={"slide4.xml": chart_rel},
        extra_members={"ppt/charts/chart1.xml": _chart_xml("doughnutChart")},
    )
    post_orphan_rel = capture_structural_fingerprint(deck)
    assert post_orphan_rel is not None
    assert post_orphan_rel.total_charts == 0
    assert post_orphan_rel.slide_metrics[3][1] == 0
    chart_findings = check_structural_preservation(deck, pre)
    chart_dropped = [f for f in chart_findings if f.code == "PPTX_CHART_DROPPED"]
    assert len(chart_dropped) == 1
    assert chart_dropped[0].blocking is True
    assert chart_dropped[0].severity == "error"
    assert "Slide 4" in chart_dropped[0].location
    assert "Slide 4" in chart_dropped[0].message

    # 3. Wipe & redraw Slides 8, 9, 10, 12 with 10 fresh synthetic shape IDs (keeping count high!).
    wiped_targets = {8, 9, 10, 12}
    turnover_slides = dict(inplace_slides)
    for target_idx in wiped_targets:
        turnover_slides[f"slide{target_idx}.xml"] = root_nv + "".join(
            _pptx_unique_shape(500 + k, f"SyntheticRect {k}", f"Rebuilt {k}", prst="rect")
            for k in range(10)
        )
    _make_pptx(
        deck,
        slide_files=turnover_slides,
        slide_order=slide_names,
        slide_rels={"slide4.xml": chart_rel},
        extra_members={"ppt/charts/chart1.xml": _chart_xml("doughnutChart")},
    )
    wipe_findings = check_structural_preservation(deck, pre)
    wiped_codes = [f for f in wipe_findings if f.code == "PPTX_TEMPLATE_WIPED"]
    assert len(wiped_codes) == 1
    assert wiped_codes[0].blocking is True
    for s_num in ("Slide 8", "Slide 9", "Slide 10", "Slide 12"):
        assert s_num in wiped_codes[0].location

    # 4. Single rebuilt slide (< 2) does NOT false-trigger PPTX_TEMPLATE_WIPED.
    one_rebuilt = dict(inplace_slides)
    one_rebuilt["slide8.xml"] = turnover_slides["slide8.xml"]
    _make_pptx(
        deck,
        slide_files=one_rebuilt,
        slide_order=slide_names,
        slide_rels={"slide4.xml": chart_rel},
        extra_members={"ppt/charts/chart1.xml": _chart_xml("doughnutChart")},
    )
    assert check_structural_preservation(deck, pre) == []

    # 5. Simulated LibreOffice Impress round-trip save: monotonic cNvPr/@id
    #    renumbering + docProps/app.xml `<Application>LibreOffice/24.2</Application>`
    #    on intact slides -> 0 FP!
    lo_app_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/'
        'extended-properties">'
        "<Application>LibreOffice/24.2.7.2$Linux_X86_64</Application>"
        "</Properties>"
    )
    next_lo_id = 1000
    lo_slides: dict[str, str] = {}
    for idx, name in enumerate(slide_names, start=1):
        shapes: list[str] = []
        for k in range(6):
            next_lo_id += 1
            shapes.append(
                _pptx_unique_shape(next_lo_id, f"Slot {idx}_{k}", f"Q2 LO slide {idx} item {k}")
            )
        if idx == 4:
            next_lo_id += 1
            shapes.append(_pptx_chart_frame(next_lo_id, "Doughnut Chart 1", "rId1"))
        lo_slides[name] = root_nv + "".join(shapes)
    _make_pptx(
        deck,
        slide_files=lo_slides,
        slide_order=slide_names,
        slide_rels={"slide4.xml": chart_rel},
        extra_members={
            "ppt/charts/chart1.xml": _chart_xml("doughnutChart"),
            "docProps/app.xml": lo_app_xml,
        },
    )
    post_lo = capture_structural_fingerprint(deck)
    assert post_lo is not None and post_lo.is_libreoffice_saved is True
    assert check_structural_preservation(deck, pre) == []

    # 6. LibreOffice-saved deck that STILL drops shapes on >= 2 slides OR drops
    #    Slide 4's chart MUST STILL trigger PPTX_TEMPLATE_WIPED / PPTX_CHART_DROPPED!
    lo_wiped = dict(lo_slides)
    for target_idx in (8, 9, 10, 12):
        lo_wiped[f"slide{target_idx}.xml"] = root_nv + _pptx_unique_shape(
            9000 + target_idx, "OnlyShape", "Wiped"
        )
    lo_wiped["slide4.xml"] = root_nv + "".join(
        _pptx_unique_shape(8000 + k, f"Slot 4_{k}", f"Q2 {k}") for k in range(6)
    )
    _make_pptx(
        deck,
        slide_files=lo_wiped,
        slide_order=slide_names,
        slide_rels={"slide4.xml": chart_rel},
        extra_members={
            "ppt/charts/chart1.xml": _chart_xml("doughnutChart"),
            "docProps/app.xml": lo_app_xml,
        },
    )
    lo_bad_findings = check_structural_preservation(deck, pre)
    lo_bad_codes = {f.code for f in lo_bad_findings}
    assert "PPTX_CHART_DROPPED" in lo_bad_codes
    assert "PPTX_TEMPLATE_WIPED" in lo_bad_codes


def test_pptx_nested_group_chartex_and_default_name_wipe_detection(tmp_path: Path) -> None:
    """Regression tests for Wave 1 BLOCKER + MAJOR-3:
    1. Charts inside ``<p:grpSp>`` and Office 2016+ ``<mc:AlternateContent>``
       (``<cx:chart>``) are counted accurately without double-counting Fallback,
       and deleting them while leaving orphaned ``.rels`` entries fires ``PPTX_CHART_DROPPED``.
    2. Wiping ``python-pptx`` placeholder/textbox slides and redrawing synthetic
       AutoShapes (Rectangles/Ovals with reset IDs starting at 2) fires ``PPTX_TEMPLATE_WIPED``.
    """
    deck = tmp_path / "nested_and_default.pptx"
    ns_mc = "http://schemas.openxmlformats.org/markup-compatibility/2006"
    ns_cx = "http://schemas.microsoft.com/office/drawing/2014/chartex"
    ns_r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    root_nv = (
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        "<p:grpSpPr/>"
    )
    grouped_chart_xml = (
        "<p:grpSp>"
        '<p:nvGrpSpPr><p:cNvPr id="50" name="Chart Group"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        "<p:grpSpPr/>" + _pptx_chart_frame(51, "Grouped Bar Chart", "rId1") + "</p:grpSp>"
    )
    chartex_alt_xml = (
        f'<mc:AlternateContent xmlns:mc="{ns_mc}">'
        '<mc:Choice Requires="cx1">'
        "<p:graphicFrame>"
        "<p:nvGraphicFramePr>"
        '<p:cNvPr id="60" name="Waterfall ChartEx"/><p:cNvGraphicFramePr/><p:nvPr/>'
        "</p:nvGraphicFramePr>"
        '<p:xfrm><a:off x="914400" y="914400"/><a:ext cx="4000000" cy="3000000"/></p:xfrm>'
        "<a:graphic>"
        f'<a:graphicData uri="{ns_cx}">'
        f'<cx:chart xmlns:cx="{ns_cx}" xmlns:r="{ns_r}" r:id="rId2"/>'
        "</a:graphicData></a:graphic></p:graphicFrame>"
        "</mc:Choice>"
        "<mc:Fallback>"
        + _pptx_unique_shape(61, "Fallback Box", "Upgrade PowerPoint", prst="rect")
        + "</mc:Fallback>"
        "</mc:AlternateContent>"
    )
    slide_rels_both = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart" '
        'Target="../charts/chart1.xml"/>'
        '<Relationship Id="rId2" '
        'Type="http://schemas.microsoft.com/office/2014/relationships/chartEx" '
        'Target="../charts/chartEx1.xml"/>'
        "</Relationships>"
    )

    def _default_template_slide(idx: int) -> str:
        parts = [
            _pptx_unique_shape(2, "Title 1", f"Slide {idx} Title", ph_type="title"),
            _pptx_unique_shape(3, "Content Placeholder 2", f"Slide {idx} Body", ph_idx="1"),
            _pptx_unique_shape(4, "TextBox 3", "KPI A", tx_box=True, prst="rect"),
            _pptx_unique_shape(5, "TextBox 4", "KPI B", tx_box=True, prst="rect"),
            _pptx_unique_shape(6, "TextBox 5", "KPI C", tx_box=True, prst="rect"),
        ]
        if idx == 1:
            parts.append(grouped_chart_xml)
        elif idx == 2:
            parts.append(chartex_alt_xml)
        return root_nv + "".join(parts)

    slide_names = [f"slide{i}.xml" for i in range(1, 6)]
    orig_slides = {name: _default_template_slide(i) for i, name in enumerate(slide_names, start=1)}
    _make_pptx(
        deck,
        slide_files=orig_slides,
        slide_order=slide_names,
        slide_rels={"slide1.xml": slide_rels_both, "slide2.xml": slide_rels_both},
        extra_members={
            "ppt/charts/chart1.xml": _chart_xml("barChart"),
            "ppt/charts/chartEx1.xml": "<cx:chartSpace/>",
        },
    )
    pre = capture_structural_fingerprint(deck)
    assert pre is not None
    # Slide 1 has 1 grouped chart; Slide 2 has 1 chartEx inside AlternateContent
    # (NOT double-counted with Fallback).
    assert pre.total_charts == 2
    assert pre.slide_metrics[0][1] == 1
    assert pre.slide_metrics[1][1] == 1
    assert pre.slide_metrics[1][0] == 6  # 5 shapes + 1 Choice graphicFrame (Fallback excluded)

    # Drop BOTH charts from XML while keeping orphaned chart/chartEx rels intact!
    dropped_slides = dict(orig_slides)
    dropped_slides["slide1.xml"] = root_nv + "".join(
        [
            _pptx_unique_shape(2, "Title 1", "Slide 1 Title", ph_type="title"),
            _pptx_unique_shape(3, "Content Placeholder 2", "Slide 1 Body", ph_idx="1"),
            _pptx_unique_shape(4, "TextBox 3", "KPI A", tx_box=True, prst="rect"),
            _pptx_unique_shape(5, "TextBox 4", "KPI B", tx_box=True, prst="rect"),
            _pptx_unique_shape(6, "TextBox 5", "KPI C", tx_box=True, prst="rect"),
        ]
    )
    dropped_slides["slide2.xml"] = root_nv + "".join(
        [
            _pptx_unique_shape(2, "Title 1", "Slide 2 Title", ph_type="title"),
            _pptx_unique_shape(3, "Content Placeholder 2", "Slide 2 Body", ph_idx="1"),
            _pptx_unique_shape(4, "TextBox 3", "KPI A", tx_box=True, prst="rect"),
            _pptx_unique_shape(5, "TextBox 4", "KPI B", tx_box=True, prst="rect"),
            _pptx_unique_shape(6, "TextBox 5", "KPI C", tx_box=True, prst="rect"),
        ]
    )
    _make_pptx(
        deck,
        slide_files=dropped_slides,
        slide_order=slide_names,
        slide_rels={"slide1.xml": slide_rels_both, "slide2.xml": slide_rels_both},
        extra_members={
            "ppt/charts/chart1.xml": _chart_xml("barChart"),
            "ppt/charts/chartEx1.xml": "<cx:chartSpace/>",
        },
    )
    drop_findings = check_structural_preservation(deck, pre)
    dropped_chart = [f for f in drop_findings if f.code == "PPTX_CHART_DROPPED"]
    assert len(dropped_chart) == 1
    assert "Slide 1" in dropped_chart[0].location
    assert "Slide 2" in dropped_chart[0].location

    # Wipe Slides 3, 4, 5 and redraw AutoShape Rectangles/Ovals with reset IDs 2..7!
    wiped_auto = dict(orig_slides)
    for s_idx in (3, 4, 5):
        wiped_auto[f"slide{s_idx}.xml"] = root_nv + "".join(
            _pptx_unique_shape(
                2 + k,
                f"Rectangle {k + 1}" if k % 2 == 0 else f"Oval {k + 1}",
                f"Bar {k}",
                prst="rect" if k % 2 == 0 else "ellipse",
            )
            for k in range(6)
        )
    _make_pptx(
        deck,
        slide_files=wiped_auto,
        slide_order=slide_names,
        slide_rels={"slide1.xml": slide_rels_both, "slide2.xml": slide_rels_both},
        extra_members={
            "ppt/charts/chart1.xml": _chart_xml("barChart"),
            "ppt/charts/chartEx1.xml": "<cx:chartSpace/>",
        },
    )
    auto_findings = check_structural_preservation(deck, pre)
    wiped_auto_findings = [f for f in auto_findings if f.code == "PPTX_TEMPLATE_WIPED"]
    assert len(wiped_auto_findings) == 1
    for label in ("Slide 3", "Slide 4", "Slide 5"):
        assert label in wiped_auto_findings[0].location


def test_xlsx_formula_cache_stale_differential_and_libreoffice_availability(
    tmp_path: Path, monkeypatch: object
) -> None:
    """Gen 16 Step 2.25: ``XLSX_FORMULA_CACHE_STALE`` is differential on edits,
    catches new uncached workbooks, and blocks iff ``soffice``/``libreoffice`` is on PATH."""
    import shutil

    wb = tmp_path / "model.xlsx"
    cached_sheet = (
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetData><row r="1">'
        '<c r="A1"><v>10</v></c>'
        '<c r="B1"><f>SUM(A1:A1)</f><v>10</v></c>'
        '<c r="C1" t="str"><f>IF(A1=0,"","ok")</f><v/></c>'
        "</row></sheetData></worksheet>"
    )
    uncached_sheet = (
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetData><row r="1">'
        '<c r="A1"><v>10</v></c>'
        '<c r="B1"><f>SUM(A1:A1)</f></c>'
        '<c r="C1"><f>A1*2</f></c>'
        "</row></sheetData></worksheet>"
    )
    _make_xlsx(wb, sheets=[("Summary", cached_sheet)])
    pre = capture_structural_fingerprint(wb)
    assert pre is not None and pre.kind == "xlsx"
    assert pre.missing_cached_formula_count == 0
    assert check_structural_preservation(wb, pre) == []

    # Simulate openpyxl save stripping <v> cached values.
    _make_xlsx(wb, sheets=[("Summary", uncached_sheet)])

    # With soffice on PATH -> blocking error with LibreOffice recalc hint.
    monkeypatch.setattr(  # type: ignore[attr-defined]
        shutil, "which", lambda name: "/usr/bin/soffice" if name == "soffice" else None
    )
    err_findings = check_structural_preservation(wb, pre)
    assert [f.code for f in err_findings] == ["XLSX_FORMULA_CACHE_STALE"]
    assert err_findings[0].severity == "error"
    assert err_findings[0].blocking is True
    assert "-env:UserInstallation=" in err_findings[0].remediation_hint

    # Without soffice/libreoffice -> advisory non-blocking warning.
    monkeypatch.setattr(shutil, "which", lambda _name: None)  # type: ignore[attr-defined]
    warn_findings = check_structural_preservation(wb, pre)
    assert [f.code for f in warn_findings] == ["XLSX_FORMULA_CACHE_STALE"]
    assert warn_findings[0].severity == "warning"
    assert warn_findings[0].blocking is False

    # Strictly differential: untouched legacy file with pre-existing missing <v> -> 0 findings!
    pre_legacy = capture_structural_fingerprint(wb)
    assert pre_legacy is not None and pre_legacy.missing_cached_formula_count == 2
    monkeypatch.setattr(  # type: ignore[attr-defined]
        shutil, "which", lambda name: "/usr/bin/libreoffice" if name == "libreoffice" else None
    )
    assert check_structural_preservation(wb, pre_legacy) == []

    # Newly created workbook (pre=None) -> blocking error when LibreOffice is present.
    new_findings = check_xlsx_formula_cache(wb, pre=None)
    assert [f.code for f in new_findings] == ["XLSX_FORMULA_CACHE_STALE"]
    assert new_findings[0].blocking is True
    assert new_findings[0].severity == "error"

    # Once recalculated with cached <v> values -> clean!
    _make_xlsx(wb, sheets=[("Summary", cached_sheet)])
    assert check_xlsx_formula_cache(wb, pre=None) == []
    assert check_structural_preservation(wb, pre) == []


def test_orphan_deliverable_renames_zero_fp(tmp_path: Path) -> None:
    """Gen 16 Step 2.25: ``DELIVERABLE_ORPHAN_RENAME`` blocks unrequested sibling copies
    while allowing explicitly requested new names, in-place edits, and baseline files."""
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    orig = desktop / "q1_board_deck.pptx"
    renamed = desktop / "q2_board_deck.pptx"
    orig.write_bytes(b"orig")
    renamed.write_bytes(b"renamed")
    orig_stat = (orig.stat().st_mtime_ns, orig.stat().st_size)
    renamed_stat = (renamed.stat().st_mtime_ns, renamed.stat().st_size)

    # 1. Read orig (untouched) + create unrequested sibling renamed -> blocking!
    findings = check_orphan_deliverable_renames(
        ["Desktop/q1_board_deck.pptx"],
        [renamed],
        cwd=tmp_path,
        request_text="Update the Q1 board deck on Desktop with Q2 numbers.",
        baseline_stats={"Desktop/q1_board_deck.pptx": orig_stat},
    )
    assert [f.code for f in findings] == ["DELIVERABLE_ORPHAN_RENAME"]
    assert findings[0].blocking is True
    assert findings[0].severity == "error"
    assert "q1_board_deck.pptx" in findings[0].message
    assert "q2_board_deck.pptx" in findings[0].message

    # 2. Request explicitly names new filename or stem -> 0 findings!
    assert (
        check_orphan_deliverable_renames(
            ["Desktop/q1_board_deck.pptx"],
            [renamed],
            cwd=tmp_path,
            request_text="Update the deck and save as q2_board_deck.pptx.",
            baseline_stats={"Desktop/q1_board_deck.pptx": orig_stat},
        )
        == []
    )
    assert (
        check_orphan_deliverable_renames(
            ["Desktop/q1_board_deck.pptx"],
            [renamed],
            cwd=tmp_path,
            request_text="Produce q2_board_deck in Desktop.",
            baseline_stats={"Desktop/q1_board_deck.pptx": orig_stat},
        )
        == []
    )

    # 3. Updating orig in place (even alongside another file) -> 0 findings!
    assert (
        check_orphan_deliverable_renames(
            ["Desktop/q1_board_deck.pptx"],
            [orig, renamed],
            cwd=tmp_path,
            request_text="Update the Q1 board deck on Desktop.",
            baseline_stats={"Desktop/q1_board_deck.pptx": orig_stat},
        )
        == []
    )

    # 4. Sibling already existed in baseline_stats -> not brand new -> 0 findings!
    assert (
        check_orphan_deliverable_renames(
            ["Desktop/q1_board_deck.pptx"],
            [renamed],
            cwd=tmp_path,
            request_text="Update the Q1 board deck on Desktop.",
            baseline_stats={
                "Desktop/q1_board_deck.pptx": orig_stat,
                "Desktop/q2_board_deck.pptx": renamed_stat,
            },
        )
        == []
    )

    # 5. Different directory or different extension -> 0 findings!
    other_dir = tmp_path / "Documents"
    other_dir.mkdir()
    other_pptx = other_dir / "q2_board_deck.pptx"
    other_pptx.write_bytes(b"other")
    pdf_copy = desktop / "q2_board_deck.pdf"
    pdf_copy.write_bytes(b"%PDF")
    assert (
        check_orphan_deliverable_renames(
            ["Desktop/q1_board_deck.pptx"],
            [other_pptx, pdf_copy],
            cwd=tmp_path,
            request_text="Update the Q1 board deck on Desktop.",
            baseline_stats={"Desktop/q1_board_deck.pptx": orig_stat},
        )
        == []
    )

    # 6. Request explicitly asks for a brand-new/separate deliverable (or forbids
    #    modifying input) without naming the exact output filename -> 0 FP!
    raw_in = desktop / "raw_sales.xlsx"
    new_out = desktop / "quarterly_summary.xlsx"
    raw_in.write_bytes(b"raw")
    new_out.write_bytes(b"summary")
    raw_stat = (raw_in.stat().st_mtime_ns, raw_in.stat().st_size)
    for new_prompt in (
        "Analyze raw_sales.xlsx on Desktop and create a new Excel workbook with charts.",
        "Read raw_sales.xlsx and save a copy with summary charts.",
        "Analyze raw_sales.xlsx (do not modify it) and write a report.",
    ):
        assert (
            check_orphan_deliverable_renames(
                ["Desktop/raw_sales.xlsx"],
                [new_out],
                cwd=tmp_path,
                request_text=new_prompt,
                baseline_stats={"Desktop/raw_sales.xlsx": raw_stat},
            )
            == []
        )

    # Counter-check: asking to "create a new slide" inside the existing deck MUST
    # STILL catch an unrequested sibling copy!
    slide_add_findings = check_orphan_deliverable_renames(
        ["Desktop/q1_board_deck.pptx"],
        [renamed],
        cwd=tmp_path,
        request_text="Update the Q1 board deck on Desktop and create a new slide for Q2 risks.",
        baseline_stats={"Desktop/q1_board_deck.pptx": orig_stat},
    )
    assert [f.code for f in slide_add_findings] == ["DELIVERABLE_ORPHAN_RENAME"]

    # 7. Indirect in-place update: orig changed on disk relative to baseline_stats
    #    even though orig was omitted from mutated_files -> 0 FP!
    orig.write_bytes(b"orig-updated-indirectly-in-place")
    assert (
        check_orphan_deliverable_renames(
            ["Desktop/q1_board_deck.pptx"],
            [renamed],
            cwd=tmp_path,
            request_text="Update the Q1 board deck on Desktop.",
            baseline_stats={"Desktop/q1_board_deck.pptx": orig_stat},
        )
        == []
    )


def test_gen17_backup_hint_adaptive_budget_and_scratch_xlsx_exclusion(tmp_path: Path) -> None:
    """Gen 17 Pillar 1:
    1. ``check_structural_preservation(..., backup_path=...)`` appends the exact
       preserved-template hint for ``PPTX_TEMPLATE_WIPED`` (both 1a and 1b),
       ``PPTX_CHART_DROPPED``, and ``XLSX_CHART_DROPPED`` iff the backup exists.
    2. ``compute_step225_repair_budget`` keeps 12 for normal findings and scales
       adaptively (3 slides -> 14, 4 -> 16, 5+ -> 18, >=2 structural -> >=16).
    3. ``is_scratch_xlsx_for_cache_check`` excludes unmentioned scratch workbooks
       while keeping named deliverables and standalone non-scratch workbooks blocking.
    """
    from local_operator.harness.artifact_integrity import (
        IntegrityFinding,
        compute_step225_repair_budget,
        is_scratch_xlsx_for_cache_check,
    )

    def _shape_xml(sid: int, name: str, text: str) -> str:
        return (
            "<p:sp>"
            f'<p:nvSpPr><p:cNvPr id="{sid}" name="{name}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            "<p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>"
            f"<a:p><a:r><a:t>{text}</a:t></a:r></a:p>"
            "</p:txBody></p:sp>"
        )

    rich_slide = "".join(_shape_xml(i + 2, f"Box{i}", f"Item {i}") for i in range(6))
    chart_frame = (
        "<p:graphicFrame>"
        '<p:nvGraphicFramePr><p:cNvPr id="90" name="Chart 1"/>'
        "<p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr>"
        '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        '<c:chart xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'r:id="rId1"/>'
        "</a:graphicData></a:graphic></p:graphicFrame>"
    )
    chart_rel = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart" '
        'Target="../charts/chart1.xml"/></Relationships>'
    )
    chart_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        "<c:chart><c:plotArea><c:barChart/></c:plotArea></c:chart></c:chartSpace>"
    )

    deck = tmp_path / "board.pptx"
    _make_pptx(
        deck,
        slide_files={
            "slide1.xml": rich_slide + chart_frame,
            "slide2.xml": rich_slide,
            "slide3.xml": rich_slide,
            "slide4.xml": rich_slide,
        },
        slide_order=["slide1.xml", "slide2.xml", "slide3.xml", "slide4.xml"],
        slide_rels={"slide1.xml": chart_rel},
        extra_members={"ppt/charts/chart1.xml": chart_xml},
    )
    pre_deck = capture_structural_fingerprint(deck)
    assert pre_deck is not None
    backup_deck = tmp_path / "backups" / "abcd1234_board.pptx"
    backup_deck.parent.mkdir(parents=True)
    backup_deck.write_bytes(deck.read_bytes())

    # 1a. Wipe all 4 slides + drop chart -> BOTH findings get backup hint + affected_count=4!
    minimal_slide = _shape_xml(2, "OnlyTitle", "Wiped")
    _make_pptx(
        deck,
        slide_files={f"slide{i}.xml": minimal_slide for i in range(1, 5)},
        slide_order=[f"slide{i}.xml" for i in range(1, 5)],
    )
    findings_with_backup = check_structural_preservation(deck, pre_deck, backup_path=backup_deck)
    by_code = {f.code: f for f in findings_with_backup}
    assert set(by_code) == {"PPTX_TEMPLATE_WIPED", "PPTX_CHART_DROPPED"}
    assert by_code["PPTX_TEMPLATE_WIPED"].affected_count == 4
    expected_snippet = (
        f"Original pre-mutation template copy preserved at {backup_deck} — "
        "copy/extract untouched slides or charts from it and edit existing "
        "XML shapes/data in place."
    )
    assert expected_snippet in by_code["PPTX_TEMPLATE_WIPED"].remediation_hint
    assert expected_snippet in by_code["PPTX_CHART_DROPPED"].remediation_hint

    # Missing backup path -> no backup sentence appended.
    findings_no_backup = check_structural_preservation(
        deck, pre_deck, backup_path=tmp_path / "does_not_exist.pptx"
    )
    assert all(
        "Original pre-mutation template copy" not in f.remediation_hint for f in findings_no_backup
    )

    # 1b. Shape-ID turnover wipe (same shape count, brand-new IDs) also gets backup hint.
    rebuilt_slide = "".join(_shape_xml(i + 500, f"NewBox{i}", f"Redrawn {i}") for i in range(6))
    _make_pptx(
        deck,
        slide_files={
            "slide1.xml": rebuilt_slide + chart_frame,
            "slide2.xml": rebuilt_slide,
            "slide3.xml": rebuilt_slide,
            "slide4.xml": rebuilt_slide,
        },
        slide_order=["slide1.xml", "slide2.xml", "slide3.xml", "slide4.xml"],
        slide_rels={"slide1.xml": chart_rel},
        extra_members={"ppt/charts/chart1.xml": chart_xml},
    )
    rebuilt_findings = check_structural_preservation(deck, pre_deck, backup_path=backup_deck)
    assert [f.code for f in rebuilt_findings] == ["PPTX_TEMPLATE_WIPED"]
    assert rebuilt_findings[0].affected_count == 4
    assert expected_snippet in rebuilt_findings[0].remediation_hint

    # 1c. XLSX_CHART_DROPPED gets backup hint when backup exists.
    wb = tmp_path / "model.xlsx"
    sheet_xml = (
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetData><row r="1"><c r="A1"><v>1</v></c></row></sheetData></worksheet>'
    )
    _make_xlsx(wb, sheets=[("S1", sheet_xml)], charts={"xl/charts/chart1.xml": chart_xml})
    pre_wb = capture_structural_fingerprint(wb)
    assert pre_wb is not None
    backup_wb = tmp_path / "backups" / "11223344_model.xlsx"
    backup_wb.write_bytes(wb.read_bytes())
    _make_xlsx(wb, sheets=[("S1", sheet_xml)])
    wb_findings = check_structural_preservation(wb, pre_wb, backup_path=backup_wb)
    assert [f.code for f in wb_findings] == ["XLSX_CHART_DROPPED"]
    assert f"Original pre-mutation template copy preserved at {backup_wb}" in (
        wb_findings[0].remediation_hint
    )

    # 1d. TEX_STRUCTURE_DROPPED does NOT append the OOXML backup hint.
    tex = tmp_path / "report.tex"
    tex.write_text(r"\begin{itemize}\item A\end{itemize}", encoding="utf-8")
    pre_tex = capture_structural_fingerprint(tex)
    assert pre_tex is not None
    tex.write_text("Plain prose only.", encoding="utf-8")
    tex_findings = check_structural_preservation(tex, pre_tex, backup_path=backup_deck)
    assert [f.code for f in tex_findings] == ["TEX_STRUCTURE_DROPPED"]
    assert all(
        "Original pre-mutation template copy" not in f.remediation_hint for f in tex_findings
    )

    # 2. Adaptive Step 2.25 repair budget matrix (Gen 21B: restored base 12, max 16).
    syntax_err = IntegrityFinding(code="PYTHON_SYNTAX_ERROR", severity="error", path="a.py")
    assert compute_step225_repair_budget([syntax_err]) == 12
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
                IntegrityFinding(
                    code="PPTX_TEMPLATE_WIPED", severity="error", path="d.pptx", affected_count=9
                )
            ]
        )
        == 16
    )
    # Message fallback when affected_count=0:
    assert (
        compute_step225_repair_budget(
            [
                IntegrityFinding(
                    code="PPTX_TEMPLATE_WIPED",
                    severity="error",
                    path="d.pptx",
                    message="Presentation template structure was wiped on 4/8 slide(s): Slide 1.",
                )
            ]
        )
        == 14
    )
    # >=2 distinct blocking structural findings -> max 16.
    assert (
        compute_step225_repair_budget(
            [
                IntegrityFinding(
                    code="PPTX_TEMPLATE_WIPED", severity="error", path="d.pptx", affected_count=2
                ),
                IntegrityFinding(code="PPTX_CHART_DROPPED", severity="error", path="d.pptx"),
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
    # Non-blocking warnings never expand budget.
    assert (
        compute_step225_repair_budget(
            [
                IntegrityFinding(code="PPTX_CHART_DROPPED", severity="error", path="d.pptx"),
                IntegrityFinding(
                    code="XLSX_CHART_DROPPED", severity="warning", path="m.xlsx", blocking=False
                ),
            ]
        )
        == 12
    )

    # 3. Scratch-workbook FP exclusion matrix.
    ws_root = tmp_path / "home"
    stage1 = ws_root / "x" / "out" / "stage1.xlsx"
    stage1.parent.mkdir(parents=True)
    stage1.write_bytes(b"x")
    deliverable = ws_root / "Desktop" / "FY26_GTM_Planning_Model_Broken.xlsx"
    deliverable.parent.mkdir(parents=True)
    deliverable.write_bytes(b"y")
    helper_xl = ws_root / "Desktop" / "helper.xlsx"
    helper_xl.write_bytes(b"z")

    assert is_scratch_xlsx_for_cache_check(
        stage1,
        cwd=ws_root,
        request_text="Fix FY26_GTM_Planning_Model_Broken.xlsx on Desktop.",
        final_text="Updated Desktop/FY26_GTM_Planning_Model_Broken.xlsx.",
        has_other_primary_xlsx=True,
    )
    # Even standalone, unambiguously temporary stem ("stage1") not named in
    # request/final -> excluded.
    assert is_scratch_xlsx_for_cache_check(
        stage1,
        cwd=ws_root,
        request_text="Build the model.",
        final_text="Done.",
        has_other_primary_xlsx=False,
    )
    # Named in request OR final_text -> NEVER excluded!
    assert not is_scratch_xlsx_for_cache_check(
        stage1,
        cwd=ws_root,
        request_text="Write the summary to stage1.xlsx.",
        final_text="Done.",
        has_other_primary_xlsx=True,
    )
    assert not is_scratch_xlsx_for_cache_check(
        stage1,
        cwd=ws_root,
        request_text="Build the model.",
        final_text="Saved final output to x/out/stage1.xlsx.",
        has_other_primary_xlsx=True,
    )
    # Generic unmentioned helper alongside a primary xlsx -> excluded.
    assert is_scratch_xlsx_for_cache_check(
        helper_xl,
        cwd=ws_root,
        request_text="Fix FY26_GTM_Planning_Model_Broken.xlsx.",
        final_text="Done.",
        has_other_primary_xlsx=True,
    )
    # Standalone non-scratch workbook directly under ws_root -> NEVER excluded (even under /tmp!).
    standalone = ws_root / "sales.xlsx"
    standalone.write_bytes(b"s")
    assert not is_scratch_xlsx_for_cache_check(
        standalone,
        cwd=ws_root,
        request_text="",
        final_text="",
        has_other_primary_xlsx=False,
    )
    # Wave 1 MAJOR-3: ordinary standalone deliverable words (work, out, draft,
    # backup) MUST NOT be exempted when has_other_primary_xlsx=False.
    for rel_deliverable in (
        "Desktop/work_schedule.xlsx",
        "Desktop/cash_out_forecast.xlsx",
        "out/q3_financial_model.xlsx",
        "Documents/work/q4_budget.xlsx",
        "Desktop/q3_draft.xlsx",
        "Desktop/q3_backup.xlsx",
    ):
        cand = ws_root / rel_deliverable
        cand.parent.mkdir(parents=True, exist_ok=True)
        cand.write_bytes(b"d")
        assert not is_scratch_xlsx_for_cache_check(
            cand,
            cwd=ws_root,
            request_text="Build the requested spreadsheet with formulas.",
            final_text="Done, saved to the workspace.",
            has_other_primary_xlsx=False,
        ), f"Standalone deliverable {rel_deliverable} must NOT be exempted"
    # Standalone unambiguous scratch/temp/intermediate tokens remain exempted.
    for rel_scratch in (
        "tmp/check.xlsx",
        "scratch/calc.xlsx",
        "Desktop/intermediate_v1.xlsx",
    ):
        cand = ws_root / rel_scratch
        cand.parent.mkdir(parents=True, exist_ok=True)
        cand.write_bytes(b"t")
        assert is_scratch_xlsx_for_cache_check(
            cand,
            cwd=ws_root,
            request_text="Build the model.",
            final_text="Done.",
            has_other_primary_xlsx=False,
        ), f"Standalone scratch workbook {rel_scratch} should be exempted"


def test_credential_leaks_release_quoted_multiword_auth_values() -> None:
    """Field case 2026-12-17: the shared ``npmrc-auth-token`` guard releases a quoted,
    multi-word ``*_AUTH`` value (a Cloud Logging filter in a runbook) and nothing else."""
    dq, sq = '"', "'"
    field_filter = (
        "resource.type="
        + dq
        + "service_account"
        + dq
        + " AND protoPayload.methodName="
        + dq
        + "GenerateAccessToken"
        + dq
        + " AND protoPayload.authenticationInfo.principalEmail="
        + dq
        + "sa@proj.iam.gserviceaccount.com"
        + dq
    )
    field = "GAT" + "_AUTH=" + sq + field_filter + sq
    assert check_text_for_credential_leaks("docs/runbook.md", f"# Runbook\n\n{field}\n") == []

    b64 = "dG9rZW4xMjM0" + "NTY3ODkw"
    npm_token = "npm" + "_" + "A1b2C3d4E5f6G7h8I9j0" + "K1l2M3n4O5p6Q7r8"
    for risky in (
        "FOO" + "_AUTH=" + sq + b64 + sq,
        "FOO" + "_AUTH=" + dq + "dG9rZW4xMjM0 NTY3ODkw",
        "_auth" + "=" + sq + "dG9rZW4xMjM0 NTY3ODkw" + sq,
        "//registry.npmjs.org/:" + "_authToken=" + sq + "dG9rZW4xMjM0 NTY3ODkw" + sq,
        "FOO" + "_AUTH=" + sq + npm_token + " x" + sq,
    ):
        findings = check_text_for_credential_leaks("docs/runbook.md", f"{risky}\n")
        assert findings, risky
        assert all(b64 not in f.message and npm_token not in f.message for f in findings)


# Round-1 review on PR #5399 (R1-1): credential-shaped `*_AUTH` values whose
# secret sits in the 2nd/3rd word or an inner pair must stay blocked. Every
# token is built by concatenation so this file never carries a credential shape.
_R11_TOK = "Zq7" + "Lm2Xp9Rt4Vb8Nc1Kd6Hs3Jw5Fy0Ga" + "Ue4TiOo9Pq"
_R11_UUID = "3f2b9c1e" + "-4d5a-4b6c-9e8f-" + "1a2b3c4d5e6f"
_R11_B64 = "dG9rZW4xMjM0" + "NTY3ODkw"
_R11_SHORT_B64 = "dXNlcjpwYXNz" + "=="
_R11_HEX = "9f86d081884c7d65" + "9a2feaa0c55ad015"
_R11_SID = "AC" + _R11_HEX[::-1]
_R11_PW = "hunter2" + "Pass9"
_R11_CREDENTIAL_LINES = (
    "API" + "_AUTH" + '="Bearer ' + _R11_TOK + '"',
    "SPLUNK" + "_AUTH" + '="Splunk ' + _R11_UUID + '"',
    "SF" + "_AUTH" + '="OAuth ' + _R11_TOK + '"',
    "export SERVICE" + "_AUTH" + '="Basic ' + _R11_B64 + '"',
    "NPM" + "_AUTH" + '="' + _R11_SHORT_B64 + ' x"',
    "NPM_CONFIG_" + "_AUTH" + '="' + _R11_SHORT_B64 + ' x"',
    "export NPM" + "_AUTH" + "='" + _R11_B64 + " # rotated'",
    "HDR" + "_AUTH" + '="Authorization: Bearer ' + _R11_TOK + '"',
    "PROXY" + "_AUTH" + '="Proxy-Authorization: Basic ' + _R11_B64 + '"',
    "AZ" + "_AUTH" + '="SharedKey acct:' + _R11_TOK + '"',
    "REDIS" + "_AUTH" + '="default ' + _R11_PW + '"',
    "TWILIO" + "_AUTH" + '="' + _R11_SID + " " + _R11_HEX + '"',
    "GIT" + "_AUTH" + '="x-access-token ' + _R11_TOK + '"',
    "FOO" + "_AUTH" + '="' + _R11_TOK + " " + _R11_TOK + '"',
    "DB" + "_AUTH" + '="--password ' + _R11_PW + '"',
    "FOO" + "_AUTH" + '="' + _R11_HEX + ' prod"',
    "PG" + "_AUTH" + '="host=db user=app password=' + _R11_PW + '"',
    "KAFKA" + "_AUTH" + '=\'PlainLoginModule required username="app" password="' + _R11_PW + "\";'",
    "DOCKER"
    + "_AUTH"
    + '=\'{"auths": {"registry.example.com": {"auth": "'
    + _R11_SHORT_B64
    + "\"}}}'",
    "FOO" + "_AUTHTOKEN" + '="' + _R11_B64 + ' x"',
    "BASIC" + "_AUTH" + '="admin ' + _R11_PW + '"',
)


def test_r1_1_credential_shaped_auth_values_stay_blocked_in_artifacts() -> None:
    for line in _R11_CREDENTIAL_LINES:
        findings = check_text_for_credential_leaks("scripts/env.sh", f"{line}\n")
        assert findings, line


def test_mlt_native_shotcut_timewarp_producer_resolves_resource(tmp_path: Path) -> None:
    """Native Shotcut ``timewarp`` producers use ``<speed>:<path>`` in ``resource``
    and optionally bare ``<path>`` in ``warp_resource``: existing clips must pass
    without false-positive ``MLT_BROKEN_RESOURCE`` and missing clips must flag it."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"mp4-bytes")

    # 1. resource="2.0:clip.mp4" (no warp_resource) -> passes when clip exists.
    mlt_speed = tmp_path / "speed_ok.mlt"
    mlt_speed.write_text(
        '<mlt><producer id="p0"><property name="mlt_service">timewarp</property>'
        '<property name="resource">2.0:clip.mp4</property></producer>'
        '<tractor id="t0"><multitrack><track producer="p0"/></multitrack></tractor></mlt>',
        encoding="utf-8",
    )
    assert check_artifact_integrity(mlt_speed) == []

    # 2. resource="-0.5:clip.mp4" + warp_resource="clip.mp4" -> passes when clip exists.
    mlt_warp = tmp_path / "warp_ok.mlt"
    mlt_warp.write_text(
        '<mlt><producer id="p0"><property name="mlt_service">timewarp</property>'
        '<property name="resource">-0.5:clip.mp4</property>'
        '<property name="warp_resource">clip.mp4</property></producer>'
        '<tractor id="t0"><multitrack><track producer="p0"/></multitrack></tractor></mlt>',
        encoding="utf-8",
    )
    assert check_artifact_integrity(mlt_warp) == []

    # 3. Missing clip in both forms -> flags blocking MLT_BROKEN_RESOURCE.
    mlt_speed_missing = tmp_path / "speed_missing.mlt"
    mlt_speed_missing.write_text(
        '<mlt><producer id="p0"><property name="mlt_service">timewarp</property>'
        '<property name="resource">2.0:missing.mp4</property></producer>'
        '<tractor id="t0"><multitrack><track producer="p0"/></multitrack></tractor></mlt>',
        encoding="utf-8",
    )
    findings_speed = check_artifact_integrity(mlt_speed_missing)
    assert [f.code for f in findings_speed if f.blocking] == ["MLT_BROKEN_RESOURCE"]

    mlt_warp_missing = tmp_path / "warp_missing.mlt"
    mlt_warp_missing.write_text(
        '<mlt><producer id="p0"><property name="mlt_service">timewarp</property>'
        '<property name="resource">2.0:clip.mp4</property>'
        '<property name="warp_resource">missing.mp4</property></producer>'
        '<tractor id="t0"><multitrack><track producer="p0"/></multitrack></tractor></mlt>',
        encoding="utf-8",
    )
    findings_warp = check_artifact_integrity(mlt_warp_missing)
    assert [f.code for f in findings_warp if f.blocking] == ["MLT_BROKEN_RESOURCE"]
