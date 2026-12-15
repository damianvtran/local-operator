"""Real-path tests for pure-stdlib artifact integrity validation and OOXML/ICS extractors."""

from __future__ import annotations

import zipfile
from collections.abc import Mapping
from pathlib import Path

from pypdf import PdfWriter

from local_operator.harness.artifact_integrity import (
    OOXML_MAX_ENTRIES,
    OoxmlSafetyError,
    check_artifact_integrity,
    check_artifacts_batch,
    check_text_syntax,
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
