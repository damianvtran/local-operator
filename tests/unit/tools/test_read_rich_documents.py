"""Real-path tests for native rich-document reading through the builtin ``read`` tool."""

from __future__ import annotations

import base64
import io
import zipfile
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pypdf import PdfWriter

from local_operator.harness.types import (
    AgentTool,
    ImageContent,
    ToolContext,
    ToolResult,
)
from local_operator.harness.verifier_preview import PreviewRenderResult
from local_operator.imaging import IMAGE_SCREEN_MAX_EDGE
from local_operator.tools import builtin, rich_documents
from local_operator.tools.registry import create_tools


@pytest.fixture
def context(tmp_path: Path) -> ToolContext:
    return ToolContext(cwd=str(tmp_path), session_id="rich-read-test")


@pytest.fixture
def tools(context: ToolContext) -> dict[str, AgentTool]:
    return {tool.name: tool for tool in create_tools(context)}


async def _read(tools: dict[str, AgentTool], context: ToolContext, **args: Any) -> ToolResult:
    execute = tools["read"].execute
    assert execute is not None
    return await execute("call-rich", args, None, None, context)


def _make_png_bytes(
    width: int = 320, height: int = 240, color: tuple[int, int, int] = (20, 80, 140)
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_pdf_with_text(path: Path, page_texts: list[str], *, pad_bytes: int = 0) -> Path:
    """Create a real valid PDF with extractable page text using pypdf + PDF content streams."""
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
            font = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            page[NameObject("/Resources")] = DictionaryObject(
                {
                    NameObject("/Font"): DictionaryObject(
                        {NameObject("/F1"): writer._add_object(font)}
                    )
                }
            )
            page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    raw = buf.getvalue()
    if pad_bytes > 0:
        # Valid PDF comment padding after %%EOF keeps pypdf happy while exceeding 2 MiB text cap.
        raw += b"\n%" + (b"0" * pad_bytes) + b"\n"
    path.write_bytes(raw)
    return path


def _make_xlsx(path: Path, *, sheet_xml: str, shared_strings: list[str] | None = None) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "xl/workbook.xml",
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="Model" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            'Target="worksheets/sheet1.xml"/></Relationships>',
        )
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
        if shared_strings is not None:
            si = "".join(f"<si><t>{s}</t></si>" for s in shared_strings)
            zf.writestr(
                "xl/sharedStrings.xml",
                '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                f"{si}</sst>",
            )
    return path


def _make_simple_pptx(path: Path, slides: list[tuple[str, str]]) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        sld_ids = "".join(
            f'<p:sldId id="{256 + i}" r:id="rId{i}"/>' for i in range(1, len(slides) + 1)
        )
        rels = "".join(
            f'<Relationship Id="rId{i}" '
            f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
            f'Target="slides/slide{i}.xml"/>'
            for i in range(1, len(slides) + 1)
        )
        zf.writestr(
            "ppt/presentation.xml",
            '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f"<p:sldIdLst>{sld_ids}</p:sldIdLst>"
            '<p:sldSz cx="12192000" cy="6858000"/></p:presentation>',
        )
        zf.writestr(
            "ppt/_rels/presentation.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f"{rels}</Relationships>",
        )
        for i, (title, body) in enumerate(slides, start=1):
            zf.writestr(
                f"ppt/slides/slide{i}.xml",
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                "<p:cSld><p:spTree>"
                '<p:sp><p:nvSpPr><p:cNvPr id="2" name="T"/><p:cNvSpPr/>'
                '<p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>'
                '<p:spPr><a:xfrm><a:off x="500000" y="300000"/>'
                '<a:ext cx="8000000" cy="900000"/></a:xfrm></p:spPr>'
                f"<p:txBody><a:p><a:r><a:t>{title}</a:t></a:r></a:p></p:txBody></p:sp>"
                '<p:sp><p:nvSpPr><p:cNvPr id="3" name="B"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
                '<p:spPr><a:xfrm><a:off x="500000" y="1500000"/>'
                '<a:ext cx="8000000" cy="2000000"/></a:xfrm></p:spPr>'
                f"<p:txBody><a:p><a:r><a:t>{body}</a:t></a:r></a:p></p:txBody></p:sp>"
                "</p:spTree></p:cSld></p:sld>",
            )
    return path


def _make_simple_docx(path: Path, blocks: list[str]) -> Path:
    body = "".join(f"<w:p><w:r><w:t>{b}</w:t></w:r></w:p>" for b in blocks)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            f"<w:body>{body}</w:body></w:document>",
        )
    return path


# ---------------------------------------------------------------------------
# PDF tests: text extraction, >2 MiB bypass, auto-visual scan fallback, encrypted
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_read_pdf_over_2mib_bypasses_text_cap_and_extracts_paged_text(
    tools: dict[str, AgentTool], context: ToolContext, tmp_path: Path
) -> None:
    long_line = "Quarterly financial summary paragraph with plenty of extractable prose. " * 3
    pdf_path = _make_pdf_with_text(
        tmp_path / "annual_report.pdf",
        [f"Page 1: {long_line}", f"Page 2: {long_line}", f"Page 3: {long_line}"],
        pad_bytes=builtin.READ_FILE_LIMIT_BYTES + 200_000,
    )
    assert pdf_path.stat().st_size > builtin.READ_FILE_LIMIT_BYTES

    result = await _read(tools, context, path="annual_report.pdf", range="2-3")

    assert result.is_error is False, result.text
    assert "Page 2:" in result.text
    assert "Page 3:" in result.text
    assert "Page 1:" not in result.text
    assert result.details == {
        "path": str(pdf_path),
        "range": "pages:2-3",
        "rich_document": ".pdf",
    }
    assert len(result.text) <= builtin.READ_RANGE_OUTPUT_LIMIT_CHARS


@pytest.mark.asyncio
async def test_read_scanned_pdf_triggers_auto_visual_fallback_with_sha256_and_1280px(
    tools: dict[str, AgentTool],
    context: ToolContext,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Blank/scanned PDF has 0 extractable chars -> auto-visual renders at 1280px.
    pdf_path = _make_pdf_with_text(tmp_path / "scanned.pdf", ["", ""])
    png = _make_png_bytes(400, 300)
    captured_kwargs: dict[str, Any] = {}

    def _fake_render(path: Path | str, **kwargs: Any) -> PreviewRenderResult:
        captured_kwargs.update(kwargs)
        return PreviewRenderResult(
            images=[
                ImageContent(data=base64.b64encode(png).decode("ascii"), mime_type="image/png")
            ],
            summary="Rendered scanned preview",
            rendered_pages=(1, 2),
            total_pages=2,
            renderer="pdftoppm",
        )

    monkeypatch.setattr(rich_documents, "render_deliverable_preview", _fake_render)

    result = await _read(tools, context, path="scanned.pdf")

    assert result.is_error is False, result.text
    assert captured_kwargs["max_edge"] == IMAGE_SCREEN_MAX_EDGE
    assert captured_kwargs["timeout_s"] == rich_documents.PDF_VISUAL_TIMEOUT_S
    assert "Auto-visual fallback" in result.text
    images = [b for b in result.content if isinstance(b, ImageContent)]
    assert len(images) == 1
    assert images[0].source_sha256 is not None and len(images[0].source_sha256) == 64
    assert result.details == {
        "path": str(pdf_path),
        "range": "pages:1-2:visual",
        "rich_document": ".pdf",
    }


@pytest.mark.asyncio
async def test_read_scanned_pdf_degrades_gracefully_when_rasterizer_absent(
    tools: dict[str, AgentTool],
    context: ToolContext,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _make_pdf_with_text(tmp_path / "scan_no_bin.pdf", [""])

    def _missing_bin(path: Path | str, **kwargs: Any) -> PreviewRenderResult:
        return PreviewRenderResult(
            images=[],
            summary="neither 'pdftoppm' nor 'gs' is installed",
            error="neither 'pdftoppm' nor 'gs' is installed",
            not_dispatched=True,
            preview_unavailable=True,
        )

    monkeypatch.setattr(rich_documents, "render_deliverable_preview", _missing_bin)

    result = await _read(tools, context, path="scan_no_bin.pdf")
    assert result.is_error is False
    assert "Auto-visual fallback unavailable" in result.text
    assert [b for b in result.content if isinstance(b, ImageContent)] == []


@pytest.mark.asyncio
async def test_read_encrypted_pdf_returns_clear_password_error(
    tools: dict[str, AgentTool], context: ToolContext, tmp_path: Path
) -> None:
    enc_path = tmp_path / "locked.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt("hunter2")
    with enc_path.open("wb") as f:
        writer.write(f)

    result = await _read(tools, context, path="locked.pdf")
    assert result.is_error is True
    assert "password-protected" in result.text.lower()


# ---------------------------------------------------------------------------
# XLSX, PPTX, DOCX, Video, ICS tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_read_xlsx_shows_top_integrity_banner_formulas_and_values(
    tools: dict[str, AgentTool], context: ToolContext, tmp_path: Path
) -> None:
    sheet_xml = (
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
        '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><f>SUM(B3:B4)</f><v>1250</v></c></row>'
        '<row r="3"><c r="A3" t="s"><v>3</v></c><c r="B3"><f>B2*2</f></c></row>'
        "</sheetData></worksheet>"
    )
    wb_path = _make_xlsx(
        tmp_path / "budget.xlsx",
        sheet_xml=sheet_xml,
        shared_strings=["Item", "Total", "Cached", "Uncached"],
    )

    result = await _read(tools, context, path="budget.xlsx")
    assert result.is_error is False, result.text
    assert "INTEGRITY WARNINGS" in result.text
    assert "XLSX_UNCACHED_FORMULAS" in result.text
    assert "UserInstallation" in result.text
    assert "1250 [=SUM(B3:B4)]" in result.text
    assert "<UNCACHED> [=B2*2]" in result.text
    assert result.details == {
        "path": str(wb_path),
        "range": "rows:1-80",
        "rich_document": ".xlsx",
    }


@pytest.mark.asyncio
async def test_read_pptx_text_and_visual_mode_and_16kib_cap(
    tools: dict[str, AgentTool],
    context: ToolContext,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    huge_body = "Long analytical slide paragraph with numbers and commentary. " * 200
    deck_path = _make_simple_pptx(
        tmp_path / "deck.pptx",
        [(f"Slide Title {i}", huge_body) for i in range(1, 6)],
    )

    text_res = await _read(tools, context, path="deck.pptx")
    assert text_res.is_error is False
    assert "Slide Title 1" in text_res.text
    assert len(text_res.text) <= builtin.READ_RANGE_OUTPUT_LIMIT_CHARS
    assert text_res.details == {
        "path": str(deck_path),
        "range": "slides:1-5",
        "rich_document": ".pptx",
    }

    png = _make_png_bytes(640, 360)

    def _fake_render(path: Path | str, **kwargs: Any) -> PreviewRenderResult:
        assert kwargs["pages"] == [2]
        assert kwargs["max_edge"] == IMAGE_SCREEN_MAX_EDGE
        return PreviewRenderResult(
            images=[
                ImageContent(data=base64.b64encode(png).decode("ascii"), mime_type="image/png")
            ],
            summary="Rendered slide 2",
            rendered_pages=(2,),
            total_pages=5,
            renderer="soffice+pdftoppm",
        )

    monkeypatch.setattr(rich_documents, "render_deliverable_preview", _fake_render)
    vis_res = await _read(tools, context, path="deck.pptx", range="2", visual=True)
    assert vis_res.is_error is False
    imgs = [b for b in vis_res.content if isinstance(b, ImageContent)]
    assert len(imgs) == 1
    assert imgs[0].source_sha256 is not None and len(imgs[0].source_sha256) == 64
    assert vis_res.details == {
        "path": str(deck_path),
        "range": "slides:2-2:visual",
        "rich_document": ".pptx",
    }


@pytest.mark.asyncio
async def test_read_docx_and_video_dispatch(
    tools: dict[str, AgentTool],
    context: ToolContext,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc_path = _make_simple_docx(tmp_path / "spec.docx", ["First paragraph.", "Second paragraph."])
    doc_res = await _read(tools, context, path="spec.docx")
    assert doc_res.is_error is False
    assert "First paragraph." in doc_res.text
    assert doc_res.details == {
        "path": str(doc_path),
        "range": "blocks:1-2",
        "rich_document": ".docx",
    }

    vid_path = tmp_path / "demo.mp4"
    vid_path.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    png = _make_png_bytes(480, 270)

    def _fake_vid(path: Path | str, **kwargs: Any) -> PreviewRenderResult:
        assert kwargs["pages"] is None
        assert kwargs["max_edge"] == IMAGE_SCREEN_MAX_EDGE
        return PreviewRenderResult(
            images=[
                ImageContent(data=base64.b64encode(png).decode("ascii"), mime_type="image/png")
            ],
            summary="Rendered 2x3 video contact-sheet preview of demo.mp4. Call render_preview ...",
            rendered_pages=(1, 2, 3, 4, 5, 6),
            total_pages=6,
            renderer="ffmpeg+ffprobe",
        )

    monkeypatch.setattr(rich_documents, "render_deliverable_preview", _fake_vid)
    vid_res = await _read(tools, context, path="demo.mp4")
    assert vid_res.is_error is False
    assert "Call render_preview" not in vid_res.text
    assert 'read(path="' in vid_res.text
    imgs = [b for b in vid_res.content if isinstance(b, ImageContent)]
    assert len(imgs) == 1 and imgs[0].source_sha256 is not None
    assert vid_res.details == {
        "path": str(vid_path),
        "range": "frames:contact",
        "rich_document": ".mp4",
    }


# ---------------------------------------------------------------------------
# Non-regression tests: .svg, .bmp, .ics (structured vs raw/range), .png
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_non_regression_svg_bmp_ics_and_png(
    tools: dict[str, AgentTool],
    context: ToolContext,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. .svg with visual=False returns plain numbered XML text; visual=True renders image.
    svg_path = tmp_path / "icon.svg"
    svg_path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><circle r="10"/></svg>', encoding="utf-8"
    )
    svg_text = await _read(tools, context, path="icon.svg")
    assert svg_text.is_error is False
    assert "<circle" in svg_text.text
    assert "rich_document" not in (svg_text.details or {})

    # 2. .bmp with visual=False keeps existing _binary_read_error; visual=True renders image.
    bmp_path = tmp_path / "legacy.bmp"
    Image.new("RGB", (64, 48), (200, 40, 40)).save(bmp_path, format="BMP")
    bmp_default = await _read(tools, context, path="legacy.bmp")
    assert bmp_default.is_error is True
    assert "Unsupported image format" in bmp_default.text

    bmp_visual = await _read(tools, context, path="legacy.bmp", visual=True)
    assert bmp_visual.is_error is False, bmp_visual.text
    bmp_imgs = [b for b in bmp_visual.content if isinstance(b, ImageContent)]
    assert len(bmp_imgs) == 1 and bmp_imgs[0].source_sha256 is not None
    assert bmp_visual.details == {
        "path": str(bmp_path),
        "range": "visual",
        "rich_document": ".bmp",
    }

    png = _make_png_bytes(200, 200)
    monkeypatch.setattr(
        rich_documents,
        "render_deliverable_preview",
        lambda *_a, **_kw: PreviewRenderResult(
            images=[
                ImageContent(data=base64.b64encode(png).decode("ascii"), mime_type="image/png")
            ],
            summary="Rendered SVG",
            rendered_pages=(1,),
            total_pages=1,
            renderer="rsvg-convert",
        ),
    )
    svg_vis = await _read(tools, context, path="icon.svg", visual=True)
    assert svg_vis.is_error is False
    assert any(isinstance(b, ImageContent) for b in svg_vis.content)
    assert svg_vis.details == {
        "path": str(svg_path),
        "range": "visual",
        "rich_document": ".svg",
    }

    # 3. .ics structured by default; raw=True and range="..." return exact numbered lines.
    ics_path = tmp_path / "invite.ics"
    ics_path.write_text(
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:123@example.com\r\n"
        "DTSTART:20260701T090000Z\r\n"
        "DTEND:20260701T100000Z\r\n"
        "SUMMARY:Design\r\n"
        " Sync\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n",
        encoding="utf-8",
    )
    ics_struct = await _read(tools, context, path="invite.ics")
    assert ics_struct.is_error is False
    assert "DesignSync" in ics_struct.text
    assert '[Use raw=true or range="1-200" for verbatim lines]' in ics_struct.text
    assert ics_struct.details == {
        "path": str(ics_path),
        "range": "structured",
        "rich_document": ".ics",
    }

    ics_raw = await _read(tools, context, path="invite.ics", raw=True)
    assert ics_raw.is_error is False
    assert "1| BEGIN:VCALENDAR" in ics_raw.text
    assert "rich_document" not in (ics_raw.details or {})

    ics_ranged = await _read(tools, context, path="invite.ics", range="1-3")
    assert ics_ranged.is_error is False
    assert "1| BEGIN:VCALENDAR" in ics_ranged.text
    assert "rich_document" not in (ics_ranged.details or {})

    # 4. Existing PNG read stays byte-identical (no rich_document details key).
    png_path = tmp_path / "shot.png"
    png_path.write_bytes(_make_png_bytes(100, 80))
    png_res = await _read(tools, context, path="shot.png")
    assert png_res.is_error is False
    assert any(isinstance(b, ImageContent) for b in png_res.content)
    assert "rich_document" not in (png_res.details or {})
    assert (png_res.details or {}).get("mime_type") == "image/png"


@pytest.mark.asyncio
async def test_read_rich_document_malformed_range_marks_invalid_arguments(
    tools: dict[str, AgentTool], context: ToolContext, tmp_path: Path
) -> None:
    _make_pdf_with_text(tmp_path / "doc.pdf", ["Hello world text content."])
    res = await _read(tools, context, path="doc.pdf", range="not-a-range")
    assert res.is_error is True
    assert (res.details or {}).get("__fault") == "invalid_arguments"


@pytest.mark.asyncio
async def test_read_rich_document_redacts_session_secrets(
    tmp_path: Path,
) -> None:
    from local_operator.variables import VariableStore

    store = VariableStore(cwd=str(tmp_path))
    store.register_redaction("SECRET-TOKEN-999-XYZ")
    ctx = ToolContext(
        cwd=str(tmp_path),
        session_id="rich-redact",
        variables=store,
    )
    tools_map = {tool.name: tool for tool in create_tools(ctx)}
    _make_simple_docx(tmp_path / "memo.docx", ["API key is SECRET-TOKEN-999-XYZ inside memo."])

    res = await _read(tools_map, ctx, path="memo.docx")
    assert res.is_error is False
    assert "SECRET-TOKEN-999-XYZ" not in res.text
    assert "[redacted]" in res.text


@pytest.mark.asyncio
async def test_read_pdf_over_50mib_limit_reports_rich_doc_cap(
    tools: dict[str, AgentTool],
    context: ToolContext,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _make_pdf_with_text(tmp_path / "giant.pdf", ["Hello content " * 20])
    monkeypatch.setattr(rich_documents, "MAX_RICH_DOC_BYTES", 100)

    res = await _read(tools, context, path="giant.pdf")
    assert res.is_error is True
    assert "Rich document too large" in res.text
    assert "head/tail" not in res.text


@pytest.mark.asyncio
async def test_read_xlsx_with_dot_slash_zip_entries_dispatches_cleanly(
    tools: dict[str, AgentTool], context: ToolContext, tmp_path: Path
) -> None:
    wb_path = tmp_path / "dotslash.xlsx"
    with zipfile.ZipFile(wb_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "./xl/workbook.xml",
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="DotSlash" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        zf.writestr(
            "./xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            'Target="worksheets/sheet1.xml"/></Relationships>',
        )
        zf.writestr(
            "./xl/worksheets/sheet1.xml",
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetData><row r="1"><c r="A1"><v>777</v></c></row></sheetData></worksheet>',
        )

    res = await _read(tools, context, path="dotslash.xlsx")
    assert res.is_error is False, res.text
    assert "DotSlash" in res.text
    assert "777" in res.text
    assert res.details == {
        "path": str(wb_path),
        "range": "rows:1-80",
        "rich_document": ".xlsx",
    }


@pytest.mark.asyncio
async def test_read_rich_document_redacts_secrets_on_error_and_size_limit_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.variables import VariableStore

    secret = "SECRET-ERR-TOKEN-777"
    store = VariableStore(cwd=str(tmp_path))
    store.register_redaction(secret)
    ctx = ToolContext(
        cwd=str(tmp_path),
        session_id="rich-redact-err",
        variables=store,
    )
    tools_map = {tool.name: tool for tool in create_tools(ctx)}

    # 1. Encrypted PDF error path must redact secret appearing in path/error text.
    enc_name = f"locked-{secret}.pdf"
    enc_path = tmp_path / enc_name
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt("hunter2")
    with enc_path.open("wb") as f:
        writer.write(f)

    err_res = await _read(tools_map, ctx, path=enc_name)
    assert err_res.is_error is True
    assert secret not in err_res.text
    assert "[redacted]" in err_res.text

    # 2. Size-limit error path must also redact secret appearing in path.
    big_name = f"giant-{secret}.pdf"
    _make_pdf_with_text(tmp_path / big_name, ["Hello content " * 20])
    monkeypatch.setattr(rich_documents, "MAX_RICH_DOC_BYTES", 100)
    size_res = await _read(tools_map, ctx, path=big_name)
    assert size_res.is_error is True
    assert secret not in size_res.text
    assert "[redacted]" in size_res.text


# ---------------------------------------------------------------------------
# Content-first magic-byte sniffing (%PDF-, OOXML PK\x03\x04) + archive bypass
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_content_first_ooxml_sniffing_reads_misnamed_doc_xls_ppt_and_extensionless(
    tools: dict[str, AgentTool],
    context: ToolContext,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. OOXML .docx saved as meetings.doc (the t043 misnamed-extension case) reads on Call 1!
    meetings_doc = _make_simple_docx(
        tmp_path / "meetings.doc",
        ["Weekly Staff Meeting Agenda", "Action item: finalize Q4 launch milestones."],
    )
    res_doc = await _read(tools, context, path="meetings.doc")
    assert res_doc.is_error is False, res_doc.text
    assert "Weekly Staff Meeting Agenda" in res_doc.text
    assert "finalize Q4 launch milestones." in res_doc.text
    assert res_doc.details == {
        "path": str(meetings_doc),
        "range": "blocks:1-2",
        "rich_document": ".doc",
    }

    # 2. OOXML meetings.doc with visual=True stages a .docx copy for verifier_preview.
    png = _make_png_bytes(300, 200)
    seen_render_suffixes: list[str] = []

    def _fake_render(path: Path | str, **kwargs: Any) -> PreviewRenderResult:
        seen_render_suffixes.append(Path(path).suffix.lower())
        return PreviewRenderResult(
            images=[
                ImageContent(data=base64.b64encode(png).decode("ascii"), mime_type="image/png")
            ],
            summary="Rendered misnamed docx",
            rendered_pages=(1,),
            total_pages=1,
            renderer="soffice+pdftoppm",
        )

    monkeypatch.setattr(rich_documents, "render_deliverable_preview", _fake_render)
    vis_doc = await _read(tools, context, path="meetings.doc", visual=True)
    assert vis_doc.is_error is False, vis_doc.text
    assert seen_render_suffixes == [".docx"]
    assert any(isinstance(b, ImageContent) for b in vis_doc.content)

    # 3. OOXML .xlsx saved as legacy_model.xls reads natively with formula annotations.
    sheet_xml = (
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetData><row r="1"><c r="A1"><f>1+2</f><v>3</v></c></row></sheetData></worksheet>'
    )
    _make_xlsx(tmp_path / "legacy_model.xls", sheet_xml=sheet_xml)
    res_xls = await _read(tools, context, path="legacy_model.xls")
    assert res_xls.is_error is False, res_xls.text
    assert "3 [=1+2]" in res_xls.text

    # 4. OOXML .pptx saved as deck.ppt AND extensionless OOXML file both read natively.
    _make_simple_pptx(tmp_path / "deck.ppt", [("Q1 Highlights", "ARR grew 42% YoY.")])
    res_ppt = await _read(tools, context, path="deck.ppt")
    assert res_ppt.is_error is False, res_ppt.text
    assert "Q1 Highlights" in res_ppt.text
    assert "ARR grew 42% YoY." in res_ppt.text

    extless = _make_simple_docx(tmp_path / "memo_no_ext", ["Extensionless OOXML content."])
    res_extless = await _read(tools, context, path="memo_no_ext")
    assert res_extless.is_error is False, res_extless.text
    assert "Extensionless OOXML content." in res_extless.text
    assert (res_extless.details or {}).get("path") == str(extless)
    assert (res_extless.details or {}).get("rich_document") == ".docx"


@pytest.mark.asyncio
async def test_content_first_pdf_magic_within_1kib_and_zero_text_false_positives(
    tools: dict[str, AgentTool],
    context: ToolContext,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prose = "Executive summary content with sufficient extractable prose for text mode. " * 3
    real_pdf = _make_pdf_with_text(tmp_path / "_template.pdf", [prose])
    raw_pdf = real_pdf.read_bytes()

    # 1. Extensionless PDF and .dat PDF read natively via magic bytes.
    extless_pdf = tmp_path / "statement"
    extless_pdf.write_bytes(raw_pdf)
    res_extless = await _read(tools, context, path="statement")
    assert res_extless.is_error is False, res_extless.text
    assert "Executive summary content" in res_extless.text
    assert (res_extless.details or {}).get("rich_document") == ".pdf"

    # 2. PDF with UTF-8 BOM / leading NUL preamble within first 1 KiB (misnamed .bin).
    bom_pdf = tmp_path / "bom_report.bin"
    bom_pdf.write_bytes(b"\xef\xbb\xbf" + b"\x00" * 32 + raw_pdf)
    assert rich_documents.is_rich_document_candidate(bom_pdf) is True
    res_bom = await _read(tools, context, path="bom_report.bin")
    assert res_bom.is_error is False, res_bom.text
    assert "Executive summary content" in res_bom.text

    # 3. Scanned extensionless PDF stages a .pdf copy for verifier_preview.
    scan_template = _make_pdf_with_text(tmp_path / "_scan_tpl.pdf", [""])
    scan_extless = tmp_path / "scanned_blob"
    scan_extless.write_bytes(scan_template.read_bytes())
    png = _make_png_bytes(320, 240)
    seen_suffixes: list[str] = []

    def _fake_render(path: Path | str, **kwargs: Any) -> PreviewRenderResult:
        seen_suffixes.append(Path(path).suffix.lower())
        return PreviewRenderResult(
            images=[
                ImageContent(data=base64.b64encode(png).decode("ascii"), mime_type="image/png")
            ],
            summary="Rendered extensionless PDF",
            rendered_pages=(1,),
            total_pages=1,
            renderer="pdftoppm",
        )

    monkeypatch.setattr(rich_documents, "render_deliverable_preview", _fake_render)
    res_scan = await _read(tools, context, path="scanned_blob")
    assert res_scan.is_error is False, res_scan.text
    assert seen_suffixes == [".pdf"]
    assert any(isinstance(b, ImageContent) for b in res_scan.content)

    # 4. Negative control: UTF-8 Python/Markdown source quoting "%PDF-1.4" MUST stay plain text!
    py_file = tmp_path / "check_pdf.py"
    py_file.write_text(
        '"""Verify %PDF-1.4 magic detection."""\n\nHEADER = b"%PDF-1.7\\n"\n',
        encoding="utf-8",
    )
    assert rich_documents.is_rich_document_candidate(py_file) is False
    res_py = await _read(tools, context, path="check_pdf.py")
    assert res_py.is_error is False
    assert "rich_document" not in (res_py.details or {})
    assert "HEADER = b" in res_py.text

    md_file = tmp_path / "notes.md"
    md_file.write_text("# PDF Spec\n\nFiles begin with `%PDF-1.4` header.\n", encoding="utf-8")
    assert rich_documents.is_rich_document_candidate(md_file) is False
    res_md = await _read(tools, context, path="notes.md")
    assert res_md.is_error is False
    assert "rich_document" not in (res_md.details or {})


@pytest.mark.asyncio
async def test_generic_archives_and_non_ooxml_zips_are_cleanly_bypassed(
    tools: dict[str, AgentTool], context: ToolContext, tmp_path: Path
) -> None:
    # Even if an archive carries word/document.xml inside, bypassed archive extensions
    # MUST never be hijacked by rich-document sniffing.
    for ext in (".zip", ".whl", ".jar", ".egg", ".apk", ".epub", ".ipa", ".nupkg"):
        arch = _make_simple_docx(tmp_path / f"bundle{ext}", ["Archive payload"])
        assert rich_documents.is_rich_document_candidate(arch) is False, ext

    # A generic .zip read falls through to standard binary refusal (no rich_document).
    res_zip = await _read(tools, context, path="bundle.zip")
    assert res_zip.is_error is True
    assert "rich_document" not in (res_zip.details or {})

    # A non-OOXML ZIP with an arbitrary extension (.dat) is also NOT classified as rich.
    generic_dat = tmp_path / "payload.dat"
    with zipfile.ZipFile(generic_dat, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("hello.txt", "not an office doc")
    assert rich_documents.is_rich_document_candidate(generic_dat) is False


def test_detect_rich_kind_performs_single_open_without_double_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_detect_rich_kind opens non-bypassed files at most once (zero double-open)."""
    import builtins

    txt = tmp_path / "readme.txt"
    txt.write_text("Plain text file with no rich magic.", encoding="utf-8")
    real_open = builtins.open
    open_calls: list[Path] = []

    def _counting_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(file, Path) and file == txt:
            open_calls.append(file)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _counting_open)
    assert rich_documents._detect_rich_kind(txt) is None
    assert len(open_calls) == 1

    # Bypassed raster and archive extensions incur ZERO open calls.
    png = tmp_path / "pic.png"
    png.write_bytes(_make_png_bytes(16, 16))
    zip_f = tmp_path / "pkg.whl"
    zip_f.write_bytes(b"PK\x03\x04dummy")
    open_calls.clear()
    assert rich_documents._detect_rich_kind(png) is None
    assert rich_documents._detect_rich_kind(zip_f) is None
    assert open_calls == []


# ---------------------------------------------------------------------------
# Legacy OLE2 binary .doc / .xls / .ppt support
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_legacy_ole2_doc_via_antiword_and_graceful_fallback(
    tools: dict[str, AgentTool],
    context: ToolContext,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ole_header = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 512
    doc_path = tmp_path / "legacy_memo.doc"
    doc_path.write_bytes(ole_header)
    assert rich_documents.is_rich_document_candidate(doc_path) is True

    # Non-Office OLE2 binary (e.g. .msi) is NOT treated as legacy Office.
    msi_path = tmp_path / "installer.msi"
    msi_path.write_bytes(ole_header)
    assert rich_documents.is_rich_document_candidate(msi_path) is False

    # 1. antiword fast path (isolated tempdir staging + 15.0s timeout).
    captured: dict[str, Any] = {}

    def _fake_antiword(
        argv: Any, *, cwd: Path, env: dict[str, str], timeout_s: float
    ) -> tuple[int, bytes, bytes, bool]:
        captured["argv"] = list(argv)
        captured["cwd"] = cwd
        captured["timeout_s"] = timeout_s
        # Staged input must live inside isolated tempdir, never mutating workspace.
        assert Path(argv[-1]).parent == cwd
        assert cwd != tmp_path
        return (
            0,
            b"Quarterly Planning Memo\n\nBudget approved for Q3.\n\nFollow up Friday.\n",
            b"",
            False,
        )

    monkeypatch.setattr(
        rich_documents.shutil,
        "which",
        lambda name: "/usr/bin/antiword" if name == "antiword" else None,
    )
    monkeypatch.setattr(rich_documents, "_run_isolated_subprocess", _fake_antiword)

    res_aw = await _read(tools, context, path="legacy_memo.doc", range="1-2")
    assert res_aw.is_error is False, res_aw.text
    assert captured["timeout_s"] == rich_documents.LEGACY_OLE2_CONVERT_TIMEOUT_S == 15.0
    assert "Quarterly Planning Memo" in res_aw.text
    assert "Budget approved for Q3." in res_aw.text
    assert "Follow up Friday." not in res_aw.text
    assert res_aw.details == {
        "path": str(doc_path),
        "range": "blocks:1-2",
        "rich_document": ".doc",
    }

    # 2. Neither antiword nor soffice installed -> clear, actionable binary-format error.
    monkeypatch.setattr(rich_documents.shutil, "which", lambda _name: None)
    monkeypatch.setattr(rich_documents, "_find_soffice", lambda: None)

    res_missing = await _read(tools, context, path="legacy_memo.doc")
    assert res_missing.is_error is True
    assert "OLE2" in res_missing.text
    assert "antiword" in res_missing.text
    assert "soffice" in res_missing.text
    assert ".docx" in res_missing.text
    assert (res_missing.details or {}).get("path") == str(doc_path)


@pytest.mark.asyncio
async def test_legacy_ole2_xls_ppt_and_doc_via_isolated_soffice(
    tools: dict[str, AgentTool],
    context: ToolContext,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ole_header = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 512
    xls_path = tmp_path / "forecast.xls"
    ppt_path = tmp_path / "board.ppt"
    doc_path = tmp_path / "brief.doc"
    xls_path.write_bytes(ole_header)
    ppt_path.write_bytes(ole_header)
    doc_path.write_bytes(ole_header)

    monkeypatch.setattr(rich_documents.shutil, "which", lambda _name: None)
    monkeypatch.setattr(rich_documents, "_find_soffice", lambda: "/usr/bin/soffice")

    seen_argvs: list[list[str]] = []

    def _fake_soffice(
        argv: Any, *, cwd: Path, env: dict[str, str], timeout_s: float
    ) -> tuple[int, bytes, bytes, bool]:
        args = list(argv)
        seen_argvs.append(args)
        assert "--headless" in args
        assert any(a.startswith("-env:UserInstallation=file://") for a in args)
        assert timeout_s == rich_documents.LEGACY_OLE2_CONVERT_TIMEOUT_S == 15.0
        target_ext = args[args.index("--convert-to") + 1]
        outdir = Path(args[args.index("--outdir") + 1])
        out_file = outdir / f"input.{target_ext}"
        if target_ext == "xlsx":
            _make_xlsx(
                out_file,
                sheet_xml=(
                    '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                    '<sheetData><row r="1"><c r="A1"><v>4242</v></c></row></sheetData></worksheet>'
                ),
            )
        elif target_ext == "pptx":
            _make_simple_pptx(out_file, [("Board Update", "Legacy deck converted cleanly.")])
        elif target_ext == "docx":
            _make_simple_docx(out_file, ["Converted legacy Word brief."])
        return 0, b"", b"", False

    monkeypatch.setattr(rich_documents, "_run_isolated_subprocess", _fake_soffice)

    res_xls = await _read(tools, context, path="forecast.xls")
    assert res_xls.is_error is False, res_xls.text
    assert "4242" in res_xls.text
    assert (res_xls.details or {}).get("path") == str(xls_path)
    assert (res_xls.details or {}).get("rich_document") == ".xls"

    res_ppt = await _read(tools, context, path="board.ppt")
    assert res_ppt.is_error is False, res_ppt.text
    assert "Board Update" in res_ppt.text
    assert "Legacy deck converted cleanly." in res_ppt.text
    assert (res_ppt.details or {}).get("path") == str(ppt_path)
    assert (res_ppt.details or {}).get("rich_document") == ".ppt"

    res_doc = await _read(tools, context, path="brief.doc")
    assert res_doc.is_error is False, res_doc.text
    assert "Converted legacy Word brief." in res_doc.text
    assert (res_doc.details or {}).get("path") == str(doc_path)
    assert (res_doc.details or {}).get("rich_document") == ".doc"
    assert len(seen_argvs) == 3

    # Timeout degrades cleanly with clear error message.
    monkeypatch.setattr(
        rich_documents,
        "_run_isolated_subprocess",
        lambda *_a, **_kw: (-1, b"", b"", True),
    )
    res_timeout = await _read(tools, context, path="forecast.xls")
    assert res_timeout.is_error is True
    assert "Timed out" in res_timeout.text
    assert (res_timeout.details or {}).get("path") == str(xls_path)
