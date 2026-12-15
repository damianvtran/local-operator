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
