"""Unit tests for bounded derived card preview extraction (``library/previews.py``)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from local_operator.library import indexer, previews
from local_operator.library.store import LibraryStore
from tests.unit.library.test_store import SESSION, config_root, png, session, write_rows


def _make_xlsx(path: Path) -> None:
    """Create a minimal valid OOXML workbook with two sheets and shared strings."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "xl/workbook.xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                "<sheets>"
                '<sheet name="Revenue" sheetId="1" r:id="rId1"/>'
                '<sheet name="Expenses" sheetId="2" r:id="rId2"/>'
                "</sheets></workbook>"
            ),
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
                'relationships">'
                '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
                '<Relationship Id="rId2" Target="worksheets/sheet2.xml"/>'
                "</Relationships>"
            ),
        )
        zf.writestr(
            "xl/sharedStrings.xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                "<si><t>Quarter</t></si>"
                "<si><t>MRR</t></si>"
                "<si><t>Notes</t></si>"
                "<si><t>Q1</t></si>"
                "<si><t>Strong</t></si>"
                "<si><t>Q2</t></si>"
                "<si><t>Growing</t></si>"
                "</sst>"
            ),
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                "<sheetData>"
                '<row r="1">'
                '<c r="A1" t="s"><v>0</v></c>'
                '<c r="B1" t="s"><v>1</v></c>'
                '<c r="D1" t="s"><v>2</v></c>'
                "</row>"
                '<row r="2">'
                '<c r="A2" t="s"><v>3</v></c>'
                '<c r="B2"><v>12000</v></c>'
                '<c r="D2" t="s"><v>4</v></c>'
                "</row>"
                '<row r="3">'
                '<c r="A3" t="s"><v>5</v></c>'
                '<c r="B3"><v>18500</v></c>'
                '<c r="D3" t="s"><v>6</v></c>'
                "</row>"
                "</sheetData></worksheet>"
            ),
        )


def _make_pptx(path: Path, *, with_thumb: bool = True) -> None:
    """Create a minimal valid PowerPoint archive with two slides and optional thumbnail."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "ppt/slides/slide1.xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                "<p:cSld><p:spTree>"
                "<p:sp><p:txBody><a:p><a:r><a:t>Q4 Launch Deck</a:t></a:r></a:p></p:txBody></p:sp>"
                "<p:sp><p:txBody><a:p><a:r><a:t>Milestones and key metrics</a:t></a:r></a:p>"
                "</p:txBody></p:sp>"
                "</p:spTree></p:cSld></p:sld>"
            ),
        )
        zf.writestr(
            "ppt/slides/slide2.xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                "<p:cSld><p:spTree>"
                "<p:sp><p:txBody><a:p><a:r><a:t>Slide Two</a:t></a:r></a:p></p:txBody></p:sp>"
                "</p:spTree></p:cSld></p:sld>"
            ),
        )
        if with_thumb:
            zf.writestr("docProps/thumbnail.png", png())


def _make_docx(path: Path, *, with_thumb: bool = True) -> None:
    """Create a minimal valid Word document archive with headings and body paragraphs."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "word/document.xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/'
                '2006/main">'
                "<w:body>"
                '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr>'
                "<w:r><w:t>Architecture Brief</w:t></w:r></w:p>"
                "<w:p><w:r><w:t>Single-snapshot reads keep listings fast.</w:t></w:r></w:p>"
                "</w:body></w:document>"
            ),
        )
        if with_thumb:
            zf.writestr("docProps/thumbnail.png", png())


def _make_pdf(path: Path) -> None:
    """Create a real minimal 2-page PDF via base dependency ``pypdf``."""
    pypdf = pytest.importorskip("pypdf")
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.add_blank_page(width=200, height=200)
    writer.add_metadata({"/Title": "Quarterly Summary"})
    with path.open("wb") as handle:
        writer.write(handle)


def test_extract_markdown_strips_frontmatter_and_collects_headings(tmp_path: Path) -> None:
    md = tmp_path / "design.md"
    md.write_text(
        "---\ntitle: Ignored Frontmatter\ntags: [a, b]\n---\n\n"
        "# Main Heading\n\n"
        "First paragraph with **bold** and `inline code`.\n\n"
        "## Second Section\n"
        "- Bullet item one\n",
        encoding="utf-8",
    )
    out = previews.extract_preview(md, "markdown", md.name, allow_heavy=False)
    assert out is not None
    assert out.meta is not None
    assert out.meta["format"] == "markdown"
    assert out.meta["headings"] == ["Main Heading", "Second Section"]
    assert "Ignored Frontmatter" not in (out.snippet or "")
    assert "Main Heading" in (out.snippet or "")
    assert out.meta["word_count"] >= 8
    assert out.meta["line_count"] >= 5


def test_extract_code_and_text_with_line_caps(tmp_path: Path) -> None:
    py_file = tmp_path / "app.py"
    py_file.write_text(
        "\n".join(f"def fn_{idx}(): return {idx}" for idx in range(25)) + "\n",
        encoding="utf-8",
    )
    code_out = previews.extract_preview(py_file, "code", py_file.name, allow_heavy=False)
    assert code_out is not None
    assert code_out.meta is not None
    assert code_out.meta["format"] == "code"
    assert code_out.meta["language"] == "python"
    assert len(code_out.meta["lines"]) == 14
    assert code_out.meta["line_count"] == 25

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text(
        "\n".join(f"Line {idx}" for idx in range(20)) + "\n",
        encoding="utf-8",
    )
    txt_out = previews.extract_preview(txt_file, "text", txt_file.name, allow_heavy=False)
    assert txt_out is not None
    assert txt_out.meta is not None
    assert txt_out.meta["format"] == "text"
    assert len(txt_out.meta["lines"]) == 10
    assert txt_out.meta["line_count"] == 20


def test_extract_csv_tsv_and_xlsx_spreadsheets(tmp_path: Path) -> None:
    csv_file = tmp_path / "metrics.csv"
    csv_file.write_text("Name,Score,Region\nAlice,95,NA\nBob,88,EU\n", encoding="utf-8")
    csv_out = previews.extract_preview(csv_file, "spreadsheet", csv_file.name, allow_heavy=False)
    assert csv_out is not None
    assert csv_out.meta is not None
    assert csv_out.meta["format"] == "spreadsheet"
    assert csv_out.meta["headers"] == ["Name", "Score", "Region"]
    assert csv_out.meta["rows"] == [["Alice", "95", "NA"], ["Bob", "88", "EU"]]
    assert csv_out.meta["col_count"] == 3
    assert csv_out.meta["row_count"] == 2

    tsv_file = tmp_path / "metrics.tsv"
    tsv_file.write_text("Key\tValue\nalpha\t1\n", encoding="utf-8")
    tsv_out = previews.extract_preview(tsv_file, "spreadsheet", tsv_file.name, allow_heavy=False)
    assert tsv_out is not None
    assert tsv_out.meta is not None
    assert tsv_out.meta["headers"] == ["Key", "Value"]
    assert tsv_out.meta["rows"] == [["alpha", "1"]]

    xlsx_file = tmp_path / "revenue.xlsx"
    _make_xlsx(xlsx_file)
    # Fast-path skips heavy .xlsx archives; background worker (allow_heavy=True) extracts them.
    assert (
        previews.extract_preview(xlsx_file, "spreadsheet", xlsx_file.name, allow_heavy=False)
        is None
    )
    xlsx_out = previews.extract_preview(xlsx_file, "spreadsheet", xlsx_file.name, allow_heavy=True)
    assert xlsx_out is not None
    assert xlsx_out.meta is not None
    assert xlsx_out.meta["format"] == "spreadsheet"
    assert xlsx_out.meta["sheet_name"] == "Revenue"
    assert xlsx_out.meta["sheet_count"] == 2
    # Sparse column C is preserved as empty cell between B and D.
    assert xlsx_out.meta["headers"] == ["Quarter", "MRR", "", "Notes"]
    assert xlsx_out.meta["rows"][0] == ["Q1", "12000", "", "Strong"]


def test_extract_pdf_pptx_docx_and_html(tmp_path: Path) -> None:
    pdf_file = tmp_path / "summary.pdf"
    _make_pdf(pdf_file)
    assert previews.extract_preview(pdf_file, "pdf", pdf_file.name, allow_heavy=False) is None
    pdf_out = previews.extract_preview(pdf_file, "pdf", pdf_file.name, allow_heavy=True)
    assert pdf_out is not None
    assert pdf_out.pages == 2
    assert pdf_out.meta is not None
    assert pdf_out.meta["format"] == "pdf"
    assert pdf_out.meta["pages"] == 2
    assert pdf_out.meta["title"] == "Quarterly Summary"

    pptx_file = tmp_path / "deck.pptx"
    _make_pptx(pptx_file, with_thumb=True)
    pptx_out = previews.extract_preview(pptx_file, "pptx", pptx_file.name, allow_heavy=True)
    assert pptx_out is not None
    assert pptx_out.pages == 2
    assert pptx_out.meta is not None
    assert pptx_out.meta["format"] == "pptx"
    assert pptx_out.meta["slide_count"] == 2
    assert pptx_out.meta["title"] == "Q4 Launch Deck"
    assert "Milestones" in (pptx_out.meta.get("excerpt") or "")
    assert pptx_out.thumb_bytes is not None

    docx_file = tmp_path / "brief.docx"
    _make_docx(docx_file, with_thumb=True)
    docx_out = previews.extract_preview(docx_file, "docx", docx_file.name, allow_heavy=True)
    assert docx_out is not None
    assert docx_out.meta is not None
    assert docx_out.meta["format"] == "docx"
    assert "Architecture Brief" in docx_out.meta.get("headings", [])
    assert "Single-snapshot reads" in (docx_out.meta.get("excerpt") or "")
    assert docx_out.thumb_bytes is not None

    html_file = tmp_path / "report.html"
    html_file.write_text(
        "<html><head><title>Status Page</title>"
        "<style>.hidden { display: none; }</style>"
        "<script>const SECRET_JS = 'nope';</script></head>"
        "<body><h1>Service Healthy</h1><p>All systems nominal.</p></body></html>",
        encoding="utf-8",
    )
    html_out = previews.extract_preview(html_file, "html", html_file.name, allow_heavy=False)
    assert html_out is not None
    assert html_out.meta is not None
    assert html_out.meta["format"] == "html"
    assert html_out.meta["title"] == "Status Page"
    assert "All systems nominal" in (html_out.meta.get("excerpt") or "")
    assert "SECRET_JS" not in (html_out.snippet or "")
    assert "display: none" not in (html_out.snippet or "")


def test_security_guards_reject_secrets_dtd_zip_bomb_and_oversize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Secret basenames / extensions are refused even without a config denylist.
    for secret_name in (".env", ".env.local", "id_rsa", "server.pem", "credentials.json"):
        secret = tmp_path / secret_name
        secret.write_text("API_KEY=super-secret-value\n", encoding="utf-8")
        assert previews.extract_preview(secret, "text", secret.name) is None

    # Config-dir denylist also refuses files under config_dir (e.g. master.key / secrets).
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    sensitive = cfg / "audit.log"
    sensitive.write_text("sensitive config file\n", encoding="utf-8")
    assert previews.extract_preview(sensitive, "text", sensitive.name, config_dir=cfg) is None

    # XML DTD / entity declaration inside OOXML must be rejected.
    dtd_docx = tmp_path / "xxe.docx"
    with zipfile.ZipFile(dtd_docx, "w") as zf:
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe "boom">]><w:document/>',
        )
    assert previews.extract_preview(dtd_docx, "docx", dtd_docx.name, allow_heavy=True) is None

    # Zip bomb: member decompressing past MAX_XML_MEMBER_BYTES (2 MiB) is rejected.
    bomb_docx = tmp_path / "bomb.docx"
    huge_xml = (
        '<?xml version="1.0"?><w:document '
        'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
        + ("<w:p><w:r><w:t>" + ("A" * 1000) + "</w:t></w:r></w:p>") * 2500
        + "</w:body></w:document>"
    )
    with zipfile.ZipFile(bomb_docx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", huge_xml)
    assert previews.extract_preview(bomb_docx, "docx", bomb_docx.name, allow_heavy=True) is None

    # Fast-path refuses text files over MAX_FAST_FILE_BYTES (256 KiB).
    big_txt = tmp_path / "big.txt"
    big_txt.write_text("x" * (previews.MAX_FAST_FILE_BYTES + 128), encoding="utf-8")
    assert previews.extract_preview(big_txt, "text", big_txt.name, allow_heavy=False) is None
    # Background worker still handles big text safely (reads only first 16 KiB).
    heavy_out = previews.extract_preview(big_txt, "text", big_txt.name, allow_heavy=True)
    assert heavy_out is not None
    assert heavy_out.snippet is not None
    assert len(heavy_out.snippet) <= previews.MAX_SNIPPET_CHARS

    # Oversize meta payload is deterministically trimmed to <= 2 KiB UTF-8 JSON.
    monkeypatch.setattr(previews, "MAX_META_BYTES", 2048)
    long_md = tmp_path / "verbose.md"
    long_md.write_text(
        "\n".join(f"# Heading {i} " + ("word " * 30) for i in range(40)),
        encoding="utf-8",
    )
    verbose_out = previews.extract_preview(long_md, "markdown", long_md.name, allow_heavy=False)
    assert verbose_out is not None
    assert verbose_out.snippet is not None
    assert len(verbose_out.snippet) <= previews.MAX_SNIPPET_CHARS
    assert verbose_out.meta is not None
    encoded = json.dumps(verbose_out.meta, ensure_ascii=False, separators=(",", ":")).encode()
    assert len(encoded) <= previews.MAX_META_BYTES


def test_store_ensure_preview_caches_ooxml_thumb_and_negative_stamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = config_root(monkeypatch, tmp_path)
    deck = tmp_path / "slides.pptx"
    _make_pptx(deck, with_thumb=True)
    corrupt = tmp_path / "broken.pptx"
    corrupt.write_bytes(b"not-a-zip-archive")

    session(
        root,
        SESSION,
        write_rows("w1", 1.0, deck) + write_rows("w2", 2.0, corrupt),
    )
    indexer.rebuild_now(root)
    store = LibraryStore(root)

    with store.read() as conn:
        rows = {
            row["derived_name"]: row["asset_id"]
            for row in conn.execute("SELECT asset_id, derived_name FROM idx_assets")
        }
    deck_id = rows["slides.pptx"]
    broken_id = rows["broken.pptx"]

    assert store.ensure_preview(deck_id) is True
    # Second call with unchanged mtime/size is a cache hit (no re-extraction).
    calls: list[Any] = []
    real_extract = previews.extract_preview

    def counting_extract(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return real_extract(*args, **kwargs)

    monkeypatch.setattr(previews, "extract_preview", counting_extract)
    assert store.ensure_preview(deck_id) is False
    assert calls == []

    # Embedded OOXML thumbnail is persisted in idx_thumbnails and readable via thumb_lookup.
    lookup = store.thumb_lookup(deck_id, 480)
    assert lookup is not None
    assert lookup.live_path is not None
    assert lookup.live_path.is_file()
    assert lookup.live_path.is_relative_to(root / "cache" / "library" / "thumbs")

    # Corrupt file records a negative-stamped idx_previews row so it is not retried.
    assert store.ensure_preview(broken_id) is True
    assert len(calls) == 1
    assert store.ensure_preview(broken_id) is False
    assert len(calls) == 1
    assert broken_id not in store.preview_candidates(limit=50)


def test_digest_attachment_preview_allowed_and_secret_derived_name_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Digest blobs under active <config>/attachments extract unless derived_name is secret."""
    from local_operator.session.attachments import AttachmentStore
    from local_operator.session_files import service as files_service

    root = config_root(monkeypatch, tmp_path)
    attachments = AttachmentStore(root / "attachments")
    deny = files_service.make_deny(root)

    benign_ref = attachments.put_bytes(
        b"# Uploaded Spec\n\nSummary from a digest attachment.\n",
        "text/markdown",
    )
    assert benign_ref is not None
    benign_path = attachments.path_for(benign_ref.digest)
    out = previews.extract_preview(
        benign_path, "markdown", "uploaded.md", config_dir=root, deny=deny, allow_heavy=False
    )
    assert out is not None
    assert out.meta is not None and out.meta["format"] == "markdown"
    assert "Uploaded Spec" in (out.snippet or "")

    secret_ref = attachments.put_bytes(
        b"OPENAI_API_KEY=sk-secret-value\n",
        "text/plain",
    )
    assert secret_ref is not None
    secret_path = attachments.path_for(secret_ref.digest)
    for bad_name in (".env", ".ｅｎｖ", "credentials.json", "docker-compose.yml", "id_rsa"):
        assert (
            previews.extract_preview(
                secret_path, "text", bad_name, config_dir=root, deny=deny, allow_heavy=True
            )
            is None
        ), f"secret derived_name {bad_name!r} leaked preview"


def test_xml_dtd_guard_rejects_large_comment_utf16_and_corrupt_deflate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expat DTD/entity guard blocks >4 KiB comment prefix & UTF-16; corrupt DEFLATE is safe."""
    # 1. >4 KiB leading XML comment before <!DOCTYPE>/<!ENTITY> must still be rejected.
    big_comment_docx = tmp_path / "comment_xxe.docx"
    big_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f"<!-- {'x' * 5000} -->"
        '<!DOCTYPE foo [<!ENTITY leak "EXPANDED_ENTITY">]>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body><w:p><w:r><w:t>&leak;</w:t></w:r></w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(big_comment_docx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", big_xml)
    assert (
        previews.extract_preview(big_comment_docx, "docx", big_comment_docx.name, allow_heavy=True)
        is None
    )

    # 2. UTF-16 encoded XML member with <!DOCTYPE>/<!ENTITY> must also be rejected.
    utf16_docx = tmp_path / "utf16_xxe.docx"
    utf16_xml = (
        '<?xml version="1.0" encoding="utf-16"?>'
        '<!DOCTYPE foo [<!ENTITY leak "UTF16_EXPANDED">]>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body><w:p><w:r><w:t>&leak;</w:t></w:r></w:p></w:body></w:document>"
    ).encode("utf-16")
    with zipfile.ZipFile(utf16_docx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", utf16_xml)
    assert previews.extract_preview(utf16_docx, "docx", utf16_docx.name, allow_heavy=True) is None

    # 3. Valid ZIP header with corrupted DEFLATE payload must return None (never raise zlib.error)
    # and persist a negative stamp via store.ensure_preview().
    deflate_root = tmp_path / "deflate_root"
    deflate_root.mkdir()
    root = config_root(monkeypatch, deflate_root)
    corrupt_docx = tmp_path / "bad_deflate.docx"
    _make_docx(corrupt_docx, with_thumb=False)
    raw = bytearray(corrupt_docx.read_bytes())
    # Corrupt compressed payload bytes inside the local file entry (keeping central directory).
    with zipfile.ZipFile(corrupt_docx, "r") as zf:
        info = zf.getinfo("word/document.xml")
        payload_start = info.header_offset + 30 + len(info.filename)
    for idx in range(payload_start, min(payload_start + 16, len(raw))):
        raw[idx] ^= 0xFF
    corrupt_docx.write_bytes(bytes(raw))
    assert (
        previews.extract_preview(corrupt_docx, "docx", corrupt_docx.name, allow_heavy=True) is None
    )

    session(root, SESSION, write_rows("w1", 1.0, corrupt_docx))
    indexer.rebuild_now(root)
    store = LibraryStore(root)
    with store.read() as conn:
        aid = conn.execute("SELECT asset_id FROM idx_assets").fetchone()[0]
    assert store.ensure_preview(aid) is True
    assert store.ensure_preview(aid) is False


def test_derived_name_denylist_does_not_inherit_sensitive_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Running with cwd inside config_dir or secrets/ must not reject benign derived_name."""
    from local_operator.session_files import service as files_service

    root = config_root(monkeypatch, tmp_path)
    deny = files_service.make_deny(root)

    notes = tmp_path / "notes.md"
    notes.write_text("# Team Notes\n\nAll clear.\n", encoding="utf-8")
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()

    for sensitive_cwd in (root, secrets_dir):
        monkeypatch.chdir(sensitive_cwd)
        out = previews.extract_preview(
            notes, "markdown", "notes.md", config_dir=root, deny=deny, allow_heavy=False
        )
        assert out is not None, f"benign notes.md falsely denied with cwd={sensitive_cwd}"
        assert "Team Notes" in (out.snippet or "")

        for secret_name in (".env", "credentials.json", "docker-compose.yml"):
            assert (
                previews.extract_preview(
                    notes, "text", secret_name, config_dir=root, deny=deny, allow_heavy=True
                )
                is None
            ), f"secret derived_name {secret_name!r} was not denied with cwd={sensitive_cwd}"
