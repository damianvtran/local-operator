"""Native rich-document reading for the builtin ``read`` tool.

WHY THIS MODULE EXISTS
----------------------
Previously, ``read`` treated PDFs, Office OOXML archives (``.xlsx``/``.xlsm``,
``.pptx``, ``.docx``), videos, and ``.bmp`` files as unreadable binary blobs (or
refused ``>2 MiB`` files with text-only ``head/tail`` advice), forcing agents into
ad-hoc shell scripts that missed uncached Excel formulas, mis-ordered PPTX slides,
and failed on scanned PDFs.

This module adds native, bounded rich-document extraction directly behind ``read``:

* Pure stdlib OOXML/ICS parsing shared with :mod:`local_operator.harness.artifact_integrity`
  (zero ``openpyxl``/``python-pptx``/``python-docx`` dependency) so integrity
  warnings (uncached formulas + lock-safe LibreOffice recalc recipe, formula errors,
  empty chart caches, broken media, slide layout overlaps) surface immediately on
  every read.
* Lazy ``pypdf.PdfReader(strict=False)`` extraction with automatic visual fallback
  for scanned / low-text PDFs via
  :func:`local_operator.harness.verifier_preview.render_deliverable_preview`.
* Typed ``visual=True`` rendering at ``1280px`` (:data:`IMAGE_SCREEN_MAX_EDGE`) for
  PDFs, Office documents, videos, ``.svg``, and ``.bmp`` with ``source_sha256``
  stamped on every emitted :class:`ImageContent`.
* Strict 16 KiB text bound (:data:`RICH_DOC_TEXT_LIMIT_CHARS`, below the 17 KiB
  replay bound) and zero regressions on raster images, plain-text ``.svg``,
  non-visual ``.bmp``, and ``raw=True`` / ranged ``.ics``.
"""

from __future__ import annotations

import base64
import hashlib
import io
import posixpath
import re
import shutil
import tempfile
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from local_operator.harness.artifact_integrity import (
    OOXML_MAX_ENTRIES,
    IntegrityFinding,
    XlsxCell,
    inspect_docx,
    inspect_ics,
    inspect_pptx,
    inspect_xlsx,
)
from local_operator.harness.types import (
    ImageContent,
    InvalidToolArgumentsError,
    TextContent,
    ToolResult,
)
from local_operator.harness.verifier_preview import (
    DEFAULT_MAX_PREVIEW_PAGES,
    MAX_FULL_RES_PREVIEW_PAGES,
    PreviewRenderResult,
    render_deliverable_preview,
)
from local_operator.imaging import IMAGE_SCREEN_MAX_EDGE, bound_image_for_model
from local_operator.media import sniff_image

# ---------------------------------------------------------------------------
# Size, window, and budget constants
# ---------------------------------------------------------------------------

#: Hard upper bound for PDF / Office / ICS / SVG / BMP rich reads (50 MiB).
MAX_RICH_DOC_BYTES = 50 * 1024 * 1024
#: Hard upper bound for video rich reads (512 MiB).
MAX_RICH_VIDEO_BYTES = 512 * 1024 * 1024
#: Maximum text characters emitted in one rich-document result (16 KiB,
#: strictly below ``READ_REPLAY_BOUND_CHARS = 17 KiB``).
RICH_DOC_TEXT_LIMIT_CHARS = 16 * 1024

#: Default page/slide/row/block windows when ``range`` is omitted.
DEFAULT_PDF_WINDOW_PAGES = 12
DEFAULT_PPTX_WINDOW_SLIDES = 12
DEFAULT_XLSX_WINDOW_ROWS = 80
DEFAULT_DOCX_WINDOW_BLOCKS = 120
DEFAULT_VISUAL_WINDOW_PAGES = DEFAULT_MAX_PREVIEW_PAGES  # 24

#: Scanned-PDF auto-visual fallback thresholds (Pillar 1.1).
PDF_SCAN_PAGE_MIN_NON_WS_CHARS = 40
PDF_SCAN_TOTAL_MIN_NON_WS_CHARS = 120
PDF_SCAN_SPARSE_PAGE_RATIO = 0.5

#: Per-format visual render timeouts (seconds).
PDF_VISUAL_TIMEOUT_S = 15.0
OFFICE_VISUAL_TIMEOUT_S = 20.0
VIDEO_VISUAL_TIMEOUT_S = 20.0
IMAGE_VISUAL_TIMEOUT_S = 15.0

#: Existing native raster extensions kept 100% byte-identical on builtin ``read``.
_PASSTHROUGH_RASTER_EXTS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".webp", ".heic", ".heif"}
)
_VIDEO_EXTS: frozenset[str] = frozenset({".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"})
_OOXML_EXT_TO_KIND: dict[str, Literal["xlsx", "pptx", "docx"]] = {
    ".xlsx": "xlsx",
    ".xlsm": "xlsx",
    ".pptx": "pptx",
    ".docx": "docx",
}

#: Range grammar: ``'start-end'``, ``'start-'``, or bare ``'start'``.
_RICH_RANGE_RE = re.compile(r"^(\d+)(?:\s*(-\s*(\d+)?))?$")

RichKind = Literal["pdf", "xlsx", "pptx", "docx", "video", "ics", "svg", "bmp"]


#: Extensions eligible for rich-document dispatch (checked before any I/O so
#: ordinary text/code/raster reads pay zero extra stat/open syscalls).
_CANDIDATE_RICH_EXTS: frozenset[str] = (
    frozenset({".pdf", ".ics", ".svg", ".bmp"}) | _VIDEO_EXTS | frozenset(_OOXML_EXT_TO_KIND)
)


# ---------------------------------------------------------------------------
# Candidate sniffing & classification
# ---------------------------------------------------------------------------


def _detect_rich_kind(
    path: Path,
    *,
    visual: bool = False,
    raw: bool = False,
    range_spec: str | None = None,
) -> RichKind | None:
    """Classify whether ``path`` should dispatch to rich-document reading.

    Gates on extension before performing any filesystem I/O so standard text
    (including streamed ranged reads) and raster image reads
    (``.png``/``.jpg``/``.gif``/``.webp``/``.heic``) incur zero extra syscalls
    and stay byte-identical. Plain-text ``.svg`` (``visual=False``), non-visual
    ``.bmp`` (``visual=False``), and ``raw=True`` / ranged ``.ics`` also fall
    through untouched.
    """
    suffix = path.suffix.lower()
    if suffix in _PASSTHROUGH_RASTER_EXTS or suffix not in _CANDIDATE_RICH_EXTS:
        return None
    if suffix == ".svg":
        return "svg" if visual else None
    if suffix == ".bmp":
        return "bmp" if visual else None
    if suffix in _VIDEO_EXTS:
        return "video"

    try:
        st = path.stat()
    except OSError:
        return None
    if st.st_size <= 0:
        return None

    if suffix == ".ics":
        if raw or range_spec:
            return None
        try:
            with open(path, "rb") as handle:
                head = handle.read(4096)
        except OSError:
            return None
        if b"begin:vcalendar" in head.lower():
            return "ics"
        return None

    try:
        with open(path, "rb") as handle:
            head = handle.read(16)
    except OSError:
        return None

    # PDF magic sniff (%PDF-).
    if suffix == ".pdf":
        if head.startswith(b"%PDF-"):
            return "pdf"
        return None

    # OOXML ZIP sniff (PK\x03\x04 + required part).
    ooxml_kind = _OOXML_EXT_TO_KIND.get(suffix)
    if ooxml_kind is not None and head.startswith(b"PK\x03\x04"):
        if st.st_size > MAX_RICH_DOC_BYTES:
            return ooxml_kind
        try:
            with zipfile.ZipFile(path, "r") as zf:
                infos = zf.infolist()
                if len(infos) > OOXML_MAX_ENTRIES:
                    # Let OOXML reader emit the explicit ZIP-bomb error for Office files.
                    return ooxml_kind
                names = {posixpath.normpath(info.filename.lstrip("/")).lower() for info in infos}
                if ooxml_kind == "xlsx" and "xl/workbook.xml" in names:
                    return "xlsx"
                if ooxml_kind == "pptx" and "ppt/presentation.xml" in names:
                    return "pptx"
                if ooxml_kind == "docx" and "word/document.xml" in names:
                    return "docx"
        except (zipfile.BadZipFile, OSError):
            return ooxml_kind

    return None


def is_rich_document_candidate(
    path: Path,
    *,
    visual: bool = False,
    raw: bool = False,
    range_spec: str | None = None,
) -> bool:
    """Return True if ``path`` should be served by :func:`read_rich_document`."""
    return _detect_rich_kind(path, visual=visual, raw=raw, range_spec=range_spec) is not None


# ---------------------------------------------------------------------------
# Shared range, image, text-budget, and formatting helpers
# ---------------------------------------------------------------------------


def _parse_rich_range(
    spec: str,
    *,
    bare_is_single: bool,
) -> tuple[int, int | None]:
    """Parse 1-based inclusive ``start-end``, ``start-``, or bare ``start``."""
    match = _RICH_RANGE_RE.match(spec.strip())
    if not match:
        raise InvalidToolArgumentsError(  # i18n: ignore model-facing prompt
            f"invalid range '{spec}' (expected 'start-end', 'start-' or 'start')"
        )
    start = int(match.group(1))
    if start < 1:
        raise InvalidToolArgumentsError(  # i18n: ignore model-facing prompt
            f"invalid range '{spec}': start must be >= 1"
        )
    has_dash = match.group(2) is not None
    if has_dash:
        end = int(match.group(3)) if match.group(3) else None
    else:
        end = start if bare_is_single else None
    if end is not None and end < start:
        raise InvalidToolArgumentsError(  # i18n: ignore model-facing prompt
            f"invalid range '{spec}': end must be >= start"
        )
    return start, end


def _cap_rich_text(
    text: str,
    *,
    limit: int = RICH_DOC_TEXT_LIMIT_CHARS,
    footer: str = "",
) -> str:
    """Strictly bound rich-document text output to ``<= limit`` characters."""
    if len(text) <= limit:
        return text
    suffix = f"\n\n[truncated at {limit} chars]"
    if footer:
        suffix = f"\n\n[truncated at {limit} chars; {footer}]"
    room = max(0, limit - len(suffix))
    clipped = text[:room]
    cut = clipped.rfind("\n")
    if cut > room // 2:
        clipped = clipped[:cut]
    combined = clipped + suffix
    if len(combined) > limit:
        return combined[:limit]
    return combined


def _apply_redact(text: str, redact: Callable[[str], str] | None) -> str:
    if redact is None or not text:
        return text
    return redact(text)


def _finalize_preview_images(
    images: Sequence[ImageContent],
    *,
    max_edge: int = IMAGE_SCREEN_MAX_EDGE,
) -> list[ImageContent]:
    """Guarantee every emitted ``ImageContent`` has valid bounded bytes and ``source_sha256``."""
    finalized: list[ImageContent] = []
    for img in images:
        if not img.data:
            continue
        try:
            raw = base64.b64decode(img.data, validate=True)
        except (ValueError, TypeError):
            continue
        info = sniff_image(raw)
        if info is None:
            continue
        if info.width is None or info.height is None or max(info.width, info.height) > max_edge:
            bounded_bytes, mime_type, _summary = bound_image_for_model(raw, info, max_edge=max_edge)
        else:
            bounded_bytes = raw
            mime_type = info.mime_type or img.mime_type
        sha = img.source_sha256 or hashlib.sha256(bounded_bytes).hexdigest()
        finalized.append(
            ImageContent(
                data=base64.b64encode(bounded_bytes).decode("ascii"),
                mime_type=mime_type,
                source_sha256=sha,
            )
        )
    return finalized


def _render_office_preview_safe(
    path: Path,
    *,
    pages: Sequence[int] | Literal["all"] | None,
    timeout_s: float,
    max_edge: int = IMAGE_SCREEN_MAX_EDGE,
) -> PreviewRenderResult:
    """Delegate to ``render_deliverable_preview``, staging ``.xlsm`` as ``.xlsx`` if needed."""
    if path.suffix.lower() != ".xlsm":
        return render_deliverable_preview(
            path,
            pages=pages,
            max_pages=DEFAULT_MAX_PREVIEW_PAGES,
            timeout_s=timeout_s,
            max_edge=max_edge,
        )
    # ``verifier_preview.OFFICE_EXTENSIONS`` lists ``.xlsx`` but not ``.xlsm``; copying
    # read-only into a private tempdir as ``.xlsx`` lets headless soffice render it safely.
    with tempfile.TemporaryDirectory(prefix="lop-rich-xlsm-") as tmp_dir:
        staged = Path(tmp_dir) / f"{path.stem}.xlsx"
        shutil.copyfile(path, staged)
        return render_deliverable_preview(
            staged,
            pages=pages,
            max_pages=DEFAULT_MAX_PREVIEW_PAGES,
            timeout_s=timeout_s,
            max_edge=max_edge,
        )


def _format_findings_banner(
    findings: Sequence[IntegrityFinding],
    *,
    title: str = "INTEGRITY WARNINGS",
) -> str:
    if not findings:
        return ""
    lines = [f"!!! {title} ({len(findings)}) !!!"]
    for finding in findings:
        tag = "ERROR" if finding.blocking else "ADVISORY"
        lines.append(f"- [{tag}:{finding.code}] {finding.message}")
        if finding.remediation_hint:
            lines.append(  # i18n: ignore model-facing prompt
                f"  Remediation: {finding.remediation_hint}"
            )
    return "\n".join(lines)


def _format_markdown_table(rows: Sequence[Sequence[str]], *, max_cell_chars: int = 160) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    if width <= 0:
        return ""

    def _clean(val: str) -> str:
        text = " ".join(val.splitlines()).replace("|", "\\|").strip()
        if len(text) > max_cell_chars:
            return text[: max_cell_chars - 3] + "..."
        return text

    padded = [[_clean(r[i]) if i < len(r) else "" for i in range(width)] for r in rows]
    out = [
        "| " + " | ".join(padded[0]) + " |",
        "| " + " | ".join("---" for _ in range(width)) + " |",
    ]
    for row in padded[1:]:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def _rich_result(
    tool_call_id: str,
    text: str,
    *,
    path: Path,
    range_key: str,
    suffix: str,
    images: Sequence[ImageContent] = (),
    is_error: bool = False,
    useless: bool = False,
    redact: Callable[[str], str] | None = None,
    footer: str = "",
) -> ToolResult:
    scrubbed = _apply_redact(text, redact)
    capped = _cap_rich_text(scrubbed, limit=RICH_DOC_TEXT_LIMIT_CHARS, footer=footer)
    content: list[Any] = [TextContent(text=capped)]
    content.extend(images)
    details: dict[str, Any] = {
        "path": str(path),
        "range": range_key,
        "rich_document": suffix,
    }
    if useless:
        details["useless"] = True
    return ToolResult(
        tool_call_id=tool_call_id,
        tool_name="read",
        content=content,
        details=details,
        is_error=is_error,
        useless=useless,
    )


def _size_limit_error(
    tool_call_id: str,
    path: Path,
    *,
    size: int,
    limit: int,
    suffix: str,
    redact: Callable[[str], str] | None = None,
) -> ToolResult:
    return _rich_result(
        tool_call_id,
        f"Rich document too large to read ({size} bytes; limit {limit} bytes): {path}.",
        path=path,
        range_key="error",
        suffix=suffix,
        is_error=True,
        redact=redact,
    )


def _format_visual_note(
    preview: PreviewRenderResult,
    *,
    display: str,
    unit: str,
) -> str:
    rendered = preview.rendered_pages
    total_part = f" of {preview.total_pages}" if preview.total_pages is not None else ""
    if len(rendered) > MAX_FULL_RES_PREVIEW_PAGES:
        span = f"{rendered[0]}-{rendered[-1]}" if rendered else ""
        return (
            f"[Rendered {len(rendered)} {unit}(s){total_part} ({span}) as "
            f"{len(preview.images)} 2x3 contact sheet(s) via {preview.renderer or 'renderer'}. "
            f'Inspect fine detail at full resolution with read(path="{display}", '
            f'range="{rendered[0]}-{min(rendered[-1], rendered[0] + 3)}", visual=true).]'
        )
    page_list = ", ".join(str(p) for p in rendered)
    return (
        f"[Rendered {unit}(s) {page_list}{total_part} at full resolution (up to "
        f"{IMAGE_SCREEN_MAX_EDGE}px) via {preview.renderer or 'renderer'}.]"
    )


# ---------------------------------------------------------------------------
# Per-format readers
# ---------------------------------------------------------------------------


def _read_pdf(
    tool_call_id: str,
    path: Path,
    *,
    range_spec: str | None,
    visual: bool,
    display: str,
    suffix: str,
    redact: Callable[[str], str] | None,
) -> ToolResult:
    try:
        st = path.stat()
    except OSError as exc:
        return _rich_result(
            tool_call_id,
            f"Cannot read PDF {display}: {exc}",
            path=path,
            range_key="error",
            suffix=suffix,
            is_error=True,
            redact=redact,
        )
    if st.st_size > MAX_RICH_DOC_BYTES:
        return _size_limit_error(
            tool_call_id,
            path,
            size=st.st_size,
            limit=MAX_RICH_DOC_BYTES,
            suffix=suffix,
            redact=redact,
        )

    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        return _rich_result(
            tool_call_id,
            f"Cannot read PDF {display}: {exc}",
            path=path,
            range_key="error",
            suffix=suffix,
            is_error=True,
            redact=redact,
        )

    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes), strict=False)
        if reader.is_encrypted:
            decrypted = False
            try:
                decrypted = bool(reader.decrypt(""))
            except Exception:  # noqa: BLE001
                decrypted = False
            if not decrypted:
                return _rich_result(
                    tool_call_id,
                    (
                        f"PDF {display} is password-protected (encrypted) and cannot be read "
                        "without the password."
                    ),
                    path=path,
                    range_key="encrypted",
                    suffix=suffix,
                    is_error=True,
                    redact=redact,
                )
        total_pages = len(reader.pages)
    except Exception as exc:  # noqa: BLE001
        return _rich_result(
            tool_call_id,
            f"Failed to parse PDF {display}: {exc}",
            path=path,
            range_key="error",
            suffix=suffix,
            is_error=True,
            redact=redact,
        )

    if total_pages <= 0:
        return _rich_result(
            tool_call_id,
            f"PDF {display} contains 0 pages.",
            path=path,
            range_key="empty",
            suffix=suffix,
            is_error=True,
            redact=redact,
        )

    default_window = DEFAULT_VISUAL_WINDOW_PAGES if visual else DEFAULT_PDF_WINDOW_PAGES
    if range_spec:
        start, parsed_end = _parse_rich_range(range_spec, bare_is_single=True)
        end = (
            min(total_pages, parsed_end)
            if parsed_end is not None
            else min(total_pages, start + default_window - 1)
        )
    else:
        start = 1
        end = min(total_pages, default_window)

    if start > total_pages:
        return _rich_result(
            tool_call_id,
            f"(page range {range_spec} is beyond end of PDF {display} ({total_pages} pages))",
            path=path,
            range_key=f"pages:{range_spec}",
            suffix=suffix,
            useless=True,
            redact=redact,
        )

    page_numbers = list(range(start, end + 1))
    page_texts: list[tuple[int, str]] = []
    non_ws_counts: list[int] = []
    for pno in page_numbers:
        try:
            extracted = reader.pages[pno - 1].extract_text() or ""
        except Exception:  # noqa: BLE001
            extracted = ""
        page_texts.append((pno, extracted))
        non_ws_counts.append(len("".join(extracted.split())))

    sparse_pages = sum(1 for c in non_ws_counts if c < PDF_SCAN_PAGE_MIN_NON_WS_CHARS)
    total_non_ws = sum(non_ws_counts)
    auto_visual = (
        bool(non_ws_counts) and (sparse_pages / len(non_ws_counts)) >= PDF_SCAN_SPARSE_PAGE_RATIO
    ) or (total_non_ws < PDF_SCAN_TOTAL_MIN_NON_WS_CHARS)

    should_render = visual or auto_visual
    finalized_images: list[ImageContent] = []
    visual_notes: list[str] = []

    if should_render:
        render_pages = page_numbers[:DEFAULT_MAX_PREVIEW_PAGES]
        preview = render_deliverable_preview(
            path,
            pages=render_pages,
            max_pages=DEFAULT_MAX_PREVIEW_PAGES,
            timeout_s=PDF_VISUAL_TIMEOUT_S,
            max_edge=IMAGE_SCREEN_MAX_EDGE,
        )
        if preview.ok:
            finalized_images = _finalize_preview_images(
                preview.images, max_edge=IMAGE_SCREEN_MAX_EDGE
            )
            if finalized_images:
                if auto_visual and not visual:
                    visual_notes.append(  # i18n: ignore model-facing prompt
                        f"[Auto-visual fallback: {sparse_pages}/{len(non_ws_counts)} window "
                        f"page(s) had <{PDF_SCAN_PAGE_MIN_NON_WS_CHARS} non-whitespace chars "
                        f"(total {total_non_ws}); rendered page image(s).]"
                    )
                visual_notes.append(_format_visual_note(preview, display=display, unit="page"))
            else:
                visual_notes.append(  # i18n: ignore model-facing prompt
                    "[Visual preview produced no valid image bytes; showing extracted text.]"
                )
        else:
            reason = preview.error or "PDF rasterizer unavailable"
            prefix = "Visual preview unavailable" if visual else "Auto-visual fallback unavailable"
            visual_notes.append(  # i18n: ignore model-facing prompt
                f"[{prefix}: {reason}. Showing extracted text.]"
            )

    parts = [f"=== PDF: {display} ({total_pages} page(s); showing pages {start}-{end}) ==="]
    parts.extend(visual_notes)
    for pno, text in page_texts:
        cleaned = text.strip()
        parts.append(  # i18n: ignore model-facing prompt
            f"--- Page {pno}/{total_pages} ---\n{cleaned or '(no extractable text)'}"
        )

    footer = ""
    if end < total_pages:
        next_start = end + 1
        next_end = min(total_pages, next_start + default_window - 1)
        vis_arg = ", visual=true" if visual else ""
        footer = (
            f"pages {next_start}-{total_pages} not shown; continue with "
            f'read(path="{display}", range="{next_start}-{next_end}"{vis_arg})'
        )
        parts.append(f"[{footer}]")

    range_key = f"pages:{start}-{end}:visual" if finalized_images else f"pages:{start}-{end}"
    return _rich_result(
        tool_call_id,
        "\n\n".join(parts),
        path=path,
        range_key=range_key,
        suffix=suffix,
        images=finalized_images,
        redact=redact,
        footer=footer,
    )


def _format_xlsx_cell(cell: XlsxCell) -> str:
    if cell.formula is not None:
        if cell.uncached:
            return f"<UNCACHED> [={cell.formula}]"
        val = cell.value if cell.value != "" else '""'
        return f"{val} [={cell.formula}]"
    return cell.value


def _read_xlsx(
    tool_call_id: str,
    path: Path,
    *,
    range_spec: str | None,
    visual: bool,
    display: str,
    suffix: str,
    redact: Callable[[str], str] | None,
) -> ToolResult:
    try:
        st = path.stat()
    except OSError as exc:
        return _rich_result(
            tool_call_id,
            f"Cannot read spreadsheet {display}: {exc}",
            path=path,
            range_key="error",
            suffix=suffix,
            is_error=True,
            redact=redact,
        )
    if st.st_size > MAX_RICH_DOC_BYTES:
        return _size_limit_error(
            tool_call_id,
            path,
            size=st.st_size,
            limit=MAX_RICH_DOC_BYTES,
            suffix=suffix,
            redact=redact,
        )

    row_start = 1
    row_end: int | None = DEFAULT_XLSX_WINDOW_ROWS
    visual_pages: list[int] | Literal["all"] = "all"
    visual_range_label = "all"

    if range_spec:
        if visual:
            p_start, p_end = _parse_rich_range(range_spec, bare_is_single=True)
            eff_end = (
                min(p_start + DEFAULT_MAX_PREVIEW_PAGES - 1, p_end)
                if p_end is not None
                else p_start + DEFAULT_MAX_PREVIEW_PAGES - 1
            )
            visual_pages = list(range(p_start, eff_end + 1))
            visual_range_label = f"{p_start}-{eff_end}"
        else:
            row_start, parsed_end = _parse_rich_range(range_spec, bare_is_single=False)
            row_end = (
                parsed_end if parsed_end is not None else row_start + DEFAULT_XLSX_WINDOW_ROWS - 1
            )

    inspection = inspect_xlsx(
        path,
        max_file_bytes=MAX_RICH_DOC_BYTES,
        collect_preview_rows=not visual,
        row_start=row_start,
        row_end=row_end,
    )
    if not inspection.sheets and inspection.findings:
        msg = "; ".join(f.message for f in inspection.findings)
        return _rich_result(
            tool_call_id,
            f"Failed to read spreadsheet {display}: {msg}",
            path=path,
            range_key="error",
            suffix=suffix,
            is_error=True,
            redact=redact,
        )

    sheet_inv = ", ".join(f"{s.name} [{s.row_count}x{s.col_count}]" for s in inspection.sheets)
    parts: list[str] = [
        f"=== Spreadsheet: {display} ({len(inspection.sheets)} sheet(s), "
        f"{inspection.chart_count} chart(s)) ===",
        f"Sheets: {sheet_inv}",
    ]
    banner = _format_findings_banner(inspection.findings)
    if banner:
        parts.append(banner)

    if visual:
        preview = _render_office_preview_safe(
            path,
            pages=visual_pages,
            timeout_s=OFFICE_VISUAL_TIMEOUT_S,
            max_edge=IMAGE_SCREEN_MAX_EDGE,
        )
        finalized = (
            _finalize_preview_images(preview.images, max_edge=IMAGE_SCREEN_MAX_EDGE)
            if preview.ok
            else []
        )
        if finalized:
            parts.append(_format_visual_note(preview, display=display, unit="page"))
            return _rich_result(
                tool_call_id,
                "\n\n".join(parts),
                path=path,
                range_key=f"pages:{visual_range_label}:visual",
                suffix=suffix,
                images=finalized,
                redact=redact,
            )
        reason = preview.error or "LibreOffice/PDF rasterizer unavailable"
        parts.append(  # i18n: ignore model-facing prompt
            f"[Visual preview unavailable: {reason}. Falling back to tabular text.]"
        )
        # Re-extract rows for graceful fallback when visual rendering is unavailable.
        inspection = inspect_xlsx(
            path,
            max_file_bytes=MAX_RICH_DOC_BYTES,
            collect_preview_rows=True,
            row_start=1,
            row_end=DEFAULT_XLSX_WINDOW_ROWS,
        )

    max_total_rows = max((s.row_count for s in inspection.sheets), default=0)
    for sheet in inspection.sheets:
        header_line = (
            f"--- Sheet: {sheet.name} [{sheet.row_count}x{sheet.col_count}] "
            f"(formulas={sheet.formula_count}, uncached={sheet.uncached_count}, "
            f"errors={sheet.error_count}) ---"
        )
        if not sheet.preview_rows:
            parts.append(  # i18n: ignore model-facing prompt
                f"{header_line}\n(no populated cells in rows {row_start}-{row_end})"
            )
            continue
        col_indices = sorted({col for _, rcells in sheet.preview_rows for col in rcells})
        col_headers = ["Row", *(_col_letter(c) for c in col_indices)]
        table_rows: list[list[str]] = [col_headers]
        for rnum, rcells in sheet.preview_rows:
            table_rows.append(
                [
                    str(rnum),
                    *(_format_xlsx_cell(rcells[c]) if c in rcells else "" for c in col_indices),
                ]
            )
        parts.append(f"{header_line}\n{_format_markdown_table(table_rows)}")

    footer = ""
    if row_end is not None and max_total_rows > row_end:
        next_start = row_end + 1
        next_end = min(max_total_rows, next_start + DEFAULT_XLSX_WINDOW_ROWS - 1)
        footer = (
            f'continue rows with read(path="{display}", range="{next_start}-{next_end}") '
            f"or render visually with visual=true"
        )
        parts.append(f"[{footer}]")

    return _rich_result(
        tool_call_id,
        "\n\n".join(parts),
        path=path,
        range_key=f"rows:{row_start}-{row_end}",
        suffix=suffix,
        redact=redact,
        footer=footer,
    )


def _col_letter(idx: int) -> str:
    chars: list[str] = []
    n = max(1, idx)
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


def _read_pptx(
    tool_call_id: str,
    path: Path,
    *,
    range_spec: str | None,
    visual: bool,
    display: str,
    suffix: str,
    redact: Callable[[str], str] | None,
) -> ToolResult:
    try:
        st = path.stat()
    except OSError as exc:
        return _rich_result(
            tool_call_id,
            f"Cannot read presentation {display}: {exc}",
            path=path,
            range_key="error",
            suffix=suffix,
            is_error=True,
            redact=redact,
        )
    if st.st_size > MAX_RICH_DOC_BYTES:
        return _size_limit_error(
            tool_call_id,
            path,
            size=st.st_size,
            limit=MAX_RICH_DOC_BYTES,
            suffix=suffix,
            redact=redact,
        )

    inspection = inspect_pptx(path, max_file_bytes=MAX_RICH_DOC_BYTES)
    if not inspection.slides and inspection.findings:
        msg = "; ".join(f.message for f in inspection.findings)
        return _rich_result(
            tool_call_id,
            f"Failed to read presentation {display}: {msg}",
            path=path,
            range_key="error",
            suffix=suffix,
            is_error=True,
            redact=redact,
        )

    total_slides = len(inspection.slides)
    default_window = DEFAULT_VISUAL_WINDOW_PAGES if visual else DEFAULT_PPTX_WINDOW_SLIDES
    if range_spec:
        start, parsed_end = _parse_rich_range(range_spec, bare_is_single=True)
        end = (
            min(total_slides, parsed_end)
            if parsed_end is not None
            else min(total_slides, start + default_window - 1)
        )
    else:
        start = 1
        end = min(total_slides, default_window)

    if start > total_slides:
        return _rich_result(
            tool_call_id,
            (
                f"(slide range {range_spec} is beyond end of presentation {display} "
                f"({total_slides} slides))"
            ),
            path=path,
            range_key=f"slides:{range_spec}",
            suffix=suffix,
            useless=True,
            redact=redact,
        )

    window_slides = inspection.slides[start - 1 : end]
    parts: list[str] = [
        f"=== Presentation: {display} ({total_slides} slide(s); showing slides {start}-{end}) ==="
    ]
    banner = _format_findings_banner(inspection.findings, title="INTEGRITY / LAYOUT WARNINGS")
    if banner:
        parts.append(banner)

    finalized_images: list[ImageContent] = []
    if visual:
        render_slide_nums = [s.index for s in window_slides[:DEFAULT_MAX_PREVIEW_PAGES]]
        preview = _render_office_preview_safe(
            path,
            pages=render_slide_nums,
            timeout_s=OFFICE_VISUAL_TIMEOUT_S,
            max_edge=IMAGE_SCREEN_MAX_EDGE,
        )
        if preview.ok:
            finalized_images = _finalize_preview_images(
                preview.images, max_edge=IMAGE_SCREEN_MAX_EDGE
            )
            if finalized_images:
                parts.append(_format_visual_note(preview, display=display, unit="slide"))
        else:
            reason = preview.error or "LibreOffice/PDF rasterizer unavailable"
            parts.append(  # i18n: ignore model-facing prompt
                f"[Visual preview unavailable: {reason}. Showing slide text.]"
            )

    for slide in window_slides:
        title_part = f" — {slide.title}" if slide.title else ""
        media_part = f" [media: {slide.media_count}]" if slide.media_count else ""
        slide_lines = [f"--- Slide {slide.index}/{total_slides}{title_part}{media_part} ---"]
        if slide.paragraphs:
            slide_lines.extend(slide.paragraphs)
        for tbl in slide.tables:
            slide_lines.append(_format_markdown_table(tbl))
        if slide.notes:
            slide_lines.append(f"[Speaker notes] {slide.notes}")  # i18n: ignore model-facing prompt
        if len(slide_lines) == 1:
            slide_lines.append("(no text content)")  # i18n: ignore model-facing prompt
        parts.append("\n".join(slide_lines))

    footer = ""
    if end < total_slides:
        next_start = end + 1
        next_end = min(total_slides, next_start + default_window - 1)
        vis_arg = ", visual=true" if visual else ""
        footer = (
            f"slides {next_start}-{total_slides} not shown; continue with "
            f'read(path="{display}", range="{next_start}-{next_end}"{vis_arg})'
        )
        parts.append(f"[{footer}]")

    range_key = f"slides:{start}-{end}:visual" if finalized_images else f"slides:{start}-{end}"
    return _rich_result(
        tool_call_id,
        "\n\n".join(parts),
        path=path,
        range_key=range_key,
        suffix=suffix,
        images=finalized_images,
        redact=redact,
        footer=footer,
    )


def _read_docx(
    tool_call_id: str,
    path: Path,
    *,
    range_spec: str | None,
    visual: bool,
    display: str,
    suffix: str,
    redact: Callable[[str], str] | None,
) -> ToolResult:
    try:
        st = path.stat()
    except OSError as exc:
        return _rich_result(
            tool_call_id,
            f"Cannot read document {display}: {exc}",
            path=path,
            range_key="error",
            suffix=suffix,
            is_error=True,
            redact=redact,
        )
    if st.st_size > MAX_RICH_DOC_BYTES:
        return _size_limit_error(
            tool_call_id,
            path,
            size=st.st_size,
            limit=MAX_RICH_DOC_BYTES,
            suffix=suffix,
            redact=redact,
        )

    inspection = inspect_docx(path, max_file_bytes=MAX_RICH_DOC_BYTES)
    if not inspection.blocks and not inspection.headers and not inspection.footers:
        fatal = [f for f in inspection.findings if f.code in ("DOCX_CORRUPT", "OOXML_UNSAFE")]
        if fatal:
            return _rich_result(
                tool_call_id,
                f"Failed to read document {display}: {'; '.join(f.message for f in fatal)}",
                path=path,
                range_key="error",
                suffix=suffix,
                is_error=True,
                redact=redact,
            )

    total_blocks = len(inspection.blocks)
    parts: list[str] = [
        f"=== Document: {display} ({total_blocks} block(s), {inspection.media_count} media, "
        f"{len(inspection.comments)} comment(s)) ==="
    ]
    banner = _format_findings_banner(inspection.findings)
    if banner:
        parts.append(banner)

    if visual:
        visual_pages: list[int] | Literal["all"] = "all"
        visual_label = "all"
        if range_spec:
            p_start, p_end = _parse_rich_range(range_spec, bare_is_single=True)
            eff_end = (
                min(p_start + DEFAULT_MAX_PREVIEW_PAGES - 1, p_end)
                if p_end is not None
                else p_start + DEFAULT_MAX_PREVIEW_PAGES - 1
            )
            visual_pages = list(range(p_start, eff_end + 1))
            visual_label = f"{p_start}-{eff_end}"
        preview = _render_office_preview_safe(
            path,
            pages=visual_pages,
            timeout_s=OFFICE_VISUAL_TIMEOUT_S,
            max_edge=IMAGE_SCREEN_MAX_EDGE,
        )
        finalized = (
            _finalize_preview_images(preview.images, max_edge=IMAGE_SCREEN_MAX_EDGE)
            if preview.ok
            else []
        )
        if finalized:
            parts.append(_format_visual_note(preview, display=display, unit="page"))
            return _rich_result(
                tool_call_id,
                "\n\n".join(parts),
                path=path,
                range_key=f"pages:{visual_label}:visual",
                suffix=suffix,
                images=finalized,
                redact=redact,
            )
        reason = preview.error or "LibreOffice/PDF rasterizer unavailable"
        parts.append(  # i18n: ignore model-facing prompt
            f"[Visual preview unavailable: {reason}. Falling back to extracted text.]"
        )

    if range_spec:
        start, parsed_end = _parse_rich_range(range_spec, bare_is_single=False)
        end = (
            min(total_blocks, parsed_end)
            if parsed_end is not None
            else min(total_blocks, start + DEFAULT_DOCX_WINDOW_BLOCKS - 1)
        )
    else:
        start = 1
        end = min(total_blocks, DEFAULT_DOCX_WINDOW_BLOCKS)

    if total_blocks > 0 and start > total_blocks:
        return _rich_result(
            tool_call_id,
            (
                f"(block range {range_spec} is beyond end of document {display} "
                f"({total_blocks} blocks))"
            ),
            path=path,
            range_key=f"blocks:{range_spec}",
            suffix=suffix,
            useless=True,
            redact=redact,
        )

    if start == 1 and inspection.headers:
        parts.append(  # i18n: ignore model-facing prompt
            "[Headers] " + " ; ".join(inspection.headers[:3])
        )

    for idx in range(start, end + 1):
        block = inspection.blocks[idx - 1]
        if block.kind == "heading":
            hashes = "#" * max(1, min(6, block.level))
            parts.append(f"[{idx}] {hashes} {block.text}")
        elif block.kind == "table":
            parts.append(f"[{idx}]\n{_format_markdown_table(block.rows)}")
        else:
            parts.append(f"[{idx}] {block.text}")

    if end >= total_blocks and inspection.footers:
        parts.append(  # i18n: ignore model-facing prompt
            "[Footers] " + " ; ".join(inspection.footers[:3])
        )

    if inspection.comments and (start == 1 or end >= total_blocks):
        comment_lines = ["--- Comments ---"]
        for c in inspection.comments[:25]:
            who = c.author or "unknown"
            when = f" ({c.date})" if c.date else ""
            comment_lines.append(f"- [{c.comment_id}] {who}{when}: {c.text}")
        parts.append("\n".join(comment_lines))

    footer = ""
    if end < total_blocks:
        next_start = end + 1
        next_end = min(total_blocks, next_start + DEFAULT_DOCX_WINDOW_BLOCKS - 1)
        footer = (
            f"blocks {next_start}-{total_blocks} not shown; continue with "
            f'read(path="{display}", range="{next_start}-{next_end}")'
        )
        parts.append(f"[{footer}]")

    return _rich_result(
        tool_call_id,
        "\n\n".join(parts),
        path=path,
        range_key=f"blocks:{start}-{end}",
        suffix=suffix,
        redact=redact,
        footer=footer,
    )


def _read_video(
    tool_call_id: str,
    path: Path,
    *,
    range_spec: str | None,
    display: str,
    suffix: str,
    redact: Callable[[str], str] | None,
) -> ToolResult:
    try:
        st = path.stat()
    except OSError as exc:
        return _rich_result(
            tool_call_id,
            f"Cannot read video {display}: {exc}",
            path=path,
            range_key="error",
            suffix=suffix,
            is_error=True,
            redact=redact,
        )
    if st.st_size > MAX_RICH_VIDEO_BYTES:
        return _size_limit_error(
            tool_call_id,
            path,
            size=st.st_size,
            limit=MAX_RICH_VIDEO_BYTES,
            suffix=suffix,
            redact=redact,
        )

    pages_arg: list[int] | None = None
    frame_key = "contact"
    if range_spec:
        start, end = _parse_rich_range(range_spec, bare_is_single=True)
        eff_end = (
            min(start + DEFAULT_MAX_PREVIEW_PAGES - 1, end)
            if end is not None
            else start + DEFAULT_MAX_PREVIEW_PAGES - 1
        )
        pages_arg = list(range(start, eff_end + 1))
        frame_key = f"{start}-{eff_end}"

    preview = render_deliverable_preview(
        path,
        pages=pages_arg,
        max_pages=DEFAULT_MAX_PREVIEW_PAGES,
        timeout_s=VIDEO_VISUAL_TIMEOUT_S,
        max_edge=IMAGE_SCREEN_MAX_EDGE,
    )
    if not preview.ok:
        return _rich_result(
            tool_call_id,
            preview.error or f"Unable to inspect video {display}.",
            path=path,
            range_key=f"frames:{frame_key}",
            suffix=suffix,
            is_error=True,
            redact=redact,
        )

    finalized = _finalize_preview_images(preview.images, max_edge=IMAGE_SCREEN_MAX_EDGE)
    if not finalized:
        return _rich_result(
            tool_call_id,
            f"Video preview for {display} produced no valid frames.",
            path=path,
            range_key=f"frames:{frame_key}",
            suffix=suffix,
            is_error=True,
            redact=redact,
        )

    # Rewrite verifier_preview's internal ``render_preview`` hint to native ``read`` syntax.
    clean_summary = preview.summary.split("Call render_preview", 1)[0].strip()
    hint = (
        f'Inspect a single frame at full resolution with read(path="{display}", range="1").'
        if pages_arg is None
        else f'View overview contact sheet with read(path="{display}").'
    )
    body = f"=== Video: {display} ===\n{clean_summary}\n[{hint}]"
    return _rich_result(
        tool_call_id,
        body,
        path=path,
        range_key=f"frames:{frame_key}",
        suffix=suffix,
        images=finalized,
        redact=redact,
    )


def _read_ics(
    tool_call_id: str,
    path: Path,
    *,
    display: str,
    suffix: str,
    redact: Callable[[str], str] | None,
) -> ToolResult:
    try:
        st = path.stat()
    except OSError as exc:
        return _rich_result(
            tool_call_id,
            f"Cannot read calendar {display}: {exc}",
            path=path,
            range_key="error",
            suffix=suffix,
            is_error=True,
            redact=redact,
        )
    if st.st_size > MAX_RICH_DOC_BYTES:
        return _size_limit_error(
            tool_call_id,
            path,
            size=st.st_size,
            limit=MAX_RICH_DOC_BYTES,
            suffix=suffix,
            redact=redact,
        )

    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return _rich_result(
            tool_call_id,
            f"Cannot read calendar {display}: {exc}",
            path=path,
            range_key="error",
            suffix=suffix,
            is_error=True,
            redact=redact,
        )

    inspection = inspect_ics(content, path=str(path))
    cal_title = f" ({inspection.calendar_name})" if inspection.calendar_name else ""
    parts: list[str] = [
        f"=== Calendar: {display}{cal_title} "
        f"({len(inspection.events)} event(s), {len(inspection.todos)} todo(s)) ==="
    ]
    banner = _format_findings_banner(inspection.findings, title="ICS VALIDITY WARNINGS")
    if banner:
        parts.append(banner)

    if inspection.events:
        ev_lines = ["--- Events ---"]
        for idx, ev in enumerate(inspection.events, start=1):
            span = ev.dtstart or "?"
            if ev.dtend:
                span += f" -> {ev.dtend}"
            elif ev.duration:
                span += f" ({ev.duration})"
            meta = [span]
            if ev.rrule:
                meta.append(f"RRULE={ev.rrule}")  # i18n: ignore model-facing prompt
            if ev.location:
                meta.append(f"loc={ev.location}")  # i18n: ignore model-facing prompt
            if ev.status:
                meta.append(f"status={ev.status}")  # i18n: ignore model-facing prompt
            ev_lines.append(f"{idx}. {ev.summary or '(untitled)'} [{'; '.join(meta)}]")
            if ev.organizer:
                ev_lines.append(f"   Organizer: {ev.organizer}")  # i18n: ignore model-facing prompt
            if ev.attendees:
                ev_lines.append(  # i18n: ignore model-facing prompt
                    f"   Attendees: {', '.join(ev.attendees[:8])}"
                )
            if ev.description:
                desc = " ".join(ev.description.splitlines())
                if len(desc) > 200:
                    desc = desc[:197] + "..."
                ev_lines.append(f"   Notes: {desc}")  # i18n: ignore model-facing prompt
        parts.append("\n".join(ev_lines))

    if inspection.todos:
        todo_lines = ["--- Todos ---"]
        for idx, todo in enumerate(inspection.todos, start=1):
            meta = []
            if todo.due:
                meta.append(f"due={todo.due}")  # i18n: ignore model-facing prompt
            if todo.status:
                meta.append(f"status={todo.status}")  # i18n: ignore model-facing prompt
            meta_str = f" [{'; '.join(meta)}]" if meta else ""
            todo_lines.append(f"{idx}. {todo.summary or '(untitled)'}{meta_str}")
        parts.append("\n".join(todo_lines))

    if not inspection.events and not inspection.todos:
        parts.append("(no VEVENT or VTODO entries found)")  # i18n: ignore model-facing prompt

    verbatim_footer = '[Use raw=true or range="1-200" for verbatim lines]'
    parts.append(verbatim_footer)
    return _rich_result(
        tool_call_id,
        "\n\n".join(parts),
        path=path,
        range_key="structured",
        suffix=suffix,
        redact=redact,
        footer='use raw=true or range="1-200" for verbatim lines',
    )


def _read_visual_image_format(
    tool_call_id: str,
    path: Path,
    *,
    kind: Literal["svg", "bmp"],
    display: str,
    suffix: str,
    redact: Callable[[str], str] | None,
) -> ToolResult:
    try:
        st = path.stat()
    except OSError as exc:
        return _rich_result(
            tool_call_id,
            f"Cannot read {kind.upper()} {display}: {exc}",
            path=path,
            range_key="visual",
            suffix=suffix,
            is_error=True,
            redact=redact,
        )
    if st.st_size > MAX_RICH_DOC_BYTES:
        return _size_limit_error(
            tool_call_id,
            path,
            size=st.st_size,
            limit=MAX_RICH_DOC_BYTES,
            suffix=suffix,
            redact=redact,
        )

    preview = render_deliverable_preview(
        path,
        pages=(1,),
        timeout_s=IMAGE_VISUAL_TIMEOUT_S,
        max_edge=IMAGE_SCREEN_MAX_EDGE,
    )
    if not preview.ok:
        return _rich_result(
            tool_call_id,
            preview.error or f"Unable to render {kind.upper()} preview for {display}.",
            path=path,
            range_key="visual",
            suffix=suffix,
            is_error=True,
            redact=redact,
        )
    finalized = _finalize_preview_images(preview.images, max_edge=IMAGE_SCREEN_MAX_EDGE)
    if not finalized:
        return _rich_result(
            tool_call_id,
            f"{kind.upper()} preview for {display} produced no valid image bytes.",
            path=path,
            range_key="visual",
            suffix=suffix,
            is_error=True,
            redact=redact,
        )
    return _rich_result(
        tool_call_id,
        f"Image {display} ({preview.summary})",
        path=path,
        range_key="visual",
        suffix=suffix,
        images=finalized,
        redact=redact,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def read_rich_document(
    tool_call_id: str,
    path: Path,
    *,
    range_spec: str | None = None,
    raw: bool = False,
    visual: bool = False,
    display_path: str | None = None,
    redact: Callable[[str], str] | None = None,
) -> ToolResult | None:
    """Read a rich document into bounded text and/or visual ``ImageContent`` blocks.

    Returns ``None`` when ``path`` is not a rich-document candidate for the given
    flags (letting ``builtin._read_path`` fall through to its standard raster or
    text ladder untouched).
    """
    kind = _detect_rich_kind(path, visual=visual, raw=raw, range_spec=range_spec)
    if kind is None:
        return None

    display = display_path or str(path)
    suffix = path.suffix.lower() or f".{kind}"

    if kind == "pdf":
        return _read_pdf(
            tool_call_id,
            path,
            range_spec=range_spec,
            visual=visual,
            display=display,
            suffix=suffix,
            redact=redact,
        )
    if kind == "xlsx":
        return _read_xlsx(
            tool_call_id,
            path,
            range_spec=range_spec,
            visual=visual,
            display=display,
            suffix=suffix,
            redact=redact,
        )
    if kind == "pptx":
        return _read_pptx(
            tool_call_id,
            path,
            range_spec=range_spec,
            visual=visual,
            display=display,
            suffix=suffix,
            redact=redact,
        )
    if kind == "docx":
        return _read_docx(
            tool_call_id,
            path,
            range_spec=range_spec,
            visual=visual,
            display=display,
            suffix=suffix,
            redact=redact,
        )
    if kind == "video":
        return _read_video(
            tool_call_id,
            path,
            range_spec=range_spec,
            display=display,
            suffix=suffix,
            redact=redact,
        )
    if kind == "ics":
        return _read_ics(
            tool_call_id,
            path,
            display=display,
            suffix=suffix,
            redact=redact,
        )
    return _read_visual_image_format(
        tool_call_id,
        path,
        kind=kind,
        display=display,
        suffix=suffix,
        redact=redact,
    )
