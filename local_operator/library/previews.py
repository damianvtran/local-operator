"""Bounded, zero-new-dependency card preview extraction for the Library.

WHY THIS MODULE EXISTS. Non-image Library cards used to render identical generic
icons because ``service._preview()`` only returned ``{state, mime_type, pages:
None}``. Extracting a small, typed preview payload (<= 600 char plain-text
snippet + <= 2 KiB structured JSON ``meta`` + real PDF/PPTX page counts +
embedded OOXML thumbnails) lets every card show genuine document content while
keeping listing latency flat.

SECURITY & RESOURCE BOUNDS.
- Sensitive paths are refused BEFORE opening any file (using the caller's
  ``files_service.make_deny`` predicate, ``supplements.denylist.is_sensitive``,
  and an explicit secret-filename guard).
- Uncached remote assets are never touched (they have no local path).
- Strict size caps prevent OOM or zip-bomb stalls in the background worker:
  text reads cap at 16 KiB, archives/PDFs at 25 MiB, individual XML members at
  2 MiB (checked both via ZIP metadata AND bounded reads), and DTD/entity
  declarations are rejected before XML parsing.
- Zero new third-party dependencies: stdlib (``csv``, ``html.parser``,
  ``xml.etree.ElementTree``, ``zipfile``) plus base ``pypdf`` imported lazily.
"""

from __future__ import annotations

import csv
import io
import json
import lzma
import os
import re
import stat
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Final
from xml.parsers import expat

from local_operator.atomic_files import is_link
from local_operator.library import classify

#: Hard byte caps for safe, bounded extraction.
MAX_TEXT_READ_BYTES: Final = 16_384
MAX_FAST_FILE_BYTES: Final = 256 * 1024
MAX_ARCHIVE_FILE_BYTES: Final = 25 * 1024 * 1024
MAX_XML_MEMBER_BYTES: Final = 2 * 1024 * 1024
MAX_THUMB_MEMBER_BYTES: Final = 4 * 1024 * 1024
MAX_PDF_FILE_BYTES: Final = 25 * 1024 * 1024

#: Output wire budgets (cross-repo contract §3.1).
MAX_SNIPPET_CHARS: Final = 600
MAX_META_BYTES: Final = 2048

#: Kinds that produce structured card previews in ``idx_previews``.
PREVIEWABLE_KINDS: Final = frozenset(
    {"markdown", "code", "text", "spreadsheet", "pdf", "pptx", "docx", "html"}
)
#: Lightweight kinds eligible for the read-only in-memory cold-miss fast path.
FAST_KINDS: Final = frozenset({"markdown", "code", "text", "html"})
FAST_SPREADSHEET_EXTS: Final = frozenset({".csv", ".tsv"})

_MAX_SHARED_STRINGS: Final = 2000
_MAX_SHEET_COLS: Final = 5
_MAX_SHEET_DATA_ROWS: Final = 5
_MAX_CELL_CHARS: Final = 32
_MAX_CODE_LINES: Final = 14
_MAX_TEXT_LINES: Final = 10
_MAX_MD_HEADINGS: Final = 3
_MAX_MD_LINES: Final = 10
_MAX_LINE_CHARS: Final = 120
_MAX_HEADING_CHARS: Final = 80

#: Exact secret filenames and suffixes that must never yield preview snippets,
#: even when a caller invokes :func:`extract_preview` without a config denylist.
_SECRET_BASENAMES: Final = frozenset(
    {
        ".env",
        ".netrc",
        ".npmrc",
        ".pypirc",
        "credentials.json",
        "auth.json",
        "master.key",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        "secrets.yml",
        "secrets.yaml",
        "secrets.json",
    }
)
_SECRET_SUFFIXES: Final = frozenset({".pem", ".key", ".p12", ".pfx", ".jks", ".kdbx"})

_CODE_LANGUAGES: Final[dict[str, str]] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".json": "json",
    ".jsonl": "json",
    ".ipynb": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".ini": "ini",
    ".cfg": "ini",
    ".sh": "shell",
    ".bash": "shell",
    ".zsh": "shell",
    ".fish": "shell",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".swift": "swift",
    ".rb": "ruby",
    ".php": "php",
    ".sql": "sql",
    ".css": "css",
    ".scss": "scss",
    ".sass": "sass",
    ".vue": "vue",
    ".svelte": "svelte",
    ".lua": "lua",
    ".ex": "elixir",
    ".exs": "elixir",
    ".erl": "erlang",
    ".hs": "haskell",
    ".clj": "clojure",
    ".scala": "scala",
    ".r": "r",
    ".pl": "perl",
    ".dockerfile": "dockerfile",
    ".makefile": "makefile",
    ".xml": "xml",
}
_BARE_LANGUAGES: Final[dict[str, str]] = {
    "dockerfile": "dockerfile",
    "makefile": "makefile",
    "justfile": "makefile",
    "rakefile": "ruby",
    "gemfile": "ruby",
    "podfile": "ruby",
    "procfile": "shell",
}

_SLIDE_RE: Final = re.compile(r"^ppt/slides/slide(\d+)\.xml$", re.IGNORECASE)
_CELL_COL_RE: Final = re.compile(r"^([A-Za-z]+)")
_MD_HEADING_RE: Final = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_MD_IMAGE_RE: Final = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_MD_LINK_RE: Final = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MD_EMPH_RE: Final = re.compile(r"[*_~`]+")
_WS_RE: Final = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class ExtractedPreview:
    """Extracted preview payload ready for ``idx_previews`` or direct projection."""

    snippet: str | None = None
    meta: dict[str, Any] | None = None
    pages: int | None = None
    thumb_bytes: bytes | None = None
    thumb_ext: str | None = None


def is_fast_previewable(kind: str, derived_name: str) -> bool:
    """Whether ``kind`` + filename is eligible for the cold read-path fast path."""
    if kind in FAST_KINDS:
        return True
    if kind == "spreadsheet":
        return classify.extension(derived_name) in FAST_SPREADSHEET_EXTS
    return False


def is_secret_filename(name: str) -> bool:
    """True for credential/secret basenames that must never be snippet-extracted."""
    normalized = unicodedata.normalize("NFKC", name or "")
    base = os.path.basename(normalized).lower()
    if not base:
        return False
    if base in _SECRET_BASENAMES:
        return True
    if base.startswith(".env.") or base.endswith(".env"):
        return True
    _, ext = os.path.splitext(base)
    return ext in _SECRET_SUFFIXES


def _is_attachment_blob(path: Path, real: str, config_dir: Path) -> bool:
    """True only for non-symlink files strictly inside ``<config_dir>/attachments/``."""
    try:
        if is_link(path):
            return False
        cfg_real = os.path.realpath(str(config_dir))
    except OSError:
        return False
    attach_real = os.path.join(cfg_real, "attachments") + os.sep
    attach_raw = os.path.join(os.path.abspath(str(config_dir)), "attachments") + os.sep
    raw_abs = os.path.abspath(str(path))
    return real.startswith(attach_real) and (
        raw_abs.startswith(attach_raw) or raw_abs.startswith(attach_real)
    )


def _inside_config_non_artifact(spelling: str, config_dir: Path) -> bool:
    """True when ``spelling`` lives under ``config_dir`` outside scratchpads/attachments."""
    try:
        cfg_real = os.path.realpath(str(config_dir))
    except OSError:
        return True
    prefix = cfg_real.rstrip(os.sep) + os.sep
    if not spelling.startswith(prefix):
        return False
    rel = spelling[len(prefix) :].split(os.sep)
    if len(rel) >= 2 and rel[0] == "attachments":
        return False
    if len(rel) >= 4 and rel[0] == "sessions" and rel[2] == "scratchpad":
        return False
    return True


def _is_denied(
    path: Path,
    *,
    derived_name: str = "",
    config_dir: Path | None,
    deny: Callable[[str], bool] | None,
) -> bool:
    from local_operator.supplements import denylist

    # Always check ``derived_name`` first: digest-backed attachments are stored
    # under ``<config>/attachments/<ab>/<sha256>.bin`` with an opaque filename,
    # so the logical name is the only signal for ``.env`` / ``credentials.json``
    # / ``docker-compose.yml`` / NFKC-obfuscated secrets.
    if derived_name:
        if is_secret_filename(derived_name):
            return True
        norm_name = unicodedata.normalize("NFKC", derived_name)
        base_name = os.path.basename(norm_name)
        # Anchor relative ``derived_name`` to the filesystem root (POSIX ``/`` or
        # Windows drive root) so ``denylist.is_sensitive`` never inherits
        # ``os.getcwd()`` when the daemon runs inside ``config_dir`` or ``secrets/``.
        anchor = os.path.abspath(os.sep)
        anchored_name = os.path.join(anchor, norm_name.lstrip("/\\"))
        anchored_base = os.path.join(anchor, base_name) if base_name else ""
        if denylist.is_sensitive(anchored_name) or (
            anchored_base and denylist.is_sensitive(anchored_base)
        ):
            return True

    raw = str(path)
    if is_secret_filename(raw):
        return True
    try:
        real = os.path.realpath(raw)
    except OSError:
        return True
    if is_secret_filename(real):
        return True

    # Non-symlink digest attachments live inside ``<config_dir>/attachments/``:
    # exempt ONLY ``RULE_CONFIG_DIR`` (matching ``service._resolve_content_for_asset``)
    # while keeping every other denylist rule and the ``derived_name`` guard active.
    if config_dir is not None and _is_attachment_blob(path, real, config_dir):
        rule = denylist.is_sensitive(real)
        return bool(rule and rule != denylist.RULE_CONFIG_DIR)

    if config_dir is not None and (
        _inside_config_non_artifact(os.path.abspath(raw), config_dir)
        or _inside_config_non_artifact(real, config_dir)
    ):
        return True
    if deny is not None:
        return bool(deny(raw))
    if config_dir is not None:
        from local_operator.session_files import service as files_service

        return bool(files_service.make_deny(config_dir)(raw))
    return bool(denylist.is_sensitive(raw) or denylist.is_sensitive(real))


def _clip(text: str, limit: int) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 1)].rstrip() + "\u2026"


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _cap_snippet(text: str | None) -> str | None:
    if not text:
        return None
    cleaned = text.strip()
    if not cleaned:
        return None
    if len(cleaned) > MAX_SNIPPET_CHARS:
        return cleaned[: MAX_SNIPPET_CHARS - 1].rstrip() + "\u2026"
    return cleaned


def _meta_byte_len(meta: dict[str, Any]) -> int:
    return len(json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _cap_meta(meta: dict[str, Any] | None) -> dict[str, Any] | None:
    """Enforce ``<= MAX_META_BYTES`` (2 KiB UTF-8 JSON) by trimming cleanly."""
    if not meta:
        return None
    out = dict(meta)
    if _meta_byte_len(out) <= MAX_META_BYTES:
        return out
    # Trim list fields (lines / rows / headings) from the tail first.
    for key in ("lines", "rows", "headings", "headers"):
        values = out.get(key)
        if isinstance(values, list):
            trimmed = list(values)
            while trimmed and _meta_byte_len({**out, key: trimmed}) > MAX_META_BYTES:
                trimmed.pop()
            out[key] = trimmed
            if _meta_byte_len(out) <= MAX_META_BYTES:
                return out
    # Trim string excerpts / titles if still over budget.
    for key in ("excerpt", "title", "sheet_name"):
        value = out.get(key)
        if isinstance(value, str) and len(value) > 40:
            budget = max(40, len(value) // 2)
            while (
                budget >= 20 and _meta_byte_len({**out, key: _clip(value, budget)}) > MAX_META_BYTES
            ):
                budget //= 2
            out[key] = _clip(value, budget)
            if _meta_byte_len(out) <= MAX_META_BYTES:
                return out
    # Final defensive drop to format-only if still oversized (e.g. giant multibyte keys).
    if _meta_byte_len(out) > MAX_META_BYTES:
        minimal: dict[str, Any] = {"format": out.get("format", "text")}
        if "pages" in out:
            minimal["pages"] = out["pages"]
        if "slide_count" in out:
            minimal["slide_count"] = out["slide_count"]
        return minimal
    return out


def _is_zstd_attachment_blob(path: Path) -> bool:
    """True when ``path`` is a ``<32hex>.bin`` blob whose sidecar says ``encoding=zstd``."""
    if path.suffix != ".bin" or len(path.stem) != 32:
        return False
    from local_operator.session.attachments import AttachmentStore

    parent = path.parent
    store_root = parent.parent if len(parent.name) == 2 and parent.name == path.stem[:2] else parent
    desc = AttachmentStore(store_root).describe_blob(path.stem)
    return desc is not None and desc.encoding == "zstd"


def _read_bounded_text(path: Path, max_bytes: int = MAX_TEXT_READ_BYTES) -> tuple[str, bool] | None:
    """Read at most ``max_bytes`` bytes as UTF-8 text. Returns ``(text, is_complete)``."""
    try:
        if _is_zstd_attachment_blob(path):
            from local_operator.session.compression import zstd_decoder

            decoder = zstd_decoder()
            if decoder is None:
                return None
            with decoder.ZstdFile(path, "rb") as stream:
                raw = stream.read(max_bytes + 1)
        else:
            with path.open("rb") as handle:
                raw = handle.read(max_bytes + 1)
    except Exception:  # noqa: BLE001 - unreadable/corrupt blob degrades to no preview
        return None
    if not raw:
        return ("", True)
    complete = len(raw) <= max_bytes
    if not complete:
        raw = raw[:max_bytes]
    # Reject obvious binary blobs mislabelled with a text suffix.
    if b"\x00" in raw[:4096]:
        return None
    return (raw.decode("utf-8", errors="replace"), complete)


def _strip_frontmatter(lines: list[str]) -> list[str]:
    if not lines or lines[0].strip() != "---":
        return lines
    for index in range(1, min(len(lines), 80)):
        marker = lines[index].strip()
        if marker in ("---", "..."):
            return lines[index + 1 :]
    return lines


def _clean_md_line(line: str) -> str:
    text = _MD_IMAGE_RE.sub(r"\1", line)
    text = _MD_LINK_RE.sub(r"\1", text)
    text = re.sub(r"^\s*(?:>\s*)+", "", text)
    text = _MD_EMPH_RE.sub("", text)
    return _norm_ws(text)


def _extract_markdown(path: Path) -> ExtractedPreview | None:
    loaded = _read_bounded_text(path)
    if loaded is None:
        return None
    text, complete = loaded
    raw_lines = text.splitlines()
    total_lines = len(raw_lines) if complete else None
    body_lines = _strip_frontmatter(raw_lines)

    headings: list[str] = []
    preview_lines: list[str] = []
    in_fence = False
    for line in body_lines:
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if not stripped or re.fullmatch(r"[-*_]{3,}", stripped):
            continue
        match = _MD_HEADING_RE.match(line)
        if match:
            heading = _clip(_clean_md_line(match.group(2)), _MAX_HEADING_CHARS)
            if heading and len(headings) < _MAX_MD_HEADINGS:
                headings.append(heading)
            continue
        cleaned = _clip(_clean_md_line(line), _MAX_LINE_CHARS)
        if cleaned and len(preview_lines) < _MAX_MD_LINES:
            preview_lines.append(cleaned)
        if len(headings) >= _MAX_MD_HEADINGS and len(preview_lines) >= _MAX_MD_LINES:
            break

    meta: dict[str, Any] = {"format": "markdown"}
    if headings:
        meta["headings"] = headings
    if preview_lines:
        meta["lines"] = preview_lines
    if total_lines is not None:
        meta["line_count"] = total_lines
        meta["word_count"] = len(text.split())

    snippet_parts = [*headings[:1], *preview_lines]
    snippet = _cap_snippet("\n".join(snippet_parts))
    if not snippet and not headings:
        return None
    return ExtractedPreview(snippet=snippet, meta=_cap_meta(meta))


def _code_language(derived_name: str, path: Path) -> str:
    name = derived_name or path.name
    ext = classify.extension(name)
    if ext in _CODE_LANGUAGES:
        return _CODE_LANGUAGES[ext]
    base = os.path.basename(name).lower()
    if base in _BARE_LANGUAGES:
        return _BARE_LANGUAGES[base]
    return ext.lstrip(".") or "text"


def _extract_code(path: Path, derived_name: str) -> ExtractedPreview | None:
    loaded = _read_bounded_text(path)
    if loaded is None:
        return None
    text, complete = loaded
    raw_lines = text.splitlines()
    lines = [line.rstrip()[:_MAX_LINE_CHARS] for line in raw_lines[:_MAX_CODE_LINES]]
    if not any(line.strip() for line in lines):
        return None
    meta: dict[str, Any] = {
        "format": "code",
        "language": _code_language(derived_name, path),
        "lines": lines,
    }
    if complete:
        meta["line_count"] = len(raw_lines)
    snippet = _cap_snippet("\n".join(lines))
    return ExtractedPreview(snippet=snippet, meta=_cap_meta(meta))


def _extract_text(path: Path) -> ExtractedPreview | None:
    loaded = _read_bounded_text(path)
    if loaded is None:
        return None
    text, complete = loaded
    raw_lines = text.splitlines()
    lines = [line.rstrip()[:_MAX_LINE_CHARS] for line in raw_lines if line.strip()][
        :_MAX_TEXT_LINES
    ]
    if not lines:
        return None
    meta: dict[str, Any] = {"format": "text", "lines": lines}
    if complete:
        meta["line_count"] = len(raw_lines)
    snippet = _cap_snippet("\n".join(lines))
    return ExtractedPreview(snippet=snippet, meta=_cap_meta(meta))


def _extract_csv(path: Path, derived_name: str, *, delimiter: str) -> ExtractedPreview | None:
    loaded = _read_bounded_text(path)
    if loaded is None:
        return None
    text, complete = loaded
    if not text.strip():
        return None
    # Drop the final possibly-truncated line when capped at MAX_TEXT_READ_BYTES.
    if not complete and "\n" in text:
        text = text.rsplit("\n", 1)[0]
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    headers: list[str] = []
    rows: list[list[str]] = []
    max_cols = 0
    total_data_rows = 0
    try:
        for row in reader:
            if not any(cell.strip() for cell in row):
                continue
            max_cols = max(max_cols, len(row))
            if not headers:
                headers = [_clip(cell, _MAX_CELL_CHARS) for cell in row[:_MAX_SHEET_COLS]]
                continue
            total_data_rows += 1
            if len(rows) < _MAX_SHEET_DATA_ROWS:
                cells = [_clip(cell, _MAX_CELL_CHARS) for cell in row[:_MAX_SHEET_COLS]]
                rows.append(cells)
    except csv.Error:
        if not headers:
            return None
    if not headers:
        return None
    sheet_name = _clip(Path(derived_name or path.name).stem or "Sheet1", 48)
    meta: dict[str, Any] = {
        "format": "spreadsheet",
        "sheet_name": sheet_name,
        "sheet_count": 1,
        "headers": headers,
        "rows": rows,
        "col_count": max_cols,
    }
    if complete:
        meta["row_count"] = total_data_rows
    snippet_lines = [" | ".join(headers)]
    snippet_lines.extend(" | ".join(r) for r in rows[:3])
    return ExtractedPreview(snippet=_cap_snippet("\n".join(snippet_lines)), meta=_cap_meta(meta))


def _read_zip_member(archive: zipfile.ZipFile, member: str, max_bytes: int) -> bytes | None:
    """Safely read one ZIP member with header + stream size enforcement."""
    try:
        info = archive.getinfo(member)
    except KeyError:
        return None
    if info.file_size > max_bytes:
        return None
    try:
        with archive.open(info, "r") as handle:
            data = handle.read(max_bytes + 1)
    except (
        OSError,
        zipfile.BadZipFile,
        zlib.error,
        EOFError,
        lzma.LZMAError,
        RuntimeError,
        ValueError,
    ):
        return None
    if len(data) > max_bytes:
        return None
    return data


class _ForbiddenXmlConstruct(Exception):
    """Raised when Expat encounters a DTD or entity declaration."""


def _forbid_xml_dtd(*_args: Any, **_kwargs: Any) -> Any:
    raise _ForbiddenXmlConstruct()


def _read_safe_xml(archive: zipfile.ZipFile, member: str) -> bytes | None:
    """Read a bounded XML member and reject any DTD/entity declaration via Expat.

    Validating with Expat handles every XML encoding (UTF-8, UTF-16LE/BE,
    ISO-8859-1, etc.) and arbitrarily long leading comments/whitespace, and
    aborts on the first ``<!DOCTYPE`` or ``<!ENTITY`` before expansion.
    """
    data = _read_zip_member(archive, member, MAX_XML_MEMBER_BYTES)
    if data is None:
        return None
    parser = expat.ParserCreate()
    parser.StartDoctypeDeclHandler = _forbid_xml_dtd
    parser.EntityDeclHandler = _forbid_xml_dtd
    parser.UnparsedEntityDeclHandler = _forbid_xml_dtd
    parser.ExternalEntityRefHandler = _forbid_xml_dtd
    try:
        parser.Parse(data, True)
    except (_ForbiddenXmlConstruct, expat.ExpatError):
        return None
    return data


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _col_index(cell_ref: str) -> int | None:
    match = _CELL_COL_RE.match(cell_ref or "")
    if not match:
        return None
    index = 0
    for ch in match.group(1).upper():
        index = index * 26 + (ord(ch) - ord("A") + 1)
    return index - 1


def _xlsx_first_sheet_info(archive: zipfile.ZipFile) -> tuple[str, int, str]:
    """Return ``(first_sheet_name, sheet_count, worksheet_zip_path)``."""
    sheet_name = "Sheet1"
    sheet_count = 1
    first_rid: str | None = None
    workbook_xml = _read_safe_xml(archive, "xl/workbook.xml")
    if workbook_xml:
        try:
            root = ET.fromstring(workbook_xml)
            sheets = [el for el in root.iter() if _local_tag(el.tag) == "sheet"]
            if sheets:
                sheet_count = len(sheets)
                sheet_name = _clip(sheets[0].attrib.get("name") or "Sheet1", 48)
                for attr_name, attr_value in sheets[0].attrib.items():
                    if _local_tag(attr_name) == "id":
                        first_rid = attr_value
                        break
        except ET.ParseError:
            pass
    target = "xl/worksheets/sheet1.xml"
    if first_rid:
        rels_xml = _read_safe_xml(archive, "xl/_rels/workbook.xml.rels")
        if rels_xml:
            try:
                root = ET.fromstring(rels_xml)
                for rel in root.iter():
                    if _local_tag(rel.tag) == "Relationship" and rel.attrib.get("Id") == first_rid:
                        raw_target = rel.attrib.get("Target", "").lstrip("/")
                        if raw_target:
                            if not raw_target.startswith("xl/"):
                                raw_target = f"xl/{raw_target}"
                            target = raw_target
                        break
            except ET.ParseError:
                pass
    return sheet_name, sheet_count, target


def _xlsx_shared_strings(archive: zipfile.ZipFile) -> list[str]:
    xml_bytes = _read_safe_xml(archive, "xl/sharedStrings.xml")
    if not xml_bytes:
        return []
    strings: list[str] = []
    try:
        for _event, elem in ET.iterparse(io.BytesIO(xml_bytes), events=("end",)):
            if _local_tag(elem.tag) == "si":
                parts = [
                    child.text or ""
                    for child in elem.iter()
                    if _local_tag(child.tag) == "t" and child.text
                ]
                strings.append("".join(parts))
                elem.clear()
                if len(strings) >= _MAX_SHARED_STRINGS:
                    break
    except ET.ParseError:
        pass
    return strings


def _extract_xlsx(path: Path) -> ExtractedPreview | None:
    try:
        with zipfile.ZipFile(path, "r") as archive:
            sheet_name, sheet_count, sheet_path = _xlsx_first_sheet_info(archive)
            shared = _xlsx_shared_strings(archive)
            sheet_xml = _read_safe_xml(archive, sheet_path)
            if not sheet_xml:
                # Fallback to first worksheet member if rels used unusual casing.
                candidates = sorted(
                    name
                    for name in archive.namelist()
                    if name.lower().startswith("xl/worksheets/sheet")
                    and name.lower().endswith(".xml")
                )
                if not candidates:
                    return None
                sheet_xml = _read_safe_xml(archive, candidates[0])
                if not sheet_xml:
                    return None
    except (OSError, zipfile.BadZipFile, RuntimeError, ValueError):
        return None

    headers: list[str] = []
    rows: list[list[str]] = []
    max_cols = 0
    try:
        for _event, elem in ET.iterparse(io.BytesIO(sheet_xml), events=("end",)):
            if _local_tag(elem.tag) != "row":
                continue
            cells_by_col: dict[int, str] = {}
            next_col = 0
            for cell in elem:
                if _local_tag(cell.tag) != "c":
                    continue
                col = _col_index(cell.attrib.get("r", ""))
                if col is None:
                    col = next_col
                next_col = col + 1
                max_cols = max(max_cols, col + 1)
                if col >= _MAX_SHEET_COLS:
                    continue
                cell_type = cell.attrib.get("t", "")
                val = ""
                if cell_type == "inlineStr":
                    val = "".join(
                        child.text or ""
                        for child in cell.iter()
                        if _local_tag(child.tag) == "t" and child.text
                    )
                else:
                    v_node = next((c for c in cell if _local_tag(c.tag) == "v"), None)
                    raw_val = (v_node.text or "") if v_node is not None else ""
                    if cell_type == "s":
                        try:
                            idx = int(raw_val)
                            val = shared[idx] if 0 <= idx < len(shared) else ""
                        except ValueError:
                            val = ""
                    elif cell_type == "b":
                        val = "TRUE" if raw_val == "1" else "FALSE"
                    else:
                        val = raw_val
                if val.strip():
                    cells_by_col[col] = _clip(_norm_ws(val), _MAX_CELL_CHARS)
            elem.clear()
            if not cells_by_col:
                continue
            width = min(_MAX_SHEET_COLS, max(cells_by_col) + 1)
            row_values = [cells_by_col.get(i, "") for i in range(width)]
            if not headers:
                headers = row_values
            else:
                rows.append(row_values)
                if len(rows) >= _MAX_SHEET_DATA_ROWS:
                    break
    except ET.ParseError:
        if not headers:
            return None

    if not headers:
        return None
    meta: dict[str, Any] = {
        "format": "spreadsheet",
        "sheet_name": sheet_name,
        "sheet_count": sheet_count,
        "headers": headers,
        "rows": rows,
        "col_count": max_cols or len(headers),
    }
    snippet_lines = [" | ".join(headers)]
    snippet_lines.extend(" | ".join(r) for r in rows[:3])
    return ExtractedPreview(snippet=_cap_snippet("\n".join(snippet_lines)), meta=_cap_meta(meta))


def _extract_ooxml_thumb(archive: zipfile.ZipFile) -> tuple[bytes | None, str | None]:
    names = {name.lower(): name for name in archive.namelist()}
    for candidate, ext in (
        ("docprops/thumbnail.jpeg", ".jpg"),
        ("docprops/thumbnail.jpg", ".jpg"),
        ("docprops/thumbnail.png", ".png"),
    ):
        real_name = names.get(candidate)
        if not real_name:
            continue
        data = _read_zip_member(archive, real_name, MAX_THUMB_MEMBER_BYTES)
        if data:
            return data, ext
    return None, None


def _extract_pptx(path: Path) -> ExtractedPreview | None:
    try:
        with zipfile.ZipFile(path, "r") as archive:
            slides: list[tuple[int, str]] = []
            for name in archive.namelist():
                match = _SLIDE_RE.match(name)
                if match:
                    slides.append((int(match.group(1)), name))
            slides.sort(key=lambda item: item[0])
            slide_count = len(slides)
            thumb_bytes, thumb_ext = _extract_ooxml_thumb(archive)
            title = ""
            body_parts: list[str] = []
            if slides:
                slide1_xml = _read_safe_xml(archive, slides[0][1])
                if slide1_xml:
                    try:
                        root = ET.fromstring(slide1_xml)
                        for shape in root.iter():
                            if _local_tag(shape.tag) != "sp":
                                continue
                            is_title = False
                            for ph in shape.iter():
                                if _local_tag(ph.tag) == "ph":
                                    ph_type = (ph.attrib.get("type") or "").lower()
                                    if ph_type in ("title", "ctrtitle"):
                                        is_title = True
                                        break
                            texts = [
                                node.text
                                for node in shape.iter()
                                if _local_tag(node.tag) == "t" and node.text
                            ]
                            chunk = _norm_ws(" ".join(texts))
                            if not chunk:
                                continue
                            if is_title and not title:
                                title = _clip(chunk, 120)
                            else:
                                body_parts.append(chunk)
                    except ET.ParseError:
                        pass
            if not title and body_parts:
                title = _clip(body_parts.pop(0), 120)
    except (OSError, zipfile.BadZipFile, RuntimeError, ValueError):
        return None

    if slide_count == 0 and not thumb_bytes:
        return None
    excerpt = _clip(" ".join(body_parts), 240) if body_parts else ""
    meta: dict[str, Any] = {"format": "pptx", "slide_count": slide_count}
    if title:
        meta["title"] = title
    if excerpt:
        meta["excerpt"] = excerpt
    snippet_parts = [part for part in (title, excerpt) if part]
    return ExtractedPreview(
        snippet=_cap_snippet("\n".join(snippet_parts)),
        meta=_cap_meta(meta),
        pages=slide_count,
        thumb_bytes=thumb_bytes,
        thumb_ext=thumb_ext,
    )


def _extract_docx(path: Path) -> ExtractedPreview | None:
    try:
        with zipfile.ZipFile(path, "r") as archive:
            doc_xml = _read_safe_xml(archive, "word/document.xml")
            thumb_bytes, thumb_ext = _extract_ooxml_thumb(archive)
    except (OSError, zipfile.BadZipFile, RuntimeError, ValueError):
        return None

    headings: list[str] = []
    body_parts: list[str] = []
    body_chars = 0
    if doc_xml:
        try:
            for _event, elem in ET.iterparse(io.BytesIO(doc_xml), events=("end",)):
                if _local_tag(elem.tag) != "p":
                    continue
                style_val = ""
                for child in elem.iter():
                    if _local_tag(child.tag) == "pStyle":
                        for attr_name, attr_val in child.attrib.items():
                            if _local_tag(attr_name) == "val":
                                style_val = attr_val
                                break
                        break
                texts = [
                    child.text
                    for child in elem.iter()
                    if _local_tag(child.tag) == "t" and child.text
                ]
                paragraph = _norm_ws("".join(texts))
                elem.clear()
                if not paragraph:
                    continue
                lower_style = style_val.lower()
                if (
                    lower_style.startswith("heading") or lower_style in ("title", "subtitle")
                ) and len(headings) < _MAX_MD_HEADINGS:
                    headings.append(_clip(paragraph, _MAX_HEADING_CHARS))
                else:
                    body_parts.append(paragraph)
                    body_chars += len(paragraph) + 1
                if body_chars >= 420 and len(headings) >= _MAX_MD_HEADINGS:
                    break
                if body_chars >= 800:
                    break
        except ET.ParseError:
            pass

    excerpt = _clip(" ".join(body_parts), 360) if body_parts else ""
    if not headings and not excerpt and not thumb_bytes:
        return None
    meta: dict[str, Any] = {"format": "docx"}
    if headings:
        meta["headings"] = headings
    if excerpt:
        meta["excerpt"] = excerpt
    snippet_parts = [*headings[:1], excerpt] if excerpt else list(headings)
    return ExtractedPreview(
        snippet=_cap_snippet("\n".join(part for part in snippet_parts if part)),
        meta=_cap_meta(meta),
        thumb_bytes=thumb_bytes,
        thumb_ext=thumb_ext,
    )


def _extract_pdf(path: Path) -> ExtractedPreview | None:
    try:
        import pypdf  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        with path.open("rb") as handle:
            reader = pypdf.PdfReader(handle, strict=False)
            if getattr(reader, "is_encrypted", False):
                # Never hang or fail on password-protected PDFs; try empty password only.
                try:
                    if not reader.decrypt(""):
                        return None
                except Exception:  # noqa: BLE001
                    return None
            pages = len(reader.pages)
            title = ""
            raw_meta = getattr(reader, "metadata", None)
            if raw_meta is not None:
                raw_title = getattr(raw_meta, "title", None)
                if isinstance(raw_title, str):
                    title = _clip(_norm_ws(raw_title), 120)
            excerpt = ""
            if pages > 0:
                try:
                    page_text = reader.pages[0].extract_text() or ""
                    excerpt = _clip(_norm_ws(page_text), 360)
                except Exception:  # noqa: BLE001
                    excerpt = ""
    except Exception:  # noqa: BLE001
        return None

    meta: dict[str, Any] = {"format": "pdf", "pages": pages}
    if title:
        meta["title"] = title
    if excerpt:
        meta["excerpt"] = excerpt
    snippet_parts = [part for part in (title, excerpt) if part]
    return ExtractedPreview(
        snippet=_cap_snippet("\n".join(snippet_parts)),
        meta=_cap_meta(meta),
        pages=pages,
    )


class _HtmlPreviewParser(HTMLParser):
    """Lightweight HTML text extractor skipping script/style/svg blocks."""

    _SKIP_TAGS: Final = frozenset({"script", "style", "noscript", "template", "svg"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self._in_h1 = False
        self._title_parts: list[str] = []
        self._h1_parts: list[str] = []
        self._body_parts: list[str] = []
        self._body_chars = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        lower = tag.lower()
        if lower in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if lower == "title":
            self._in_title = True
        elif lower == "h1" and not self._h1_parts:
            self._in_h1 = True

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if lower == "title":
            self._in_title = False
        elif lower == "h1":
            self._in_h1 = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth or not data:
            return
        if self._in_title:
            self._title_parts.append(data)
            return
        if self._in_h1:
            self._h1_parts.append(data)
        if self._body_chars < 600:
            chunk = _norm_ws(data)
            if chunk:
                self._body_parts.append(chunk)
                self._body_chars += len(chunk) + 1

    @property
    def title(self) -> str:
        raw = "".join(self._title_parts) or "".join(self._h1_parts)
        return _clip(_norm_ws(raw), 120)

    @property
    def excerpt(self) -> str:
        return _clip(" ".join(self._body_parts), 320)


def _extract_html(path: Path) -> ExtractedPreview | None:
    loaded = _read_bounded_text(path)
    if loaded is None:
        return None
    text, _complete = loaded
    parser = _HtmlPreviewParser()
    try:
        parser.feed(text)
        parser.close()
    except Exception:  # noqa: BLE001
        return None
    title = parser.title
    excerpt = parser.excerpt
    if not title and not excerpt:
        return None
    meta: dict[str, Any] = {"format": "html"}
    if title:
        meta["title"] = title
    if excerpt:
        meta["excerpt"] = excerpt
    snippet_parts = [part for part in (title, excerpt) if part]
    return ExtractedPreview(snippet=_cap_snippet("\n".join(snippet_parts)), meta=_cap_meta(meta))


def extract_preview(
    path: Path,
    kind: str,
    derived_name: str = "",
    *,
    config_dir: Path | None = None,
    deny: Callable[[str], bool] | None = None,
    allow_heavy: bool = True,
) -> ExtractedPreview | None:
    """Extract a bounded card preview for one local file, or ``None``.

    Never raises: malformed archives, unreadable files, denied secret paths,
    and oversize files all return ``None``. When ``allow_heavy=False`` (the
    read-only list fast-path), only small text/markdown/code/csv/tsv/html files
    under :data:`MAX_FAST_FILE_BYTES` are read.
    """
    if kind not in PREVIEWABLE_KINDS:
        return None
    if _is_denied(path, derived_name=derived_name, config_dir=config_dir, deny=deny):
        return None
    try:
        info = os.stat(path)
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    size = int(info.st_size)
    ext = classify.extension(derived_name or path.name)

    if not allow_heavy:
        if not is_fast_previewable(kind, derived_name or path.name):
            return None
        if size > MAX_FAST_FILE_BYTES:
            return None

    if kind == "markdown":
        return _extract_markdown(path)
    if kind == "code":
        return _extract_code(path, derived_name)
    if kind == "text":
        return _extract_text(path)
    if kind == "html":
        return _extract_html(path)
    if kind == "spreadsheet":
        if ext == ".csv":
            return _extract_csv(path, derived_name, delimiter=",")
        if ext == ".tsv":
            return _extract_csv(path, derived_name, delimiter="\t")
        if ext == ".xlsx" and allow_heavy and size <= MAX_ARCHIVE_FILE_BYTES:
            return _extract_xlsx(path)
        return None
    if not allow_heavy:
        return None
    if kind == "pdf":
        if size > MAX_PDF_FILE_BYTES:
            return None
        return _extract_pdf(path)
    if kind == "pptx":
        if ext != ".pptx" or size > MAX_ARCHIVE_FILE_BYTES:
            return None
        return _extract_pptx(path)
    if kind == "docx":
        if ext != ".docx" or size > MAX_ARCHIVE_FILE_BYTES:
            return None
        return _extract_docx(path)
    return None


__all__ = [
    "ExtractedPreview",
    "FAST_KINDS",
    "FAST_SPREADSHEET_EXTS",
    "MAX_ARCHIVE_FILE_BYTES",
    "MAX_FAST_FILE_BYTES",
    "MAX_META_BYTES",
    "MAX_PDF_FILE_BYTES",
    "MAX_SNIPPET_CHARS",
    "MAX_TEXT_READ_BYTES",
    "MAX_THUMB_MEMBER_BYTES",
    "MAX_XML_MEMBER_BYTES",
    "PREVIEWABLE_KINDS",
    "extract_preview",
    "is_fast_previewable",
    "is_secret_filename",
]
