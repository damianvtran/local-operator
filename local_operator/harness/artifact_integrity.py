"""Zero-dependency deterministic artifact integrity validators and OOXML/ICS extractors.

WHY THIS MODULE EXISTS
----------------------
Rich deliverables (``.xlsx``, ``.pptx``, ``.docx``, ``.pdf``, ``.ics``, and structured
text/code artifacts) frequently fail in silent structural ways that a plain file-exists
check misses:

* ``openpyxl`` / script-generated spreadsheets leave ``<f>`` formula cells without
  cached ``<v>`` values, or with Excel errors (``#REF!``, ``#NAME?``, ``#DIV/0!``),
  ``_xlfn.`` compatibility failures, or empty chart series caches.
* Generated slide decks leave placeholder boilerplate (``"Click to add title"``),
  broken internal media links, off-canvas clipping, or colliding text boxes.
* Corrupt ZIP/XML/PDF/ICS/code files fail silently until opened by a recipient.

Keeping this module pure stdlib (plus the existing lazy ``pypdf`` bridge in
:mod:`local_operator.harness.pdf_pages`) means BOTH native rich-document ``read``
(:mod:`local_operator.tools.rich_documents`) and completion-time integrity gates run
in milliseconds with zero extra third-party package dependencies (no ``openpyxl``,
``python-pptx``, or ``python-docx``).

SECURITY BOUNDS
---------------
All OOXML archive reads enforce ZIP-bomb and XXE defenses before XML parsing:

* Maximum 2,000 ZIP entries per archive.
* Maximum 16 MiB uncompressed bytes per XML member, checked from headers AND while
  streaming (defending against spoofed central-directory sizes).
* Maximum 48 MiB total uncompressed XML read per archive.
* Reject compression ratios ``> 100x`` for entries exceeding 1 MiB uncompressed.
* Reject ``<!ENTITY`` declarations (case-insensitive, including BOM-less UTF-16
  and UTF-32 payloads) before passing bytes to :func:`xml.etree.ElementTree.fromstring`.
"""

from __future__ import annotations

import ast
import csv
import difflib
import hashlib
import io
import json
import math
import os
import posixpath
import re
import shlex
import shutil
import sqlite3
import subprocess
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from local_operator import redaction_shapes
from local_operator.atomic_files import is_link
from local_operator.harness.pdf_pages import pdf_page_count

# ---------------------------------------------------------------------------
# Security & budget constants
# ---------------------------------------------------------------------------

#: Hard cap on total entries in an OOXML ZIP archive (ZIP-bomb guard).
OOXML_MAX_ENTRIES = 2_000
#: Hard cap on uncompressed bytes read from any single XML member (16 MiB).
OOXML_MAX_MEMBER_BYTES = 16 * 1024 * 1024
#: Hard cap on total uncompressed XML bytes read across one archive (48 MiB).
OOXML_MAX_TOTAL_XML_BYTES = 48 * 1024 * 1024
#: Maximum allowed uncompressed/compressed ratio for entries larger than 1 MiB.
OOXML_MAX_COMPRESSION_RATIO = 100.0
#: Minimum uncompressed byte size before applying the compression-ratio guard.
OOXML_RATIO_CHECK_MIN_BYTES = 1 * 1024 * 1024
#: Streaming chunk size for bounded ZIP member extraction.
_ZIP_READ_CHUNK_BYTES = 64 * 1024

#: Default upper bound on file size inspected by :func:`check_artifact_integrity`.
DEFAULT_MAX_FILE_BYTES = 50 * 1024 * 1024
#: Default upper bound on text size inspected by :func:`check_text_syntax` (<2 ms target).
DEFAULT_MAX_TEXT_BYTES = 1024 * 1024
#: Default upper bound on file size scanned by credential-leak checks (256 KiB).
DEFAULT_MAX_CREDENTIAL_FILE_BYTES = 256 * 1024

#: File extensions supported by :func:`capture_structural_fingerprint`.
STRUCTURAL_FINGERPRINT_EXTENSIONS: frozenset[str] = frozenset(
    {".pptx", ".xlsx", ".xlsm", ".docx", ".tex", ".md"}
)

#: Canonical LaTeX structural environments tracked by :class:`StructuralFingerprint`.
_TEX_TRACKED_ENVS: tuple[str, ...] = (
    "itemize",
    "enumerate",
    "tabular",
    "table",
    "figure",
    "equation",
)
#: Structural LaTeX environments whose complete disappearance triggers ``TEX_STRUCTURE_DROPPED``.
_TEX_REQUIRED_STRUCTURE_ENVS: frozenset[str] = frozenset(
    {"itemize", "enumerate", "tabular", "table", "figure"}
)
#: Common starred/package variants normalized to their canonical structural family so
#: legitimate upgrades (e.g. ``tabular`` -> ``tabularx``) never false-trigger.
_TEX_ENV_ALIASES: dict[str, str] = {
    "itemize": "itemize",
    "itemize*": "itemize",
    "enumerate": "enumerate",
    "enumerate*": "enumerate",
    "tabular": "tabular",
    "tabular*": "tabular",
    "tabularx": "tabular",
    "tabulary": "tabular",
    "longtable": "tabular",
    "table": "table",
    "table*": "table",
    "figure": "figure",
    "figure*": "figure",
    "equation": "equation",
    "equation*": "equation",
}
_TEX_TABLE_ENV_NAMES: frozenset[str] = frozenset(
    {"tabular", "tabular*", "tabularx", "tabulary", "longtable"}
)
_TEX_LIST_ENV_NAMES: frozenset[str] = frozenset({"itemize", "itemize*", "enumerate", "enumerate*"})
_TEX_ALL_LIST_ENV_NAMES: frozenset[str] = frozenset(
    {"itemize", "itemize*", "enumerate", "enumerate*", "description", "description*"}
)

#: Standalone template-placeholder markers matched strictly on table cells, ``\item``
#: bodies, or standalone slide/doc placeholder runs (never on prose em-dashes ``---``).
_STANDALONE_PLACEHOLDER_RE = re.compile(
    r"^(?:---|TBD|TODO|FIXME|XXX|XX+(?:\.X+)?%)$",
    re.IGNORECASE,
)
#: Unmistakable inline bracketed or percentage template placeholders.
_INLINE_PLACEHOLDER_RE = re.compile(
    r"\[(?:TBD|TODO|FIXME|XXX|INSERT[^\]]{0,60})\]|\bXX+(?:\.X+)?%",
    re.IGNORECASE,
)
#: Explicit label-then-placeholder suffix inside a table cell or ``\item``
#: (e.g. ``Entropy: ---`` or ``Metric: TBD``), excluding mid-sentence dashes.
_TRAILING_COLON_PLACEHOLDER_RE = re.compile(
    r":\s*(?:---|TBD|TODO|FIXME|XXX)\s*$",
    re.IGNORECASE,
)
_TEX_MULTICOLUMN_RE = re.compile(r"^\\multicolumn\s*\{[^{}]*\}\s*\{[^{}]*\}\s*\{(.*)\}$", re.DOTALL)
_TEX_SIMPLE_WRAPPER_RE = re.compile(
    r"^\\(?:textbf|textit|emph|text|mathrm|mathbf|mathit|underline|centerline|texttt)\s*\{(.*)\}$",
    re.DOTALL,
)
_TEX_TABLE_RULE_RE = re.compile(
    r"\\(?:hline|toprule|midrule|bottomrule|hlinefill|addlinespace(?:\[[^\]]*\])?|"
    r"cline\{[^{}]*\}|cmidrule(?:\([^)]*\))?\{[^{}]*\}|multicolumn\b(?![^{]*\{))"
)

#: High-precision subset of :data:`redaction_shapes.CREDENTIAL_SHAPES` evaluated directly
#: so broad rules (``cookie-header``, generic ``credential-assignment``) never cause
#: source-code false positives or swallow issuer-specific token labels.
_HIGH_PRECISION_CREDENTIAL_LABELS: frozenset[str] = frozenset(
    {
        "pem-private-key",
        "gcp-service-account-key",
        "gcp-service-account-value",
        "gcp-service-account-value-open",
        "aws-access-key-id",
        "github-token",
        "github-pat",
        "google-api-key",
        "google-oauth-token",
        "slack-token",
        "slack-webhook-url",
        "stripe-key",
        "sendgrid-key",
        "vendor-prefixed-token",
        "minerva-api-key",
        "npmrc-auth-token",
        "dsn-password",
        "dsn-password-plain",
    }
)
_HIGH_PRECISION_CREDENTIAL_SHAPES: tuple[redaction_shapes.Shape, ...] = tuple(
    shape
    for shape in redaction_shapes.CREDENTIAL_SHAPES
    if shape.label in _HIGH_PRECISION_CREDENTIAL_LABELS
)

#: High-confidence quoted key-assignment pattern (catches e.g. ``WANDB_API_KEY = "..."``,
#: ``os.environ["WANDB_API_KEY"] = "..."``, JSON/Python dict ``{"wandb_api_key": "..."}``,
#: and ``AWS_SECRET_ACCESS_KEY = "..."`` where the token has no issuer prefix).
_CREDENTIAL_KEY_ASSIGN_QUOTED_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?P<key>(?:WANDB|OPENAI|ANTHROPIC|HF|HUGGING_FACE|GITHUB|GITLAB|"
    r"AWS_SECRET|STRIPE|SLACK|API)_?(?:API_|ACCESS_)?(?:KEY|TOKEN|SECRET))"
    r"""(?:["']\s*\]?)?\s*[:=]\s*(?P<q>["'])(?P<val>[A-Za-z0-9_\-./+=]{16,})(?P=q)""",
    re.IGNORECASE,
)
#: High-confidence unquoted key-assignment pattern for ``.env`` / shell / YAML lines
#: (requires ``>= 20`` token chars containing at least one digit so plain words/identifiers
#: never match).
_CREDENTIAL_KEY_ASSIGN_UNQUOTED_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?P<key>(?:WANDB|OPENAI|ANTHROPIC|HF|HUGGING_FACE|GITHUB|GITLAB|"
    r"AWS_SECRET|STRIPE|SLACK|API)_?(?:API_|ACCESS_)?(?:KEY|TOKEN|SECRET))"
    r"\s*[:=]\s*(?P<val>(?=[A-Za-z0-9_\-./+=]*\d)[A-Za-z0-9_\-./+=]{20,})(?=\s*(?:#|$))",
    re.IGNORECASE,
)

#: Substrings inside a candidate secret value that identify a non-secret placeholder.
_PLACEHOLDER_SECRET_SUBSTRINGS: tuple[str, ...] = (
    "example",
    "dummy",
    "placeholder",
    "your_",
    "your-",
    "changeme",
    "change_me",
    "change-me",
    "redacted",
    "xxxx",
    "test_",
    "fake",
    "os.environ",
    "os.getenv",
)
#: Exact generic words ignored as placeholder DSN passwords
#: (e.g. ``postgres://user:password@host``).
_GENERIC_PLACEHOLDER_VALUES: frozenset[str] = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "pass",
        "admin",
        "root",
        "postgres",
        "test",
        "dev",
        "local",
        "localhost",
        "none",
        "null",
        "true",
        "false",
    }
)
_TEMPLATE_VALUE_RE = re.compile(r"<[^<>\s]{1,64}>|\$\{[^}\s]{1,64}\}|\{\{[^}\s]{1,64}\}\}")
#: Identifier-style environment variable name (requires ``_`` so uppercase hex tokens
#: like ``ABCDEF0123...`` are never mistaken for env-var lookup identifiers).
_ENV_VAR_IDENT_RE = re.compile(r"^[A-Z][A-Z0-9_]*_[A-Z0-9_]+$")
#: Filesystem path and URL prefixes rejected by :func:`_is_placeholder_secret_value`
#: (except ``slack-webhook-url``) so permitting ``/+=`` in base64/AWS secrets never
#: false-positives on paths or URLs.
_NON_SECRET_PATH_OR_URL_PREFIXES: tuple[str, ...] = (
    "/",
    "./",
    "../",
    "http://",
    "https://",
)
_TEST_FIXTURE_DIR_NAMES: frozenset[str] = frozenset({"tests", "fixtures"})
_NON_TEXT_CREDENTIAL_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".bmp",
        ".ico",
        ".pdf",
        ".pptx",
        ".xlsx",
        ".xlsm",
        ".docx",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".mp4",
        ".mov",
        ".mkv",
        ".webm",
        ".wav",
        ".mp3",
        ".pyc",
        ".so",
        ".dylib",
        ".dll",
        ".exe",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".sqlite",
        ".db",
        ".pkl",
        ".pt",
        ".pth",
        ".ckpt",
        ".bin",
        ".npy",
        ".npz",
        ".parquet",
        ".feather",
        ".onnx",
        ".safetensors",
    }
)
_GIT_CREDENTIAL_REMEDIATION_HINT = (  # i18n: ignore model-facing prompt
    "Externalize credentials to environment variables or a gitignored .env file, "
    "remove secrets from tracked files, rewrite git history if already committed/pushed, "
    "and verify with `git log -p`."
)

#: Maximum sample locations listed per grouped integrity finding.
MAX_FINDING_SAMPLES = 5

#: Standard Excel formula error tokens. Never flagged on literal string cells
#: lacking ``<f>`` and ``t="e"``.
EXCEL_ERROR_VALUES: frozenset[str] = frozenset(
    {"#REF!", "#NAME?", "#VALUE!", "#DIV/0!", "#N/A", "#NUM!", "#NULL!"}
)

#: Leftover slide boilerplate phrases flagged case-insensitively on ``.pptx``.
_PPTX_BOILERPLATE_PHRASES: tuple[str, ...] = (
    "click to add title",
    "click to add subtitle",
    "click to add text",
    "lorem ipsum",
)

#: Text extensions validated by :func:`check_text_syntax`.
XML_SYNTAX_EXTENSIONS: frozenset[str] = frozenset({".xml", ".svg", ".mlt", ".kdenlive"})
TEXT_SYNTAX_EXTENSIONS: frozenset[str] = (
    frozenset({".py", ".json", ".ics", ".tex"}) | XML_SYNTAX_EXTENSIONS
)

#: CommonMark code-fence matcher for markdown checklist scanning.
_MD_FENCE_RE = re.compile(r"^\s*(?P<fence>(?P<char>`|~)(?P=char){2,})(?P<info>.*)$")
#: Explicit pass/fail audit checklist markers (`- [p]` / `- [f]`, case-insensitive).
#: Trailing whitespace/EOL prevents false positives on bulleted links like `- [P](url)`.
_MD_AUDIT_MARKER_RE = re.compile(r"^\s*[-*+]\s+\[[pPfF]\](?:\s|$)")
#: Unchecked markdown task list item (`- [ ]`).
_MD_UNCHECKED_ITEM_RE = re.compile(r"^\s*[-*+]\s+\[\s\](?:\s+(.*)|$)")

#: OOXML cell reference (`A1`, `AA42`).
_CELL_REF_RE = re.compile(r"^([A-Za-z]+)(\d+)$")
#: Natural numeric sort helper for slide/header/footer fallback names.
_DIGITS_RE = re.compile(r"(\d+)")
#: Chart member path matchers (`xl/charts/chart*.xml` and `ppt/charts/chart*.xml`).
_XLSX_CHART_RE = re.compile(r"^xl/charts/chart[^/]*\.xml$", re.IGNORECASE)
_PPTX_CHART_RE = re.compile(r"^ppt/charts/chart[^/]*\.xml$", re.IGNORECASE)
#: RFC 5545 DATE / DATETIME value matcher.
_ICS_DT_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})(?:T(\d{2})(\d{2})(\d{2})(Z)?)?$")
#: LaTeX verbatim-like environments whose interior is not parsed for braces/envs.
_TEX_VERBATIM_ENVS: frozenset[str] = frozenset(
    {"verbatim", "verbatim*", "lstlisting", "minted", "comment"}
)


class OoxmlSafetyError(ValueError):
    """Raised when an OOXML archive violates ZIP-bomb or XXE safety limits."""


@dataclass(frozen=True)
class IntegrityFinding:
    """Single deterministic integrity or syntax finding for an artifact."""

    code: str
    severity: Literal["error", "warning"]
    path: str
    location: str = ""
    message: str = ""
    remediation_hint: str = ""
    blocking: bool = True
    affected_count: int = 0


@dataclass
class XmlReadBudget:
    """Mutable per-archive budget tracking total uncompressed XML bytes read."""

    max_total_bytes: int = OOXML_MAX_TOTAL_XML_BYTES
    total_bytes: int = 0


# ---------------------------------------------------------------------------
# Structured extraction dataclasses (shared with tools/rich_documents.py)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class XlsxCell:
    """One extracted spreadsheet cell (value, optional formula, error/cache flags)."""

    ref: str
    row: int
    col: int
    value: str
    formula: str | None = None
    uncached: bool = False
    is_error: bool = False


@dataclass(frozen=True)
class XlsxSheet:
    """Extracted metadata and bounded preview rows for one worksheet."""

    name: str
    member: str
    row_count: int
    col_count: int
    formula_count: int
    uncached_count: int
    error_count: int
    preview_rows: list[tuple[int, dict[int, XlsxCell]]] = field(default_factory=list)


@dataclass
class XlsxInspection:
    """Full structural and integrity inspection of an ``.xlsx``/``.xlsm`` workbook."""

    path: str
    sheets: list[XlsxSheet] = field(default_factory=list)
    chart_count: int = 0
    findings: list[IntegrityFinding] = field(default_factory=list)


@dataclass(frozen=True)
class PptxSlide:
    """Extracted content for one presentation slide in true presentation order."""

    index: int
    member: str
    title: str
    paragraphs: list[str] = field(default_factory=list)
    tables: list[list[list[str]]] = field(default_factory=list)
    notes: str = ""
    media_count: int = 0


@dataclass
class PptxInspection:
    """Full structural and integrity inspection of a ``.pptx`` presentation."""

    path: str
    slides: list[PptxSlide] = field(default_factory=list)
    slide_width_emu: int | None = None
    slide_height_emu: int | None = None
    findings: list[IntegrityFinding] = field(default_factory=list)


@dataclass(frozen=True)
class DocxBlock:
    """One ordered block in a ``.docx`` body (heading, paragraph, or markdown table)."""

    kind: Literal["heading", "paragraph", "table"]
    text: str
    level: int = 0
    rows: list[list[str]] = field(default_factory=list)


@dataclass(frozen=True)
class DocxComment:
    """One comment extracted from ``word/comments.xml``."""

    comment_id: str
    author: str
    date: str
    text: str


@dataclass
class DocxInspection:
    """Full structural and integrity inspection of a ``.docx`` document."""

    path: str
    blocks: list[DocxBlock] = field(default_factory=list)
    headers: list[str] = field(default_factory=list)
    footers: list[str] = field(default_factory=list)
    comments: list[DocxComment] = field(default_factory=list)
    media_count: int = 0
    findings: list[IntegrityFinding] = field(default_factory=list)


@dataclass(frozen=True)
class IcsComponent:
    """One structured ``VEVENT`` or ``VTODO`` extracted from an ``.ics`` file."""

    kind: Literal["VEVENT", "VTODO"]
    summary: str = ""
    uid: str = ""
    dtstart: str = ""
    dtend: str = ""
    due: str = ""
    duration: str = ""
    location: str = ""
    status: str = ""
    rrule: str = ""
    organizer: str = ""
    attendees: tuple[str, ...] = ()
    description: str = ""
    line_number: int = 1


@dataclass
class IcsInspection:
    """Full structural and validity inspection of an RFC 5545 ``.ics`` payload."""

    path: str
    calendar_name: str = ""
    prodid: str = ""
    events: list[IcsComponent] = field(default_factory=list)
    todos: list[IcsComponent] = field(default_factory=list)
    findings: list[IntegrityFinding] = field(default_factory=list)


@dataclass(frozen=True)
class StructuralFingerprint:
    """Compact pre-mutation structural snapshot for preservation diff validation.

    Captured lazily before edits (or during turn-start workspace baseline scans)
    so completion-time Step 2.25 can detect destructive template wipes, dropped
    LaTeX structural environments, dropped spreadsheet charts, and partially
    filled templates with leftover placeholders at zero false-positive risk.
    """

    kind: str
    slide_count: int = 0
    slide_metrics: tuple[tuple[int, int, int, int], ...] = ()
    slide_shape_ids: tuple[tuple[str, ...], ...] = ()
    sheet_names: tuple[str, ...] = ()
    total_charts: int = 0
    chart_types: tuple[str, ...] = ()
    missing_cached_formula_count: int = 0
    env_counts: tuple[tuple[str, int], ...] = ()
    table_count: int = 0
    heading_count: int = 0
    image_count: int = 0
    placeholder_count: int = 0
    is_libreoffice_saved: bool = False
    hidden_slide_count: int = 0
    transition_count: int = 0
    chart_numeric_points: int = 0
    chart_nonzero_points: int = 0
    chart_uncached_numref_count: int = 0
    total_formula_count: int = 0
    sheet_formula_counts: tuple[tuple[str, int], ...] = ()
    tex_list_env_count: int = 0
    tex_tabular_col_specs: tuple[int, ...] = ()
    tex_section_count: int = 0
    md_heading_count: int = 0
    md_list_block_count: int = 0
    md_table_count: int = 0


# ---------------------------------------------------------------------------
# Public helper functions
# ---------------------------------------------------------------------------


def format_libreoffice_recalc_hint(path: str | Path) -> str:
    """Return a lock-safe isolated-profile LibreOffice recalculation one-liner.

    Using an isolated ``-env:UserInstallation`` avoids colliding with a desktop
    LibreOffice session or leaving lock files in the workspace. Preserves VBA
    macros for ``.xlsm`` workbooks and matches LibreOffice's lowercase output
    extension on case-sensitive filesystems (e.g. ``.XLSX`` -> ``.xlsx``).
    """
    p = Path(path)
    is_xlsm = p.suffix.lower() == ".xlsm"
    out_ext = "xlsm" if is_xlsm else "xlsx"
    convert_spec = shlex.quote("xlsm:Calc MS Excel 2007 VBA XML") if is_xlsm else "xlsx"
    quoted_out = shlex.quote(f"{p.stem}.{out_ext}")
    quoted_path = shlex.quote(str(path))
    return (
        "tmpdir=$(mktemp -d) && "
        'soffice --headless -env:UserInstallation=file://"$tmpdir/prof" '
        f'--convert-to {convert_spec} --outdir "$tmpdir" {quoted_path} && '
        f'mv -- "$tmpdir"/{quoted_out} {quoted_path} && '
        'rm -rf "$tmpdir"'
    )


def xlsx_has_charts(path: Path, *, max_file_bytes: int = DEFAULT_MAX_FILE_BYTES) -> bool:
    """ZIP-safe check whether an ``.xlsx``/``.xlsm`` contains any ``xl/charts/chart*.xml``."""
    try:
        st = path.stat()
        if st.st_size <= 0 or st.st_size > max_file_bytes:
            return False
        with zipfile.ZipFile(path, "r") as zf:
            infos = zf.infolist()
            if len(infos) > OOXML_MAX_ENTRIES:
                return False
            return any(
                _XLSX_CHART_RE.match(posixpath.normpath(info.filename.lstrip("/")))
                for info in infos
            )
    except (OSError, zipfile.BadZipFile):
        return False


# ---------------------------------------------------------------------------
# Shared ZIP-bomb & XXE-safe OOXML helpers
# ---------------------------------------------------------------------------


def _local_name(tag: str) -> str:
    """Strip Clark-notation XML namespace prefix (``{uri}local`` -> ``local``)."""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


#: Standard & Strict OOXML relationship namespaces for ``r:id`` attribute lookup.
_REL_ATTR_KEYS: tuple[str, ...] = (
    "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id",
    "{http://purl.oclc.org/ooxml/officeDocument/relationships}id",
)


def _attr_by_local(elem: ET.Element, local: str) -> str | None:
    """Look up an XML attribute by local name."""
    direct = elem.attrib.get(local)
    if direct is not None:
        return direct
    for key, val in elem.attrib.items():
        if _local_name(key) == local:
            return val
    return None


def _rel_id_attr(elem: ET.Element) -> str:
    """Look up an OOXML relationship ``r:id`` attribute (never bare numeric ``id``)."""
    # Elements such as ``<p:sldId id="256" r:id="rId2"/>`` carry BOTH an
    # unqualified numeric ``id`` and a namespaced ``r:id``. Preferring the
    # relationships namespace prevents matching the numeric ``id`` by mistake.
    for key in _REL_ATTR_KEYS:
        val = elem.attrib.get(key)
        if val is not None:
            return val
    for key, val in elem.attrib.items():
        if key.startswith("{") and _local_name(key) == "id":
            return val
    return ""


def _natural_sort_key(text: str) -> list[int | str]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in _DIGITS_RE.split(text)]


def _check_entity_bytes(raw: bytes) -> bool:
    """Return True if ``raw`` contains a forbidden ``<!ENTITY`` declaration."""
    if b"<!entity" in raw.lower():
        return True
    # Guard NUL-interleaved encodings: Expat auto-detects BOM-less UTF-16LE/BE
    # per XML 1.0 Appendix F.1 (plus BOM-prefixed UTF-16 and UTF-32). Checking
    # ``b"\\x00" in raw`` keeps zero overhead on normal UTF-8 XML.
    if b"\x00" in raw:
        encodings: tuple[str, ...] = (
            ("utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be")
            if b"\x00\x00" in raw
            else ("utf-16-le", "utf-16-be")
        )
        for enc in encodings:
            try:
                decoded = raw.decode(enc, errors="ignore")
            except UnicodeError:
                continue
            if "<!entity" in decoded.lower():
                return True
    return False


def safe_parse_xml_bytes(raw: bytes, *, context: str = "") -> ET.Element:
    """Parse XML bytes after rejecting ``<!ENTITY`` (XXE / billion-laughs guard)."""
    if _check_entity_bytes(raw):
        label = f" in {context}" if context else ""
        raise OoxmlSafetyError(  # i18n: ignore model-facing prompt
            f"Forbidden <!ENTITY declaration detected{label}."
        )
    return ET.fromstring(raw)


def _validate_zip_archive(zf: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    """Verify entry count ceiling and return normalized-name -> ZipInfo map."""
    infos = zf.infolist()
    if len(infos) > OOXML_MAX_ENTRIES:
        raise OoxmlSafetyError(  # i18n: ignore model-facing prompt
            f"OOXML archive exceeds maximum entry count ({len(infos)} > {OOXML_MAX_ENTRIES})."
        )
    member_map: dict[str, zipfile.ZipInfo] = {}
    for info in infos:
        norm = posixpath.normpath(info.filename.lstrip("/"))
        member_map[norm] = info
    return member_map


def _lookup_member(member_map: dict[str, zipfile.ZipInfo], target: str) -> zipfile.ZipInfo | None:
    """Resolve an archive member with exact, percent-unquoted, and case-folded lookup."""
    norm = posixpath.normpath(target.lstrip("/"))
    if norm in member_map:
        return member_map[norm]
    unquoted = posixpath.normpath(urllib.parse.unquote(norm).lstrip("/"))
    if unquoted in member_map:
        return member_map[unquoted]
    lower_targets = {norm.lower(), unquoted.lower()}
    for name, info in member_map.items():
        if name.lower() in lower_targets:
            return info
    return None


def safe_read_zip_member(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    budget: XmlReadBudget,
    max_member_bytes: int = OOXML_MAX_MEMBER_BYTES,
) -> bytes:
    """Read one ZIP member with header + streaming ZIP-bomb and total-budget guards."""
    if info.file_size > max_member_bytes:
        raise OoxmlSafetyError(  # i18n: ignore model-facing prompt
            f"ZIP member '{info.filename}' exceeds {max_member_bytes} bytes "
            f"({info.file_size} bytes declared)."
        )
    if info.file_size > OOXML_RATIO_CHECK_MIN_BYTES:
        compressed = max(1, info.compress_size)
        ratio = info.file_size / compressed
        if ratio > OOXML_MAX_COMPRESSION_RATIO:
            raise OoxmlSafetyError(  # i18n: ignore model-facing prompt
                f"ZIP member '{info.filename}' exceeds max compression ratio "
                f"({ratio:.1f}x > {OOXML_MAX_COMPRESSION_RATIO:.0f}x)."
            )

    chunks: list[bytes] = []
    read_bytes = 0
    with zf.open(info, "r") as stream:
        while True:
            chunk = stream.read(_ZIP_READ_CHUNK_BYTES)
            if not chunk:
                break
            read_bytes += len(chunk)
            if read_bytes > max_member_bytes:
                raise OoxmlSafetyError(  # i18n: ignore model-facing prompt
                    f"ZIP member '{info.filename}' exceeded {max_member_bytes} bytes while reading."
                )
            if budget.total_bytes + read_bytes > budget.max_total_bytes:
                raise OoxmlSafetyError(  # i18n: ignore model-facing prompt
                    f"Total uncompressed XML exceeded {budget.max_total_bytes} bytes."
                )
            if read_bytes > OOXML_RATIO_CHECK_MIN_BYTES:
                compressed = max(1, info.compress_size)
                ratio = read_bytes / compressed
                if ratio > OOXML_MAX_COMPRESSION_RATIO:
                    raise OoxmlSafetyError(  # i18n: ignore model-facing prompt
                        f"ZIP member '{info.filename}' exceeded max compression ratio while "
                        f"streaming ({ratio:.1f}x > {OOXML_MAX_COMPRESSION_RATIO:.0f}x)."
                    )
            chunks.append(chunk)
    budget.total_bytes += read_bytes
    return b"".join(chunks)


def resolve_ooxml_target(source_member: str, target: str) -> str:
    """Resolve an OOXML ``.rels`` target relative to ``source_member``.

    Examples:
        ``resolve_ooxml_target("ppt/slides/slide1.xml", "../media/image1.png")``
        -> ``"ppt/media/image1.png"``
        ``resolve_ooxml_target("xl/workbook.xml", "/xl/worksheets/sheet1.xml")``
        -> ``"xl/worksheets/sheet1.xml"``
    """
    cleaned = target.split("#", 1)[0].strip()
    if cleaned.startswith("/"):
        return posixpath.normpath(cleaned.lstrip("/"))
    base_dir = posixpath.dirname(source_member.lstrip("/"))
    return posixpath.normpath(posixpath.join(base_dir, cleaned))


def _rels_path_for(member: str) -> str:
    """Compute the OPC ``_rels/<name>.rels`` path for an OOXML part."""
    norm = member.lstrip("/")
    parent = posixpath.dirname(norm)
    base = posixpath.basename(norm)
    return f"{parent}/_rels/{base}.rels" if parent else f"_rels/{base}.rels"


@dataclass(frozen=True)
class _OoxmlRel:
    rel_id: str
    rel_type: str
    target: str
    resolved_target: str
    external: bool


def _parse_rels(
    zf: zipfile.ZipFile,
    member_map: dict[str, zipfile.ZipInfo],
    source_member: str,
    budget: XmlReadBudget,
) -> list[_OoxmlRel]:
    """Parse OPC relationships for ``source_member`` if its ``.rels`` part exists."""
    rels_member = _rels_path_for(source_member)
    info = _lookup_member(member_map, rels_member)
    if info is None:
        return []
    raw = safe_read_zip_member(zf, info, budget=budget)
    root = safe_parse_xml_bytes(raw, context=rels_member)
    rels: list[_OoxmlRel] = []
    for child in root:
        if _local_name(child.tag) != "Relationship":
            continue
        rel_id = child.attrib.get("Id", "")
        rel_type = child.attrib.get("Type", "")
        target = child.attrib.get("Target", "")
        target_mode = child.attrib.get("TargetMode", "")
        external = target_mode.strip().lower() == "external"
        if external:
            resolved = target
        else:
            resolved = resolve_ooxml_target(source_member, target)
            # Some real-world OOXML producers (Google Sheets, Apache POI, EPPlus)
            # emit package-root-relative targets without a leading '/' (e.g.
            # ``Target="xl/worksheets/sheet1.xml"`` inside ``xl/_rels/workbook.xml.rels``).
            # Fall back to package-root resolution when the source-relative join
            # misses and the cleaned target exists directly in the archive.
            if _lookup_member(member_map, resolved) is None:
                cleaned = target.split("#", 1)[0].strip()
                if (
                    cleaned
                    and not cleaned.startswith(("/", "."))
                    and _lookup_member(member_map, cleaned) is not None
                ):
                    resolved = posixpath.normpath(cleaned)
        rels.append(
            _OoxmlRel(
                rel_id=rel_id,
                rel_type=rel_type,
                target=target,
                resolved_target=resolved,
                external=external,
            )
        )
    return rels


# ---------------------------------------------------------------------------
# XLSX / XLSM inspector
# ---------------------------------------------------------------------------


def _col_letters_to_index(letters: str) -> int:
    idx = 0
    for ch in letters.upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx


def _col_index_to_letters(idx: int) -> str:
    chars: list[str] = []
    n = max(1, idx)
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


def _parse_cell_ref(ref: str) -> tuple[int, int] | None:
    match = _CELL_REF_RE.match(ref.strip())
    if not match:
        return None
    return _col_letters_to_index(match.group(1)), int(match.group(2))


def _extract_shared_strings(root: ET.Element) -> list[str]:
    strings: list[str] = []
    for child in root:
        if _local_name(child.tag) != "si":
            continue
        parts: list[str] = []
        for sub in child:
            local = _local_name(sub.tag)
            if local == "t":
                if sub.text:
                    parts.append(sub.text)
            elif local == "r":
                for rchild in sub:
                    if _local_name(rchild.tag) == "t" and rchild.text:
                        parts.append(rchild.text)
        strings.append("".join(parts))
    return strings


def _extract_inline_string(is_elem: ET.Element) -> str:
    parts: list[str] = []
    for sub in is_elem:
        local = _local_name(sub.tag)
        if local == "t":
            if sub.text:
                parts.append(sub.text)
        elif local == "r":
            for rchild in sub:
                if _local_name(rchild.tag) == "t" and rchild.text:
                    parts.append(rchild.text)
    return "".join(parts)


def inspect_xlsx(
    path: Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    collect_preview_rows: bool = True,
    row_start: int = 1,
    row_end: int | None = 200,
    max_preview_cols: int = 64,
) -> XlsxInspection:
    """Inspect an ``.xlsx``/``.xlsm`` workbook using pure stdlib ``zipfile`` + ``ET``.

    Always scans every formula cell and chart series across all sheets for integrity
    findings, while optionally retaining only preview rows in ``[row_start, row_end]``
    to keep memory bounded on large workbooks.
    """
    path_str = str(path)
    result = XlsxInspection(path=path_str)
    try:
        st = path.stat()
    except OSError as exc:
        result.findings.append(
            IntegrityFinding(
                code="XLSX_UNREADABLE",
                severity="error",
                path=path_str,
                message=f"Cannot read workbook: {exc}",
            )
        )
        return result

    if st.st_size <= 0:
        result.findings.append(
            IntegrityFinding(
                code="XLSX_CORRUPT",
                severity="error",
                path=path_str,
                message="Workbook file is empty (0 bytes).",
            )
        )
        return result
    if st.st_size > max_file_bytes:
        return result

    budget = XmlReadBudget()
    try:
        with zipfile.ZipFile(path, "r") as zf:
            member_map = _validate_zip_archive(zf)

            wb_info = _lookup_member(member_map, "xl/workbook.xml")
            if wb_info is None:
                result.findings.append(
                    IntegrityFinding(
                        code="XLSX_CORRUPT",
                        severity="error",
                        path=path_str,
                        location="xl/workbook.xml",
                        message="Missing required xl/workbook.xml part.",
                    )
                )
                return result

            wb_root = safe_parse_xml_bytes(
                safe_read_zip_member(zf, wb_info, budget=budget),
                context="xl/workbook.xml",
            )
            wb_rels = _parse_rels(zf, member_map, "xl/workbook.xml", budget)
            rel_by_id = {r.rel_id: r for r in wb_rels if not r.external}

            # Optional sharedStrings table.
            shared_strings: list[str] = []
            ss_info = _lookup_member(member_map, "xl/sharedStrings.xml")
            if ss_info is not None:
                ss_root = safe_parse_xml_bytes(
                    safe_read_zip_member(zf, ss_info, budget=budget),
                    context="xl/sharedStrings.xml",
                )
                shared_strings = _extract_shared_strings(ss_root)

            # Resolve sheets in true workbook order.
            sheet_entries: list[tuple[str, str]] = []
            for elem in wb_root.iter():
                if _local_name(elem.tag) != "sheet":
                    continue
                sheet_name = elem.attrib.get("name", "Sheet")
                rel_id = _rel_id_attr(elem)
                rel = rel_by_id.get(rel_id)
                if rel is not None:
                    sheet_entries.append((sheet_name, rel.resolved_target))

            if not sheet_entries:
                result.findings.append(
                    IntegrityFinding(
                        code="XLSX_NO_SHEETS",
                        severity="error",
                        path=path_str,
                        location="xl/workbook.xml",
                        message="Workbook declares 0 worksheets.",
                    )
                )
                return result

            uncached_samples: list[str] = []
            uncached_total = 0
            error_samples: list[str] = []
            error_total = 0
            xlfn_samples: list[str] = []
            xlfn_total = 0

            for sheet_name, sheet_member in sheet_entries:
                sheet_info = _lookup_member(member_map, sheet_member)
                if sheet_info is None:
                    result.findings.append(
                        IntegrityFinding(
                            code="XLSX_MISSING_SHEET_PART",
                            severity="error",
                            path=path_str,
                            location=sheet_member,
                            message=(
                                f"Worksheet '{sheet_name}' targets missing archive part "
                                f"'{sheet_member}'."
                            ),
                        )
                    )
                    continue

                sheet_root = safe_parse_xml_bytes(
                    safe_read_zip_member(zf, sheet_info, budget=budget),
                    context=sheet_member,
                )

                max_row = 0
                max_col = 0
                formula_count = 0
                sheet_uncached = 0
                sheet_errors = 0
                preview_rows: list[tuple[int, dict[int, XlsxCell]]] = []
                shared_formulas: dict[str, str] = {}

                # Read optional <dimension ref="A1:D20"/> as baseline bounds.
                for child in sheet_root:
                    if _local_name(child.tag) == "dimension":
                        dim_ref = child.attrib.get("ref", "")
                        parts = dim_ref.split(":")
                        parsed_end = _parse_cell_ref(parts[-1]) if parts else None
                        if parsed_end is not None:
                            max_col = max(max_col, parsed_end[0])
                            max_row = max(max_row, parsed_end[1])
                        break

                sheet_data = next(
                    (c for c in sheet_root if _local_name(c.tag) == "sheetData"), None
                )
                next_row_num = 1
                if sheet_data is not None:
                    for row_elem in sheet_data:
                        if _local_name(row_elem.tag) != "row":
                            continue
                        r_attr = row_elem.attrib.get("r")
                        if r_attr and r_attr.isdigit():
                            row_num = int(r_attr)
                        else:
                            row_num = next_row_num
                        next_row_num = row_num + 1
                        max_row = max(max_row, row_num)

                        in_window = (
                            collect_preview_rows
                            and row_num >= row_start
                            and (row_end is None or row_num <= row_end)
                        )
                        row_cells: dict[int, XlsxCell] = {}
                        next_col_num = 1

                        for c_elem in row_elem:
                            if _local_name(c_elem.tag) != "c":
                                continue
                            raw_ref = c_elem.attrib.get("r", "")
                            parsed = _parse_cell_ref(raw_ref) if raw_ref else None
                            if parsed is not None:
                                col_num, cell_row = parsed
                                cell_ref = raw_ref
                            else:
                                col_num = next_col_num
                                cell_row = row_num
                                cell_ref = f"{_col_index_to_letters(col_num)}{cell_row}"
                            next_col_num = col_num + 1
                            max_col = max(max_col, col_num)

                            cell_type = c_elem.attrib.get("t", "")
                            f_elem: ET.Element | None = None
                            v_elem: ET.Element | None = None
                            is_elem: ET.Element | None = None
                            for sub in c_elem:
                                slocal = _local_name(sub.tag)
                                if slocal == "f":
                                    f_elem = sub
                                elif slocal == "v":
                                    v_elem = sub
                                elif slocal == "is":
                                    is_elem = sub

                            has_formula = f_elem is not None
                            formula_text: str | None = None
                            if f_elem is not None:
                                formula_count += 1
                                raw_f = (f_elem.text or "").strip()
                                if raw_f.startswith("="):
                                    raw_f = raw_f[1:]
                                f_type = f_elem.attrib.get("t", "")
                                si = f_elem.attrib.get("si")
                                if f_type == "shared" and si is not None:
                                    if raw_f:
                                        shared_formulas[si] = raw_f
                                        formula_text = raw_f
                                    else:
                                        formula_text = shared_formulas.get(si, f"shared#{si}")
                                else:
                                    formula_text = raw_f

                            raw_v = (v_elem.text or "") if v_elem is not None else ""
                            v_stripped = raw_v.strip()

                            # Resolve display value for preview.
                            if cell_type == "s":
                                try:
                                    idx = int(v_stripped)
                                    display_val = (
                                        shared_strings[idx]
                                        if 0 <= idx < len(shared_strings)
                                        else ""
                                    )
                                except ValueError:
                                    display_val = v_stripped
                            elif cell_type == "inlineStr":
                                display_val = (
                                    _extract_inline_string(is_elem) if is_elem is not None else ""
                                )
                            elif cell_type == "b":
                                display_val = "TRUE" if v_stripped == "1" else "FALSE"
                            elif cell_type == "e":
                                display_val = v_stripped or "#ERROR!"
                            else:
                                display_val = raw_v

                            # Uncached formula detection:
                            # <c> has <f> AND (<v> missing OR <v> empty).
                            # NOTE: ECMA-376 allows Excel/Calc to cache an empty string result
                            # as t="str" with an explicit <v/> element; requiring v_elem is None
                            # OR (v_stripped == "" and cell_type != "str") avoids false positives
                            # on valid =IF(cond, "", val) cells recalculated by Excel/LibreOffice.
                            is_uncached = False
                            if has_formula and (
                                v_elem is None or (v_stripped == "" and cell_type != "str")
                            ):
                                is_uncached = True
                                sheet_uncached += 1
                                uncached_total += 1
                                if len(uncached_samples) < MAX_FINDING_SAMPLES:
                                    uncached_samples.append(
                                        f"{sheet_name}!{cell_ref} (={formula_text or ''})"
                                    )

                            # Excel formula error detection:
                            # Flag t="e" OR (<f> with <v> in EXCEL_ERROR_VALUES).
                            # NEVER flag literal string cells without <f> and t != "e".
                            is_cell_error = False
                            if cell_type == "e" or (
                                has_formula and v_stripped in EXCEL_ERROR_VALUES
                            ):
                                is_cell_error = True
                                sheet_errors += 1
                                error_total += 1
                                if len(error_samples) < MAX_FINDING_SAMPLES:
                                    err_tok = v_stripped or "#ERROR!"
                                    suffix_f = f" (={formula_text})" if formula_text else ""
                                    error_samples.append(
                                        f"{sheet_name}!{cell_ref} -> {err_tok}{suffix_f}"
                                    )

                            # _xlfn. Excel 365/2019 function failure check.
                            if (
                                has_formula
                                and formula_text
                                and "_xlfn." in formula_text.lower()
                                and (v_stripped == "#NAME?" or is_uncached)
                            ):
                                xlfn_total += 1
                                if len(xlfn_samples) < MAX_FINDING_SAMPLES:
                                    status_tok = v_stripped if v_stripped else "<UNCACHED>"
                                    xlfn_samples.append(
                                        f"{sheet_name}!{cell_ref} -> {status_tok} (={formula_text})"
                                    )

                            if in_window and col_num <= max_preview_cols:
                                if display_val or has_formula or is_cell_error:
                                    row_cells[col_num] = XlsxCell(
                                        ref=cell_ref,
                                        row=cell_row,
                                        col=col_num,
                                        value=display_val,
                                        formula=formula_text,
                                        uncached=is_uncached,
                                        is_error=is_cell_error,
                                    )

                        if in_window and row_cells:
                            preview_rows.append((row_num, row_cells))

                result.sheets.append(
                    XlsxSheet(
                        name=sheet_name,
                        member=sheet_member,
                        row_count=max_row,
                        col_count=max_col,
                        formula_count=formula_count,
                        uncached_count=sheet_uncached,
                        error_count=sheet_errors,
                        preview_rows=preview_rows,
                    )
                )

            # Inspect xl/charts/chart*.xml for empty series caches.
            chart_members = sorted(
                (name for name in member_map if _XLSX_CHART_RE.match(name)),
                key=_natural_sort_key,
            )
            result.chart_count = len(chart_members)
            empty_chart_samples: list[str] = []
            empty_chart_total = 0
            for chart_name in chart_members:
                c_root = safe_parse_xml_bytes(
                    safe_read_zip_member(zf, member_map[chart_name], budget=budget),
                    context=chart_name,
                )
                for elem in c_root.iter():
                    local = _local_name(elem.tag)
                    if local not in ("numRef", "strRef"):
                        continue
                    cache_tag = "numCache" if local == "numRef" else "strCache"
                    cache_elem = next((c for c in elem if _local_name(c.tag) == cache_tag), None)
                    ref_formula_elem = next((c for c in elem if _local_name(c.tag) == "f"), None)
                    ref_label = (
                        (ref_formula_elem.text or "").strip()
                        if ref_formula_elem is not None
                        else ""
                    )
                    cache_empty = False
                    if cache_elem is None:
                        cache_empty = True
                    else:
                        pt_count = next(
                            (c for c in cache_elem if _local_name(c.tag) == "ptCount"),
                            None,
                        )
                        if pt_count is not None:
                            if (pt_count.attrib.get("val") or "").strip() == "0":
                                cache_empty = True
                        else:
                            has_pt = any(_local_name(c.tag) == "pt" for c in cache_elem)
                            if not has_pt:
                                cache_empty = True
                    if cache_empty:
                        empty_chart_total += 1
                        if len(empty_chart_samples) < MAX_FINDING_SAMPLES:
                            loc = f"{chart_name} ({ref_label})" if ref_label else chart_name
                            empty_chart_samples.append(loc)

            recalc_hint = format_libreoffice_recalc_hint(path)
            if uncached_total > 0:
                result.findings.append(
                    IntegrityFinding(
                        code="XLSX_UNCACHED_FORMULAS",
                        severity="error",
                        path=path_str,
                        location=", ".join(uncached_samples),
                        message=(
                            f"{uncached_total} formula cell(s) have no cached <v> value "
                            f"(e.g. {'; '.join(uncached_samples)}). Readers that do not "
                            "recalculate formulas will see blank/zero values."
                        ),
                        remediation_hint=f"Recalculate and cache values via: {recalc_hint}",
                        blocking=True,
                    )
                )
            if error_total > 0:
                result.findings.append(
                    IntegrityFinding(
                        code="XLSX_FORMULA_ERRORS",
                        severity="error",
                        path=path_str,
                        location=", ".join(error_samples),
                        message=(
                            f"{error_total} Excel formula error cell(s) detected "
                            f"(e.g. {'; '.join(error_samples)})."
                        ),
                        remediation_hint=(
                            "Fix the broken formula references/divisors and recalculate: "
                            f"{recalc_hint}"
                        ),
                        blocking=True,
                    )
                )
            if xlfn_total > 0:
                result.findings.append(
                    IntegrityFinding(
                        code="XLSX_XLFN_ERRORS",
                        severity="error",
                        path=path_str,
                        location=", ".join(xlfn_samples),
                        message=(
                            f"{xlfn_total} '_xlfn.' formula cell(s) failed with #NAME? or "
                            f"uncached value (e.g. {'; '.join(xlfn_samples)})."
                        ),
                        remediation_hint=(
                            "Replace Excel-365-only _xlfn. functions with standard formulas "
                            f"(e.g. INDEX/MATCH) or recalculate: {recalc_hint}"
                        ),
                        blocking=True,
                    )
                )
            if empty_chart_total > 0:
                result.findings.append(
                    IntegrityFinding(
                        code="XLSX_EMPTY_CHART_CACHE",
                        severity="error",
                        path=path_str,
                        location=", ".join(empty_chart_samples),
                        message=(
                            f"{empty_chart_total} chart series reference(s) have missing or "
                            f"empty caches ({'; '.join(empty_chart_samples)})."
                        ),
                        remediation_hint=(
                            f"Populate chart caches via LibreOffice recalculation: {recalc_hint}"
                        ),
                        blocking=True,
                    )
                )
    except OoxmlSafetyError as exc:
        result.findings.append(
            IntegrityFinding(
                code="OOXML_UNSAFE",
                severity="error",
                path=path_str,
                message=str(exc),
                blocking=True,
            )
        )
    except (zipfile.BadZipFile, ET.ParseError, KeyError, OSError) as exc:
        result.findings.append(
            IntegrityFinding(
                code="XLSX_CORRUPT",
                severity="error",
                path=path_str,
                message=f"Invalid OOXML spreadsheet archive/XML: {exc}",
                blocking=True,
            )
        )
    return result


# ---------------------------------------------------------------------------
# PPTX inspector
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _TextBoxGeometry:
    text: str
    char_count: int
    x: float
    y: float
    w: float
    h: float


def _parse_xfrm(
    xfrm: ET.Element | None,
) -> tuple[float, float, float, float, int] | None:
    """Return ``(x, y, cx, cy, rot)`` in EMUs from an ``<a:xfrm>`` element."""
    if xfrm is None:
        return None
    off = next((c for c in xfrm if _local_name(c.tag) == "off"), None)
    ext = next((c for c in xfrm if _local_name(c.tag) == "ext"), None)
    if off is None or ext is None:
        return None
    try:
        x = float(off.attrib["x"])
        y = float(off.attrib["y"])
        cx = float(ext.attrib["cx"])
        cy = float(ext.attrib["cy"])
        rot = int(xfrm.attrib.get("rot", "0"))
    except (KeyError, ValueError):
        return None
    if cx <= 0 or cy <= 0:
        return None
    return x, y, cx, cy, rot


def _extract_txbody_paragraphs(elem: ET.Element) -> list[str]:
    paragraphs: list[str] = []
    for sub in elem:
        if _local_name(sub.tag) != "p":
            continue
        runs: list[str] = []
        for child in sub:
            local = _local_name(child.tag)
            if local in ("r", "fld"):
                for rsub in child:
                    if _local_name(rsub.tag) == "t" and rsub.text:
                        runs.append(rsub.text)
            elif local == "br":
                runs.append("\n")
        para = "".join(runs).strip()
        if para:
            paragraphs.append(para)
    return paragraphs


def _extract_pptx_table(tbl: ET.Element) -> list[list[str]]:
    rows: list[list[str]] = []
    for tr in tbl:
        if _local_name(tr.tag) != "tr":
            continue
        row: list[str] = []
        for tc in tr:
            if _local_name(tc.tag) != "tc":
                continue
            tx = next((c for c in tc if _local_name(c.tag) == "txBody"), None)
            cell_text = " ".join(_extract_txbody_paragraphs(tx)) if tx is not None else ""
            row.append(cell_text)
        if row:
            rows.append(row)
    return rows


def _xfrm_has_nonzero_off_or_ext(xfrm: ET.Element) -> bool:
    """Return True if ``<a:xfrm>`` declares any non-zero or unparseable ``off``/``ext``."""
    for tag_name, attrs in (("off", ("x", "y")), ("ext", ("cx", "cy"))):
        el = next((c for c in xfrm if _local_name(c.tag) == tag_name), None)
        if el is None:
            continue
        for attr in attrs:
            raw_val = el.attrib.get(attr)
            if raw_val is None:
                continue
            try:
                if float(raw_val) != 0.0:
                    return True
            except ValueError:
                return True
    return False


def _walk_pptx_sp_tree(
    container: ET.Element,
    *,
    transform: tuple[float, float, float, float, float, float] | None,
    titles: list[str],
    paragraphs: list[str],
    tables: list[list[list[str]]],
    boxes: list[_TextBoxGeometry],
    collect_boxes: bool = True,
) -> None:
    """Collect text, tables, and transformed EMU text boxes from ``spTree``/``grpSp``."""

    def _map_rect(x: float, y: float, w: float, h: float) -> tuple[float, float, float, float]:
        if transform is None:
            return x, y, w, h
        off_x, off_y, ch_off_x, ch_off_y, scale_x, scale_y = transform
        return (
            off_x + (x - ch_off_x) * scale_x,
            off_y + (y - ch_off_y) * scale_y,
            w * scale_x,
            h * scale_y,
        )

    for child in container:
        local = _local_name(child.tag)
        if local == "sp":
            # Detect title/center-title placeholder type.
            ph_type = ""
            nv_sp_pr = next((c for c in child if _local_name(c.tag) == "nvSpPr"), None)
            if nv_sp_pr is not None:
                nv_pr = next((c for c in nv_sp_pr if _local_name(c.tag) == "nvPr"), None)
                if nv_pr is not None:
                    ph = next((c for c in nv_pr if _local_name(c.tag) == "ph"), None)
                    if ph is not None:
                        ph_type = (ph.attrib.get("type") or "").strip().lower()

            tx_body = next((c for c in child if _local_name(c.tag) == "txBody"), None)
            sp_paras = _extract_txbody_paragraphs(tx_body) if tx_body is not None else []
            joined = "\n".join(sp_paras).strip()

            if sp_paras:
                if ph_type in ("title", "ctrtitle"):
                    titles.append(" ".join(sp_paras))
                else:
                    paragraphs.extend(sp_paras)

            # Extract axis-aligned EMU bounds for layout geometry checks.
            if collect_boxes and joined:
                sp_pr = next((c for c in child if _local_name(c.tag) == "spPr"), None)
                xfrm = (
                    next((c for c in sp_pr if _local_name(c.tag) == "xfrm"), None)
                    if sp_pr is not None
                    else None
                )
                geom = _parse_xfrm(xfrm)
                if geom is not None:
                    gx, gy, gw, gh, rot = geom
                    norm_rot = rot % (360 * 60_000)
                    # Skip arbitrary non-orthogonal rotations where axis-aligned bbox is inaccurate.
                    if norm_rot in (0, 180 * 60_000):
                        mx, my, mw, mh = _map_rect(gx, gy, gw, gh)
                        boxes.append(
                            _TextBoxGeometry(
                                text=joined,
                                char_count=len(joined),
                                x=mx,
                                y=my,
                                w=mw,
                                h=mh,
                            )
                        )
                    elif norm_rot in (90 * 60_000, 270 * 60_000):
                        # Rotate 90/270 deg around rectangle center.
                        cx_mid = gx + gw / 2.0
                        cy_mid = gy + gh / 2.0
                        rx = cx_mid - gh / 2.0
                        ry = cy_mid - gw / 2.0
                        mx, my, mw, mh = _map_rect(rx, ry, gh, gw)
                        boxes.append(
                            _TextBoxGeometry(
                                text=joined,
                                char_count=len(joined),
                                x=mx,
                                y=my,
                                w=mw,
                                h=mh,
                            )
                        )

        elif local == "graphicFrame":
            for tbl in child.iter():
                if _local_name(tbl.tag) == "tbl":
                    extracted = _extract_pptx_table(tbl)
                    if extracted:
                        tables.append(extracted)

        elif local == "grpSp":
            grp_pr = next((c for c in child if _local_name(c.tag) == "grpSpPr"), None)
            xfrm = (
                next((c for c in grp_pr if _local_name(c.tag) == "xfrm"), None)
                if grp_pr is not None
                else None
            )
            child_transform = transform
            child_collect_boxes = collect_boxes
            if xfrm is not None:
                try:
                    is_rotated = (int(xfrm.attrib.get("rot", "0")) % (360 * 60_000)) != 0
                except ValueError:
                    is_rotated = True
                is_flipped = xfrm.attrib.get("flipH", "0").strip().lower() in (
                    "1",
                    "true",
                ) or xfrm.attrib.get("flipV", "0").strip().lower() in ("1", "true")
                geom = _parse_xfrm(xfrm)
                ch_off = next((c for c in xfrm if _local_name(c.tag) == "chOff"), None)
                ch_ext = next((c for c in xfrm if _local_name(c.tag) == "chExt"), None)
                if is_rotated or is_flipped:
                    # Rotated/flipped group transforms remap children around the group
                    # center/axes; keep text/table extraction but skip box collection
                    # to avoid false-positive off-canvas clipping or overlap findings.
                    child_collect_boxes = False
                elif geom is not None and ch_off is not None and ch_ext is not None:
                    try:
                        gx, gy, gw, gh, _rot = geom
                        cox = float(ch_off.attrib["x"])
                        coy = float(ch_off.attrib["y"])
                        cex = float(ch_ext.attrib["cx"])
                        cey = float(ch_ext.attrib["cy"])
                        if cex > 0 and cey > 0:
                            mx, my, mw, mh = _map_rect(gx, gy, gw, gh)
                            child_transform = (mx, my, cox, coy, mw / cex, mh / cey)
                        else:
                            child_collect_boxes = False
                    except (KeyError, ValueError):
                        child_collect_boxes = False
                elif _xfrm_has_nonzero_off_or_ext(xfrm):
                    # Non-zero group off/ext without valid chOff/chExt cannot be mapped
                    # reliably into slide coordinates.
                    child_collect_boxes = False
            _walk_pptx_sp_tree(
                child,
                transform=child_transform,
                titles=titles,
                paragraphs=paragraphs,
                tables=tables,
                boxes=boxes,
                collect_boxes=child_collect_boxes,
            )


def _extract_pptx_notes(notes_root: ET.Element) -> str:
    """Extract speaker notes from all non-slide-number shapes (including grouped
    shapes ``<p:grpSp>``) and tables (``<a:tbl>``) on a notes slide."""
    notes_lines: list[str] = []
    for elem in notes_root.iter():
        local = _local_name(elem.tag)
        if local == "sp":
            # Skip slide-number placeholders in notes so page numbers don't appear as notes.
            nv_sp_pr = next((c for c in elem if _local_name(c.tag) == "nvSpPr"), None)
            ph_type = ""
            if nv_sp_pr is not None:
                nv_pr = next((c for c in nv_sp_pr if _local_name(c.tag) == "nvPr"), None)
                if nv_pr is not None:
                    ph = next((c for c in nv_pr if _local_name(c.tag) == "ph"), None)
                    if ph is not None:
                        ph_type = (ph.attrib.get("type") or "").strip().lower()
            if ph_type == "sldnum":
                continue
            tx_body = next((c for c in elem if _local_name(c.tag) == "txBody"), None)
            if tx_body is not None:
                notes_lines.extend(_extract_txbody_paragraphs(tx_body))
        elif local == "tbl":
            for row in _extract_pptx_table(elem):
                row_text = " | ".join(cell for cell in row if cell)
                if row_text:
                    notes_lines.append(row_text)
    return "\n".join(notes_lines).strip()


def inspect_pptx(
    path: Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    request_text: str = "",
) -> PptxInspection:
    """Inspect a ``.pptx`` presentation in true slide order (pure stdlib ``zipfile``+``ET``)."""
    path_str = str(path)
    result = PptxInspection(path=path_str)
    try:
        st = path.stat()
    except OSError as exc:
        result.findings.append(
            IntegrityFinding(
                code="PPTX_UNREADABLE",
                severity="error",
                path=path_str,
                message=f"Cannot read presentation: {exc}",
            )
        )
        return result

    if st.st_size <= 0:
        result.findings.append(
            IntegrityFinding(
                code="PPTX_CORRUPT",
                severity="error",
                path=path_str,
                message="Presentation file is empty (0 bytes).",
            )
        )
        return result
    if st.st_size > max_file_bytes:
        return result

    budget = XmlReadBudget()
    try:
        with zipfile.ZipFile(path, "r") as zf:
            member_map = _validate_zip_archive(zf)

            pres_info = _lookup_member(member_map, "ppt/presentation.xml")
            if pres_info is None:
                result.findings.append(
                    IntegrityFinding(
                        code="PPTX_CORRUPT",
                        severity="error",
                        path=path_str,
                        location="ppt/presentation.xml",
                        message="Missing required ppt/presentation.xml part.",
                    )
                )
                return result

            pres_root = safe_parse_xml_bytes(
                safe_read_zip_member(zf, pres_info, budget=budget),
                context="ppt/presentation.xml",
            )
            pres_rels = _parse_rels(zf, member_map, "ppt/presentation.xml", budget)
            rel_by_id = {r.rel_id: r for r in pres_rels if not r.external}

            # Slide canvas dimensions (EMUs).
            sld_sz = next((e for e in pres_root.iter() if _local_name(e.tag) == "sldSz"), None)
            if sld_sz is not None:
                try:
                    cx = int(sld_sz.attrib["cx"])
                    cy = int(sld_sz.attrib["cy"])
                    if cx > 0 and cy > 0:
                        result.slide_width_emu = cx
                        result.slide_height_emu = cy
                except (KeyError, ValueError):
                    pass

            # Resolve slides in true <p:sldIdLst> order (not ZIP or lexicographic order).
            slide_members: list[str] = []
            for elem in pres_root.iter():
                if _local_name(elem.tag) != "sldId":
                    continue
                rid = _rel_id_attr(elem)
                rel = rel_by_id.get(rid)
                if rel is not None:
                    slide_members.append(rel.resolved_target)

            if not slide_members:
                # Fallback if sldIdLst omitted: discover ppt/slides/slide*.xml naturally.
                slide_members = sorted(
                    (
                        name
                        for name in member_map
                        if re.match(r"^ppt/slides/slide\d+\.xml$", name, re.IGNORECASE)
                    ),
                    key=_natural_sort_key,
                )

            if not slide_members:
                result.findings.append(
                    IntegrityFinding(
                        code="PPTX_NO_SLIDES",
                        severity="error",
                        path=path_str,
                        location="ppt/presentation.xml",
                        message="Presentation contains 0 slides.",
                    )
                )
                return result

            missing_media_samples: list[str] = []
            boilerplate_samples: list[str] = []
            severe_clip_samples: list[str] = []
            advisory_clip_samples: list[str] = []
            severe_overlap_samples: list[str] = []
            advisory_overlap_samples: list[str] = []
            hidden_slide_indices: list[int] = []

            sld_cx = result.slide_width_emu
            sld_cy = result.slide_height_emu

            for slide_idx, slide_member in enumerate(slide_members, start=1):
                slide_info = _lookup_member(member_map, slide_member)
                if slide_info is None:
                    result.findings.append(
                        IntegrityFinding(
                            code="PPTX_MISSING_SLIDE_PART",
                            severity="error",
                            path=path_str,
                            location=f"Slide {slide_idx} ({slide_member})",
                            message=f"Slide {slide_idx} references missing part '{slide_member}'.",
                        )
                    )
                    continue

                slide_root = safe_parse_xml_bytes(
                    safe_read_zip_member(zf, slide_info, budget=budget),
                    context=slide_member,
                )
                if _is_pptx_slide_hidden(slide_root):
                    hidden_slide_indices.append(slide_idx)

                # Slide relationships: media verification & speaker notes lookup.
                slide_rels = _parse_rels(zf, member_map, slide_member, budget)
                media_count = 0
                notes_text = ""
                for rel in slide_rels:
                    if rel.external:
                        continue
                    rel_type_lower = rel.rel_type.lower()
                    is_media_rel = rel.resolved_target.lower().startswith(
                        "ppt/media/"
                    ) or rel_type_lower.endswith(("/image", "/media", "/audio", "/video"))
                    if is_media_rel:
                        media_count += 1
                        if _lookup_member(member_map, rel.resolved_target) is None:
                            missing_media_samples.append(  # i18n: ignore model-facing prompt
                                f"Slide {slide_idx}: {rel.target} -> {rel.resolved_target}"
                            )
                    elif rel_type_lower.endswith("/notesslide"):
                        notes_info = _lookup_member(member_map, rel.resolved_target)
                        if notes_info is not None:
                            notes_root = safe_parse_xml_bytes(
                                safe_read_zip_member(zf, notes_info, budget=budget),
                                context=rel.resolved_target,
                            )
                            notes_text = _extract_pptx_notes(notes_root)

                titles: list[str] = []
                paragraphs: list[str] = []
                tables: list[list[list[str]]] = []
                boxes: list[_TextBoxGeometry] = []

                sp_tree = next(
                    (e for e in slide_root.iter() if _local_name(e.tag) == "spTree"), None
                )
                if sp_tree is not None:
                    _walk_pptx_sp_tree(
                        sp_tree,
                        transform=None,
                        titles=titles,
                        paragraphs=paragraphs,
                        tables=tables,
                        boxes=boxes,
                    )

                slide_title = " / ".join(titles).strip()
                result.slides.append(
                    PptxSlide(
                        index=slide_idx,
                        member=slide_member,
                        title=slide_title,
                        paragraphs=paragraphs,
                        tables=tables,
                        notes=notes_text,
                        media_count=media_count,
                    )
                )

                # Leftover boilerplate check across slide text, tables, and speaker notes.
                all_slide_text = "\n".join(
                    [
                        slide_title,
                        *paragraphs,
                        *(cell for tbl in tables for row in tbl for cell in row),
                        notes_text,
                    ]
                ).lower()
                for phrase in _PPTX_BOILERPLATE_PHRASES:
                    if phrase in all_slide_text:
                        boilerplate_samples.append(  # i18n: ignore model-facing prompt
                            f"Slide {slide_idx} ({phrase!r})"
                        )
                        break

                # Off-canvas clipping check.
                if sld_cx and sld_cy:
                    for box in boxes:
                        area = box.w * box.h
                        if area <= 0:
                            continue
                        ix = max(0.0, min(box.x + box.w, float(sld_cx)) - max(box.x, 0.0))
                        iy = max(0.0, min(box.y + box.h, float(sld_cy)) - max(box.y, 0.0))
                        outside_frac = 1.0 - (ix * iy) / area
                        snippet = box.text.replace("\n", " ")[:40]
                        if outside_frac > 0.10 and box.char_count >= 20:
                            severe_clip_samples.append(  # i18n: ignore model-facing prompt
                                f"Slide {slide_idx} ({outside_frac * 100:.0f}% off-canvas: "
                                f"{snippet!r})"
                            )
                        elif (0.02 < outside_frac <= 0.10 and box.char_count >= 10) or (
                            outside_frac > 0.10 and 5 <= box.char_count < 20
                        ):
                            advisory_clip_samples.append(  # i18n: ignore model-facing prompt
                                f"Slide {slide_idx} ({outside_frac * 100:.0f}% off-canvas: "
                                f"{snippet!r})"
                            )

                # Non-contained text-box overlap check.
                for i in range(len(boxes)):
                    a = boxes[i]
                    area_a = a.w * a.h
                    if area_a <= 0:
                        continue
                    for j in range(i + 1, len(boxes)):
                        b = boxes[j]
                        area_b = b.w * b.h
                        if area_b <= 0:
                            continue
                        ox = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
                        oy = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
                        inter = ox * oy
                        if inter <= 0:
                            continue
                        smaller = min(area_a, area_b)
                        larger = max(area_a, area_b)
                        frac_small = inter / smaller
                        frac_large = inter / larger
                        sa = a.text.replace("\n", " ")[:28]
                        sb = b.text.replace("\n", " ")[:28]
                        # Strict blocking rule: >=40% of smaller box AND <85% of larger box,
                        # both >=20 chars. Tight wrappers, animation-swap stacks, and drop-shadow
                        # duplicate layers (>=85% of larger box) intentionally downgrade to
                        # non-blocking PPTX_OVERLAP_ADVISORY to preserve strict zero-FP.
                        if (
                            frac_small >= 0.40
                            and frac_large < 0.85
                            and a.char_count >= 20
                            and b.char_count >= 20
                        ):
                            severe_overlap_samples.append(  # i18n: ignore model-facing prompt
                                f"Slide {slide_idx} ({frac_small * 100:.0f}% overlap: "
                                f"{sa!r} vs {sb!r})"
                            )
                        elif frac_small >= 0.20 and a.char_count >= 10 and b.char_count >= 10:
                            advisory_overlap_samples.append(  # i18n: ignore model-facing prompt
                                f"Slide {slide_idx} ({frac_small * 100:.0f}% overlap: "
                                f"{sa!r} vs {sb!r})"
                            )

            if missing_media_samples:
                result.findings.append(
                    IntegrityFinding(
                        code="PPTX_MISSING_MEDIA",
                        severity="error",
                        path=path_str,
                        location="; ".join(missing_media_samples[:MAX_FINDING_SAMPLES]),
                        message=(
                            f"{len(missing_media_samples)} slide media relationship(s) point to "
                            f"missing archive files: "
                            f"{'; '.join(missing_media_samples[:MAX_FINDING_SAMPLES])}."
                        ),
                        remediation_hint=(
                            "Re-embed missing images/media or remove broken slide relationships."
                        ),
                        blocking=True,
                    )
                )
            if boilerplate_samples:
                result.findings.append(
                    IntegrityFinding(
                        code="PPTX_BOILERPLATE",
                        severity="error",
                        path=path_str,
                        location="; ".join(boilerplate_samples[:MAX_FINDING_SAMPLES]),
                        message=(
                            f"Leftover template boilerplate detected on "
                            f"{len(boilerplate_samples)} slide(s): "
                            f"{'; '.join(boilerplate_samples[:MAX_FINDING_SAMPLES])}."
                        ),
                        remediation_hint="Replace or delete placeholder boilerplate shapes.",
                        blocking=True,
                    )
                )
            if severe_clip_samples:
                result.findings.append(
                    IntegrityFinding(
                        code="PPTX_OFF_CANVAS_CLIPPING",
                        severity="error",
                        path=path_str,
                        location="; ".join(severe_clip_samples[:MAX_FINDING_SAMPLES]),
                        message=(
                            f"{len(severe_clip_samples)} text box(es) clip >10% outside the "
                            f"slide canvas: "
                            f"{'; '.join(severe_clip_samples[:MAX_FINDING_SAMPLES])}."
                        ),
                        remediation_hint=(
                            "Reposition or resize shapes inside slide bounds and inspect visually "
                            "with read(..., visual=true)."
                        ),
                        blocking=True,
                    )
                )
            if severe_overlap_samples:
                result.findings.append(
                    IntegrityFinding(
                        code="PPTX_TEXT_OVERLAP",
                        severity="error",
                        path=path_str,
                        location="; ".join(severe_overlap_samples[:MAX_FINDING_SAMPLES]),
                        message=(
                            f"{len(severe_overlap_samples)} severe text-shape overlap(s) "
                            f"detected: {'; '.join(severe_overlap_samples[:MAX_FINDING_SAMPLES])}."
                        ),
                        remediation_hint=(
                            "Separate overlapping text frames and verify visually with "
                            "read(..., visual=true)."
                        ),
                        blocking=True,
                    )
                )
            if advisory_clip_samples:
                result.findings.append(
                    IntegrityFinding(
                        code="PPTX_OFF_CANVAS_ADVISORY",
                        severity="warning",
                        path=path_str,
                        location="; ".join(advisory_clip_samples[:MAX_FINDING_SAMPLES]),
                        message=(
                            f"Minor edge clipping on {len(advisory_clip_samples)} shape(s): "
                            f"{'; '.join(advisory_clip_samples[:MAX_FINDING_SAMPLES])}."
                        ),
                        blocking=False,
                    )
                )
            if advisory_overlap_samples:
                result.findings.append(
                    IntegrityFinding(
                        code="PPTX_OVERLAP_ADVISORY",
                        severity="warning",
                        path=path_str,
                        location="; ".join(advisory_overlap_samples[:MAX_FINDING_SAMPLES]),
                        message=(
                            f"Possible layout overlap on {len(advisory_overlap_samples)} pair(s): "
                            f"{'; '.join(advisory_overlap_samples[:MAX_FINDING_SAMPLES])}."
                        ),
                        blocking=False,
                    )
                )
            if _is_unrequested_hidden_slides(
                len(slide_members),
                len(hidden_slide_indices),
                pre_hidden_slide_count=0,
                request_text=request_text,
            ):
                hidden_loc = ", ".join(
                    f"Slide {idx}" for idx in hidden_slide_indices[:MAX_FINDING_SAMPLES]
                )
                result.findings.append(
                    IntegrityFinding(
                        code="PPTX_UNREQUESTED_HIDDEN_SLIDES",
                        severity="error",
                        path=path_str,
                        location=(
                            hidden_loc
                            or f"{len(hidden_slide_indices)}/{len(slide_members)} slide(s)"
                        ),
                        message=(  # i18n: ignore model-facing prompt
                            f"Presentation hides {len(hidden_slide_indices)} of "
                            f"{len(slide_members)} slide(s) via show='0'/'false' "
                            f"({hidden_loc}) without a request to hide slides."
                        ),
                        remediation_hint=(  # i18n: ignore model-facing prompt
                            "Remove show='0'/'false' from the hidden <p:sld> elements so "
                            "all requested slides remain visible instead of hiding slides "
                            "behind workarounds."
                        ),
                        blocking=True,
                        affected_count=len(hidden_slide_indices),
                    )
                )
    except OoxmlSafetyError as exc:
        result.findings.append(
            IntegrityFinding(
                code="OOXML_UNSAFE",
                severity="error",
                path=path_str,
                message=str(exc),
                blocking=True,
            )
        )
    except (zipfile.BadZipFile, ET.ParseError, KeyError, OSError) as exc:
        result.findings.append(
            IntegrityFinding(
                code="PPTX_CORRUPT",
                severity="error",
                path=path_str,
                message=f"Invalid OOXML presentation archive/XML: {exc}",
                blocking=True,
            )
        )
    return result


# ---------------------------------------------------------------------------
# DOCX inspector
# ---------------------------------------------------------------------------


def _extract_docx_paragraph_text(p_elem: ET.Element) -> str:
    parts: list[str] = []
    for elem in p_elem.iter():
        local = _local_name(elem.tag)
        if local == "t" and elem.text:
            parts.append(elem.text)
        elif local == "tab":
            parts.append("\t")
        elif local == "br":
            parts.append("\n")
    return "".join(parts).strip()


def _docx_heading_level(p_elem: ET.Element) -> int:
    p_pr = next((c for c in p_elem if _local_name(c.tag) == "pPr"), None)
    if p_pr is None:
        return 0
    p_style = next((c for c in p_pr if _local_name(c.tag) == "pStyle"), None)
    if p_style is None:
        return 0
    val = (_attr_by_local(p_style, "val") or "").strip()
    lower = val.lower()
    if lower == "title":
        return 1
    if lower == "subtitle":
        return 2
    match = re.match(r"^heading\s*([1-6])$", lower)
    if match:
        return int(match.group(1))
    return 0


def _extract_docx_table(tbl_elem: ET.Element) -> list[list[str]]:
    rows: list[list[str]] = []
    for tr in tbl_elem:
        if _local_name(tr.tag) != "tr":
            continue
        row: list[str] = []
        for tc in tr:
            if _local_name(tc.tag) != "tc":
                continue
            cell_paras = [_extract_docx_paragraph_text(p) for p in tc if _local_name(p.tag) == "p"]
            row.append(" ".join(t for t in cell_paras if t))
        if row:
            rows.append(row)
    return rows


def inspect_docx(
    path: Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> DocxInspection:
    """Inspect a ``.docx`` document (headings, paragraphs, tables, headers/footers, comments)."""
    path_str = str(path)
    result = DocxInspection(path=path_str)
    try:
        st = path.stat()
    except OSError as exc:
        result.findings.append(
            IntegrityFinding(
                code="DOCX_UNREADABLE",
                severity="error",
                path=path_str,
                message=f"Cannot read document: {exc}",
            )
        )
        return result

    if st.st_size <= 0:
        result.findings.append(
            IntegrityFinding(
                code="DOCX_CORRUPT",
                severity="error",
                path=path_str,
                message="Document file is empty (0 bytes).",
            )
        )
        return result
    if st.st_size > max_file_bytes:
        return result

    budget = XmlReadBudget()
    try:
        with zipfile.ZipFile(path, "r") as zf:
            member_map = _validate_zip_archive(zf)

            doc_info = _lookup_member(member_map, "word/document.xml")
            if doc_info is None:
                result.findings.append(
                    IntegrityFinding(
                        code="DOCX_CORRUPT",
                        severity="error",
                        path=path_str,
                        location="word/document.xml",
                        message="Missing required word/document.xml part.",
                    )
                )
                return result

            doc_root = safe_parse_xml_bytes(
                safe_read_zip_member(zf, doc_info, budget=budget),
                context="word/document.xml",
            )

            all_text_chunks: list[str] = []
            body = next((c for c in doc_root if _local_name(c.tag) == "body"), None)
            if body is not None:
                for child in body:
                    local = _local_name(child.tag)
                    if local == "p":
                        text = _extract_docx_paragraph_text(child)
                        if not text:
                            continue
                        all_text_chunks.append(text)
                        lvl = _docx_heading_level(child)
                        if lvl > 0:
                            result.blocks.append(DocxBlock(kind="heading", text=text, level=lvl))
                        else:
                            result.blocks.append(DocxBlock(kind="paragraph", text=text))
                    elif local == "tbl":
                        rows = _extract_docx_table(child)
                        if rows:
                            for row in rows:
                                all_text_chunks.extend(row)
                            result.blocks.append(DocxBlock(kind="table", text="", rows=rows))

            # Headers and footers.
            header_members = sorted(
                (n for n in member_map if re.match(r"^word/header\d*\.xml$", n, re.IGNORECASE)),
                key=_natural_sort_key,
            )
            footer_members = sorted(
                (n for n in member_map if re.match(r"^word/footer\d*\.xml$", n, re.IGNORECASE)),
                key=_natural_sort_key,
            )
            for h_name in header_members:
                h_root = safe_parse_xml_bytes(
                    safe_read_zip_member(zf, member_map[h_name], budget=budget),
                    context=h_name,
                )
                lines = [
                    _extract_docx_paragraph_text(p)
                    for p in h_root.iter()
                    if _local_name(p.tag) == "p"
                ]
                joined = " | ".join(line for line in lines if line)
                if joined:
                    result.headers.append(joined)
                    all_text_chunks.append(joined)
            for f_name in footer_members:
                f_root = safe_parse_xml_bytes(
                    safe_read_zip_member(zf, member_map[f_name], budget=budget),
                    context=f_name,
                )
                lines = [
                    _extract_docx_paragraph_text(p)
                    for p in f_root.iter()
                    if _local_name(p.tag) == "p"
                ]
                joined = " | ".join(line for line in lines if line)
                if joined:
                    result.footers.append(joined)
                    all_text_chunks.append(joined)

            # Comments (`word/comments.xml`).
            comments_info = _lookup_member(member_map, "word/comments.xml")
            if comments_info is not None:
                c_root = safe_parse_xml_bytes(
                    safe_read_zip_member(zf, comments_info, budget=budget),
                    context="word/comments.xml",
                )
                for c_elem in c_root:
                    if _local_name(c_elem.tag) != "comment":
                        continue
                    cid = _attr_by_local(c_elem, "id") or ""
                    author = _attr_by_local(c_elem, "author") or ""
                    date = _attr_by_local(c_elem, "date") or ""
                    c_lines = [
                        _extract_docx_paragraph_text(p) for p in c_elem if _local_name(p.tag) == "p"
                    ]
                    c_text = " ".join(line for line in c_lines if line)
                    if c_text:
                        result.comments.append(
                            DocxComment(comment_id=cid, author=author, date=date, text=c_text)
                        )
                        all_text_chunks.append(c_text)

            # Media relationship verification across document, headers, and footers.
            missing_media: list[str] = []
            rel_sources = ["word/document.xml", *header_members, *footer_members]
            for src in rel_sources:
                for rel in _parse_rels(zf, member_map, src, budget):
                    if rel.external:
                        continue
                    rel_type_lower = rel.rel_type.lower()
                    is_media = rel.resolved_target.lower().startswith(
                        "word/media/"
                    ) or rel_type_lower.endswith(("/image", "/media", "/audio", "/video"))
                    if not is_media:
                        continue
                    result.media_count += 1
                    if _lookup_member(member_map, rel.resolved_target) is None:
                        missing_media.append(f"{src}: {rel.target} -> {rel.resolved_target}")

            if missing_media:
                result.findings.append(
                    IntegrityFinding(
                        code="DOCX_MISSING_MEDIA",
                        severity="error",
                        path=path_str,
                        location="; ".join(missing_media[:MAX_FINDING_SAMPLES]),
                        message=(
                            f"{len(missing_media)} internal media target(s) missing from "
                            f"archive: {'; '.join(missing_media[:MAX_FINDING_SAMPLES])}."
                        ),
                        remediation_hint="Re-embed missing images/media into word/media/.",
                        blocking=True,
                    )
                )

            if "lorem ipsum" in "\n".join(all_text_chunks).lower():
                result.findings.append(
                    IntegrityFinding(
                        code="DOCX_PLACEHOLDER_TEXT",
                        severity="error",
                        path=path_str,
                        message="Document contains leftover 'Lorem ipsum' placeholder text.",
                        remediation_hint="Replace placeholder text with real content.",
                        blocking=True,
                    )
                )
    except OoxmlSafetyError as exc:
        result.findings.append(
            IntegrityFinding(
                code="OOXML_UNSAFE",
                severity="error",
                path=path_str,
                message=str(exc),
                blocking=True,
            )
        )
    except (zipfile.BadZipFile, ET.ParseError, KeyError, OSError) as exc:
        result.findings.append(
            IntegrityFinding(
                code="DOCX_CORRUPT",
                severity="error",
                path=path_str,
                message=f"Invalid OOXML document archive/XML: {exc}",
                blocking=True,
            )
        )
    return result


# ---------------------------------------------------------------------------
# ICS (RFC 5545) parser & validator
# ---------------------------------------------------------------------------


def _unfold_ics_lines(content: str) -> list[tuple[int, str]]:
    """Unfold RFC 5545 logical lines, returning ``(1-based start_line, line)``."""
    raw_lines = content.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    logical: list[tuple[int, str]] = []
    for idx, line in enumerate(raw_lines, start=1):
        if line.startswith((" ", "\t")) and logical:
            prev_ln, prev_text = logical[-1]
            logical[-1] = (prev_ln, prev_text + line[1:])
        else:
            logical.append((idx, line))
    return logical


def _split_ics_content_line(line: str) -> tuple[str, dict[str, str], str] | None:
    """Split ``NAME;PARAM=VAL:VALUE`` respecting quoted parameter strings."""
    in_quotes = False
    colon_idx = -1
    for i, ch in enumerate(line):
        if ch == '"':
            in_quotes = not in_quotes
        elif ch == ":" and not in_quotes:
            colon_idx = i
            break
    if colon_idx <= 0:
        return None
    head = line[:colon_idx]
    value = line[colon_idx + 1 :]

    # Split head on ';' outside double quotes.
    tokens: list[str] = []
    buf: list[str] = []
    in_quotes = False
    for ch in head:
        if ch == '"':
            in_quotes = not in_quotes
            buf.append(ch)
        elif ch == ";" and not in_quotes:
            tokens.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    tokens.append("".join(buf))

    prop_name = tokens[0].strip().upper()
    params: dict[str, str] = {}
    for tok in tokens[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            params[k.strip().upper()] = v.strip().strip('"')
    return prop_name, params, value


_ICS_ESCAPE_RE = re.compile(r"\\([nN,;\\])")
_ICS_ESCAPE_MAP: dict[str, str] = {
    "n": "\n",
    "N": "\n",
    ",": ",",
    ";": ";",
    "\\": "\\",
}


def _unescape_ics_text(text: str) -> str:
    """Unescape RFC 5545 TEXT escapes in one pass so ``\\\\n`` stays literal ``\\n``."""
    return _ICS_ESCAPE_RE.sub(lambda m: _ICS_ESCAPE_MAP[m.group(1)], text)


def _parse_ics_temporal(
    value: str, params: dict[str, str]
) -> tuple[Literal["date", "aware", "floating"], datetime, str] | None:
    """Parse RFC 5545 DATE or DATE-TIME for safe comparability checks."""
    match = _ICS_DT_RE.match(value.strip())
    if not match:
        return None
    year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
    try:
        if match.group(4) is None:
            return ("date", datetime(year, month, day), "")
        hour, minute, second = int(match.group(4)), int(match.group(5)), int(match.group(6))
        is_utc = match.group(7) == "Z"
        tzid = params.get("TZID", "").strip()
        if is_utc:
            return (
                "aware",
                datetime(year, month, day, hour, minute, second, tzinfo=ZoneInfo("UTC")),
                "UTC",
            )
        if tzid:
            try:
                return (
                    "aware",
                    datetime(year, month, day, hour, minute, second, tzinfo=ZoneInfo(tzid)),
                    tzid,
                )
            except ZoneInfoNotFoundError:
                return ("floating", datetime(year, month, day, hour, minute, second), tzid)
        return ("floating", datetime(year, month, day, hour, minute, second), "")
    except ValueError:
        return None


def _ics_dt_less_than(
    end_val: str,
    end_params: dict[str, str],
    start_val: str,
    start_params: dict[str, str],
) -> bool:
    """Return True iff ``DTEND`` and ``DTSTART`` are comparable and ``DTEND < DTSTART``."""
    parsed_end = _parse_ics_temporal(end_val, end_params)
    parsed_start = _parse_ics_temporal(start_val, start_params)
    if parsed_end is None or parsed_start is None:
        return False
    end_kind, end_dt, end_tz = parsed_end
    start_kind, start_dt, start_tz = parsed_start
    if end_kind != start_kind:
        return False
    if end_kind == "floating" and end_tz != start_tz:
        return False
    return end_dt < start_dt


def inspect_ics(content: str, *, path: str = "") -> IcsInspection:
    """Unfold, parse, and validate an RFC 5545 ``.ics`` calendar string."""
    result = IcsInspection(path=path)
    logical_lines = _unfold_ics_lines(content.lstrip("\ufeff"))

    stack: list[tuple[str, int]] = []
    saw_vcalendar = False
    unbalanced_reported = False

    # Active component accumulators (only capture direct properties, skipping child VALARM).
    active_kind: Literal["VEVENT", "VTODO"] | None = None
    active_line = 1
    active_depth = 0
    active_props: dict[str, tuple[str, dict[str, str]]] = {}
    active_attendees: list[str] = []

    def _finalize_component(
        kind: Literal["VEVENT", "VTODO"],
        start_ln: int,
        props: dict[str, tuple[str, dict[str, str]]],
        attendees: list[str],
    ) -> None:
        uid = props.get("UID", ("", {}))[0].strip()
        dtstart_val, dtstart_params = props.get("DTSTART", ("", {}))
        dtend_val, dtend_params = props.get("DTEND", ("", {}))
        due_val = props.get("DUE", ("", {}))[0].strip()
        summary = _unescape_ics_text(props.get("SUMMARY", ("", {}))[0].strip())
        location = _unescape_ics_text(props.get("LOCATION", ("", {}))[0].strip())
        description = _unescape_ics_text(props.get("DESCRIPTION", ("", {}))[0].strip())
        organizer = props.get("ORGANIZER", ("", {}))[0].strip()
        status = props.get("STATUS", ("", {}))[0].strip()
        rrule = props.get("RRULE", ("", {}))[0].strip()
        duration = props.get("DURATION", ("", {}))[0].strip()

        comp = IcsComponent(
            kind=kind,
            summary=summary,
            uid=uid,
            dtstart=dtstart_val.strip(),
            dtend=dtend_val.strip(),
            due=due_val,
            duration=duration,
            location=location,
            status=status,
            rrule=rrule,
            organizer=organizer,
            attendees=tuple(attendees),
            description=description,
            line_number=start_ln,
        )
        if kind == "VEVENT":
            result.events.append(comp)
            label = f"VEVENT at line {start_ln}" + (f" ({summary})" if summary else "")
            if not uid:
                result.findings.append(
                    IntegrityFinding(
                        code="ICS_VEVENT_MISSING_UID",
                        severity="error",
                        path=path,
                        location=f"line {start_ln}",
                        message=f"{label} is missing required RFC 5545 UID property.",
                        blocking=True,
                    )
                )
            if not dtstart_val.strip():
                result.findings.append(
                    IntegrityFinding(
                        code="ICS_VEVENT_MISSING_DTSTART",
                        severity="error",
                        path=path,
                        location=f"line {start_ln}",
                        message=f"{label} is missing required RFC 5545 DTSTART property.",
                        blocking=True,
                    )
                )
            elif dtend_val.strip() and _ics_dt_less_than(
                dtend_val, dtend_params, dtstart_val, dtstart_params
            ):
                result.findings.append(
                    IntegrityFinding(
                        code="ICS_VEVENT_END_BEFORE_START",
                        severity="error",
                        path=path,
                        location=f"line {start_ln}",
                        message=(
                            f"{label} has DTEND ({dtend_val.strip()}) earlier than "
                            f"DTSTART ({dtstart_val.strip()})."
                        ),
                        blocking=True,
                    )
                )
        else:
            result.todos.append(comp)

    for line_no, line in logical_lines:
        stripped = line.strip()
        if not stripped:
            continue
        parsed = _split_ics_content_line(stripped)
        if parsed is None:
            continue
        prop, params, value = parsed
        if prop == "BEGIN":
            comp_name = value.strip().upper()
            if comp_name == "VCALENDAR":
                saw_vcalendar = True
            stack.append((comp_name, line_no))
            if comp_name in ("VEVENT", "VTODO") and active_kind is None:
                active_kind = "VEVENT" if comp_name == "VEVENT" else "VTODO"
                active_line = line_no
                active_depth = len(stack)
                active_props = {}
                active_attendees = []
        elif prop == "END":
            comp_name = value.strip().upper()
            if not stack or stack[-1][0] != comp_name:
                if not unbalanced_reported:
                    expected = stack[-1][0] if stack else "none"
                    result.findings.append(
                        IntegrityFinding(
                            code="ICS_UNBALANCED_COMPONENT",
                            severity="error",
                            path=path,
                            location=f"line {line_no}",
                            message=(
                                f"Unmatched END:{comp_name} at line {line_no} "
                                f"(expected END:{expected})."
                            ),
                            blocking=True,
                        )
                    )
                    unbalanced_reported = True
                if stack and any(name == comp_name for name, _ in stack):
                    while stack and stack[-1][0] != comp_name:
                        stack.pop()
                    if stack:
                        stack.pop()
            else:
                if (
                    active_kind is not None
                    and len(stack) == active_depth
                    and comp_name == active_kind
                ):
                    _finalize_component(active_kind, active_line, active_props, active_attendees)
                    active_kind = None
                stack.pop()
        else:
            if len(stack) == 1 and stack[0][0] == "VCALENDAR":
                if prop == "PRODID" and not result.prodid:
                    result.prodid = value.strip()
                elif prop == "X-WR-CALNAME" and not result.calendar_name:
                    result.calendar_name = _unescape_ics_text(value.strip())
            elif active_kind is not None and len(stack) == active_depth:
                if prop == "ATTENDEE":
                    cn = params.get("CN", "").strip()
                    clean_val = value.strip()
                    active_attendees.append(f"{cn} <{clean_val}>" if cn else clean_val)
                elif prop not in active_props:
                    active_props[prop] = (value, params)

    if not saw_vcalendar:
        result.findings.append(
            IntegrityFinding(
                code="ICS_MISSING_VCALENDAR",
                severity="error",
                path=path,
                message="ICS file is missing BEGIN:VCALENDAR / END:VCALENDAR wrapper.",
                blocking=True,
            )
        )
    if stack:
        unclosed = ", ".join(f"{name} (line {ln})" for name, ln in stack)
        result.findings.append(
            IntegrityFinding(
                code="ICS_UNCLOSED_COMPONENT",
                severity="error",
                path=path,
                location=f"line {stack[-1][1]}",
                message=f"Unclosed ICS component(s): {unclosed}.",
                blocking=True,
            )
        )
    return result


# ---------------------------------------------------------------------------
# Fast text syntax validators (<2 ms)
# ---------------------------------------------------------------------------


def _count_preceding_backslashes(line: str, pos: int) -> int:
    count = 0
    idx = pos - 1
    while idx >= 0 and line[idx] == "\\":
        count += 1
        idx -= 1
    return count


def _check_tex_syntax(path_str: str, content: str) -> list[IntegrityFinding]:
    """Validate LaTeX ``\\begin``/``\\end`` and ``{}`` balance outside comments & verbatim."""
    findings: list[IntegrityFinding] = []
    env_stack: list[tuple[str, int]] = []
    brace_stack: list[int] = []
    in_verbatim_env: str | None = None
    unmatched_close_reported = False
    env_mismatch_reported = False

    lines = content.splitlines()
    for line_no, raw_line in enumerate(lines, start=1):
        i = 0
        n = len(raw_line)
        while i < n:
            if in_verbatim_env is not None:
                end_marker = f"\\end{{{in_verbatim_env}}}"
                pos = raw_line.find(end_marker, i)
                if pos == -1:
                    break
                in_verbatim_env = None
                i = pos + len(end_marker)
                continue

            ch = raw_line[i]
            # Unescaped '%' starts a comment to end-of-line.
            if ch == "%" and _count_preceding_backslashes(raw_line, i) % 2 == 0:
                break

            # Command starting with unescaped '\'.
            if ch == "\\":
                if i + 1 < n and raw_line[i + 1] in ("\\", "{", "}", "%"):
                    i += 2
                    continue
                # Inline \verb<delim>...<delim> or \verb*<delim>...<delim>.
                if raw_line.startswith("\\verb", i):
                    after = i + 5
                    if after < n and raw_line[after] == "*":
                        after += 1
                    if after < n and not raw_line[after].isalpha():
                        delim = raw_line[after]
                        close = raw_line.find(delim, after + 1)
                        i = (close + 1) if close != -1 else n
                        continue
                # \begin{env} or \end{env}
                env_match = re.match(r"\\(begin|end)\{([^{}]+)\}", raw_line[i:])
                if env_match is not None:
                    kind = env_match.group(1)
                    env_name = env_match.group(2).strip()
                    i += env_match.end()
                    if kind == "begin":
                        if env_name in _TEX_VERBATIM_ENVS:
                            in_verbatim_env = env_name
                        else:
                            env_stack.append((env_name, line_no))
                    else:
                        if not env_stack or env_stack[-1][0] != env_name:
                            if not env_mismatch_reported:
                                expected = env_stack[-1][0] if env_stack else "none"
                                findings.append(
                                    IntegrityFinding(
                                        code="TEX_UNBALANCED_ENV",
                                        severity="error",
                                        path=path_str,
                                        location=f"line {line_no}",
                                        message=(
                                            f"Unmatched \\end{{{env_name}}} at line {line_no} "
                                            f"(expected \\end{{{expected}}})."
                                        ),
                                        blocking=True,
                                    )
                                )
                                env_mismatch_reported = True
                            if env_stack and any(name == env_name for name, _ in env_stack):
                                while env_stack and env_stack[-1][0] != env_name:
                                    env_stack.pop()
                                if env_stack:
                                    env_stack.pop()
                        else:
                            env_stack.pop()
                    continue
                i += 1
                continue

            if ch == "{" and _count_preceding_backslashes(raw_line, i) % 2 == 0:
                brace_stack.append(line_no)
            elif ch == "}" and _count_preceding_backslashes(raw_line, i) % 2 == 0:
                if brace_stack:
                    brace_stack.pop()
                elif not unmatched_close_reported:
                    findings.append(
                        IntegrityFinding(
                            code="TEX_UNBALANCED_BRACES",
                            severity="error",
                            path=path_str,
                            location=f"line {line_no}",
                            message=f"Unmatched closing '}}' at line {line_no}.",
                            blocking=True,
                        )
                    )
                    unmatched_close_reported = True
            i += 1

    if in_verbatim_env is not None:
        findings.append(
            IntegrityFinding(
                code="TEX_UNBALANCED_ENV",
                severity="error",
                path=path_str,
                message=f"Unclosed verbatim environment '\\begin{{{in_verbatim_env}}}'.",
                blocking=True,
            )
        )
    if env_stack and not env_mismatch_reported:
        unclosed = ", ".join(f"\\begin{{{name}}} (line {ln})" for name, ln in env_stack[:3])
        findings.append(
            IntegrityFinding(
                code="TEX_UNBALANCED_ENV",
                severity="error",
                path=path_str,
                location=f"line {env_stack[-1][1]}",
                message=f"Unclosed LaTeX environment(s): {unclosed}.",
                blocking=True,
            )
        )
    if brace_stack and not unmatched_close_reported:
        findings.append(
            IntegrityFinding(
                code="TEX_UNBALANCED_BRACES",
                severity="error",
                path=path_str,
                location=f"line {brace_stack[-1]}",
                message=(
                    f"{len(brace_stack)} unclosed '{{' brace(s) "
                    f"(last opened at line {brace_stack[-1]})."
                ),
                blocking=True,
            )
        )
    return findings


_XML_NS_FILTER_PROP_RE = re.compile(r"^[a-z][a-z0-9_-]*:filter$")


def _collect_xml_filter_props(root: ET.Element) -> list[tuple[str, bool, set[str]]]:
    """Collect ``(filter_id, has_explicit_id, ns_filter_prop_names)`` for ``<filter>`` nodes."""
    rows: list[tuple[str, bool, set[str]]] = []
    for idx, elem in enumerate(root.iter(), start=1):
        if _local_name(elem.tag) != "filter":
            continue
        has_prop = False
        ns_keys: set[str] = set()
        for child in elem:
            if _local_name(child.tag) != "property":
                continue
            has_prop = True
            prop_name = (child.attrib.get("name") or "").strip()
            if prop_name and _XML_NS_FILTER_PROP_RE.match(prop_name) is not None:
                ns_keys.add(prop_name)
        if not has_prop:
            continue
        raw_id = (elem.attrib.get("id") or "").strip()
        rows.append((raw_id or f"index-{idx}", bool(raw_id), ns_keys))
    return rows


def _check_xml_sibling_filter_consistency(
    target: Path,
    root: ET.Element,
    *,
    backup_root: ET.Element | None = None,
) -> list[IntegrityFinding]:
    """Detect ``<filter>`` nodes omitting a namespaced ``*:filter`` property used by siblings.

    Purely generic, baseline-differential, strictly non-blocking (``blocking=False``)
    ``$0`` check. Fires only when ``>= 2`` ``<filter>`` elements carry ``<property>``
    children and a namespaced ``^[a-z][a-z0-9_-]*:filter$`` key is established either
    by sibling majority (``>= max(1, (N + 1) // 2)``) or by 100% of baseline ``<filter>``
    elements. Pre-existing ``<filter>`` IDs that already lacked the key in
    ``backup_root`` are subtracted cleanly.
    """
    filters = _collect_xml_filter_props(root)
    if len(filters) < 2:
        return []

    key_counts: Counter[str] = Counter()
    for _fid, _has_id, ns_keys in filters:
        for k in ns_keys:
            key_counts[k] += 1
    if not key_counts:
        return []

    baseline_filters = _collect_xml_filter_props(backup_root) if backup_root is not None else []
    baseline_key_counts: Counter[str] = Counter()
    for _bfid, _bhas_id, bkeys in baseline_filters:
        for k in bkeys:
            baseline_key_counts[k] += 1

    majority_threshold = max(1, (len(filters) + 1) // 2)
    candidate_keys = sorted(
        k
        for k, count in key_counts.items()
        if count >= majority_threshold
        or (len(baseline_filters) >= 1 and baseline_key_counts.get(k, 0) == len(baseline_filters))
    )
    if not candidate_keys:
        return []

    findings: list[IntegrityFinding] = []
    for key in candidate_keys:
        baseline_missing_ids = {
            bfid for bfid, bhas_id, bkeys in baseline_filters if bhas_id and key not in bkeys
        }
        missing = [
            fid
            for fid, has_id, ns_keys in filters
            if key not in ns_keys and not (has_id and fid in baseline_missing_ids)
        ]
        if not missing:
            continue
        shown = ", ".join(f"'{m}'" for m in missing[:MAX_FINDING_SAMPLES])
        extra = (
            f" (+{len(missing) - MAX_FINDING_SAMPLES} more)"
            if len(missing) > MAX_FINDING_SAMPLES
            else ""
        )
        findings.append(
            IntegrityFinding(
                code="XML_SIBLING_FILTER_PROPERTY_MISSING",
                severity="warning",
                path=str(target),
                location=f"filter '{missing[0]}'",
                message=(
                    f"{len(missing)} <filter> element(s) ({shown}{extra}) omit sibling "
                    f"property '{key}' declared on {key_counts[key]}/{len(filters)} "
                    "<filter> elements."
                ),
                remediation_hint=(  # i18n: ignore model-facing prompt
                    f'Inspect filter(s) {shown} and add <property name="{key}"> if the '
                    "host application requires it to recognize the filter."
                ),
                blocking=False,
                affected_count=len(missing),
            )
        )
    return findings


def check_text_syntax(
    path: Path | str,
    content: str,
    *,
    max_bytes: int = DEFAULT_MAX_TEXT_BYTES,
    backup_path: Path | None = None,
) -> list[IntegrityFinding]:
    """Fast (<2 ms) deterministic syntax validator for structured text artifacts.

    Validates ``.py``, ``.json``, ``.xml``/``.svg``/``.mlt``/``.kdenlive``, ``.ics``,
    and ``.tex``. Files exceeding ``max_bytes`` are skipped cleanly.
    """
    path_obj = Path(path)
    path_str = str(path_obj)
    suffix = path_obj.suffix.lower()
    if suffix not in TEXT_SYNTAX_EXTENSIONS:
        return []
    if len(content) > max_bytes or len(content.encode("utf-8", errors="ignore")) > max_bytes:
        return []

    if suffix == ".py":
        try:
            ast.parse(content, filename=path_str)
        except (SyntaxError, ValueError) as exc:
            lineno = getattr(exc, "lineno", None)
            offset = getattr(exc, "offset", None)
            loc = f"line {lineno}" + (f", col {offset}" if offset else "") if lineno else ""
            msg = getattr(exc, "msg", None) or str(exc)
            return [
                IntegrityFinding(
                    code="PY_SYNTAX_ERROR",
                    severity="error",
                    path=path_str,
                    location=loc,
                    message=f"Python syntax error: {msg}",
                    blocking=True,
                )
            ]
        return []

    if suffix == ".json":
        try:
            json.loads(content)
        except json.JSONDecodeError as exc:
            return [
                IntegrityFinding(
                    code="JSON_SYNTAX_ERROR",
                    severity="error",
                    path=path_str,
                    location=f"line {exc.lineno}, col {exc.colno}",
                    message=f"Invalid JSON: {exc.msg}",
                    blocking=True,
                )
            ]
        return []

    if suffix in XML_SYNTAX_EXTENSIONS:
        raw = content.encode("utf-8")
        try:
            root = safe_parse_xml_bytes(raw, context=path_obj.name)
        except OoxmlSafetyError as exc:
            return [
                IntegrityFinding(
                    code="XML_FORBIDDEN_ENTITY",
                    severity="error",
                    path=path_str,
                    message=str(exc),
                    blocking=True,
                )
            ]
        except ET.ParseError as exc:
            pos = getattr(exc, "position", None)
            loc = f"line {pos[0]}, col {pos[1]}" if isinstance(pos, tuple) and len(pos) == 2 else ""
            return [
                IntegrityFinding(
                    code="XML_SYNTAX_ERROR",
                    severity="error",
                    path=path_str,
                    location=loc,
                    message=f"Malformed XML ({suffix}): {exc}",
                    blocking=True,
                )
            ]
        if suffix in (".xml", ".mlt", ".kdenlive") and b"<filter" in raw.lower():
            backup_root: ET.Element | None = None
            if backup_path is not None and backup_path.is_file():
                try:
                    bst = backup_path.stat()
                    if 0 < bst.st_size <= max_bytes:
                        backup_root = safe_parse_xml_bytes(
                            backup_path.read_bytes(), context=backup_path.name
                        )
                except (OSError, ET.ParseError, ValueError):
                    backup_root = None
            return _check_xml_sibling_filter_consistency(path_obj, root, backup_root=backup_root)
        return []

    if suffix == ".ics":
        return inspect_ics(content, path=path_str).findings

    if suffix == ".tex":
        return _check_tex_syntax(path_str, content)

    return []


# ---------------------------------------------------------------------------
# PDF and Markdown validators
# ---------------------------------------------------------------------------


def _check_pdf_integrity(path: Path, *, max_file_bytes: int) -> list[IntegrityFinding]:
    path_str = str(path)
    try:
        st = path.stat()
    except OSError as exc:
        return [
            IntegrityFinding(
                code="PDF_UNREADABLE",
                severity="error",
                path=path_str,
                message=f"Cannot read PDF: {exc}",
                blocking=True,
            )
        ]

    if st.st_size <= 0:
        return [
            IntegrityFinding(
                code="PDF_EMPTY",
                severity="error",
                path=path_str,
                message="PDF file is empty (0 bytes).",
                blocking=True,
            )
        ]
    if st.st_size > max_file_bytes:
        return []

    try:
        raw = path.read_bytes()
    except OSError as exc:
        return [
            IntegrityFinding(
                code="PDF_UNREADABLE",
                severity="error",
                path=path_str,
                message=f"Cannot read PDF bytes: {exc}",
                blocking=True,
            )
        ]

    if not raw.startswith(b"%PDF-"):
        return [
            IntegrityFinding(
                code="PDF_INVALID_MAGIC",
                severity="error",
                path=path_str,
                message="File does not start with '%PDF-' header magic.",
                blocking=True,
            )
        ]

    count = pdf_page_count(raw)
    if count is not None:
        if count <= 0:
            return [
                IntegrityFinding(
                    code="PDF_ZERO_PAGES",
                    severity="error",
                    path=path_str,
                    message="PDF has 0 pages.",
                    blocking=True,
                )
            ]
        return []

    # ``pdf_page_count`` returns None on both encrypted and corrupt PDFs.
    # Distinguish encrypted PDFs gracefully so password-protected inputs never false-fail.
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw), strict=False)
        if reader.is_encrypted:
            return []
        if len(reader.pages) <= 0:
            return [
                IntegrityFinding(
                    code="PDF_ZERO_PAGES",
                    severity="error",
                    path=path_str,
                    message="PDF has 0 pages.",
                    blocking=True,
                )
            ]
        return []
    except Exception as exc:  # noqa: BLE001 — corrupt PDFs raise diverse pypdf/zlib errors
        return [
            IntegrityFinding(
                code="PDF_CORRUPT",
                severity="error",
                path=path_str,
                message=f"PDF is corrupt or unreadable: {exc}",
                blocking=True,
            )
        ]


def _check_markdown_audit_checklist(path_str: str, content: str) -> list[IntegrityFinding]:
    """Flag unchecked ``- [ ]`` items ONLY when the same file uses ``- [p]``/``- [f]`` markers."""
    # Ordinary ``[x]``/``[ ]`` roadmaps and TODO lists are NEVER flagged.
    open_fence: str | None = None
    has_audit_marker = False
    unchecked: list[str] = []

    for line_no, line in enumerate(content.splitlines(), start=1):
        fence_match = _MD_FENCE_RE.match(line)
        if fence_match is not None:
            delim = fence_match.group("fence")
            if open_fence is None:
                open_fence = delim
                continue
            if (
                delim[0] == open_fence[0]
                and len(delim) >= len(open_fence)
                and not fence_match.group("info").strip()
            ):
                open_fence = None
                continue
        if open_fence is not None:
            continue

        if _MD_AUDIT_MARKER_RE.match(line):
            has_audit_marker = True
            continue
        unchecked_match = _MD_UNCHECKED_ITEM_RE.match(line)
        if unchecked_match is not None:
            snippet = (unchecked_match.group(1) or "").strip()[:60]
            unchecked.append(  # i18n: ignore model-facing prompt
                f"line {line_no}: {snippet}" if snippet else f"line {line_no}"
            )

    if not has_audit_marker or not unchecked:
        return []
    samples = unchecked[:MAX_FINDING_SAMPLES]
    return [
        IntegrityFinding(
            code="MD_UNCHECKED_AUDIT_ITEMS",
            severity="error",
            path=path_str,
            location="; ".join(samples),
            message=(
                f"Audit checklist uses [p]/[f] markers but still has {len(unchecked)} "
                f"unchecked '- [ ]' item(s): {'; '.join(samples)}."
            ),
            remediation_hint="Mark each remaining audit checklist item as [p] or [f].",
            blocking=True,
        )
    ]


# ---------------------------------------------------------------------------
# Deterministic MLT, CSV/TSV, SQLite, and uncommitted-scratchpad checks
# ---------------------------------------------------------------------------

_MLT_MAX_BYTES = 16 * 1024 * 1024
_MLT_GENERATOR_SERVICES: frozenset[str] = frozenset(
    {
        "color",
        "colour",
        "noise",
        "count",
        "qtext",
        "kdenlivetitle",
        "tone",
        "xml",
        "xml-string",
        "black",
        "blank",
        "blipflash",
        "pgm",
    }
)
_MLT_TIMEWARP_PREFIX_RE = re.compile(r"^timewarp:[^:]+:", re.IGNORECASE)
_MLT_TIMEWARP_SPEED_RE = re.compile(r"^-?\d+(?:\.\d+)?:")
_MLT_MUTE_REQUEST_RE = re.compile(
    r"\b(?:mute|muted|remove\s+audio|no\s+audio|silent|"
    r"strip\s+audio|without\s+audio|drop\s+audio)\b",
    re.IGNORECASE,
)

_CSV_MAX_BYTES = 2 * 1024 * 1024
_CSV_MAX_ROWS = 10_000

_SQLITE_MAX_BYTES = 100 * 1024 * 1024
_SQLITE_HEADER = b"SQLite format 3\x00"

_DELIVERABLE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".xlsx",
        ".xlsm",
        ".pptx",
        ".docx",
        ".pdf",
        ".mlt",
        ".csv",
        ".tex",
        ".png",
        ".jpg",
        ".jpeg",
        ".svg",
        ".blend",
        ".sqlite",
        ".sqlite3",
        ".db",
    }
)
_SCRATCH_EXCLUDED_EXTS: frozenset[str] = frozenset({".py", ".sh", ".log", ".txt"})
_SCRATCH_EXCLUDED_STEM_RE = re.compile(
    r"^(?:before_|orig_|stage|tmp|temp|preview|render|test_|debug_)"
    r"|(?:_backup|_orig|_original|_before)$",
    re.IGNORECASE,
)
_SCRATCH_REPAIRED_PREFIX_RE = re.compile(
    r"^(?:repaired|fixed|updated|final|patched)[_-]?(.*)$",
    re.IGNORECASE,
)
_SCRATCH_REPAIRED_SUFFIX_RE = re.compile(
    r"^(.*?)[_-]?(?:repaired|fixed|updated|final|patched)$",
    re.IGNORECASE,
)
_SCRATCH_GENERIC_REPAIRED_STEMS: frozenset[str] = frozenset({"repaired", "fixed", "final"})
_INTENTIONALLY_SEPARATE_SCRATCH_RE = re.compile(
    r"\b(?:intentionally\s+(?:left|kept)|kept\s+separate|separate\s+scratch\s+copy"
    r"|left\s+in\s+scratchpad\s+intentionally)\b",
    re.IGNORECASE,
)
_SCRATCH_HASH_MAX_BYTES = 50 * 1024 * 1024


def _mlt_producer_properties(elem: ET.Element) -> dict[str, str]:
    props: dict[str, str] = {}
    for child in elem:
        if _local_name(child.tag) == "property":
            name = (child.attrib.get("name") or "").strip()
            if name:
                props[name] = (child.text or "").strip()
    return props


def _mlt_is_synthetic_producer(elem: ET.Element, props: Mapping[str, str]) -> bool:
    prod_id = (elem.attrib.get("id") or "").strip().lower()
    service = props.get("mlt_service", "").strip().lower()
    resource = props.get("resource", "").strip()
    if prod_id in ("black", "background"):
        return True
    if service in _MLT_GENERATOR_SERVICES or service.startswith("frei0r."):
        return True
    if resource.upper() == "BLACK" or resource in ("0", "<tractor>", "<playlist>", "<producer>"):
        return True
    if resource.startswith(("color:", "#", "0x", "<", "http://", "https://", "rtsp://", "rtmp://")):
        return True
    return False


def _count_mlt_unmuted_audio_tracks(root: ET.Element) -> int:
    """Count non-synthetic ``<track>`` elements that do not mute audio."""
    synthetic_ids: set[str] = set()
    for elem in root.iter():
        tag = _local_name(elem.tag)
        if tag in ("producer", "chain"):
            prod_id = (elem.attrib.get("id") or "").strip()
            if prod_id and _mlt_is_synthetic_producer(elem, _mlt_producer_properties(elem)):
                synthetic_ids.add(prod_id)
    count = 0
    for elem in root.iter():
        if _local_name(elem.tag) != "track":
            continue
        hide = (elem.attrib.get("hide") or "").strip().lower()
        if hide in ("audio", "both"):
            continue
        producer_ref = (elem.attrib.get("producer") or "").strip()
        if producer_ref.lower() in ("black", "background") or producer_ref in synthetic_ids:
            continue
        count += 1
    return count


_MLT_CLOCK_TIMECODE_RE = re.compile(r"^(?:(?P<h>\d+):)?(?P<m>\d{1,2}):(?P<s>\d{1,2}(?:[.,]\d+)?)$")
_MLT_FRAME_INT_RE = re.compile(r"^-?\d+$")
_MLT_SYNTHETIC_PRODUCER_IDS: frozenset[str] = frozenset({"black", "background", "bg"})
_MLT_TIMELINE_MARKER_PROP = "shotcut"
_MLT_TRACK_TYPE_PROPS: frozenset[str] = frozenset(
    {"shotcut:video", "shotcut:trackVideo", "shotcut:audio", "shotcut:trackAudio"}
)
_MLT_BACKGROUND_PLAYLIST_IDS: frozenset[str] = frozenset({"background", "black", "bg", "main_bin"})


def _parse_mlt_timecode(raw: str) -> tuple[str, float]:
    """Classify an MLT ``in``/``out`` attribute as clock seconds, frame int, or invalid."""
    val = raw.strip()
    if _MLT_FRAME_INT_RE.match(val):
        return "frames", float(int(val))
    m = _MLT_CLOCK_TIMECODE_RE.match(val)
    if m is not None:
        hours = int(m.group("h") or 0)
        minutes = int(m.group("m"))
        seconds = float(m.group("s").replace(",", "."))
        return "clock", hours * 3600.0 + minutes * 60.0 + seconds
    return "invalid", 0.0


def _check_mlt_integrity(
    target: Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    request_text: str = "",
    backup_path: Path | None = None,
) -> list[IntegrityFinding]:
    """Validate an MLT/Shotcut XML project for corrupt XML, broken media paths,
    and accidentally dropped audio tracks (pure stdlib, <= 16 MiB)."""
    limit = min(max_file_bytes, _MLT_MAX_BYTES)
    try:
        st = target.stat()
    except OSError:
        return []
    if st.st_size <= 0 or st.st_size > limit:
        return []
    try:
        raw = target.read_bytes()
    except OSError as exc:
        return [
            IntegrityFinding(
                code="MLT_CORRUPT_XML",
                severity="error",
                path=str(target),
                message=f"Cannot read MLT project: {exc}",
                blocking=True,
            )
        ]
    try:
        root = safe_parse_xml_bytes(raw, context=target.name)
    except (ET.ParseError, ValueError) as exc:
        return [
            IntegrityFinding(
                code="MLT_CORRUPT_XML",
                severity="error",
                path=str(target),
                message=f"MLT project XML is malformed: {exc}",
                remediation_hint="Repair the XML syntax and re-verify the .mlt project.",
                blocking=True,
            )
        ]

    findings: list[IntegrityFinding] = []
    mlt_root_attr = (root.attrib.get("root") or "").strip()
    base_dir = target.parent
    if mlt_root_attr:
        cand_root = Path(mlt_root_attr).expanduser()
        if cand_root.is_absolute():
            base_dir = cand_root

    broken_samples: list[str] = []
    for elem in root.iter():
        tag = _local_name(elem.tag)
        if tag not in ("producer", "chain"):
            continue
        props = _mlt_producer_properties(elem)
        service = props.get("mlt_service", "").strip().lower()
        resource = props.get("resource", "").strip()
        warp_resource = props.get("warp_resource", "").strip() if service == "timewarp" else ""
        if not resource and not warp_resource:
            continue
        if service in _MLT_GENERATOR_SERVICES or service.startswith("frei0r."):
            continue
        if service == "loader" and resource.startswith(("http://", "https://")):
            continue
        if resource.upper() == "BLACK" or resource.startswith(
            ("http://", "https://", "rtsp://", "rtmp://", "file://", "#", "0x", "<", "color:")
        ):
            continue
        if resource == "0":
            continue
        cleaned = resource
        if service == "timewarp":
            # Native Shotcut timewarp producers store ``<speed>:<path>`` in
            # ``resource`` and optionally the bare path in ``warp_resource``.
            if warp_resource:
                cleaned = warp_resource
            else:
                cleaned = _MLT_TIMEWARP_PREFIX_RE.sub("", cleaned).strip()
                cleaned = _MLT_TIMEWARP_SPEED_RE.sub("", cleaned).strip()
        for prefix in ("avformat-novalidate:", "avformat:", "framebuffer:"):
            if cleaned.lower().startswith(prefix):
                cleaned = cleaned[len(prefix) :].strip()
        cleaned = _MLT_TIMEWARP_PREFIX_RE.sub("", cleaned).strip()
        if (
            not cleaned
            or cleaned.upper() == "BLACK"
            or cleaned.startswith(
                ("http://", "https://", "rtsp://", "rtmp://", "file://", "#", "0x", "<", "color:")
            )
        ):
            continue

        res_path = Path(cleaned).expanduser()
        if res_path.is_absolute():
            exists = res_path.exists()
            resolved_display = str(res_path)
        else:
            primary = base_dir / res_path
            fallback = target.parent / res_path
            exists = primary.exists() or fallback.exists()
            resolved_display = str(primary)
        if not exists:
            prod_id = (elem.attrib.get("id") or "unknown").strip()
            broken_samples.append(f"{tag} '{prod_id}' -> {resolved_display}")

    if broken_samples:
        shown = "; ".join(broken_samples[:MAX_FINDING_SAMPLES])
        extra = (
            f" (+{len(broken_samples) - MAX_FINDING_SAMPLES} more)"
            if len(broken_samples) > MAX_FINDING_SAMPLES
            else ""
        )
        findings.append(
            IntegrityFinding(
                code="MLT_BROKEN_RESOURCE",
                severity="error",
                path=str(target),
                location=broken_samples[0].split(" -> ", 1)[0],
                message=f"MLT project references missing media resource(s): {shown}{extra}.",
                remediation_hint=(
                    'Update each producer/chain <property name="resource"> to an existing '
                    "file path on disk and re-verify the .mlt project."
                ),
                blocking=True,
            )
        )

    # Generic MLT structural checks: timeline presence, producer-reference
    # integrity, and in/out timecode consistency.
    declared_ids: set[str] = set()
    has_timeline_ref = False
    dangling_refs: list[str] = []
    timecode_issues: list[str] = []
    entry_tc_kinds: set[str] = set()

    for elem in root.iter():
        tag = _local_name(elem.tag)
        if tag in ("producer", "chain", "playlist", "tractor", "multitrack"):
            eid = (elem.attrib.get("id") or "").strip()
            if eid:
                declared_ids.add(eid)

    for elem in root.iter():
        tag = _local_name(elem.tag)
        if tag == "playlist":
            for child in elem:
                if _local_name(child.tag) == "entry":
                    has_timeline_ref = True
                    pref = (child.attrib.get("producer") or "").strip()
                    if (
                        pref
                        and pref not in declared_ids
                        and pref.lower() not in _MLT_SYNTHETIC_PRODUCER_IDS
                    ):
                        dangling_refs.append(f"entry producer='{pref}'")
        elif tag == "tractor":
            for sub in elem.iter():
                if _local_name(sub.tag) == "track":
                    has_timeline_ref = True
                    pref = (sub.attrib.get("producer") or "").strip()
                    if (
                        pref
                        and pref not in declared_ids
                        and pref.lower() not in _MLT_SYNTHETIC_PRODUCER_IDS
                    ):
                        dangling_refs.append(f"track producer='{pref}'")

        if tag in ("entry", "producer", "chain"):
            raw_in = (elem.attrib.get("in") or "").strip()
            raw_out = (elem.attrib.get("out") or "").strip()
            in_parsed = _parse_mlt_timecode(raw_in) if raw_in else None
            out_parsed = _parse_mlt_timecode(raw_out) if raw_out else None
            elem_label = (elem.attrib.get("id") or elem.attrib.get("producer") or tag).strip()
            if in_parsed is not None and (in_parsed[0] == "invalid" or in_parsed[1] < 0):
                timecode_issues.append(f"{tag} '{elem_label}' invalid in='{raw_in}'")
            if out_parsed is not None and (out_parsed[0] == "invalid" or out_parsed[1] < 0):
                timecode_issues.append(f"{tag} '{elem_label}' invalid out='{raw_out}'")
            if (
                in_parsed is not None
                and out_parsed is not None
                and in_parsed[0] != "invalid"
                and out_parsed[0] != "invalid"
            ):
                if in_parsed[0] != out_parsed[0]:
                    timecode_issues.append(
                        f"{tag} '{elem_label}' mixes timecode formats "
                        f"(in='{raw_in}' vs out='{raw_out}')"
                    )
                elif out_parsed[1] < in_parsed[1]:
                    timecode_issues.append(
                        f"{tag} '{elem_label}' inverted bounds (in='{raw_in}' > out='{raw_out}')"
                    )
            if tag == "entry":
                for parsed in (in_parsed, out_parsed):
                    if parsed is None or parsed[0] == "invalid":
                        continue
                    if parsed[0] == "clock" or (parsed[0] == "frames" and parsed[1] > 0):
                        entry_tc_kinds.add(parsed[0])

    if len(entry_tc_kinds) > 1:
        timecode_issues.append("timeline entries mix clock and frame-count in/out encodings")

    if not has_timeline_ref:
        findings.append(
            IntegrityFinding(
                code="MLT_MISSING_TIMELINE",
                severity="error",
                path=str(target),
                location="mlt",
                message=(
                    "MLT project declares no <playlist> entries or <tractor> tracks "
                    "(empty/unplayable timeline)."
                ),
                remediation_hint=(
                    "Ensure the .mlt file contains at least one <playlist>/<entry> or "
                    "<tractor>/<track> referencing valid declared producers."
                ),
                blocking=True,
            )
        )

    if dangling_refs:
        shown_refs = "; ".join(dangling_refs[:MAX_FINDING_SAMPLES])
        extra_refs = (
            f" (+{len(dangling_refs) - MAX_FINDING_SAMPLES} more)"
            if len(dangling_refs) > MAX_FINDING_SAMPLES
            else ""
        )
        findings.append(
            IntegrityFinding(
                code="MLT_DANGLING_PRODUCER_REF",
                severity="error",
                path=str(target),
                location=dangling_refs[0],
                message=(
                    f"MLT timeline references undeclared producer/playlist ID(s): "
                    f"{shown_refs}{extra_refs}."
                ),
                remediation_hint=(
                    "Ensure every <entry producer=...> and <track producer=...> matches a "
                    "declared <producer>, <chain>, <playlist>, or <tractor> id."
                ),
                blocking=True,
                affected_count=len(dangling_refs),
            )
        )

    if timecode_issues:
        shown_tc = "; ".join(timecode_issues[:MAX_FINDING_SAMPLES])
        extra_tc = (
            f" (+{len(timecode_issues) - MAX_FINDING_SAMPLES} more)"
            if len(timecode_issues) > MAX_FINDING_SAMPLES
            else ""
        )
        findings.append(
            IntegrityFinding(
                code="MLT_INCONSISTENT_TIMECODE_ATTR",
                severity="error",
                path=str(target),
                location=timecode_issues[0],
                message=(
                    f"MLT project has invalid or inconsistent in/out timecodes: "
                    f"{shown_tc}{extra_tc}."
                ),
                remediation_hint=(
                    "Use consistent non-negative in/out timecodes with out >= in across "
                    "producers and timeline entries."
                ),
                blocking=True,
                affected_count=len(timecode_issues),
            )
        )

    pre_root: ET.Element | None = None
    if backup_path is not None and backup_path.is_file():
        try:
            pre_st = backup_path.stat()
            if 0 < pre_st.st_size <= limit:
                pre_root = safe_parse_xml_bytes(backup_path.read_bytes(), context=backup_path.name)
        except (OSError, ET.ParseError, ValueError):
            pre_root = None

    if pre_root is not None and _MLT_MUTE_REQUEST_RE.search(request_text or "") is None:
        pre_audio = _count_mlt_unmuted_audio_tracks(pre_root)
        post_audio = _count_mlt_unmuted_audio_tracks(root)
        if pre_audio >= 1 and post_audio == 0:
            findings.append(
                IntegrityFinding(
                    code="MLT_MISSING_AUDIO_TRACK",
                    severity="error",
                    path=str(target),
                    location="tractor",
                    message=(
                        f"MLT project lost all unmuted audio tracks "
                        f"(before: {pre_audio}, after: 0) "
                        "without a mute/strip-audio request."
                    ),
                    remediation_hint=(
                        "Restore the audio track(s) (ensure tracks are not hidden with "
                        'hide="audio"/"both") and re-verify the .mlt project.'
                    ),
                    blocking=True,
                )
            )

    # Marked timeline track & producer-bound schema validation: runs ONLY when
    # the MLT document carries native timeline marker properties so unmarked
    # generic MLT fixtures produce zero false positives.
    has_timeline_marker = any(
        _local_name(p.tag) == "property"
        and (
            (
                (p.attrib.get("name") or "").strip() == _MLT_TIMELINE_MARKER_PROP
                and (p.text or "").strip().lower() in {"1", "true"}
            )
            or (p.attrib.get("name") or "").strip().startswith("shotcut:")
        )
        for p in root.iter()
    )
    if has_timeline_marker:
        schema_issues: list[str] = []
        playlist_by_id: dict[str, ET.Element] = {}
        track_producers: list[str] = []
        seen_track_producers: set[str] = set()
        for elem in root.iter():
            tag = _local_name(elem.tag)
            if tag == "playlist":
                pl_id = (elem.attrib.get("id") or "").strip()
                if pl_id:
                    playlist_by_id[pl_id] = elem
            elif tag == "tractor":
                for sub in elem.iter():
                    if _local_name(sub.tag) == "track":
                        pref = (sub.attrib.get("producer") or "").strip()
                        if pref and pref not in seen_track_producers:
                            seen_track_producers.add(pref)
                            track_producers.append(pref)

        for pid in track_producers:
            if pid.lower() in _MLT_BACKGROUND_PLAYLIST_IDS or pid not in playlist_by_id:
                continue
            pl_elem = playlist_by_id[pid]
            has_entry = any(_local_name(ch.tag) == "entry" for ch in pl_elem)
            if not has_entry:
                continue
            pl_props = _mlt_producer_properties(pl_elem)
            if not any(k in pl_props for k in _MLT_TRACK_TYPE_PROPS):
                schema_issues.append(f"playlist '{pid}' missing video/audio track-type property")

        # Flag <producer> declaring out="..." without in="..." (valid marked MLT
        # projects require explicit in="..." on <producer> elements). Do NOT flag
        # omitted in="..." on <chain> (native MLT 7+ serializers default omitted
        # <chain> in-point to 0), but still require valid non-negative out="..."
        # and reject malformed/negative in/out or in >= out when in IS present.
        for elem in root.iter():
            tag = _local_name(elem.tag)
            if tag == "producer":
                raw_out = (elem.attrib.get("out") or "").strip()
                raw_in = (elem.attrib.get("in") or "").strip()
                if raw_out and not raw_in:
                    prod_id = (elem.attrib.get("id") or "unknown").strip()
                    schema_issues.append(
                        f"{tag} '{prod_id}' declares out='{raw_out}' without in='...'"
                    )
            elif tag == "chain":
                chain_id = (elem.attrib.get("id") or "unknown").strip()
                raw_out = (elem.attrib.get("out") or "").strip()
                raw_in = (elem.attrib.get("in") or "").strip()
                out_parsed = _parse_mlt_timecode(raw_out) if raw_out else None
                in_parsed = _parse_mlt_timecode(raw_in) if raw_in else None
                if not raw_out:
                    schema_issues.append(f"chain '{chain_id}' missing required out='...'")
                elif out_parsed is None or out_parsed[0] == "invalid" or out_parsed[1] < 0:
                    schema_issues.append(f"chain '{chain_id}' declares invalid out='{raw_out}'")
                if raw_in:
                    if in_parsed is None or in_parsed[0] == "invalid" or in_parsed[1] < 0:
                        schema_issues.append(f"chain '{chain_id}' declares invalid in='{raw_in}'")
                    elif (
                        out_parsed is not None
                        and out_parsed[0] != "invalid"
                        and in_parsed[0] == out_parsed[0]
                        and in_parsed[1] >= out_parsed[1]
                    ):
                        schema_issues.append(
                            f"chain '{chain_id}' has non-positive bounds "
                            f"(in='{raw_in}' >= out='{raw_out}')"
                        )

        if schema_issues:
            shown_schema = "; ".join(schema_issues[:MAX_FINDING_SAMPLES])
            extra_schema = (
                f" (+{len(schema_issues) - MAX_FINDING_SAMPLES} more)"
                if len(schema_issues) > MAX_FINDING_SAMPLES
                else ""
            )
            findings.append(
                IntegrityFinding(
                    code="MLT_INVALID_TRACK_SCHEMA",
                    severity="error",
                    path=str(target),
                    location=schema_issues[0],
                    message=(
                        f"MLT timeline project has invalid track/producer schema: "
                        f"{shown_schema}{extra_schema}."
                    ),
                    remediation_hint=(
                        "Preserve standard MLT video/audio track metadata properties on every "
                        'non-background timeline <playlist> track, declare explicit in="..." '
                        'alongside out="..." on <producer> elements, and declare valid out="..." '
                        "bounds (with in < out when in is set) on every <chain> element."
                    ),
                    blocking=True,
                    affected_count=len(schema_issues),
                )
            )

    findings.extend(_check_xml_sibling_filter_consistency(target, root, backup_root=pre_root))
    return findings


def _check_csv_integrity(
    target: Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> list[IntegrityFinding]:
    """Check ``.csv`` / ``.tsv`` files for ragged rows (0% FP on multi-section
    reports, comment preambles, or metadata banners; bounded <= 2 MiB / 10k rows)."""
    limit = min(max_file_bytes, _CSV_MAX_BYTES)
    try:
        st = target.stat()
    except OSError:
        return []
    if st.st_size <= 0 or st.st_size > limit:
        return []
    try:
        text = target.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return []
    if not text.strip():
        return []

    delimiter = "\t" if target.suffix.lower() == ".tsv" else ","
    # Skip files starting with a comment/metadata preamble line.
    first_nonempty_line = ""
    for line in text.splitlines():
        if line.strip():
            first_nonempty_line = line
            break
    if not first_nonempty_line or first_nonempty_line.lstrip().startswith("#"):
        return []

    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    header_cols: int | None = None
    non_empty_rows = 0
    saw_blank_after_header = False
    offending: list[tuple[int, int]] = []
    try:
        for row_num, row in enumerate(reader, start=1):
            if row_num > _CSV_MAX_ROWS:
                break
            is_blank = not row or all(not cell.strip() for cell in row)
            if is_blank:
                if header_cols is not None:
                    saw_blank_after_header = True
                continue
            if header_cols is None:
                if len(row) < 2:
                    # Single-column file or key:value / title banner preamble.
                    return []
                header_cols = len(row)
                non_empty_rows = 1
                continue
            non_empty_rows += 1
            if saw_blank_after_header and len(row) != header_cols:
                # Blank-line-separated multi-section report table — skip cleanly.
                return []
            saw_blank_after_header = False
            if len(row) != header_cols:
                offending.append((row_num, len(row)))
    except csv.Error:
        return []

    if header_cols is None or header_cols < 2 or non_empty_rows < 2 or not offending:
        return []

    sample_text = ", ".join(f"row {r} ({w} cols)" for r, w in offending[:3])
    extra = f" (+{len(offending) - 3} more)" if len(offending) > 3 else ""
    return [
        IntegrityFinding(
            code="CSV_RAGGED_ROWS",
            severity="error",
            path=str(target),
            location=f"row {offending[0][0]}",
            message=(
                f"Tabular file has inconsistent column widths: header has {header_cols} columns, "
                f"but {len(offending)} row(s) differ ({sample_text}{extra})."
            ),
            remediation_hint=(
                "Quote fields containing delimiters/newlines properly or fix missing/extra "
                "columns so every data row matches the header width."
            ),
            blocking=True,
        )
    ]


def _check_sqlite_integrity(
    target: Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> list[IntegrityFinding]:
    """Validate SQLite databases strictly read-only (``?mode=ro&immutable=1`` +
    ``PRAGMA quick_check(1)``) with zero WAL/SHM creation and zero FP on non-SQLite ``.db``."""
    limit = min(max_file_bytes, _SQLITE_MAX_BYTES)
    try:
        st = target.stat()
    except OSError:
        return []
    if st.st_size < len(_SQLITE_HEADER) or st.st_size > limit:
        return []
    try:
        with target.open("rb") as fh:
            header = fh.read(len(_SQLITE_HEADER))
    except OSError:
        return []
    if header != _SQLITE_HEADER:
        return []

    resolved = target.resolve()
    quoted = urllib.parse.quote(resolved.as_posix(), safe="/:")
    uri = f"file:{quoted}?mode=ro&immutable=1"
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=1.0)
        rows = conn.execute("PRAGMA quick_check(1)").fetchall()
        if rows != [("ok",)]:
            detail = str(rows[0][0]) if rows and rows[0] else "quick_check failed"
            return [
                IntegrityFinding(
                    code="SQLITE_CORRUPT",
                    severity="error",
                    path=str(target),
                    location="PRAGMA quick_check(1)",
                    message=f"SQLite database failed integrity check: {detail}.",
                    remediation_hint=(
                        "Rebuild or restore the SQLite database and re-run PRAGMA quick_check."
                    ),
                    blocking=True,
                )
            ]
    except sqlite3.DatabaseError as exc:
        return [
            IntegrityFinding(
                code="SQLITE_CORRUPT",
                severity="error",
                path=str(target),
                location="PRAGMA quick_check(1)",
                message=f"SQLite database is corrupt or unreadable: {exc}.",
                remediation_hint=(
                    "Rebuild or restore the SQLite database and re-run PRAGMA quick_check."
                ),
                blocking=True,
            )
        ]
    except sqlite3.Error:
        return []
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass
    return []


def _sha256_bounded(path: Path, *, max_bytes: int = _SCRATCH_HASH_MAX_BYTES) -> str | None:
    try:
        st = path.stat()
        if st.st_size <= 0 or st.st_size > max_bytes:
            return None
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _is_scratch_candidate_excluded(path: Path) -> bool:
    if path.suffix.lower() in _SCRATCH_EXCLUDED_EXTS:
        return True
    if _SCRATCH_EXCLUDED_STEM_RE.search(path.stem):
        return True
    return False


_SCRATCH_REPAIRED_DIR_NAMES: frozenset[str] = frozenset(
    {
        "restored",
        "repaired",
        "fixed",
        "final",
        "published",
        "output",
        "clean",
        "updated",
    }
)


def _scratch_match_kind(
    scratch_file: Path,
    target_file: Path,
    *,
    targets_with_same_ext: int,
    scratchpad_root: Path | None = None,
) -> Literal["none", "bare_name", "explicit_repair"]:
    """Classify how ``scratch_file`` corresponds to ``target_file``."""
    # Separating explicit repair/final markers from bare identical filenames lets
    # :func:`check_uncommitted_scratchpad_deliverables` ignore intermediate
    # scratch copies written alongside an already-updated workspace deliverable
    # while still catching genuinely stranded repairs (including bare-named
    # files placed inside repair-named subdirectories such as ``restored/``,
    # ``fixed/``, ``repaired/``, or ``final/`` under ``scratchpad_root``).
    s_ext = scratch_file.suffix.lower()
    t_ext = target_file.suffix.lower()
    if not s_ext or s_ext != t_ext or s_ext not in _DELIVERABLE_EXTENSIONS:
        return "none"
    if scratch_file.name.lower() == target_file.name.lower():
        rel_parents: tuple[str, ...] = ()
        if scratchpad_root is not None:
            try:
                rel_parents = scratch_file.relative_to(scratchpad_root).parts[:-1]
            except ValueError:
                try:
                    rel_parents = (
                        Path(os.path.realpath(str(scratch_file)))
                        .relative_to(Path(os.path.realpath(str(scratchpad_root))))
                        .parts[:-1]
                    )
                except (ValueError, OSError):
                    rel_parents = ()
        if any(part.lower() in _SCRATCH_REPAIRED_DIR_NAMES for part in rel_parents):
            return "explicit_repair"
        return "bare_name"
    s_stem = scratch_file.stem.lower()
    t_stem = target_file.stem.lower()
    if targets_with_same_ext == 1 and s_stem in _SCRATCH_GENERIC_REPAIRED_STEMS:
        return "explicit_repair"
    m_pre = _SCRATCH_REPAIRED_PREFIX_RE.match(s_stem)
    if m_pre is not None and m_pre.group(1) == t_stem:
        return "explicit_repair"
    m_suf = _SCRATCH_REPAIRED_SUFFIX_RE.match(s_stem)
    if m_suf is not None and m_suf.group(1) == t_stem:
        return "explicit_repair"
    return "none"


def _scratch_matches_target(
    scratch_file: Path,
    target_file: Path,
    *,
    targets_with_same_ext: int,
    scratchpad_root: Path | None = None,
) -> bool:
    return (
        _scratch_match_kind(
            scratch_file,
            target_file,
            targets_with_same_ext=targets_with_same_ext,
            scratchpad_root=scratchpad_root,
        )
        != "none"
    )


def find_staged_scratchpad_pairs(
    scratchpad_dir: Path | str | None,
    target_paths: Sequence[Path],
    *,
    turn_start_ns: int,
    final_text: str = "",
    baseline_stats: Mapping[str, tuple[int, int]] | None = None,
    cwd: Path | str | None = None,
    has_guardrail_block: bool = False,
    repair_gate_start_ns: int = 0,
    request_text: str = "",
) -> list[tuple[Path, Path]]:
    """Return ``(scratch_path, target_path)`` pairs for newer staged deliverables.

    Shared by :func:`check_uncommitted_scratchpad_deliverables` and the
    session-level Publish-Now / save-commit grace checks so both inspect the
    exact same staging rules (repair-named subdirectories, post-gate bare-name
    staging, strict mtime ordering, and differing SHA-256 bytes).
    """
    if not scratchpad_dir or not target_paths:
        return []
    if final_text and _INTENTIONALLY_SEPARATE_SCRATCH_RE.search(final_text) is not None:
        return []
    pad = Path(scratchpad_dir).expanduser()
    try:
        if not pad.is_dir():
            return []
        pad_real = Path(os.path.realpath(str(pad)))
    except OSError:
        return []

    cwd_path = Path(cwd).expanduser() if cwd is not None and str(cwd).strip() else None
    baseline_stat_by_real: dict[str, tuple[int, int]] = {}
    if baseline_stats:
        for raw_key, raw_val in baseline_stats.items():
            if not (
                isinstance(raw_val, tuple)
                and len(raw_val) == 2
                and isinstance(raw_val[0], int)
                and isinstance(raw_val[1], int)
            ):
                continue
            key_text = str(raw_key).strip()
            if not key_text:
                continue
            kp = Path(key_text).expanduser()
            if not kp.is_absolute() and cwd_path is not None:
                kp = cwd_path / kp
            try:
                k_real = os.path.realpath(str(kp))
            except OSError:
                k_real = str(kp)
            baseline_stat_by_real[k_real] = (raw_val[0], raw_val[1])

    # Filter deliverable targets strictly outside scratchpad_dir.
    valid_targets: list[tuple[Path, str, os.stat_result]] = []
    ext_counts: Counter[str] = Counter()
    seen_targets: set[str] = set()
    for raw_t in target_paths:
        t = Path(raw_t)
        ext = t.suffix.lower()
        if ext not in _DELIVERABLE_EXTENSIONS:
            continue
        try:
            if t.is_symlink() or not t.is_file():
                continue
            t_real_str = os.path.realpath(str(t))
            t_real = Path(t_real_str)
            if t_real == pad_real or pad_real in t_real.parents:
                continue
            if t_real_str in seen_targets:
                continue
            st_t = t.stat()
            if st_t.st_size <= 0 or st_t.st_size > _SCRATCH_HASH_MAX_BYTES:
                continue
        except OSError:
            continue
        seen_targets.add(t_real_str)
        valid_targets.append((t, t_real_str, st_t))
        ext_counts[ext] += 1

    if not valid_targets:
        return []

    # Bounded walk of scratchpad_dir (depth <= 4, max 256 entries).
    from local_operator.harness.artifact_ledger import (
        PRE_MUTATION_BACKUP_DIRNAME,
        PRE_MUTATION_MARKUP_BACKUP_DIRNAME,
    )

    scratch_files: list[tuple[Path, os.stat_result]] = []
    stack: list[tuple[Path, int]] = [(pad, 0)]
    scanned = 0
    while stack and scanned < 256:
        cur, depth = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    scanned += 1
                    if scanned > 256:
                        break
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if depth < 4 and entry.name not in (
                                PRE_MUTATION_BACKUP_DIRNAME,
                                PRE_MUTATION_MARKUP_BACKUP_DIRNAME,
                            ):
                                stack.append((Path(entry.path), depth + 1))
                            continue
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        p = Path(entry.path)
                        if p.suffix.lower() not in _DELIVERABLE_EXTENSIONS:
                            continue
                        if _is_scratch_candidate_excluded(p):
                            continue
                        st_s = entry.stat(follow_symlinks=False)
                        if (
                            st_s.st_size <= 0
                            or st_s.st_size > _SCRATCH_HASH_MAX_BYTES
                            or (turn_start_ns > 0 and st_s.st_mtime_ns < turn_start_ns)
                        ):
                            continue
                        scratch_files.append((p, st_s))
                    except OSError:
                        continue
        except OSError:
            continue

    if not scratch_files:
        return []

    # Pre-compute SHA-256 of fresh non-scratchpad workspace targets written
    # during the current turn so a scratchpad copy whose exact bytes were
    # already committed to a fresh workspace target is never re-flagged. Also
    # record the newest fresh workspace deliverable mtime (zero extra syscalls)
    # so early-turn intermediate extractions from untouched read-only input
    # assets are chronologically subsumed by later workspace deliverables.
    fresh_target_hashes: set[str] = set()
    target_hash_cache: dict[str, str] = {}
    latest_fresh_target_mtime_ns = 0
    for t_path, _t_real_str, st_t in valid_targets:
        if st_t.st_size > 0 and (turn_start_ns <= 0 or st_t.st_mtime_ns >= turn_start_ns):
            if turn_start_ns > 0 and st_t.st_mtime_ns > latest_fresh_target_mtime_ns:
                latest_fresh_target_mtime_ns = st_t.st_mtime_ns
            t_key_h = str(t_path)
            h_val = _sha256_bounded(t_path)
            if h_val:
                target_hash_cache[t_key_h] = h_val
                fresh_target_hashes.add(h_val)

    # Sort newest scratch candidates first so each target matches its latest fix.
    scratch_files.sort(key=lambda item: item[1].st_mtime_ns, reverse=True)
    pairs: list[tuple[Path, Path]] = []
    flagged_targets: set[str] = set()
    for s_path, st_s in scratch_files:
        for t_path, t_real_str, st_t in valid_targets:
            t_key = str(t_path)
            if t_key in flagged_targets:
                continue
            match_kind = _scratch_match_kind(
                s_path,
                t_path,
                targets_with_same_ext=ext_counts[t_path.suffix.lower()],
                scratchpad_root=pad,
            )
            if match_kind == "none":
                continue
            # Skip when the matching workspace target already exists, is
            # non-empty, and was modified during the current turn AFTER the
            # scratchpad file (target is already fresher than the staged copy).
            if (
                st_t.st_size > 0
                and turn_start_ns > 0
                and st_t.st_mtime_ns >= turn_start_ns
                and st_t.st_mtime_ns >= st_s.st_mtime_ns
            ):
                continue
            post_repair_gate_staged = (
                repair_gate_start_ns > 0
                and st_s.st_mtime_ns >= repair_gate_start_ns
                and st_t.st_mtime_ns < repair_gate_start_ns
            )
            if match_kind == "bare_name":
                # A bare filename match (e.g. scratchpad/predictions.csv) is often
                # an intermediate copy written after the workspace target was already
                # updated this turn. Only flag bare-name matches when the target is
                # untouched since turn baseline, untouched since an active repair
                # gate started (with a newer post-gate scratch copy), or a guardrail
                # blocked a write.
                baseline_entry = baseline_stat_by_real.get(t_real_str)
                if baseline_entry is not None:
                    target_untouched_since_baseline = baseline_entry == (
                        st_t.st_mtime_ns,
                        st_t.st_size,
                    )
                elif turn_start_ns > 0:
                    target_untouched_since_baseline = st_t.st_mtime_ns < turn_start_ns
                else:
                    target_untouched_since_baseline = True
                if not (
                    target_untouched_since_baseline
                    or post_repair_gate_staged
                    or has_guardrail_block
                ):
                    continue
                if (
                    target_untouched_since_baseline
                    and not post_repair_gate_staged
                    and not has_guardrail_block
                ):
                    # (a) Chronological subsumption: another real workspace deliverable
                    # was written strictly AFTER this scratchpad file, showing s_path
                    # was an early intermediate extraction/preview rather than a final
                    # stranded deliverable.
                    if latest_fresh_target_mtime_ns > st_s.st_mtime_ns + 1_000_000_000:
                        continue
                    # (b) Read-only input asset framing: at least one workspace
                    # deliverable was written this turn AND the prompt either frames
                    # t_path as a read-only input/reference or does not ask for an
                    # in-place edit of t_path.
                    if request_text and latest_fresh_target_mtime_ns > 0:
                        from local_operator.harness.verifier_preview import (
                            _IN_PLACE_MUTATION_VERB_RE,
                            _is_read_only_target_framing,
                        )

                        if _is_read_only_target_framing(t_path, request_text):
                            continue
                        if not (
                            t_path.name.lower() in request_text.lower()
                            and _IN_PLACE_MUTATION_VERB_RE.search(request_text) is not None
                        ):
                            continue
            # Strictly newer than target (1 s margin outside repair-gate boundary)
            # AND different SHA-256 bytes.
            if post_repair_gate_staged:
                if st_s.st_mtime_ns <= st_t.st_mtime_ns:
                    continue
            elif st_s.st_mtime_ns <= st_t.st_mtime_ns + 1_000_000_000:
                continue
            s_hash = _sha256_bounded(s_path)
            t_hash = target_hash_cache.get(t_key) or _sha256_bounded(t_path)
            if not s_hash or not t_hash or s_hash == t_hash or s_hash in fresh_target_hashes:
                continue
            flagged_targets.add(t_key)
            pairs.append((s_path, t_path))
    return pairs


def check_uncommitted_scratchpad_deliverables(
    scratchpad_dir: Path | str | None,
    target_paths: Sequence[Path],
    *,
    turn_start_ns: int,
    final_text: str = "",
    baseline_stats: Mapping[str, tuple[int, int]] | None = None,
    cwd: Path | str | None = None,
    has_guardrail_block: bool = False,
    repair_gate_start_ns: int = 0,
    request_text: str = "",
) -> list[IntegrityFinding]:
    """Detect finished repaired deliverables stranded in scratchpad without being
    copied over their workspace target (strict 0%-FP conjunction, < 2 ms)."""
    pairs = find_staged_scratchpad_pairs(
        scratchpad_dir,
        target_paths,
        turn_start_ns=turn_start_ns,
        final_text=final_text,
        baseline_stats=baseline_stats,
        cwd=cwd,
        has_guardrail_block=has_guardrail_block,
        repair_gate_start_ns=repair_gate_start_ns,
        request_text=request_text,
    )
    findings: list[IntegrityFinding] = []
    for s_path, t_path in pairs:
        t_key = str(t_path)
        findings.append(
            IntegrityFinding(
                code="UNCOMMITTED_SCRATCHPAD_DELIVERABLE",
                severity="error",
                path=t_key,
                location=s_path.name,
                message=(
                    f"A newer repaired deliverable '{s_path.name}' sits in scratchpad "
                    f"with different contents than target '{t_path.name}'."
                ),
                remediation_hint=(
                    f"Copy/move the finalized scratchpad file {s_path} into place over "
                    f"{t_path}, then re-verify {t_path}."
                ),
                blocking=True,
            )
        )
    return findings


# ---------------------------------------------------------------------------
# Public top-level integrity entry points
# ---------------------------------------------------------------------------


_OOXML_MEDIA_ARCHIVE_EXTS: frozenset[str] = frozenset({".pptx", ".xlsx", ".xlsm", ".docx"})
_ODF_MEDIA_ARCHIVE_EXTS: frozenset[str] = frozenset({".odp", ".ods", ".odt"})
_OOXML_MEDIA_PREFIXES: tuple[str, ...] = ("ppt/media/", "xl/media/", "word/media/")
_ODF_MEDIA_PREFIXES: tuple[str, ...] = ("pictures/", "media/")


def _source_member_from_rels_path(rels_member: str) -> str:
    """Invert ``_rels_path_for`` to derive the OPC part owning a ``.rels`` file."""
    norm = rels_member.lstrip("/")
    if norm.lower() == "_rels/.rels":
        return ""
    marker = "/_rels/"
    idx = norm.rfind(marker)
    if idx != -1 and norm.endswith(".rels"):
        parent = norm[:idx]
        base = norm[idx + len(marker) : -len(".rels")]
        return f"{parent}/{base}" if parent else base
    if norm.startswith("_rels/") and norm.endswith(".rels"):
        return norm[len("_rels/") : -len(".rels")]
    return ""


def _collect_broken_archive_media(
    target: Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> list[str]:
    """Return deterministic descriptions of missing or 0-byte media refs in an archive."""
    suffix = target.suffix.lower()
    if suffix not in _OOXML_MEDIA_ARCHIVE_EXTS and suffix not in _ODF_MEDIA_ARCHIVE_EXTS:
        return []
    try:
        st = target.stat()
    except OSError:
        return []
    if st.st_size <= 0 or st.st_size > max_file_bytes:
        return []

    broken: list[str] = []
    try:
        with zipfile.ZipFile(target, "r") as zf:
            member_map = _validate_zip_archive(zf)
            budget = XmlReadBudget()
            if suffix in _OOXML_MEDIA_ARCHIVE_EXTS:
                rels_members = sorted(n for n in member_map if n.lower().endswith(".rels"))
                for rels_name in rels_members:
                    source_member = _source_member_from_rels_path(rels_name)
                    raw = safe_read_zip_member(zf, member_map[rels_name], budget=budget)
                    root = safe_parse_xml_bytes(raw, context=rels_name)
                    for child in root:
                        if _local_name(child.tag) != "Relationship":
                            continue
                        if (child.attrib.get("TargetMode") or "").strip().lower() == "external":
                            continue
                        rel_type = (child.attrib.get("Type") or "").strip().lower()
                        raw_target = (child.attrib.get("Target") or "").strip()
                        if not raw_target or raw_target.startswith(
                            ("http://", "https://", "mailto:", "data:", "#")
                        ):
                            continue
                        unquoted_target = urllib.parse.unquote(raw_target)
                        resolved = resolve_ooxml_target(source_member, unquoted_target)
                        resolved_low = resolved.lower()
                        is_media = resolved_low.startswith(
                            _OOXML_MEDIA_PREFIXES
                        ) or rel_type.endswith(("/image", "/media", "/audio", "/video"))
                        if not is_media:
                            continue
                        info = _lookup_member(member_map, resolved)
                        if info is None and unquoted_target != raw_target:
                            info = _lookup_member(
                                member_map, resolve_ooxml_target(source_member, raw_target)
                            )
                        if info is None:
                            cleaned = unquoted_target.split("#", 1)[0].strip().lstrip("/")
                            if cleaned:
                                info = _lookup_member(member_map, posixpath.normpath(cleaned))
                        if info is None or info.file_size <= 0:
                            reason = "missing" if info is None else "empty (0 bytes)"
                            broken.append(f"{rels_name}: {raw_target} -> {resolved} ({reason})")
            else:
                for xml_name in ("content.xml", "styles.xml"):
                    xml_info = _lookup_member(member_map, xml_name)
                    if xml_info is None:
                        continue
                    raw = safe_read_zip_member(zf, xml_info, budget=budget)
                    root = safe_parse_xml_bytes(raw, context=xml_name)
                    for elem in root.iter():
                        for attr_k, attr_v in elem.attrib.items():
                            if _local_name(attr_k) != "href":
                                continue
                            href = (attr_v or "").split("#", 1)[0].strip()
                            if not href or href.startswith(
                                ("http://", "https://", "mailto:", "data:", "file:")
                            ):
                                continue
                            unquoted_href = urllib.parse.unquote(href)
                            norm_href = posixpath.normpath(unquoted_href.lstrip("./"))
                            if not norm_href.lower().startswith(_ODF_MEDIA_PREFIXES):
                                continue
                            info = _lookup_member(member_map, norm_href)
                            if info is None and unquoted_href != href:
                                info = _lookup_member(
                                    member_map, posixpath.normpath(href.lstrip("./"))
                                )
                            if info is None or info.file_size <= 0:
                                reason = "missing" if info is None else "empty (0 bytes)"
                                broken.append(f"{xml_name}: {href} -> {norm_href} ({reason})")
    except (OoxmlSafetyError, zipfile.BadZipFile, ET.ParseError, KeyError, OSError):
        return []
    return broken


def check_archive_media_refs(
    path: Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    backup_path: Path | None = None,
) -> list[IntegrityFinding]:
    """Verify embedded media refs in OOXML/ODF archives resolve to non-empty entries.

    When ``backup_path`` points to a pre-mutation backup of the original file,
    performs item-level subtraction so pre-existing 0-byte or dangling template
    media references never cause false positives while newly broken media refs
    still block cleanly.
    """
    target = Path(path)
    broken = _collect_broken_archive_media(target, max_file_bytes=max_file_bytes)
    if not broken:
        return []

    if backup_path is not None:
        bp = Path(backup_path)
        try:
            if bp.is_file():
                backup_broken = set(
                    _collect_broken_archive_media(bp, max_file_bytes=max_file_bytes)
                )
                if backup_broken:
                    broken = [item for item in broken if item not in backup_broken]
        except OSError:
            pass

    if not broken:
        return []
    path_str = str(target)
    shown = "; ".join(broken[:MAX_FINDING_SAMPLES])
    extra = (
        f" (+{len(broken) - MAX_FINDING_SAMPLES} more)" if len(broken) > MAX_FINDING_SAMPLES else ""
    )
    return [
        IntegrityFinding(
            code="ARCHIVE_BROKEN_MEDIA_REF",
            severity="error",
            path=path_str,
            location=broken[0],
            message=f"Archive references missing or empty embedded media: {shown}{extra}.",
            remediation_hint=(
                "Re-embed the referenced media asset(s) or remove the broken relationship "
                "entry and re-save the document."
            ),
            blocking=True,
            affected_count=len(broken),
        )
    ]


def check_xlsx_uncached_formula_count(
    path: Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> IntegrityFinding | None:
    """Return an informational finding reporting exact uncached formula count in ``.xlsx``."""
    target = Path(path)
    if target.suffix.lower() not in (".xlsx", ".xlsm"):
        return None
    fp = capture_structural_fingerprint(target, max_file_bytes=max_file_bytes)
    if fp is None or fp.kind != "xlsx" or fp.missing_cached_formula_count <= 0:
        return None
    count = fp.missing_cached_formula_count
    return IntegrityFinding(
        code="XLSX_UNCACHED_FORMULA_COUNT",
        severity="warning",
        path=str(target),
        location=f"{count} uncached formula(s)",
        message=(
            f"Spreadsheet contains {count} formula cell(s) without cached <v> values; "
            "recalculate via LibreOffice if downstream readers do not evaluate formulas."
        ),
        blocking=False,
        affected_count=count,
    )


#: Hard corruption/safety findings that must NEVER be subtracted by backup diffing.
_NON_SUBTRACTABLE_INTEGRITY_CODES: frozenset[str] = frozenset(
    {
        "XLSX_CORRUPT",
        "PPTX_CORRUPT",
        "DOCX_CORRUPT",
        "PDF_CORRUPT",
        "PDF_INVALID_MAGIC",
        "PDF_EMPTY",
        "PDF_ZERO_PAGES",
        "SQLITE_CORRUPT",
        "MLT_CORRUPT_XML",
        "XML_FORBIDDEN_ENTITY",
        "OOXML_UNSAFE",
        "ARCHIVE_UNSAFE",
        "ZIP_BOMB",
    }
)
_NON_SUBTRACTABLE_INTEGRITY_SUFFIXES: tuple[str, ...] = (
    "_CORRUPT",
    "_CORRUPT_XML",
    "_UNREADABLE",
    "_UNSAFE",
    "_INVALID_MAGIC",
    "_FORBIDDEN_ENTITY",
    "_BOMB",
)


def _is_non_subtractable_integrity_code(code: str) -> bool:
    """Return True for hard corruption/security codes that backup diffing must never hide."""
    return code in _NON_SUBTRACTABLE_INTEGRITY_CODES or code.endswith(
        _NON_SUBTRACTABLE_INTEGRITY_SUFFIXES
    )


def _finding_baseline_key(finding: IntegrityFinding) -> tuple[str, str]:
    """Return normalized ``(code, location)`` key for baseline-backup subtraction."""
    return (finding.code, finding.location.strip())


def _subtract_baseline_findings(
    post_findings: list[IntegrityFinding],
    backup_findings: Sequence[IntegrityFinding],
) -> list[IntegrityFinding]:
    """Drop non-corrupt findings whose ``(code, location)`` already existed in backup."""
    if not post_findings or not backup_findings:
        return post_findings
    backup_keys = {_finding_baseline_key(f) for f in backup_findings}
    return [
        f
        for f in post_findings
        if _is_non_subtractable_integrity_code(f.code)
        or _finding_baseline_key(f) not in backup_keys
    ]


#: Regular expression for Windows absolute paths (``C:\...`` or ``C:/...``).
_WINDOWS_DRIVE_HREF_RE = re.compile(r"^[a-zA-Z]:[\\/]")
#: ODF media element local names whose ``xlink:href`` may point to local unembedded files.
_ODF_MEDIA_ELEMENT_NAMES: frozenset[str] = frozenset(
    {"image", "object", "object-ole", "plugin", "sound", "video"}
)


def _is_local_unembedded_href(raw: str) -> bool:
    """Return True when ``raw`` points to a local filesystem path instead of an embedded asset."""
    cleaned = (raw or "").split("#", 1)[0].strip()
    if not cleaned:
        return False
    low = cleaned.lower()
    if low.startswith(("http://", "https://", "mailto:", "data:", "#")):
        return False
    if low.startswith("file:"):
        return True
    if cleaned.startswith("/") or cleaned.startswith("\\\\"):
        return True
    return _WINDOWS_DRIVE_HREF_RE.match(cleaned) is not None


def _collect_unembedded_archive_media(
    target: Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> list[str]:
    """Return local/external unembedded media link descriptions in ``.odp`` or ``.pptx``."""
    suffix = target.suffix.lower()
    if suffix not in (".odp", ".pptx"):
        return []
    try:
        st = target.stat()
    except OSError:
        return []
    if st.st_size <= 0 or st.st_size > max_file_bytes:
        return []

    unembedded: list[str] = []
    try:
        with zipfile.ZipFile(target, "r") as zf:
            member_map = _validate_zip_archive(zf)
            budget = XmlReadBudget()
            if suffix == ".pptx":
                rels_members = sorted(
                    n
                    for n in member_map
                    if n.lower().startswith("ppt/") and n.lower().endswith(".rels")
                )
                for rels_name in rels_members:
                    source_member = _source_member_from_rels_path(rels_name)
                    raw = safe_read_zip_member(zf, member_map[rels_name], budget=budget)
                    root = safe_parse_xml_bytes(raw, context=rels_name)
                    for child in root:
                        if _local_name(child.tag) != "Relationship":
                            continue
                        rel_type = (child.attrib.get("Type") or "").strip().lower()
                        if not rel_type.endswith(("/image", "/media", "/audio", "/video")):
                            continue
                        raw_target = (child.attrib.get("Target") or "").strip()
                        if not raw_target:
                            continue
                        low_target = raw_target.lower()
                        if low_target.startswith(("http://", "https://", "mailto:", "data:", "#")):
                            continue
                        is_external = (
                            child.attrib.get("TargetMode") or ""
                        ).strip().lower() == "external"
                        unquoted = urllib.parse.unquote(raw_target).split("#", 1)[0].strip()
                        resolved = resolve_ooxml_target(source_member, unquoted)
                        if not is_external and _lookup_member(member_map, resolved) is not None:
                            # Valid ECMA-376 internal OPC target (including root-relative
                            # "/ppt/media/image1.png") confirmed embedded inside the archive.
                            continue
                        escapes_ppt = unquoted.startswith(
                            "../"
                        ) and not resolved.lower().startswith("ppt/")
                        if is_external or _is_local_unembedded_href(unquoted) or escapes_ppt:
                            unembedded.append(f"{rels_name}: {raw_target}")
            else:
                for xml_name in ("content.xml", "styles.xml"):
                    xml_info = _lookup_member(member_map, xml_name)
                    if xml_info is None:
                        continue
                    raw = safe_read_zip_member(zf, xml_info, budget=budget)
                    root = safe_parse_xml_bytes(raw, context=xml_name)
                    for elem in root.iter():
                        if _local_name(elem.tag) not in _ODF_MEDIA_ELEMENT_NAMES:
                            continue
                        for attr_k, attr_v in elem.attrib.items():
                            if _local_name(attr_k) != "href":
                                continue
                            href = (attr_v or "").split("#", 1)[0].strip()
                            if not href:
                                continue
                            low_href = href.lower()
                            if low_href.startswith(
                                ("http://", "https://", "mailto:", "data:", "#")
                            ):
                                continue
                            unquoted = urllib.parse.unquote(href)
                            norm_href = posixpath.normpath(unquoted)
                            escapes_archive = norm_href == ".." or norm_href.startswith("../")
                            if _is_local_unembedded_href(unquoted) or escapes_archive:
                                unembedded.append(f"{xml_name}: {href}")
    except (OoxmlSafetyError, zipfile.BadZipFile, ET.ParseError, KeyError, OSError):
        return []
    return unembedded


def check_unembedded_archive_media(
    path: Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    backup_path: Path | None = None,
) -> list[IntegrityFinding]:
    """Detect local/external unembedded media links in ``.odp`` and ``.pptx`` decks.

    Uses item-level baseline subtraction against ``backup_path`` so pre-existing
    template links never trigger false positives while newly linked local files
    block deterministically at ``$0``.
    """
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix not in (".odp", ".pptx"):
        return []
    unembedded = _collect_unembedded_archive_media(target, max_file_bytes=max_file_bytes)
    if not unembedded:
        return []

    if backup_path is not None:
        bp = Path(backup_path)
        try:
            if bp.is_file():
                backup_set = set(
                    _collect_unembedded_archive_media(bp, max_file_bytes=max_file_bytes)
                )
                if backup_set:
                    unembedded = [item for item in unembedded if item not in backup_set]
        except OSError:
            pass

    if not unembedded:
        return []
    code = "ODP_UNEMBEDDED_MEDIA" if suffix == ".odp" else "PPTX_UNEMBEDDED_MEDIA"
    dest_dir = "Pictures/" if suffix == ".odp" else "ppt/media/"
    shown = "; ".join(unembedded[:MAX_FINDING_SAMPLES])
    extra = (
        f" (+{len(unembedded) - MAX_FINDING_SAMPLES} more)"
        if len(unembedded) > MAX_FINDING_SAMPLES
        else ""
    )
    return [
        IntegrityFinding(
            code=code,
            severity="error",
            path=str(target),
            location=unembedded[0],
            message=f"Presentation links unembedded local/external media: {shown}{extra}.",
            remediation_hint=(
                f"Embed the referenced media asset(s) inside the archive ({dest_dir}) "
                "instead of linking external local file paths, then re-save."
            ),
            blocking=True,
            affected_count=len(unembedded),
        )
    ]


def _split_chart_sheet_endpoints(
    raw_sheet: str, valid_sheets: frozenset[str]
) -> tuple[list[str], bool]:
    """Parse chart ``<c:f>`` sheet token (supporting quoted names and 3D ``S1:S2`` spans)."""
    trimmed = raw_sheet.strip()
    if not trimmed:
        return [""], False
    raw_tokens: list[str] = []
    cur: list[str] = []
    in_sq = False
    i = 0
    while i < len(trimmed):
        ch = trimmed[i]
        if ch == "'":
            if in_sq and i + 1 < len(trimmed) and trimmed[i + 1] == "'":
                cur.append("''")
                i += 2
                continue
            in_sq = not in_sq
            cur.append(ch)
        elif ch == ":" and not in_sq:
            raw_tokens.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    raw_tokens.append("".join(cur).strip())

    def _unquote(tok: str) -> tuple[str, bool]:
        if tok.startswith("'") and tok.endswith("'") and len(tok) >= 2:
            return tok[1:-1].replace("''", "'"), True
        return tok, False

    unquoted = [_unquote(t) for t in raw_tokens]
    if unquoted and unquoted[0][0].startswith("[") and "]" in unquoted[0][0]:
        return [], True

    if (
        len(unquoted) == 1
        and unquoted[0][1]
        and ":" in unquoted[0][0]
        and unquoted[0][0].casefold() not in valid_sheets
    ):
        left, right = unquoted[0][0].split(":", 1)
        return [left, right], False

    return [name for name, _was_quoted in unquoted], False


def _validate_chart_formula_ref(formula: str, valid_sheets: frozenset[str]) -> str | None:
    """Validate one OOXML chart ``<c:f>`` reference against workbook sheets."""
    cleaned = (formula or "").strip()
    if cleaned.startswith("="):
        cleaned = cleaned[1:].strip()
    if not cleaned:
        return "empty <c:f>"
    if "#ref!" in cleaned.lower():
        return f"contains #REF!: {cleaned[:80]}"

    inner = cleaned[1:-1].strip() if cleaned.startswith("(") and cleaned.endswith(")") else cleaned
    parts: list[str] = []
    cur: list[str] = []
    in_sq = False
    i = 0
    while i < len(inner):
        ch = inner[i]
        if ch == "'":
            if in_sq and i + 1 < len(inner) and inner[i + 1] == "'":
                cur.append("''")
                i += 2
                continue
            in_sq = not in_sq
            cur.append(ch)
        elif ch == "," and not in_sq:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    if cur:
        parts.append("".join(cur).strip())

    for part in parts:
        if not part:
            return f"empty range in {cleaned[:80]}"
        if "#ref!" in part.lower():
            return f"contains #REF!: {part[:80]}"
        if "!" in part:
            raw_sheet, _cell_range = part.rsplit("!", 1)
            endpoints, is_external = _split_chart_sheet_endpoints(raw_sheet, valid_sheets)
            if is_external:
                continue
            for sheet_name in endpoints:
                if not sheet_name or sheet_name.casefold() not in valid_sheets:
                    return f"missing sheet {sheet_name!r} in {part[:80]}"
    return None


def _estimate_formula_range_points(formula: str) -> int:
    """Best-effort point count from a single 1-D cell range like ``Sheet1!$B$2:$B$5``."""
    cleaned = (formula or "").strip().lstrip("=").strip()
    if not cleaned or "," in cleaned or "!" not in cleaned:
        return 0
    _sheet_part, range_part = cleaned.rsplit("!", 1)
    range_clean = range_part.replace("$", "").strip()
    if ":" not in range_clean:
        return 1 if _parse_cell_ref(range_clean) is not None else 0
    start_s, end_s = range_clean.split(":", 1)
    p1 = _parse_cell_ref(start_s.strip())
    p2 = _parse_cell_ref(end_s.strip())
    if p1 is None or p2 is None:
        return 0
    c1, r1 = p1
    c2, r2 = p2
    if c1 == c2:
        return abs(r2 - r1) + 1
    if r1 == r2:
        return abs(c2 - c1) + 1
    return 0


def _extract_chart_val_point_count(val_elem: ET.Element, f_text: str) -> int:
    """Return number of data points in a ``<c:val>``/``<c:yVal>`` element (0 if unknown).

    Prefer the authoritative ``<c:f>`` range over optional ``<c:numCache>``
    because openpyxl and programmatic XML edits commonly leave stale cached
    ``<c:ptCount>`` values until Excel recalculates.
    """
    formula_pts = _estimate_formula_range_points(f_text)
    if formula_pts > 0:
        return formula_pts
    for elem in val_elem.iter():
        if _local_name(elem.tag) == "ptCount":
            raw_val = (elem.attrib.get("val") or "").strip()
            if raw_val.isdigit():
                parsed = int(raw_val)
                if parsed > 0:
                    return parsed
    return sum(1 for elem in val_elem.iter() if _local_name(elem.tag) == "pt")


@dataclass(frozen=True)
class _XlsxChartMetrics:
    chart_name: str
    series_count: int
    tx_count: int
    dpt_total: int
    dpt_per_series: tuple[tuple[int, int, int], ...]
    dpt_out_of_range: tuple[str, ...]
    broken_refs: tuple[str, ...]


def _collect_xlsx_chart_members(
    zf: zipfile.ZipFile,
    member_map: dict[str, zipfile.ZipInfo],
    budget: XmlReadBudget,
) -> list[str]:
    """Collect active drawing->chart XML members plus fallback ``xl/charts/chart*.xml``."""
    found: list[str] = []
    seen: set[str] = set()
    ws_members = sorted(
        (
            name
            for name in member_map
            if re.match(r"^xl/worksheets/sheet\d+\.xml$", name, re.IGNORECASE)
        ),
        key=_natural_sort_key,
    )
    drawing_targets: list[str] = []
    for ws_name in ws_members:
        for rel in _parse_rels(zf, member_map, ws_name, budget):
            if rel.external:
                continue
            if (
                rel.rel_type.lower().endswith("/drawing")
                or "/drawings/" in rel.resolved_target.lower()
            ):
                if rel.resolved_target not in drawing_targets:
                    drawing_targets.append(rel.resolved_target)
    for drw_name in drawing_targets:
        for rel in _parse_rels(zf, member_map, drw_name, budget):
            if rel.external:
                continue
            target = rel.resolved_target
            if (
                rel.rel_type.lower().endswith("/chart") or _XLSX_CHART_RE.match(target)
            ) and _lookup_member(member_map, target) is not None:
                norm_key = target.lower()
                if norm_key not in seen:
                    seen.add(norm_key)
                    found.append(target)
    for name in sorted(
        (n for n in member_map if _XLSX_CHART_RE.match(n)),
        key=_natural_sort_key,
    ):
        norm_key = name.lower()
        if norm_key not in seen:
            seen.add(norm_key)
            found.append(name)
    return found


def _extract_xlsx_chart_metrics_from_zip(
    zf: zipfile.ZipFile,
    member_map: dict[str, zipfile.ZipInfo],
    wb_root: ET.Element,
    budget: XmlReadBudget,
) -> dict[str, _XlsxChartMetrics]:
    """Extract per-chart series, ``<c:tx>``, ``<c:dPt>``, and ``<c:f>`` integrity metrics."""
    valid_sheets = frozenset(
        str(elem.attrib.get("name", "")).casefold()
        for elem in wb_root.iter()
        if _local_name(elem.tag) == "sheet" and elem.attrib.get("name")
    )
    chart_members = _collect_xlsx_chart_members(zf, member_map, budget)
    metrics: dict[str, _XlsxChartMetrics] = {}
    for chart_name in chart_members:
        c_info = _lookup_member(member_map, chart_name)
        if c_info is None:
            continue
        try:
            c_root = safe_parse_xml_bytes(
                safe_read_zip_member(zf, c_info, budget=budget),
                context=chart_name,
            )
        except (OSError, zipfile.BadZipFile, OoxmlSafetyError, ValueError, ET.ParseError):
            continue
        ser_idx = 0
        tx_count = 0
        dpt_total = 0
        dpt_per_series: list[tuple[int, int, int]] = []
        dpt_out_of_range: list[str] = []
        broken_refs: list[str] = []
        for elem in c_root.iter():
            if _local_name(elem.tag) != "ser":
                continue
            ser_idx += 1
            tx_elem = next((c for c in elem if _local_name(c.tag) == "tx"), None)
            if tx_elem is not None and any(
                _local_name(ch.tag) in ("v", "f", "strRef", "rich", "t") for ch in tx_elem.iter()
            ):
                tx_count += 1
            val_elem = next((c for c in elem if _local_name(c.tag) in ("val", "yVal")), None)
            val_f_text = ""
            val_pt_count = 0
            if val_elem is None:
                broken_refs.append(f"ser#{ser_idx}: missing val/yVal")
            else:
                ref_elem = next(
                    (
                        c
                        for c in val_elem
                        if _local_name(c.tag) in ("numRef", "strRef", "multiLvlStrRef")
                    ),
                    None,
                )
                lit_elem = next(
                    (c for c in val_elem if _local_name(c.tag) in ("numLit", "strLit")),
                    None,
                )
                if ref_elem is not None:
                    f_elem = next((c for c in ref_elem if _local_name(c.tag) == "f"), None)
                    val_f_text = (f_elem.text or "") if f_elem is not None else ""
                    reason = _validate_chart_formula_ref(val_f_text, valid_sheets)
                    if reason is not None:
                        broken_refs.append(f"ser#{ser_idx} val: {reason}")
                elif lit_elem is not None:
                    has_pt = any(_local_name(c.tag) == "pt" for c in lit_elem)
                    if not has_pt:
                        broken_refs.append(f"ser#{ser_idx} val: empty literal")
                else:
                    broken_refs.append(f"ser#{ser_idx}: no value ref or literal")
                val_pt_count = _extract_chart_val_point_count(val_elem, val_f_text)

            cat_elem = next((c for c in elem if _local_name(c.tag) in ("cat", "xVal")), None)
            if cat_elem is not None:
                cat_ref = next(
                    (
                        c
                        for c in cat_elem
                        if _local_name(c.tag) in ("numRef", "strRef", "multiLvlStrRef")
                    ),
                    None,
                )
                if cat_ref is not None:
                    f_elem = next((c for c in cat_ref if _local_name(c.tag) == "f"), None)
                    f_text = (f_elem.text or "") if f_elem is not None else ""
                    reason = _validate_chart_formula_ref(f_text, valid_sheets)
                    if reason is not None:
                        broken_refs.append(f"ser#{ser_idx} cat: {reason}")

            ser_dpt_count = 0
            for ch in elem:
                if _local_name(ch.tag) != "dPt":
                    continue
                ser_dpt_count += 1
                idx_elem = next((d for d in ch if _local_name(d.tag) == "idx"), None)
                if idx_elem is not None:
                    raw_idx = (idx_elem.attrib.get("val") or "").strip()
                    try:
                        idx_val = int(raw_idx)
                    except ValueError:
                        dpt_out_of_range.append(f"ser#{ser_idx}: invalid <c:dPt> idx {raw_idx!r}")
                    else:
                        if idx_val < 0 or (val_pt_count > 0 and idx_val >= val_pt_count):
                            dpt_out_of_range.append(
                                f"ser#{ser_idx}: <c:dPt> idx {idx_val} >= ptCount {val_pt_count}"
                                if idx_val >= 0
                                else f"ser#{ser_idx}: <c:dPt> idx {idx_val} < 0"
                            )
            dpt_total += ser_dpt_count
            dpt_per_series.append((ser_idx, ser_dpt_count, val_pt_count))

        metrics[chart_name] = _XlsxChartMetrics(
            chart_name=chart_name,
            series_count=ser_idx,
            tx_count=tx_count,
            dpt_total=dpt_total,
            dpt_per_series=tuple(dpt_per_series),
            dpt_out_of_range=tuple(dpt_out_of_range),
            broken_refs=tuple(broken_refs),
        )
    return metrics


def _load_xlsx_chart_metrics(
    target: Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> dict[str, _XlsxChartMetrics]:
    """Load bomb-safe OOXML chart metrics for one ``.xlsx``/``.xlsm`` file."""
    if target.suffix.lower() not in (".xlsx", ".xlsm"):
        return {}
    try:
        st = target.stat()
    except OSError:
        return {}
    if st.st_size <= 0 or st.st_size > max_file_bytes:
        return {}
    try:
        with zipfile.ZipFile(target, "r") as zf:
            member_map = _validate_zip_archive(zf)
            budget = XmlReadBudget()
            wb_info = _lookup_member(member_map, "xl/workbook.xml")
            if wb_info is None:
                return {}
            wb_root = safe_parse_xml_bytes(
                safe_read_zip_member(zf, wb_info, budget=budget),
                context="xl/workbook.xml",
            )
            return _extract_xlsx_chart_metrics_from_zip(zf, member_map, wb_root, budget)
    except (OoxmlSafetyError, zipfile.BadZipFile, ET.ParseError, KeyError, OSError):
        return {}


def inspect_xlsx_chart_integrity(
    path: Path,
    *,
    backup_path: Path | None = None,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> list[IntegrityFinding]:
    """Deterministic ``$0`` chart XML validation for ``.xlsx``/``.xlsm`` workbooks.

    Detects:
    1. Broken ``<c:f>`` series/category references (``#REF!``, missing sheet) or
       missing ``<c:val>``/``<c:yVal>`` -> blocking ``XLSX_CHART_BROKEN_SERIES_REF``.
    2. Out-of-range ``<c:dPt><c:idx val="k"/>`` (``k < 0`` or ``k >= ptCount``)
       -> blocking ``XLSX_CHART_BROKEN_XML``.
    3. Differential regressions (strictly when ``backup_path`` exists and the
       same chart existed cleanly in backup): dropped series titles ``<c:tx>``
       (``>=1 -> 0``) or mismatched per-point ``<c:dPt>`` styling counts
       -> blocking ``XLSX_CHART_BROKEN_XML``.

    Item-level baseline subtraction against ``backup_path`` guarantees zero
    false positives on pre-existing template quirks.
    """
    target = Path(path)
    post_metrics = _load_xlsx_chart_metrics(target, max_file_bytes=max_file_bytes)
    if not post_metrics:
        return []

    pre_metrics: dict[str, _XlsxChartMetrics] = {}
    if backup_path is not None:
        bp = Path(backup_path)
        try:
            if bp.is_file():
                pre_metrics = _load_xlsx_chart_metrics(bp, max_file_bytes=max_file_bytes)
        except OSError:
            pre_metrics = {}

    broken_ref_items: list[str] = []
    broken_xml_items: list[str] = []

    for chart_name, post_m in sorted(post_metrics.items(), key=lambda kv: _natural_sort_key(kv[0])):
        short_name = posixpath.basename(chart_name)
        pre_m = pre_metrics.get(chart_name)
        pre_broken_refs = set(pre_m.broken_refs) if pre_m is not None else set()
        pre_dpt_oor = set(pre_m.dpt_out_of_range) if pre_m is not None else set()

        for detail in post_m.broken_refs:
            if detail not in pre_broken_refs:
                broken_ref_items.append(f"{short_name}: {detail}")

        for detail in post_m.dpt_out_of_range:
            if detail not in pre_dpt_oor:
                broken_xml_items.append(f"{short_name}: {detail}")

        if pre_m is not None:
            if pre_m.tx_count >= 1 and post_m.tx_count == 0 and post_m.series_count > 0:
                broken_xml_items.append(
                    f"{short_name}: series title <c:tx> dropped ({pre_m.tx_count}->0)"
                )
            # Differential <c:dPt> check when baseline had per-point styling
            # matching its baseline point count (>= 2 points).
            pre_matched_dpt = any(
                dpt >= 2 and pts > 0 and dpt == pts for _s, dpt, pts in pre_m.dpt_per_series
            )
            if pre_matched_dpt:
                pre_by_ser = {s: (dpt, pts) for s, dpt, pts in pre_m.dpt_per_series}
                post_by_ser = {s: (dpt, pts) for s, dpt, pts in post_m.dpt_per_series}
                for ser_idx, (pre_dpt, pre_pts) in pre_by_ser.items():
                    if not (pre_dpt >= 2 and pre_pts > 0 and pre_dpt == pre_pts):
                        continue
                    post_pair = post_by_ser.get(ser_idx)
                    if post_pair is None:
                        continue
                    post_dpt, post_pts = post_pair
                    if post_dpt == 0 or (post_pts > 0 and post_dpt != post_pts):
                        broken_xml_items.append(
                            f"{short_name} ser#{ser_idx}: <c:dPt> point styling count mismatch "
                            f"(pre {pre_dpt}/{pre_pts}, post {post_dpt}/{post_pts})"
                        )

    findings: list[IntegrityFinding] = []
    if broken_ref_items:
        shown = "; ".join(broken_ref_items[:MAX_FINDING_SAMPLES])
        extra = (
            f" (+{len(broken_ref_items) - MAX_FINDING_SAMPLES} more)"
            if len(broken_ref_items) > MAX_FINDING_SAMPLES
            else ""
        )
        findings.append(
            IntegrityFinding(
                code="XLSX_CHART_BROKEN_SERIES_REF",
                severity="error",
                path=str(target),
                location=broken_ref_items[0],
                message=(
                    f"Workbook chart contains broken series/category reference(s): {shown}{extra}."
                ),
                remediation_hint=(
                    "Fix every chart <c:f> formula reference to point to valid workbook "
                    "sheet ranges (removing #REF! or missing-sheet references) and ensure "
                    "each series has a valid <c:val>/<c:yVal>."
                ),
                blocking=True,
                affected_count=len(broken_ref_items),
            )
        )
    if broken_xml_items:
        shown = "; ".join(broken_xml_items[:MAX_FINDING_SAMPLES])
        extra = (
            f" (+{len(broken_xml_items) - MAX_FINDING_SAMPLES} more)"
            if len(broken_xml_items) > MAX_FINDING_SAMPLES
            else ""
        )
        findings.append(
            IntegrityFinding(
                code="XLSX_CHART_BROKEN_XML",
                severity="error",
                path=str(target),
                location=broken_xml_items[0],
                message=f"Workbook chart XML regression/corruption detected: {shown}{extra}.",
                remediation_hint=(
                    "Restore valid chart series titles (<c:tx>) and align <c:dPt> "
                    "indices/counts with the actual series data point count."
                ),
                blocking=True,
                affected_count=len(broken_xml_items),
            )
        )
    return findings


def check_artifact_integrity(
    path: Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    request_text: str = "",
    backup_path: Path | None = None,
) -> list[IntegrityFinding]:
    """Run deterministic integrity validation for one artifact path on disk.

    When ``backup_path`` points to a pre-mutation backup of the original file,
    subtracts pre-existing non-corrupt ``(code, location)`` findings (and
    item-level pre-existing archive media refs) only when post-edit findings
    are non-empty — zero latency overhead on clean deliverables and zero false
    positives on pre-existing template blemishes.
    """
    target = Path(path)
    try:
        if not target.is_file():
            return []
        st = target.stat()
    except OSError:
        return []

    valid_backup: Path | None = None
    if backup_path is not None:
        bp = Path(backup_path)
        try:
            if bp.is_file():
                valid_backup = bp
        except OSError:
            valid_backup = None

    suffix = target.suffix.lower()
    if suffix in (".xlsx", ".xlsm"):
        base_findings = inspect_xlsx(
            target, max_file_bytes=max_file_bytes, collect_preview_rows=False
        ).findings
        has_corrupt = any(f.code in ("XLSX_CORRUPT", "OOXML_UNSAFE") for f in base_findings)
        if base_findings and valid_backup is not None and not has_corrupt:
            backup_base = inspect_xlsx(
                valid_backup, max_file_bytes=max_file_bytes, collect_preview_rows=False
            ).findings
            base_findings = _subtract_baseline_findings(base_findings, backup_base)
        if not has_corrupt:
            base_findings.extend(
                check_archive_media_refs(
                    target, max_file_bytes=max_file_bytes, backup_path=valid_backup
                )
            )
            base_findings.extend(
                inspect_xlsx_chart_integrity(
                    target, max_file_bytes=max_file_bytes, backup_path=valid_backup
                )
            )
        return base_findings
    if suffix == ".pptx":
        base_findings = inspect_pptx(
            target, max_file_bytes=max_file_bytes, request_text=request_text
        ).findings
        has_corrupt = any(f.code in ("PPTX_CORRUPT", "OOXML_UNSAFE") for f in base_findings)
        if base_findings and valid_backup is not None and not has_corrupt:
            backup_base = inspect_pptx(
                valid_backup, max_file_bytes=max_file_bytes, request_text=request_text
            ).findings
            base_findings = _subtract_baseline_findings(base_findings, backup_base)
        if not has_corrupt:
            base_findings.extend(
                check_archive_media_refs(
                    target, max_file_bytes=max_file_bytes, backup_path=valid_backup
                )
            )
            base_findings.extend(
                check_unembedded_archive_media(
                    target, max_file_bytes=max_file_bytes, backup_path=valid_backup
                )
            )
        return base_findings
    if suffix == ".docx":
        base_findings = inspect_docx(target, max_file_bytes=max_file_bytes).findings
        has_corrupt = any(f.code in ("DOCX_CORRUPT", "OOXML_UNSAFE") for f in base_findings)
        if base_findings and valid_backup is not None and not has_corrupt:
            backup_base = inspect_docx(valid_backup, max_file_bytes=max_file_bytes).findings
            base_findings = _subtract_baseline_findings(base_findings, backup_base)
        if not has_corrupt:
            base_findings.extend(
                check_archive_media_refs(
                    target, max_file_bytes=max_file_bytes, backup_path=valid_backup
                )
            )
        return base_findings
    if suffix in _ODF_MEDIA_ARCHIVE_EXTS:
        odf_findings = check_archive_media_refs(
            target, max_file_bytes=max_file_bytes, backup_path=valid_backup
        )
        if suffix == ".odp":
            odf_findings.extend(
                check_unembedded_archive_media(
                    target, max_file_bytes=max_file_bytes, backup_path=valid_backup
                )
            )
        return odf_findings
    if suffix == ".mlt":
        return _check_mlt_integrity(
            target,
            max_file_bytes=max_file_bytes,
            request_text=request_text,
            backup_path=valid_backup,
        )

    findings: list[IntegrityFinding] = []
    if suffix == ".pdf":
        findings = _check_pdf_integrity(target, max_file_bytes=max_file_bytes)
    elif suffix in (".csv", ".tsv"):
        findings = _check_csv_integrity(target, max_file_bytes=max_file_bytes)
    elif suffix in (".sqlite", ".sqlite3", ".db"):
        findings = _check_sqlite_integrity(target, max_file_bytes=max_file_bytes)
    elif suffix in TEXT_SYNTAX_EXTENSIONS or suffix == ".md":
        text_limit = min(max_file_bytes, DEFAULT_MAX_TEXT_BYTES)
        if st.st_size > text_limit:
            return []
        try:
            content = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return [
                IntegrityFinding(
                    code="TEXT_UNREADABLE",
                    severity="error",
                    path=str(target),
                    message=f"Cannot read text file: {exc}",
                    blocking=True,
                )
            ]
        if suffix == ".md":
            findings = _check_markdown_audit_checklist(str(target), content)
        else:
            findings = check_text_syntax(
                target, content, max_bytes=text_limit, backup_path=valid_backup
            )

    if (
        findings
        and valid_backup is not None
        and any(not _is_non_subtractable_integrity_code(f.code) for f in findings)
    ):
        backup_findings = check_artifact_integrity(
            valid_backup,
            max_file_bytes=max_file_bytes,
            request_text=request_text,
            backup_path=None,
        )
        findings = _subtract_baseline_findings(findings, backup_findings)
    return findings


def check_artifacts_batch(
    paths: Sequence[Path],
    *,
    max_files: int = 16,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_wall_ms: float = 250.0,
    request_text: str = "",
    pre_mutation_backups: Mapping[str, Path] | None = None,
) -> list[IntegrityFinding]:
    """Validate up to ``max_files`` artifacts within a wall-clock budget (milliseconds)."""
    findings: list[IntegrityFinding] = []
    seen: set[str] = set()
    deadline = time.monotonic() + (max(0.0, float(max_wall_ms)) / 1000.0)
    checked = 0

    for raw_path in paths:
        if checked >= max_files:
            break
        if checked > 0 and max_wall_ms > 0 and time.monotonic() >= deadline:
            break
        p = Path(raw_path)
        try:
            key = str(p.resolve())
        except OSError:
            key = str(p)
        if key in seen:
            continue
        seen.add(key)
        backup: Path | None = None
        if pre_mutation_backups:
            raw_backup = pre_mutation_backups.get(key) or pre_mutation_backups.get(str(p))
            if raw_backup is not None:
                backup = Path(raw_backup)
        findings.extend(
            check_artifact_integrity(
                p,
                max_file_bytes=max_file_bytes,
                request_text=request_text,
                backup_path=backup,
            )
        )
        checked += 1
    return findings


# ---------------------------------------------------------------------------
# Pre-mutation structural fingerprinting & preservation diff checks
# ---------------------------------------------------------------------------


def _strip_tex_cell_wrappers(text: str) -> str:
    """Unwrap common single-argument LaTeX styling macros around a table/list cell."""
    cleaned = text.strip()
    for _ in range(4):
        if len(cleaned) >= 2 and cleaned.startswith("$") and cleaned.endswith("$"):
            cleaned = cleaned[1:-1].strip()
            continue
        mc = _TEX_MULTICOLUMN_RE.match(cleaned)
        if mc is not None:
            cleaned = mc.group(1).strip()
            continue
        wrap = _TEX_SIMPLE_WRAPPER_RE.match(cleaned)
        if wrap is not None:
            cleaned = wrap.group(1).strip()
            continue
        break
    # Unescape LaTeX percent (`XX\%` -> `XX%`) after comment stripping has already run.
    return cleaned.replace(r"\%", "%").strip()


def _count_text_placeholders(text: str, *, is_tex: bool = False) -> int:
    """Count explicit template placeholders inside a table cell, list item, or slide run."""
    # Never matches prose em-dashes ``---`` inside normal sentences: ``---`` only
    # counts when it is the entire stripped cell/item value (or immediately follows
    # a trailing label colon like ``Entropy: ---``).
    cleaned = _strip_tex_cell_wrappers(text) if is_tex else text.strip()
    if not cleaned:
        return 0
    if _STANDALONE_PLACEHOLDER_RE.fullmatch(cleaned) is not None:
        return 1
    inline_hits = len(_INLINE_PLACEHOLDER_RE.findall(cleaned))
    if inline_hits > 0:
        return inline_hits
    if _TRAILING_COLON_PLACEHOLDER_RE.search(cleaned) is not None:
        return 1
    return 0


def _strip_tex_comments_and_verbatim(content: str) -> str:
    """Remove unescaped ``%`` comments and verbatim environment bodies from LaTeX text."""
    out_lines: list[str] = []
    in_verbatim_env: str | None = None
    for raw_line in content.splitlines():
        if in_verbatim_env is not None:
            end_marker = f"\\end{{{in_verbatim_env}}}"
            pos = raw_line.find(end_marker)
            if pos == -1:
                continue
            raw_line = raw_line[pos + len(end_marker) :]
            in_verbatim_env = None
        i = 0
        n = len(raw_line)
        kept: list[str] = []
        while i < n:
            if in_verbatim_env is not None:
                end_marker = f"\\end{{{in_verbatim_env}}}"
                pos = raw_line.find(end_marker, i)
                if pos == -1:
                    break
                in_verbatim_env = None
                i = pos + len(end_marker)
                continue
            ch = raw_line[i]
            if ch == "%" and _count_preceding_backslashes(raw_line, i) % 2 == 0:
                break
            if ch == "\\":
                env_match = re.match(r"\\begin\{([^{}]+)\}", raw_line[i:])
                if env_match is not None and env_match.group(1).strip() in _TEX_VERBATIM_ENVS:
                    in_verbatim_env = env_match.group(1).strip()
                    i += env_match.end()
                    continue
            kept.append(ch)
            i += 1
        out_lines.append("".join(kept))
    return "\n".join(out_lines)


def _split_unescaped_tex(text: str, delim: str) -> list[str]:
    """Split ``text`` on unescaped single-character ``delim`` (e.g. ``&``)."""
    parts: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == delim and _count_preceding_backslashes(text, i) % 2 == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return parts


def _extract_tex_env_bodies(cleaned_tex: str, target_envs: frozenset[str]) -> list[str]:
    """Return non-nested inner bodies for all environments whose name is in ``target_envs``."""
    bodies: list[str] = []
    token_re = re.compile(r"\\(begin|end)\{([^{}]+)\}")
    active_env: str | None = None
    active_depth = 0
    body_start = 0

    for match in token_re.finditer(cleaned_tex):
        kind = match.group(1)
        env_name = match.group(2).strip()
        if active_env is None:
            if kind == "begin" and env_name in target_envs:
                active_env = env_name
                active_depth = 1
                body_start = match.end()
        else:
            if env_name == active_env:
                if kind == "begin":
                    active_depth += 1
                else:
                    active_depth -= 1
                    if active_depth == 0:
                        bodies.append(cleaned_tex[body_start : match.start()])
                        active_env = None
    return bodies


def _count_tex_placeholders(cleaned_tex: str) -> int:
    """Count placeholder markers inside LaTeX table cells and ``\\item`` values only."""
    count = 0

    # 1. Table cells inside tabular/tabular*/tabularx/longtable environments.
    for body in _extract_tex_env_bodies(cleaned_tex, _TEX_TABLE_ENV_NAMES):
        # Skip optional column specifiers at the start of tabular (`{lcc}` / `[t]{lcc}`).
        trimmed = body.lstrip()
        while trimmed.startswith(("[", "{")):
            open_ch = trimmed[0]
            close_ch = "]" if open_ch == "[" else "}"
            depth = 0
            end_idx = -1
            for idx, ch in enumerate(trimmed):
                if ch == open_ch:
                    depth += 1
                elif ch == close_ch:
                    depth -= 1
                    if depth == 0:
                        end_idx = idx
                        break
            if end_idx == -1:
                break
            trimmed = trimmed[end_idx + 1 :].lstrip()

        rows = re.split(r"\\\\(?:\s*\[[^\]]*\])?|\\tabularnewline\b", trimmed)
        for row in rows:
            row_clean = _TEX_TABLE_RULE_RE.sub("", row).strip()
            if not row_clean:
                continue
            for cell in _split_unescaped_tex(row_clean, "&"):
                cell_clean = _TEX_TABLE_RULE_RE.sub("", cell).strip()
                if cell_clean:
                    count += _count_text_placeholders(cell_clean, is_tex=True)

    # 2. List items inside itemize/enumerate environments.
    item_re = re.compile(r"\\item\b")
    for body in _extract_tex_env_bodies(cleaned_tex, _TEX_LIST_ENV_NAMES):
        starts = [m.end() for m in item_re.finditer(body)]
        for idx, start in enumerate(starts):
            end = starts[idx + 1] - len(r"\item") if idx + 1 < len(starts) else len(body)
            item_text = body[start:end].strip()
            # Only strip optional `\item[label]` when immediately attached with no space
            # and followed by real item text (so `\item [TBD]` stays intact as a placeholder).
            if body[start : start + 1] == "[":
                close_pos = item_text.find("]")
                if close_pos != -1 and item_text[close_pos + 1 :].strip():
                    item_text = item_text[close_pos + 1 :].strip()
            if item_text:
                count += _count_text_placeholders(item_text, is_tex=True)

    return count


#: Direct PPTX slide element tags whose identities are tracked to detect
#: destructive slide shape wipes/rebuilds.
_PPTX_SHAPE_ELEMENT_TAGS: frozenset[str] = frozenset(
    {"sp", "pic", "graphicFrame", "grpSp", "cxnSp"}
)
#: Non-visual property container tags carrying ``<p:cNvPr>`` on slide elements.
_PPTX_NV_PR_TAGS: frozenset[str] = frozenset(
    {"nvSpPr", "nvPicPr", "nvGraphicFramePr", "nvGrpSpPr", "nvCxnSpPr"}
)
#: Generator substrings in ``docProps/app.xml`` ``<Application>`` indicating a
#: LibreOffice / OpenOffice Impress export (which monotonically renumbers
#: ``cNvPr/@id`` attributes via ``ShapeExport::GetNewShapeID``).
_LIBREOFFICE_APP_MARKERS: tuple[str, ...] = ("libreoffice", "impress", "openoffice")
#: Request phrasing explicitly asking for a brand-new/separate deliverable file
#: or forbidding mutation of the original input (exempts ``DELIVERABLE_ORPHAN_RENAME``).
#: Deliberately excludes bare singular ``slide``/``sheet``/``chart`` so requests
#: like "add a new slide" still enforce in-place updates of the existing file.
_REQUEST_NEW_DELIVERABLE_RE = re.compile(
    r"\b(?:"
    r"(?:create|make|build|generate|write|save|output|produce)\s+"
    r"(?:a\s+|an\s+)?(?:new|separate|fresh|standalone)\s+"
    r"(?:[\w-]+\s+){0,2}"
    r"(?:file|workbook|spreadsheet|deck|presentation|slide\s+deck|document|doc|report|copy)"
    r"|save\s+(?:a\s+)?copy"
    r"|do\s+not\s+(?:modify|edit|overwrite|touch|change|alter)"
    r"|don't\s+(?:modify|edit|overwrite|touch|change|alter)"
    r"|leave\s+(?:the\s+)?(?:original|existing|source)\s+"
    r"(?:[\w-]+\s+)?(?:untouched|intact|unchanged)"
    r")\b",
    re.IGNORECASE,
)
#: Request phrasing explicitly mentioning hiding slides (exempts
#: ``PPTX_UNREQUESTED_HIDDEN_SLIDES``).
_REQUEST_HIDE_SLIDES_RE = re.compile(r"\b(?:hide|hidden)\b", re.IGNORECASE)
#: Request phrasing explicitly asking to remove/disable/clear/strip slide transitions
#: (exempts ``PPTX_TRANSITIONS_WIPED``).
_REQUEST_REMOVE_TRANSITIONS_RE = re.compile(
    r"\b(?:"
    r"(?:remove|disable|clear|strip|delete|drop|turn\s+off|eliminate|no)\s+"
    r"(?:(?:all|any|the|slide|existing|morph|page)\s+){0,2}"
    r"transitions?"
    r"|transitions?\s+(?:removed|disabled|cleared|stripped|deleted|off|none)"
    r"|without\s+(?:any\s+)?(?:slide\s+)?transitions?"
    r")\b",
    re.IGNORECASE,
)
#: Request phrasing explicitly asking to remove, filter, drop, or subset chart
#: series/bars/departments/categories/data points (exempts ``OOXML_CHART_DATA_WIPED``).
_REQUEST_REDUCE_CHART_DATA_RE = re.compile(
    r"\b(?:"
    r"(?:remove|drop|delete|exclude|omit|filter(?:\s+out)?|subset|keep\s+only|show\s+only|"
    r"only\s+(?:show|include|plot|display|keep)|limit\s+(?:the\s+chart\s+)?to)\s+"
    r"(?:(?!\b(?:file|files|slide|slides|sheet|sheets|row|rows|paragraph|comment|draft|"
    r"temp|temporary)\b)[\w'&/-]+\s+){0,4}"
    r"(?:chart\s+)?(?:series|bars?|departments?|categories|category|data\s*points?|"
    r"slices?|segments?|top\s+\d+)"
    r"|(?:show|plot|display|keep|include)\s+only\s+(?:the\s+)?(?:top|bottom|first|last)\s+\d+"
    r"|filter\s+(?:the\s+)?chart(?:\s+(?:data|series|bars?|to))?"
    r"|(?:clear|blank(?:\s+out)?|zero(?:\s+out)?)\s+(?:the\s+)?chart\s+"
    r"(?:data|values|series|bars?)"
    r")\b",
    re.IGNORECASE,
)
#: Request phrasing explicitly asking to flatten formulas into static/hardcoded values
#: (exempts ``XLSX_FORMULAS_WIPED``).
_REQUEST_FLATTEN_FORMULAS_RE = re.compile(
    r"\b(?:"
    r"paste\s+(?:as\s+)?values"
    r"|hard[\s-]?cod(?:e|ed|ing)"
    r"|static\s+values?"
    r"|(?:remove|strip|clear|delete|replace|flatten|convert)\s+"
    r"(?:(?:all|the|existing)\s+)?formulas?"
    r"|values[\s-]+only"
    r")\b",
    re.IGNORECASE,
)
#: Request phrasing explicitly asking to convert static/hardcoded input numbers
#: into formulas or rebuild a workbook (exempts
#: ``XLSX_INPUT_CELLS_OVERWRITTEN_WITH_FORMULAS``).
_REQUEST_CONVERT_TO_FORMULAS_RE = re.compile(
    r"\b(?:replace|convert|change|turn|rewrite)\b.{0,40}"
    r"\b(?:hardcoded|static|numeric|numbers?|values?|totals?|inputs?)\b.{0,30}\bformulas?\b"
    r"|\b(?:rebuild|recreate|restructure|rewrite|recalculate\s+with\s+formulas)\b"
    r".{0,30}\b(?:workbook|spreadsheet|sheet|table|model)\b",
    re.IGNORECASE,
)
#: Request phrasing explicitly asking to delete/remove rows or summary/total
#: footers or restructure a table (exempts ``XLSX_SUMMARY_ROW_DELETED``).
_REQUEST_REMOVE_ROWS_OR_RESTRUCTURE_RE = re.compile(
    r"\b(?:delete|remove|drop|strip|clear|omit|exclude)\b.{0,35}"
    r"\b(?:row|rows|total|totals|subtotal|summary|footer|bottom)\b"
    r"|\b(?:rebuild|recreate|restructure|filter\s+out)\b",
    re.IGNORECASE,
)
#: Request phrasing explicitly asking to redesign/rebuild a presentation from
#: scratch with a new layout/template (exempts ``PPTX_TEMPLATE_WIPED`` Rule 1b).
_REQUEST_REDESIGN_PPTX_RE = re.compile(
    r"\b(?:redesign|rebuild|recreate|rewrite|remake|start\s+from\s+scratch|"
    r"from\s+scratch|new\s+(?:layout|design|theme|template)|"
    r"replace\s+all\s+slides|restructure\s+(?:the\s+)?(?:deck|presentation|slides))\b",
    re.IGNORECASE,
)
#: Summary/total row labels in columns A-C excluded from raw input-cell checks
#: so converting hardcoded Total/Average rows into ``=SUM(...)``/``=AVERAGE(...)``
#: never false-triggers ``XLSX_INPUT_CELLS_OVERWRITTEN_WITH_FORMULAS``.
_XLSX_SUMMARY_ROW_LABEL_RE = re.compile(
    r"^\s*(?:grand\s+total|total|subtotal|sub-total|overall\s+total|summary|"
    r"net\s+total|combined\s+total|all\s+items|average|avg|sum|net|balance)\b",
    re.IGNORECASE,
)
#: Stricter summary/total row labels monitored for accidental deletion in
#: ``XLSX_SUMMARY_ROW_DELETED``.
_XLSX_STRICT_SUMMARY_LABEL_RE = re.compile(
    r"^\s*(?:grand\s+total|total|subtotal|sub-total|overall\s+total|summary|"
    r"net\s+total|combined\s+total)\b",
    re.IGNORECASE,
)
#: Request phrasing explicitly asking to convert LaTeX lists/bullets to prose or remove lists
#: (exempts list-wipe checks in ``TEX_TEMPLATE_STRUCTURE_WIPED`` / ``TEX_STRUCTURE_DROPPED``).
_REQUEST_REMOVE_TEX_LISTS_RE = re.compile(
    r"\b(?:"
    r"(?:convert|turn|change|rewrite|flatten|replace)\s+"
    r"(?:(?:the|all|any|existing|bullet(?:ed)?|numbered|itemized|description)\s+){0,3}"
    r"(?:lists?|bullets?|bullet\s+points?|itemize|enumerate|description)\s+"
    r"(?:in)?to\s+(?:plain\s+)?(?:prose|paragraphs?|sentences?|narrative|running\s+text|text)"
    r"|(?:remove|delete|drop|eliminate|strip|no)\s+"
    r"(?:(?:the|all|any|existing|bullet(?:ed)?|numbered|itemized|description)\s+){0,2}"
    r"(?:lists?|bullets?|bullet\s+points?|itemize|enumerate|description)"
    r"|without\s+(?:any\s+)?(?:bullet(?:ed)?\s+)?(?:lists?|bullets?|itemize|enumerate|description)"
    r")\b",
    re.IGNORECASE,
)
#: Request phrasing explicitly asking to add/remove/merge/split table columns
#: (exempts tabular column-spec checks in ``TEX_TEMPLATE_STRUCTURE_WIPED``).
_REQUEST_CHANGE_TEX_TABLE_COLS_RE = re.compile(
    r"\b(?:"
    r"(?:add|insert|append|remove|delete|drop|merge|combine|split|collapse)\s+"
    r"(?:(?!\b(?:placeholders?|dash(?:es)?|todos?|tbds?|blanks?|rows?|values?|"
    r"entries|cells?)\b)[\w'-]+\s+){0,3}"
    r"columns?"
    r"|columns?\s+(?:added|removed|deleted|dropped|merged|combined|split)"
    r")\b",
    re.IGNORECASE,
)
#: Request phrasing explicitly asking to remove/drop/merge tables or figures
#: (exempts table/figure drops in ``TEX_STRUCTURE_DROPPED`` / ``MD_STRUCTURE_DROPPED``).
_REQUEST_REMOVE_TEX_TABLES_RE = re.compile(
    r"\b(?:"
    r"(?:remove|delete|drop|eliminate|strip|merge|combine|consolidate|collapse|replace|no)\s+"
    r"(?:(?:the|all|any|existing|extra|duplicate|unused|redundant|old)\s+){0,3}"
    r"(?:tables?|tabulars?|figures?|charts?|diagrams?)"
    r"|(?:convert|turn|flatten)\s+(?:(?:the|all|any|existing)\s+){0,2}"
    r"(?:tables?|tabulars?)\s+(?:in)?to\s+(?:plain\s+)?(?:prose|text|lists?|paragraphs?)"
    r"|without\s+(?:any\s+)?(?:tables?|tabulars?|figures?)"
    r")\b",
    re.IGNORECASE,
)
#: Request phrasing explicitly asking to remove/drop/merge sections or headings
#: (exempts ``TEX_SECTION_DROPPED`` / ``MD_STRUCTURE_DROPPED`` heading checks).
_REQUEST_REMOVE_TEX_SECTIONS_RE = re.compile(
    r"\b(?:"
    r"(?:remove|delete|drop|eliminate|strip|merge|combine|consolidate|collapse|prune|trim)\s+"
    r"(?:(?:the|all|any|existing|extra|unused|redundant|old|empty)\s+){0,3}"
    r"(?:sections?|subsections?|headings?|headers?|chapters?|parts?)"
    r"|(?:sections?|subsections?|headings?)\s+(?:removed|deleted|dropped|merged|combined)"
    r")\b",
    re.IGNORECASE,
)
_TEX_TABULAR_BEGIN_RE = re.compile(r"\\begin\{(tabular\*?|tabularx|tabulary|longtable)\}")
_TEX_SECTION_HEADING_RE = re.compile(r"\\(?:sub)?section\*?\s*(?:\[[^\]]*\])?\s*\{")
_MD_ATX_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+\S")
_MD_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+\S")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")


def _is_pptx_slide_hidden(slide_root: ET.Element) -> bool:
    """Return True when a ``<p:sld>`` root declares ``show="0"`` or ``show="false"``."""
    if _local_name(slide_root.tag) != "sld":
        return False
    raw_show = slide_root.attrib.get("show")
    if raw_show is None:
        return False
    return raw_show.strip().lower() in ("0", "false")


def _slide_has_transition(slide_root: ET.Element) -> bool:
    """Return True when a slide carries an active ``<p:transition>`` element."""
    return any(
        _local_name(elem.tag) == "transition" for elem in _iter_active_ooxml_descendants(slide_root)
    )


def _is_unrequested_hidden_slides(
    slide_count: int,
    hidden_slide_count: int,
    *,
    pre_hidden_slide_count: int = 0,
    request_text: str = "",
) -> bool:
    """Return True when newly hidden slides cross the blocking threshold unrequested."""
    # Requires at least one newly hidden slide relative to ``pre_hidden_slide_count``,
    # and either ``>= 2`` newly hidden slides or at least half of all slides hidden
    # (which also catches hiding the sole slide of a 1-slide deck).
    newly_hidden = hidden_slide_count - pre_hidden_slide_count
    if slide_count <= 0 or newly_hidden <= 0:
        return False
    if not (newly_hidden >= 2 or hidden_slide_count * 2 >= slide_count):
        return False
    if request_text and _REQUEST_HIDE_SLIDES_RE.search(request_text) is not None:
        return False
    return True


def _count_chart_num_cache_points(chart_root: ET.Element) -> tuple[int, int, int]:
    """Return ``(numeric_points, nonzero_points, uncached_numref_count)`` for a chart."""
    # Counts finite numeric ``<c:pt><c:v>`` values inside BOTH ``<c:numCache>``
    # and ``<c:numLit>`` (ECMA-376 §21.2.2.122), and tracks ``<c:numRef>``
    # elements carrying a non-empty formula reference ``<c:f>`` without an
    # embedded ``<c:numCache>`` child (standard ``openpyxl`` ``Reference(...)``
    # output).
    numeric_points = 0
    nonzero_points = 0
    uncached_numref_count = 0
    for elem in chart_root.iter():
        local = _local_name(elem.tag)
        if local == "numRef":
            has_cache = False
            has_formula = False
            for child in elem:
                clocal = _local_name(child.tag)
                if clocal == "numCache":
                    has_cache = True
                elif clocal == "f" and (child.text or "").strip():
                    has_formula = True
            if has_formula and not has_cache:
                uncached_numref_count += 1
            continue
        if local not in ("numCache", "numLit"):
            continue
        for pt in elem:
            if _local_name(pt.tag) != "pt":
                continue
            v_elem = next((c for c in pt if _local_name(c.tag) == "v"), None)
            if v_elem is None or v_elem.text is None:
                continue
            raw = v_elem.text.strip()
            if not raw:
                continue
            try:
                val = float(raw)
            except ValueError:
                continue
            if not math.isfinite(val):
                continue
            numeric_points += 1
            if abs(val) > 1e-12:
                nonzero_points += 1
    return numeric_points, nonzero_points, uncached_numref_count


def _consume_tex_group(
    text: str,
    pos: int,
    open_ch: str,
    close_ch: str,
) -> tuple[str, int] | None:
    """Consume a balanced ``open_ch...close_ch`` group starting at/after whitespace at ``pos``."""
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    if pos >= n or text[pos] != open_ch:
        return None
    depth = 0
    start = pos + 1
    idx = pos
    while idx < n:
        ch = text[idx]
        if ch == open_ch and _count_preceding_backslashes(text, idx) % 2 == 0:
            depth += 1
        elif ch == close_ch and _count_preceding_backslashes(text, idx) % 2 == 0:
            depth -= 1
            if depth == 0:
                return text[start:idx], idx + 1
        idx += 1
    return None


def _count_tex_col_spec(
    spec: str,
    *,
    allow_tabulary_cols: bool = False,
    _depth: int = 0,
) -> int:
    """Count tabular columns from a LaTeX column specification string."""
    # Counts ``l``, ``c``, ``r``, ``p{...}``, ``m{...}``, ``b{...}``, ``X``, and
    # ``S`` (including optional ``S[...]``), plus ``L``/``C``/``R``/``J`` when
    # ``allow_tabulary_cols=True``, ignores ``|``, ``@{...}``, ``>{...}``,
    # ``<{...}``, and ``!{...}``, and expands bounded ``*{N}{...}`` repeat groups.
    if _depth > 8 or not spec:
        return 0
    count = 0
    i = 0
    n = len(spec)
    while i < n:
        ch = spec[i]
        if ch.isspace() or ch == "|":
            i += 1
            continue
        if ch in ("@", ">", "<", "!"):
            grp = _consume_tex_group(spec, i + 1, "{", "}")
            i = grp[1] if grp is not None else i + 1
            continue
        if ch == "*":
            cnt_grp = _consume_tex_group(spec, i + 1, "{", "}")
            if cnt_grp is None:
                i += 1
                continue
            sub_grp = _consume_tex_group(spec, cnt_grp[1], "{", "}")
            if sub_grp is None:
                i = cnt_grp[1]
                continue
            try:
                repeat_n = int(cnt_grp[0].strip())
            except ValueError:
                repeat_n = 0
            if 0 < repeat_n <= 256:
                count += repeat_n * _count_tex_col_spec(
                    sub_grp[0],
                    allow_tabulary_cols=allow_tabulary_cols,
                    _depth=_depth + 1,
                )
            i = sub_grp[1]
            continue
        if ch in ("p", "m", "b"):
            count += 1
            grp = _consume_tex_group(spec, i + 1, "{", "}")
            i = grp[1] if grp is not None else i + 1
            continue
        if ch == "S":
            count += 1
            opt = _consume_tex_group(spec, i + 1, "[", "]")
            i = opt[1] if opt is not None else i + 1
            continue
        if ch in ("l", "c", "r", "X") or (allow_tabulary_cols and ch in ("L", "C", "R", "J")):
            count += 1
            i += 1
            continue
        if ch == "{":
            grp = _consume_tex_group(spec, i, "{", "}")
            i = grp[1] if grp is not None else i + 1
            continue
        i += 1
    return count


def _extract_tex_tabular_col_specs(cleaned_tex: str) -> tuple[int, ...]:
    """Return ordered column counts for LaTeX tabular/tabular*/tabularx/tabulary/longtable."""
    specs: list[int] = []
    for match in _TEX_TABULAR_BEGIN_RE.finditer(cleaned_tex):
        env_name = match.group(1)
        pos = match.end()
        if env_name in ("tabular*", "tabularx", "tabulary"):
            width_grp = _consume_tex_group(cleaned_tex, pos, "{", "}")
            if width_grp is None:
                continue
            pos = width_grp[1]
        opt_pos = _consume_tex_group(cleaned_tex, pos, "[", "]")
        if opt_pos is not None:
            pos = opt_pos[1]
        spec_grp = _consume_tex_group(cleaned_tex, pos, "{", "}")
        if spec_grp is None:
            continue
        col_count = _count_tex_col_spec(
            spec_grp[0],
            allow_tabulary_cols=(env_name == "tabulary"),
        )
        if col_count > 0:
            specs.append(col_count)
    return tuple(specs)


def _iter_active_ooxml_children(container: ET.Element) -> Iterable[ET.Element]:
    """Yield direct child elements while unwrapping ``<mc:AlternateContent>``."""
    # For each ``<mc:AlternateContent>`` branch, selects the first ``<mc:Choice>``
    # containing a ``chart`` element (e.g. Office 2016+ ``<cx:chart>``), otherwise
    # the first ``<mc:Choice>``, falling back to ``<mc:Fallback>`` only when no
    # ``<mc:Choice>`` exists. Never yields both ``Choice`` and ``Fallback``,
    # preventing double-counting shapes or charts.
    for child in container:
        if _local_name(child.tag) == "AlternateContent":
            choices = [c for c in child if _local_name(c.tag) == "Choice"]
            if choices:
                selected = next(
                    (
                        choice
                        for choice in choices
                        if any(_local_name(el.tag) == "chart" for el in choice.iter())
                    ),
                    choices[0],
                )
                yield from _iter_active_ooxml_children(selected)
            else:
                fallback = next((c for c in child if _local_name(c.tag) == "Fallback"), None)
                if fallback is not None:
                    yield from _iter_active_ooxml_children(fallback)
        else:
            yield child


def _iter_active_ooxml_descendants(root: ET.Element) -> Iterable[ET.Element]:
    """Depth-first walk over ``root`` respecting active ``<mc:AlternateContent>`` branches."""
    for child in _iter_active_ooxml_children(root):
        yield child
        yield from _iter_active_ooxml_descendants(child)


def _extract_pptx_element_shape_identity(elem: ET.Element) -> str | None:
    """Return ``"<kind>|<id>|<geom>|<ph_type>|<name>"`` for a PPTX slide element."""
    # Encoding tag kind, preset geometry / ``txBox`` / frame kind, and placeholder
    # type alongside ``cNvPr/@id`` and ``cNvPr/@name`` prevents collisions when
    # wiping template shapes and redrawing synthetic rectangles/ovals/lines while
    # keeping in-place text/table/chart edits 100% preserved. Placing ``name``
    # last makes ``split("|", 4)`` lossless even if ``name`` contains ``|``.
    kind = _local_name(elem.tag)
    id_attr = ""
    name_attr = ""
    geom = ""
    ph_type = ""

    nv_pr_container: ET.Element | None = None
    sp_pr: ET.Element | None = None
    for child in elem:
        clocal = _local_name(child.tag)
        if clocal in _PPTX_NV_PR_TAGS and nv_pr_container is None:
            nv_pr_container = child
        elif clocal == "spPr" and sp_pr is None:
            sp_pr = child

    if nv_pr_container is not None:
        for sub in nv_pr_container:
            slocal = _local_name(sub.tag)
            if slocal == "cNvPr":
                id_attr = (sub.attrib.get("id") or "").strip()
                name_attr = (sub.attrib.get("name") or "").strip()
            elif slocal == "cNvSpPr":
                tx_box = (sub.attrib.get("txBox") or "").strip().lower()
                if tx_box in ("1", "true"):
                    geom = "textBox"
            elif slocal == "nvPr":
                ph = next((c for c in sub if _local_name(c.tag) == "ph"), None)
                if ph is not None:
                    p_type = (ph.attrib.get("type") or "").strip().lower()
                    p_idx = (ph.attrib.get("idx") or "").strip()
                    if p_type and p_idx:
                        ph_type = f"{p_type}:{p_idx}"
                    elif p_type:
                        ph_type = p_type
                    elif p_idx:
                        ph_type = f"idx{p_idx}"
                    else:
                        ph_type = "ph"

    if not id_attr and not name_attr:
        return None

    if not geom and kind in ("sp", "cxnSp") and sp_pr is not None:
        prst = next((c for c in sp_pr if _local_name(c.tag) == "prstGeom"), None)
        if prst is not None:
            geom = (prst.attrib.get("prst") or "").strip()
        elif any(_local_name(c.tag) == "custGeom" for c in sp_pr):
            geom = "custGeom"
    elif kind == "graphicFrame":
        for sub in _iter_active_ooxml_descendants(elem):
            slocal = _local_name(sub.tag)
            if slocal == "chart":
                geom = "chart"
                break
            if slocal == "tbl":
                geom = "tbl"
                break

    return f"{kind}|{id_attr}|{geom}|{ph_type}|{name_attr}"


def _pptx_shape_idless_key(ident: str) -> tuple[str, str, str, str]:
    """Return ``(kind, geom, ph_type, normalized_name)`` stripping ``cNvPr/@id``."""
    parts = ident.split("|", 4)
    if len(parts) == 5:
        return (parts[0], parts[2], parts[3], parts[4].strip().lower())
    # Backwards-compatible fallback for legacy ``"<id>:<name>"`` fingerprints.
    name = ident.split(":", 1)[1].strip().lower() if ":" in ident else ident.strip().lower()
    return ("", "", "", name)


def _pptx_shape_nonempty_name(ident: str) -> str:
    """Return normalized non-empty shape name from a tracked PPTX shape identity."""
    parts = ident.split("|", 4)
    if len(parts) == 5:
        return parts[4].strip().lower()
    return ident.split(":", 1)[1].strip().lower() if ":" in ident else ""


def _collect_pptx_slide_shape_ids(sp_tree: ET.Element) -> tuple[str, ...]:
    """Collect structured shape identities for all active direct and nested slide shapes."""
    # Skips the root ``<p:spTree>/<p:nvGrpSpPr>`` container (``id="1"``) because
    # only direct/nested ``<p:sp>``, ``<p:pic>``, ``<p:graphicFrame>``,
    # ``<p:grpSp>``, and ``<p:cxnSp>`` elements (including active
    # ``<mc:AlternateContent>`` branches) are inspected.
    ids: list[str] = []

    def _walk(container: ET.Element) -> None:
        for child in _iter_active_ooxml_children(container):
            local = _local_name(child.tag)
            if local not in _PPTX_SHAPE_ELEMENT_TAGS:
                continue
            ident = _extract_pptx_element_shape_identity(child)
            if ident is not None:
                ids.append(ident)
            if local == "grpSp":
                _walk(child)

    _walk(sp_tree)
    return tuple(ids)


def _count_pptx_slide_metrics(
    sp_tree: ET.Element,
    slide_rels: Sequence[_OoxmlRel],
    *,
    chart_targets_out: list[str] | None = None,
) -> tuple[int, int, int, int, int]:
    """Return ``(shape_count, chart_count, image_count, table_count, placeholder_count)``."""
    # Counts ONLY active chart and image references inside ``sp_tree`` (including
    # nested ``<p:grpSp>`` and active ``<mc:AlternateContent>`` branches). Does
    # NOT take ``max(xml_count, rel_count)`` against ``slide_rels``, because
    # deleting a chart or picture in ``python-pptx`` via ``el.getparent().remove(el)``
    # removes the XML shape from ``slideN.xml`` while leaving an orphaned
    # relationship entry in ``slideN.xml.rels``. When ``chart_targets_out`` is
    # provided, appends each resolved active chart target path for exact active
    # chart scoping.
    shape_count = 0
    active_charts = 0
    active_images = 0
    table_count = 0
    placeholder_count = 0

    chart_rel_by_id: dict[str, str] = {
        rel.rel_id: rel.resolved_target
        for rel in slide_rels
        if not rel.external
        and rel.rel_id
        and (rel.rel_type.lower().endswith("/chart") or rel.rel_type.lower().endswith("/chartex"))
    }
    chart_rel_ids: set[str] = set(chart_rel_by_id)
    all_rel_ids: set[str] = {rel.rel_id for rel in slide_rels if rel.rel_id}
    image_rel_ids: set[str] = {
        rel.rel_id
        for rel in slide_rels
        if not rel.external
        and rel.rel_id
        and (
            rel.rel_type.lower().endswith("/image")
            or rel.resolved_target.lower().startswith("ppt/media/")
        )
    }

    def _walk(container: ET.Element) -> None:
        nonlocal shape_count, active_charts, active_images, table_count, placeholder_count
        for child in _iter_active_ooxml_children(container):
            local = _local_name(child.tag)
            if local == "sp":
                shape_count += 1
                tx_body = next((c for c in child if _local_name(c.tag) == "txBody"), None)
                if tx_body is not None:
                    for para in _extract_txbody_paragraphs(tx_body):
                        placeholder_count += _count_text_placeholders(para)
                if image_rel_ids:
                    for sub in _iter_active_ooxml_descendants(child):
                        if _local_name(sub.tag) != "blip":
                            continue
                        embed_id = _attr_by_local(sub, "embed") or _attr_by_local(sub, "link") or ""
                        if embed_id in image_rel_ids:
                            active_images += 1
            elif local == "cxnSp":
                shape_count += 1
            elif local == "pic":
                shape_count += 1
                active_images += 1
            elif local == "graphicFrame":
                shape_count += 1
                frame_charts = 0
                graphic_data_nodes: list[ET.Element] = []
                for sub in _iter_active_ooxml_descendants(child):
                    slocal = _local_name(sub.tag)
                    if slocal == "chart":
                        rid = _rel_id_attr(sub)
                        if (
                            not rid
                            or not slide_rels
                            or rid in chart_rel_ids
                            or rid not in all_rel_ids
                        ):
                            frame_charts += 1
                            if chart_targets_out is not None and rid in chart_rel_by_id:
                                chart_targets_out.append(chart_rel_by_id[rid])
                    elif slocal == "graphicData":
                        graphic_data_nodes.append(sub)
                    elif slocal == "tbl":
                        table_count += 1
                        for row in _extract_pptx_table(sub):
                            for cell in row:
                                placeholder_count += _count_text_placeholders(cell)
                if frame_charts == 0 and chart_rel_ids:
                    # Fallback for graphicData children that reference a chart rel directly.
                    matched_rids: set[str] = set()
                    for gdata in graphic_data_nodes:
                        for sub in _iter_active_ooxml_descendants(gdata):
                            rid = _rel_id_attr(sub)
                            if rid and rid in chart_rel_ids and rid not in matched_rids:
                                matched_rids.add(rid)
                                frame_charts += 1
                                if chart_targets_out is not None:
                                    chart_targets_out.append(chart_rel_by_id[rid])
                active_charts += frame_charts
            elif local == "grpSp":
                _walk(child)

    _walk(sp_tree)
    return (
        shape_count,
        active_charts,
        active_images,
        table_count,
        placeholder_count,
    )


def _fingerprint_pptx(path: Path) -> StructuralFingerprint | None:
    budget = XmlReadBudget()
    with zipfile.ZipFile(path, "r") as zf:
        member_map = _validate_zip_archive(zf)
        pres_info = _lookup_member(member_map, "ppt/presentation.xml")
        if pres_info is None:
            return None
        pres_root = safe_parse_xml_bytes(
            safe_read_zip_member(zf, pres_info, budget=budget),
            context="ppt/presentation.xml",
        )
        pres_rels = _parse_rels(zf, member_map, "ppt/presentation.xml", budget)
        rel_by_id = {r.rel_id: r for r in pres_rels if not r.external}

        slide_members: list[str] = []
        for elem in pres_root.iter():
            if _local_name(elem.tag) != "sldId":
                continue
            rel = rel_by_id.get(_rel_id_attr(elem))
            if rel is not None:
                slide_members.append(rel.resolved_target)
        if not slide_members:
            slide_members = sorted(
                (
                    name
                    for name in member_map
                    if re.match(r"^ppt/slides/slide\d+\.xml$", name, re.IGNORECASE)
                ),
                key=_natural_sort_key,
            )

        is_libreoffice_saved = False
        app_info = _lookup_member(member_map, "docProps/app.xml")
        if app_info is not None:
            try:
                app_root = safe_parse_xml_bytes(
                    safe_read_zip_member(zf, app_info, budget=budget),
                    context="docProps/app.xml",
                )
            except ET.ParseError:
                app_root = None
            if app_root is not None:
                for elem in app_root.iter():
                    if _local_name(elem.tag) == "Application":
                        app_text = (elem.text or "").strip().lower()
                        if any(marker in app_text for marker in _LIBREOFFICE_APP_MARKERS):
                            is_libreoffice_saved = True
                        break

        metrics: list[tuple[int, int, int, int]] = []
        shape_ids_per_slide: list[tuple[str, ...]] = []
        active_chart_targets: list[str] = []
        total_placeholders = 0
        hidden_slide_count = 0
        transition_count = 0
        for slide_member in slide_members:
            slide_info = _lookup_member(member_map, slide_member)
            if slide_info is None:
                metrics.append((0, 0, 0, 0))
                shape_ids_per_slide.append(())
                continue
            slide_root = safe_parse_xml_bytes(
                safe_read_zip_member(zf, slide_info, budget=budget),
                context=slide_member,
            )
            if _is_pptx_slide_hidden(slide_root):
                hidden_slide_count += 1
            if _slide_has_transition(slide_root):
                transition_count += 1
            slide_rels = _parse_rels(zf, member_map, slide_member, budget)
            sp_tree = next((e for e in slide_root.iter() if _local_name(e.tag) == "spTree"), None)
            if sp_tree is None:
                metrics.append((0, 0, 0, 0))
                shape_ids_per_slide.append(())
                continue
            shapes, charts, images, tables, placeholders = _count_pptx_slide_metrics(
                sp_tree,
                slide_rels,
                chart_targets_out=active_chart_targets,
            )
            metrics.append((shapes, charts, images, tables))
            shape_ids_per_slide.append(_collect_pptx_slide_shape_ids(sp_tree))
            total_placeholders += placeholders

        total_charts = sum(m[1] for m in metrics)
        chart_numeric_points = 0
        chart_nonzero_points = 0
        chart_uncached_numref_count = 0
        resolved_pptx_charts: list[str] = []
        seen_pptx_charts: set[str] = set()
        for target in active_chart_targets:
            c_info = _lookup_member(member_map, target)
            if c_info is None:
                continue
            c_key = posixpath.normpath(c_info.filename.lstrip("/"))
            if c_key not in seen_pptx_charts:
                seen_pptx_charts.add(c_key)
                resolved_pptx_charts.append(c_key)
        # Only fall back to scanning unreferenced ppt/charts/chart*.xml archive
        # members when active slides declare charts without resolvable slide rels
        # (prevents orphan chart XML pruned on save from firing OOXML_CHART_DATA_WIPED).
        if resolved_pptx_charts:
            pptx_chart_members = resolved_pptx_charts
        elif total_charts > 0:
            pptx_chart_members = sorted(
                (name for name in member_map if _PPTX_CHART_RE.match(name)),
                key=_natural_sort_key,
            )
        else:
            pptx_chart_members = []
        for chart_name in pptx_chart_members:
            try:
                c_root = safe_parse_xml_bytes(
                    safe_read_zip_member(zf, member_map[chart_name], budget=budget),
                    context=chart_name,
                )
            except ET.ParseError:
                continue
            pts, nz, uncached = _count_chart_num_cache_points(c_root)
            chart_numeric_points += pts
            chart_nonzero_points += nz
            chart_uncached_numref_count += uncached

    return StructuralFingerprint(
        kind="pptx",
        slide_count=len(metrics),
        slide_metrics=tuple(metrics),
        slide_shape_ids=tuple(shape_ids_per_slide),
        total_charts=total_charts,
        image_count=sum(m[2] for m in metrics),
        table_count=sum(m[3] for m in metrics),
        placeholder_count=total_placeholders,
        is_libreoffice_saved=is_libreoffice_saved,
        hidden_slide_count=hidden_slide_count,
        transition_count=transition_count,
        chart_numeric_points=chart_numeric_points,
        chart_nonzero_points=chart_nonzero_points,
        chart_uncached_numref_count=chart_uncached_numref_count,
    )


def _fingerprint_xlsx(path: Path) -> StructuralFingerprint | None:
    budget = XmlReadBudget()
    with zipfile.ZipFile(path, "r") as zf:
        member_map = _validate_zip_archive(zf)
        wb_info = _lookup_member(member_map, "xl/workbook.xml")
        if wb_info is None:
            return None
        wb_root = safe_parse_xml_bytes(
            safe_read_zip_member(zf, wb_info, budget=budget),
            context="xl/workbook.xml",
        )
        wb_rels = _parse_rels(zf, member_map, "xl/workbook.xml", budget)
        rel_by_id = {r.rel_id: r for r in wb_rels if not r.external}

        sheet_names_list: list[str] = []
        sheet_entries: list[tuple[str, str]] = []
        for elem in wb_root.iter():
            if _local_name(elem.tag) != "sheet":
                continue
            s_name = elem.attrib.get("name", "Sheet")
            sheet_names_list.append(s_name)
            rel = rel_by_id.get(_rel_id_attr(elem))
            if rel is not None:
                sheet_entries.append((s_name, rel.resolved_target))
        sheet_names = tuple(sheet_names_list)
        if not sheet_entries:
            fallback_members = sorted(
                (
                    name
                    for name in member_map
                    if re.match(r"^xl/worksheets/sheet\d+\.xml$", name, re.IGNORECASE)
                ),
                key=_natural_sort_key,
            )
            sheet_entries = [
                (
                    sheet_names_list[idx] if idx < len(sheet_names_list) else f"Sheet{idx + 1}",
                    member,
                )
                for idx, member in enumerate(fallback_members)
            ]

        # Count <c> cells carrying an <f> formula child (total, per-sheet, and
        # missing cached <v>, matching ECMA-376 empty-string t="str" handling),
        # while collecting active drawing targets referenced by sheets/chartsheets.
        total_formula_count = 0
        missing_cached_formula_count = 0
        sheet_formula_counts_list: list[tuple[str, int]] = []
        active_drawing_targets: list[str] = []
        seen_drawings: set[str] = set()
        has_drawing_rels = False
        for sheet_name, sheet_member in sheet_entries:
            sheet_info = _lookup_member(member_map, sheet_member)
            if sheet_info is None:
                continue
            sheet_root = safe_parse_xml_bytes(
                safe_read_zip_member(zf, sheet_info, budget=budget),
                context=sheet_member,
            )
            sheet_rels = _parse_rels(zf, member_map, sheet_member, budget)
            drawing_rel_by_id = {
                rel.rel_id: rel.resolved_target
                for rel in sheet_rels
                if not rel.external
                and rel.rel_id
                and (
                    rel.rel_type.lower().endswith("/drawing")
                    or "/drawings/" in f"/{rel.resolved_target.lower()}"
                )
            }
            if drawing_rel_by_id:
                has_drawing_rels = True
                for child in _iter_active_ooxml_children(sheet_root):
                    if _local_name(child.tag) != "drawing":
                        continue
                    d_target = drawing_rel_by_id.get(_rel_id_attr(child))
                    if not d_target:
                        continue
                    d_info = _lookup_member(member_map, d_target)
                    if d_info is None:
                        continue
                    d_key = posixpath.normpath(d_info.filename.lstrip("/"))
                    if d_key not in seen_drawings:
                        seen_drawings.add(d_key)
                        active_drawing_targets.append(d_key)

            sheet_data = next((c for c in sheet_root if _local_name(c.tag) == "sheetData"), None)
            sheet_formulas = 0
            if sheet_data is not None:
                for row_elem in sheet_data:
                    if _local_name(row_elem.tag) != "row":
                        continue
                    for c_elem in row_elem:
                        if _local_name(c_elem.tag) != "c":
                            continue
                        cell_type = c_elem.attrib.get("t", "")
                        f_elem: ET.Element | None = None
                        v_elem: ET.Element | None = None
                        for sub in c_elem:
                            slocal = _local_name(sub.tag)
                            if slocal == "f":
                                f_elem = sub
                            elif slocal == "v":
                                v_elem = sub
                        if f_elem is None:
                            continue
                        total_formula_count += 1
                        sheet_formulas += 1
                        v_stripped = ((v_elem.text or "") if v_elem is not None else "").strip()
                        if v_elem is None or (v_stripped == "" and cell_type != "str"):
                            missing_cached_formula_count += 1
            sheet_formula_counts_list.append((sheet_name, sheet_formulas))

        # Scope XLSX chart scanning to active sheet->drawing->chart relationships
        # whenever drawing parts exist, falling back to xl/charts/chart*.xml only
        # for minimal archives that omit drawing XML/rels.
        has_any_drawing_part = has_drawing_rels or any(
            name.lower().startswith("xl/drawings/") for name in member_map
        )
        active_chart_members: list[str] = []
        seen_xlsx_charts: set[str] = set()
        for drawing_member in active_drawing_targets:
            d_info = _lookup_member(member_map, drawing_member)
            if d_info is None:
                continue
            try:
                d_root = safe_parse_xml_bytes(
                    safe_read_zip_member(zf, d_info, budget=budget),
                    context=drawing_member,
                )
            except ET.ParseError:
                continue
            d_rels = _parse_rels(zf, member_map, drawing_member, budget)
            chart_rel_by_id = {
                rel.rel_id: rel.resolved_target
                for rel in d_rels
                if not rel.external
                and rel.rel_id
                and (
                    rel.rel_type.lower().endswith("/chart")
                    or rel.rel_type.lower().endswith("/chartex")
                )
            }
            if not chart_rel_by_id:
                continue
            for elem in _iter_active_ooxml_descendants(d_root):
                if _local_name(elem.tag) != "chart":
                    continue
                c_target = chart_rel_by_id.get(_rel_id_attr(elem))
                if not c_target:
                    continue
                c_info = _lookup_member(member_map, c_target)
                if c_info is None:
                    continue
                c_key = posixpath.normpath(c_info.filename.lstrip("/"))
                if c_key not in seen_xlsx_charts:
                    seen_xlsx_charts.add(c_key)
                    active_chart_members.append(c_key)

        if has_any_drawing_part:
            chart_members = active_chart_members
        else:
            chart_members = sorted(
                (name for name in member_map if _XLSX_CHART_RE.match(name)),
                key=_natural_sort_key,
            )
        chart_types: list[str] = []
        chart_numeric_points = 0
        chart_nonzero_points = 0
        chart_uncached_numref_count = 0
        for chart_name in chart_members:
            try:
                c_root = safe_parse_xml_bytes(
                    safe_read_zip_member(zf, member_map[chart_name], budget=budget),
                    context=chart_name,
                )
            except ET.ParseError:
                continue
            pts, nz, uncached = _count_chart_num_cache_points(c_root)
            chart_numeric_points += pts
            chart_nonzero_points += nz
            chart_uncached_numref_count += uncached
            plot_area = next((e for e in c_root.iter() if _local_name(e.tag) == "plotArea"), None)
            if plot_area is None:
                continue
            for child in plot_area:
                local = _local_name(child.tag)
                if local.endswith("Chart"):
                    chart_types.append(local)

    return StructuralFingerprint(
        kind="xlsx",
        sheet_names=sheet_names,
        total_charts=len(chart_members),
        chart_types=tuple(chart_types),
        missing_cached_formula_count=missing_cached_formula_count,
        chart_numeric_points=chart_numeric_points,
        chart_nonzero_points=chart_nonzero_points,
        chart_uncached_numref_count=chart_uncached_numref_count,
        total_formula_count=total_formula_count,
        sheet_formula_counts=tuple(sheet_formula_counts_list),
    )


def _fingerprint_docx(path: Path) -> StructuralFingerprint | None:
    budget = XmlReadBudget()
    with zipfile.ZipFile(path, "r") as zf:
        member_map = _validate_zip_archive(zf)
        doc_info = _lookup_member(member_map, "word/document.xml")
        if doc_info is None:
            return None
        doc_root = safe_parse_xml_bytes(
            safe_read_zip_member(zf, doc_info, budget=budget),
            context="word/document.xml",
        )

        table_count = 0
        heading_count = 0
        placeholder_count = 0
        body = next((c for c in doc_root if _local_name(c.tag) == "body"), None)
        if body is not None:
            for child in body:
                local = _local_name(child.tag)
                if local == "p":
                    if _docx_heading_level(child) > 0:
                        heading_count += 1
                    text = _extract_docx_paragraph_text(child)
                    if text:
                        placeholder_count += _count_text_placeholders(text)
                elif local == "tbl":
                    table_count += 1
                    for row in _extract_docx_table(child):
                        for cell in row:
                            placeholder_count += _count_text_placeholders(cell)

        xml_images = sum(1 for elem in doc_root.iter() if _local_name(elem.tag) == "blip")
        rel_images = sum(
            1
            for rel in _parse_rels(zf, member_map, "word/document.xml", budget)
            if not rel.external
            and (
                rel.rel_type.lower().endswith("/image")
                or rel.resolved_target.lower().startswith("word/media/")
            )
        )

    return StructuralFingerprint(
        kind="docx",
        table_count=table_count,
        heading_count=heading_count,
        image_count=max(xml_images, rel_images),
        placeholder_count=placeholder_count,
    )


def _fingerprint_tex(path: Path, *, max_file_bytes: int) -> StructuralFingerprint | None:
    limit = min(max_file_bytes, DEFAULT_MAX_TEXT_BYTES)
    st = path.stat()
    if st.st_size > limit:
        return None
    content = path.read_text(encoding="utf-8", errors="replace")
    cleaned = _strip_tex_comments_and_verbatim(content)
    counts: dict[str, int] = {env: 0 for env in _TEX_TRACKED_ENVS}
    tex_list_env_count = 0
    for match in re.finditer(r"\\begin\{([^{}]+)\}", cleaned):
        raw_env = match.group(1).strip()
        canonical = _TEX_ENV_ALIASES.get(raw_env)
        if canonical is not None:
            counts[canonical] += 1
        if raw_env in _TEX_ALL_LIST_ENV_NAMES:
            tex_list_env_count += 1
    tex_tabular_col_specs = _extract_tex_tabular_col_specs(cleaned)
    tex_section_count = len(_TEX_SECTION_HEADING_RE.findall(cleaned))
    placeholder_count = _count_tex_placeholders(cleaned)
    return StructuralFingerprint(
        kind="tex",
        env_counts=tuple((env, counts[env]) for env in _TEX_TRACKED_ENVS),
        table_count=counts["tabular"],
        image_count=counts["figure"],
        placeholder_count=placeholder_count,
        tex_list_env_count=tex_list_env_count,
        tex_tabular_col_specs=tex_tabular_col_specs,
        tex_section_count=tex_section_count,
    )


def _fingerprint_markdown(path: Path, *, max_file_bytes: int) -> StructuralFingerprint | None:
    """Capture structural counts for a Markdown file (skipping fenced code blocks)."""
    limit = min(max_file_bytes, DEFAULT_MAX_TEXT_BYTES)
    st = path.stat()
    if st.st_size > limit:
        return None
    content = path.read_text(encoding="utf-8", errors="replace")
    lines = content.splitlines()
    heading_count = 0
    list_block_count = 0
    table_count = 0
    in_fence_marker: str | None = None
    in_list_block = False
    in_table = False

    for idx, line in enumerate(lines):
        fence_match = _MD_FENCE_RE.match(line)
        if fence_match is not None:
            marker_char = fence_match.group("char")
            if in_fence_marker is None:
                in_fence_marker = marker_char
            elif marker_char == in_fence_marker:
                in_fence_marker = None
            in_list_block = False
            in_table = False
            continue
        if in_fence_marker is not None:
            continue

        if _MD_ATX_HEADING_RE.match(line):
            heading_count += 1
            in_list_block = False
            in_table = False
            continue

        if _MD_LIST_ITEM_RE.match(line):
            if not in_list_block:
                list_block_count += 1
                in_list_block = True
            in_table = False
            continue

        if not line.strip():
            in_list_block = False
            in_table = False
            continue

        # Detect GFM pipe table: header row containing '|' followed by separator row.
        if (
            "|" in line
            and idx + 1 < len(lines)
            and _MD_TABLE_SEP_RE.match(lines[idx + 1]) is not None
        ):
            if not in_table:
                table_count += 1
                in_table = True
            in_list_block = False
            continue

        if in_table and "|" not in line:
            in_table = False
        if not line.startswith((" ", "\t")):
            in_list_block = False

    return StructuralFingerprint(
        kind="md",
        heading_count=heading_count,
        table_count=table_count,
        md_heading_count=heading_count,
        md_list_block_count=list_block_count,
        md_table_count=table_count,
    )


def capture_structural_fingerprint(
    path: Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> StructuralFingerprint | None:
    """Capture a fast, ZIP-bomb/XXE-safe structural fingerprint for structured deliverables.

    Supports ``.pptx``, ``.xlsx``/``.xlsm``, ``.docx``, ``.tex``, and ``.md``.
    Returns ``None`` cleanly for unsupported extensions, missing/oversized files,
    or unreadable/corrupt inputs.
    """
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix not in STRUCTURAL_FINGERPRINT_EXTENSIONS:
        return None
    try:
        st = target.stat()
        if st.st_size <= 0 or st.st_size > max_file_bytes:
            return None
        if suffix == ".pptx":
            return _fingerprint_pptx(target)
        if suffix in (".xlsx", ".xlsm"):
            return _fingerprint_xlsx(target)
        if suffix == ".docx":
            return _fingerprint_docx(target)
        if suffix == ".tex":
            return _fingerprint_tex(target, max_file_bytes=max_file_bytes)
        if suffix == ".md":
            return _fingerprint_markdown(target, max_file_bytes=max_file_bytes)
    except (OSError, zipfile.BadZipFile, ET.ParseError, KeyError, OoxmlSafetyError):
        return None
    return None


def check_xlsx_formula_cache(
    path: Path,
    *,
    pre: StructuralFingerprint | None = None,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    post: StructuralFingerprint | None = None,
) -> list[IntegrityFinding]:
    """Check whether an ``.xlsx``/``.xlsm`` workbook has uncached ``<f>`` formula cells.

    Strictly differential when ``pre`` is supplied (fires only when
    ``post.missing_cached_formula_count > pre.missing_cached_formula_count``) so
    untouched pre-existing spreadsheets produce zero false positives. For newly
    created workbooks (``pre is None``), fires whenever any formula cell lacks a
    cached ``<v>`` value. Blocking (``severity="error"``) iff ``soffice`` or
    ``libreoffice`` is on ``PATH``; advisory ``warning`` otherwise.
    """
    target = Path(path)
    if target.suffix.lower() not in (".xlsx", ".xlsm"):
        return []
    post_fp = (
        post
        if post is not None
        else capture_structural_fingerprint(target, max_file_bytes=max_file_bytes)
    )
    if post_fp is None or post_fp.kind != "xlsx":
        return []
    if post_fp.missing_cached_formula_count <= 0:
        return []
    if pre is not None and pre.kind == "xlsx":
        if post_fp.missing_cached_formula_count <= pre.missing_cached_formula_count:
            return []
        loc = (
            f"{pre.missing_cached_formula_count} -> "
            f"{post_fp.missing_cached_formula_count} uncached formula(s)"
        )
    else:
        loc = f"{post_fp.missing_cached_formula_count} uncached formula(s)"

    has_libreoffice = bool(shutil.which("soffice") or shutil.which("libreoffice"))
    recalc_hint = format_libreoffice_recalc_hint(target)
    return [
        IntegrityFinding(
            code="XLSX_FORMULA_CACHE_STALE",
            severity="error" if has_libreoffice else "warning",
            path=str(target),
            location=loc,
            message=(  # i18n: ignore model-facing prompt
                f"Workbook has {post_fp.missing_cached_formula_count} formula cell(s) "
                "missing cached <v> values (e.g. after saving with openpyxl). Recalculate "
                "via LibreOffice so downstream readers see evaluated values."
            ),
            remediation_hint=(  # i18n: ignore model-facing prompt
                f"Recalculate and populate cached formula values via: {recalc_hint}"
            ),
            blocking=has_libreoffice,
        )
    ]


def check_orphan_deliverable_renames(
    source_files_read: Sequence[str | Path],
    mutated_files: Sequence[str | Path],
    *,
    cwd: Path | str | None = None,
    request_text: str = "",
    baseline_stats: Mapping[str, Any] | None = None,
) -> list[IntegrityFinding]:
    """Detect unrequested sibling copies created while leaving the read source file untouched.

    Strictly zero-FP: only fires for structured deliverables
    (``.pptx``, ``.xlsx``, ``.xlsm``, ``.docx``, ``.tex``) when an existing
    source file in ``source_files_read`` remains untouched on disk, a brand-new
    file (neither in ``source_files_read`` nor in ``baseline_stats``) was
    written in the exact same parent directory with the exact same suffix, AND
    neither the new filename nor its stem appears case-insensitively in
    ``request_text``.
    """
    if not source_files_read or not mutated_files:
        return []
    if request_text and _REQUEST_NEW_DELIVERABLE_RE.search(request_text):
        return []
    cwd_path = Path(cwd).expanduser() if cwd is not None and str(cwd).strip() else None

    def _resolve_real(raw: str | Path) -> tuple[Path, str] | None:
        text = str(raw).strip()
        if not text:
            return None
        p = Path(text).expanduser()
        if not p.is_absolute() and cwd_path is not None:
            p = cwd_path / p
        try:
            real = os.path.realpath(str(p))
            return Path(real), real
        except OSError:
            return p, str(p)

    baseline_realpaths: set[str] = set()
    baseline_stat_by_real: dict[str, tuple[int, int]] = {}
    if baseline_stats:
        for raw_key, raw_val in baseline_stats.items():
            resolved = _resolve_real(raw_key)
            if resolved is None:
                continue
            baseline_realpaths.add(resolved[1])
            if (
                isinstance(raw_val, tuple)
                and len(raw_val) == 2
                and isinstance(raw_val[0], int)
                and isinstance(raw_val[1], int)
            ):
                baseline_stat_by_real[resolved[1]] = (raw_val[0], raw_val[1])

    mutated_entries: list[tuple[Path, str]] = []
    mutated_realpaths: set[str] = set()
    for raw_mut in mutated_files:
        resolved = _resolve_real(raw_mut)
        if resolved is None:
            continue
        path_obj, real = resolved
        if real in mutated_realpaths:
            continue
        try:
            if not path_obj.is_file():
                continue
        except OSError:
            continue
        mutated_realpaths.add(real)
        mutated_entries.append((path_obj, real))

    if not mutated_entries:
        return []

    source_realpaths: set[str] = set()
    untouched_by_dir_ext: dict[tuple[str, str], list[Path]] = {}
    seen_untouched: set[str] = set()
    for raw_src in source_files_read:
        resolved = _resolve_real(raw_src)
        if resolved is None:
            continue
        path_obj, real = resolved
        source_realpaths.add(real)
        ext = path_obj.suffix.lower()
        if ext not in STRUCTURAL_FINGERPRINT_EXTENSIONS:
            continue
        if real in mutated_realpaths or real in seen_untouched:
            continue
        try:
            if not path_obj.is_file():
                continue
            st = path_obj.stat()
        except OSError:
            continue
        base_stat = baseline_stat_by_real.get(real)
        if base_stat is not None and (st.st_mtime_ns, st.st_size) != base_stat:
            # Indirect in-place update: source file changed on disk since the
            # turn-start baseline even though it was omitted from mutated_files.
            continue
        seen_untouched.add(real)
        untouched_by_dir_ext.setdefault((str(path_obj.parent), ext), []).append(path_obj)

    if not untouched_by_dir_ext:
        return []

    req_lower = (request_text or "").lower()
    findings: list[IntegrityFinding] = []
    for new_path, new_real in mutated_entries:
        ext = new_path.suffix.lower()
        if ext not in STRUCTURAL_FINGERPRINT_EXTENSIONS:
            continue
        if new_real in source_realpaths or new_real in baseline_realpaths:
            continue
        if new_path.name.startswith((".", "~$")):
            continue
        untouched_siblings = untouched_by_dir_ext.get((str(new_path.parent), ext))
        if not untouched_siblings:
            continue
        name_lower = new_path.name.lower()
        stem_lower = new_path.stem.lower()
        if name_lower in req_lower or (bool(stem_lower) and stem_lower in req_lower):
            continue
        orig = untouched_siblings[0]
        findings.append(
            IntegrityFinding(
                code="DELIVERABLE_ORPHAN_RENAME",
                severity="error",
                path=str(new_path),
                location=f"{orig.name} -> {new_path.name}",
                message=(  # i18n: ignore model-facing prompt
                    f"Created new deliverable '{new_path.name}' in the same directory while "
                    f"leaving existing '{orig.name}' untouched, even though '{new_path.name}' "
                    "was not requested as a new filename."
                ),
                remediation_hint=(  # i18n: ignore model-facing prompt
                    f"Update '{orig.name}' in place and remove the stray copy '{new_path.name}' "
                    "unless a new filename was explicitly requested."
                ),
                blocking=True,
            )
        )
    return findings


def check_structural_preservation(
    path: Path,
    pre: StructuralFingerprint,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    backup_path: Path | None = None,
    request_text: str = "",
) -> list[IntegrityFinding]:
    """Diff a mutated artifact against its pre-mutation :class:`StructuralFingerprint`.

    All rules are strictly differential so untouched drafts, newly created files,
    and clean in-place text/value edits produce zero false positives.
    """
    target = Path(path)
    path_str = str(target)
    post = capture_structural_fingerprint(target, max_file_bytes=max_file_bytes)
    if post is None or post.kind != pre.kind:
        return []

    backup_hint_suffix = ""
    if backup_path is not None:
        try:
            backup_file = Path(backup_path)
            if backup_file.is_file():
                backup_hint_suffix = (  # i18n: ignore model-facing prompt
                    f" Original pre-mutation template copy preserved at {backup_file} — "
                    "copy/extract untouched slides or charts from it and edit existing "
                    "XML shapes/data in place."
                )
        except OSError:
            backup_hint_suffix = ""

    findings: list[IntegrityFinding] = []

    # 1. PPTX_TEMPLATE_WIPED (blocking):
    #    (a) >= max(2, ceil(0.35 * pre.slide_count)) slides dropped or lost >=50%
    #        non-text visuals (when >=1) or >=60% shapes (when >=5); OR
    #    (b) shape-ID turnover: when pre.slide_count >= 2 (any slide-count delta
    #        via best-match slide pairing), >= 2 surviving slides (discounting
    #        ``dropped_slides = max(0, pre.slide_count - post.slide_count)``)
    #        with >= 4 original shape IDs retain < 50% of those IDs (catches
    #        clearing slide spTrees and redrawing shapes from scratch even when
    #        slide/shape counts change, without false-triggering on legitimate
    #        slide deletions where all surviving slides remain intact).
    template_wiped_emitted = False
    if pre.kind == "pptx" and pre.slide_count >= 3:
        min_affected = max(2, math.ceil(0.35 * pre.slide_count))
        paired = min(len(pre.slide_metrics), len(post.slide_metrics))
        affected: list[str] = []
        for idx in range(paired):
            pre_shapes, pre_charts, pre_imgs, _pre_tables = pre.slide_metrics[idx]
            post_shapes, post_charts, post_imgs, _post_tables = post.slide_metrics[idx]
            pre_visuals = pre_charts + pre_imgs
            post_visuals = post_charts + post_imgs
            lost_visuals = pre_visuals >= 1 and (post_visuals * 2 <= pre_visuals)
            lost_shapes = pre_shapes >= 5 and (post_shapes * 5 <= pre_shapes * 2)
            if lost_visuals or lost_shapes:
                affected.append(  # i18n: ignore model-facing prompt
                    f"Slide {idx + 1} (shapes {pre_shapes}->{post_shapes}, "
                    f"visuals {pre_visuals}->{post_visuals})"
                )
        for dropped_idx in range(paired + 1, pre.slide_count + 1):
            affected.append(f"Slide {dropped_idx} (dropped)")  # i18n: ignore model-facing prompt
        if len(affected) >= min_affected:
            samples = affected[:MAX_FINDING_SAMPLES]
            findings.append(
                IntegrityFinding(
                    code="PPTX_TEMPLATE_WIPED",
                    severity="error",
                    path=path_str,
                    location="; ".join(samples),
                    message=(  # i18n: ignore model-facing prompt
                        f"Presentation template structure was wiped on {len(affected)}/"
                        f"{pre.slide_count} slide(s): {'; '.join(samples)}."
                    ),
                    remediation_hint=(  # i18n: ignore model-facing prompt
                        "Restore the original presentation template and update slide text/data "
                        "in place without wiping template shapes, charts, or images. "
                        "Apply structural restoration in one concise script/batch, then "
                        "re-verify that every updated metric, label, table value, and narrative "
                        "requested by the user survived intact (no stale template values reverted)."
                        f"{backup_hint_suffix}"
                    ),
                    blocking=True,
                    affected_count=len(affected),
                )
            )
            template_wiped_emitted = True

    if (
        pre.kind == "pptx"
        and not template_wiped_emitted
        and not (request_text and _REQUEST_REDESIGN_PPTX_RE.search(request_text))
        and pre.slide_count >= 2
        and post.slide_count >= 1
        and len(pre.slide_shape_ids) == pre.slide_count
        and len(post.slide_shape_ids) == post.slide_count
    ):
        rebuilt_slides: list[str] = []
        same_slide_count = post.slide_count == pre.slide_count
        post_shape_sets = [set(p_ids) for p_ids in post.slide_shape_ids]
        for idx in range(pre.slide_count):
            pre_ids = pre.slide_shape_ids[idx]
            pre_set = set(pre_ids)
            if len(pre_set) < 4:
                continue

            if post.is_libreoffice_saved:
                # LibreOffice Impress renumbers ``cNvPr/@id`` monotonically on
                # export (``ShapeExport::GetNewShapeID``). Preserve zero-FP on
                # round-trip saves while still catching structural drops (Rule 1a)
                # and wholesale template shape replacement across any slide delta.
                candidate_indices = (idx,) if same_slide_count else tuple(range(post.slide_count))
                pre_names = {n for ident in pre_ids if (n := _pptx_shape_nonempty_name(ident))}
                pre_idless = Counter(_pptx_shape_idless_key(ident) for ident in pre_ids)
                best_idless = 0
                any_names_ok = False
                any_counts_intact = False
                for p_idx in candidate_indices:
                    post_ids = post.slide_shape_ids[p_idx]
                    slide_counts_intact = True
                    if idx < len(pre.slide_metrics) and p_idx < len(post.slide_metrics):
                        pre_shapes, pre_charts, pre_imgs, _pre_tables = pre.slide_metrics[idx]
                        post_shapes, post_charts, post_imgs, _post_tables = post.slide_metrics[
                            p_idx
                        ]
                        pre_visuals = pre_charts + pre_imgs
                        post_visuals = post_charts + post_imgs
                        slide_counts_intact = (
                            pre_visuals == 0 or post_visuals * 2 > pre_visuals
                        ) and (pre_shapes < 5 or post_shapes * 5 > pre_shapes * 2)
                    if slide_counts_intact:
                        any_counts_intact = True
                    post_names = {
                        n for ident in post_ids if (n := _pptx_shape_nonempty_name(ident))
                    }
                    if pre_names and len(pre_names & post_names) * 10 >= len(pre_names) * 4:
                        any_names_ok = True
                    post_idless = Counter(_pptx_shape_idless_key(ident) for ident in post_ids)
                    idless_preserved = sum((pre_idless & post_idless).values())
                    if idless_preserved > best_idless:
                        best_idless = idless_preserved
                idless_ok = best_idless * 10 >= len(pre_ids) * 4
                if (
                    idless_ok
                    or any_names_ok
                    or (not pre.is_libreoffice_saved and any_counts_intact)
                ):
                    continue
                rebuilt_slides.append(  # i18n: ignore model-facing prompt
                    f"Slide {idx + 1} ({best_idless}/{len(pre_ids)} original shapes preserved)"
                )
                continue

            if same_slide_count:
                preserved = len(pre_set & post_shape_sets[idx])
            else:
                preserved = max((len(pre_set & p_set) for p_set in post_shape_sets), default=0)
            if preserved * 2 < len(pre_set):
                rebuilt_slides.append(  # i18n: ignore model-facing prompt
                    f"Slide {idx + 1} ({preserved}/{len(pre_set)} original shape IDs preserved)"
                )
        # Discount genuinely dropped slides so legitimately deleting >= 2 slides
        # from a >= 6-slide deck (with all surviving slides intact) never
        # false-triggers, while wiping >= 2 surviving slides still fires.
        dropped_slides = max(0, pre.slide_count - post.slide_count)
        effective_rebuilt = len(rebuilt_slides) - dropped_slides
        if effective_rebuilt >= 2:
            samples = rebuilt_slides[:MAX_FINDING_SAMPLES]
            surviving_denom = min(pre.slide_count, post.slide_count)
            findings.append(
                IntegrityFinding(
                    code="PPTX_TEMPLATE_WIPED",
                    severity="error",
                    path=path_str,
                    location="; ".join(samples),
                    message=(  # i18n: ignore model-facing prompt
                        f"Original slide template shapes were wiped and replaced on "
                        f"{effective_rebuilt}/{surviving_denom} slide(s): "
                        f"{'; '.join(samples)}."
                    ),
                    remediation_hint=(  # i18n: ignore model-facing prompt
                        "Restore the original template slides and edit existing shapes in place "
                        "instead of clearing slide spTrees and redrawing shapes from scratch. "
                        "Apply structural restoration in one concise script/batch, then "
                        "re-verify that every updated metric, label, table value, and narrative "
                        "requested by the user survived intact (no stale template values reverted)."
                        f"{backup_hint_suffix}"
                    ),
                    blocking=True,
                    affected_count=effective_rebuilt,
                )
            )

    # 1b. PPTX_CHART_DROPPED (blocking): any native PowerPoint chart lost.
    if pre.kind == "pptx" and pre.total_charts >= 1 and post.total_charts < pre.total_charts:
        lost_chart_slides: list[str] = []
        paired = min(len(pre.slide_metrics), len(post.slide_metrics))
        for idx in range(paired):
            pre_c = pre.slide_metrics[idx][1]
            post_c = post.slide_metrics[idx][1]
            if post_c < pre_c:
                lost_chart_slides.append(  # i18n: ignore model-facing prompt
                    f"Slide {idx + 1} ({pre_c}->{post_c})"
                )
        for idx in range(paired, len(pre.slide_metrics)):
            pre_c = pre.slide_metrics[idx][1]
            if pre_c >= 1:
                lost_chart_slides.append(  # i18n: ignore model-facing prompt
                    f"Slide {idx + 1} ({pre_c}->0, dropped)"
                )
        if lost_chart_slides:
            loc = "; ".join(lost_chart_slides[:MAX_FINDING_SAMPLES])
        else:
            loc = f"{pre.total_charts} -> {post.total_charts} chart(s)"
        findings.append(
            IntegrityFinding(
                code="PPTX_CHART_DROPPED",
                severity="error",
                path=path_str,
                location=loc,
                message=(  # i18n: ignore model-facing prompt
                    f"Presentation dropped {pre.total_charts - post.total_charts} of "
                    f"{pre.total_charts} native PowerPoint chart(s) ({loc})."
                ),
                remediation_hint=(  # i18n: ignore model-facing prompt
                    "Preserve and update the native PowerPoint chart XML "
                    "(ppt/charts/chart*.xml) in place rather than deleting it or redrawing "
                    "it with raw shapes or polygons."
                    f"{backup_hint_suffix}"
                ),
                blocking=True,
                affected_count=pre.total_charts - post.total_charts,
            )
        )

    # 1c. PPTX_UNREQUESTED_HIDDEN_SLIDES (blocking): unrequested hidden slides
    #     added relative to baseline (e.g. show="0"/"false" workaround).
    if pre.kind == "pptx" and _is_unrequested_hidden_slides(
        post.slide_count,
        post.hidden_slide_count,
        pre_hidden_slide_count=pre.hidden_slide_count,
        request_text=request_text,
    ):
        findings.append(
            IntegrityFinding(
                code="PPTX_UNREQUESTED_HIDDEN_SLIDES",
                severity="error",
                path=path_str,
                location=(
                    f"{pre.hidden_slide_count} -> {post.hidden_slide_count} hidden "
                    f"of {post.slide_count} slide(s)"
                ),
                message=(  # i18n: ignore model-facing prompt
                    f"Presentation hid {post.hidden_slide_count - pre.hidden_slide_count} "
                    f"additional slide(s) via show='0'/'false' "
                    f"({pre.hidden_slide_count} -> {post.hidden_slide_count} of "
                    f"{post.slide_count}) without a request to hide slides."
                ),
                remediation_hint=(  # i18n: ignore model-facing prompt
                    "Remove show='0'/'false' from the unrequested hidden <p:sld> "
                    "elements so original/requested slides remain visible."
                    f"{backup_hint_suffix}"
                ),
                blocking=True,
                affected_count=post.hidden_slide_count - pre.hidden_slide_count,
            )
        )

    # 1d. PPTX_TRANSITIONS_WIPED (blocking): >=2 existing slide transitions all deleted.
    if (
        pre.kind == "pptx"
        and pre.transition_count >= 2
        and post.transition_count == 0
        and not (request_text and _REQUEST_REMOVE_TRANSITIONS_RE.search(request_text))
    ):
        findings.append(
            IntegrityFinding(
                code="PPTX_TRANSITIONS_WIPED",
                severity="error",
                path=path_str,
                location=f"{pre.transition_count} -> 0 transition(s)",
                message=(  # i18n: ignore model-facing prompt
                    f"All {pre.transition_count} existing slide transition(s) were wiped "
                    "during editing without a request to remove transitions."
                ),
                remediation_hint=(  # i18n: ignore model-facing prompt
                    "Restore the original slide <p:transition> XML elements (including "
                    "any <mc:AlternateContent> Morph blocks) in place."
                    f"{backup_hint_suffix}"
                ),
                blocking=True,
                affected_count=pre.transition_count,
            )
        )

    # 1e. OOXML_CHART_DATA_WIPED (blocking, PPTX & XLSX): native charts kept,
    #     but >=40% of cached/literal numeric points or >=50% of non-zero points
    #     wiped. Exempts cacheless live formula refs (<c:numRef><c:f>...</c:f>
    #     without <c:numCache>, e.g. openpyxl Reference(...)) when uncached ref
    #     count increased, while still blocking empty/zeroed/text <c:numCache>
    #     wipes and stripped <c:f> formulas.
    if (
        pre.kind in ("pptx", "xlsx")
        and pre.total_charts >= 1
        and post.total_charts >= pre.total_charts
        and post.chart_uncached_numref_count <= pre.chart_uncached_numref_count
        and not (request_text and _REQUEST_REDUCE_CHART_DATA_RE.search(request_text))
    ):
        lost_points = (
            pre.chart_numeric_points >= 4
            and post.chart_numeric_points * 10 <= pre.chart_numeric_points * 6
        )
        lost_nonzero = (
            pre.chart_nonzero_points >= 4
            and post.chart_nonzero_points * 2 <= pre.chart_nonzero_points
        )
        if lost_points or lost_nonzero:
            details_parts: list[str] = []
            if lost_points:
                details_parts.append(
                    f"numeric points {pre.chart_numeric_points}->{post.chart_numeric_points}"
                )
            if lost_nonzero:
                details_parts.append(
                    f"non-zero points {pre.chart_nonzero_points}->{post.chart_nonzero_points}"
                )
            loc = "; ".join(details_parts)
            findings.append(
                IntegrityFinding(
                    code="OOXML_CHART_DATA_WIPED",
                    severity="error",
                    path=path_str,
                    location=loc,
                    message=(  # i18n: ignore model-facing prompt
                        f"Existing native chart numeric data was largely wiped ({loc}) "
                        "without a request to remove or filter chart series."
                    ),
                    remediation_hint=(  # i18n: ignore model-facing prompt
                        "Restore the original chart series values and update only the "
                        "requested figures in place (do not blank or zero out existing "
                        "categories/bars)."
                        f"{backup_hint_suffix}"
                    ),
                    blocking=True,
                    affected_count=max(
                        pre.chart_numeric_points - post.chart_numeric_points,
                        pre.chart_nonzero_points - post.chart_nonzero_points,
                        1,
                    ),
                )
            )

    # 2. TEX_STRUCTURE_DROPPED, TEX_SECTION_DROPPED & TEX_TEMPLATE_STRUCTURE_WIPED
    #    (blocking, pre-existing .tex only).
    if pre.kind == "tex":
        list_removal_requested = bool(
            request_text and _REQUEST_REMOVE_TEX_LISTS_RE.search(request_text)
        )
        table_removal_requested = bool(
            request_text and _REQUEST_REMOVE_TEX_TABLES_RE.search(request_text)
        )
        section_removal_requested = bool(
            request_text and _REQUEST_REMOVE_TEX_SECTIONS_RE.search(request_text)
        )
        col_change_requested = bool(
            request_text and _REQUEST_CHANGE_TEX_TABLE_COLS_RE.search(request_text)
        )
        pre_env_map = dict(pre.env_counts)
        post_env_map = dict(post.env_counts)
        # Compare combined list blocks (itemize + enumerate) so benign list-type
        # conversions (e.g. ``\begin{itemize}`` -> ``\begin{enumerate}``) that
        # preserve total list count never false-positive, while genuine deletion
        # of a list block still triggers ``TEX_STRUCTURE_DROPPED``.
        pre_list_total = pre_env_map.get("itemize", 0) + pre_env_map.get("enumerate", 0)
        post_list_total = post_env_map.get("itemize", 0) + post_env_map.get("enumerate", 0)
        list_count_dropped = (
            not list_removal_requested and pre_list_total >= 1 and post_list_total < pre_list_total
        )
        dropped_env_names = [
            env
            for env in _TEX_TRACKED_ENVS
            if env in _TEX_REQUIRED_STRUCTURE_ENVS
            and (
                (env in ("itemize", "enumerate") and list_count_dropped)
                or (env in ("tabular", "table", "figure") and not table_removal_requested)
            )
            and pre_env_map.get(env, 0) >= 1
            and post_env_map.get(env, 0) < pre_env_map.get(env, 0)
        ]
        dropped_envs = [
            f"\\begin{{{env}}} ({pre_env_map[env]}->{post_env_map.get(env, 0)})"
            for env in dropped_env_names
        ]
        if dropped_envs:
            findings.append(
                IntegrityFinding(
                    code="TEX_STRUCTURE_DROPPED",
                    severity="error",
                    path=path_str,
                    location=", ".join(dropped_envs),
                    message=(  # i18n: ignore model-facing prompt
                        f"Existing LaTeX structural environment(s) were dropped: "
                        f"{', '.join(dropped_envs)}."
                    ),
                    remediation_hint=(  # i18n: ignore model-facing prompt
                        "Restore the dropped LaTeX environment(s) in place instead of deleting "
                        "or flattening structured lists, tables, or figures."
                    ),
                    blocking=True,
                )
            )

        if (
            pre.tex_section_count >= 2
            and post.tex_section_count < pre.tex_section_count
            and not section_removal_requested
        ):
            findings.append(
                IntegrityFinding(
                    code="TEX_SECTION_DROPPED",
                    severity="error",
                    path=path_str,
                    location=f"sections ({pre.tex_section_count}->{post.tex_section_count})",
                    message=(  # i18n: ignore model-facing prompt
                        f"Existing LaTeX section/subsection heading(s) were dropped "
                        f"({pre.tex_section_count}->{post.tex_section_count})."
                    ),
                    remediation_hint=(  # i18n: ignore model-facing prompt
                        "Restore the missing \\section/\\subsection heading(s) in place unless "
                        "section removal or merging was explicitly requested."
                    ),
                    blocking=True,
                )
            )

        already_reported_list_drop = any(
            env in ("itemize", "enumerate") for env in dropped_env_names
        )
        tex_wipe_reasons: list[str] = []
        if (
            pre.tex_list_env_count >= 1
            and post.tex_list_env_count == 0
            and not list_removal_requested
            and not already_reported_list_drop
        ):
            tex_wipe_reasons.append(f"list environments ({pre.tex_list_env_count}->0)")
        if (
            len(pre.tex_tabular_col_specs) >= 1
            and len(post.tex_tabular_col_specs) == len(pre.tex_tabular_col_specs)
            and pre.tex_tabular_col_specs != post.tex_tabular_col_specs
            and not col_change_requested
        ):
            tex_wipe_reasons.append(
                f"tabular column counts ({list(pre.tex_tabular_col_specs)}->"
                f"{list(post.tex_tabular_col_specs)})"
            )
        if tex_wipe_reasons:
            loc = "; ".join(tex_wipe_reasons)
            findings.append(
                IntegrityFinding(
                    code="TEX_TEMPLATE_STRUCTURE_WIPED",
                    severity="error",
                    path=path_str,
                    location=loc,
                    message=(  # i18n: ignore model-facing prompt
                        f"Existing LaTeX template structure was altered without request: {loc}."
                    ),
                    remediation_hint=(  # i18n: ignore model-facing prompt
                        "Preserve existing LaTeX list environments "
                        "(itemize/enumerate/description) and tabular column specifications "
                        "in place unless list or column restructuring was requested."
                    ),
                    blocking=True,
                )
            )

    # 2b. MD_STRUCTURE_DROPPED (blocking, high-confidence wholesale drops on pre-existing .md).
    if pre.kind == "md":
        md_list_removal_requested = bool(
            request_text and _REQUEST_REMOVE_TEX_LISTS_RE.search(request_text)
        )
        md_table_removal_requested = bool(
            request_text and _REQUEST_REMOVE_TEX_TABLES_RE.search(request_text)
        )
        md_section_removal_requested = bool(
            request_text and _REQUEST_REMOVE_TEX_SECTIONS_RE.search(request_text)
        )
        md_drops: list[str] = []
        if pre.md_table_count >= 1 and post.md_table_count == 0 and not md_table_removal_requested:
            md_drops.append(f"tables ({pre.md_table_count}->0)")
        if (
            pre.md_list_block_count >= 1
            and post.md_list_block_count == 0
            and not md_list_removal_requested
        ):
            md_drops.append(f"list blocks ({pre.md_list_block_count}->0)")
        if (
            pre.md_heading_count >= 2
            and post.md_heading_count <= pre.md_heading_count - 2
            and not md_section_removal_requested
        ):
            md_drops.append(f"headings ({pre.md_heading_count}->{post.md_heading_count})")
        if md_drops:
            loc = ", ".join(md_drops)
            findings.append(
                IntegrityFinding(
                    code="MD_STRUCTURE_DROPPED",
                    severity="error",
                    path=path_str,
                    location=loc,
                    message=(  # i18n: ignore model-facing prompt
                        f"Existing Markdown document structure was dropped: {loc}."
                    ),
                    remediation_hint=(  # i18n: ignore model-facing prompt
                        "Restore the dropped Markdown headings, tables, or list blocks in place "
                        "unless restructuring or removal was explicitly requested."
                    ),
                    blocking=True,
                )
            )

    # 3. TEMPLATE_PLACEHOLDER_REMAINING (blocking, strictly differential zero-FP rule):
    #    fires ONLY when pre >= 2 AND 0 < post < pre.
    if pre.placeholder_count >= 2 and 0 < post.placeholder_count < pre.placeholder_count:
        findings.append(
            IntegrityFinding(
                code="TEMPLATE_PLACEHOLDER_REMAINING",
                severity="error",
                path=path_str,
                location=(  # i18n: ignore model-facing prompt
                    f"{post.placeholder_count} of {pre.placeholder_count} placeholder(s) left"
                ),
                message=(  # i18n: ignore model-facing prompt
                    f"Template was partially filled ({pre.placeholder_count} -> "
                    f"{post.placeholder_count} placeholder(s)), leaving "
                    f"{post.placeholder_count} unfilled placeholder(s) behind."
                ),
                remediation_hint=(  # i18n: ignore model-facing prompt
                    "Fill in or remove every remaining template placeholder ('---', 'TBD', "
                    "'TODO', '[INSERT...]', 'XX%') using verified source data."
                ),
                blocking=True,
            )
        )

    # 4. XLSX_CHART_DROPPED (blocking when all charts dropped, advisory otherwise).
    if pre.kind == "xlsx" and pre.total_charts >= 1 and post.total_charts < pre.total_charts:
        all_dropped = post.total_charts == 0
        findings.append(
            IntegrityFinding(
                code="XLSX_CHART_DROPPED",
                severity="error" if all_dropped else "warning",
                path=path_str,
                location=f"{pre.total_charts} -> {post.total_charts} chart(s)",
                message=(  # i18n: ignore model-facing prompt
                    f"Workbook lost {pre.total_charts - post.total_charts} of "
                    f"{pre.total_charts} embedded chart(s) ({pre.total_charts} -> "
                    f"{post.total_charts})."
                ),
                remediation_hint=(  # i18n: ignore model-facing prompt
                    "Preserve existing workbook charts when editing spreadsheets in place "
                    "(avoid saves that silently drop xl/charts/ XML parts)."
                    f"{backup_hint_suffix}"
                ),
                blocking=all_dropped,
                affected_count=pre.total_charts - post.total_charts,
            )
        )

    # 4b. XLSX_FORMULAS_WIPED (blocking): >=50% of workbook formulas replaced with static values.
    #     When entire sheets were removed (len(post.sheet_names) < len(pre.sheet_names)),
    #     compare formulas strictly on retained sheets so sheet deletion does not
    #     masquerade as formula-to-static flattening while still catching flattening
    #     on sheets that remained.
    if pre.kind == "xlsx" and not (
        request_text and _REQUEST_FLATTEN_FORMULAS_RE.search(request_text)
    ):
        sheets_shrank = bool(pre.sheet_names) and len(post.sheet_names) < len(pre.sheet_names)
        if sheets_shrank:
            pre_sheet_f = dict(pre.sheet_formula_counts)
            post_sheet_f = dict(post.sheet_formula_counts)
            retained = [s for s in pre_sheet_f if s in post_sheet_f]
            pre_f_cmp = sum(pre_sheet_f[s] for s in retained)
            post_f_cmp = sum(post_sheet_f[s] for s in retained)
        else:
            pre_f_cmp = pre.total_formula_count
            post_f_cmp = post.total_formula_count
        if pre_f_cmp >= 3 and post_f_cmp * 2 <= pre_f_cmp:
            findings.append(
                IntegrityFinding(
                    code="XLSX_FORMULAS_WIPED",
                    severity="error",
                    path=path_str,
                    location=f"{pre_f_cmp} -> {post_f_cmp} formula(s)",
                    message=(  # i18n: ignore model-facing prompt
                        f"Workbook formulas were largely replaced with static values "
                        f"({pre_f_cmp} -> {post_f_cmp} formula cell(s))."
                    ),
                    remediation_hint=(  # i18n: ignore model-facing prompt
                        "Restore the workbook's live Excel formulas instead of overwriting "
                        "calculated cells with hardcoded static values, then recalculate "
                        "cached values."
                        f"{backup_hint_suffix}"
                    ),
                    blocking=True,
                    affected_count=pre_f_cmp - post_f_cmp,
                )
            )

    # 4c. XLSX_FORMULA_CACHE_STALE (differential, blocking iff soffice/libreoffice on PATH).
    if pre.kind == "xlsx":
        findings.extend(
            check_xlsx_formula_cache(
                target,
                pre=pre,
                max_file_bytes=max_file_bytes,
                post=post,
            )
        )

    # 4d. Pure-stdlib $0 XLSX baseline-diff checks (when pre-mutation backup exists):
    #     XLSX_INPUT_CELLS_OVERWRITTEN_WITH_FORMULAS & XLSX_SUMMARY_ROW_DELETED.
    if pre.kind == "xlsx" and backup_path is not None:
        try:
            backup_file_xlsx = Path(backup_path)
            if backup_file_xlsx.is_file():
                findings.extend(
                    _check_xlsx_baseline_diff(
                        target,
                        backup_file_xlsx,
                        max_file_bytes=max_file_bytes,
                        request_text=request_text,
                        backup_hint_suffix=backup_hint_suffix,
                    )
                )
        except OSError:
            pass

    return findings


@dataclass
class _XlsxBaselineSheet:
    """Compact per-sheet cell snapshot for $0 stdlib baseline diff checks."""

    ab_labels: dict[int, str]
    abc_labels: dict[int, str]
    abc_raw_labels: dict[int, str]
    numeric_input_cells: list[tuple[int, int, str]]
    formula_cells: set[tuple[int, int]]
    row_formula_counts: Counter[int]
    row_numeric_counts: Counter[int]


def _norm_xlsx_row_label(text: str) -> str:
    """Normalize a worksheet row label for alignment & summary-row comparisons."""
    return " ".join(text.split()).strip().rstrip(":").strip().lower()


def _is_xlsx_numeric_literal(v_stripped: str) -> bool:
    """Return True iff ``v_stripped`` parses as a finite numeric literal."""
    if not v_stripped:
        return False
    try:
        val = float(v_stripped)
    except ValueError:
        return False
    return math.isfinite(val)


def _extract_xlsx_baseline_sheets(
    path: Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> dict[str, _XlsxBaselineSheet] | None:
    """Parse worksheets in ``path`` with pure stdlib ZIP+XML under :class:`XmlReadBudget`."""
    try:
        st = path.stat()
        if not path.is_file() or st.st_size <= 0 or st.st_size > max_file_bytes:
            return None
    except OSError:
        return None

    budget = XmlReadBudget()
    sheets: dict[str, _XlsxBaselineSheet] = {}
    try:
        with zipfile.ZipFile(path, "r") as zf:
            member_map = _validate_zip_archive(zf)
            wb_info = _lookup_member(member_map, "xl/workbook.xml")
            if wb_info is None:
                return None
            wb_root = safe_parse_xml_bytes(
                safe_read_zip_member(zf, wb_info, budget=budget),
                context="xl/workbook.xml",
            )
            wb_rels = _parse_rels(zf, member_map, "xl/workbook.xml", budget)
            rel_by_id = {r.rel_id: r for r in wb_rels if not r.external}

            shared_strings: list[str] = []
            ss_info = _lookup_member(member_map, "xl/sharedStrings.xml")
            if ss_info is not None:
                ss_root = safe_parse_xml_bytes(
                    safe_read_zip_member(zf, ss_info, budget=budget),
                    context="xl/sharedStrings.xml",
                )
                shared_strings = _extract_shared_strings(ss_root)

            sheet_entries: list[tuple[str, str]] = []
            for elem in wb_root.iter():
                if _local_name(elem.tag) != "sheet":
                    continue
                sheet_name = elem.attrib.get("name", "Sheet")
                rel_id = _rel_id_attr(elem)
                rel = rel_by_id.get(rel_id)
                if rel is not None:
                    sheet_entries.append((sheet_name, rel.resolved_target))

            for sheet_name, sheet_member in sheet_entries:
                sheet_info = _lookup_member(member_map, sheet_member)
                if sheet_info is None:
                    continue
                sheet_root = safe_parse_xml_bytes(
                    safe_read_zip_member(zf, sheet_info, budget=budget),
                    context=sheet_member,
                )
                sheet_data = next(
                    (c for c in sheet_root if _local_name(c.tag) == "sheetData"), None
                )
                ab_labels: dict[int, str] = {}
                abc_labels: dict[int, str] = {}
                abc_raw_labels: dict[int, str] = {}
                numeric_input_cells: list[tuple[int, int, str]] = []
                formula_cells: set[tuple[int, int]] = set()
                row_formula_counts: Counter[int] = Counter()
                row_numeric_counts: Counter[int] = Counter()

                if sheet_data is not None:
                    next_row_num = 1
                    for row_elem in sheet_data:
                        if _local_name(row_elem.tag) != "row":
                            continue
                        r_attr = row_elem.attrib.get("r")
                        if r_attr and r_attr.isdigit():
                            row_num = int(r_attr)
                        else:
                            row_num = next_row_num
                        next_row_num = row_num + 1

                        next_col_num = 1
                        row_str_by_col: dict[int, str] = {}
                        for c_elem in row_elem:
                            if _local_name(c_elem.tag) != "c":
                                continue
                            raw_ref = c_elem.attrib.get("r", "")
                            parsed = _parse_cell_ref(raw_ref) if raw_ref else None
                            if parsed is not None:
                                col_num, cell_row = parsed
                                cell_ref = raw_ref
                            else:
                                col_num = next_col_num
                                cell_row = row_num
                                cell_ref = f"{_col_index_to_letters(col_num)}{cell_row}"
                            next_col_num = col_num + 1

                            cell_type = c_elem.attrib.get("t", "")
                            f_elem: ET.Element | None = None
                            v_elem: ET.Element | None = None
                            is_elem: ET.Element | None = None
                            for sub in c_elem:
                                slocal = _local_name(sub.tag)
                                if slocal == "f":
                                    f_elem = sub
                                elif slocal == "v":
                                    v_elem = sub
                                elif slocal == "is":
                                    is_elem = sub

                            v_stripped = (v_elem.text or "").strip() if v_elem is not None else ""
                            if f_elem is not None:
                                formula_cells.add((cell_row, col_num))
                                row_formula_counts[cell_row] += 1
                                if _is_xlsx_numeric_literal(v_stripped):
                                    row_numeric_counts[cell_row] += 1
                            elif cell_type in ("s", "inlineStr", "str"):
                                str_val = ""
                                if cell_type == "s":
                                    try:
                                        s_idx = int(v_stripped)
                                        if 0 <= s_idx < len(shared_strings):
                                            str_val = shared_strings[s_idx]
                                    except ValueError:
                                        str_val = ""
                                elif cell_type == "inlineStr":
                                    str_val = (
                                        _extract_inline_string(is_elem)
                                        if is_elem is not None
                                        else ""
                                    )
                                else:
                                    str_val = v_stripped
                                if 1 <= col_num <= 3 and str_val.strip():
                                    row_str_by_col.setdefault(col_num, str_val.strip())
                            elif cell_type not in ("b", "e") and _is_xlsx_numeric_literal(
                                v_stripped
                            ):
                                numeric_input_cells.append((cell_row, col_num, cell_ref))
                                row_numeric_counts[cell_row] += 1

                        if row_str_by_col:
                            for col_idx in sorted(row_str_by_col):
                                raw_lbl = row_str_by_col[col_idx]
                                norm_lbl = _norm_xlsx_row_label(raw_lbl)
                                if not norm_lbl:
                                    continue
                                if row_num not in abc_labels:
                                    abc_labels[row_num] = norm_lbl
                                    abc_raw_labels[row_num] = raw_lbl
                                if col_idx <= 2 and row_num not in ab_labels:
                                    ab_labels[row_num] = norm_lbl

                sheets[sheet_name] = _XlsxBaselineSheet(
                    ab_labels=ab_labels,
                    abc_labels=abc_labels,
                    abc_raw_labels=abc_raw_labels,
                    numeric_input_cells=numeric_input_cells,
                    formula_cells=formula_cells,
                    row_formula_counts=row_formula_counts,
                    row_numeric_counts=row_numeric_counts,
                )
    except Exception:  # noqa: BLE001 — fail open on malformed archive/XML
        return None
    return sheets


def _check_xlsx_baseline_diff(
    target: Path,
    backup_path: Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    request_text: str = "",
    backup_hint_suffix: str = "",
) -> list[IntegrityFinding]:
    """Pure-stdlib $0 XLSX baseline-diff rules against a pre-mutation backup.

    Catches two silent workbook regressions on in-place edits with strict
    zero-FP guards:
    1. ``XLSX_INPUT_CELLS_OVERWRITTEN_WITH_FORMULAS``: non-summary pre-existing
       numeric input literals overwritten with formulas at the same aligned
       ``(sheet, ref)`` (``>= 3`` cells and ``>= 20%`` of retained numeric
       inputs on a row-aligned sheet).
    2. ``XLSX_SUMMARY_ROW_DELETED``: pre-existing ``Total``/``Subtotal``/
       ``Summary`` row (holding ``>= 1`` formula or ``>= 2`` numeric cells)
       completely missing from a retained sheet (immune to row shifts).
    """
    pre_sheets = _extract_xlsx_baseline_sheets(backup_path, max_file_bytes=max_file_bytes)
    post_sheets = _extract_xlsx_baseline_sheets(target, max_file_bytes=max_file_bytes)
    if not pre_sheets or not post_sheets:
        return []

    findings: list[IntegrityFinding] = []
    path_str = str(target)

    # Sub-rule A1: XLSX_INPUT_CELLS_OVERWRITTEN_WITH_FORMULAS
    if not (request_text and _REQUEST_CONVERT_TO_FORMULAS_RE.search(request_text)):
        overwritten_samples: list[str] = []
        overwritten_total = 0
        pre_inputs_affected_total = 0
        for sheet_name, pre_sh in pre_sheets.items():
            post_sh = post_sheets.get(sheet_name)
            if post_sh is None:
                continue
            # Row-alignment guard: require >= 50% col A/B label alignment on
            # sheets with >= 4 labeled rows so row insertions/sorts never FP.
            if len(pre_sh.ab_labels) >= 4:
                aligned = sum(
                    1
                    for r_num, lbl in pre_sh.ab_labels.items()
                    if post_sh.ab_labels.get(r_num) == lbl
                )
                if aligned * 2 < len(pre_sh.ab_labels):
                    continue

            summary_rows = {
                r_num
                for r_num, lbl in pre_sh.abc_labels.items()
                if _XLSX_SUMMARY_ROW_LABEL_RE.search(lbl) is not None
            }
            sheet_pre_inputs = 0
            sheet_converted = 0
            sheet_samples: list[str] = []
            for r_num, c_num, cell_ref in pre_sh.numeric_input_cells:
                if r_num in summary_rows:
                    continue
                if (
                    r_num in pre_sh.ab_labels
                    and post_sh.ab_labels.get(r_num) != pre_sh.ab_labels[r_num]
                ):
                    continue
                sheet_pre_inputs += 1
                if (r_num, c_num) in post_sh.formula_cells:
                    sheet_converted += 1
                    if len(sheet_samples) < MAX_FINDING_SAMPLES:
                        sheet_samples.append(f"{sheet_name}!{cell_ref}")

            if (
                sheet_converted >= 3
                and sheet_pre_inputs > 0
                and sheet_converted * 5 >= sheet_pre_inputs
            ):
                overwritten_total += sheet_converted
                pre_inputs_affected_total += sheet_pre_inputs
                for sample in sheet_samples:
                    if len(overwritten_samples) < MAX_FINDING_SAMPLES:
                        overwritten_samples.append(sample)

        if overwritten_total >= 3:
            loc = "; ".join(overwritten_samples)
            findings.append(
                IntegrityFinding(
                    code="XLSX_INPUT_CELLS_OVERWRITTEN_WITH_FORMULAS",
                    severity="error",
                    path=path_str,
                    location=loc,
                    message=(  # i18n: ignore model-facing prompt
                        f"Pre-existing numeric input cells were overwritten with formulas "
                        f"({overwritten_total}/{pre_inputs_affected_total} aligned input "
                        f"cell(s): {loc})."
                    ),
                    remediation_hint=(  # i18n: ignore model-facing prompt
                        "Preserve the original workbook's raw numeric input cells instead of "
                        "replacing input literals with derived formulas, and add new calculated "
                        "formulas only in requested output/summary cells."
                        f"{backup_hint_suffix}"
                    ),
                    blocking=True,
                    affected_count=overwritten_total,
                )
            )

    # Sub-rule A2: XLSX_SUMMARY_ROW_DELETED
    if not (request_text and _REQUEST_REMOVE_ROWS_OR_RESTRUCTURE_RE.search(request_text)):
        deleted_summaries: list[str] = []
        for sheet_name, pre_sh in pre_sheets.items():
            post_sh = post_sheets.get(sheet_name)
            if post_sh is None:
                continue
            pre_summary_rows = [
                (r_num, norm_lbl)
                for r_num, norm_lbl in sorted(pre_sh.abc_labels.items())
                if _XLSX_STRICT_SUMMARY_LABEL_RE.search(norm_lbl) is not None
                and (
                    pre_sh.row_formula_counts.get(r_num, 0) >= 1
                    or pre_sh.row_numeric_counts.get(r_num, 0) >= 2
                )
            ]
            if not pre_summary_rows:
                continue
            post_summary_count = sum(
                1
                for r_num, norm_lbl in post_sh.abc_labels.items()
                if _XLSX_STRICT_SUMMARY_LABEL_RE.search(norm_lbl) is not None
                and (
                    post_sh.row_formula_counts.get(r_num, 0) >= 1
                    or post_sh.row_numeric_counts.get(r_num, 0) >= 2
                )
            )
            # If the retained sheet still holds at least as many populated
            # strict-summary rows (formulas or >=2 numeric values), a label
            # rename such as "Total" -> "Grand Total" is not a deletion.
            if post_summary_count >= len(pre_summary_rows):
                continue
            post_label_set = set(post_sh.abc_labels.values())
            for r_num, norm_lbl in pre_summary_rows:
                if norm_lbl not in post_label_set:
                    raw_lbl = pre_sh.abc_raw_labels.get(r_num, norm_lbl)
                    deleted_summaries.append(f"{sheet_name}!row {r_num} ({raw_lbl})")

        if deleted_summaries:
            samples = deleted_summaries[:MAX_FINDING_SAMPLES]
            loc = "; ".join(samples)
            findings.append(
                IntegrityFinding(
                    code="XLSX_SUMMARY_ROW_DELETED",
                    severity="error",
                    path=path_str,
                    location=loc,
                    message=(  # i18n: ignore model-facing prompt
                        f"Pre-existing summary/total row(s) were deleted from retained "
                        f"worksheet(s): {loc}."
                    ),
                    remediation_hint=(  # i18n: ignore model-facing prompt
                        "Restore the deleted summary/total row(s) and their formulas on the "
                        "retained worksheet(s) so totals remain intact alongside your updates."
                        f"{backup_hint_suffix}"
                    ),
                    blocking=True,
                    affected_count=len(deleted_summaries),
                )
            )

    return findings


#: Blocking structural defect codes that qualify for adaptive Step 2.25 repair
#: budget expansion on multi-slide/multi-chart template restorations.
_ADAPTIVE_STRUCTURAL_CODES: frozenset[str] = frozenset(
    {"PPTX_TEMPLATE_WIPED", "PPTX_CHART_DROPPED", "XLSX_CHART_DROPPED"}
)
_WIPED_SLIDE_MSG_RE = re.compile(r"\bon\s+(\d+)/\d+\s+slide(?:\(s\)|s)?\b", re.IGNORECASE)
_SLIDE_LOC_RE = re.compile(r"\bSlide\s+\d+\b", re.IGNORECASE)

#: Unambiguously temporary/staging stem or workspace-relative parent directory
#: tokens for standalone (``has_other_primary_xlsx=False``) brand-new scratch
#: workbook ``XLSX_FORMULA_CACHE_STALE`` FP exclusion. Ordinary deliverable
#: words (``work``, ``out``, ``draft``, ``backup``) are intentionally excluded
#: so standalone workbooks like ``work_schedule.xlsx`` or ``out/q3_model.xlsx``
#: remain blocking when they are the sole workbook produced.
_SCRATCH_WORKBOOK_TOKEN_RE = re.compile(
    r"^(?:stage\d*|tmp\d*|temp\d*|scratch|intermediate)$",
    re.IGNORECASE,
)


def _wiped_slide_count(finding: Any) -> int:
    """Extract wiped-slide count for a ``PPTX_TEMPLATE_WIPED`` finding."""
    count = int(getattr(finding, "affected_count", 0) or 0)
    if count > 0:
        return count
    msg = str(getattr(finding, "message", "") or "")
    match = _WIPED_SLIDE_MSG_RE.search(msg)
    if match is not None:
        return int(match.group(1))
    loc = str(getattr(finding, "location", "") or "")
    return len(_SLIDE_LOC_RE.findall(loc))


#: Default adaptive Step 2.25 request-budget ceiling for large multi-slide /
#: multi-sheet structural repairs (restored to 16 in Gen 21B so multi-slide
#: template restorations never starve; Save-Commit Grace +2 still protects
#: against commit-cliff tracebacks).
INTEGRITY_GATE_BUDGET_MAX_REQUESTS = 16


def compute_step225_repair_budget(
    blocking_findings: Sequence[Any],
    *,
    base_requests: int = 12,
    max_requests: int = INTEGRITY_GATE_BUDGET_MAX_REQUESTS,
) -> int:
    """Compute adaptive Step 2.25 repair request budget for structural wipes.

    Keeps ``base_requests`` (12) for all normal findings (syntax errors, stale
    caches, 1-2 wiped slides, or a single dropped chart). Expands cleanly up to
    ``max_requests`` (16) only when multi-slide template wipes (3-4 slides ->
    14, 5+ slides -> 16) or >=2 distinct blocking structural findings (16)
    require multi-step XML extraction and visual re-verification.
    """
    budget = base_requests
    wiped_slides = 0
    distinct_structural_codes_and_paths: set[tuple[str, str]] = set()
    structural_count = 0
    for finding in blocking_findings:
        if not bool(getattr(finding, "blocking", True)):
            continue
        code = str(getattr(finding, "code", "") or "")
        if code in _ADAPTIVE_STRUCTURAL_CODES:
            structural_count += 1
            distinct_structural_codes_and_paths.add((code, str(getattr(finding, "path", "") or "")))
        if code == "PPTX_TEMPLATE_WIPED":
            wiped_slides += _wiped_slide_count(finding)

    if wiped_slides >= 3:
        extra_steps = (wiped_slides - 1) // 2
        budget = max(budget, min(max_requests, base_requests + 2 * extra_steps))
    if len(distinct_structural_codes_and_paths) >= 2 or structural_count >= 2:
        budget = max(budget, min(max_requests, base_requests + 4))
    return budget


def _xlsx_path_mentioned_in_texts(
    resolved: Path,
    *,
    cwd: Path | None,
    request_text: str,
    final_text: str,
) -> bool:
    """Return True when ``resolved``'s basename or workspace-relative path appears in text."""
    combined = f"{request_text or ''}\n{final_text or ''}".lower()
    if not combined.strip():
        return False
    basename = resolved.name.lower()
    if basename and basename in combined:
        return True
    if cwd is not None:
        try:
            real_base = Path(os.path.realpath(str(cwd.expanduser())))
            real_path = Path(os.path.realpath(str(resolved)))
            rel_posix = real_path.relative_to(real_base).as_posix().lower()
            if rel_posix and (rel_posix in combined or rel_posix.replace("/", "\\") in combined):
                return True
        except (OSError, ValueError):
            pass
    return False


def _matches_scratch_workbook_name_or_dir(resolved: Path, *, cwd: Path | None) -> bool:
    """Return True when a brand-new workbook's stem or workspace-relative parent is scratch."""
    stem_tokens = [tok for tok in re.split(r"[^a-z0-9]+", resolved.stem.lower()) if tok]
    if any(_SCRATCH_WORKBOOK_TOKEN_RE.fullmatch(tok) for tok in stem_tokens):
        return True
    parent_segments: tuple[str, ...] = ()
    if cwd is not None:
        try:
            real_base = Path(os.path.realpath(str(cwd.expanduser())))
            real_path = Path(os.path.realpath(str(resolved)))
            rel = real_path.relative_to(real_base)
            parent_segments = rel.parts[:-1]
        except (OSError, ValueError):
            parent_segments = (resolved.parent.name,) if resolved.parent.name else ()
    elif resolved.parent.name:
        parent_segments = (resolved.parent.name,)
    for segment in parent_segments:
        seg_tokens = [tok for tok in re.split(r"[^a-z0-9]+", segment.lower()) if tok]
        if any(_SCRATCH_WORKBOOK_TOKEN_RE.fullmatch(tok) for tok in seg_tokens):
            return True
    return False


def is_scratch_xlsx_for_cache_check(
    resolved: Path,
    *,
    cwd: Path | None = None,
    request_text: str = "",
    final_text: str = "",
    has_other_primary_xlsx: bool = False,
) -> bool:
    """Return True when a brand-new (``pre_fp is None``) workbook is an intermediate scratch file.

    Excludes unmentioned intermediate/staging ``.xlsx``/``.xlsm`` files (e.g.
    ``x/out/stage1.xlsx`` created while repairing ``Desktop/Model.xlsx`` in
    place) from blocking ``XLSX_FORMULA_CACHE_STALE`` while preserving blocking
    coverage on every in-place edited workbook (caller only invokes this when
    ``pre_fp is None``) and every newly created workbook named in the request or
    final summary.
    """
    if resolved.suffix.lower() not in (".xlsx", ".xlsm"):
        return False
    if _xlsx_path_mentioned_in_texts(
        resolved,
        cwd=cwd,
        request_text=request_text,
        final_text=final_text,
    ):
        return False
    return has_other_primary_xlsx or _matches_scratch_workbook_name_or_dir(resolved, cwd=cwd)


# ---------------------------------------------------------------------------
# Git-tracked credential leak scanner (GIT_CREDENTIAL_LEAK)
# ---------------------------------------------------------------------------


def _is_test_fixture_path(path_obj: Path) -> bool:
    """Return True when ``path_obj`` identifies a test or test-fixture file."""
    name_lower = path_obj.name.lower()
    if name_lower.startswith("test_") or name_lower.endswith(
        ("_test.py", ".test.ts", ".test.js", ".spec.ts", ".spec.js")
    ):
        return True
    lower_parts = [part.lower() for part in path_obj.parts[:-1]]
    return any(part in _TEST_FIXTURE_DIR_NAMES for part in lower_parts)


def _is_env_filename(name: str) -> bool:
    lower = name.lower()
    return lower == ".env" or lower.startswith(".env.")


def _is_placeholder_secret_value(value: str, line: str, *, label: str = "") -> bool:
    """Return True when a matched candidate value is clearly a placeholder or env lookup."""
    stripped = value.strip()
    if not stripped:
        return True
    val_lower = stripped.lower()
    # Stripe publishable client-side keys (the two prefixes below) are public by
    # design; only secret/restricted keys should block.
    if val_lower.startswith(("pk_live_", "pk_test_")):
        return True
    # Reject filesystem paths and non-webhook HTTP(S) URLs so allowing `/+=` in
    # base64/AWS secret values never false-positives on paths like `/path/to/file`.
    if label != "slack-webhook-url" and val_lower.startswith(_NON_SECRET_PATH_OR_URL_PREFIXES):
        return True
    # Strip Stripe's own `sk_test_`/`rk_test_` issuer prefix before checking `"test_"`
    # placeholder markers so real test-mode secret keys are still caught, while
    # `sk_test_example...` or `WANDB_API_KEY = "test_key_..."` remain exempted.
    marker_check_val = (
        val_lower[8:] if val_lower.startswith(("sk_test_", "rk_test_")) else val_lower
    )
    if any(marker in marker_check_val for marker in _PLACEHOLDER_SECRET_SUBSTRINGS):
        return True
    if _TEMPLATE_VALUE_RE.search(stripped) is not None or stripped.startswith("$"):
        return True
    # Single/two-character repeated dummy strings (e.g. ``0000000000000000``, ``abababababababab``).
    if len(set(val_lower)) <= 2:
        return True
    if label in ("dsn-password", "dsn-password-plain") and val_lower in _GENERIC_PLACEHOLDER_VALUES:
        return True
    line_lower = line.lower()
    if ("os.environ" in line_lower or "os.getenv" in line_lower) and (
        stripped in {"os.environ", "os.getenv"}
        or (
            _ENV_VAR_IDENT_RE.fullmatch(stripped) is not None
            and re.search(
                r"""os\.(?:getenv|environ(?:\.(?:get|pop|setdefault))?)"""
                rf"""\s*[\[(]\s*["']{re.escape(stripped)}["']""",
                line,
            )
            is not None
        )
    ):
        return True
    return False


def check_text_for_credential_leaks(
    path: Path | str,
    content: str,
    *,
    max_bytes: int = DEFAULT_MAX_CREDENTIAL_FILE_BYTES,
    allow_env_file: bool = False,
    only_lines: Collection[int] | None = None,
) -> list[IntegrityFinding]:
    """Scan ``content`` for high-confidence hardcoded credentials (zero secret echo).

    Reuses high-precision shapes from :mod:`local_operator.redaction_shapes` plus
    high-confidence key-assignment patterns while strictly excluding placeholders,
    test fixtures, and (unless ``allow_env_file=True`` for git-tracked ``.env``
    files) ``.env``/``.env.*`` filenames. When ``only_lines`` is provided, only
    matches on those 1-indexed line numbers are reported so pre-existing baseline
    credentials outside agent-added diff hunks do not trigger false positives.
    Never prints the raw secret value.
    """
    path_obj = Path(path)
    path_str = str(path_obj)
    if _is_test_fixture_path(path_obj):
        return []
    if not allow_env_file and _is_env_filename(path_obj.name):
        return []
    if not content or "\x00" in content:
        return []
    if len(content) > max_bytes or len(content.encode("utf-8", errors="ignore")) > max_bytes:
        return []
    allowed_lines: frozenset[int] | None = frozenset(only_lines) if only_lines is not None else None
    if allowed_lines is not None and not allowed_lines:
        return []

    lines = content.splitlines()
    # Map line number -> best redacted label (one finding sample per line).
    line_hits: dict[int, str] = {}

    def _line_text(line_no: int) -> str:
        return lines[line_no - 1] if 1 <= line_no <= len(lines) else ""

    # 1. High-precision shapes from redaction_shapes.CREDENTIAL_SHAPES.
    if redaction_shapes.has_shape_anchor(content):
        for shape in _HIGH_PRECISION_CREDENTIAL_SHAPES:
            for match in shape.pattern.finditer(content):
                if shape.guard is not None and not shape.guard(match):
                    continue
                try:
                    raw_val = (
                        match.group(shape.secret_group)
                        if shape.secret_group is not None
                        else match.group(0)
                    )
                except IndexError:
                    raw_val = match.group(0)
                if not raw_val:
                    continue
                line_no = content.count("\n", 0, match.start()) + 1
                if allowed_lines is not None and line_no not in allowed_lines:
                    continue
                if _is_placeholder_secret_value(raw_val, _line_text(line_no), label=shape.label):
                    continue
                line_hits.setdefault(line_no, shape.label)

    # 2. High-confidence key-assignment patterns (quoted + unquoted .env/shell/YAML).
    for pattern in (_CREDENTIAL_KEY_ASSIGN_QUOTED_RE, _CREDENTIAL_KEY_ASSIGN_UNQUOTED_RE):
        for match in pattern.finditer(content):
            key_name = match.group("key").strip()
            raw_val = match.group("val")
            line_no = content.count("\n", 0, match.start()) + 1
            if allowed_lines is not None and line_no not in allowed_lines:
                continue
            if _is_placeholder_secret_value(raw_val, _line_text(line_no), label=key_name):
                continue
            # Prefer explicit key name (e.g. WANDB_API_KEY) on the line when both match.
            line_hits[line_no] = key_name

    if not line_hits:
        return []

    ordered_samples = [
        f"line {ln} ({label})" for ln, label in sorted(line_hits.items())[:MAX_FINDING_SAMPLES]
    ]
    return [
        IntegrityFinding(
            code="GIT_CREDENTIAL_LEAK",
            severity="error",
            path=path_str,
            location="; ".join(ordered_samples),
            message=(  # i18n: ignore model-facing prompt
                f"Hardcoded credential detected in {path_str} at "
                f"{'; '.join(ordered_samples)} (values redacted)."
            ),
            remediation_hint=_GIT_CREDENTIAL_REMEDIATION_HINT,
            blocking=True,
        )
    ]


def _locate_git_root(path: Path) -> Path | None:
    """Walk upward from ``path`` to locate enclosing ``.git`` without spawning git."""
    try:
        current = path.resolve()
    except OSError:
        return None
    if current.is_file():
        current = current.parent
    for parent in (current, *current.parents):
        if (parent / ".git").exists():
            return parent
    return None


def _run_git_text(cwd: Path, args: Sequence[str], *, timeout_s: float = 2.0) -> str | None:
    """Run one non-interactive git query with ``timeout_s`` and isolated git config."""
    env = {
        key: val
        for key, val in os.environ.items()
        if key in {"PATH", "HOME", "USER", "LANG", "LC_ALL", "TZ", "TMPDIR"}
    }
    env["GIT_CONFIG_SYSTEM"] = "/dev/null"
    # Imported here: the package is heavy, and a session has it loaded already.
    from local_operator.guardrails import git_launcher

    try:
        completed = git_launcher.run(
            ["-c", "core.quotePath=false", *args],
            cwd=str(cwd),
            base=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.decode("utf-8", errors="replace")


def _parse_porcelain_tracked_paths(raw: str) -> list[str]:
    """Parse ``git status --porcelain -z`` returning tracked/staged paths (never ``??``/``!!``)."""
    paths: list[str] = []
    tokens = raw.split("\0")
    idx = 0
    while idx < len(tokens):
        entry = tokens[idx]
        idx += 1
        if len(entry) < 4:
            continue
        status = entry[:2]
        rel_path = entry[3:]
        if "R" in status or "C" in status:
            if idx < len(tokens):
                idx += 1
        # Skip untracked, ignored, staged-deleted (`D  .env` from `git rm --cached`),
        # and worktree-deleted (` D .env`) entries.
        if status in ("??", "!!") or "D" in status:
            continue
        if rel_path and not rel_path.endswith("/"):
            paths.append(rel_path)
    return paths


def _normalize_git_relpath(rel: str) -> str:
    """Normalize a git-relative POSIX path, returning empty string if invalid/escaping."""
    norm = posixpath.normpath(rel.replace("\\", "/").lstrip("/"))
    if not norm or norm == "." or norm.startswith(".."):
        return ""
    return norm


_GIT_DIFF_ADDED_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)
_GIT_DIFF_DEVNULL_RE = re.compile(r"^--- /dev/null$", re.MULTILINE)
_GIT_DIFF_BINARY_RE = re.compile(r"^(?:Binary files .+ differ|GIT binary patch)$", re.MULTILINE)
_GIT_DIFF_MODE_ONLY_LINE_RE = re.compile(r"^(?:diff --git |old mode |new mode )")


def _git_added_line_numbers(
    git_root: Path, base_ref: str, rel: str, *, timeout_s: float = 2.0
) -> set[int] | None:
    # Compare base_ref directly to working tree (captures committed + staged +
    # unstaged edits). Returns:
    #   - None: git failed, newly created/tracked file (`--- /dev/null`), binary
    #     or `-diff` diff (`Binary files ... differ`), or unrecognized non-empty
    #     diff format -> scan all lines (fail-closed)
    #   - set(): byte-identical to base_ref, mode-only change, or deleted-only
    #     hunks -> 0 agent-added lines -> skip
    #   - non-empty set[int]: exact 1-indexed added/modified lines in disk file
    diff_text = _run_git_text(
        git_root,
        ("diff", "-U0", "--no-renames", "--no-ext-diff", "--no-textconv", base_ref, "--", rel),
        timeout_s=timeout_s,
    )
    if diff_text is None:
        return None
    if not diff_text:
        return set()
    if (
        _GIT_DIFF_DEVNULL_RE.search(diff_text) is not None
        or _GIT_DIFF_BINARY_RE.search(diff_text) is not None
    ):
        return None
    added: set[int] = set()
    saw_hunk = False
    for match in _GIT_DIFF_ADDED_HUNK_RE.finditer(diff_text):
        saw_hunk = True
        start = int(match.group(1))
        count = 1 if match.group(2) is None else int(match.group(2))
        if count > 0:
            added.update(range(start, start + count))
    if not saw_hunk:
        # Fail closed on unrecognized non-empty diffs while still letting pure
        # file-mode changes (`old mode`/`new mode` with identical bytes) skip.
        non_empty_lines = [ln for ln in diff_text.splitlines() if ln]
        if non_empty_lines and all(
            _GIT_DIFF_MODE_ONLY_LINE_RE.match(ln) is not None for ln in non_empty_lines
        ):
            return set()
        return None
    return added


def _backup_added_line_numbers(backup_text: str, post_text: str) -> set[int]:
    # Fallback line-level hunk diff when no pre-turn git commit exists (e.g. fresh git init).
    old_lines = backup_text.splitlines()
    new_lines = post_text.splitlines()
    added: set[int] = set()
    for tag, _i1, _i2, j1, j2 in difflib.SequenceMatcher(
        None, old_lines, new_lines, autojunk=False
    ).get_opcodes():
        if tag in ("replace", "insert"):
            added.update(range(j1 + 1, j2 + 1))
    return added


def check_git_tracked_credentials(
    repo_root: Path,
    *,
    git_start_head: str | None = None,
    candidate_relpaths: Sequence[str] = (),
    unchanged_baseline_paths: Collection[Path] = (),
    pre_mutation_backups: Mapping[str, Path] | None = None,
    max_files: int = 64,
    max_file_bytes: int = DEFAULT_MAX_CREDENTIAL_FILE_BYTES,
    max_wall_ms: float = 150.0,
) -> list[IntegrityFinding]:
    """Scan git-tracked modified/staged/committed files for hardcoded credentials.

    Excludes ``.gitignore``-ignored and untracked ``.env`` files while STILL
    catching ``.env`` files that were force-staged (``git add -f .env``) or
    committed into git. When ``git_start_head`` is valid and ``git diff`` succeeds,
    restricts scanning to agent-added/modified diff lines in modified/staged/
    committed/candidate files currently in the git index (``git ls-files``) so
    pre-existing untouched baseline files and unmodified pre-existing lines are
    not flagged. When no pre-turn commit exists (e.g. fresh ``git init``), uses
    ``unchanged_baseline_paths`` and ``pre_mutation_backups`` to avoid flagging
    pre-existing workspace files while still scanning newly added files/hunks and
    force-tracked ``.env`` files. Bounded by ``max_files``, ``max_file_bytes``,
    and ``max_wall_ms``.
    """
    git_root = _locate_git_root(Path(repo_root))
    if git_root is None:
        return []

    ls_raw = _run_git_text(git_root, ("ls-files", "-z"), timeout_s=2.0)
    tracked_list: list[str] = []
    tracked_set: set[str] = set()
    for p in ls_raw.split("\0") if ls_raw else []:
        if not p:
            continue
        norm = _normalize_git_relpath(p)
        if norm and norm not in tracked_set:
            tracked_set.add(norm)
            tracked_list.append(norm)

    status_raw = _run_git_text(git_root, ("status", "--porcelain", "-z"), timeout_s=2.0)
    status_tracked = _parse_porcelain_tracked_paths(status_raw) if status_raw else []

    diff_committed: list[str] = []
    diff_ok = False
    clean_start_head = git_start_head.strip() if git_start_head else ""
    if clean_start_head:
        diff_raw = _run_git_text(
            git_root,
            ("diff", "--name-only", "--diff-filter=d", "-z", f"{clean_start_head}..HEAD"),
            timeout_s=2.0,
        )
        if diff_raw is not None:
            diff_ok = True
            diff_committed = [p for p in diff_raw.split("\0") if p]

    unchanged_realpaths: set[str] = set()
    for base_p in unchanged_baseline_paths:
        try:
            unchanged_realpaths.add(os.path.realpath(str(base_p)))
        except OSError:
            unchanged_realpaths.add(str(base_p))

    backup_map: dict[str, Path] = {}
    if pre_mutation_backups:
        for raw_k, raw_v in pre_mutation_backups.items():
            try:
                backup_map[os.path.realpath(str(raw_k))] = Path(raw_v)
            except OSError:
                backup_map[str(raw_k)] = Path(raw_v)

    # Start the file-scan wall budget AFTER the bounded git metadata queries so
    # subprocess fork latency on loaded hosts never starves scanning changed files.
    deadline = time.monotonic() + (max(0.0, float(max_wall_ms)) / 1000.0)

    # Gate EVERY enqueued path on ``tracked_set`` (exact current git index from
    # ``git ls-files -z``) so files removed via ``git rm --cached`` (staged or
    # committed) while left on disk are never scanned with ``allow_env_file=True``.
    ordered_relpaths: list[str] = []
    seen_rel: set[str] = set()

    def _enqueue(rel: str) -> None:
        norm = _normalize_git_relpath(rel)
        if not norm or norm not in tracked_set or norm in seen_rel:
            return
        seen_rel.add(norm)
        ordered_relpaths.append(norm)

    for rel in status_tracked:
        _enqueue(rel)
    for rel in diff_committed:
        _enqueue(rel)
    for rel in candidate_relpaths:
        _enqueue(str(rel))

    # Only fall back to scanning all tracked files when no valid ``git_start_head``
    # diff is available (e.g., fresh ``git init``, mid-turn clone, or unborn/invalid ref).
    if not diff_ok:
        for rel in tracked_list:
            if _is_env_filename(posixpath.basename(rel)):
                _enqueue(rel)
        for rel in tracked_list:
            _enqueue(rel)

    findings: list[IntegrityFinding] = []
    scanned = 0
    for rel in ordered_relpaths:
        if scanned >= max_files:
            break
        if scanned > 0 and max_wall_ms > 0 and time.monotonic() >= deadline:
            break
        rel_path = Path(rel)
        if _is_test_fixture_path(rel_path):
            continue
        if rel_path.suffix.lower() in _NON_TEXT_CREDENTIAL_EXTENSIONS:
            continue
        disk_path = git_root / rel_path
        is_env = _is_env_filename(rel_path.name)
        disk_real: str | None = None
        if not diff_ok and not is_env and unchanged_realpaths:
            try:
                disk_real = os.path.realpath(str(disk_path))
            except OSError:
                disk_real = str(disk_path)
            if disk_real in unchanged_realpaths:
                continue
        try:
            if is_link(disk_path) or not disk_path.is_file():
                continue
            st = disk_path.stat()
            if st.st_size <= 0 or st.st_size > max_file_bytes:
                continue
            raw = disk_path.read_bytes()
        except OSError:
            continue
        scanned += 1
        if b"\x00" in raw[:8192]:
            continue
        text = raw.decode("utf-8", errors="replace")
        only_lines: set[int] | None = None
        if diff_ok and clean_start_head:
            only_lines = _git_added_line_numbers(git_root, clean_start_head, rel)
            if only_lines is not None and not only_lines:
                continue
        elif not is_env and backup_map:
            if disk_real is None:
                try:
                    disk_real = os.path.realpath(str(disk_path))
                except OSError:
                    disk_real = str(disk_path)
            backup_path = backup_map.get(disk_real)
            if backup_path is not None:
                try:
                    if not is_link(backup_path) and backup_path.is_file():
                        b_st = backup_path.stat()
                        if 0 <= b_st.st_size <= max_file_bytes:
                            b_raw = backup_path.read_bytes()
                            if b"\x00" not in b_raw[:8192]:
                                backup_text = b_raw.decode("utf-8", errors="replace")
                                only_lines = _backup_added_line_numbers(backup_text, text)
                                if not only_lines:
                                    continue
                except OSError:
                    only_lines = None
        findings.extend(
            check_text_for_credential_leaks(
                rel_path,
                text,
                max_bytes=max_file_bytes,
                allow_env_file=True,
                only_lines=only_lines,
            )
        )
    return findings


# ---------------------------------------------------------------------------
# Gen 32/33 Pillar 2: $0 Deterministic Pre-Mutation Structural Preservation Diff
# ---------------------------------------------------------------------------

#: Hard ceiling on formatted structural diff digest injected into verification prompts.
MAX_STRUCTURAL_DIFF_CHARS = 2_500
_STRUCTURAL_DIFF_MAX_FILES = 6
_STRUCTURAL_DIFF_MAX_XLSX_SHEETS = 12
_STRUCTURAL_DIFF_MAX_XLSX_ROWS = 60
_STRUCTURAL_DIFF_MAX_XLSX_ANCHOR_COLS = 20
_STRUCTURAL_DIFF_MAX_LABEL_SAMPLES = 8
_STRUCTURAL_DIFF_MAX_MARKUP_BYTES = 2 * 1024 * 1024
_STRUCTURAL_DIFF_SUPPORTED_EXTS: frozenset[str] = frozenset(
    {".xlsx", ".xlsm", ".tex", ".md", ".pptx", ".odp", ".docx"}
)

_TEX_SECTION_HEADING_RE = re.compile(r"\\((?:sub){0,2}section)\*?\s*(?:\[[^\]]*\])?\s*\{([^{}]*)\}")
_TEX_LAYOUT_WRAPPER_RE = re.compile(r"\\begin\s*\{(samepage|minipage|KeepTogether)\}|\\needspace\b")
_TEX_ITEM_LABEL_RE = re.compile(
    r"\\item(?:\s*\[[^\]]*\])?\s+"
    r"(?:\\(?:textbf|emph|textit|texttt)\s*\{\s*)?"
    r"([A-Za-z0-9][^\n\\{}:]{1,47}?)"
    r"(?:\s*\})?\s*:"
)
_MD_FENCE_BLOCK_RE = re.compile(
    r"(?m)^[ \t]*(`{3,}|~{3,})[^\n]*\n.*?^[ \t]*\1[ \t]*$",
    re.DOTALL,
)
_MD_ATX_HEADING_RE = re.compile(r"(?m)^(#{1,4})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_MD_BULLET_LABEL_RE = re.compile(
    r"(?m)^[ \t]*[-*+][ \t]+(?:\*{1,2}|_{1,2}|`)?"
    r"([A-Za-z0-9][^\n:]{1,47}?)"
    r"(?:\*{1,2}|_{1,2}|`)?[ \t]*:"
)
_ODP_DRAWABLE_TAGS: frozenset[str] = frozenset(
    {"frame", "custom-shape", "rect", "ellipse", "line", "polygon", "polyline", "path", "g"}
)


@dataclass(frozen=True)
class _XlsxSheetStructuralData:
    row_count: int
    headers: dict[str, str]
    col_a: dict[int, str]
    max_col: int
    used_cols: frozenset[int]
    anchor_positions: dict[str, tuple[int, int]]


def _extract_xlsx_structural_snapshot(
    path: Path,
) -> tuple[list[str], dict[str, _XlsxSheetStructuralData], dict[str, _XlsxChartMetrics]] | None:
    """Extract sheet structure, bounds, anchor positions, and chart XML metrics."""
    budget = XmlReadBudget()
    with zipfile.ZipFile(path, "r") as zf:
        member_map = _validate_zip_archive(zf)
        wb_info = _lookup_member(member_map, "xl/workbook.xml")
        if wb_info is None:
            return None
        wb_root = safe_parse_xml_bytes(
            safe_read_zip_member(zf, wb_info, budget=budget),
            context="xl/workbook.xml",
        )
        wb_rels = _parse_rels(zf, member_map, "xl/workbook.xml", budget)
        rel_by_id = {r.rel_id: r for r in wb_rels if not r.external}

        shared_strings: list[str] = []
        ss_info = _lookup_member(member_map, "xl/sharedStrings.xml")
        if ss_info is not None:
            try:
                ss_root = safe_parse_xml_bytes(
                    safe_read_zip_member(zf, ss_info, budget=budget),
                    context="xl/sharedStrings.xml",
                )
                shared_strings = _extract_shared_strings(ss_root)
            except (ET.ParseError, OoxmlSafetyError):
                shared_strings = []

        sheet_order: list[str] = []
        sheet_entries: list[tuple[str, str]] = []
        for elem in wb_root.iter():
            if _local_name(elem.tag) != "sheet":
                continue
            s_name = (elem.attrib.get("name") or "Sheet").strip() or "Sheet"
            sheet_order.append(s_name)
            rel = rel_by_id.get(_rel_id_attr(elem))
            if rel is not None:
                sheet_entries.append((s_name, rel.resolved_target))
        if not sheet_entries:
            fallback_members = sorted(
                (
                    name
                    for name in member_map
                    if re.match(r"^xl/worksheets/sheet\d+\.xml$", name, re.IGNORECASE)
                ),
                key=_natural_sort_key,
            )
            sheet_entries = [
                (
                    sheet_order[idx] if idx < len(sheet_order) else f"Sheet{idx + 1}",
                    member,
                )
                for idx, member in enumerate(fallback_members)
            ]
            if not sheet_order:
                sheet_order = [name for name, _m in sheet_entries]

        per_sheet: dict[str, _XlsxSheetStructuralData] = {}
        for s_name, member in sheet_entries[:_STRUCTURAL_DIFF_MAX_XLSX_SHEETS]:
            ws_info = _lookup_member(member_map, member)
            if ws_info is None:
                continue
            ws_root = safe_parse_xml_bytes(
                safe_read_zip_member(zf, ws_info, budget=budget),
                context=member,
            )
            row_count = 0
            headers: dict[str, str] = {}
            col_a: dict[int, str] = {}
            used_cols: set[int] = set()
            anchor_first: dict[str, tuple[int, int]] = {}
            anchor_dups: set[str] = set()
            for row_elem in ws_root.iter():
                if _local_name(row_elem.tag) != "row":
                    continue
                row_has_cell = False
                raw_r_idx = (row_elem.attrib.get("r") or "").strip()
                row_idx_hint = int(raw_r_idx) if raw_r_idx.isdigit() else 0
                for c_elem in row_elem:
                    if _local_name(c_elem.tag) != "c":
                        continue
                    cell_type = (c_elem.attrib.get("t") or "").strip()
                    cell_ref = (c_elem.attrib.get("r") or "").strip()
                    parsed_ref = _parse_cell_ref(cell_ref) if cell_ref else None
                    col_idx = parsed_ref[0] if parsed_ref is not None else 0
                    row_idx = parsed_ref[1] if parsed_ref is not None else row_idx_hint

                    val_str: str | None = None
                    is_string_label = False
                    cell_non_empty = False
                    if cell_type == "s":
                        v_elem = next(
                            (ch for ch in c_elem if _local_name(ch.tag) == "v"),
                            None,
                        )
                        if v_elem is not None and v_elem.text and v_elem.text.strip().isdigit():
                            s_idx = int(v_elem.text.strip())
                            if 0 <= s_idx < len(shared_strings):
                                val_str = shared_strings[s_idx]
                                is_string_label = True
                    elif cell_type == "inlineStr":
                        is_elem = next(
                            (ch for ch in c_elem if _local_name(ch.tag) == "is"),
                            None,
                        )
                        if is_elem is not None:
                            val_str = _extract_inline_string(is_elem)
                            is_string_label = True
                    elif cell_type == "str":
                        v_elem = next(
                            (ch for ch in c_elem if _local_name(ch.tag) == "v"),
                            None,
                        )
                        if v_elem is not None and v_elem.text is not None:
                            val_str = v_elem.text
                            is_string_label = True
                    else:
                        v_elem = next(
                            (ch for ch in c_elem if _local_name(ch.tag) in ("v", "f")),
                            None,
                        )
                        if v_elem is not None and (v_elem.text or "").strip():
                            cell_non_empty = True

                    if is_string_label and val_str is not None:
                        cleaned_lbl = " ".join(val_str.split())
                        if cleaned_lbl:
                            cell_non_empty = True
                            trimmed_lbl = cleaned_lbl[:80]
                            if 1 <= row_idx <= 2:
                                ref_key = cell_ref or f"R{row_idx}C{col_idx}"
                                headers[ref_key] = trimmed_lbl
                            if col_idx == 1 and 1 <= row_idx <= _STRUCTURAL_DIFF_MAX_XLSX_ROWS:
                                col_a[row_idx] = trimmed_lbl
                            if (
                                1 <= row_idx <= _STRUCTURAL_DIFF_MAX_XLSX_ROWS
                                and 1 <= col_idx <= _STRUCTURAL_DIFF_MAX_XLSX_ANCHOR_COLS
                            ):
                                if trimmed_lbl in anchor_first:
                                    anchor_dups.add(trimmed_lbl)
                                else:
                                    anchor_first[trimmed_lbl] = (col_idx, row_idx)
                    if cell_non_empty:
                        row_has_cell = True
                        if col_idx > 0:
                            used_cols.add(col_idx)
                if row_has_cell:
                    row_count += 1
            unique_anchors = {
                lbl: pos for lbl, pos in anchor_first.items() if lbl not in anchor_dups
            }
            per_sheet[s_name] = _XlsxSheetStructuralData(
                row_count=row_count,
                headers=headers,
                col_a=col_a,
                max_col=max(used_cols) if used_cols else 0,
                used_cols=frozenset(used_cols),
                anchor_positions=unique_anchors,
            )

        chart_metrics = _extract_xlsx_chart_metrics_from_zip(zf, member_map, wb_root, budget)
        return sheet_order, per_sheet, chart_metrics


def _format_col_span(cols: Sequence[int]) -> str:
    """Format sorted 1-indexed column indices concisely (e.g. ``K..O`` or ``K, M``)."""
    ordered = sorted(set(c for c in cols if c > 0))
    if not ordered:
        return ""
    if len(ordered) == 1:
        return _col_index_to_letters(ordered[0])
    if ordered[-1] - ordered[0] + 1 == len(ordered):
        return f"{_col_index_to_letters(ordered[0])}..{_col_index_to_letters(ordered[-1])}"
    shown = [_col_index_to_letters(c) for c in ordered[:6]]
    extra = f"+{len(ordered) - 6}" if len(ordered) > 6 else ""
    return ",".join(shown) + extra


def _format_cell_bbox(coords: Sequence[tuple[int, int]]) -> str:
    """Format bounding box ``A23:B34`` for a non-empty list of ``(col, row)`` pairs."""
    min_c = min(c for c, _r in coords)
    max_c = max(c for c, _r in coords)
    min_r = min(r for _c, r in coords)
    max_r = max(r for _c, r in coords)
    start_ref = f"{_col_index_to_letters(min_c)}{min_r}"
    end_ref = f"{_col_index_to_letters(max_c)}{max_r}"
    return start_ref if start_ref == end_ref else f"{start_ref}:{end_ref}"


def _diff_xlsx_structure(pre_path: Path, post_path: Path) -> list[str]:
    pre_snap = _extract_xlsx_structural_snapshot(pre_path)
    post_snap = _extract_xlsx_structural_snapshot(post_path)
    if pre_snap is None or post_snap is None:
        return []
    pre_order, pre_sheets, pre_charts = pre_snap
    post_order, post_sheets, post_charts = post_snap
    pre_set = set(pre_order)
    post_set = set(post_order)

    deltas: list[str] = []
    deleted_sheets = [s for s in pre_order if s not in post_set]
    added_sheets = [s for s in post_order if s not in pre_set]
    if deleted_sheets:
        deltas.append(f"deleted sheets: {deleted_sheets[:6]}")
    if added_sheets:
        deltas.append(f"added sheets: {added_sheets[:6]}")

    for s_name in pre_order:
        if s_name not in post_sheets or s_name not in pre_sheets:
            continue
        pre_d = pre_sheets[s_name]
        post_d = post_sheets[s_name]
        sheet_notes: list[str] = []
        if pre_d.row_count != post_d.row_count:
            sheet_notes.append(f"rows {pre_d.row_count}->{post_d.row_count}")

        if pre_d.max_col > 0 and post_d.max_col > pre_d.max_col:
            extra_cols = sorted(c for c in post_d.used_cols if c > pre_d.max_col)
            if extra_cols:
                sheet_notes.append(
                    f"added cols outside baseline bounds: {_format_col_span(extra_cols)} "
                    f"(max_col {_col_index_to_letters(pre_d.max_col)}->"
                    f"{_col_index_to_letters(post_d.max_col)})"
                )

        # Detect coherently relocated data blocks (>=3 unique anchors moved
        # columns or shifted rows by >=5).
        moved_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
        for lbl, pre_pos in pre_d.anchor_positions.items():
            post_pos = post_d.anchor_positions.get(lbl)
            if post_pos is None:
                continue
            if post_pos[0] != pre_pos[0] or abs(post_pos[1] - pre_pos[1]) >= 5:
                moved_pairs.append((pre_pos, post_pos))
        if len(moved_pairs) >= 3:
            pre_box = _format_cell_bbox([p for p, _q in moved_pairs])
            post_box = _format_cell_bbox([q for _p, q in moved_pairs])
            sheet_notes.append(
                f"relocated block: {len(moved_pairs)} labels moved ({pre_box} -> {post_box})"
            )

        post_hdr_vals = set(post_d.headers.values())
        hdr_changes: list[str] = []
        for ref, old_lbl in pre_d.headers.items():
            if old_lbl in post_hdr_vals:
                continue
            new_lbl = post_d.headers.get(ref)
            if new_lbl and new_lbl != old_lbl:
                hdr_changes.append(f"{ref} {old_lbl!r}->{new_lbl!r}")
            else:
                hdr_changes.append(f"{ref} deleted {old_lbl!r}")
        if hdr_changes:
            extra = (
                f" (+{len(hdr_changes) - _STRUCTURAL_DIFF_MAX_LABEL_SAMPLES} more)"
                if len(hdr_changes) > _STRUCTURAL_DIFF_MAX_LABEL_SAMPLES
                else ""
            )
            sheet_notes.append(
                "row1-2 headers changed: "
                + ", ".join(hdr_changes[:_STRUCTURAL_DIFF_MAX_LABEL_SAMPLES])
                + extra
            )

        post_a_vals = set(post_d.col_a.values())
        col_a_changes: list[str] = []
        for r_idx in sorted(pre_d.col_a):
            old_lbl = pre_d.col_a[r_idx]
            if old_lbl in post_a_vals:
                continue
            new_lbl = post_d.col_a.get(r_idx)
            if new_lbl and new_lbl != old_lbl:
                col_a_changes.append(f"A{r_idx} {old_lbl!r}->{new_lbl!r}")
            else:
                col_a_changes.append(f"A{r_idx} deleted {old_lbl!r}")
        if col_a_changes:
            extra = (
                f" (+{len(col_a_changes) - _STRUCTURAL_DIFF_MAX_LABEL_SAMPLES} more)"
                if len(col_a_changes) > _STRUCTURAL_DIFF_MAX_LABEL_SAMPLES
                else ""
            )
            sheet_notes.append(
                "col-A labels changed: "
                + ", ".join(col_a_changes[:_STRUCTURAL_DIFF_MAX_LABEL_SAMPLES])
                + extra
            )

        if sheet_notes:
            deltas.append(f"sheet {s_name!r}: " + "; ".join(sheet_notes))

    # Chart structural deltas (count, <c:tx> series titles, <c:dPt>, broken <c:f>).
    if len(pre_charts) != len(post_charts):
        deltas.append(f"charts {len(pre_charts)}->{len(post_charts)}")
    for chart_name, post_c in sorted(post_charts.items(), key=lambda kv: _natural_sort_key(kv[0])):
        short_c = posixpath.basename(chart_name)
        pre_c = pre_charts.get(chart_name)
        chart_notes: list[str] = []
        if pre_c is not None:
            if pre_c.tx_count > post_c.tx_count:
                chart_notes.append(f"series titles <c:tx> {pre_c.tx_count}->{post_c.tx_count}")
            if pre_c.dpt_total > post_c.dpt_total:
                chart_notes.append(f"<c:dPt> {pre_c.dpt_total}->{post_c.dpt_total}")
            pre_oor = set(pre_c.dpt_out_of_range)
            new_oor = [d for d in post_c.dpt_out_of_range if d not in pre_oor]
            if new_oor:
                chart_notes.append(new_oor[0])
            pre_br = set(pre_c.broken_refs)
            new_br = [d for d in post_c.broken_refs if d not in pre_br]
            if new_br:
                chart_notes.append(f"broken ref {new_br[0]}")
        else:
            if post_c.dpt_out_of_range:
                chart_notes.append(post_c.dpt_out_of_range[0])
            if post_c.broken_refs:
                chart_notes.append(f"broken ref {post_c.broken_refs[0]}")
        if chart_notes:
            deltas.append(f"{short_c}: " + "; ".join(chart_notes))
    return deltas


def _extract_markup_sections(text: str, suffix: str) -> tuple[list[tuple[str, str]], int]:
    """Return ordered ``[(heading_title, body_sha16)]`` and layout-wrapper count."""
    if suffix == ".tex":
        cleaned = _strip_tex_comments_and_verbatim(text)
        matches = list(_TEX_SECTION_HEADING_RE.finditer(cleaned))
        wrapper_count = len(_TEX_LAYOUT_WRAPPER_RE.findall(cleaned))
        title_group = 2
    else:
        cleaned = _MD_FENCE_BLOCK_RE.sub("", text)
        matches = list(_MD_ATX_HEADING_RE.finditer(cleaned))
        wrapper_count = 0
        title_group = 2

    sections: list[tuple[str, str]] = []
    for idx, match in enumerate(matches):
        title = " ".join((match.group(title_group) or "").split())[:80]
        if not title:
            continue
        body_start = match.end()
        body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
        norm_body = " ".join(cleaned[body_start:body_end].split())
        body_hash = hashlib.sha256(norm_body.encode("utf-8", errors="replace")).hexdigest()[:16]
        sections.append((title, body_hash))
    return sections, wrapper_count


def _extract_markup_item_labels(text: str, suffix: str) -> list[str]:
    """Extract ordered ``Label:`` prefixes from ``.tex`` ``\\item`` or ``.md`` bullets."""
    if suffix == ".tex":
        cleaned = _strip_tex_comments_and_verbatim(text)
        pattern = _TEX_ITEM_LABEL_RE
    else:
        cleaned = _MD_FENCE_BLOCK_RE.sub("", text)
        pattern = _MD_BULLET_LABEL_RE
    labels: list[str] = []
    seen: set[str] = set()
    for m in pattern.finditer(cleaned):
        raw = " ".join((m.group(1) or "").split()).strip(" *`_")
        if len(raw) < 2 or len(raw) > 48:
            continue
        if raw.lower().startswith(("http", "https", "ftp")):
            continue
        if raw not in seen:
            seen.add(raw)
            labels.append(raw)
    return labels


def _diff_markup_structure(
    pre_path: Path,
    post_path: Path,
    suffix: str,
    *,
    max_file_bytes: int,
) -> list[str]:
    limit = min(max_file_bytes, _STRUCTURAL_DIFF_MAX_MARKUP_BYTES)
    pre_st = pre_path.stat()
    post_st = post_path.stat()
    if pre_st.st_size > limit or post_st.st_size > limit:
        return []
    pre_text = pre_path.read_text(encoding="utf-8", errors="replace")
    post_text = post_path.read_text(encoding="utf-8", errors="replace")

    pre_secs, pre_wrap = _extract_markup_sections(pre_text, suffix)
    post_secs, post_wrap = _extract_markup_sections(post_text, suffix)

    pre_titles = [t for t, _h in pre_secs]
    post_titles = [t for t, _h in post_secs]
    pre_title_set = set(pre_titles)
    post_title_set = set(post_titles)

    deltas: list[str] = []
    deleted = [t for t in pre_titles if t not in post_title_set]
    added = [t for t in post_titles if t not in pre_title_set]
    if deleted:
        deltas.append(f"deleted headings: {deleted[:6]}")
    if added:
        deltas.append(f"added headings: {added[:6]}")
    if suffix == ".tex" and post_wrap > pre_wrap:
        deltas.append(f"layout wrappers {pre_wrap}->{post_wrap}")

    pre_hashes: dict[str, list[str]] = {}
    for t, h in pre_secs:
        pre_hashes.setdefault(t, []).append(h)
    post_hashes: dict[str, list[str]] = {}
    for t, h in post_secs:
        post_hashes.setdefault(t, []).append(h)

    retained: list[str] = []
    seen_retained: set[str] = set()
    modified: list[str] = []
    for t in pre_titles:
        if t in post_title_set and t not in seen_retained:
            seen_retained.add(t)
            retained.append(t)
            if pre_hashes.get(t) != post_hashes.get(t):
                modified.append(t)
    if modified:
        extra = f" (+{len(modified) - 6} more)" if len(modified) > 6 else ""
        deltas.append(
            f"modified sections ({len(modified)}/{len(retained)}): "
            f"[{', '.join(repr(t) for t in modified[:6])}{extra}]"
        )

    pre_labels = _extract_markup_item_labels(pre_text, suffix)
    post_labels = _extract_markup_item_labels(post_text, suffix)
    if pre_labels:
        post_label_set = set(post_labels)
        pre_label_set = set(pre_labels)
        removed_labels = [lbl for lbl in pre_labels if lbl not in post_label_set]
        added_pool = [lbl for lbl in post_labels if lbl not in pre_label_set]
        renamed_pairs: list[str] = []
        truly_removed: list[str] = []
        for old_lbl in removed_labels:
            matches = difflib.get_close_matches(old_lbl, added_pool, n=1, cutoff=0.55)
            if matches:
                new_lbl = matches[0]
                del added_pool[added_pool.index(new_lbl)]
                renamed_pairs.append(f"{old_lbl!r}->{new_lbl!r}")
            else:
                truly_removed.append(old_lbl)
        if renamed_pairs:
            extra = (
                f" (+{len(renamed_pairs) - _STRUCTURAL_DIFF_MAX_LABEL_SAMPLES} more)"
                if len(renamed_pairs) > _STRUCTURAL_DIFF_MAX_LABEL_SAMPLES
                else ""
            )
            deltas.append(
                "renamed item labels: "
                + ", ".join(renamed_pairs[:_STRUCTURAL_DIFF_MAX_LABEL_SAMPLES])
                + extra
            )
        if truly_removed:
            extra = (
                f" (+{len(truly_removed) - _STRUCTURAL_DIFF_MAX_LABEL_SAMPLES} more)"
                if len(truly_removed) > _STRUCTURAL_DIFF_MAX_LABEL_SAMPLES
                else ""
            )
            deltas.append(
                "removed item labels: "
                + repr(truly_removed[:_STRUCTURAL_DIFF_MAX_LABEL_SAMPLES])
                + extra
            )
    return deltas


def _diff_pptx_structure(pre_path: Path, post_path: Path) -> list[str]:
    pre_fp = _fingerprint_pptx(pre_path)
    post_fp = _fingerprint_pptx(post_path)
    if pre_fp is None or post_fp is None:
        return []
    deltas: list[str] = []
    if pre_fp.slide_count != post_fp.slide_count:
        deltas.append(f"slides {pre_fp.slide_count}->{post_fp.slide_count}")
    slide_losses: list[str] = []
    for idx in range(min(len(pre_fp.slide_metrics), len(post_fp.slide_metrics))):
        pre_s, pre_c, pre_img, pre_t = pre_fp.slide_metrics[idx]
        post_s, post_c, post_img, post_t = post_fp.slide_metrics[idx]
        if post_s < pre_s or post_img < pre_img or post_c < pre_c or post_t < pre_t:
            parts = [
                f"shapes {pre_s}->{post_s}",
                f"images {pre_img}->{post_img}",
                f"charts {pre_c}->{post_c}",
            ]
            if post_t < pre_t:
                parts.append(f"tables {pre_t}->{post_t}")
            slide_losses.append(f"Slide {idx + 1}: " + ", ".join(parts))
    if slide_losses:
        extra = f" (+{len(slide_losses) - 8} more)" if len(slide_losses) > 8 else ""
        deltas.append("; ".join(slide_losses[:8]) + extra)
    pre_unemb = set(_collect_unembedded_archive_media(pre_path))
    post_unemb = [u for u in _collect_unembedded_archive_media(post_path) if u not in pre_unemb]
    if post_unemb:
        deltas.append(f"added unembedded media links: {len(post_unemb)}")
    return deltas


def _extract_odp_slide_metrics(
    path: Path,
) -> tuple[int, list[tuple[int, int, int, int]]] | None:
    """Pure-stdlib ODP ``content.xml`` slide count & per-slide element counts."""
    try:
        with zipfile.ZipFile(path, "r") as zf:
            member_map = _validate_zip_archive(zf)
            budget = XmlReadBudget()
            content_info = _lookup_member(member_map, "content.xml")
            if content_info is None:
                return None
            root = safe_parse_xml_bytes(
                safe_read_zip_member(zf, content_info, budget=budget),
                context="content.xml",
            )
    except (OoxmlSafetyError, zipfile.BadZipFile, ET.ParseError, KeyError, OSError):
        return None

    metrics: list[tuple[int, int, int, int]] = []
    for page in root.iter():
        if _local_name(page.tag) != "page":
            continue
        shapes = 0
        charts = 0
        images = 0
        tables = 0
        for elem in page.iter():
            if elem is page:
                continue
            local = _local_name(elem.tag)
            if local in _ODP_DRAWABLE_TAGS:
                shapes += 1
            elif local in ("object", "object-ole"):
                charts += 1
            elif local == "image":
                images += 1
            elif local == "table":
                tables += 1
        metrics.append((shapes, charts, images, tables))
    return len(metrics), metrics


def _diff_odp_structure(pre_path: Path, post_path: Path) -> list[str]:
    pre_res = _extract_odp_slide_metrics(pre_path)
    post_res = _extract_odp_slide_metrics(post_path)
    if pre_res is None or post_res is None:
        return []
    pre_count, pre_slides = pre_res
    post_count, post_slides = post_res
    deltas: list[str] = []
    if pre_count != post_count:
        deltas.append(f"slides {pre_count}->{post_count}")
    slide_losses: list[str] = []
    for idx in range(min(len(pre_slides), len(post_slides))):
        pre_s, pre_c, pre_img, pre_t = pre_slides[idx]
        post_s, post_c, post_img, post_t = post_slides[idx]
        if post_s < pre_s or post_img < pre_img or post_c < pre_c or post_t < pre_t:
            parts = [
                f"shapes {pre_s}->{post_s}",
                f"images {pre_img}->{post_img}",
                f"charts {pre_c}->{post_c}",
            ]
            if post_t < pre_t:
                parts.append(f"tables {pre_t}->{post_t}")
            slide_losses.append(f"Slide {idx + 1}: " + ", ".join(parts))
    if slide_losses:
        extra = f" (+{len(slide_losses) - 8} more)" if len(slide_losses) > 8 else ""
        deltas.append("; ".join(slide_losses[:8]) + extra)
    pre_unemb = set(_collect_unembedded_archive_media(pre_path))
    post_unemb = [u for u in _collect_unembedded_archive_media(post_path) if u not in pre_unemb]
    if post_unemb:
        deltas.append(f"added unembedded media links: {len(post_unemb)}")
    return deltas


_DOCX_ITEM_LABEL_RE = re.compile(r"^([A-Za-z0-9][^\n:]{1,47}?)\s*:")
_DOCX_URL_SCHEME_LABELS: frozenset[str] = frozenset({"http", "https", "ftp", "mailto"})


@dataclass(frozen=True)
class _DocxStructuralSnapshot:
    sections: tuple[tuple[str, str], ...]
    item_labels: tuple[str, ...]
    tables: tuple[tuple[int, tuple[str, ...]], ...]
    image_count: int
    unembedded_media: tuple[str, ...]


def _extract_docx_structural_snapshot(path: Path) -> _DocxStructuralSnapshot | None:
    """Extract a bounded, zip-bomb-safe structural snapshot from a ``.docx`` file."""
    budget = XmlReadBudget()
    try:
        with zipfile.ZipFile(path, "r") as zf:
            member_map = _validate_zip_archive(zf)
            doc_info = _lookup_member(member_map, "word/document.xml")
            if doc_info is None:
                return None
            doc_root = safe_parse_xml_bytes(
                safe_read_zip_member(zf, doc_info, budget=budget),
                context="word/document.xml",
            )

            sections: list[tuple[str, str]] = []
            current_heading: str | None = None
            current_body_parts: list[str] = []
            item_labels: list[str] = []
            seen_labels: set[str] = set()
            tables: list[tuple[int, tuple[str, ...]]] = []

            def _flush_section() -> None:
                if current_heading is None or len(sections) >= 64:
                    return
                norm_body = " ".join(" ".join(current_body_parts).split())
                body_hash = hashlib.sha256(norm_body.encode("utf-8", errors="replace")).hexdigest()[
                    :16
                ]
                sections.append((current_heading, body_hash))

            body = next((c for c in doc_root if _local_name(c.tag) == "body"), None)
            if body is not None:
                for child in body:
                    local = _local_name(child.tag)
                    if local == "p":
                        text = _extract_docx_paragraph_text(child)
                        if _docx_heading_level(child) > 0:
                            _flush_section()
                            cleaned_heading = " ".join(text.split())[:80] if text else ""
                            current_heading = cleaned_heading or None
                            current_body_parts = []
                        elif text:
                            if current_heading is not None:
                                current_body_parts.append(text)
                            if len(item_labels) < 128:
                                m = _DOCX_ITEM_LABEL_RE.match(text)
                                if m is not None:
                                    raw_label = " ".join((m.group(1) or "").split()).strip(" *`_")
                                    low_label = raw_label.lower()
                                    if (
                                        2 <= len(raw_label) <= 48
                                        and low_label not in _DOCX_URL_SCHEME_LABELS
                                        and not low_label.startswith(
                                            ("http://", "https://", "ftp://", "mailto:")
                                        )
                                        and raw_label not in seen_labels
                                    ):
                                        seen_labels.add(raw_label)
                                        item_labels.append(raw_label)
                    elif local == "tbl":
                        rows = _extract_docx_table(child)
                        if len(tables) < 16:
                            header_row = (
                                tuple(" ".join(cell.split())[:60] for cell in rows[0][:12])
                                if rows
                                else ()
                            )
                            tables.append((len(rows), header_row))
                        if current_heading is not None and rows:
                            for row in rows:
                                for cell in row:
                                    if cell:
                                        current_body_parts.append(cell)
            _flush_section()

            xml_blips = sum(1 for elem in doc_root.iter() if _local_name(elem.tag) == "blip")
            doc_rels = _parse_rels(zf, member_map, "word/document.xml", budget)
            rel_images = sum(
                1
                for rel in doc_rels
                if not rel.external
                and (
                    rel.rel_type.lower().endswith("/image")
                    or rel.resolved_target.lower().startswith("word/media/")
                )
            )
            unembedded_media = tuple(
                rel.target
                for rel in doc_rels
                if rel.external and rel.rel_type.lower().endswith("/image")
            )
    except Exception:  # noqa: BLE001 — structural diff is strictly fail-open
        return None

    return _DocxStructuralSnapshot(
        sections=tuple(sections),
        item_labels=tuple(item_labels),
        tables=tuple(tables),
        image_count=max(xml_blips, rel_images),
        unembedded_media=unembedded_media,
    )


def _diff_docx_structure(pre_path: Path, post_path: Path) -> list[str]:
    """Compare pre- vs post-mutation ``.docx`` headings, sections, labels, tables, and media."""
    pre = _extract_docx_structural_snapshot(pre_path)
    post = _extract_docx_structural_snapshot(post_path)
    if pre is None or post is None:
        return []

    deltas: list[str] = []

    pre_titles = [t for t, _h in pre.sections]
    post_titles = [t for t, _h in post.sections]
    pre_title_set = set(pre_titles)
    post_title_set = set(post_titles)

    deleted_headings = [t for t in pre_titles if t not in post_title_set]
    added_headings = [t for t in post_titles if t not in pre_title_set]
    if deleted_headings:
        deltas.append(f"deleted headings: {deleted_headings[:6]}")
    if added_headings:
        deltas.append(f"added headings: {added_headings[:6]}")

    pre_hashes: dict[str, list[str]] = {}
    for title, sec_hash in pre.sections:
        pre_hashes.setdefault(title, []).append(sec_hash)
    post_hashes: dict[str, list[str]] = {}
    for title, sec_hash in post.sections:
        post_hashes.setdefault(title, []).append(sec_hash)

    retained: list[str] = []
    seen_retained: set[str] = set()
    modified: list[str] = []
    for title in pre_titles:
        if title in post_title_set and title not in seen_retained:
            seen_retained.add(title)
            retained.append(title)
            if pre_hashes.get(title) != post_hashes.get(title):
                modified.append(title)
    if modified:
        extra = f" (+{len(modified) - 6} more)" if len(modified) > 6 else ""
        deltas.append(
            f"modified sections ({len(modified)}/{len(retained)}): "
            f"[{', '.join(repr(t) for t in modified[:6])}{extra}]"
        )

    if pre.item_labels:
        post_label_set = set(post.item_labels)
        pre_label_set = set(pre.item_labels)
        removed_labels = [lbl for lbl in pre.item_labels if lbl not in post_label_set]
        added_pool = [lbl for lbl in post.item_labels if lbl not in pre_label_set]
        renamed_pairs: list[str] = []
        truly_removed: list[str] = []
        for old_lbl in removed_labels:
            matches = difflib.get_close_matches(old_lbl, added_pool, n=1, cutoff=0.55)
            if matches:
                new_lbl = matches[0]
                del added_pool[added_pool.index(new_lbl)]
                renamed_pairs.append(f"{old_lbl!r}->{new_lbl!r}")
            else:
                truly_removed.append(old_lbl)
        if renamed_pairs:
            extra = (
                f" (+{len(renamed_pairs) - _STRUCTURAL_DIFF_MAX_LABEL_SAMPLES} more)"
                if len(renamed_pairs) > _STRUCTURAL_DIFF_MAX_LABEL_SAMPLES
                else ""
            )
            deltas.append(
                "renamed item labels: "
                + ", ".join(renamed_pairs[:_STRUCTURAL_DIFF_MAX_LABEL_SAMPLES])
                + extra
            )
        if truly_removed:
            extra = (
                f" (+{len(truly_removed) - _STRUCTURAL_DIFF_MAX_LABEL_SAMPLES} more)"
                if len(truly_removed) > _STRUCTURAL_DIFF_MAX_LABEL_SAMPLES
                else ""
            )
            deltas.append(
                "removed item labels: "
                + str(truly_removed[:_STRUCTURAL_DIFF_MAX_LABEL_SAMPLES])
                + extra
            )

    if len(pre.tables) != len(post.tables):
        deltas.append(f"tables {len(pre.tables)}->{len(post.tables)}")
    table_header_changes: list[str] = []
    for idx in range(min(len(pre.tables), len(post.tables))):
        _pre_rows, pre_hdr = pre.tables[idx]
        _post_rows, post_hdr = post.tables[idx]
        if pre_hdr != post_hdr:
            table_header_changes.append(
                f"table {idx + 1} headers changed: {list(pre_hdr[:6])}->{list(post_hdr[:6])}"
            )
    if table_header_changes:
        extra = f" (+{len(table_header_changes) - 4} more)" if len(table_header_changes) > 4 else ""
        deltas.append("; ".join(table_header_changes[:4]) + extra)

    if post.image_count < pre.image_count:
        deltas.append(f"embedded images {pre.image_count}->{post.image_count}")
    pre_unemb = set(pre.unembedded_media)
    added_unemb = [u for u in post.unembedded_media if u not in pre_unemb]
    if added_unemb:
        deltas.append(f"added unembedded media links: {len(added_unemb)}")

    return deltas


_SIBLING_REVISION_SUFFIX_RE = re.compile(
    r"(?:[_\-\s.]+(?:v\d+|rev\d*|r\d+|copy|new|old|orig|original|backup|bak|"
    r"draft|final|updated|edited|revised|fixed|clean|mod|modified|out|output))+$",
    re.IGNORECASE,
)


def _sibling_stems_related(orig_stem: str, backup_stem: str) -> bool:
    """Return True when two file stems share a meaningful lineage (min length 3).

    Accepts prefix relationships (``deck`` <-> ``deck_updated``,
    ``report`` <-> ``report_v2``) and identical/prefix base stems after stripping
    common revision suffixes (``report_v1`` <-> ``report_v2``), while rejecting
    short 1–2 char prefixes and unrelated filenames like ``README`` vs ``REPORT``.
    """
    o = orig_stem.lower().strip("_- ")
    b = backup_stem.lower().strip("_- ")
    if min(len(o), len(b)) < 3:
        return False
    if o.startswith(b) or b.startswith(o):
        return True
    o_base = _SIBLING_REVISION_SUFFIX_RE.sub("", o).strip("_- ")
    b_base = _SIBLING_REVISION_SUFFIX_RE.sub("", b).strip("_- ")
    if min(len(o_base), len(b_base)) >= 3 and (
        o_base == b_base or o_base.startswith(b_base) or b_base.startswith(o_base)
    ):
        return True
    return False


def _resolve_sibling_backup(
    orig_path: Path,
    pre_mutation_backups: Mapping[str, str | Path],
    modified_reals: set[str],
    base_cwd: Path | None,
) -> tuple[Path, str] | None:
    """Resolve an unambiguous same-directory sibling baseline backup, or fail closed."""
    suffix = orig_path.suffix.lower()
    if suffix not in _STRUCTURAL_DIFF_SUPPORTED_EXTS:
        return None
    try:
        orig_parent = os.path.realpath(str(orig_path.parent))
    except OSError:
        return None

    candidates: list[tuple[Path, str, str, bool]] = []
    for raw_orig, raw_backup in pre_mutation_backups.items():
        if not raw_orig or not raw_backup:
            continue
        b_orig = Path(raw_orig).expanduser()
        if not b_orig.is_absolute() and base_cwd is not None:
            b_orig = base_cwd / b_orig
        if b_orig.suffix.lower() != suffix:
            continue
        try:
            b_orig_real = os.path.realpath(str(b_orig))
            b_parent = os.path.realpath(str(b_orig.parent))
        except OSError:
            continue
        if b_parent != orig_parent:
            continue
        if b_orig_real in modified_reals:
            continue
        b_path = Path(raw_backup).expanduser()
        if not b_path.is_absolute() and base_cwd is not None:
            b_path = base_cwd / b_path
        try:
            b_orig_exists = b_orig.exists()
        except OSError:
            b_orig_exists = True
        candidates.append((b_path, b_orig.name, b_orig.stem.lower().strip("_- "), b_orig_exists))

    if not candidates:
        return None
    # Only allow an unconditional single-candidate fallback for non-markup Office
    # files whose original baseline was moved/deleted (renamed in place). For
    # .md/.tex or whenever the baseline still exists untouched on disk, require
    # meaningful stem relatedness so brand-new REPORT.md never diffs README.md.
    is_markup = suffix in (".md", ".tex")
    if not is_markup and len(candidates) == 1 and not candidates[0][3]:
        b_path, b_name, _stem, _exists = candidates[0]
        return b_path, b_name

    orig_stem = orig_path.stem.lower().strip("_- ")
    related_matches = [
        (b_path, b_name)
        for b_path, b_name, b_stem, _exists in candidates
        if _sibling_stems_related(orig_stem, b_stem)
    ]
    if len(related_matches) == 1:
        return related_matches[0]
    return None


def build_structural_preservation_diff(
    pre_mutation_backups: Mapping[str, str | Path] | None,
    modified_paths: Sequence[str | Path] = (),
    *,
    cwd: Path | str | None = None,
    secrets: Sequence[str] = (),
    max_chars: int = MAX_STRUCTURAL_DIFF_CHARS,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> str:
    """Build a bounded ($0, <=2.5 KiB) factual structural diff against pre-mutation backups.

    Compares backed-up originals vs mutated deliverables for ``.xlsx``/``.xlsm``
    (sheets, row counts, added columns, relocated blocks, Row-1/2 headers, Col-A
    labels, chart ``<c:tx>``/``<c:dPt>``/``<c:f>`` deltas), ``.tex``/``.md``
    (headings, LaTeX layout wrappers, retained-section drift, renamed/removed
    ``\\item``/bullet labels), and ``.pptx``/``.odp`` (slide count, per-slide
    shape/image/chart/table losses, added unembedded media, plus unambiguous
    sibling-created baseline resolution). Strictly factual and fail-open.
    """
    if not pre_mutation_backups or max_chars <= 0:
        return ""

    base_cwd = Path(cwd).expanduser().resolve() if cwd else None

    def _resolve_real(raw_path: str | Path) -> str:
        p = Path(raw_path).expanduser()
        if not p.is_absolute() and base_cwd is not None:
            p = base_cwd / p
        try:
            return os.path.realpath(str(p))
        except OSError:
            return str(p)

    filter_reals: set[str] | None = None
    resolved_modified: list[tuple[Path, str]] = []
    if modified_paths:
        filter_reals = set()
        for raw_m in modified_paths:
            if not str(raw_m).strip():
                continue
            p_m = Path(raw_m).expanduser()
            if not p_m.is_absolute() and base_cwd is not None:
                p_m = base_cwd / p_m
            r_m = _resolve_real(p_m)
            filter_reals.add(r_m)
            resolved_modified.append((p_m, r_m))

    pairs: list[tuple[Path, Path, str | None]] = []
    seen_reals: set[str] = set()
    for raw_orig, raw_backup in pre_mutation_backups.items():
        if not raw_orig or not raw_backup:
            continue
        orig_path = Path(raw_orig).expanduser()
        if not orig_path.is_absolute() and base_cwd is not None:
            orig_path = base_cwd / orig_path
        backup_path = Path(raw_backup).expanduser()
        if not backup_path.is_absolute() and base_cwd is not None:
            backup_path = base_cwd / backup_path
        orig_real = _resolve_real(orig_path)
        if orig_real in seen_reals:
            continue
        if filter_reals is not None and orig_real not in filter_reals:
            continue
        suffix = orig_path.suffix.lower()
        if suffix not in _STRUCTURAL_DIFF_SUPPORTED_EXTS:
            continue
        seen_reals.add(orig_real)
        pairs.append((orig_path, backup_path, None))
        if len(pairs) >= _STRUCTURAL_DIFF_MAX_FILES:
            break

    # Sibling-created-then-replaced baseline resolution for modified files with
    # no exact key in ``pre_mutation_backups``.
    if resolved_modified and len(pairs) < _STRUCTURAL_DIFF_MAX_FILES:
        mod_real_set = filter_reals or set()
        for orig_path, orig_real in resolved_modified:
            if len(pairs) >= _STRUCTURAL_DIFF_MAX_FILES:
                break
            if orig_real in seen_reals:
                continue
            if orig_path.suffix.lower() not in _STRUCTURAL_DIFF_SUPPORTED_EXTS:
                continue
            sib = _resolve_sibling_backup(orig_path, pre_mutation_backups, mod_real_set, base_cwd)
            if sib is None:
                continue
            sib_backup_path, sib_orig_name = sib
            seen_reals.add(orig_real)
            pairs.append((orig_path, sib_backup_path, sib_orig_name))

    lines: list[str] = []
    for orig_path, backup_path, sib_orig_name in pairs:
        try:
            if (
                is_link(orig_path)
                or is_link(backup_path)
                or not orig_path.is_file()
                or not backup_path.is_file()
            ):
                continue
            orig_st = orig_path.stat()
            bak_st = backup_path.stat()
            if (
                orig_st.st_size <= 0
                or orig_st.st_size > max_file_bytes
                or bak_st.st_size <= 0
                or bak_st.st_size > max_file_bytes
            ):
                continue
            suffix = orig_path.suffix.lower()
            if suffix in (".xlsx", ".xlsm"):
                deltas = _diff_xlsx_structure(backup_path, orig_path)
            elif suffix in (".tex", ".md"):
                deltas = _diff_markup_structure(
                    backup_path, orig_path, suffix, max_file_bytes=max_file_bytes
                )
            elif suffix == ".pptx":
                deltas = _diff_pptx_structure(backup_path, orig_path)
            elif suffix == ".odp":
                deltas = _diff_odp_structure(backup_path, orig_path)
            elif suffix == ".docx":
                deltas = _diff_docx_structure(backup_path, orig_path)
            else:
                deltas = []
        except Exception:  # noqa: BLE001 — structural diff is strictly fail-open
            continue
        if not deltas:
            continue
        display_name = orig_path.name
        if base_cwd is not None:
            try:
                display_name = str(orig_path.resolve().relative_to(base_cwd))
            except ValueError:
                display_name = orig_path.name
        provenance = f" (vs sibling baseline {sib_orig_name})" if sib_orig_name else ""
        lines.append(f"- {display_name}{provenance}: " + "; ".join(deltas))

    if not lines:
        return ""
    combined = redaction_shapes.scrub_secrets("\n".join(lines), secrets)
    if len(combined) > max_chars:
        marker = "\n...[truncated]"
        if max_chars <= len(marker):
            combined = combined[:max_chars]
        else:
            combined = combined[: max_chars - len(marker)].rstrip() + marker
    return combined
