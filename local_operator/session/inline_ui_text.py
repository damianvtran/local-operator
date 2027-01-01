"""Lower data-only inline UI into the terminal's existing Markdown vocabulary."""

from __future__ import annotations

import json
import math
import re
import unicodedata
import urllib.parse
from collections.abc import Callable, Iterable, Iterator, Sequence
from decimal import Decimal, DecimalException
from functools import lru_cache
from typing import Any, Literal, NotRequired, TypeAlias, TypedDict, TypeGuard

from markdown_it import MarkdownIt
from rich.cells import cell_len

# Match the paired renderer's display budget; never silently slice a dataset.
_MAX_SOURCE = 16 * 1024
_MAX_ROWS = 32
_MAX_COLUMNS = 8
_MAX_TEXT = 256
_MAX_SHORT_TEXT = 64
_MAX_SERIES = 4
_MAX_HIGHLIGHT = 8
_MAX_HIGHLIGHT_SERIES = 4
_MAX_ACTION_ITEMS = 8
_MAX_PREFERENCE_FIELDS = 6
_MIN_PREFERENCE_OPTIONS = 2
_MAX_PREFERENCE_OPTIONS = 10
_MAX_SAFE_INTEGER = (1 << 53) - 1
# 60 terminal cells less the transcript gutter, row inset and scrollbar.
# Fit with natural column widths or use wrapping field/value rows instead of
# handing Rich a table that will ellipsize the very digits users asked for.
_NARROW_TABLE_CELLS = 50
_TAG = "lop-ui"
# Mirrors Rich's Markdown parser (``MarkdownIt().enable("strikethrough").enable("table")``)
# so visible-width measurement sees the same inline spans the TUI paints.
_MARKDOWN = MarkdownIt().enable("strikethrough").enable("table")
_LINE_END = re.compile(r"\r\n|\r|\n")
_MAYBE_OPENER = re.compile(r" {0,3}(?:`{3,}|~{3,})[ \t]*([a-z-]*)[ \t]*")
_SHORT_OPENER = re.compile(r"( {0,3})(`{1,2}|~{1,2})")
_CATEGORY_TYPES = ("bar", "line", "pie", "histogram")
_GRID_TYPES = ("table", "spreadsheet", "heatmap")
_PREFERENCE_KINDS = ("text", "single", "multi")
# Strict canonical hotkey chord token shape (e.g. "alt+space", "ctrl+shift+k", "f12").
# Desktop UI runs full native/OS reservation checks via `validateShortcut` before saving.
_SHORTCUT_CHORD_RE = re.compile(r"^[A-Za-z0-9]+(?:\+[A-Za-z0-9]+)*$")
# Reject JS Object.prototype and legacy accessor property names as preference
# field IDs so the desktop renderer (which stores answers on plain objects)
# cannot suffer prototype collisions or shadow inherited properties.
_RESERVED_PREFERENCE_IDS = frozenset(
    {
        "__proto__",
        "constructor",
        "prototype",
        "toString",
        "toLocaleString",
        "valueOf",
        "hasOwnProperty",
        "isPrototypeOf",
        "propertyIsEnumerable",
        "__defineGetter__",
        "__defineSetter__",
        "__lookupGetter__",
        "__lookupSetter__",
    }
)
# Closed allowlist of desktop navigation targets synchronized with
# local-operator-ui (inline-ui-parts.ts). Unknown targets are rejected so a
# card can never invent arbitrary URLs or routes.
_ACTION_TARGET_LABELS: dict[str, str] = {
    "agents": "Agents",
    "agent-hub": "Agent Hub",
    "schedules": "Schedules",
    "projects": "Projects",
    "browser": "Browser",
    "library": "Library",
    "notifications": "Notifications",
    "team-bridge": "Team Bridge",
    "settings:general": "Settings → General",
    "settings:models": "Settings → Models",
    "settings:integrations": "Settings → Integrations",
    "settings:imports": "Settings → Imports",
    "settings:instructions": "Settings → Instructions",
    "settings:notifications": "Settings → Notifications",
    "settings:appearance": "Settings → Appearance",
    "settings:voice": "Settings → Voice",
    "settings:shortcuts": "Settings → Shortcuts",
    "settings:account": "Settings → Account",
    "settings:privacy": "Settings → Privacy",
}
_ACTION_TARGETS = frozenset(_ACTION_TARGET_LABELS)
_PROVIDER_LOGIN_ID = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_MAX_PROVIDER_LOGIN_ID = 64
_MAX_GRID_IMAGES = 16
_MAX_GRID_SRC = 1024
_MAX_GRID_LABEL = 128
_GRID_MIN_COLUMNS = 1
_GRID_MAX_COLUMNS = 4
_DEFAULT_GRID_COLUMNS = 2
# Producer-only raster allowlist: every suffix here decodes in Pillow for the TUI
# and renders natively in Chrome/Android <img> AND is served by media.py's
# INLINE_IMAGE_TYPES (never HEIC/SVG/TIFF/AVIF which fail on at least one viewer).
# Web/phone TS decoders intentionally omit this extension check on the forged
# wire because only the Python producer emits placements; its span/F guards stay.
ALLOWED_GRID_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})
_GRID_SUFFIXES = tuple(sorted(ALLOWED_GRID_EXTENSIONS))
InlineGridSegment: TypeAlias = tuple[Literal["prose"], str] | tuple[Literal["grid"], dict[str, Any]]
_MD_CONTROL_OR_BIDI_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069\ufeff]+")
# Generated assistant-message content, not static Desktop chrome: every viewer
# needs the same trustworthy noninteractive fallback, byte-for-byte.
_PROVIDER_LOGIN_GUIDANCE = {
    "model_provider": "Open Settings → Models to log in.",  # i18n: ignore generated content
    "mcp_plugin": "Open Settings → Integrations to log in.",  # i18n: ignore generated content
}


def _utf16_length(text: str) -> int:
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def _text(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and _utf16_length(value) <= _MAX_TEXT


def _label(value: object) -> TypeGuard[str]:
    return _text(value) and bool(value.strip())


def _short_label(value: object) -> TypeGuard[str]:
    return (
        isinstance(value, str) and _utf16_length(value) <= _MAX_SHORT_TEXT and bool(value.strip())
    )


def _shortcut_chord(value: object) -> TypeGuard[str]:
    return (
        isinstance(value, str)
        and _utf16_length(value) <= _MAX_SHORT_TEXT
        and bool(_SHORTCUT_CHORD_RE.fullmatch(value.strip()))
    )


def _number(value: object) -> TypeGuard[int | float]:
    # Unsafe integral coordinates would plot a different value in JS. Also
    # exclude Decimal: the JSON decoder keeps one only when binary64 changed
    # the value's canonical decimal round trip (including under/overflow).
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return abs(value) <= _MAX_SAFE_INTEGER
    return isinstance(value, float) and math.isfinite(value) and abs(value) <= _MAX_SAFE_INTEGER


def _decimal_json(token: str) -> float | Decimal:
    exact = Decimal(token)
    nearest = float(exact)
    return nearest if _number(nearest) and Decimal(str(nearest)) == exact else exact


def _exact_cell(value: int | Decimal) -> str:
    if isinstance(value, Decimal) and 0 <= value.adjusted() < _MAX_TEXT - 1:
        # Spell ordinary large integer counts without an exponent, but never
        # allocate a string sized by an untrusted scientific exponent.
        if value == value.to_integral_value():
            return str(int(value))
    return str(value)


def _safe(value: object, *, table_cell: bool = False, line_start: bool = False) -> str:
    """Terminal Markdown for one authored widget string.

    Inline spans — code, strong, em, del and (validated) links — pass through
    so Rich paints a widget label exactly as it paints transcript prose. What
    is rewritten is only what could escape its span or break the structure
    around it: ``<`` (HTML tag or autolink), ``\\`` (which could escape one of
    our own delimiters), a table cell's ``|`` (the column separator) and the
    first character of a standalone paragraph (which could open a block).
    Entities keep the visible character while handing CommonMark plain text.
    """
    if value is None:
        return ""
    markdown = _inline_markdown(_normalized_text(value), table_cell=table_cell)
    return _escape_line_start(markdown) if line_start else markdown


# ASCII punctuation CommonMark lets a backslash escape: ``\\*`` renders ``*``.
_ASCII_PUNCTUATION = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
_THEMATIC_BREAK_RE = re.compile(r"^([-*_])(?:[ \t]*\1){2,}$")
_BULLET_START_RE = re.compile(r"^[-+*](?:[ \t]|$)")
_HEADING_START_RE = re.compile(r"^#{1,6}(?:[ \t]|$)")
_ORDERED_MARKER_RE = re.compile(r"^(\d{1,9})([.)])(?=[ \t]|$)")
_LINK_DEFINITION_RE = re.compile(r"^\[[^\]\n]+\]:")
# Characters that can open or close an inline span (or an entity) in a cell.
_INLINE_MARKUP_RE = re.compile(r"[\\`*_~\[\]<>&|]")


def _normalized_text(value: object) -> str:
    """Control-free, single-line text for one terminal Markdown span.

    Every whitespace character (line breaks included) becomes one space, so a
    cell can never start a new block; terminal/format controls (C0, C1, bidi
    overrides, BOM) are dropped before anything can quote them.
    """
    pieces = []
    for char in str(value):
        if char.isspace():
            pieces.append(" ")
        elif not unicodedata.category(char).startswith("C"):
            pieces.append(char)
    return "".join(pieces).strip()


def _escaped_char(char: str) -> str:
    return f"&#{ord(char)};"


def _inline_markdown(text: str, *, table_cell: bool) -> str:
    """Neutralize structural characters while keeping CommonMark inline spans.

    Code spans are copied verbatim (nothing inside them is Markdown), except
    for a table cell's ``|`` which is escaped as ``\\|``: the GFM table rule
    splits and unescapes cells BEFORE inline parsing, so the span still paints
    a bare ``|``. Outside code spans ``<`` and ``\\`` become entities so no
    HTML tag, autolink or backslash escape can form, and a backslash-escaped
    punctuation character is emitted as the literal character it renders.
    """
    out: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char == "`":
            run_end = index
            while run_end < length and text[run_end] == "`":
                run_end += 1
            run = run_end - index
            cursor = run_end
            close_end = -1
            while cursor < length:
                if text[cursor] != "`":
                    cursor += 1
                    continue
                closer_end = cursor
                while closer_end < length and text[closer_end] == "`":
                    closer_end += 1
                if closer_end - cursor == run:
                    close_end = closer_end
                    break
                cursor = closer_end
            end = close_end if close_end != -1 else run_end
            span = text[index:end]
            out.append(span.replace("|", "\\|") if table_cell else span)
            index = end
            continue
        if char == "!" and index + 1 < length and text[index + 1] == "[":
            # Widget text is inline-only: an image token would paint outside
            # its table cell and empty the cell, so `![` stays literal text.
            out.append("!" + _escaped_char("["))
            index += 2
            continue
        if char == "\\" and index + 1 < length and text[index + 1] in _ASCII_PUNCTUATION:
            out.append(_escaped_char(text[index + 1]))
            index += 2
            continue
        if char == "|" and table_cell:
            out.append("\\|")
        elif char in "<\\":
            out.append(_escaped_char(char))
        else:
            out.append(char)
        index += 1
    return "".join(out)


def _escape_line_start(markdown: str) -> str:
    """Stop text that starts a paragraph line from opening a block.

    Block syntax is the only Markdown a single-line value can still reach,
    and only at its first character: a heading, quote or list marker, a
    thematic break, a fence or a link reference definition. A backslash
    escape renders the character and closes the construct. Shapes that only
    ``look`` like an opener (``#tag``, ``1.5``, a real link) stay untouched.
    """
    if not markdown:
        return markdown
    first = markdown[0]
    if first == ">" or _HEADING_START_RE.match(markdown) or _BULLET_START_RE.match(markdown):
        return "\\" + markdown
    if _THEMATIC_BREAK_RE.match(markdown):
        return "\\" + markdown
    if first in "`~":
        run = 1
        while run < len(markdown) and markdown[run] == first:
            run += 1
        return "\\" + markdown if run >= 3 else markdown
    if _LINK_DEFINITION_RE.match(markdown):
        return "\\" + markdown
    ordered = _ORDERED_MARKER_RE.match(markdown)
    if ordered is not None:
        end = ordered.end(1)
        return markdown[:end] + "\\" + markdown[end:]
    return markdown


def _literal_text(text: str) -> str:
    """Every non-alphanumeric character as an entity: text Markdown cannot read."""
    return "".join(char if char.isalnum() or char == " " else _escaped_char(char) for char in text)


def _painted_runs(tokens: Iterable[Any], depth: int = 0) -> Iterator[tuple[str, int]]:
    """Painted text of an inline token stream with its strong-nesting depth."""
    for token in tokens:
        if token.type == "strong_open":
            depth += 1
        elif token.type == "strong_close":
            depth -= 1
        elif token.type in ("text", "code_inline"):
            if token.content:
                yield token.content, depth
        elif token.type == "image":
            # Rich renders an image as its emoji plus the alt text.
            yield f"\U0001f306 {token.content or ''}", depth
        elif token.children:
            yield from _painted_runs(token.children, depth)


def _visible_text(markdown: str) -> str:
    """The text one inline-Markdown cell paints (markers and entities gone)."""
    return "".join(text for text, _ in _painted_runs(_MARKDOWN.parseInline(markdown)))


def _strong(value: object, *, table_cell: bool = False, suffix: str = "") -> str:
    """``value`` (plus a structural ``suffix`` such as ``:``) in ``**...**``.

    The wrapper is structural, so the label's own unbalanced markers must not
    leak a ``**`` outside it or let the bold escape it: when the wrapped
    Markdown does not paint exactly the label with every run bold, the label
    is emitted as fully literal text (still bold). Balanced inline Markdown
    keeps its spans. ``_`` and backtick spans cannot interact with a ``**``
    delimiter, so only labels carrying ``*`` need the parse check.
    """
    if value is None:
        return ""
    text = _normalized_text(value)
    inner = _inline_markdown(text, table_cell=table_cell) + suffix
    wrapped = f"**{inner}**"
    if "*" not in inner or _strong_encloses(wrapped, inner):
        return wrapped
    return f"**{_literal_text(text)}{suffix}**"


def _strong_encloses(wrapped: str, inner: str) -> bool:
    runs = list(_painted_runs(_MARKDOWN.parseInline(wrapped)))
    if not runs or any(depth <= 0 for _, depth in runs):
        return False
    return "".join(text for text, _ in runs) == _visible_text(inner)


def _highlight_label(value: object) -> TypeGuard[str]:
    # Desktop trims each highlight entry and caps the trimmed text at 64 UTF-16
    # units; a padded entry (" Kimi ") names the same row as the trimmed label,
    # so accept it and normalise it to the trimmed text in the payload.
    if not isinstance(value, str):
        return False
    trimmed = value.strip()
    return 0 < _utf16_length(trimmed) <= _MAX_SHORT_TEXT


def _highlight_labels(value: object, limit: int) -> bool:
    return isinstance(value, list) and 0 < len(value) <= limit and all(map(_highlight_label, value))


def _scatter_highlight(
    value: object, data: list[Any], labels: list[str] | None
) -> list[list[Any]] | None:
    """Resolve scatter highlight names (from ``labels``) and ``[x, y]`` pairs to pairs.

    Viewers that predate point names match only pairs, so resolving names here
    highlights the right points everywhere; an unmatched name is skipped rather
    than dropping the chart.
    """
    if not isinstance(value, list) or not 0 < len(value) <= _MAX_HIGHLIGHT:
        return None
    pairs: list[list[Any]] = []
    for entry in value:
        if isinstance(entry, list) and len(entry) == 2 and all(map(_number, entry)):
            pair: list[Any] = [entry[0], entry[1]]
        elif isinstance(entry, str) and _highlight_label(entry) and labels is not None:
            name = entry.strip()
            found = next(
                (
                    [point[0], point[1]]
                    for label, point in zip(labels, data, strict=True)
                    if label.strip() == name
                ),
                None,
            )
            if found is None:
                continue
            pair = found
        else:
            return None
        if pair not in pairs:
            pairs.append(pair)
    return pairs[:_MAX_HIGHLIGHT]


def _table(
    title: str,
    columns: Sequence[object],
    rows: Sequence[Sequence[object]],
    *,
    bold_labels: frozenset[str] = frozenset(),
    bold_headers: frozenset[str] = frozenset(),
) -> str:
    def row_md(
        values: Sequence[object],
        *,
        labels: frozenset[str] = frozenset(),
        headers: frozenset[str] = frozenset(),
    ) -> list[str]:
        cells = []
        for index, cell in enumerate(values):
            # Desktop coerces the first column to text, so a numeric key
            # ("1", 1) emphasises the same row in every viewer.
            if (
                index == 0
                and cell is not None
                and str(cell) in labels
                or index > 0
                and isinstance(cell, str)
                and cell in headers
            ):
                safe = _strong(cell, table_cell=True)
            else:
                safe = _safe(cell, table_cell=True)
            cells.append(safe)
        return cells

    heading = _strong(title)
    header_cells = row_md(columns, headers=bold_headers)
    body_cells = [row_md(values, labels=bold_labels) for values in rows]
    # Measure the text each cell paints, not the Markdown markers around it,
    # so a code or bold label keeps its natural column width.
    widths = [
        max(3, *(_visible_width(cells[column]) for cells in (header_cells, *body_cells)))
        for column in range(len(columns))
    ]
    if sum(widths) + 3 * len(columns) + 1 > _NARROW_TABLE_CELLS and rows:
        # Paragraphs and lists wrap at the available width; cells in the
        # Markdown table truncate. Keep each value beside its actual column
        # label, and give each logical row its own visual group.
        out = [heading]
        for values in rows:
            first, *other = zip(columns, values, strict=True)
            out.extend(["", f"{_strong(first[0], suffix=':')} {_safe(first[1])}", ""])
            out.extend(f"- {_strong(label, suffix=':')} {_safe(cell)}" for label, cell in other)
        return "\n".join(out)
    rule = "| " + " | ".join(["---"] * len(columns)) + " |"
    return "\n".join(
        [
            heading,
            "",
            "| " + " | ".join(header_cells) + " |",
            rule,
            *("| " + " | ".join(cells) + " |" for cells in body_cells),
        ]
    )


def _visible_width(markdown: str) -> int:
    # Only these characters can change what an inline cell paints; plain text
    # (the common case) is already its own painted width.
    if _INLINE_MARKUP_RE.search(markdown) is None:
        return cell_len(markdown)
    return _painted_width(markdown)


@lru_cache(maxsize=2048)
def _painted_width(markdown: str) -> int:
    # Streaming re-lowers the same settled rows on every flush; identical cell
    # Markdown always paints the same width.
    return cell_len(_visible_text(markdown))


def _series(
    value: dict[str, Any],
) -> tuple[list[str], list[list[object]], list[str]] | None:
    mode, labels, series = (value.get(key) for key in ("mode", "labels", "series"))
    if (
        mode not in ("grouped", "stacked", "percent", "dual", "line")
        or not isinstance(labels, list)
        or not 0 < len(labels) <= _MAX_ROWS
        or not all(map(_label, labels))
        or not isinstance(series, list)
        or not 0 < len(series) <= _MAX_SERIES
        or ("rightUnit" in value and not _text(value["rightUnit"]))
    ):
        return None
    for item in series:
        if (
            not isinstance(item, dict)
            or not _label(item.get("label"))
            or not isinstance(item.get("values"), list)
            or len(item["values"]) != len(labels)
            or not all(map(_number, item["values"]))
            or ("axis" in item and item["axis"] not in ("left", "right"))
        ):
            return None
    headers = [item["label"] for item in series]
    if mode == "dual":
        if (
            not _label(value.get("unit"))
            or not _label(value.get("rightUnit"))
            or {item.get("axis") for item in series} != {"left", "right"}
        ):
            return None
        headers = [
            f"{item['label']} ({value['rightUnit' if item['axis'] == 'right' else 'unit']})"
            for item in series
        ]
    numeric_rows = list(zip(*(item["values"] for item in series), strict=True))
    rows: Sequence[Sequence[object]] = numeric_rows
    if mode == "percent":
        if any(min(row) < 0 or max(row) <= 0 for row in numeric_rows):
            return None
        # Scale first so finite inputs cannot overflow while being summed.
        scaled = [[cell / max(row) for cell in row] for row in numeric_rows]
        rows = [
            [f"{raw} ({part / total:.1%})" for raw, part in zip(raw_row, row, strict=True)]
            for raw_row, row in zip(numeric_rows, scaled, strict=True)
            for total in [sum(row)]
        ]
    if mode != "dual" and value.get("unit"):
        headers = [f"{header} ({value['unit']})" for header in headers]
    return (
        ["x", *headers],
        [[label, *row] for label, row in zip(labels, rows, strict=True)],
        [item["label"] for item in series],
    )


def _invalid_constant(token: str) -> None:
    raise ValueError(f"Non-JSON constant: {token}")


class _Widget(TypedDict):
    payload: dict[str, Any]
    terminal: str
    literal_grid: NotRequired[str]  # Old marked journal basis only; never a wire field.


def _decode(
    source: str, *, old_fence: str | None = None, caption_titles: bool = True
) -> _Widget | None:
    if len(source) > _MAX_SOURCE or _utf16_length(source) > _MAX_SOURCE:
        return None
    try:
        value = json.loads(source, parse_constant=_invalid_constant, parse_float=_decimal_json)
    except (ValueError, RecursionError, DecimalException, OverflowError):
        return None
    # Older authoring guidance called the images “items”. Normalize that
    # spelling only in model-authored fences, never in a wire placement. Both
    # projection and raster pinning must see the same canonical payload.
    if (
        isinstance(value, dict)
        and value.get("type") == "image_grid"
        and ("items" in value or ("title" not in value and caption_titles))
    ):
        # A captioned grid can omit its title with either spelling. Old writers
        # salvaged untitled `images` as prose, not a literal `items` fence; let
        # the old-basis pass reconstruct that prose for later sibling offsets.
        key = "items" if "items" in value else "images"
        if set(value) - {"type", "title", "columns", key}:
            return None  # In particular, never choose between two image arrays.
        images = value.pop(key, None)
        if not isinstance(images, list) or not 1 <= len(images) <= _MAX_GRID_IMAGES:
            return None
        value["images"] = images
        if "title" not in value:
            # Reuse complete captions, never paths or invented copy. An explicit
            # blank or invalid title still fails the normal schema below.
            labels = [
                label
                for item in images
                if isinstance(item, dict) and (label := _grid_label_text(item.get("label")))
                # A standalone slash separates captions, not path components.
                and not re.search(r"(?<!\s)/|/(?!\s)|\\", label)
            ]
            if not labels:
                return None
            title = " · ".join(labels)
            value["title"] = title if _label(title) else labels[0]
        widget = _validate_widget(value)
        if widget and old_fence is not None:
            widget["literal_grid"] = old_fence.strip("\r\n")
        return widget
    return _validate_widget(value)


def _validate_actions(value: dict[str, Any]) -> _Widget | None:
    if set(value) - {"type", "title", "description", "items"}:
        return None
    if "description" in value and not _text(value["description"]):
        return None
    items = value.get("items")
    if not isinstance(items, list) or not 0 < len(items) <= _MAX_ACTION_ITEMS:
        return None
    clean_items: list[dict[str, Any]] = []
    lines = [_strong(value["title"])]
    if value.get("description"):
        lines.extend(["", _safe(value["description"], line_start=True)])
    lines.append("")
    for raw in items:
        if not isinstance(raw, dict):
            return None
        if set(raw) - {"label", "description", "target", "prompt"}:
            return None
        if not _label(raw.get("label")):
            return None
        if "description" in raw and not _text(raw["description"]):
            return None
        has_target = "target" in raw
        has_prompt = "prompt" in raw
        if has_target == has_prompt:
            return None
        entry: dict[str, Any] = {"label": raw["label"]}
        if "description" in raw:
            entry["description"] = raw["description"]
        bullet = f"- {_strong(raw['label'])}"
        if raw.get("description"):
            bullet += f" — {_safe(raw['description'])}"
        if has_target:
            target = raw["target"]
            if not isinstance(target, str) or target not in _ACTION_TARGETS:
                return None
            entry["target"] = target
            # `target` is already validated against the closed ASCII allowlist
            # `_ACTION_TARGETS`; render the Desktop section label explicitly so
            # terminal users know it refers to a Desktop navigation view.
            bullet += f" (Desktop: {_ACTION_TARGET_LABELS[target]})"
        else:
            prompt = raw["prompt"]
            if not _label(prompt):
                return None
            entry["prompt"] = prompt
            bullet += f' (reply: "{_safe(prompt)}")'
        clean_items.append(entry)
        lines.append(bullet)
    payload: dict[str, Any] = {
        "type": "actions",
        "title": value["title"],
        "items": clean_items,
    }
    if "description" in value:
        payload["description"] = value["description"]
    return {"payload": payload, "terminal": "\n".join(lines)}


def _validate_preferences(value: dict[str, Any]) -> _Widget | None:
    if set(value) - {"type", "title", "description", "submitLabel", "fields"}:
        return None
    if "description" in value and not _text(value["description"]):
        return None
    if "submitLabel" in value and not _short_label(value["submitLabel"]):
        return None
    fields = value.get("fields")
    if not isinstance(fields, list) or not 0 < len(fields) <= _MAX_PREFERENCE_FIELDS:
        return None
    clean_fields: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    lines = [_strong(value["title"])]
    if value.get("description"):
        lines.extend(["", _safe(value["description"], line_start=True)])
    lines.append("")
    for raw in fields:
        if not isinstance(raw, dict):
            return None
        field_id = raw.get("id")
        label = raw.get("label")
        kind = raw.get("kind")
        if not _short_label(field_id) or not _label(label) or kind not in _PREFERENCE_KINDS:
            return None
        # Normalize before checking uniqueness and JS prototype collisions so
        # whitespace-padded IDs (which the desktop decoder trims) cannot slip
        # past either guard.
        normalized_id = field_id.strip()
        if normalized_id in _RESERVED_PREFERENCE_IDS or normalized_id in seen_ids:
            return None
        seen_ids.add(normalized_id)
        entry: dict[str, Any] = {"id": field_id, "label": label, "kind": kind}
        if kind == "text":
            if set(raw) - {"id", "label", "kind", "placeholder", "default"}:
                return None
            if "placeholder" in raw:
                if not _text(raw["placeholder"]):
                    return None
                entry["placeholder"] = raw["placeholder"]
            if "default" in raw:
                if not _text(raw["default"]):
                    return None
                entry["default"] = raw["default"]
            bullet = f"- {_strong(label)}"
            hints: list[str] = []
            if raw.get("placeholder"):
                hints.append(_safe(raw["placeholder"]))
            if raw.get("default"):
                hints.append(f"default: {_safe(raw['default'])}")
            if hints:
                bullet += f" ({'; '.join(hints)})"
            lines.append(bullet)
        else:
            if set(raw) - {"id", "label", "kind", "options", "default"}:
                return None
            options = raw.get("options")
            if (
                not isinstance(options, list)
                or not _MIN_PREFERENCE_OPTIONS <= len(options) <= _MAX_PREFERENCE_OPTIONS
                or not all(map(_label, options))
            ):
                return None
            # Reject duplicate options (including whitespace-only variants) to
            # match the desktop renderer's strict unique-option check.
            normalized_options = [option.strip() for option in options]
            if len(set(normalized_options)) != len(options):
                return None
            option_set = set(options)
            entry["options"] = list(options)
            default_note = ""
            if "default" in raw:
                default = raw["default"]
                if kind == "single":
                    if not isinstance(default, str) or default not in option_set:
                        return None
                    entry["default"] = default
                    default_note = f" (default: {_safe(default)})"
                else:
                    if (
                        not isinstance(default, list)
                        or len(default) > len(options)
                        or not all(
                            isinstance(choice, str) and choice in option_set for choice in default
                        )
                        or len(set(default)) != len(default)
                    ):
                        return None
                    entry["default"] = list(default)
                    if default:
                        default_note = f" (default: {', '.join(_safe(c) for c in default)})"
            rendered_options = ", ".join(_safe(option) for option in options)
            heading = (
                _strong(label)
                if label.rstrip().endswith(("?", ":", "!"))
                else _strong(label, suffix=":")
            )
            lines.append(f"- {heading} {rendered_options}{default_note}")
        clean_fields.append(entry)
    payload: dict[str, Any] = {
        "type": "preferences",
        "title": value["title"],
        "fields": clean_fields,
    }
    if "description" in value:
        payload["description"] = value["description"]
    if "submitLabel" in value:
        payload["submitLabel"] = value["submitLabel"]
    return {"payload": payload, "terminal": "\n".join(lines)}


def _validate_computer_setup(value: dict[str, Any]) -> _Widget | None:
    if set(value) - {"type", "title", "description", "suggestedShortcut", "ctaLabel"}:
        return None
    if "description" in value and not _text(value["description"]):
        return None
    if "suggestedShortcut" in value and not _shortcut_chord(value["suggestedShortcut"]):
        return None
    if "ctaLabel" in value and not _short_label(value["ctaLabel"]):
        return None
    payload: dict[str, Any] = {
        "type": "computer_setup",
        "title": value["title"],
    }
    lines = [_strong(value["title"])]
    if "description" in value:
        payload["description"] = value["description"]
        if value["description"].strip():
            lines.extend(["", _safe(value["description"], line_start=True)])
    lines.append("")
    if "suggestedShortcut" in value:
        chord = value["suggestedShortcut"].strip().lower()
        payload["suggestedShortcut"] = chord
        # `chord` already passed `_SHORTCUT_CHORD_RE` (pure ASCII alnum + `+`);
        # never HTML-escape inside a Markdown code span or `+` renders literally as `&#43;`.
        lines.append(f"- Suggested shortcut: `{chord}`")
    if "ctaLabel" in value:
        payload["ctaLabel"] = value["ctaLabel"]
    lines.append("- Desktop: Settings → Keyboard shortcuts → Local Operator Computer")
    return {"payload": payload, "terminal": "\n".join(lines)}


def _validate_provider_login(value: dict[str, Any]) -> _Widget | None:
    if set(value) != {"type", "target"}:
        return None
    target = value["target"]
    if not isinstance(target, dict) or set(target) != {"kind", "id"}:
        return None
    kind = target["kind"]
    provider_id = target["id"]
    if (
        not isinstance(kind, str)
        or kind not in _PROVIDER_LOGIN_GUIDANCE
        or not isinstance(provider_id, str)
        or not provider_id
        or provider_id != provider_id.strip()
        or _utf16_length(provider_id) > _MAX_PROVIDER_LOGIN_ID
        or not _PROVIDER_LOGIN_ID.fullmatch(provider_id)
    ):
        return None
    # Rebuild the closed payload rather than carrying model-supplied account,
    # URL, scope, credential, or display data into a viewer.
    payload = {"type": "provider-login", "target": {"kind": kind, "id": provider_id}}
    return {"payload": payload, "terminal": _PROVIDER_LOGIN_GUIDANCE[kind]}


def _md_collapse_ws(value: str) -> str:
    # `" ".join(split())` collapses every Unicode whitespace run to one ASCII
    # space and strips both ends, so a multi-line model label can never inject
    # extra lines into a Markdown heading, alt text, or plain-text copy.
    return " ".join(value.split())


def _md_escape_inline(value: str) -> str:
    collapsed = _md_collapse_ws(value)
    # Backslash first: escaping brackets before it would double-escape the
    # backslashes those replacements introduced. `*` is escaped too so the
    # bold title wrapper (`**...**`) cannot be closed early by model text.
    return (
        collapsed.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]").replace("*", "\\*")
    )


def _md_escape_alt(value: str) -> str:
    collapsed = _md_collapse_ws(value)
    # Plain backslash escapes, never `&#` entities: plain-text copy of fallback
    # Markdown keeps readable labels. Angle brackets inside `src` are rejected
    # by validation, so `<src>` cannot be terminated from inside a path.
    return collapsed.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")


def _grid_src_text(src: object) -> str | None:
    if not isinstance(src, str):
        return None
    # JS `.trim()` strips U+FEFF (BOM) while Python `.strip()` does not; reject
    # BOM anywhere outright so Python and TS accept identical src strings.
    if "\ufeff" in src:
        return None
    s = src.strip()
    if not s or _utf16_length(s) > _MAX_GRID_SRC:
        return None
    if not ((s.startswith("/") and not s.startswith("//")) or s.startswith("~/")):
        return None
    if ".." in s.split("/"):
        return None
    if "<" in s or ">" in s:
        return None
    if any(unicodedata.category(ch).startswith("C") for ch in s):
        return None
    if not s.lower().endswith(_GRID_SUFFIXES):
        return None
    return s


def _grid_label_text(label: object) -> str | None:
    if not isinstance(label, str):
        return None
    t = label.strip()
    if not t or _utf16_length(t) > _MAX_GRID_LABEL:
        return None
    # Bidi override/isolate controls are rejected alongside C0/C1 so labels
    # cannot visually reverse or spoof neighbouring tile text.
    if any(
        ord(ch) < 0x20
        or 0x7F <= ord(ch) <= 0x9F
        or 0x202A <= ord(ch) <= 0x202E
        or 0x2066 <= ord(ch) <= 0x2069
        for ch in t
    ):
        return None
    return t


def _md_image_dest(src: str) -> str:
    """Plain ``![alt](dest)`` destination parsed by CommonMark AND phone-web's regex.

    Angle-bracket destinations never match phone-web's ``([^)\\s]+)`` image regex,
    while raw spaces or parentheses break plain destinations. Emit bare paths
    verbatim and percent-encode only paths that carry whitespace or ``()<>``.
    """
    if re.search(r"[\s()<>]", src):
        return urllib.parse.quote(src, safe="/:@.-_~+")
    return src


def _cap_utf16(value: str, limit: int) -> str:
    if _utf16_length(value) <= limit:
        return value
    return value.encode("utf-16-le")[: limit * 2].decode("utf-16-le", "ignore")


def _invalid_image_grid_replacement(
    raw_content: str, literal_fence: str, *, old_grid_basis: bool = False
) -> str | None:
    """Recover fallback ``F`` (or literal fence) for a rejected ``image_grid``.

    ``image_grid`` is assistant text, so a rejected grid gives the model no tool
    error — silently dropping its fence would erase every image the user asked
    to see. Non-grid widgets keep their historical drop-on-invalid behavior.
    """
    if len(raw_content) > 64 * 1024:
        return None
    try:
        value = json.loads(raw_content, parse_constant=_invalid_constant)
    except (ValueError, RecursionError, DecimalException, OverflowError):
        return None
    if not isinstance(value, dict) or value.get("type") != "image_grid":
        return None
    if "items" in value:
        if not old_grid_basis:
            # Never introduce Markdown image loads for a rejected alias.
            return literal_fence.strip("\r\n")
        # Older writers ignored `items`. Reconstruct only the existing prose,
        # never a placement for a conflicting grid. A valid `images` fallback
        # had block padding; invalid ones used the unpadded salvage below.
        if _utf16_length(raw_content) <= _MAX_SOURCE and (grid := _validate_widget(value)):
            return "\n\n" + grid["terminal"] + "\n\n"

    images = value.get("images")
    markdown_images: list[str] = []
    if isinstance(images, list):
        for item in images:
            if not isinstance(item, dict) or not isinstance(item.get("src"), str):
                continue
            s = item["src"].strip()
            if (
                not s
                or _utf16_length(s) > _MAX_GRID_SRC
                or not ((s.startswith("/") and not s.startswith("//")) or s.startswith("~/"))
                or ".." in s.split("/")
                or _MD_CONTROL_OR_BIDI_RE.search(s)
            ):
                continue
            # Odd extensions are fine in fallback links (never in grid tiles).
            raw_label = item.get("label")
            label_text = ""
            if isinstance(raw_label, str):
                label_text = _md_collapse_ws(_MD_CONTROL_OR_BIDI_RE.sub(" ", raw_label))
            if not label_text:
                label_text = s.rstrip("/").rsplit("/", 1)[-1]
            alt = _md_escape_alt(_cap_utf16(label_text, _MAX_GRID_LABEL))
            markdown_images.append(f"![{alt}]({_md_image_dest(s)})")

    if not markdown_images:
        # Nothing recoverable: keep the literal fenced block rather than erase it.
        return literal_fence.strip("\r\n")
    lines: list[str] = []
    raw_title = value.get("title")
    if isinstance(raw_title, str):
        title_text = _md_collapse_ws(_MD_CONTROL_OR_BIDI_RE.sub(" ", raw_title))
        if title_text:
            lines.append(f"**{_md_escape_inline(_cap_utf16(title_text, _MAX_TEXT))}**")
    lines.append("\n\n".join(markdown_images))
    return "\n\n".join(lines)


def _validate_image_grid(value: dict[str, Any]) -> _Widget | None:
    columns = value.get("columns", _DEFAULT_GRID_COLUMNS)
    # `type(...) is int` rejects bool (an int subclass) as well as 2.0 / "2".
    if type(columns) is not int or not _GRID_MIN_COLUMNS <= columns <= _GRID_MAX_COLUMNS:
        return None
    images = value.get("images")
    if not isinstance(images, list) or not 1 <= len(images) <= _MAX_GRID_IMAGES:
        return None
    clean_images: list[dict[str, Any]] = []
    markdown_images: list[str] = []
    for item in images:
        # Item keys are strictly closed (unlike top-level keys, which are
        # stripped) so a typo like `caption` fails closed rather than dropping
        # the model's caption silently.
        if not isinstance(item, dict) or set(item) - {"src", "label"} or "src" not in item:
            return None
        s = _grid_src_text(item["src"])
        if s is None:
            return None
        clean_item: dict[str, Any] = {"src": s}
        alt = s.rstrip("/").split("/")[-1]
        if "label" in item:
            t = _grid_label_text(item["label"])
            if t is None:
                return None
            clean_item["label"] = t
            alt = t
        clean_images.append(clean_item)
        markdown_images.append(f"![{_md_escape_alt(alt)}]({_md_image_dest(s)})")
    # Top-level unknown keys are stripped, matching data widgets.
    title = value["title"]
    payload = {
        "type": "image_grid",
        "title": title,
        "columns": columns,
        "images": clean_images,
    }
    fallback = f"**{_md_escape_inline(title)}**\n\n" + "\n\n".join(markdown_images)
    return {"payload": payload, "terminal": fallback}


def _rewrite_image_grid_payload(
    payload: dict[str, Any], fn: Callable[[str], str | None]
) -> dict[str, Any] | None:
    """Re-serialize a validated ``image_grid`` payload with pinned ``src`` values.

    ``fn`` maps one validated ``src`` to its pinned path (or ``None`` to keep
    the original). Items without a ``label`` gain one equal to the trimmed
    ORIGINAL basename so a pinned digest filename never silently replaces the
    caption the viewer already showed; items that had a label keep it. An
    unlabeled item whose basename cannot be a valid label is left unpinned
    (original src, no label) rather than aborting the rest of the fence.
    Returns ``None`` when nothing changed or the rewritten payload no longer
    validates.
    """
    rewritten_images: list[dict[str, Any]] = []
    changed = False
    for item in payload["images"]:
        src = item["src"]
        entry: dict[str, Any] = {"src": src}
        if "label" in item:
            entry["label"] = item["label"]
        else:
            basename = src.rstrip("/").rsplit("/", 1)[-1]
            label = _grid_label_text(basename)
            if label is None:
                # No valid caption can be preserved for this tile; skip just
                # this item so the rest of the grid still pins.
                rewritten_images.append(entry)
                continue
            entry["label"] = label
        pinned = fn(src)
        if isinstance(pinned, str) and pinned != src:
            entry["src"] = pinned
            changed = True
        rewritten_images.append(entry)
    if not changed:
        return None
    candidate = {
        "type": "image_grid",
        "title": payload["title"],
        "columns": payload["columns"],
        "images": rewritten_images,
    }
    if _validate_image_grid(candidate) is None:
        return None
    return candidate


def rewrite_image_grid_srcs(source: str, fn: Callable[[str], str | None]) -> str:
    """Rewrite ``src`` values inside valid ``lop-ui`` ``image_grid`` fences.

    Scans with the same CommonMark block grammar and closed-fence rule as
    :func:`_parts`, and touches ONLY a top-level ``lop-ui`` fence whose payload
    validates as ``image_grid`` (via :func:`_decode`). For each such fence,
    ``fn(original_src)`` is offered every item's validated ``src``; when it
    returns a path the payload is re-serialized (unlabeled items gain their
    trimmed original basename as ``label``) and re-validated with
    :func:`_validate_image_grid`. Invalid fences, non-grid widgets, nested or
    unclosed fences, and all other text stay byte-identical. Returns ``source``
    itself when no fence changed.
    """
    if "lop-ui" not in source or ("`" not in source and "~" not in source):
        return source
    starts = [0, *(match.end() for match in _LINE_END.finditer(source))]
    edits: list[tuple[int, int, str]] = []
    for token in _MARKDOWN.parse(source):
        if token.type != "fence" or token.level or token.map is None:
            continue
        info = token.info.strip()
        if info.split(maxsplit=1)[:1] != [_TAG] or info != _TAG:
            continue
        start, end = token.map
        if end <= start + 1 or end - 1 >= len(starts):
            continue
        high = starts[end] if end < len(starts) else len(source)
        last_line = source[starts[end - 1] : high].strip(" \t\r\n")
        if not (last_line.startswith(token.markup) and not last_line.strip(token.markup[0])):
            continue
        widget = _decode(token.content)
        if widget is None or widget["payload"].get("type") != "image_grid":
            continue
        rewritten = _rewrite_image_grid_payload(widget["payload"], fn)
        if rewritten is None:
            continue
        serialized = json.dumps(rewritten, ensure_ascii=False, separators=(",", ":"))
        # Re-decode through the same validator the readers use: the rewritten
        # fence must project to the identical schema, not merely parse.
        if _decode(serialized) is None:
            continue
        content_start = starts[start + 1]
        content_end = starts[end - 1]
        # Keep the fence's own line ending so rewriting a CRLF document never
        # mixes terminators inside one block.
        region = source[content_start:content_end] or source[starts[start] : content_start]
        newline = "\r\n" if region.endswith("\r\n") else ("\r" if region.endswith("\r") else "\n")
        edits.append((content_start, content_end, serialized + newline))
    if not edits:
        return source
    pieces: list[str] = []
    cursor = 0
    for lo, hi, replacement in edits:
        pieces.append(source[cursor:lo])
        pieces.append(replacement)
        cursor = hi
    pieces.append(source[cursor:])
    return "".join(pieces)


# ECMAScript WhiteSpace + LineTerminator set — JS `.trim()` strips U+FEFF (BOM)
# but NOT U+0085 (NEL) or U+001C (FS), whereas Python `.strip()` strips NEL/FS and
# keeps BOM. Timeline validators are closed across Python, Desktop, phone web and
# native mobile, so `_validate_timeline` trims with the JS set locally rather than
# changing shared helpers other widget schemas already depend on.
_TIMELINE_TRIM_CHARS = r"\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
_TIMELINE_TRIM_RE = re.compile("^[" + _TIMELINE_TRIM_CHARS + "]+|[" + _TIMELINE_TRIM_CHARS + "]+$")


def _timeline_trim(value: str) -> str:
    return _TIMELINE_TRIM_RE.sub("", value)


def _timeline_short_label(value: object) -> TypeGuard[str]:
    return (
        isinstance(value, str)
        and _utf16_length(value) <= _MAX_SHORT_TEXT
        and bool(_timeline_trim(value))
    )


def _timeline_highlight(value: object) -> bool:
    return (
        isinstance(value, list)
        and 0 < len(value) <= _MAX_HIGHLIGHT
        and all(
            isinstance(entry, str) and 0 < _utf16_length(_timeline_trim(entry)) <= _MAX_SHORT_TEXT
            for entry in value
        )
    )


def _validate_timeline(value: dict[str, Any]) -> _Widget | None:
    # Closed on both levels so a typo like `caption` fails closed instead of
    # silently dropping a model-authored annotation in capable viewers. The
    # normalized payload is the single source mirrored by every TS decoder.
    if set(value) - {"type", "title", "events", "highlight"}:
        return None
    raw_title = value.get("title")
    if not isinstance(raw_title, str) or _utf16_length(raw_title) > _MAX_TEXT:
        return None
    title = _timeline_trim(raw_title)
    if not title:
        return None
    events = value.get("events")
    if not isinstance(events, list) or not 0 < len(events) <= _MAX_ROWS:
        return None
    clean_highlight: list[str] | None = None
    highlight_set: set[str] = set()
    if "highlight" in value:
        if not _timeline_highlight(value["highlight"]):
            return None
        clean_highlight = [_timeline_trim(e) for e in value["highlight"]]
        highlight_set = set(clean_highlight)
    clean_events: list[dict[str, Any]] = []
    lines = [_strong(title), ""]
    for raw in events:
        if not isinstance(raw, dict) or set(raw) - {"date", "label", "description"}:
            return None
        # Cap RAW UTF-16 length (matching JS `.length <= 64`) and check non-blank
        # AFTER ECMAScript trim; payload stores the trimmed string.
        if not _timeline_short_label(raw.get("date")) or not _timeline_short_label(
            raw.get("label")
        ):
            return None
        entry: dict[str, Any] = {
            "date": _timeline_trim(raw["date"]),
            "label": _timeline_trim(raw["label"]),
        }
        if "description" in raw:
            if not _text(raw["description"]):
                return None
            description = _timeline_trim(raw["description"])
            # Omit blank descriptions from the payload so Python and TS emit
            # byte-identical objects for whitespace-only annotations.
            if description:
                entry["description"] = description
        clean_events.append(entry)
        safe_label = _safe(entry["label"])
        label_md = _strong(entry["label"]) if entry["label"] in highlight_set else safe_label
        # The em-dash separators are structural, outside `_safe`, so they never
        # travel through text normalization. The date is the content start of
        # its bullet, where CommonMark block grammar applies again.
        bullet = f"- {_safe(entry['date'], line_start=True)} — {label_md}"
        if "description" in entry:
            bullet += f" — {_safe(entry['description'])}"
        lines.append(bullet)
    payload: dict[str, Any] = {
        "type": "timeline",
        "title": title,
        "events": clean_events,
    }
    if clean_highlight is not None:
        payload["highlight"] = clean_highlight
    return {"payload": payload, "terminal": "\n".join(lines)}


def _validate_widget(value: object) -> _Widget | None:
    if not isinstance(value, dict):
        return None
    # Provider login deliberately has no title; recognize its closed schema
    # before applying the generic widget title requirement.
    if value.get("type") == "provider-login":
        return _validate_provider_login(value)
    # Timeline trims with ECMAScript `.trim()` rules (matching its TS decoders),
    # which differ from Python `.strip()` on U+0085/U+001C/U+FEFF in `title`.
    if value.get("type") == "timeline":
        return _validate_timeline(value)
    if not _label(value.get("title")):
        return None
    kind = value.get("type")
    if kind == "image_grid":
        return _validate_image_grid(value)
    if kind == "actions":
        return _validate_actions(value)
    if kind == "preferences":
        return _validate_preferences(value)
    if kind == "computer_setup":
        return _validate_computer_setup(value)
    if kind in (*_CATEGORY_TYPES, "heatmap", "series") and "unit" in value:
        if not _text(value["unit"]):
            return None
    unit = value.get("unit")
    if kind in (*_CATEGORY_TYPES, "scatter"):
        data = value.get("data")
        if not isinstance(data, list) or not 0 < len(data) <= _MAX_ROWS:
            return None
        for point in data:
            if not isinstance(point, list) or len(point) != 2 or not _number(point[1]):
                return None
            if not (_number(point[0]) if kind == "scatter" else _label(point[0])):
                return None
            if (kind == "pie" and point[1] <= 0) or (kind == "histogram" and point[1] < 0):
                return None
        if kind == "scatter":
            point_labels = value.get("labels")
            if point_labels is not None and (
                not isinstance(point_labels, list)
                or len(point_labels) != len(data)
                or not all(map(_short_label, point_labels))
            ):
                return None
            scatter_fields = ["xLabel", "yLabel"]
            source = value
            if point_labels is not None:
                scatter_fields.append("labels")
            if "highlight" in value:
                highlight = _scatter_highlight(value["highlight"], data, point_labels)
                if highlight is None:
                    return None
                if highlight:
                    source = {**value, "highlight": highlight}
                    scatter_fields.append("highlight")
            columns = [value.get("xLabel"), value.get("yLabel")]
            if not all(map(_label, columns)):
                return None
            return _widget(source, columns, data, "data", *scatter_fields)
        if "highlight" in value and not _highlight_labels(value["highlight"], _MAX_HIGHLIGHT):
            return None
        columns = ["x", unit or "y"]
        highlight_fields = ("highlight",) if "highlight" in value else ()
        return _widget(value, columns, data, "data", "unit", *highlight_fields)
    if kind == "series":
        grid = _series(value)
        if grid is None:
            return None
        if "highlight" in value and not _highlight_labels(value["highlight"], _MAX_HIGHLIGHT):
            return None
        if "highlightSeries" in value and not _highlight_labels(
            value["highlightSeries"], _MAX_HIGHLIGHT_SERIES
        ):
            return None
        series = [
            {key: item[key] for key in ("label", "values", "axis") if key in item}
            for item in value["series"]
        ]
        columns, rows, series_labels = grid
        highlighted_series = [
            item.strip() for item in value.get("highlightSeries", ()) if isinstance(item, str)
        ]
        bold_headers = frozenset(
            header
            for header, label in zip(columns[1:], series_labels, strict=True)
            if label in highlighted_series
        )
        extra = tuple(key for key in ("highlight", "highlightSeries") if key in value)
        widget = _widget(
            value,
            columns,
            rows,
            "mode",
            "labels",
            "unit",
            "rightUnit",
            *extra,
            bold_headers=bold_headers,
        )
        widget["payload"]["series"] = series
        return widget
    if kind not in _GRID_TYPES:
        return None
    columns, rows = value.get("columns"), value.get("rows")
    # Models often orient comparisons as metric rows with an empty top-left
    # corner header. Accept a blank corner cell on tables/spreadsheets only and
    # normalize it to "#" so client label checks and headers stay non-empty;
    # every real column name must still be a nonblank label.
    corner_ok = kind in ("table", "spreadsheet")
    if (
        not isinstance(columns, list)
        or not 0 < len(columns) <= _MAX_COLUMNS
        or not all(map(_label, columns[1:]))
        or not isinstance(rows, list)
        or len(rows) > _MAX_ROWS
        or not (_text(columns[0]) if corner_ok else _label(columns[0]))
    ):
        return None
    if corner_ok and not columns[0].strip():
        columns = ["#", *columns[1:]]
    exact_rows = []
    for row in rows:
        if not isinstance(row, list) or len(row) != len(columns):
            return None
        exact_row = []
        for cell in row:
            if kind != "heatmap" and (
                isinstance(cell, Decimal) or (type(cell) is int and not _number(cell))
            ):
                cell = _exact_cell(cell)
            if not (_number(cell) or (kind != "heatmap" and _text(cell))):
                if cell is not None or kind == "table":
                    return None
            exact_row.append(cell)
        exact_rows.append(exact_row)
    if kind == "heatmap":
        labels = value.get("rowLabels")
        if not isinstance(labels, list) or len(labels) != len(rows) or not all(map(_label, labels)):
            return None
        highlight_fields = tuple(k for k in ("highlight", "highlightColumns") if k in value)
        if any(not _highlight_labels(value[k], _MAX_HIGHLIGHT) for k in highlight_fields):
            return None
        columns = [unit or "#", *columns]
        rows = [[label, *row] for label, row in zip(labels, rows, strict=True)]
        return _widget(
            value,
            columns,
            rows,
            "columns",
            "rows",
            "rowLabels",
            "unit",
            *highlight_fields,
        )
    table_highlight = ("highlight",) if "highlight" in value else ()
    if "highlight" in value and not _highlight_labels(value["highlight"], _MAX_HIGHLIGHT):
        return None
    return _widget(
        {**value, "columns": columns, "rows": exact_rows},
        columns,
        exact_rows,
        "columns",
        "rows",
        *table_highlight,
    )


def _widget(
    value: dict[str, Any],
    columns: Sequence[object],
    rows: Sequence[Sequence[object]],
    *fields: str,
    bold_headers: frozenset[str] = frozenset(),
) -> _Widget:
    # Only schema fields cross the wire. In particular, unknown plugin URLs,
    # options and nested styling data never accompany a validated widget.
    payload = {key: value[key] for key in ("type", "title", *fields) if key in value}
    # Desktop trims highlight entries before matching rows; carry the trimmed
    # text so every viewer compares the same names.
    for field in ("highlight", "highlightSeries", "highlightColumns"):
        entries = payload.get(field)
        if isinstance(entries, list):
            payload[field] = [e.strip() if isinstance(e, str) else e for e in entries]
    highlight = payload.get("highlight", ())
    if payload["type"] == "scatter":
        labels = payload.get("labels")
        if isinstance(labels, list) and len(labels) == len(rows):
            t_columns = ["Label", *columns]
            t_rows = [[labels[i], *rows[i]] for i in range(len(rows))]
            hl_keys = {(point[0], point[1]) for point in highlight}
            bold = frozenset(labels[i] for i, row in enumerate(rows) if (row[0], row[1]) in hl_keys)
            terminal = _table(value["title"], t_columns, t_rows, bold_labels=bold)
        else:
            terminal = _table(value["title"], columns, rows)
        if highlight:
            points = ", ".join(f"({_safe(point[0])}, {_safe(point[1])})" for point in highlight)
            terminal = f"{terminal}\n\nHighlighted: {points}"
    else:
        terminal = _table(
            value["title"],
            columns,
            rows,
            bold_labels=frozenset(highlight),
            bold_headers=bold_headers,
        )
    return {"payload": payload, "terminal": terminal}


def _parts(
    source: str,
    *,
    streaming: bool,
    passive_only: bool = False,
    grid_basis: Literal["current", "alias", "literal"] = "current",
) -> Iterator[str | _Widget]:
    """Yield prose and complete validated widgets in source order."""
    if "`" not in source and "~" not in source:
        yield source
        return
    starts = [0, *(match.end() for match in _LINE_END.finditer(source))]
    tail_start = starts[-1]
    tail = source[tail_start:]
    partial = _MAYBE_OPENER.fullmatch(tail)
    if "lop-ui" not in source and not (partial and _TAG.startswith(partial[1])):
        if not (streaming and _SHORT_OPENER.fullmatch(tail)):
            yield source
            return
    parse_source = source
    if streaming and (short := _SHORT_OPENER.fullmatch(tail)):
        # Complete the marker for the block parser only. Its nesting context
        # determines whether this could become a widget in the next delta.
        parse_source = source[:tail_start] + short[1] + short[2][0] * 3
        partial = _MAYBE_OPENER.fullmatch(parse_source[tail_start:])
    cursor = 0
    separator = "\n"
    # Use the same block grammar as Rich rather than mistaking samples in
    # quotes, lists, longer code fences, or HTML blocks for top-level widgets.
    for token in _MARKDOWN.parse(parse_source):
        if token.type != "fence" or token.level or token.map is None:
            continue
        start, end = token.map
        info = token.info.strip()
        if info.split(maxsplit=1)[:1] != [_TAG]:
            if (
                not passive_only
                and start == len(starts) - 1
                and partial
                and (streaming or partial[1])
                and _TAG.startswith(partial[1])
            ):
                yield source[cursor:tail_start]
                cursor = len(source)
            continue
        low = starts[start]
        high = starts[end] if end < len(starts) else len(source)
        if streaming and start == len(starts) - 1:
            # The info string can still become a different language. Do not
            # commit a separator until the opener itself is confirmed.
            yield source[cursor:low]
            cursor = high
            continue
        last_line = source[starts[end - 1] : high].strip(" \t\r\n")
        closed = (
            end > start + 1
            and last_line.startswith(token.markup)
            and not last_line.strip(token.markup[0])
        )
        # At EOF a live closing marker is still provisional: the next delta
        # can append a non-whitespace character and make it ordinary content.
        confirmed = not streaming or end < len(starts)
        widget = (
            _decode(
                token.content,
                old_fence=source[low:high] if grid_basis == "literal" else None,
                caption_titles=grid_basis == "current",
            )
            if closed and confirmed and info == _TAG
            else None
        )
        # Recovery has no advertised source marker. Only promote a complete,
        # valid data visualization. Leave malformed examples and every action
        # (including future interactive types) byte-for-byte in the prose.
        if passive_only and (
            widget is None
            or widget["payload"]["type"]
            not in (*_CATEGORY_TYPES, *_GRID_TYPES, "series", "scatter", "timeline", "image_grid")
        ):
            continue
        prefix = source[cursor:low]
        yield prefix
        # Separate retained prose without turning a lone CR immediately before
        # a widget into half of a CRLF: the placement sits before this synthetic
        # break, and clients rightly reject offsets inside a CRLF. Adjacent
        # fences have no retained prefix, so inherit the previous separator.
        if prefix:
            separator = "\r" if prefix.endswith("\r") else "\n"
        if widget is not None:
            yield widget
        elif closed and confirmed and info == _TAG:
            # Invalid image_grid fences degrade to fallback F (or literal fence)
            # in basis text for ALL viewers, so `overlay.text == text` and
            # capability-independent `text` stay intact with zero placements.
            salvage = _invalid_image_grid_replacement(
                token.content, source[low:high], old_grid_basis=grid_basis == "literal"
            )
            if salvage is not None:
                yield salvage
        yield separator
        cursor = high
    yield source[cursor:]


INLINE_UI_V1 = "inline-ui-v1"
INLINE_UI_PROVIDER_LOGIN_V1 = "inline-ui-provider-login-v1"
INLINE_UI_IMAGE_GRID_V1 = "inline-ui-image-grid-v1"


class InlineWidgetPlacement(TypedDict):
    # UTF-16 offset into the prose, for direct use by JavaScript clients.
    offset: int
    payload: dict[str, Any]
    # UTF-16 span of fallback Markdown in `text` that a capable viewer replaces
    # with the rendered widget (absent on legacy zero-width placements).
    span: NotRequired[int]


class InlineUiEnvelope(TypedDict):
    version: Literal[1]
    widgets: list[InlineWidgetPlacement]


class InlineUiProjection(TypedDict):
    text: str
    inline_ui: NotRequired[InlineUiEnvelope]


def project_inline_ui(
    source: str, *, streaming: bool, source_version: int | None, capabilities: frozenset[str]
) -> InlineUiProjection:
    """Project one assistant snapshot for streaming, history, or an older viewer.

    Source provenance is explicit: an unmarked historical Markdown fence is
    a code sample, not a component. Generic widgets require the base viewer
    opt-in; provider placements require both opt-ins. Plain text is identical
    for old and new readers: span-owning `image_grid` and `timeline` always
    project their fallback `F` into `text` so capability never changes `text`.
    Offsets and spans count UTF-16 code units, not code points.
    """
    if source_version != 1:
        return {"text": source}
    return _project_parts(_parts(source, streaming=streaming), capabilities)


def _project_parts(
    parts: Iterable[str | _Widget], capabilities: frozenset[str]
) -> InlineUiProjection:
    rich = INLINE_UI_V1 in capabilities
    provider_login = rich and INLINE_UI_PROVIDER_LOGIN_V1 in capabilities
    image_grid = rich and INLINE_UI_IMAGE_GRID_V1 in capabilities
    text: list[str] = []
    widgets: list[InlineWidgetPlacement] = []
    offset = 0
    for part in parts:
        if isinstance(part, str):
            text.append(part)
            offset += _utf16_length(part)
            continue
        payload = part["payload"]
        if payload["type"] == "provider-login":
            if provider_login:
                widgets.append({"offset": offset, "payload": payload})
            # The fallback is projected prose for old and capable viewers alike.
            # Count it before every later sibling offset, even when the optional
            # provider placement itself is omitted.
            guidance = part["terminal"]
            text.append(guidance)
            offset += _utf16_length(guidance)
        elif payload["type"] == "image_grid":
            # Fallback Markdown F is projected into `text` for EVERY viewer so
            # `text` (and durable journal content) is byte-identical across
            # capabilities. Only the placement list differs. Blank-line padding
            # inside `span` isolates F into complete top-level Markdown blocks:
            # without it, a single `\n` between the fence and following prose
            # makes CommonMark merge `Tail` into F's last `<p><img>` paragraph,
            # so replacing whole HAST blocks by span would leak `<img>` or eat Tail.
            # Previously rejected grids occupied their literal fence instead.
            # Replacing exactly that range keeps subsequent UTF-16 offsets valid.
            padded = part.get("literal_grid") or "\n\n" + part["terminal"] + "\n\n"
            span = _utf16_length(padded)
            if image_grid:
                widgets.append({"offset": offset, "payload": payload, "span": span})
            text.append(padded)
            offset += span
        elif payload["type"] == "timeline":
            # Fallback F is projected into `text` for every viewer (just like
            # image_grid), so `text` and durable prose stay byte-identical.
            # Capable viewers replace `span` with the rail widget; TUI and
            # non-capable viewers render `F` in place as vertical Markdown.
            padded = "\n\n" + part["terminal"] + "\n\n"
            span = _utf16_length(padded)
            if rich:
                widgets.append({"offset": offset, "payload": payload, "span": span})
            text.append(padded)
            offset += span
        elif rich:
            widgets.append({"offset": offset, "payload": payload})
    result: InlineUiProjection = {"text": "".join(text)}
    if widgets:
        result["inline_ui"] = {"version": 1, "widgets": widgets}
    return result


def _plain_reply(value: object) -> bool:
    # The Markdown fallback escapes controls, but an editable document has
    # to show *exactly* what it sends. Keep unsafe controls and unpaired
    # surrogates out of that document without changing the shared v1 schema.
    if isinstance(value, str):
        return not re.search(
            r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069\ud800-\udfff]",
            value,
        )
    if isinstance(value, dict):
        return all(map(_plain_reply, value.values()))
    if isinstance(value, list):
        return all(map(_plain_reply, value))
    return True


def _reply_card(widget: _Widget) -> bool:
    # Desktop-only destinations stay in the transcript as prose, not buttons.
    payload = widget["payload"]
    return (
        payload["type"] == "preferences"
        or (payload["type"] == "actions" and any("prompt" in item for item in payload["items"]))
    ) and _plain_reply(payload)


def terminal_inline_ui(
    source: str, *, streaming: bool, replies: list[dict[str, Any]] | None = None
) -> str:
    """Lower and optionally collect final cards in the same provenance-gated pass."""
    text = []
    for part in _parts(source, streaming=streaming):
        if isinstance(part, str):
            text.append(part)
        else:
            text.append(f"\n{part['terminal']}\n")
            if replies is not None and not streaming and _reply_card(part):
                replies.append(part["payload"])
    return "".join(text)


def _clean_grid_prose(text: str) -> str:
    """Trim blank edges/gaps left by a lifted fence without eating code indents."""
    collapsed = re.sub(r"(?:\r?\n){3,}", "\n\n", text)
    return collapsed.strip("\r\n")


def extract_terminal_image_grid_segments(
    source: str,
    *,
    streaming: bool,
    replies: list[dict[str, Any]] | None = None,
) -> list[InlineGridSegment]:
    """Ordered ``("prose", md)`` / ``("grid", payload)`` segments of marked source.

    Capable viewers render grids in place between surrounding prose runs. Empty
    or whitespace-only prose runs (including pure-grid messages and adjacent
    grids) are omitted so no stray blank ``AssistantBlock`` rail is mounted.
    """
    segments: list[InlineGridSegment] = []
    run: list[str] = []

    def flush_run() -> None:
        if not run:
            return
        prose = _clean_grid_prose("".join(run))
        run.clear()
        if prose.strip():
            segments.append(("prose", prose))

    for part in _parts(source, streaming=streaming):
        if isinstance(part, str):
            run.append(part)
        elif part["payload"]["type"] == "image_grid":
            flush_run()
            segments.append(("grid", part["payload"]))
        else:
            run.append(f"\n{part['terminal']}\n")
            if replies is not None and not streaming and _reply_card(part):
                replies.append(part["payload"])
    flush_run()
    return segments


def extract_terminal_image_grids(
    source: str,
    *,
    streaming: bool,
    replies: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Lower marked source while lifting image grids (flat compatibility view).

    Prefer :func:`extract_terminal_image_grid_segments` when mounting widgets so
    prose keeps its source position relative to grids. Sources with no lifted
    ``image_grid`` are byte-identical to :func:`terminal_inline_ui`.
    """
    segments = extract_terminal_image_grid_segments(source, streaming=streaming, replies=replies)
    grids: list[dict[str, Any]] = []
    prose: list[str] = []
    for kind, value in segments:
        if kind == "grid" and isinstance(value, dict):
            grids.append(value)
        elif kind == "prose" and isinstance(value, str):
            prose.append(value)
    if not grids:
        return terminal_inline_ui(source, streaming=streaming), []
    return "\n\n".join(prose), grids


def _grid_span_end_offset(
    item: dict[str, Any], widget: _Widget, offset: int, wire: bytes
) -> int | None:
    """Validate a span-owning placement's `span` (`image_grid` or `timeline`)
    and return its end UTF-16 offset.

    Both ends of `[offset, offset + span)` must sit on line boundaries (or string
    bounds) so consuming F can never cut into neighbouring prose on a malformed
    or stale span. `\\n` and `\\r` are BMP ASCII, so their two-byte UTF-16-LE code
    unit compares directly in `wire` without re-decoding slices.
    """
    span_raw = item.get("span")
    if span_raw is None:
        span = _utf16_length(widget["terminal"])
    elif type(span_raw) is int and span_raw >= 0:
        span = span_raw
    else:
        return None
    end_offset = offset + span
    end_bytes = end_offset * 2
    wire_len = len(wire)
    if end_bytes > wire_len:
        return None
    if offset > 0 and wire[(offset - 1) * 2 : offset * 2] not in (b"\n\x00", b"\r\x00"):
        return None
    if end_bytes < wire_len and wire[end_bytes : end_bytes + 2] not in (b"\n\x00", b"\r\x00"):
        return None
    return end_offset


def terminal_inline_ui_overlay(
    text: str, message_id: str, envelope: object, *, replies: list[dict[str, Any]] | None = None
) -> str:
    """Render an attached runtime's typed widget placements, not its source fences."""
    if (
        not isinstance(envelope, dict)
        or type(envelope.get("version")) is not int
        or envelope.get("version") != 1
    ):
        return text
    messages = envelope.get("messages")
    row = messages.get(message_id) if isinstance(messages, dict) else None
    if (
        not isinstance(row, dict)
        or type(row.get("version")) is not int
        or row.get("version") != 1
        or not isinstance(basis := row.get("text"), str)
        # Streaming projections can run ahead of the additive prose delta;
        # final actions must match the owner's exact authoritative text.
        or (replies is not None and basis != text)
        or not isinstance(widgets := row.get("widgets"), list)
    ):
        return text
    try:
        # Server placement offsets use UTF-16 (JavaScript's string indexing).
        # Split only at a valid boundary; malformed optional data leaves prose.
        wire = basis.encode("utf-16-le")
        # Stage the entire row: a bad later placement must also retract the
        # first button, exactly like its corresponding prose.
        cards = []
        parts = []
        lower = 0
        for item in widgets:
            if not isinstance(item, dict) or type(offset := item.get("offset")) is not int:
                return text
            upper = offset * 2
            if not lower <= upper <= len(wire) or not (
                widget := _validate_widget(item.get("payload"))
            ):
                return text
            if widget["payload"]["type"] == "provider-login":
                # Provider guidance is already projected into ``basis`` for all
                # viewers; re-inserting ``widget["terminal"]`` would duplicate it.
                parts.append(wire[lower:upper].decode("utf-16-le"))
                lower = upper
                continue
            if widget["payload"]["type"] in ("image_grid", "timeline"):
                end_offset = _grid_span_end_offset(item, widget, offset, wire)
                if end_offset is None:
                    return text
                end_bytes = end_offset * 2
                # F is already projected into ``basis`` for all viewers; advance
                # `lower` past it without re-inserting ``widget["terminal"]`` so
                # F stays in the lowered text exactly once. Timeline TUI renders
                # that kept F directly; image_grid extraction lifts it later.
                parts.append(wire[lower:end_bytes].decode("utf-16-le"))
                lower = end_bytes
                continue
            parts.extend(
                (wire[lower:upper].decode("utf-16-le"), "\n\n", widget["terminal"], "\n\n")
            )
            if replies is not None and _reply_card(widget):
                cards.append(widget["payload"])
            lower = upper
        parts.append(wire[lower:].decode("utf-16-le"))
    except UnicodeError:
        return text
    if replies is not None:
        replies.extend(cards)
    return "".join(parts)


_GRID_GAP = object()


def extract_image_grids_overlay(
    text: str,
    message_id: str,
    envelope: object,
    *,
    replies: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Lower an overlay and lift ``image_grid`` widgets out of their F spans.

    Returns ``(markdown_without_grid_fallbacks, grid_payloads_in_offset_order)``.
    Rows with no ``image_grid`` placements (or any malformed span/placement)
    delegate to :func:`terminal_inline_ui_overlay` unchanged, keeping ``F`` as
    the Markdown fallback rather than risking a cut into neighbouring prose.
    """
    if (
        not isinstance(envelope, dict)
        or type(envelope.get("version")) is not int
        or envelope.get("version") != 1
    ):
        return text, []
    messages = envelope.get("messages")
    row = messages.get(message_id) if isinstance(messages, dict) else None
    if (
        not isinstance(row, dict)
        or type(row.get("version")) is not int
        or row.get("version") != 1
        or not isinstance(basis := row.get("text"), str)
        or (replies is not None and basis != text)
        or not isinstance(widgets := row.get("widgets"), list)
    ):
        return text, []
    if not any(
        isinstance(item, dict)
        and isinstance(item.get("payload"), dict)
        and item["payload"].get("type") == "image_grid"
        for item in widgets
    ):
        return terminal_inline_ui_overlay(text, message_id, envelope, replies=replies), []

    try:
        wire = basis.encode("utf-16-le")
        pieces: list[Any] = []
        cards: list[dict[str, Any]] = []
        grids: list[dict[str, Any]] = []
        lower = 0
        for item in widgets:
            if not isinstance(item, dict) or type(offset := item.get("offset")) is not int:
                return terminal_inline_ui_overlay(text, message_id, envelope, replies=replies), []
            upper = offset * 2
            if not lower <= upper <= len(wire) or not (
                widget := _validate_widget(item.get("payload"))
            ):
                return terminal_inline_ui_overlay(text, message_id, envelope, replies=replies), []
            if widget["payload"]["type"] == "image_grid":
                end_offset = _grid_span_end_offset(item, widget, offset, wire)
                if end_offset is None:
                    return (
                        terminal_inline_ui_overlay(text, message_id, envelope, replies=replies),
                        [],
                    )
                end_bytes = end_offset * 2
                pieces.append(wire[lower:upper].decode("utf-16-le"))
                pieces.append(_GRID_GAP)
                grids.append(widget["payload"])
                lower = end_bytes
                continue
            if widget["payload"]["type"] == "timeline":
                end_offset = _grid_span_end_offset(item, widget, offset, wire)
                if end_offset is None:
                    return (
                        terminal_inline_ui_overlay(text, message_id, envelope, replies=replies),
                        [],
                    )
                # Keep F inside the surrounding prose chunk (never lifted as a
                # grid and never re-inserted on top of `basis`).
                pieces.append(wire[lower : end_offset * 2].decode("utf-16-le"))
                lower = end_offset * 2
                continue
            if widget["payload"]["type"] == "provider-login":
                pieces.append(wire[lower:upper].decode("utf-16-le"))
                lower = upper
                continue
            pieces.extend(
                (wire[lower:upper].decode("utf-16-le"), "\n\n", widget["terminal"], "\n\n")
            )
            if replies is not None and _reply_card(widget):
                cards.append(widget["payload"])
            lower = upper
        pieces.append(wire[lower:].decode("utf-16-le"))
    except UnicodeError:
        return text, []

    # Coalesce adjacent strings so every two non-gap segments below were
    # separated by at least one removed grid fallback.
    segments: list[Any] = []
    for piece in pieces:
        if piece is _GRID_GAP:
            if segments and segments[-1] is _GRID_GAP:
                continue
            segments.append(_GRID_GAP)
        elif piece:
            if segments and isinstance(segments[-1], str):
                segments[-1] += piece
            else:
                segments.append(piece)
    # Join surviving chunks with a single blank line, never stripping spaces
    # (leading code indentation survives). Adjacent grids collapse together.
    chunks = [seg.strip("\r\n") for seg in segments if isinstance(seg, str) and seg.strip("\r\n")]
    if replies is not None:
        replies.extend(cards)
    return "\n\n".join(chunks), grids


def extract_image_grid_segments_overlay(
    text: str,
    message_id: str,
    envelope: object,
    *,
    replies: list[dict[str, Any]] | None = None,
) -> list[InlineGridSegment]:
    """Ordered prose/grid segments for a settled or streaming overlay row.

    Only non-overlapping ``image_grid`` placements with valid line-bounded
    ``span`` slices lift out of ``basis``; every other case keeps the full
    overlay-lowered prose (with ``F`` intact) as one prose segment.
    """

    def single_prose(value: str) -> list[InlineGridSegment]:
        return [("prose", value)] if value.strip() else []

    def overlay_fallback() -> list[InlineGridSegment]:
        local_cards: list[dict[str, Any]] = []
        lowered = terminal_inline_ui_overlay(text, message_id, envelope, replies=local_cards)
        if replies is not None:
            replies.extend(local_cards)
        return single_prose(lowered)

    if (
        not isinstance(envelope, dict)
        or type(envelope.get("version")) is not int
        or envelope.get("version") != 1
    ):
        return single_prose(text)
    messages = envelope.get("messages")
    row = messages.get(message_id) if isinstance(messages, dict) else None
    if (
        not isinstance(row, dict)
        or type(row.get("version")) is not int
        or row.get("version") != 1
        or not isinstance(basis := row.get("text"), str)
        or (replies is not None and basis != text)
        or not isinstance(widgets := row.get("widgets"), list)
    ):
        return single_prose(text)
    if not any(
        isinstance(item, dict)
        and isinstance(item.get("payload"), dict)
        and item["payload"].get("type") == "image_grid"
        for item in widgets
    ):
        return overlay_fallback()

    try:
        wire = basis.encode("utf-16-le")
        ordered = sorted(
            widgets,
            key=lambda it: (
                it["offset"] if isinstance(it, dict) and type(it.get("offset")) is int else -1
            ),
        )
        segments: list[InlineGridSegment] = []
        cards: list[dict[str, Any]] = []
        run: list[str] = []
        lower = 0

        def flush_run() -> None:
            if not run:
                return
            prose = _clean_grid_prose("".join(run))
            run.clear()
            if prose.strip():
                segments.append(("prose", prose))

        for item in ordered:
            if not isinstance(item, dict) or type(offset := item.get("offset")) is not int:
                return overlay_fallback()
            upper = offset * 2
            if not lower <= upper <= len(wire) or not (
                widget := _validate_widget(item.get("payload"))
            ):
                return overlay_fallback()
            kind = widget["payload"]["type"]
            if kind == "image_grid":
                end_offset = _grid_span_end_offset(item, widget, offset, wire)
                if end_offset is None:
                    return overlay_fallback()
                run.append(wire[lower:upper].decode("utf-16-le"))
                flush_run()
                segments.append(("grid", widget["payload"]))
                lower = end_offset * 2
                continue
            if kind == "timeline":
                end_offset = _grid_span_end_offset(item, widget, offset, wire)
                if end_offset is None:
                    return overlay_fallback()
                # Timeline stays in the prose run as its vertical Markdown F;
                # consuming [offset, offset+span) keeps F once from `basis`
                # without emitting a grid segment or duplicating `terminal`.
                run.append(wire[lower : end_offset * 2].decode("utf-16-le"))
                lower = end_offset * 2
                continue
            if kind == "provider-login":
                run.append(wire[lower:upper].decode("utf-16-le"))
                lower = upper
                continue
            run.extend((wire[lower:upper].decode("utf-16-le"), "\n\n", widget["terminal"], "\n\n"))
            if _reply_card(widget):
                cards.append(widget["payload"])
            lower = upper
        run.append(wire[lower:].decode("utf-16-le"))
        flush_run()
    except UnicodeError:
        return single_prose(text)

    if replies is not None:
        replies.extend(cards)
    return segments
