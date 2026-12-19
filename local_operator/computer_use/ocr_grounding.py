"""Deterministic on-device Vision OCR target grounding & formatting.

Provides a zero-cost, sub-400 ms grounding fast tier using Apple Vision
``VNRecognizeTextRequest`` blocks returned by the native Local Operator
Computer companion (``mode="ocr"`` or ``include_ocr=True``).

Safety & correctness invariants:
1. **Never hallucinate coordinates:** Every match is gated by
   ``match_score * vision_confidence >= min_confidence``. Absent, non-textual /
   spatial, or low-confidence targets return ``None`` so ``op="ground"`` falls
   back cleanly to the System 1 multimodal / fast-vision adapter; equal-score
   candidates tie-break deterministically by match tier, raw query preference,
   vision confidence, and tighter bounding box.
2. **Never hijack relational or visual-only queries:** Optional UI wrapper
   words (``button``, ``link``, ``tab``, ``menu item``, quotes) are stripped
   only when non-wrapper text remains and never when surrounding tokens carry
   spatial or visual qualifiers (e.g. ``icon next to "Allow"``).
3. **Top-left coordinate contract:** ``frame_point`` lives in frame-local
   ``model_visible`` pixel space clamped to ``0..width-1`` / ``0..height-1``,
   while ``screen_point`` / ``screen_box`` project into logical desktop space
   via ``desktop_bounds`` or ``frame_geometry.capture_bounds``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

from local_operator.computer_use.protocol import FrameGeometry, OcrBlock, Rect
from local_operator.computer_use.system1 import (
    NormalizedBox,
    VisualGroundingResult,
    map_normalized_box,
)

_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")
_QUOTED_SPAN_RE = re.compile(r"""["'“”‘’]([^"'“”‘’]+)["'“”‘’]""")

# Wrapper words that commonly surround labeled UI elements in agent prompts.
# Deliberately excludes visual-only nouns ("icon", "logo", "avatar", "image")
# so visual-only queries fall through to multimodal System 1 grounding.
_LEADING_WRAPPERS: tuple[str, ...] = (
    "menu item",
    "text field",
    "text box",
    "click on",
    "press on",
    "tap on",
    "click",
    "press",
    "tap",
    "the",
    "a",
    "an",
    "button",
    "btn",
    "link",
    "tab",
    "menuitem",
    "menu",
    "option",
    "checkbox",
    "radio",
    "toggle",
    "switch",
    "field",
    "input",
    "textbox",
    "label",
    "item",
    "control",
    "heading",
    "title",
)
_TRAILING_WRAPPERS: tuple[str, ...] = (
    "menu item",
    "text field",
    "text box",
    "button",
    "btn",
    "link",
    "tab",
    "menuitem",
    "menu",
    "option",
    "checkbox",
    "radio",
    "toggle",
    "switch",
    "field",
    "input",
    "textbox",
    "label",
    "item",
    "control",
    "heading",
    "title",
)
_WRAPPER_SINGLE_WORDS: frozenset[str] = frozenset(
    word for phrase in (*_LEADING_WRAPPERS, *_TRAILING_WRAPPERS) for word in phrase.split()
)

_MAX_ADJACENT_ROW_BLOCKS = 5


def _normalize_text(text: str) -> str:
    """Casefold, trim edge quotes/punctuation noise, and collapse whitespace."""
    cleaned = _WHITESPACE_RE.sub(" ", text.strip()).casefold()
    # Strip outer quotation marks and ellipsis/colon clutter commonly added around
    # menu labels while keeping internal punctuation intact.
    cleaned = cleaned.strip("\"'“”‘’`")
    cleaned = cleaned.rstrip("….:")
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _tokenize(text: str) -> tuple[str, ...]:
    return tuple(_WORD_RE.findall(text.casefold()))


def _strip_wrappers(text: str) -> str:
    """Iteratively strip leading/trailing UI wrapper nouns and outer quotes."""
    current = _normalize_text(text)
    if not current:
        return ""
    changed = True
    while changed and current:
        changed = False
        unquoted = current.strip("\"'“”‘’` ").strip()
        if unquoted != current:
            current = unquoted
            changed = True
        for prefix in _LEADING_WRAPPERS:
            if current.startswith(prefix + " "):
                candidate = current[len(prefix) + 1 :].strip().strip("\"'“”‘’` ")
                if candidate:
                    current = candidate
                    changed = True
                    break
        for suffix in _TRAILING_WRAPPERS:
            if current.endswith(" " + suffix):
                candidate = current[: -(len(suffix) + 1)].strip().strip("\"'“”‘’` ")
                if candidate:
                    current = candidate
                    changed = True
                    break
    return _normalize_text(current)


def _extract_query_candidates(target_description: str) -> list[tuple[str, bool]]:
    """Return ordered ``(normalized_query, is_raw)`` candidates to match against OCR."""
    candidates: list[tuple[str, bool]] = []
    seen: set[str] = set()

    def _add(text: str, *, is_raw: bool) -> None:
        norm = _normalize_text(text)
        if norm and norm not in seen:
            seen.add(norm)
            candidates.append((norm, is_raw))

    raw = _normalize_text(target_description)
    if raw:
        _add(raw, is_raw=True)

    # Extract a quoted label only when every word outside the quotes is a benign
    # wrapper/article word (e.g. `the "Allow" button`, NOT `icon next to "Allow"`).
    matches = list(_QUOTED_SPAN_RE.finditer(target_description))
    if len(matches) == 1:
        m = matches[0]
        outside = (target_description[: m.start()] + " " + target_description[m.end() :]).strip()
        outside_tokens = _tokenize(outside)
        if all(tok in _WRAPPER_SINGLE_WORDS for tok in outside_tokens):
            _add(m.group(1), is_raw=False)

    stripped = _strip_wrappers(target_description)
    if stripped and stripped != raw:
        _add(stripped, is_raw=False)

    return candidates


def _union_rects(rects: Sequence[Rect]) -> Rect:
    min_x = min(r.x for r in rects)
    min_y = min(r.y for r in rects)
    max_x = max(r.x + r.width for r in rects)
    max_y = max(r.y + r.height for r in rects)
    return Rect(
        x=min_x,
        y=min_y,
        width=max(0.0, max_x - min_x),
        height=max(0.0, max_y - min_y),
    )


def _same_row_adjacent(a: OcrBlock, b: OcrBlock, *, max_gap_px: float) -> bool:
    """Return True if ``b`` immediately follows ``a`` on the same text baseline."""
    h_min = min(a.bounds.height, b.bounds.height)
    h_max = max(a.bounds.height, b.bounds.height)
    if h_min <= 0.0 or h_max <= 0.0:
        return False
    a_top, a_bot = a.bounds.y, a.bounds.y + a.bounds.height
    b_top, b_bot = b.bounds.y, b.bounds.y + b.bounds.height
    v_overlap = min(a_bot, b_bot) - max(a_top, b_top)
    a_cy = a_top + a.bounds.height / 2.0
    b_cy = b_top + b.bounds.height / 2.0
    if v_overlap < 0.45 * h_min and abs(a_cy - b_cy) > 0.55 * h_max:
        return False
    gap = b.bounds.x - (a.bounds.x + a.bounds.width)
    return -0.5 * h_max <= gap <= max(3.5 * h_max, max_gap_px)


def _build_same_row_phrases(
    ocr_blocks: Sequence[OcrBlock],
    *,
    mv_width: int,
) -> list[tuple[str, float, Rect, Rect, Rect | None, str]]:
    """Combine contiguous same-row OCR blocks into multi-word phrase candidates."""
    if len(ocr_blocks) < 2:
        return []
    # Sort into approximate reading order (top-to-bottom, left-to-right).
    ordered = sorted(
        ocr_blocks,
        key=lambda b: (round((b.bounds.y + b.bounds.height / 2.0) / 8.0), b.bounds.x),
    )
    # Cluster blocks into horizontal rows.
    rows: list[list[OcrBlock]] = []
    for block in ordered:
        placed = False
        b_top, b_bot = block.bounds.y, block.bounds.y + block.bounds.height
        b_cy = b_top + block.bounds.height / 2.0
        for row in rows:
            ref = row[-1]
            r_top, r_bot = ref.bounds.y, ref.bounds.y + ref.bounds.height
            r_cy = r_top + ref.bounds.height / 2.0
            h_min = min(ref.bounds.height, block.bounds.height)
            h_max = max(ref.bounds.height, block.bounds.height)
            v_overlap = min(r_bot, b_bot) - max(r_top, b_top)
            if (h_min > 0.0 and v_overlap >= 0.45 * h_min) or (
                h_max > 0.0 and abs(r_cy - b_cy) <= 0.55 * h_max
            ):
                row.append(block)
                placed = True
                break
        if not placed:
            rows.append([block])

    max_gap_px = min(80.0, max(24.0, float(mv_width) * 0.06))
    phrases: list[tuple[str, float, Rect, Rect, Rect | None, str]] = []
    for row in rows:
        if len(row) < 2:
            continue
        row.sort(key=lambda b: b.bounds.x)
        n = len(row)
        for i in range(n):
            run: list[OcrBlock] = [row[i]]
            for j in range(i + 1, min(n, i + _MAX_ADJACENT_ROW_BLOCKS)):
                if not _same_row_adjacent(run[-1], row[j], max_gap_px=max_gap_px):
                    break
                run.append(row[j])
                joined_raw = " ".join(b.text.strip() for b in run if b.text.strip())
                joined_norm = _normalize_text(joined_raw)
                if not joined_norm:
                    continue
                conf = min(b.confidence for b in run)
                bounds = _union_rects([b.bounds for b in run])
                norm_bounds = _union_rects([b.normalized_bounds for b in run])
                desktop_rects = [b.desktop_bounds for b in run if b.desktop_bounds is not None]
                desktop_bounds = (
                    _union_rects(desktop_rects) if len(desktop_rects) == len(run) else None
                )
                phrases.append((joined_norm, conf, bounds, norm_bounds, desktop_bounds, joined_raw))
    return phrases


def _is_contiguous_subsequence(needle: tuple[str, ...], haystack: tuple[str, ...]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    span = len(needle)
    return any(haystack[i : i + span] == needle for i in range(len(haystack) - span + 1))


@dataclass(frozen=True)
class _OcrCandidateMatch:
    tier: str
    tier_rank: int
    is_raw_query: bool
    match_score: float
    vision_confidence: float
    combined_confidence: float
    bounds: Rect
    normalized_bounds: Rect
    desktop_bounds: Rect | None
    matched_text: str

    @property
    def sort_key(self) -> tuple[float, int, int, float, float]:
        # Higher combined confidence wins; tie-break by better tier, raw query,
        # higher vision confidence, and tighter bounding box area.
        area = self.bounds.width * self.bounds.height
        return (
            round(self.combined_confidence, 6),
            self.tier_rank,
            1 if self.is_raw_query else 0,
            self.vision_confidence,
            -area,
        )


def _score_single_block(
    query: str,
    query_tokens: tuple[str, ...],
    *,
    is_raw: bool,
    block: OcrBlock,
) -> _OcrCandidateMatch | None:
    norm_block = _normalize_text(block.text)
    if not norm_block:
        return None
    vision_conf = float(block.confidence)
    if not math.isfinite(vision_conf) or vision_conf <= 0.0:
        return None

    # Tier 1: Exact normalized match.
    if norm_block == query:
        return _OcrCandidateMatch(
            tier="exact",
            tier_rank=4,
            is_raw_query=is_raw,
            match_score=1.0,
            vision_confidence=vision_conf,
            combined_confidence=vision_conf,
            bounds=block.bounds,
            normalized_bounds=block.normalized_bounds,
            desktop_bounds=block.desktop_bounds,
            matched_text=block.text,
        )

    block_tokens = _tokenize(norm_block)

    # Tier 3: Word-boundary substring match on compact UI labels (<= 4 words;
    # never matches a single word buried inside a long paragraph).
    if len(query) >= 2 and re.search(rf"(?<!\w){re.escape(query)}(?!\w)", norm_block):
        if query_tokens and block_tokens and _is_contiguous_subsequence(query_tokens, block_tokens):
            token_cov = len(query_tokens) / len(block_tokens)
            if len(block_tokens) <= 4 and token_cov >= 0.33:
                score = 0.80 + 0.14 * token_cov
                return _OcrCandidateMatch(
                    tier="word_boundary_substring",
                    tier_rank=2,
                    is_raw_query=is_raw,
                    match_score=score,
                    vision_confidence=vision_conf,
                    combined_confidence=score * vision_conf,
                    bounds=block.bounds,
                    normalized_bounds=block.normalized_bounds,
                    desktop_bounds=block.desktop_bounds,
                    matched_text=block.text,
                )
        else:
            char_cov = len(query) / len(norm_block)
            if char_cov >= 0.5:
                score = 0.80 + 0.14 * char_cov
                return _OcrCandidateMatch(
                    tier="word_boundary_substring",
                    tier_rank=2,
                    is_raw_query=is_raw,
                    match_score=score,
                    vision_confidence=vision_conf,
                    combined_confidence=score * vision_conf,
                    bounds=block.bounds,
                    normalized_bounds=block.normalized_bounds,
                    desktop_bounds=block.desktop_bounds,
                    matched_text=block.text,
                )

    # Tier 4: High token-overlap match for multi-word labels (never triggers on
    # single-word queries or visual descriptions like "Blue save icon").
    if len(query_tokens) >= 2 and block_tokens:
        q_set = set(query_tokens)
        b_set = set(block_tokens)
        overlap = len(q_set & b_set)
        if overlap > 0:
            precision = overlap / len(b_set)
            recall = overlap / len(q_set)
            f1 = (2.0 * precision * recall) / (precision + recall)
            if f1 >= 0.80 and recall >= 0.75:
                score = 0.90 * f1
                return _OcrCandidateMatch(
                    tier="token_overlap",
                    tier_rank=1,
                    is_raw_query=is_raw,
                    match_score=score,
                    vision_confidence=vision_conf,
                    combined_confidence=score * vision_conf,
                    bounds=block.bounds,
                    normalized_bounds=block.normalized_bounds,
                    desktop_bounds=block.desktop_bounds,
                    matched_text=block.text,
                )

    return None


def _has_valid_normalized_bounds(nb: Rect) -> bool:
    return (
        nb.width > 0.0
        and nb.height > 0.0
        and all(math.isfinite(v) for v in (nb.x, nb.y, nb.width, nb.height))
    )


def _clamp_normalized_box(nb: Rect) -> tuple[float, float, float, float]:
    left = min(1.0, max(0.0, nb.x))
    top = min(1.0, max(0.0, nb.y))
    right = min(1.0, max(left, nb.x + nb.width))
    bottom = min(1.0, max(top, nb.y + nb.height))
    return left, top, right, bottom


def rescale_ocr_blocks(
    ocr_blocks: Sequence[OcrBlock],
    *,
    target_geometry: FrameGeometry,
    source_geometry: FrameGeometry | None = None,
) -> tuple[OcrBlock, ...]:
    """Project each OCR block's pixel ``bounds`` into ``target_geometry.model_visible``.

    Prefers deriving pixel coordinates from top-left ``normalized_bounds`` so
    OCR boxes stay truthful whenever Python downscales a screenshot frame or
    reuses a cached frame at a different ``model_visible`` size. Falls back to
    proportional ``source_geometry -> target_geometry`` scaling if
    ``normalized_bounds`` is degenerate/zero. Always preserves
    ``normalized_bounds`` and ``desktop_bounds`` intact.
    """
    mv_w = target_geometry.model_visible.width
    mv_h = target_geometry.model_visible.height
    if mv_w < 1 or mv_h < 1 or not ocr_blocks:
        return tuple(ocr_blocks)

    src_w = source_geometry.model_visible.width if source_geometry is not None else 0
    src_h = source_geometry.model_visible.height if source_geometry is not None else 0
    can_scale_fallback = src_w > 0 and src_h > 0 and (src_w != mv_w or src_h != mv_h)

    projected: list[OcrBlock] = []
    for block in ocr_blocks:
        nb = block.normalized_bounds
        if _has_valid_normalized_bounds(nb):
            left, top, right, bottom = _clamp_normalized_box(nb)
            new_bounds = Rect(
                x=left * float(mv_w),
                y=top * float(mv_h),
                width=(right - left) * float(mv_w),
                height=(bottom - top) * float(mv_h),
            )
        elif can_scale_fallback:
            sx = float(mv_w) / float(src_w)
            sy = float(mv_h) / float(src_h)
            b = block.bounds
            new_bounds = Rect(
                x=b.x * sx,
                y=b.y * sy,
                width=b.width * sx,
                height=b.height * sy,
            )
        else:
            new_bounds = block.bounds

        if new_bounds != block.bounds:
            projected.append(block.model_copy(update={"bounds": new_bounds}))
        else:
            projected.append(block)
    return tuple(projected)


def match_ocr_target(
    target_description: str,
    ocr_blocks: Sequence[OcrBlock],
    *,
    frame_geometry: FrameGeometry,
    min_confidence: float = 0.75,
    ocr_latency_ms: float | None = None,
) -> VisualGroundingResult | None:
    """Match ``target_description`` deterministically against on-device Vision OCR blocks.

    Returns a calibrated :class:`VisualGroundingResult` with ``mode="vision_ocr"``
    and ``cost_usd=0.0`` when a block (or adjacent same-row phrase) matches at or
    above ``min_confidence``, or ``None`` otherwise (never hallucinating coordinates).
    """
    if not target_description or not target_description.strip() or not ocr_blocks:
        return None
    if not math.isfinite(min_confidence):
        return None
    threshold = min(1.0, max(0.0, float(min_confidence)))

    candidates = _extract_query_candidates(target_description)
    if not candidates:
        return None

    mv_w = frame_geometry.model_visible.width
    mv_h = frame_geometry.model_visible.height
    if mv_w < 1 or mv_h < 1:
        return None

    # Project OCR block bounds into ``frame_geometry.model_visible`` via
    # ``normalized_bounds`` up front so row-grouping, tie-breaking, and final
    # ``frame_point`` stay resolution-independent even after frame downscaling.
    projected_blocks = rescale_ocr_blocks(ocr_blocks, target_geometry=frame_geometry)

    best: _OcrCandidateMatch | None = None

    def _consider(match: _OcrCandidateMatch | None) -> None:
        nonlocal best
        if match is None:
            return
        if best is None or match.sort_key > best.sort_key:
            best = match

    # Score single-block matches across all query candidates.
    for query, is_raw in candidates:
        q_tokens = _tokenize(query)
        for block in projected_blocks:
            _consider(_score_single_block(query, q_tokens, is_raw=is_raw, block=block))

    # Tier 2: Exact phrase spanning adjacent same-row blocks (e.g. "Select" + "all").
    if best is None or best.tier_rank < 4:
        phrases = _build_same_row_phrases(projected_blocks, mv_width=mv_w)
        if phrases:
            for query, is_raw in candidates:
                for (
                    joined_norm,
                    conf,
                    bounds,
                    norm_bounds,
                    desktop_bounds,
                    joined_raw,
                ) in phrases:
                    if joined_norm == query and math.isfinite(conf) and conf > 0.0:
                        score = 0.98
                        _consider(
                            _OcrCandidateMatch(
                                tier="adjacent_row_exact",
                                tier_rank=3,
                                is_raw_query=is_raw,
                                match_score=score,
                                vision_confidence=conf,
                                combined_confidence=score * conf,
                                bounds=bounds,
                                normalized_bounds=norm_bounds,
                                desktop_bounds=desktop_bounds,
                                matched_text=joined_raw,
                            )
                        )

    if best is None:
        return None

    present_confidence = round(min(1.0, max(0.0, best.combined_confidence)), 4)
    if present_confidence < threshold:
        return None

    nb = best.normalized_bounds
    if _has_valid_normalized_bounds(nb):
        left, top, right, bottom = _clamp_normalized_box(nb)
        # Derive frame-local ClickAction center directly from normalized_bounds *
        # model_visible so coordinates stay exact regardless of source resolution.
        cx = ((left + right) / 2.0) * float(mv_w)
        cy = ((top + bottom) / 2.0) * float(mv_h)
    else:
        cx = best.bounds.x + best.bounds.width / 2.0
        cy = best.bounds.y + best.bounds.height / 2.0
        if not (math.isfinite(cx) and math.isfinite(cy)):
            return None
        left = min(1.0, max(0.0, best.bounds.x / float(mv_w)))
        top = min(1.0, max(0.0, best.bounds.y / float(mv_h)))
        right = min(1.0, max(left, (best.bounds.x + best.bounds.width) / float(mv_w)))
        bottom = min(1.0, max(top, (best.bounds.y + best.bounds.height) / float(mv_h)))

    if not (math.isfinite(cx) and math.isfinite(cy)):
        return None
    frame_point = (
        min(mv_w - 1, max(0, int(round(cx)))),
        min(mv_h - 1, max(0, int(round(cy)))),
    )
    normalized_box = NormalizedBox(top=top, bottom=bottom, left=left, right=right)

    screen_point: tuple[int, int] | None
    screen_box: Rect | None
    if best.desktop_bounds is not None:
        db = best.desktop_bounds
        screen_box = Rect(
            x=round(db.x, 2),
            y=round(db.y, 2),
            width=round(db.width, 2),
            height=round(db.height, 2),
        )
        screen_point = (
            int(round(db.x + db.width / 2.0)),
            int(round(db.y + db.height / 2.0)),
        )
    else:
        screen_point, screen_box = map_normalized_box(
            normalized_box,
            frame_geometry=frame_geometry,
        )

    latency_ms = (
        max(0, int(round(ocr_latency_ms)))
        if (ocr_latency_ms is not None and math.isfinite(ocr_latency_ms))
        else 0
    )
    return VisualGroundingResult(
        found=True,
        present_confidence=present_confidence,
        box_confidence=round(min(1.0, max(0.0, best.vision_confidence)), 4),
        normalized_box=normalized_box,
        frame_point=frame_point,
        screen_point=screen_point,
        screen_box=screen_box,
        vendor="apple_vision",
        model="VNRecognizeTextRequest",
        mode="vision_ocr",
        latency_ms=latency_ms,
        cost_usd=0.0,
        extra_answers={"matched_text": best.matched_text, "match_tier": best.tier},
    )


def format_ocr_blocks(
    ocr_blocks: Sequence[OcrBlock],
    *,
    max_blocks: int = 80,
    latency_ms: float | None = None,
    frame_geometry: FrameGeometry | None = None,
) -> str:
    """Format Vision OCR blocks into a compact, LLM-readable coordinate listing."""
    blocks = (
        rescale_ocr_blocks(ocr_blocks, target_geometry=frame_geometry)
        if frame_geometry is not None
        else ocr_blocks
    )
    total = len(blocks)
    latency_suffix = (
        f", {latency_ms:.1f}ms" if (latency_ms is not None and math.isfinite(latency_ms)) else ""
    )
    header = f"OCR blocks ({total} found{latency_suffix}):"
    if total == 0:
        return header
    limit = max(1, int(max_blocks))
    lines = [header]
    for block in blocks[:limit]:
        safe_text = _WHITESPACE_RE.sub(" ", block.text).strip().replace('"', '\\"')
        b = block.bounds
        cx = int(round(b.x + b.width / 2.0))
        cy = int(round(b.y + b.height / 2.0))
        lines.append(
            f'  - "{safe_text}" @ ({b.x:.0f},{b.y:.0f} {b.width:.0f}x{b.height:.0f}) '
            f"center=({cx},{cy}) conf={block.confidence:.2f}"
        )
    if total > limit:
        lines.append(f"  ... (+{total - limit} more OCR blocks)")
    return "\n".join(lines)


__all__ = ["format_ocr_blocks", "match_ocr_target", "rescale_ocr_blocks"]
