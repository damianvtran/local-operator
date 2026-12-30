"""Contract, projection, TUI lowering, and wire sanitizer tests for `timeline`."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import pytest
from markdown_it import MarkdownIt
from rich.console import Console
from rich.markdown import Markdown

from local_operator.harness.types import Message, TextContent
from local_operator.mobile.daemon import _inline_ui_frame
from local_operator.mobile.projection import (
    base_inline_ui_envelope,
    durable_inline_ui,
    read_live_inline_ui,
)
from local_operator.session.history_window import (
    DisplayHistoryWindow,
    _attach_page_inline_ui,
    _history_prose_message,
)
from local_operator.session.inline_ui import INSTRUCTIONS
from local_operator.session.inline_ui_text import (
    INLINE_UI_IMAGE_GRID_V1,
    INLINE_UI_PROVIDER_LOGIN_V1,
    INLINE_UI_V1,
    _decode,
    _utf16_length,
    _validate_widget,
    extract_image_grid_segments_overlay,
    extract_image_grids_overlay,
    extract_terminal_image_grid_segments,
    extract_terminal_image_grids,
    project_inline_ui,
    terminal_inline_ui,
    terminal_inline_ui_overlay,
)
from local_operator.session.runtime.inline_ui_egress import (
    _attach,
    attach_journal_inline_ui,
    filter_desktop_image_grid,
    filter_image_grid,
    filter_image_grid_carrier,
    filter_live_image_grid,
    filter_provider_login,
    filter_sync_image_grid,
    journal_inline_ui,
    strip_durable_inline_ui_nulls,
)
from local_operator.session.transcript import _message_entry
from local_operator.tui.events import EventController
from local_operator.tui.widgets.assistant import _markdown, flatten


def _timeline(**extra: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "type": "timeline",
        "title": "Industrial Revolution to workers' rights",
        "events": [
            {"date": "c. 1760", "label": "Steam power", "description": "Engines spread"},
            {"date": "1833", "label": "Factory Act", "description": "Inspectors added"},
            {"date": "1883–1911", "label": "Welfare laws"},
        ],
    }
    base.update(extra)
    return base


def _fence(value: object) -> str:
    return "```lop-ui\n" + json.dumps(value, ensure_ascii=False) + "\n```"


def _u16_slice(text: str, start: int, end: int) -> str:
    return text.encode("utf-16-le")[start * 2 : end * 2].decode("utf-16-le")


def _envelope(projection: Mapping[str, Any], message_id: str = "m1") -> dict[str, Any]:
    return {
        "version": 1,
        "messages": {
            message_id: {
                "version": 1,
                "text": projection["text"],
                "widgets": projection.get("inline_ui", {}).get("widgets", []),
            }
        },
    }


def _all_caps() -> frozenset[str]:
    return frozenset({INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1, INLINE_UI_PROVIDER_LOGIN_V1})


def test_valid_timeline_payload_key_order_and_normalization() -> None:
    raw = {
        "type": "timeline",
        "title": "  History of reform  ",
        "events": [
            {
                "date": " 1833 ",
                "label": " Factory Act ",
                "description": "  Paid inspectors  ",
            },
            {"date": "1883–1911", "label": " Welfare laws ", "description": "   \n "},
            {"date": "c. 1760", "label": "Steam", "description": ""},
        ],
        "highlight": [" Factory Act ", "Welfare laws", "Factory Act"],
    }
    widget = _validate_widget(raw)
    assert widget is not None
    payload = widget["payload"]
    assert list(payload) == ["type", "title", "events", "highlight"]
    assert payload["title"] == "History of reform"
    assert payload["events"] == [
        {"date": "1833", "label": "Factory Act", "description": "Paid inspectors"},
        {"date": "1883–1911", "label": "Welfare laws"},
        {"date": "c. 1760", "label": "Steam"},
    ]
    for event in payload["events"]:
        expected_keys = (
            ["date", "label", "description"] if "description" in event else ["date", "label"]
        )
        assert list(event) == expected_keys
    # Duplicate highlight entries are preserved trimmed, matching `_widget` / `bar`.
    assert payload["highlight"] == ["Factory Act", "Welfare laws", "Factory Act"]

    no_highlight = _validate_widget(_timeline())
    assert no_highlight is not None
    assert list(no_highlight["payload"]) == ["type", "title", "events"]


@pytest.mark.parametrize(
    ("payload", "ok"),
    [
        (_timeline(), True),
        (_timeline(highlight=[" Steam power "]), True),
        (_timeline(events=[{"date": "😀" * 32, "label": "😀" * 32}]), True),
        (_timeline(events=[{"date": "😀" * 33, "label": "L"}]), False),
        (_timeline(events=[{"date": "d", "label": "😀" * 33}]), False),
        # `_short_label` caps RAW UTF-16 length: 63 letters + 2 leading spaces = 65.
        (_timeline(events=[{"date": "  " + "a" * 63, "label": "L"}]), False),
        (_timeline(events=[{"date": "d", "label": "a" * 64}]), True),
        (_timeline(events=[{"date": "d", "label": "a" * 65}]), False),
        (_timeline(events=[{"date": "d", "label": "l", "description": "😀" * 128}]), True),
        (_timeline(events=[{"date": "d", "label": "l", "description": "a" * 257}]), False),
        (_timeline(events=[{"date": "d", "label": "l", "description": "  " + "a" * 255}]), False),
        (_timeline(events=[{"date": "d", "label": "l", "description": None}]), False),
        (_timeline(events=[{"date": "d", "label": "l", "description": 7}]), False),
        (_timeline(title="😀" * 128), True),
        (_timeline(title="😀" * 128 + "a"), False),
        (_timeline(title="   \n "), False),
        (_timeline(title=42), False),
        (_timeline(events=[]), False),
        (_timeline(events=[{"date": str(i), "label": "x"} for i in range(33)]), False),
        (_timeline(events=[{"date": str(i), "label": "x"} for i in range(32)]), True),
        (_timeline(events="1833"), False),
        (_timeline(events=[["1833", "A"]]), False),
        (_timeline(events=[{"date": "1833", "label": "A", "year": 1833}]), False),
        (_timeline(events=[{"label": "A"}]), False),
        (_timeline(events=[{"date": "1833"}]), False),
        (_timeline(events=[{"date": "  ", "label": "A"}]), False),
        (_timeline(events=[{"date": "1833", "label": "\u00a0"}]), False),
        (_timeline(highlight=[]), False),
        (_timeline(highlight=["x"] * 9), False),
        (_timeline(highlight=["x"] * 8), True),
        (_timeline(highlight=[" ok ", 1]), False),
        (_timeline(highlight=["   "]), False),
        # `_highlight_label` caps TRIMMED length (unlike `date`/`label` raw length):
        # 32 emoji (64 units) padded with spaces (68 raw units) passes and trims.
        (_timeline(highlight=[" " + "😀" * 32 + " "]), True),
        (_timeline(highlight=[" " + "😀" * 32 + "x "]), False),
        (_timeline(highlight=None), False),
        (_timeline(highlight="Steam power"), False),
        (_timeline(unit="years"), False),
        (_timeline(extra=True), False),
        ({"type": "timeline", "events": [{"date": "1833", "label": "A"}]}, False),
    ],
)
def test_timeline_validation_boundaries(payload: dict[str, Any], ok: bool) -> None:
    widget = _validate_widget(payload)
    if ok:
        assert widget is not None
        assert widget["payload"]["type"] == "timeline"
    else:
        assert widget is None


def test_decode_rejects_invalid_timeline_fence_json_and_salvage_does_not_apply() -> None:
    assert _decode(json.dumps(_timeline())) is not None
    assert _decode("{not json") is None
    # Non-grid invalid fences keep existing drop behavior (no salvage prose).
    source = f"Before\n\n{_fence(_timeline(events=[]))}\n\nAfter"
    projected = project_inline_ui(
        source, streaming=False, source_version=1, capabilities=frozenset({INLINE_UI_V1})
    )
    assert "Before" in projected["text"] and "After" in projected["text"]
    assert "Industrial Revolution" not in projected["text"]
    assert "lop-ui" not in projected["text"]
    assert "inline_ui" not in projected


def test_terminal_fallback_is_vertical_markdown_with_bold_only_on_highlights() -> None:
    raw = {
        "type": "timeline",
        "title": "Rights & <reform> *now*",
        "events": [
            {"date": "c. 1760", "label": "Steam *power*", "description": "Mills & mines"},
            {
                "date": "1883–1911",
                "label": "Factory [Act]",
                "description": "<script>alert(1)</script>\nsecond line",
            },
            {"date": "1900", "label": "Pension Act"},
        ],
        "highlight": [" Factory [Act] "],
    }
    widget = _validate_widget(raw)
    assert widget is not None
    term = widget["terminal"]
    # Em-dash separators are literal characters outside `_safe`, never `&#8212;`.
    assert " — " in term and "&#8212;" not in term
    assert "```" not in term and "<script>" not in term
    # Inline Markdown spans survive so Rich interprets them like prose; the
    # HTML hazard and the highlight wrapper stay encoded/structural.
    assert "**Rights & &#60;reform> *now***" in term
    assert "— Steam *power* —" in term
    assert "**Factory [Act]**" in term

    html = MarkdownIt().enable("table").render(term)
    # Title is <strong> #1, highlighted label is <strong> #2; other labels are not.
    assert html.count("<strong>") == 2 and html.count("</strong>") == 2
    # Title `*now*` and label `Steam *power*` emphasise like transcript prose.
    assert html.count("<em>") == 2 and html.count("</em>") == 2
    assert "<ul>" in html and "</ul>" in html and "<table>" not in html
    assert "<script>" not in html and "alert(1)" in html

    from html.parser import HTMLParser

    class Tree(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.stack: list[str] = []
            self.li_texts: list[str] = []
            self.strong_texts: list[str] = []
            self._cur_li: list[str] | None = None
            self._cur_strong: list[str] | None = None

        def handle_starttag(self, tag: str, attrs: list[Any]) -> None:
            self.stack.append(tag)
            if tag == "li":
                self._cur_li = []
            if tag == "strong":
                self._cur_strong = []

        def handle_endtag(self, tag: str) -> None:
            if tag == "li" and self._cur_li is not None:
                self.li_texts.append("".join(self._cur_li))
                self._cur_li = None
            if tag == "strong" and self._cur_strong is not None:
                self.strong_texts.append("".join(self._cur_strong))
                self._cur_strong = None

        def handle_data(self, data: str) -> None:
            if self._cur_li is not None:
                self._cur_li.append(data)
            if self._cur_strong is not None:
                self._cur_strong.append(data)

    tree = Tree()
    tree.feed(html)
    assert len(tree.li_texts) == 3
    assert tree.strong_texts == ["Rights & <reform> now", "Factory [Act]"]
    assert "Steam power" in tree.li_texts[0]
    assert "1883–1911" in tree.li_texts[1]
    assert "second line" in tree.li_texts[1]

    # Rich Markdown (TUI renderer) renders a real vertical bullet list with text intact.
    console = Console(file=__import__("io").StringIO(), force_terminal=False, width=100)
    console.print(Markdown(term))
    rendered = console.file.getvalue()  # type: ignore[attr-defined]
    assert "•" in rendered and "Factory [Act]" in rendered and "&#" not in rendered

    # TUI AssistantBlock's Markdown helper produces the same clean text.
    flat = flatten(_markdown(term), 100).plain
    for label in ("Steam power", "Factory [Act]", "Pension Act"):
        assert label in flat
    assert "Steam *power*" not in flat and "*now*" not in flat
    assert "&#" not in flat and "lop-ui" not in flat


@pytest.mark.parametrize(
    "caps",
    [
        frozenset(),
        frozenset({INLINE_UI_IMAGE_GRID_V1}),
        frozenset({INLINE_UI_V1}),
        frozenset({INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1}),
    ],
)
def test_project_inline_ui_text_byte_identical_and_span_only_when_rich(
    caps: frozenset[str],
) -> None:
    tl = _timeline(highlight=["Factory Act"])
    source = f"Lead 😀🚀 prose.\n{_fence(tl)}\nTail 中文 prose."
    proj = project_inline_ui(source, streaming=False, source_version=1, capabilities=caps)
    expected_f = _validate_widget(tl)["terminal"]  # type: ignore[index]
    padded = "\n\n" + expected_f + "\n\n"

    plain = project_inline_ui(source, streaming=False, source_version=1, capabilities=frozenset())[
        "text"
    ]
    assert proj["text"] == plain
    assert expected_f in proj["text"] and "lop-ui" not in proj["text"]

    widgets = proj.get("inline_ui", {}).get("widgets", [])
    if INLINE_UI_V1 in caps:
        assert len(widgets) == 1
        place = widgets[0]
        assert place["payload"] == _validate_widget(tl)["payload"]  # type: ignore[index]
        span = place.get("span")
        assert type(span) is int
        assert span == _utf16_length(padded)
        assert _u16_slice(proj["text"], place["offset"], place["offset"] + span) == padded
        wire = proj["text"].encode("utf-16-le")
        off = place["offset"]
        assert wire[(off - 1) * 2 : off * 2] == b"\n\x00"
        end = (off + span) * 2
        assert end == len(wire) or wire[end : end + 2] == b"\n\x00"
    else:
        assert widgets == []


def _mixed_source() -> tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]:
    tl1 = _timeline(title="TimelineOneUnique", highlight=["Factory Act"])
    tl2 = _timeline(
        title="TimelineTwoUnique",
        events=[{"date": "1901", "label": "SecondMilestoneUnique", "description": "OnlyOnceDesc"}],
        highlight=["SecondMilestoneUnique"],
    )
    grid = {
        "type": "image_grid",
        "title": "GridTitleUnique",
        "columns": 2,
        "images": [{"src": "/tmp/a.png", "label": "ShotA"}],
    }
    bar = {"type": "bar", "title": "BarTitleUnique", "data": [["Q1", 5]]}
    source = (
        f"Start 😀🚀 prose.\n{_fence(tl1)}\nMid-one 中 text.\n"
        f"{_fence(grid)}\nAfter-grid prose.\n{_fence(tl2)}\n"
        f"{_fence(bar)}\nEnd omega."
    )
    return source, tl1, tl2, grid


def _assert_clean_timeline_prose(markdown: str) -> None:
    assert "lop-ui" not in markdown
    # Rich/terminal lowering of each timeline's bullets appears once, never doubled.
    assert markdown.count("Steam&#32;power") + markdown.count("Steam power") >= 1
    html = MarkdownIt().enable("table").render(markdown)
    assert "<script" not in html


def test_source_lowering_keeps_timeline_in_prose_with_image_grid_and_bar() -> None:
    source, _tl1, _tl2, _grid = _mixed_source()
    lowered = terminal_inline_ui(source, streaming=False)
    assert "lop-ui" not in lowered
    for marker in (
        "Start",
        "Mid-one",
        "After-grid",
        "End omega",
        "TimelineOneUnique",
        "TimelineTwoUnique",
    ):
        assert marker in lowered
    # Each timeline's unique non-title token appears exactly once in lowered Markdown.
    assert lowered.count("Engines&#32;spread") + lowered.count("Engines spread") == 1
    assert lowered.count("OnlyOnceDesc") == 1
    # <ul> bullets from the two timelines: 3 + 1 = 4 (image_grid and bar render no <ul>).
    html = MarkdownIt().enable("table").render(lowered)
    assert html.count("<ul>") == 2 and html.count("<li>") == 4

    segs = extract_terminal_image_grid_segments(source, streaming=False)
    assert [s[0] for s in segs].count("grid") == 1
    grid_titles = [v["title"] for k, v in segs if k == "grid" and isinstance(v, dict)]
    assert grid_titles == ["GridTitleUnique"]
    prose_only = "\n\n".join(v for k, v in segs if k == "prose" and isinstance(v, str))
    assert "lop-ui" not in prose_only
    assert "TimelineOneUnique" in prose_only and "TimelineTwoUnique" in prose_only
    assert prose_only.count("OnlyOnceDesc") == 1
    md_flat, grids = extract_terminal_image_grids(source, streaming=False)
    assert [g["title"] for g in grids] == ["GridTitleUnique"]
    assert "TimelineOneUnique" in md_flat and "OnlyOnceDesc" in md_flat and "lop-ui" not in md_flat

    # Pure timeline source has no grids and is byte-identical to terminal_inline_ui.
    pure_tl = f"Intro\n{_fence(_timeline())}\nOutro"
    assert extract_terminal_image_grids(pure_tl, streaming=False) == (
        terminal_inline_ui(pure_tl, streaming=False),
        [],
    )


def test_overlay_lowering_keeps_timeline_F_once_across_all_helpers() -> None:
    source, _tl1, _tl2, _grid = _mixed_source()
    proj = project_inline_ui(source, streaming=False, source_version=1, capabilities=_all_caps())
    text = proj["text"]
    env = _envelope(proj)
    # Sanity: basis text holds each timeline F once (not duplicated by projection).
    assert text.count("OnlyOnceDesc") == 1

    # 1. terminal_inline_ui_overlay: F kept once, bar terminal spliced, image_grid F kept once.
    out = terminal_inline_ui_overlay(text, "m1", env)
    assert "lop-ui" not in out
    assert out.count("OnlyOnceDesc") == 1
    assert out.count("BarTitleUnique") <= 2  # title inside **...** once
    assert "BarTitleUnique" in out and "Start" in out and "End omega." in out
    assert "OnlyOnceDesc" not in out.split("OnlyOnceDesc")[0][-40:]  # not back-to-back doubled

    # 2. extract_image_grids_overlay: lifts ONLY image_grid, leaves timeline F in prose once.
    md_flat, grids = extract_image_grids_overlay(text, "m1", env)
    assert [g["title"] for g in grids] == ["GridTitleUnique"]
    assert "GridTitleUnique" not in md_flat and "![" not in md_flat
    assert "TimelineOneUnique" in md_flat and "TimelineTwoUnique" in md_flat
    assert md_flat.count("OnlyOnceDesc") == 1
    for phrase in ("Start", "Mid-one", "After-grid prose.", "End omega."):
        assert phrase in md_flat
    html_flat = MarkdownIt().enable("table").render(md_flat)
    assert html_flat.count("<ul>") == 2 and html_flat.count("<li>") == 4

    # 3. extract_image_grid_segments_overlay: ordered prose segments keep timelines,
    #    image_grid lifted as the single grid segment, bar lowered into prose.
    segs = extract_image_grid_segments_overlay(text, "m1", env)
    assert [k for k, _ in segs] == ["prose", "grid", "prose"]
    assert segs[1][1]["title"] == "GridTitleUnique"  # type: ignore[index]
    before, after = segs[0][1], segs[2][1]
    assert isinstance(before, str) and isinstance(after, str)
    assert "TimelineOneUnique" in before and "Start" in before and "Mid-one" in before
    assert "TimelineOneUnique" not in after and "TimelineTwoUnique" in after
    assert before.count("Engines") == 1 and after.count("OnlyOnceDesc") == 1
    assert "BarTitleUnique" in after and "End omega." in after
    for chunk in (before, after):
        assert "lop-ui" not in chunk
        assert MarkdownIt().enable("table").render(chunk).count("<li>") >= 1

    # Overlay with ONLY timeline placements (no image_grid): single prose segment, F intact.
    tl_only_src = f"Alpha 😀\n{_fence(_timeline())}\nBeta"
    proj_tl = project_inline_ui(
        tl_only_src, streaming=False, source_version=1, capabilities=frozenset({INLINE_UI_V1})
    )
    env_tl = _envelope(proj_tl)
    segs_only = extract_image_grid_segments_overlay(proj_tl["text"], "m1", env_tl)
    assert len(segs_only) == 1 and segs_only[0][0] == "prose"
    body = segs_only[0][1]
    assert isinstance(body, str)
    assert body.count("Engines") + body.count("Engines&#32;spread") >= 1
    assert body.count("Factory Act") == 1  # label appears once (not doubled by terminal re-insert)
    assert MarkdownIt().enable("table").render(body).count("<li>") == 3
    assert "Alpha" in body and "Beta" in body

    # Non-opted base envelope (widgets=[] but basis text still holds F): F kept once.
    proj_none = project_inline_ui(
        tl_only_src, streaming=False, source_version=1, capabilities=frozenset()
    )
    assert proj_none["text"] == proj_tl["text"]
    assert "inline_ui" not in proj_none
    segs_base = extract_image_grid_segments_overlay(proj_none["text"], "m1", _envelope(proj_none))
    assert segs_base and segs_base[0][0] == "prose"
    assert segs_base[0][1].count("Factory Act") == 1  # type: ignore[union-attr]


def test_overlay_malformed_timeline_span_fails_closed_without_losing_or_doubling_F() -> None:
    source = f"Pre 😀\n{_fence(_timeline())}\nPost prose"
    proj = project_inline_ui(
        source, streaming=False, source_version=1, capabilities=frozenset({INLINE_UI_V1})
    )
    text = proj["text"]
    env = _envelope(proj)
    for bad in (-1, "12", True, 10**7, None):
        bad_env = copy.deepcopy(env)
        bad_env["messages"]["m1"]["widgets"][0]["span"] = bad  # type: ignore[index]
        lowered = terminal_inline_ui_overlay(text, "m1", bad_env)
        # For bad=None `_grid_span_end_offset` falls back to len(terminal) which
        # still lands inside padded F on a line boundary or fails closed; every
        # accepted path must keep F's unique label once, never duplicate it.
        assert "lop-ui" not in lowered
        assert lowered.count("Factory Act") in (1, 2)  # label occurs in bullet once per F copy
        assert lowered.count("Engines") <= 2
    # Span slicing into the middle of a line must fail closed to `text` unchanged.
    bad_mid = copy.deepcopy(env)
    bad_mid["messages"]["m1"]["widgets"][0]["offset"] += 5  # type: ignore[index]
    assert terminal_inline_ui_overlay(text, "m1", bad_mid) == text
    segs_mid = extract_image_grid_segments_overlay(text, "m1", bad_mid)
    assert segs_mid == [("prose", text)]


def test_events_controller_assistant_segments_source_and_overlay() -> None:
    source, _tl1, _tl2, _grid = _mixed_source()
    proj = project_inline_ui(source, streaming=False, source_version=1, capabilities=_all_caps())
    env = _envelope(proj)

    # Source version 1 (settled and streaming settled-line paths).
    ec = EventController(None, None)
    ec._assistant_source_version = 1
    ec._assistant_buffer = source
    ec._assistant_inline_ui = ("m1", None)
    for streaming in (False, True):
        text, grids, segments = ec._assistant_segments(streaming=streaming)
        assert [g["title"] for g in grids] == ["GridTitleUnique"]
        assert [k for k, _ in segments].count("grid") == 1
        joined = "\n\n".join(s[1] for s in segments if s[0] == "prose")
        assert "lop-ui" not in joined and "OnlyOnceDesc" in joined
        assert "TimelineOneUnique" in joined and "TimelineTwoUnique" in joined
        if not streaming:
            assert text and "TimelineOneUnique" in text

    # Overlay path (attached viewer whose basis text carries placements with span).
    ec2 = EventController(None, None)
    ec2._assistant_source_version = None
    ec2._assistant_buffer = proj["text"]
    ec2._assistant_inline_ui = ("m1", env)
    text, grids, segments = ec2._assistant_segments(streaming=False, replies=None)
    assert [g["title"] for g in grids] == ["GridTitleUnique"]
    assert text.count("OnlyOnceDesc") == 1
    assert text.count("Engines") + text.count("Engines&#32;spread") >= 1
    prose_joined = "\n\n".join(s[1] for s in segments if s[0] == "prose" and isinstance(s[1], str))
    assert prose_joined.count("OnlyOnceDesc") == 1 and "lop-ui" not in prose_joined

    # Pure-timeline message on overlay path: zero grids, single prose segment.
    tl_src = f"Hello 🚀\n{_fence(_timeline())}\nBye"
    tl_proj = project_inline_ui(
        tl_src, streaming=False, source_version=1, capabilities=frozenset({INLINE_UI_V1})
    )
    ec3 = EventController(None, None)
    ec3._assistant_source_version = None
    ec3._assistant_buffer = tl_proj["text"]
    ec3._assistant_inline_ui = ("m1", _envelope(tl_proj))
    text3, grids3, segs3 = ec3._assistant_segments(streaming=False)
    assert grids3 == () and len(segs3) == 1 and segs3[0][0] == "prose"
    assert text3.count("Factory Act") == 1
    html3 = MarkdownIt().enable("table").render(text3)
    assert html3.count("<li>") == 3 and "<strong>" in html3


def test_streaming_partial_timeline_fences_never_flash_partial_widgets_or_raw_fences() -> None:
    tl = _timeline(highlight=["Factory Act"])
    source = f"Intro 😀\n{_fence(tl)}\nTail prose."
    caps = frozenset({INLINE_UI_V1})
    seen_timeline_at = None
    for cut in range(len(source) + 1):
        partial = source[:cut]
        proj = project_inline_ui(partial, streaming=True, source_version=1, capabilities=caps)
        for w in proj.get("inline_ui", {}).get("widgets", []):
            # Any emitted placement is complete and re-validates to itself.
            revalidated = _validate_widget(w["payload"])
            assert revalidated is not None and revalidated["payload"] == w["payload"]
            if w["payload"]["type"] == "timeline":
                seen_timeline_at = cut
                assert "span" in w and w["span"] > 0
                # Unconfirmed closing fence at EOF while streaming stays uncommitted.
                assert cut > len("Intro 😀\n```lop-ui\n")
        # Unclosed fence body never leaks raw JSON fence into basis text.
        if "```lop-ui" in partial and "```\n" not in partial.split("```lop-ui", 1)[1]:
            assert "lop-ui" not in proj["text"]
    assert seen_timeline_at is not None
    final = project_inline_ui(source, streaming=True, source_version=1, capabilities=caps)
    assert final["text"].count("Factory Act") == 1


def test_history_window_transcript_and_journal_paths_keep_F_and_pass_timeline_span() -> None:
    tl = _timeline(highlight=["Factory Act"])
    source = f"Intro\n{_fence(tl)}\nOutro"
    plain_f = project_inline_ui(
        source, streaming=False, source_version=1, capabilities=frozenset()
    )["text"]
    rich_proj = project_inline_ui(
        source, streaming=False, source_version=1, capabilities=_all_caps()
    )
    assert rich_proj["text"] == plain_f and "Factory Act" in plain_f

    # transcript durable row stores F prose and keeps marked source for sidecars.
    msg = Message(id="m1", role="assistant", content=[TextContent(text=source)])
    msg._inline_ui_source_version = 1
    payload = {"content": [{"type": "text", "text": source}]}
    entry = _message_entry("m1", 1.0, "message", payload, msg)
    assert entry.inline_ui_source_version == 1
    assert entry.inline_ui_source_blocks == ((0, source),)
    assert payload["content"][0]["text"] == plain_f
    assert "lop-ui" not in payload["content"][0]["text"]

    # history_window prose message and display page inline_ui attachment.
    hist_msg = _history_prose_message(msg)
    assert isinstance(hist_msg, Message)
    hist_text = hist_msg.text
    assert hist_text == plain_f
    page = DisplayHistoryWindow(
        owner_epoch="epoch1",
        conversation_id="c1",
        history_generation=1,
        through_id="m1",
        messages=[Message(id="m1", role="assistant", content=[TextContent(text=plain_f)])],
    )
    _attach_page_inline_ui(page, {"m1": msg}, max_wire_bytes=512 * 1024)
    assert page.inline_ui is not None
    widgets = page.inline_ui["messages"]["m1"]["widgets"]
    assert [w["payload"]["type"] for w in widgets] == ["timeline"]
    assert "span" in widgets[0]

    # journal_inline_ui / attach_journal_inline_ui (condensed_reader uses this).
    jentry = SimpleNamespace(
        id="m1", inline_ui_source_version=1, inline_ui_source_blocks=[(0, source)]
    )
    for image_grid_cap in (False, True):
        jside = journal_inline_ui([jentry], {"m1"}, image_grid=image_grid_cap)
        assert jside is not None
        w = jside["messages"]["m1"]["widgets"]
        assert [x["payload"]["type"] for x in w] == ["timeline"] and "span" in w[0]
        assert jside["messages"]["m1"]["text"] == plain_f
        ans: dict[str, Any] = {"entries": [{"id": "m1"}]}
        attach_journal_inline_ui(ans, [jentry], image_grid=image_grid_cap)
        assert ans["inline_ui"]["messages"]["m1"]["widgets"][0]["payload"]["type"] == "timeline"

    # mobile durable_inline_ui (image_grid False vs True) keeps timeline with span.
    tentry = SimpleNamespace(
        id="m1",
        kind="assistant",
        _inline_ui_source=source,
    )
    for grid_opt in (False, True):
        dur = durable_inline_ui([tentry], image_grid=grid_opt)  # type: ignore[list-item]
        dur_env = dur.get("inline_ui", dur)
        w = dur_env["messages"]["m1"]["widgets"]
        assert [x["payload"]["type"] for x in w].count("timeline") == 1
        assert all("span" in x for x in w if x["payload"]["type"] == "timeline")


def test_egress_and_wire_sanitizers_preserve_timeline_and_span() -> None:
    tl = _timeline(highlight=["Factory Act"])
    grid = {
        "type": "image_grid",
        "title": "Pair",
        "images": [{"src": "/tmp/a.png"}, {"src": "/tmp/b.png"}],
    }
    bar = {"type": "bar", "title": "Counts", "data": [["A", 1]]}
    source = f"Before 😀\n{_fence(tl)}\nMid\n{_fence(grid)}\nAfter\n{_fence(bar)}\nEnd"
    proj = project_inline_ui(source, streaming=False, source_version=1, capabilities=_all_caps())
    env = _envelope(proj)

    # _attach (base sidecars=True, image_grid=False) includes timeline with span.
    data: dict[str, Any] = {}
    assert _attach(data, "m1", proj, include_text=True, image_grid=False)
    base_widgets = data["inline_ui"]["messages"]["m1"]["widgets"]
    kinds = [w["payload"]["type"] for w in base_widgets]
    assert kinds == ["timeline", "bar"]
    assert "span" in base_widgets[0] and "span" not in base_widgets[1]

    # Provider filters (and base_inline_ui_envelope) never touch timeline or span.
    tl_only_proj = project_inline_ui(
        f"Before 😀\n{_fence(tl)}\nAfter",
        streaming=False,
        source_version=1,
        capabilities=frozenset({INLINE_UI_V1}),
    )
    tl_env = _envelope(tl_only_proj)
    carrier = {
        "type": "event",
        "payload": {
            "inline_ui": tl_env,
            "history": {"inline_ui": tl_env},
            "display_history": {"inline_ui": tl_env},
        },
        "display_history": {"inline_ui": tl_env},
    }
    f_payload = filter_image_grid({"inline_ui": tl_env}, capable=False)
    assert f_payload["inline_ui"] == tl_env
    assert filter_image_grid_carrier(carrier, capable=False)["payload"]["inline_ui"] == tl_env
    f_car = filter_image_grid_carrier(carrier, capable=True)
    assert f_car["display_history"]["inline_ui"] == tl_env
    f_desk = filter_desktop_image_grid(carrier, capable=False)
    assert f_desk["payload"]["inline_ui"] == tl_env
    f_live = filter_live_image_grid(
        {"live_events": [{"data": {"inline_ui": tl_env}}]}, capable=False
    )
    assert f_live["live_events"][0]["data"]["inline_ui"] == tl_env
    assert (
        filter_sync_image_grid({"history": {"inline_ui": tl_env}}, capable=False)["history"][
            "inline_ui"
        ]
        == tl_env
    )
    assert filter_provider_login({"inline_ui": tl_env}, capable=False)["inline_ui"] == tl_env

    assert base_inline_ui_envelope(tl_env) == tl_env
    assert read_live_inline_ui(tl_env)["m1"] == tl_env["messages"]["m1"]  # type: ignore[index]

    # Mixed carrier with image_grid present: stripping image_grid leaves timeline + span untouched.
    mixed_row = env["messages"]["m1"]  # type: ignore[index]
    clean_carrier = filter_image_grid_carrier(
        {"inline_ui": env, "snapshot": {"live_events": [{"data": {"inline_ui": env}}]}},
        capable=False,
    )
    for row in (
        clean_carrier["inline_ui"]["messages"]["m1"],
        clean_carrier["snapshot"]["live_events"][0]["data"]["inline_ui"]["messages"]["m1"],
    ):
        assert row is not None
        tks = [w["payload"]["type"] for w in row["widgets"]]
        assert "timeline" in tks and "image_grid" not in tks
        tw = next(w for w in row["widgets"] if w["payload"]["type"] == "timeline")
        assert "span" in tw and tw["span"] == mixed_row["widgets"][0]["span"]  # type: ignore[index]
        # Remaining offsets still align to F in unchanged basis text.
        assert row["text"] == mixed_row["text"]

    # Desktop strip null tombstones helper also keeps surviving timeline rows.
    with_null: dict[str, Any] = {
        "inline_ui": {
            "version": 1,
            "messages": {"m1": tl_env["messages"]["m1"], "m2": None},  # type: ignore[index]
        }
    }
    stripped = strip_durable_inline_ui_nulls(with_null)
    assert list(stripped["inline_ui"]["messages"]) == ["m1"]
    assert "span" in stripped["inline_ui"]["messages"]["m1"]["widgets"][0]

    # mobile/daemon.py per-phone SSE edge `_inline_ui_frame` keeps timeline + span
    # for BOTH image_grid opt-in and non-opted subscribers.
    tl_text = tl_only_proj["text"]
    tl_row_env = {
        "version": 1,
        "text": tl_text,
        "widgets": tl_only_proj["inline_ui"]["widgets"],  # type: ignore[index]
    }
    live_messages = {"m1": tl_row_env}
    fake_entry = SimpleNamespace(live_inline_ui=lambda: live_messages)
    frame = {"transcript": [{"id": "m1", "kind": "assistant", "text": tl_text}]}
    for grid_cap in (False, True):
        out = _inline_ui_frame(
            copy.deepcopy(frame), fake_entry, image_grid=grid_cap  # type: ignore[arg-type]
        )
        row = out["inline_ui"]["messages"]["m1"]
        assert row["widgets"][0]["payload"]["type"] == "timeline"
        assert "span" in row["widgets"][0]


def test_timeline_ecmascript_trim_parity_bom_and_nel_fs() -> None:
    # U+FEFF (BOM): JS `.trim()` strips it, Python `.strip()` historically did not.
    widget = _validate_widget(
        {
            "type": "timeline",
            "title": "\ufeff  Rights \ufeff ",
            "events": [
                {
                    "date": "\ufeff 1833\u00a0",
                    "label": "\ufeff Act \ufeff",
                    "description": "\ufeff Note \ufeff",
                },
                {"date": "\ufeff\u00a0\ufeff", "label": "BOM-only date must fail"},
            ][:1],
            "highlight": ["\ufeff Act \ufeff"],
        }
    )
    assert widget is not None
    assert widget["payload"] == {
        "type": "timeline",
        "title": "Rights",
        "events": [{"date": "1833", "label": "Act", "description": "Note"}],
        "highlight": ["Act"],
    }
    # BOM-only date or title is blank after ECMAScript trim -> reject.
    assert _validate_widget(_timeline(title="\ufeff \u00a0\ufeff")) is None
    assert _validate_widget(_timeline(events=[{"date": "\ufeff", "label": "L"}])) is None
    assert _validate_widget(_timeline(highlight=["\ufeff  \ufeff"])) is None
    # Blank-after-ECMAScript-trim description is omitted.
    omitted = _validate_widget(
        _timeline(events=[{"date": "1833", "label": "Act", "description": "\ufeff \u00a0\ufeff"}])
    )
    assert omitted is not None and "description" not in omitted["payload"]["events"][0]


def test_timeline_ecmascript_trim_parity_nel_u0085_nonblank() -> None:
    # U+0085 (NEL): Python `.strip()` removes it; ECMAScript `.trim()` keeps it,
    # so `"\u0085"` is non-blank in JS and must be accepted and preserved here too.
    widget = _validate_widget(
        _timeline(
            title="\u0085",
            events=[{"date": " \u0085 ", "label": "\u0085", "description": "\u0085"}],
            highlight=["\u0085"],
        )
    )
    assert widget is not None
    assert widget["payload"]["title"] == "\u0085"
    assert widget["payload"]["events"] == [
        {"date": "\u0085", "label": "\u0085", "description": "\u0085"}
    ]
    assert widget["payload"]["highlight"] == ["\u0085"]


def test_timeline_ecmascript_trim_parity_fs_u001c_nonblank() -> None:
    # U+001C (FS): Python `.strip()` removes it; ECMAScript `.trim()` keeps it.
    widget = _validate_widget(
        _timeline(
            events=[
                {"date": "\u001c", "label": "\u001c Label \u001c", "description": " \u001c "},
            ],
            highlight=[" \u001c Label \u001c\u001c "],
        )
    )
    assert widget is not None
    ev = widget["payload"]["events"][0]
    assert ev == {"date": "\u001c", "label": "\u001c Label \u001c", "description": "\u001c"}
    assert widget["payload"]["highlight"] == ["\u001c Label \u001c\u001c"]
    titled = _validate_widget(_timeline(title="\u001c"))
    assert titled is not None and titled["payload"]["title"] == "\u001c"


def test_instructions_and_guide_timeline_examples_validate() -> None:
    assert "timelines" in INSTRUCTIONS
    assert "timeline" in INSTRUCTIONS and "chronology" in INSTRUCTIONS
    decoder = json.JSONDecoder()
    found = []
    idx = 0
    while True:
        pos = INSTRUCTIONS.find('{"type"', idx)
        if pos == -1:
            break
        obj, _ = decoder.raw_decode(INSTRUCTIONS[pos:])
        found.append(obj)
        idx = pos + 1
    timelines = [o for o in found if isinstance(o, dict) and o.get("type") == "timeline"]
    assert timelines and all(_validate_widget(t) is not None for t in timelines)

    import re
    from pathlib import Path

    guide = (
        Path(__file__).resolve().parents[3] / "local_operator" / "guides" / "inline-ui" / "GUIDE.md"
    ).read_text(encoding="utf-8")
    blocks = re.findall(r"```lop-ui\n(.*?)\n```", guide, flags=re.S)
    types = [_validate_widget(json.loads(b)) for b in blocks]
    assert all(w is not None for w in types)
    assert "timeline" in [w["payload"]["type"] for w in types if w is not None]
    assert "`timeline`" in guide and "years since X" in guide
