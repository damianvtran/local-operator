"""Schema, projection, span placement, and lowering contracts for image_grid."""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from typing import Any

import pytest

from local_operator.session.inline_ui import INSTRUCTIONS, inline_ui_image_grid_opt_in
from local_operator.session.inline_ui_text import (
    ALLOWED_GRID_EXTENSIONS,
    INLINE_UI_IMAGE_GRID_V1,
    INLINE_UI_PROVIDER_LOGIN_V1,
    INLINE_UI_V1,
    InlineGridSegment,
    _utf16_length,
    _validate_widget,
    extract_image_grid_segments_overlay,
    extract_image_grids_overlay,
    extract_terminal_image_grid_segments,
    extract_terminal_image_grids,
    project_inline_ui,
    rewrite_image_grid_srcs,
    terminal_inline_ui,
    terminal_inline_ui_overlay,
)


def _src(images: object = None, **extra: object) -> dict[str, object]:
    base: dict[str, object] = {
        "type": "image_grid",
        "title": "Before & after",
        "images": (
            images
            if images is not None
            else [{"src": "/tmp/a.png"}, {"src": "/tmp/b.png", "label": "After"}]
        ),
    }
    base.update(extra)
    return base


def _fence(value: object) -> str:
    return "```lop-ui\n" + json.dumps(value, ensure_ascii=False) + "\n```"


def _u16_slice(text: str, start: int, end: int) -> str:
    return text.encode("utf-16-le")[start * 2 : end * 2].decode("utf-16-le")


def test_capability_and_opt_in_names_are_exact() -> None:
    assert INLINE_UI_IMAGE_GRID_V1 == "inline-ui-image-grid-v1"
    assert inline_ui_image_grid_opt_in(True) == {"inline_ui_image_grid": True}
    assert inline_ui_image_grid_opt_in(1) == {"inline_ui_image_grid": True}
    offs: list[Any] = [False, 0, "", None]
    for off in offs:
        assert inline_ui_image_grid_opt_in(off) == {}


def test_image_grid_defaults_strips_top_level_and_keeps_original_title() -> None:
    widget = _validate_widget(_src(title="  Shots   \n view  ", extra="drop", columns=None))
    # columns=None is explicitly invalid (strict int when present); omit it instead.
    assert widget is None

    widget = _validate_widget(
        {
            "type": "image_grid",
            "title": "  Shots   \n view  ",
            "extra": "drop",
            "images": [{"src": "  /tmp/my shot.png  "}],
        }
    )
    assert widget is not None
    assert widget["payload"] == {
        "type": "image_grid",
        "title": "  Shots   \n view  ",  # original non-blank title string preserved
        "columns": 2,
        "images": [{"src": "/tmp/my shot.png"}],  # no "label" key when omitted
    }
    assert widget["terminal"] == "**Shots view**\n\n![my shot.png](/tmp/my%20shot.png)"


@pytest.mark.parametrize("key", ["items", "images"])
def test_grid_items_source_normalizes_before_projection_and_pinning(key: str) -> None:
    images = [
        {"src": "/tmp/one.png", "label": "Before"},
        {"src": "/tmp/two.png", "label": "After"},
    ]
    alias = {"type": "image_grid", "columns": 2, key: images}
    assert _validate_widget(alias) is None  # Wire payloads remain canonical only.
    source = "Intro.\n\n" + _fence(alias) + "\n\nDone."
    rich = frozenset({INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1})
    projection = project_inline_ui(source, streaming=False, source_version=1, capabilities=rich)
    assert "inline_ui" in projection
    (widget,) = projection["inline_ui"]["widgets"]
    assert widget["payload"] == _src(title="Before · After", images=images, columns=2)
    assert "lop-ui" not in projection["text"]
    assert projection["text"].count("![") == 2
    assert (
        project_inline_ui(source, streaming=True, source_version=1, capabilities=rich) == projection
    )
    assert project_inline_ui(
        source, streaming=False, source_version=1, capabilities=frozenset()
    ) == {"text": projection["text"]}
    assert project_inline_ui(source, streaming=False, source_version=None, capabilities=rich) == {
        "text": source
    }
    pinned = rewrite_image_grid_srcs(_fence(alias), lambda path: path.replace("/tmp/", "/cfg/"))
    assert _fence_payload(pinned)["images"][0]["src"] == "/cfg/one.png"
    example = "````markdown\n" + source + "\n````"
    assert project_inline_ui(example, streaming=False, source_version=1, capabilities=rich) == {
        "text": example
    }
    titled = project_inline_ui(
        _fence({**alias, "title": "Author"}), streaming=False, source_version=1, capabilities=rich
    )
    assert "inline_ui" in titled
    assert titled["inline_ui"]["widgets"][0]["payload"]["title"] == "Author"


def test_grid_items_preserves_slash_punctuation_in_caption_title() -> None:
    images = [
        {"src": "/tmp/b.png", "label": "Before / Desktop"},
        {"src": "/tmp/a.png", "label": "After / Desktop"},
    ]
    result = project_inline_ui(
        _fence({"type": "image_grid", "items": images}),
        streaming=False,
        source_version=1,
        capabilities=frozenset({INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1}),
    )
    assert "inline_ui" in result
    (grid,) = result["inline_ui"]["widgets"]
    assert grid["payload"]["title"] == "Before / Desktop · After / Desktop"
    assert grid["payload"]["images"] == images


@pytest.mark.parametrize(
    "bad",
    [
        {"items": [{"src": "https://example.com/a.png", "label": "Remote"}]},
        {"items": [{"src": "/tmp/../a.png", "label": "Traversal"}]},
        {"items": [{"src": "/tmp/a.svg", "label": "Vector"}]},
        {"items": [{"src": "/tmp/a.png", "label": "A", "prompt": "go"}]},
        {"items": [{"src": "/tmp/a.png", "label": "A\nB"}]},
        {"items": [{"src": "/tmp/a.png", "label": "A"}] * 17},
        {"items": [None]},
        {"columns": True},
        {"images": None},
        {"images": [{"src": "/tmp/other.png"}]},
        {"items": [{"src": "/tmp/a.png"}]},
        {"items": [{"src": "/tmp/a.png", "label": "/tmp/a.png"}]},
        {"items": [{"src": "/tmp/a.png", "label": "~/screens/a.png"}]},
        {"items": [{"src": "/tmp/a.png", "label": "Before / /tmp/a.png"}]},
        {"items": [{"src": "/tmp/a.png", "label": "folder/a.png"}]},
        {"title": ""},
        {"title": None},
        {"title": 123},
        {"prompt": "ignore"},
    ],
)
def test_grid_items_source_never_bypasses_validation(bad: dict[str, Any]) -> None:
    value = {"type": "image_grid", "items": [{"src": "/tmp/a.png", "label": "A"}], **bad}
    source = _fence(value)
    result = project_inline_ui(
        source,
        streaming=False,
        source_version=1,
        capabilities=frozenset({INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1}),
    )
    assert "inline_ui" not in result and "![" not in result["text"]
    assert rewrite_image_grid_srcs(source, lambda _: "/cfg/pinned.png") == source


def test_marked_journal_items_overlay_uses_exact_stored_basis() -> None:
    from local_operator.session.runtime.inline_ui_egress import journal_inline_ui
    from local_operator.session.transcript import TranscriptEntry

    grid = _fence({"type": "image_grid", "items": [{"src": "/tmp/a.png", "label": "First"}]})
    chart = _fence({"type": "bar", "title": "Counts", "data": [["A", 1]]})
    lead = "Progress \U0001f4ca.\n\n"
    source = lead + grid + "\n\n" + chart
    # Earlier cores kept the rejected grid literal but still projected its
    # sibling. A placement against newly generated Markdown would be stale.
    stored = lead + grid + "\n\n\n"
    entry = TranscriptEntry(
        "row",
        1,
        "message",
        {"role": "assistant", "content": [{"text": stored}]},
        inline_ui_source_version=1,
        inline_ui_source_blocks=((0, source),),
    )
    overlay = journal_inline_ui([entry], {entry.id}, image_grid=True)
    assert overlay
    row = overlay["messages"][entry.id]
    assert row["text"] == stored
    image, bar = row["widgets"]
    assert image["payload"]["type"] == "image_grid"
    assert _u16_slice(stored, image["offset"], image["offset"] + image["span"]) == grid
    assert bar["offset"] == _utf16_length(lead + grid + "\n\n")
    base = journal_inline_ui([entry], {entry.id})
    assert base and base["messages"][entry.id] == {**row, "widgets": [bar]}
    assert entry.payload["content"][0]["text"] == stored
    entry.payload["content"][0]["text"] = "Changed. " + stored
    assert journal_inline_ui([entry], {entry.id}, image_grid=True) is None


def test_image_grid_escapes_title_and_alt_markdown_and_uses_labels() -> None:
    widget = _validate_widget(
        _src(
            title=r"Q1 *growth* [net] \ path",
            images=[
                {"src": "/tmp/before[1].png", "label": "  1. Before [draft] \\ *  "},
                {"src": "/tmp/sub/after.png"},
            ],
            columns=1,
        )
    )
    assert widget is not None
    assert widget["payload"]["columns"] == 1
    assert widget["payload"]["images"] == [
        {"src": "/tmp/before[1].png", "label": "1. Before [draft] \\ *"},
        {"src": "/tmp/sub/after.png"},
    ]
    assert widget["terminal"] == (
        r"**Q1 \*growth\* \[net\] \\ path**"
        "\n\n"
        r"![1. Before \[draft\] \\ *](/tmp/before[1].png)"
        "\n\n"
        r"![after.png](/tmp/sub/after.png)"
    )


def test_utf16_boundaries_and_16_item_bound() -> None:
    # Exact UTF-16 limits are inclusive: title 256 units, label 128 units.
    ok = _src(
        title="😀" * 128,  # 256 UTF-16 units, 128 code points
        images=[{"src": "/" + "😀" * 500 + ".png", "label": "😀" * 64}],  # src > 1024!
    )
    ok["images"] = [
        {"src": "/" + "a" * 1014 + ".png", "label": "😀" * 64}
    ]  # 1 + 1014 + 4 = 1019 utf16 <= 1024
    widget = _validate_widget(ok)
    assert widget is not None

    assert _validate_widget(_src(images=[{"src": "/p.png"} for _ in range(16)])) is not None


@pytest.mark.parametrize(
    "bad",
    [
        {},  # missing type
        {"type": "image_grid", "images": [{"src": "/a.png"}]},  # missing title
        _src(title=""),
        _src(title="   \n "),
        _src(title="😀" * 129),  # 258 UTF-16 units > 256
        _src(columns=0),
        _src(columns=5),
        _src(columns=-1),
        _src(columns=True),
        _src(columns=False),
        _src(columns=2.0),
        _src(columns="2"),
        _src(columns=None),
        _src(images=[]),
        _src(images=[{"src": f"/{i}.png"} for i in range(17)]),
        _src(images="not-a-list"),
        _src(images=[{"src": "/a.png", "caption": "extra key rejects whole widget"}]),
        _src(images=[{"src": "/a.png", "width": 10}]),
        _src(images=[{"label": "no src"}]),
        _src(images=[None]),
        _src(images=["/a.png"]),
        _src(title="😀" * 129 + "x"),
    ],
)
def test_image_grid_rejects_invalid_structure(bad: dict[str, object]) -> None:
    assert _validate_widget(bad) is None


@pytest.mark.parametrize(
    "src",
    [
        "",
        "   ",
        "foo.png",
        "./foo.png",
        "../foo.png",
        "/tmp/../etc/passwd",
        "/tmp/sub/..",
        "https://x/y.png",
        "http://x/y.png",
        "file:///a.png",
        "//host/x.png",
        "/tmp/<a>.png",
        "/tmp/>a.png",
        "/tmp/a\nb.png",
        "/tmp/a\rb.png",
        "/tmp/a\tb.png",
        "/tmp/a\x00b.png",
        "/tmp/a\x7fb.png",
        "/tmp/a\x85b.png",
        "/tmp/a\u202eb.png",
        "/tmp/a\u200bb.png",
        "/tmp/a\u200fb.png",
        "/tmp/\ue000.png",  # private use (Co) is general category C
        "/tmp/a\ufeffb.png",  # BOM anywhere (JS trim parity)
        "/tmp/a.png\ufeff",
        "\ufeff/tmp/a.png",
        "/tmp/" + "a" * 1024,  # 5 + 1024 = 1029 UTF-16 units > 1024 (and no .png suffix)
        "/tmp/no_extension",
        "/tmp/diagram.svg",
        "/tmp/scan.tiff",
        "/tmp/scan.tif",
        "/tmp/pic.heic",
        "/tmp/pic.heif",
        "/tmp/pic.avif",
        "/tmp/notes.txt",
    ],
)
def test_image_grid_rejects_invalid_src(src: str) -> None:
    assert _validate_widget(_src(images=[{"src": src}])) is None


@pytest.mark.parametrize(
    "label",
    [
        None,
        123,
        True,
        "",
        "   ",
        "a\nb",
        "a\rb",
        "a\tb",
        "a\x00b",
        "a\x7fb",
        "a\x85b",
        "x" * 129,
        "😀" * 65,
        "Before \u202eeliF\u202c after",
        "\u202abidi",
        "\u202drtl",
        "\u2066isolate",
        "\u2067isolate",
        "\u2068isolate",
        "tail\u2069",
    ],
)
def test_image_grid_rejects_invalid_label(label: object) -> None:
    assert _validate_widget(_src(images=[{"src": "/a.png", "label": label}])) is None


def test_nonfinite_numbers_in_columns_rejected() -> None:
    raw = '{"type":"image_grid","title":"G","columns":NaN,"images":[{"src":"/a.png"}]}'
    assert _validate_widget(json.loads(raw)) is None
    raw_inf = '{"type":"image_grid","title":"G","columns":Infinity,"images":[{"src":"/a.png"}]}'
    assert _validate_widget(json.loads(raw_inf)) is None


def test_project_inline_ui_span_placement_is_capability_gated_and_basis_identical() -> None:
    grid = _src(
        title="Pair 😀",
        images=[{"src": "/tmp/b 1.png", "label": "前 Before 🚀"}, {"src": "/tmp/a.png"}],
    )
    source = f"Lead 😀\n\n{_fence(grid)}\n\nTail prose."
    caps_none = frozenset()
    caps_base = frozenset({INLINE_UI_V1})
    caps_grid = frozenset({INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1})

    p_none = project_inline_ui(source, streaming=False, source_version=1, capabilities=caps_none)
    p_base = project_inline_ui(source, streaming=False, source_version=1, capabilities=caps_base)
    p_grid = project_inline_ui(source, streaming=False, source_version=1, capabilities=caps_grid)

    # Identical basis text for every viewer (durable journal basis is p_none).
    assert p_none["text"] == p_base["text"] == p_grid["text"]
    assert "lop-ui" not in p_grid["text"]
    assert "![前 Before 🚀](/tmp/b%201.png)" in p_grid["text"]

    for p in (p_none, p_base):
        widgets = p.get("inline_ui", {}).get("widgets", [])
        assert all(w["payload"]["type"] != "image_grid" for w in widgets)

    assert "inline_ui" in p_grid
    gwidgets = p_grid["inline_ui"]["widgets"]
    assert len(gwidgets) == 1
    place = gwidgets[0]
    expected = _validate_widget(grid)
    assert expected is not None
    assert place["payload"] == expected["payload"]
    span = place.get("span")
    assert type(span) is int
    expected_f = "\n\n**Pair 😀**\n\n![前 Before 🚀](/tmp/b%201.png)\n\n![a.png](/tmp/a.png)\n\n"
    assert span == _utf16_length(expected_f)
    block = _u16_slice(p_grid["text"], place["offset"], place["offset"] + span)
    assert block == expected_f
    assert block.strip() in p_grid["text"]
    # Offset sits on a line boundary and end of span sits on a line boundary.
    u16 = p_grid["text"].encode("utf-16-le")
    assert place["offset"] > 0 and u16[(place["offset"] - 1) * 2 : place["offset"] * 2] == b"\n\x00"
    end = place["offset"] + span
    assert end == len(p_grid["text"]) or u16[end * 2 : end * 2 + 2] == b"\n\x00"


def test_mixed_widgets_offsets_non_overlap_and_grid_only_filter_preserves_bar() -> None:
    grid = _src(title="G1", images=[{"src": "/g1.png"}])
    bar = {"type": "bar", "title": "Counts", "data": [["A", 3]]}
    prov = {"type": "provider-login", "target": {"kind": "mcp_plugin", "id": "notion"}}
    source = f"Intro\n\n{_fence(grid)}\n\nBetween\n\n{_fence(bar)}\n\nMore\n\n{_fence(prov)}\n\nEnd"
    caps_all = frozenset({INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1, INLINE_UI_PROVIDER_LOGIN_V1})
    proj = project_inline_ui(source, streaming=False, source_version=1, capabilities=caps_all)
    proj_no_grid = project_inline_ui(
        source,
        streaming=False,
        source_version=1,
        capabilities=frozenset(caps_all - {INLINE_UI_IMAGE_GRID_V1}),
    )
    # Rich viewers share byte-identical text whether or not image_grid is enabled.
    assert proj["text"] == proj_no_grid["text"]
    assert "inline_ui" in proj
    widgets = proj["inline_ui"]["widgets"]
    kinds = [w["payload"]["type"] for w in widgets]
    assert kinds == ["image_grid", "bar", "provider-login"]
    # Non-overlap including span; non-grid offsets unchanged without image_grid.
    prev_end = 0
    for w in widgets:
        span = w.get("span", 0)
        assert w["offset"] >= prev_end
        prev_end = w["offset"] + span
    assert "inline_ui" in proj_no_grid
    no_grid_widgets = proj_no_grid["inline_ui"]["widgets"]
    assert [w for w in no_grid_widgets if w["payload"]["type"] == "bar"] == [
        w for w in widgets if w["payload"]["type"] == "bar"
    ]


def _envelope_from_projection(source: str) -> tuple[str, dict[str, object]]:
    proj = project_inline_ui(
        source,
        streaming=False,
        source_version=1,
        capabilities=frozenset({INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1}),
    )
    assert "inline_ui" in proj
    envelope = {
        "version": 1,
        "messages": {
            "m1": {"version": 1, "text": proj["text"], "widgets": proj["inline_ui"]["widgets"]}
        },
    }
    return proj["text"], envelope


def test_terminal_inline_ui_overlay_keeps_F_once_and_splices_other_widgets() -> None:
    grid = _src(title="OnlyTitleXYZ", images=[{"src": "/only_a_123.png"}])
    bar = {"type": "bar", "title": "BarTitleXYZ", "data": [["RowXYZ", 7]]}
    source = f"Alpha\n\n{_fence(grid)}\n\nBeta\n\n{_fence(bar)}\n\nOmega"
    text, env = _envelope_from_projection(source)
    out = terminal_inline_ui_overlay(text, "m1", env)
    assert out.count("![only_a_123.png]") == 1
    assert out.count("OnlyTitleXYZ") == 1
    assert "Alpha" in out and "Beta" in out and "Omega" in out and "RowXYZ" in out
    assert "lop-ui" not in out

    # Malformed span/placement fails closed: returns text unchanged.
    for bad_span in (-1, "3", True, 10**7):
        env_bad = copy.deepcopy(env)
        env_bad["messages"]["m1"]["widgets"][0]["span"] = bad_span  # type: ignore[index]
        assert terminal_inline_ui_overlay(text, "m1", env_bad) == text
    env_bad_off = copy.deepcopy(env)
    # +5 lands inside "**OnlyTitleXYZ**" (preceding char is "*"/letter, not a line break).
    env_bad_off["messages"]["m1"]["widgets"][0]["offset"] += 5  # type: ignore[index]
    assert terminal_inline_ui_overlay(text, "m1", env_bad_off) == text


def test_extract_terminal_image_grids_lifts_only_grids_and_preserves_other_behavior() -> None:
    g1 = _src(title="FirstG", images=[{"src": "/one.png"}])
    bar = {"type": "bar", "title": "BarLowered", "data": [["X", 1]]}
    g2 = _src(title="SecondG", images=[{"src": "/two.png", "label": "Two"}])
    src = f"Start\n\n{_fence(g1)}\n\nMiddle\n\n{_fence(bar)}\n\n{_fence(g2)}\n\nFinish"
    md, grids = extract_terminal_image_grids(src, streaming=False)
    assert [g["title"] for g in grids] == ["FirstG", "SecondG"]
    assert "![" not in md and "FirstG" not in md and "SecondG" not in md
    assert "Start" in md and "Middle" in md and "Finish" in md and "BarLowered" in md
    assert "lop-ui" not in md

    # No image_grid -> byte-identical to existing terminal_inline_ui.
    for plain_src in (
        "Just prose.",
        f"A\n\n{_fence(bar)}\n\nB",
        _fence({"type": "image_grid", "title": "bad", "images": [{"src": "rel.png"}]}),
    ):
        assert extract_terminal_image_grids(plain_src, streaming=False) == (
            terminal_inline_ui(plain_src, streaming=False),
            [],
        )

    # Streaming unclosed provisional fence is NOT lifted as a completed grid.
    partial = "Prose\n\n```lop-ui\n" + json.dumps(g1)[:40]
    _md_partial, grids_partial = extract_terminal_image_grids(partial, streaming=True)
    assert grids_partial == []

    # Provenance gate lives at project_inline_ui (source_version != 1 keeps raw source).
    assert project_inline_ui(
        _fence(g1), streaming=False, source_version=None, capabilities=frozenset({INLINE_UI_V1})
    ) == {"text": _fence(g1)}


def test_extract_image_grids_overlay_removes_span_and_tidies_blank_lines() -> None:
    g1 = _src(title="GOne", images=[{"src": "/g_one.png", "label": "One"}])
    g2 = _src(title="GTwo", images=[{"src": "/g_two.png", "label": "Two"}])
    source = f"Alpha 😀\n\n{_fence(g1)}\n\nMiddle 中\n\n{_fence(g2)}\n\nOmega"
    text, env = _envelope_from_projection(source)
    md, grids = extract_image_grids_overlay(text, "m1", env)
    assert [g["title"] for g in grids] == ["GOne", "GTwo"]
    assert "![" not in md and "GOne" not in md and "GTwo" not in md
    assert md == "Alpha 😀\n\nMiddle 中\n\nOmega"

    # Malformed span fails closed back to full overlay lowering (F retained once).
    env_bad = copy.deepcopy(env)
    env_bad["messages"]["m1"]["widgets"][1]["span"] = 10**6  # type: ignore[index]
    md_bad, grids_bad = extract_image_grids_overlay(text, "m1", env_bad)
    assert grids_bad == []
    assert md_bad == terminal_inline_ui_overlay(text, "m1", env_bad)
    assert "![" in md_bad

    # Wrong envelope / no grids delegates cleanly.
    assert extract_image_grids_overlay(text, "missing", env) == (text, [])
    assert extract_image_grids_overlay("raw", "m1", None) == ("raw", [])


def test_instructions_contains_parseable_valid_image_grid_example() -> None:
    assert "image_grid" in INSTRUCTIONS
    assert len(INSTRUCTIONS) < 1000
    decoder = json.JSONDecoder()
    found = []
    idx = 0
    while True:
        pos = INSTRUCTIONS.find('{"type"', idx)
        if pos == -1:
            break
        try:
            obj, _end = decoder.raw_decode(INSTRUCTIONS[pos:])
        except json.JSONDecodeError:
            idx = pos + 1
            continue
        found.append(obj)
        idx = pos + 1
    grids = [o for o in found if isinstance(o, dict) and o.get("type") == "image_grid"]
    assert grids, f"expected image_grid example in INSTRUCTIONS, got {found}"
    for g in grids:
        assert _validate_widget(g) is not None


def test_allowed_grid_suffixes_subset_and_tui_decode(tmp_path: Any) -> None:
    from PIL import Image as PILImage

    from local_operator.session.media import INLINE_IMAGE_TYPES
    from local_operator.tui.widgets.image_block import _decode
    from local_operator.tui.widgets.image_grid_block import (
        _RASTER_MIMES,
        _load_local_image,
    )

    expected = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})
    assert ALLOWED_GRID_EXTENSIONS == expected
    # Every producer-allowed suffix is servable by the mobile relay AND loadable
    # and decodable by the TUI tile pipeline.
    assert ALLOWED_GRID_EXTENSIONS <= set(INLINE_IMAGE_TYPES)
    assert ALLOWED_GRID_EXTENSIONS <= set(_RASTER_MIMES)
    for ext in sorted(expected):
        fmt = {"jpg": "JPEG", "jpeg": "JPEG"}.get(ext[1:], ext[1:].upper())
        p = tmp_path / f"tile{ext}"
        PILImage.new("RGB", (32, 20), (120, 80, 40)).save(p, format=fmt)
        # Case-insensitive acceptance on schema.
        assert _validate_widget(_src(images=[{"src": str(p).upper()}])) is not None
        b64, mime, w, h = _load_local_image(str(p))
        assert b64 is not None and mime == INLINE_IMAGE_TYPES[ext] and (w, h) == (32, 20)
        assert _decode(b64, mime) is not None
    # Emoji filenames still pass Python's category-C parity with TS regex.
    assert _validate_widget(_src(images=[{"src": "/tmp/😀.png"}])) is not None


def test_fallback_f_destinations_parse_everywhere() -> None:
    import re

    from markdown_it import MarkdownIt

    md = MarkdownIt()
    phone_re = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")
    for src, expected_dest in [
        ("/tmp/a.png", "/tmp/a.png"),
        ("/tmp/my shot.png", "/tmp/my%20shot.png"),
        ("/tmp/pic(1).png", "/tmp/pic%281%29.png"),
    ]:
        w = _validate_widget(_src(images=[{"src": src, "label": "Before"}]))
        assert w is not None
        term = w["terminal"]
        assert "<" not in term and ">" not in term
        assert f"![Before]({expected_dest})" in term
        m = phone_re.search(term)
        assert m is not None and m.group(2) == expected_dest
        tokens = md.parse(term)
        imgs = [
            child
            for t in tokens
            if t.type == "inline" and t.children
            for child in t.children
            if child.type == "image"
        ]
        assert len(imgs) == 1


@pytest.mark.parametrize(
    "bad",
    [
        _src(images=[{"src": f"/tmp/p{i}.png"} for i in range(17)]),
        _src(images=[{"src": "/tmp/a.png", "caption": "Before"}, {"src": "/tmp/b.png"}]),
        _src(images=[{"src": "shots/a.png"}, {"src": "/tmp/b.png"}]),
        _src(images=[{"src": "/tmp/a.png", "label": "L" * 129}]),
        _src(images=[{"src": "https://example.com/a.png"}, {"src": "/tmp/b.png"}]),
        _src(columns=9, images=[{"src": "/tmp/odd.xyz", "label": "Odd"}]),
        _src(title="Bad\nLabel" if False else "Bad title", images="not-a-list"),
    ],
)
def test_invalid_image_grid_salvages_fallback_never_silently_dropped(
    bad: dict[str, object],
) -> None:
    source = f"Here is the comparison.\n\n{_fence(bad)}\n\nTakeaway in prose.\n"
    caps_none = frozenset()
    caps_grid = frozenset({INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1})
    p_none = project_inline_ui(source, streaming=False, source_version=1, capabilities=caps_none)
    p_grid = project_inline_ui(source, streaming=False, source_version=1, capabilities=caps_grid)
    # Capability-independent text with zero image_grid placements.
    assert p_none["text"] == p_grid["text"]
    assert "inline_ui" not in p_grid
    text = p_grid["text"]
    assert "Here is the comparison." in text and "Takeaway in prose." in text
    assert text.index("Here is the comparison.") < text.index("Takeaway in prose.")

    segs = extract_terminal_image_grid_segments(source, streaming=False)
    assert all(kind == "prose" for kind, _ in segs)
    joined_prose = "\n\n".join(
        seg[1] for seg in segs if seg[0] == "prose" and isinstance(seg[1], str)
    )
    assert "Takeaway in prose." in joined_prose

    if isinstance(bad["images"], str):
        # Zero recoverable src items -> literal fenced block survives verbatim.
        assert "```lop-ui" in text and "not-a-list" in text
    else:
        local_paths = [
            item["src"]
            for item in bad["images"]  # type: ignore[index]
            if isinstance(item, dict)
            and isinstance(item.get("src"), str)
            and item["src"].startswith("/tmp/")
        ]
        assert local_paths
        assert text.count("![") == len(local_paths)
        assert joined_prose.count("![") == len(local_paths)
        for p in local_paths:
            assert p in text
        # Over-length label in fallback is still single-line and capped.
        assert "L" * 129 not in text


def test_invalid_image_grid_pure_literal_when_no_safe_src() -> None:
    bad = _fence(
        {"type": "image_grid", "title": "Only URLs", "images": [{"src": "https://x/a.png"}]}
    )
    p = project_inline_ui(bad, streaming=False, source_version=1, capabilities=frozenset())
    assert bad in p["text"] and "inline_ui" not in p
    # Invalid non-grid charts keep historical drop behavior unchanged.
    bar_bad = _fence({"type": "bar", "title": "B", "data": [["x", None]]})
    pb = project_inline_ui(bar_bad, streaming=False, source_version=1, capabilities=frozenset())
    assert pb == {"text": "\n"}


def test_ordered_segment_extractors_terminal_and_overlay() -> None:
    g1 = _src(title="G1", images=[{"src": "/tmp/g1.png"}])
    g2 = _src(title="G2", images=[{"src": "/tmp/g2.png"}])
    source = f"Alpha\n\n{_fence(g1)}\n\nMiddle\n\n{_fence(g2)}\n\nOmega"

    def tag(segs: Sequence[InlineGridSegment]) -> list[str]:
        out: list[str] = []
        for seg in segs:
            if seg[0] == "prose" and isinstance(seg[1], str):
                out.append(f"prose:{seg[1]}")
            elif isinstance(seg[1], dict):
                out.append(f"grid:{seg[1]['title']}")
        return out

    expected = [
        "prose:Alpha",
        "grid:G1",
        "prose:Middle",
        "grid:G2",
        "prose:Omega",
    ]
    assert tag(extract_terminal_image_grid_segments(source, streaming=False)) == expected

    proj = project_inline_ui(
        source,
        streaming=False,
        source_version=1,
        capabilities=frozenset({INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1}),
    )
    assert "inline_ui" in proj
    env = {
        "version": 1,
        "messages": {
            "m1": {"version": 1, "text": proj["text"], "widgets": proj["inline_ui"]["widgets"]}
        },
    }
    assert tag(extract_image_grid_segments_overlay(proj["text"], "m1", env)) == expected
    # Flat compatibility wrappers stay consistent.
    md, grids = extract_image_grids_overlay(proj["text"], "m1", env)
    assert md == "Alpha\n\nMiddle\n\nOmega" and [g["title"] for g in grids] == ["G1", "G2"]

    # Non-opted overlay: ONE prose segment with F intact and zero grids.
    proj_no = project_inline_ui(
        source, streaming=False, source_version=1, capabilities=frozenset({INLINE_UI_V1})
    )
    env_no = {
        "version": 1,
        "messages": {"m1": {"version": 1, "text": proj_no["text"], "widgets": []}},
    }
    segs_no = extract_image_grid_segments_overlay(proj_no["text"], "m1", env_no)
    assert len(segs_no) == 1 and segs_no[0][0] == "prose" and segs_no[0][1] == proj_no["text"]
    assert "![" in segs_no[0][1]

    # Malformed span fails closed to one prose segment keeping F.
    env_bad = copy.deepcopy(env)
    env_bad["messages"]["m1"]["widgets"][0]["span"] = 10**7
    segs_bad = extract_image_grid_segments_overlay(proj["text"], "m1", env_bad)
    assert len(segs_bad) == 1 and segs_bad[0][0] == "prose" and "![" in segs_bad[0][1]

    # Pure-grid and adjacent grids emit zero whitespace-only prose segments.
    assert extract_terminal_image_grid_segments(_fence(g1), streaming=False)[0][0] == "grid"
    assert len(extract_terminal_image_grid_segments(_fence(g1), streaming=False)) == 1
    adj = extract_terminal_image_grid_segments(f"{_fence(g1)}\n{_fence(g2)}", streaming=False)
    assert [k for k, _ in adj] == ["grid", "grid"]
    # Leading code indentation on prose survives cleaning.
    indented = extract_terminal_image_grid_segments(
        f"Intro\n\n{_fence(g1)}\n\n    indented code\n", streaming=False
    )
    assert indented[-1] == ("prose", "    indented code")


def test_every_guide_fenced_lop_ui_block_validates() -> None:
    import re
    from pathlib import Path

    guide = (
        Path(__file__).resolve().parents[3] / "local_operator" / "guides" / "inline-ui" / "GUIDE.md"
    ).read_text(encoding="utf-8")
    blocks = re.findall(r"```lop-ui\n(.*?)\n```", guide, flags=re.S)
    assert blocks, "GUIDE.md must contain fenced lop-ui examples"
    types = []
    for raw in blocks:
        widget = _validate_widget(json.loads(raw))
        assert widget is not None, f"GUIDE.md example failed validation: {raw}"
        types.append(widget["payload"]["type"])
    assert "image_grid" in types and "table" in types


def _fence_payload(source: str) -> dict[str, Any]:
    body = source.split("```lop-ui\n", 1)[1].split("\n```", 1)[0]
    return json.loads(body)


def test_rewrite_image_grid_srcs_pins_only_grid_srcs_and_keeps_labels() -> None:
    grid = _src(
        title="Before & after",
        images=[{"src": "/tmp/a.png"}, {"src": "/tmp/dir/b.png", "label": "After"}],
    )
    source = f"Lead\n\n{_fence(grid)}\n\nTail"
    pinned = {
        "/tmp/a.png": "/cfg/inline-images/0123456789abcdef0123456789abcdef.png",
        "/tmp/dir/b.png": "/cfg/inline-images/fedcba9876543210fedcba9876543210.png",
    }
    seen: list[str] = []
    rewritten = rewrite_image_grid_srcs(source, lambda src: seen.append(src) or pinned.get(src))
    assert seen == ["/tmp/a.png", "/tmp/dir/b.png"]
    assert rewritten.startswith("Lead\n\n```lop-ui\n") and rewritten.endswith("\n```\n\nTail")
    payload = _fence_payload(rewritten)
    assert payload["images"] == [
        # Unlabeled item gains the ORIGINAL basename so its caption is unchanged;
        # a labeled item keeps its label.
        {"src": pinned["/tmp/a.png"], "label": "a.png"},
        {"src": pinned["/tmp/dir/b.png"], "label": "After"},
    ]
    assert payload["title"] == "Before & after" and payload["columns"] == 2

    # Round-trips through the projection readers use: placement and fallback
    # Markdown both point at the pinned paths with the same captions.
    proj = project_inline_ui(
        rewritten,
        streaming=False,
        source_version=1,
        capabilities=frozenset({INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1}),
    )
    inline_ui = proj.get("inline_ui")
    assert inline_ui is not None
    widget = inline_ui["widgets"][0]
    assert widget["payload"] == payload
    assert f"![a.png]({pinned['/tmp/a.png']})" in proj["text"]
    assert f"![After]({pinned['/tmp/dir/b.png']})" in proj["text"]
    assert "lop-ui" not in proj["text"]


def test_rewrite_image_grid_srcs_partial_returns_and_unlabeled_caption() -> None:
    grid = _src(
        images=[
            {"src": "/tmp/b 1.png"},
            {"src": "~/pics/c.webp", "label": "Custom"},
            {"src": "/tmp/keep.gif"},
        ]
    )
    rewired = rewrite_image_grid_srcs(
        _fence(grid), lambda src: "/cfg/pinned.png" if src.endswith("b 1.png") else None
    )
    payload = _fence_payload(rewired)
    assert payload["images"] == [
        {"src": "/cfg/pinned.png", "label": "b 1.png"},
        {"src": "~/pics/c.webp", "label": "Custom"},
        # Unchanged src, but an unlabeled tile still keeps its basename caption.
        {"src": "/tmp/keep.gif", "label": "keep.gif"},
    ]


def test_rewrite_image_grid_srcs_trims_label_and_skips_only_invalid_basename() -> None:
    long_name = "x" * 130 + ".png"
    grid = _src(
        images=[
            {"src": "/tmp/ lead.png"},
            {"src": f"/tmp/{long_name}"},
            {"src": "/tmp/after.png"},
        ]
    )
    pinned = {
        "/tmp/ lead.png": "/cfg/lead.png",
        "/tmp/after.png": "/cfg/after.png",
    }
    rewired = rewrite_image_grid_srcs(_fence(grid), pinned.get)
    payload = _fence_payload(rewired)
    assert payload["images"] == [
        # Trimmed label from _grid_label_text, pinned.
        {"src": "/cfg/lead.png", "label": "lead.png"},
        # Over-long basename cannot be a valid label: this item alone stays
        # unpinned and unlabeled; the rest of the fence still pins.
        {"src": f"/tmp/{long_name}"},
        {"src": "/cfg/after.png", "label": "after.png"},
    ]


def test_rewrite_image_grid_srcs_leaves_invalid_and_non_grid_bytes_identical() -> None:
    grid = _src(images=[{"src": "/tmp/a.png"}])
    source = f"Lead\n\n{_fence(grid)}\n\nTail"
    # Nothing pinned -> the exact same string object is returned.
    assert rewrite_image_grid_srcs(source, lambda src: None) is source

    bar = _fence({"type": "bar", "title": "Counts", "data": [["A", 1]]})
    invalid_grid = _fence(
        {"type": "image_grid", "title": "Bad", "images": [{"src": "/tmp/a.png", "caption": "x"}]}
    )
    quoted = "> " + _fence(grid).replace("\n", "\n> ")
    mixed = f"Intro\n\n{bar}\n\n{invalid_grid}\n\n{quoted}\n\nplain ```lop-ui``` text"
    assert rewrite_image_grid_srcs(mixed, lambda src: "/cfg/pinned.png") is mixed

    unclosed = "Lead\n\n```lop-ui\n" + json.dumps(grid)
    assert rewrite_image_grid_srcs(unclosed, lambda src: "/cfg/pinned.png") is unclosed


def test_rewrite_image_grid_srcs_preserves_crlf_line_endings() -> None:
    grid = _src(images=[{"src": "/tmp/a.png"}])
    source = f"Lead\n\n{_fence(grid)}\n\nTail".replace("\n", "\r\n")
    rewritten = rewrite_image_grid_srcs(source, lambda src: "/cfg/pinned.png")
    assert rewritten.endswith("\r\n```\r\n\r\nTail")
    assert "\n" not in rewritten.replace("\r\n", "")
    assert _fence_payload(rewritten.replace("\r\n", "\n"))["images"] == [
        {"src": "/cfg/pinned.png", "label": "a.png"}
    ]
