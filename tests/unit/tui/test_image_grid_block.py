"""Real Textual geometry, lifecycle, and replay tests for ImageGridBlock."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PIL import Image as PILImage
from PIL import ImageDraw
from rich.text import Text
from textual.content import Content

from local_operator.harness.types import Message
from local_operator.session.inline_ui_text import (
    INLINE_UI_IMAGE_GRID_V1,
    INLINE_UI_V1,
    _validate_widget,
    extract_terminal_image_grids,
    project_inline_ui,
)
from local_operator.tui import images as images_mod
from local_operator.tui.events import (
    AssistantDelta,
    AssistantMessageEnd,
    AssistantMessageStart,
)
from local_operator.tui.session_presentation import project_settled_rows
from local_operator.tui.widgets.assistant import AssistantBlock
from local_operator.tui.widgets.image_block import ImageBlock
from local_operator.tui.widgets.image_grid_block import ImageGridBlock


@pytest.fixture
def halfcell_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_IMAGES", "halfcell")
    monkeypatch.setattr(images_mod, "detect_mode", lambda: "halfcell")
    images_mod.reset_for_tests()


@pytest.fixture
def grid_images(tmp_path: Path) -> dict[str, str]:
    specs = [
        ("b1.png", (960, 500), (220, 40, 60)),
        ("a1.png", (960, 500), (30, 180, 90)),
        ("b2.png", (700, 950), (240, 150, 20)),
        ("a2.png", (700, 950), (30, 110, 230)),
        ("b3.png", (700, 700), (150, 60, 220)),
        ("a3.png", (700, 700), (20, 180, 190)),
    ]
    out: dict[str, str] = {}
    for name, size, color in specs:
        im = PILImage.new("RGB", size, color)
        ImageDraw.Draw(im).rectangle([0, 0, size[0], 20], fill=(255, 255, 255))
        im.save(tmp_path / name)
        out[name] = str(tmp_path / name)
    return out


def _grid(
    images: list[dict[str, Any]], *, columns: int | None = 2, title: str = "Before & after"
) -> dict[str, Any]:
    d: dict[str, Any] = {"type": "image_grid", "title": title, "images": images}
    if columns is not None:
        d["columns"] = columns
    w = _validate_widget(d)
    assert w is not None
    return w["payload"]


def _assert_row_alignment(gb: ImageGridBlock) -> list[list[ImageBlock]]:
    """Assert top edges, widths, heights, and caption baselines align per row."""
    ims = gb.all_image_blocks()
    assert ims
    rows: dict[int, list[ImageBlock]] = {}
    for im in ims:
        rows.setdefault(im.region.y, []).append(im)
    ordered_rows: list[list[ImageBlock]] = []
    for y in sorted(rows):
        row_ims = sorted(rows[y], key=lambda b: b.region.x)
        assert len({im.region.y for im in row_ims}) == 1
        assert len({im.region.height for im in row_ims}) == 1
        assert len({im.region.width for im in row_ims}) == 1
        cap_ys = set()
        for im in row_ims:
            assert im.parent is not None
            caps = list(im.parent.query(".grid-caption"))
            assert len(caps) == 1
            cap = caps[0]
            assert cap.region.y == im.region.y + im.region.height
            assert cap.region.height in (1, 2)
            cap_ys.add(cap.region.y)
            assert cap.region.width == im.region.width
        assert len(cap_ys) == 1
        if len(row_ims) > 1:
            xs = [im.region.x for im in row_ims]
            assert xs == sorted(xs) and len(set(xs)) == len(xs)
            # 2-cell gutter between tile columns
            gaps = [xs[i + 1] - (xs[i] + row_ims[i].region.width) for i in range(len(xs) - 1)]
            assert all(g == 2 for g in gaps), f"unexpected gutters: {gaps}"
        ordered_rows.append(row_ims)
    return ordered_rows


async def _new_app(size: tuple[int, int]):
    from local_operator.tui.app import OperatorApp
    from tests.unit.tui.test_app_pilot import FakeSession, _factory

    app = OperatorApp(lambda: _factory(FakeSession()))
    cm = app.run_test(size=size)
    pilot = await cm.__aenter__()
    await pilot.pause()
    return app, cm, pilot


@pytest.mark.asyncio
@pytest.mark.usefixtures("halfcell_mode")
@pytest.mark.parametrize("size", [(120, 76), (80, 80)])
async def test_two_col_screenshots_align_and_fill_width(grid_images, size) -> None:
    payload = _grid(
        [
            {"src": grid_images["b1.png"], "label": "1. Before"},
            {"src": grid_images["a1.png"], "label": "1. After"},
            {"src": grid_images["b2.png"], "label": "2. Before"},
            {"src": grid_images["a2.png"], "label": "2. After"},
            {"src": grid_images["b3.png"], "label": "3. Before"},
            {"src": grid_images["a3.png"], "label": "3. After"},
        ]
    )
    app, cm, pilot = await _new_app(size)
    try:
        gb = ImageGridBlock(payload, fold_width=size[0] - 8)
        app._append_block(gb)
        for _ in range(5):
            await pilot.pause()
        rows = _assert_row_alignment(gb)
        assert len(rows) == 3 and all(len(r) == 2 for r in rows)
        avail = gb.content_region.width
        tile_cols = rows[0][0].region.width
        # Two tiles + 2-col gutter fill the transcript content box within <2 cols.
        assert tile_cols * 2 + 2 <= avail
        assert tile_cols >= (avail - 4) // 2
        if size[0] == 120:
            assert tile_cols >= 50  # ~2/2 of wide half lane, not narrow letterboxed strips
            assert rows[0][0].region.height >= 14  # 16:10 screenshots fill ~16-18 rows
        else:
            assert 28 <= tile_cols <= 42
    finally:
        await cm.__aexit__(None, None, None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("halfcell_mode")
async def test_column_counts_and_narrow_clamping_and_resize(grid_images) -> None:
    def items(n: int, key_prefix: str) -> list[dict[str, str]]:
        keys = ["b1.png", "a1.png", "b3.png", "a3.png"]
        return [
            {"src": grid_images[keys[i % len(keys)]], "label": f"{key_prefix}{i}"} for i in range(n)
        ]

    app, cm, pilot = await _new_app((120, 56))
    try:
        gb1 = ImageGridBlock(_grid(items(3, "a"), columns=1), fold_width=112)
        gb3 = ImageGridBlock(_grid(items(6, "b"), columns=3), fold_width=112)
        gb4 = ImageGridBlock(_grid(items(4, "c"), columns=4), fold_width=112)
        app._append_block(gb1)
        app._append_block(gb3)
        app._append_block(gb4)
        for _ in range(5):
            await pilot.pause()
        assert len(_assert_row_alignment(gb1)) == 3
        assert all(len(r) == 1 for r in _assert_row_alignment(gb1))
        r3 = _assert_row_alignment(gb3)
        assert len(r3) == 2 and all(len(r) == 3 for r in r3)
        r4 = _assert_row_alignment(gb4)
        assert len(r4) == 1 and len(r4[0]) == 4

        # Narrow 80 cols keeps 3 columns (D7 threshold 22 cells/col); columns 4
        # therefore lays out 3 + 1 without duplicating widgets, and narrows to 2
        # on a ~52-col terminal.
        await pilot.resize_terminal(80, 56)
        for _ in range(5):
            await pilot.pause()
        r4_narrow = _assert_row_alignment(gb4)
        assert len(r4_narrow) == 2 and [len(r) for r in r4_narrow] == [3, 1]
        await pilot.resize_terminal(52, 56)
        for _ in range(5):
            await pilot.pause()
        r4_tiny = _assert_row_alignment(gb4)
        assert len(r4_tiny) == 2 and all(len(r) == 2 for r in r4_tiny)
        await pilot.resize_terminal(120, 56)
        for _ in range(5):
            await pilot.pause()
        r4_wide = _assert_row_alignment(gb4)
        assert len(r4_wide) == 1 and len(r4_wide[0]) == 4
        assert len(list(gb4.query(ImageBlock))) == 4
    finally:
        await cm.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_mixed_aspects_share_fixed_box_and_captions_align(grid_images) -> None:
    payload = _grid(
        [
            {"src": grid_images["b1.png"], "label": "Wide 16:10"},
            {"src": grid_images["b2.png"], "label": "Portrait"},
            {"src": grid_images["b3.png"], "label": "Square"},
        ],
        columns=3,
    )
    app, cm, pilot = await _new_app((120, 50))
    try:
        gb = ImageGridBlock(payload, fold_width=112)
        app._append_block(gb)
        for _ in range(5):
            await pilot.pause()
        rows = _assert_row_alignment(gb)
        assert len(rows) == 1 and len(rows[0]) == 3
    finally:
        await cm.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_labels_basenames_clamping_and_missing_or_nonraster_receipts(
    tmp_path: Path, grid_images
) -> None:
    missing = str(tmp_path / "does_not_exist.png")
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"this is not valid png bytes at all")
    long_label = (
        "Long label wrapping to two lines with clean ellipsis truncation in its tile caption box"
    )
    payload = _grid(
        [
            {"src": missing, "label": "Missing file"},
            {"src": grid_images["a1.png"]},  # basename fallback
            {"src": str(corrupt), "label": "Corrupt image"},
            {"src": grid_images["b2.png"], "label": long_label},
        ],
        columns=2,
    )
    app, cm, pilot = await _new_app((120, 56))
    try:
        gb = ImageGridBlock(payload, fold_width=112)
        app._append_block(gb)
        for _ in range(5):
            await pilot.pause()
        rows = _assert_row_alignment(gb)
        assert len(rows) == 2 and all(len(r) == 2 for r in rows)
        ims = gb.all_image_blocks()
        # Missing + SVG are unavailable receipts (label/slot preserved).
        assert ims[0]._pil is None and ims[2]._pil is None
        assert ims[1]._pil is not None and ims[3]._pil is not None
        caps = list(gb.query(".grid-caption"))
        rendered: list[Content] = []
        for c in caps:
            r = c.render()
            assert isinstance(r, Content)
            rendered.append(r)
        texts = [r.plain for r in rendered]
        assert "a1.png" in texts[1]
        assert "Corrupt image" in texts[2]
        for c, r in zip(caps, rendered, strict=True):
            lines = r.plain.split("\n")
            assert 1 <= len([ln for ln in lines if ln]) <= 2
            height = c.styles.height
            assert height is not None and height.value in (1, 2)
    finally:
        await cm.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_text_mode_renders_aligned_receipts(
    grid_images, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(images_mod, "detect_mode", lambda: "text")
    monkeypatch.setenv("LOCAL_OPERATOR_IMAGES", "text")
    images_mod.reset_for_tests()
    payload = _grid(
        [
            {"src": grid_images["b1.png"], "label": "B"},
            {"src": grid_images["a1.png"], "label": "A"},
        ],
        columns=2,
    )
    app, cm, pilot = await _new_app((120, 40))
    try:
        gb = ImageGridBlock(payload, fold_width=112)
        app._append_block(gb)
        for _ in range(5):
            await pilot.pause()
        # D3: text mode never mounts tall blank ImageBlock boxes; it renders a
        # compact 2-line-per-row text body with labels readable and no repetition.
        assert gb.all_image_blocks() == []
        assert gb.region.height <= 10
        lines = []
        for w in gb.query(".grid-text-line1"):
            rendered = w.render()
            assert isinstance(rendered, Content)
            lines.append(rendered.plain.replace("\u2066", "").replace("\u2069", "").strip())
        assert len(lines) == 2
        assert "B" in lines[0] and "A" in lines[1]
    finally:
        await cm.__aexit__(None, None, None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("halfcell_mode")
async def test_live_stream_and_message_end_mount_once_and_remove_fallback_links(
    grid_images,
) -> None:
    g_a = _grid(
        [
            {"src": grid_images["b1.png"], "label": "B1"},
            {"src": grid_images["a1.png"], "label": "A1"},
        ]
    )
    g_b = _grid(
        [
            {"src": grid_images["b3.png"], "label": "B3"},
            {"src": grid_images["a3.png"], "label": "A3"},
        ]
    )
    import json

    src_full = (
        "Intro\n\n```lop-ui\n"
        + json.dumps(g_a)
        + "\n```\n\nMid\n\n```lop-ui\n"
        + json.dumps(g_b)
        + "\n```\n\nOutro"
    )
    md_full, grids_full = extract_terminal_image_grids(src_full, streaming=False)
    assert "![" not in md_full and len(grids_full) == 2

    app, cm, pilot = await _new_app((120, 70))
    try:
        app.on_assistant_message_start(AssistantMessageStart())
        md1, g1 = extract_terminal_image_grids(src_full.split("Mid")[0], streaming=True)
        app.on_assistant_delta(AssistantDelta(md1, grids=tuple(g1)))
        for _ in range(4):
            await pilot.pause()
        assert len(list(app.query(ImageGridBlock))) == 1
        # Repeated identical delta must not mount duplicates.
        app.on_assistant_delta(AssistantDelta(md1, grids=tuple(g1)))
        for _ in range(3):
            await pilot.pause()
        assert len(list(app.query(ImageGridBlock))) == 1

        app.on_assistant_message_end(AssistantMessageEnd(md_full, grids=tuple(grids_full)))
        for _ in range(6):
            await pilot.pause()
        assert len(list(app.query(ImageGridBlock))) == 2
        for gb in app.query(ImageGridBlock):
            _assert_row_alignment(gb)
        for ab in app.query(AssistantBlock):
            content = ab._content
            assert isinstance(content, Text)
            assert "![" not in content.plain and "lop-ui" not in content.plain
    finally:
        await cm.__aexit__(None, None, None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("halfcell_mode")
async def test_replay_mounts_inprocess_and_attached_overlay_grids_once(grid_images) -> None:
    import json

    g = _grid(
        [
            {"src": grid_images["b1.png"], "label": "Before"},
            {"src": grid_images["a1.png"], "label": "After"},
        ],
        title="ReplayGrid",
    )
    src = f"Look:\n\n```lop-ui\n{json.dumps(g)}\n```\n\nDone."
    # In-process marked message.
    m_in = Message.assistant(src)
    m_in._inline_ui_source_version = 1
    # Attached message carrying typed overlay + basis containing F.
    proj = project_inline_ui(
        src,
        streaming=False,
        source_version=1,
        capabilities=frozenset({INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1}),
    )
    m_att = Message.assistant(proj["text"])
    assert "inline_ui" in proj
    m_att._inline_ui_overlay = {
        "version": 1,
        "messages": {
            m_att.id: {
                "version": 1,
                "text": proj["text"],
                "widgets": proj["inline_ui"]["widgets"],
            }
        },
    }
    app, cm, pilot = await _new_app((120, 70))
    try:
        project_settled_rows(app, [m_in, m_att], fold_width=112)
        for _ in range(6):
            await pilot.pause()
        grids = list(app.query(ImageGridBlock))
        assert len(grids) == 2, f"expected 2 grids from 2 replayed messages, got {len(grids)}"
        for gb in grids:
            assert gb.grid_payload["title"] == "ReplayGrid"
            _assert_row_alignment(gb)
            caps = []
            for c in gb.query(".grid-caption"):
                r = c.render()
                assert isinstance(r, Content)
                caps.append(r.plain)
            assert caps == ["\u2066Before\u2069", "\u2066After\u2069"], caps
        for ab in app.query(AssistantBlock):
            content = ab._content
            assert isinstance(content, Text)
            assert "![" not in content.plain and "lop-ui" not in content.plain
    finally:
        await cm.__aexit__(None, None, None)
