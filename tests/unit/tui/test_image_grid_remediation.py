"""Round 1 remediation regressions for image_grid TUI interleaving and layout.

Covers MAJOR-5 / D2 (prose-grid-prose order live + replay, pure-grid zero rail,
non-opted F kept in place), D3 (compact reason-first missing receipts and text
mode without tall blank boxes), D4 (real line-2 ellipsis), D5 (1-row gap between
adjacent grids), D6 (kitty/halfcell fixed-box top-left placement), D7 (column
thresholds and short-viewport caps), D8 (shared 20 MiB cap) and D9 (title
ellipsis, bidi label rejection, FSI/PDI caption isolates).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image as PILImage
from rich.cells import cell_len
from textual.content import Content

from local_operator.harness.types import (
    AgentStartEvent,
    Message,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
)
from local_operator.session.inline_ui_text import (
    INLINE_UI_IMAGE_GRID_V1,
    INLINE_UI_V1,
    _validate_widget,
    extract_image_grid_segments_overlay,
    extract_terminal_image_grid_segments,
    project_inline_ui,
)
from local_operator.session.media import INLINE_IMAGE_MAX_BYTES
from local_operator.tui import images as images_mod
from local_operator.tui.events import EventController
from local_operator.tui.session_presentation import project_settled_rows
from local_operator.tui.widgets.assistant import AssistantBlock
from local_operator.tui.widgets.image_block import ImageBlock
from local_operator.tui.widgets.image_grid_block import (
    _MAX_LOCAL_BYTES,
    ImageGridBlock,
    _wrap_caption,
)


@pytest.fixture
def halfcell_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_IMAGES", "halfcell")
    monkeypatch.setattr(images_mod, "detect_mode", lambda: "halfcell")
    images_mod.reset_for_tests()


@pytest.fixture
def tile_images(tmp_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, size, color in [
        ("b1.png", (960, 600), (210, 50, 60)),
        ("a1.png", (960, 600), (40, 180, 90)),
        ("b2.png", (960, 600), (50, 70, 210)),
        ("a2.png", (960, 600), (200, 180, 40)),
    ]:
        p = tmp_path / name
        PILImage.new("RGB", size, color).save(p)
        out[name] = str(p)
    return out


def _grid(title: str, images: list[dict[str, Any]], *, columns: int = 2) -> dict[str, Any]:
    w = _validate_widget(
        {"type": "image_grid", "title": title, "columns": columns, "images": images}
    )
    assert w is not None
    return w["payload"]


def _fence(payload: dict[str, Any]) -> str:
    return "```lop-ui\n" + json.dumps(payload) + "\n```"


async def _plain_app(size: tuple[int, int]) -> tuple[Any, Any, Any]:
    from local_operator.tui.app import OperatorApp
    from tests.unit.tui.test_app_pilot import FakeSession, _factory

    app = OperatorApp(lambda: _factory(FakeSession()))
    cm = app.run_test(size=size)
    pilot = await cm.__aenter__()
    await pilot.pause()
    return app, cm, pilot


async def _controller_app(
    size: tuple[int, int],
) -> tuple[Any, Any, Any, Any, EventController]:
    """Real OperatorApp + its own session and EventController (real stream path)."""
    from local_operator.tui.app import OperatorApp
    from tests.unit.tui.test_app_pilot import FakeSession, _factory

    sess = FakeSession()
    app = OperatorApp(lambda: _factory(sess))
    cm = app.run_test(size=size)
    pilot = await cm.__aenter__()
    for _ in range(15):
        await pilot.pause()
        if getattr(app, "_session", None) is sess and app._controller is not None:
            break
    assert getattr(app, "_session", None) is sess and app._controller is not None
    controller: EventController = app._controller
    return app, cm, pilot, sess, controller


def _mounted_sequence(app: Any) -> list[str]:
    out: list[str] = []
    for block in app._transcript_view().blocks():
        if isinstance(block, AssistantBlock):
            out.append(f"prose:{block.text().strip()}")
        elif isinstance(block, ImageGridBlock):
            out.append(f"grid:{block.grid_payload['title']}")
    return out


@pytest.mark.asyncio
@pytest.mark.usefixtures("halfcell_mode")
async def test_live_stream_and_replay_preserve_prose_grid_interleaving(
    tile_images: dict[str, str],
) -> None:
    g1 = _grid(
        "T1",
        [
            {"src": tile_images["b1.png"], "label": "Before 1"},
            {"src": tile_images["a1.png"], "label": "After 1"},
        ],
    )
    g2 = _grid(
        "T2",
        [
            {"src": tile_images["b2.png"], "label": "Before 2"},
            {"src": tile_images["a2.png"], "label": "After 2"},
        ],
    )
    source = f"Alpha\n\n{_fence(g1)}\n\nMiddle\n\n{_fence(g2)}\n\nOmega"
    expected = ["prose:Alpha", "grid:T1", "prose:Middle", "grid:T2", "prose:Omega"]

    app, cm, pilot, session, controller = await _controller_app((120, 56))
    try:
        session.emit(AgentStartEvent(generation=1))
        msg = Message.assistant(source)
        msg._inline_ui_source_version = 1
        session.emit(MessageStartEvent(message=msg))

        # Stream fence 1 + Middle first, in small chunks crossing the fence.
        cut1 = source.index(_fence(g2))
        for i in range(0, cut1, 9):
            msg._inline_ui_source_version = 1
            session.emit(MessageUpdateEvent(message=msg, delta=source[i : i + 9]))
            controller._flush_assistant()
            await pilot.pause()
        for _ in range(3):
            await pilot.pause()

        # Grid 1 must be mounted between Alpha and Middle, with Middle in its
        # OWN trailing AssistantBlock (never appended into pre-grid Alpha).
        mid_state = _mounted_sequence(app)
        assert mid_state == ["prose:Alpha", "grid:T1", "prose:Middle"], mid_state
        pre_block = next(
            b for b in app._transcript_view().blocks() if isinstance(b, AssistantBlock)
        )
        assert pre_block.text().strip() == "Alpha"

        for i in range(cut1, len(source), 9):
            msg._inline_ui_source_version = 1
            session.emit(MessageUpdateEvent(message=msg, delta=source[i : i + 9]))
            controller._flush_assistant()
            await pilot.pause()
            # Pre-grid block is never mutated by post-grid prose arrivals.
            assert pre_block.text().strip() == "Alpha"

        session.emit(MessageEndEvent(message=msg))
        for _ in range(6):
            await pilot.pause()

        assert _mounted_sequence(app) == expected
        blocks = app._transcript_view().blocks()
        assert sum(isinstance(b, ImageGridBlock) for b in blocks) == 2
        # No detached top-level fallback ImageBlocks when grids are lifted.
        assert not any(isinstance(b, ImageBlock) for b in blocks)
        # Painted geometry is in exact source order top-to-bottom.
        ys = [b.region.y for b in blocks if b.region.height > 0]
        assert ys == sorted(ys) and len(set(ys)) == len(ys), ys

        # Replay on a fresh clear mounts the identical sequence once.
        app._transcript_view().clear_blocks()
        app._on_transcript_cleared()
        m_in = Message.assistant(source)
        m_in._inline_ui_source_version = 1
        proj = project_inline_ui(
            source,
            streaming=False,
            source_version=1,
            capabilities=frozenset({INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1}),
        )
        assert "inline_ui" in proj
        m_att = Message.assistant(proj["text"])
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
        project_settled_rows(app, [m_in, m_att], fold_width=112)
        for _ in range(6):
            await pilot.pause()
        assert _mounted_sequence(app) == expected + expected
    finally:
        await cm.__aexit__(None, None, None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("halfcell_mode")
async def test_attached_overlay_live_stream_interleaves_and_non_opted_keeps_f(
    tile_images: dict[str, str],
) -> None:
    g1 = _grid("GOne", [{"src": tile_images["b1.png"], "label": "B1"}])
    g2 = _grid("GTwo", [{"src": tile_images["a2.png"], "label": "A2"}])
    source = f"Alpha\n\n{_fence(g1)}\n\nMiddle\n\n{_fence(g2)}\n\nOmega"
    proj = project_inline_ui(
        source,
        streaming=False,
        source_version=1,
        capabilities=frozenset({INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1}),
    )
    assert "inline_ui" in proj
    basis = proj["text"]
    env = {
        "version": 1,
        "messages": {
            "attached-m": {
                "version": 1,
                "text": basis,
                "widgets": proj["inline_ui"]["widgets"],
            }
        },
    }

    app, cm, pilot, session, controller = await _controller_app((120, 56))
    try:
        session.emit(AgentStartEvent(generation=1))
        m_att = Message.assistant(basis)
        m_att.id = "attached-m"
        session.emit(MessageStartEvent(message=m_att))
        # Attached deltas carry basis text chunks + overlay sidecar.
        for i in range(0, len(basis), 25):
            ev = MessageUpdateEvent(message=m_att, delta=basis[i : i + 25])
            object.__setattr__(ev, "inline_ui", env)
            controller._handle_message_update(ev)
            controller._flush_assistant()
            await pilot.pause()
        for _ in range(4):
            await pilot.pause()
        assert _mounted_sequence(app) == [
            "prose:Alpha",
            "grid:GOne",
            "prose:Middle",
            "grid:GTwo",
            "prose:Omega",
        ], _mounted_sequence(app)

        # Non-opted overlay (no grid placements in envelope): F kept in prose.
        app._transcript_view().clear_blocks()
        app._on_transcript_cleared()
        proj_no = project_inline_ui(
            source, streaming=False, source_version=1, capabilities=frozenset({INLINE_UI_V1})
        )
        m_no = Message.assistant(proj_no["text"])
        m_no._inline_ui_overlay = {
            "version": 1,
            "messages": {
                m_no.id: {
                    "version": 1,
                    "text": proj_no["text"],
                    "widgets": proj_no.get("inline_ui", {}).get("widgets", []),
                }
            },
        }
        project_settled_rows(app, [m_no], fold_width=112)
        for _ in range(5):
            await pilot.pause()
        assert not list(app.query(ImageGridBlock))
        assert len(list(app.query(AssistantBlock))) == 1
        prose = next(iter(app.query(AssistantBlock))).text()
        assert "![" in prose
        assert prose.index("Alpha") < prose.index("Middle") < prose.index("Omega")
        assert extract_image_grid_segments_overlay(
            proj_no["text"], m_no.id, m_no._inline_ui_overlay
        ) == [("prose", proj_no["text"])]
    finally:
        await cm.__aexit__(None, None, None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("halfcell_mode")
async def test_pure_grid_message_has_no_assistant_block_live_or_replay(
    tile_images: dict[str, str],
) -> None:
    g1 = _grid("SoloGrid", [{"src": tile_images["b1.png"], "label": "Only"}])
    source = _fence(g1)
    segs = extract_terminal_image_grid_segments(source, streaming=False)
    assert [k for k, _ in segs] == ["grid"]

    app, cm, pilot, _session, _controller = await _controller_app((120, 50))
    try:
        app.on_assistant_message_start(
            __import__(
                "local_operator.tui.events", fromlist=["AssistantMessageStart"]
            ).AssistantMessageStart()
        )
        from local_operator.tui.events import AssistantDelta, AssistantMessageEnd

        app.on_assistant_delta(AssistantDelta("", grids=(g1,), segments=tuple(segs)))
        for _ in range(3):
            await pilot.pause()
        app.on_assistant_message_end(
            AssistantMessageEnd("", "m-solo", grids=(g1,), segments=tuple(segs))
        )
        for _ in range(4):
            await pilot.pause()
        assert len(list(app.query(ImageGridBlock))) == 1
        assert len(list(app.query(AssistantBlock))) == 0

        app._transcript_view().clear_blocks()
        app._on_transcript_cleared()
        m_in = Message.assistant(source)
        m_in._inline_ui_source_version = 1
        project_settled_rows(app, [m_in], fold_width=112)
        for _ in range(4):
            await pilot.pause()
        assert len(list(app.query(ImageGridBlock))) == 1
        assert len(list(app.query(AssistantBlock))) == 0
    finally:
        await cm.__aexit__(None, None, None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("halfcell_mode")
async def test_missing_tiles_compact_reason_first_no_duplicate_label(
    tmp_path: Path, tile_images: dict[str, str]
) -> None:
    missing_a = str(tmp_path / "gone_before.png")
    missing_b = str(tmp_path / "gone_after.png")
    all_missing = _grid(
        "All missing",
        [
            {"src": missing_a, "label": "Before checkout"},
            {"src": missing_b, "label": "After checkout"},
        ],
    )
    mixed = _grid(
        "Mixed row",
        [
            {"src": missing_a, "label": "Regenerating before"},
            {"src": tile_images["a1.png"], "label": "Present after"},
        ],
    )
    app, cm, pilot = await _plain_app((120, 56))
    try:
        gb_all = ImageGridBlock(all_missing, fold_width=112)
        gb_mix = ImageGridBlock(mixed, fold_width=112)
        app._append_block(gb_all)
        app._append_block(gb_mix)
        for _ in range(6):
            await pilot.pause()

        # All-missing row is compact (title + gaps + 2-row body + caption <= 10).
        assert gb_all.region.height <= 10, gb_all.region.height
        for im in gb_all.all_image_blocks():
            assert im.region.height <= 2, im.region.height
            non_blank = [y for y in range(im.region.height) if im.render_line(y).text.strip()]
            assert len(non_blank) <= 2
            # Reason is on row 0 and never ellipsized away.
            assert "File missing" in im.render_line(0).text
            # Label lives ONLY in .grid-caption, never inside ImageBlock.
            assert "Before checkout" not in "\n".join(
                im.render_line(y).text for y in range(im.region.height)
            )
            assert "After checkout" not in "\n".join(
                im.render_line(y).text for y in range(im.region.height)
            )
        caps_all = [c.render() for c in gb_all.query(".grid-caption")]
        plain_caps = [
            c.plain.replace("\u2066", "").replace("\u2069", "")
            for c in caps_all
            if isinstance(c, Content)
        ]
        assert sum("Before checkout" in t for t in plain_caps) == 1
        assert sum("After checkout" in t for t in plain_caps) == 1

        # Mixed row: missing tile is top-aligned (reason on row 0, not row 8).
        miss_im = gb_mix.all_image_blocks()[0]
        assert miss_im.region.height > 8  # row_h comes from present sibling
        assert "File missing" in miss_im.render_line(0).text, [
            miss_im.render_line(y).text.strip() for y in range(min(4, miss_im.region.height))
        ]
        # Reason stays verbatim and aligned captions share baseline.
        caps_mix = list(gb_mix.query(".grid-caption"))
        assert len(caps_mix) == 2
        assert caps_mix[0].region.y == caps_mix[1].region.y
    finally:
        await cm.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_text_mode_and_no_color_render_compact_lists(
    tile_images: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _grid(
        "Text gallery",
        [{"src": tile_images["b1.png"], "label": f"Tile {i}"} for i in range(4)],
        columns=2,
    )
    # Real NO_COLOR + TERM selection (no detect_mode stub) -> "text" mode.
    monkeypatch.delenv("LOCAL_OPERATOR_IMAGES", raising=False)
    monkeypatch.setenv("NO_COLOR", "1")
    images_mod.reset_for_tests()
    assert images_mod.detect_mode() == "text"
    try:
        app, cm, pilot = await _plain_app((120, 50))
        try:
            gb = ImageGridBlock(payload, fold_width=112)
            app._append_block(gb)
            for _ in range(6):
                await pilot.pause()
            assert gb.all_image_blocks() == []
            assert gb.region.height <= 14, gb.region.height
            first_lines = []
            for w in gb.query(".grid-text-line1"):
                r = w.render()
                assert isinstance(r, Content)
                first_lines.append(r.plain.replace("\u2066", "").replace("\u2069", ""))
            assert len(first_lines) == 4
            for i in range(4):
                assert sum(f"Tile {i}" in ln for ln in first_lines) == 1
            # Title still rendered once.
            assert len(list(gb.query(".grid-title"))) == 1
        finally:
            await cm.__aexit__(None, None, None)
    finally:
        monkeypatch.delenv("NO_COLOR", raising=False)
        images_mod.reset_for_tests()


def test_wrap_caption_ellipsizes_second_line_cell_safely() -> None:
    cases = [
        "short first line then a second line that is quite long and then a third line",
        "Café " * 25,
        "日本語のラベル" * 8,
        "unbrokenlongtoken" * 10,
    ]
    for w in (36, 18):
        for s in cases:
            lines = _wrap_caption(s, w)
            assert len(lines) == 2
            assert all(cell_len(ln) <= w for ln in lines), (w, lines)
            assert lines[-1].endswith("…"), (w, lines)
    # Short labels that fit in 1-2 lines never gain an ellipsis.
    for short in ("Before", "short first line\nand second fits"):
        ls = _wrap_caption(short, 36)
        assert len(ls) <= 2 and all("…" not in ln for ln in ls)


@pytest.mark.asyncio
@pytest.mark.usefixtures("halfcell_mode")
async def test_adjacent_grids_have_exactly_one_blank_row_gap(
    tile_images: dict[str, str],
) -> None:
    g = _grid("Adj", [{"src": tile_images["b1.png"]}, {"src": tile_images["a1.png"]}])
    app, cm, pilot = await _plain_app((120, 56))
    try:
        g1 = ImageGridBlock(g, fold_width=112)
        g2 = ImageGridBlock(dict(g, title="Adj 2"), fold_width=112)
        app._append_block(g1)
        app._append_block(g2)
        for _ in range(6):
            await pilot.pause()
        assert g2.region.y == g1.region.y + g1.region.height + 1, (
            g1.region.y,
            g1.region.height,
            g2.region.y,
        )
    finally:
        await cm.__aexit__(None, None, None)


def test_column_plan_thresholds_and_narrow_caps(tile_images: dict[str, str]) -> None:
    images3 = [{"src": tile_images["b1.png"], "label": f"L{i}"} for i in range(3)]
    g3 = _grid("Three", images3, columns=3)
    app_payload = g3
    from local_operator.tui.widgets import image_grid_block as mod

    orig = mod.images_mod.detect_mode
    mod.images_mod.detect_mode = lambda: "halfcell"
    try:
        # Construct without mounting (no app needed for pure plan math).
        gb3 = ImageGridBlock(app_payload, fold_width=80)
        p80 = gb3._compute_plan(74, viewport_rows=40)
        assert p80["cols"] == 3 and len(p80["rows"]) == 1, p80
        # columns=4 at 120 (avail=114) stays 4 columns.
        g4 = _grid("Four", images3 + [{"src": tile_images["a1.png"]}], columns=4)
        gb4 = ImageGridBlock(g4, fold_width=120)
        assert gb4._compute_plan(114, viewport_rows=40)["cols"] == 4
        # Short 20-row viewport narrows to 1 column without inflating row height
        # beyond co-visibility budget, and caps tile width at 44 cells.
        p50 = gb3._compute_plan(36, viewport_rows=20)
        assert p50["cols"] == 1
        assert p50["tile_cols"] <= 44
        row_h, cap_rows, _ = p50["rows"][0]
        assert 1 + 1 + row_h + cap_rows <= 12, (row_h, cap_rows)
        # Tall screens keep normal image-fit row heights (no viewport shrink).
        assert gb4._compute_plan(114, viewport_rows=56)["rows"][0][0] >= 8
    finally:
        mod.images_mod.detect_mode = orig


@pytest.mark.asyncio
@pytest.mark.usefixtures("halfcell_mode")
async def test_80x40_three_columns_and_50x20_bounded_height(
    tile_images: dict[str, str],
) -> None:
    g3 = _grid(
        "Three at 80",
        [{"src": tile_images["b1.png"], "label": f"Col {i}"} for i in range(3)],
        columns=3,
    )
    app, cm, pilot = await _plain_app((80, 40))
    try:
        gb = ImageGridBlock(g3, fold_width=80)
        app._append_block(gb)
        for _ in range(6):
            await pilot.pause()
        ims = gb.all_image_blocks()
        assert len(ims) == 3
        assert len({im.region.y for im in ims}) == 1  # all 3 in ONE row
        assert gb._plan_shape[1] == 3

        await pilot.resize_terminal(50, 20)
        for _ in range(6):
            await pilot.pause()
        # Bounded height on short narrow viewport: title + row0 caption bottom
        # stays close to / within a single screenful.
        caps = list(gb.query(".grid-caption"))
        title_bottom = gb._title_widget.region.bottom
        row0_cap_bottom = min(c.region.bottom for c in caps)
        span = row0_cap_bottom - title_bottom
        assert span <= 16, (span, gb.region.height, gb._plan_shape)
    finally:
        await cm.__aexit__(None, None, None)


def test_kitty_fixed_box_top_left_matches_halfcell(tile_images: dict[str, str]) -> None:
    import base64

    raw = Path(tile_images["b1.png"]).read_bytes()
    # Use an extra-wide short source so vertical letterbox is large when centered.
    wide = PILImage.new("RGB", (1200, 120), (200, 40, 40))
    buf = Path(tile_images["b1.png"]).parent / "wide.png"
    wide.save(buf)
    b64 = base64.b64encode(buf.read_bytes()).decode("ascii")
    assert base64.b64decode(b64) != b"" and raw

    fixed = ImageBlock(b64, "image/png", fixed_box=True, max_cols=36, max_rows=18, indent_cols=0)
    frame = fixed._transmit_frame(36, 18)
    bbox = frame.getbbox()
    assert bbox is not None and bbox[0] == 0 and bbox[1] == 0, bbox

    standalone = ImageBlock(b64, "image/png", fixed_box=False, indent_cols=0)
    sframe = standalone._transmit_frame(36, 18)
    sbbox = sframe.getbbox()
    assert sbbox is not None and sbbox[1] > 0, sbbox


def test_shared_local_size_cap_is_20_mib() -> None:
    assert INLINE_IMAGE_MAX_BYTES == 20 * 1024 * 1024
    assert _MAX_LOCAL_BYTES == INLINE_IMAGE_MAX_BYTES


@pytest.mark.asyncio
@pytest.mark.usefixtures("halfcell_mode")
async def test_title_ellipsis_resize_and_bidi_isolation(
    tile_images: dict[str, str],
) -> None:
    long_title = "Checkout comparison title for header mobile viewport with extra words " * 2
    long_title = long_title[:129]
    g = _grid(
        long_title,
        [
            {"src": tile_images["b1.png"], "label": "قبل — الإعدادات ١٢٣ مقارنة الشاشة"},
            {"src": tile_images["a1.png"], "label": "After"},
        ],
    )
    app, cm, pilot = await _plain_app((80, 36))
    try:
        gb = ImageGridBlock(g, fold_width=80)
        app._append_block(gb)
        for _ in range(6):
            await pilot.pause()
        tw = gb._title_widget
        strip_text = tw.render_line(0).text.rstrip()
        inner = strip_text.replace("\u2066", "").replace("\u2069", "")
        assert inner.endswith("…"), repr(strip_text)
        assert strip_text.startswith("\u2066") and strip_text.endswith("\u2069")
        assert cell_len(strip_text) <= tw.content_region.width, (
            cell_len(strip_text),
            tw.content_region.width,
        )

        # Captions are FSI/PDI isolated and keep inner width math clean.
        cap0 = next(iter(gb.query(".grid-caption")))
        r = cap0.render()
        assert isinstance(r, Content)
        assert r.plain.startswith("\u2066") and r.plain.split("\n")[0].endswith("\u2069")
        assert cell_len(r.plain.split("\n")[0]) <= cap0.region.width

        # Resize wider recomputes title ellipsis (more of title visible).
        before_inner = inner
        await pilot.resize_terminal(120, 36)
        for _ in range(6):
            await pilot.pause()
        after_inner = tw.render_line(0).text.rstrip().replace("\u2066", "").replace("\u2069", "")
        assert len(after_inner) > len(before_inner)
    finally:
        await cm.__aexit__(None, None, None)
