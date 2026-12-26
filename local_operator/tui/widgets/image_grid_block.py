"""Multi-column labeled image grid in the terminal transcript.

Renders one validated ``image_grid`` payload as real pixel tiles side by side
(reusing :class:`~local_operator.tui.widgets.image_block.ImageBlock` per tile
so kitty, half-cell, text receipt and unavailable states all share the existing
lifecycle and kitty live-budget demotion), a bold title above, and a muted
caption directly beneath every tile.

Geometry contract (why every box is pinned explicitly):
- Every tile in one row shares ONE fixed ``(tile_cols, row_h)`` cell box with
  ``fixed_box=True`` and ``indent_cols=0`` on its :class:`ImageBlock`. ``row_h``
  is derived from the row's maximum ``fit_cells`` height at ``tile_cols`` (capped
  by ``_GRID_MAX_ROWS``), so a typical 16:10 screenshot fills ``tile_cols`` width
  rather than letterboxing down to two-thirds of the column, while narrow/tall
  images letterbox inside the fixed box without moving their caption.
- Captions sit directly below that fixed box at a pinned ``cap_rows`` height
  (1 or 2 lines) computed for the whole row, so caption baselines sit at the
  exact same ``y`` across every column even when an image is missing or a
  label wraps to two lines.
- ``refit_width`` compares pure numeric layout plans before touching widgets
  and updates existing tiles in place whenever column/row counts are unchanged;
  a resize never enters a mount/remove feedback loop and never duplicates rows.
"""

from __future__ import annotations

import base64
import io
import os
from collections.abc import Iterable
from typing import Any, ClassVar

from rich.console import Console
from rich.text import Text
from textual.widgets import Static

from local_operator.tui import images as images_mod
from local_operator.tui.widgets.image_block import ImageBlock
from local_operator.tui.widgets.transcript import SPINE_INDENT, TranscriptBlock

__all__ = ["ImageGridBlock"]

#: Compact ceiling for a tile's row box (in terminal rows). High enough that a
#: 16:10 screenshot at 120 columns (~55 tile columns) fills its full width
#: (~18 half-cell rows), without a portrait capture dominating a screen.
_GRID_MAX_ROWS = min(images_mod.MAX_ROWS, 18)
#: Fallback row box height when a whole row has no decodable image (receipts).
_DEFAULT_RECEIPT_ROWS = 6
#: Horizontal gutter between tile columns, in terminal cells.
_GUTTER_COLS = 2
#: Minimum available column budget per tile before narrowing effective column
#: count. Keeps tiles at ~24+ cells; 2 columns stays 2 whenever avail >= 52.
_MIN_COLS_BUDGET = 26
_MAX_CAPTION_LINES = 2

_RASTER_MIMES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".heic": "image/heic",
    ".heif": "image/heif",
    ".avif": "image/avif",
}
_MAX_LOCAL_BYTES = 32 * 1024 * 1024

# Console only supplies wrapping policy (`width` is passed per wrap call);
# output is plain strings written into Static widgets.
_WRAP_CONSOLE = Console(file=io.StringIO(), width=80, force_terminal=False)


def _load_local_image(src: str, *, cwd: str | None = None) -> tuple[str | None, str, int, int]:
    """Read a local raster file (base64, mime, px_w, px_h); (None, mime, 0, 0) on failure.

    Paths are validated by the schema (``/...`` or ``~/...``, no ``..`` segments);
    even so, only regular files of raster suffixes within 32 MiB are opened and
    every filesystem/decode error degrades to ``data_b64=None`` (the unavailable
    receipt) rather than ever raising into transcript dispatch.
    """
    ext = os.path.splitext(src)[1].lower()
    mime = _RASTER_MIMES.get(ext, "image/png")
    if ext not in _RASTER_MIMES:
        return None, mime, 0, 0
    path = os.path.expanduser(src)
    if not os.path.isabs(path) and cwd:
        path = os.path.join(cwd, path)
    try:
        if not os.path.isfile(path):
            return None, mime, 0, 0
        size = os.path.getsize(path)
        if not 1 <= size <= _MAX_LOCAL_BYTES:
            return None, mime, 0, 0
        with open(path, "rb") as handle:
            raw = handle.read(_MAX_LOCAL_BYTES + 1)
        if not 1 <= len(raw) <= _MAX_LOCAL_BYTES:
            return None, mime, 0, 0
        px_w = px_h = 0
        try:
            from PIL import Image as PIL_Image

            with PIL_Image.open(io.BytesIO(raw)) as probe:
                px_w, px_h = int(probe.width), int(probe.height)
        except Exception:
            px_w = px_h = 0
        return base64.b64encode(raw).decode("ascii"), mime, px_w, px_h
    except OSError:
        return None, mime, 0, 0


def _wrap_caption(caption: str, width: int) -> list[str]:
    """Wrap ``caption`` to at most 2 lines of ``width`` cells, ellipsizing line 2."""
    w = max(4, int(width))
    text = " ".join(str(caption).split())
    if not text:
        return [""]
    wrapped = Text(text).wrap(_WRAP_CONSOLE, w, overflow="fold")
    lines = [line.plain.rstrip() for line in wrapped] or [""]
    kept = lines[:_MAX_CAPTION_LINES]
    if len(lines) > _MAX_CAPTION_LINES:
        # truncate() measures terminal cells (CJK-safe) and appends "…" inside
        # the budget rather than slicing raw code points past a wide glyph.
        last = Text(kept[-1])
        last.truncate(max(1, w), overflow="ellipsis")
        kept[-1] = last.plain
    return kept


class _FixedBox(Static):
    """Static container with fixed pre-assigned geometry and explicit children."""

    def __init__(
        self,
        children: tuple[Any, ...] = (),
        *,
        width: int | str,
        height: int,
        classes: str = "",
    ) -> None:
        super().__init__("", classes=classes)
        self._children_to_compose = children
        self.styles.width = width
        self.styles.height = height

    def compose(self) -> Iterable[Any]:
        yield from self._children_to_compose


class ImageGridBlock(TranscriptBlock):
    """One labeled multi-column image grid in the transcript."""

    SPACING_KIND: ClassVar[str] = "image"
    DEFAULT_CSS = ""

    def __init__(
        self,
        payload: dict[str, Any],
        *,
        fold_width: int = 0,
        cwd: str | None = None,
    ) -> None:
        super().__init__()
        self.add_class("image-grid-block")
        self.set_fold_hint(fold_width)
        self.grid_payload = payload
        self._navigation_visible = True
        raw_cols = payload.get("columns", 2)
        self._requested_columns = max(1, min(4, raw_cols if type(raw_cols) is int else 2))
        title = " ".join(str(payload.get("title") or "").split())
        self._title_widget = Static(title, classes="grid-title")
        self._title_widget.styles.width = "1fr"
        self._title_widget.styles.height = 1

        # Each entry: (data_b64, mime, caption, px_w, px_h). Base64 strings stay
        # on self._items so a column-count refit can instantiate fresh tiles
        # without re-reading files from disk; heights come from pixel headers.
        self._items: list[tuple[str | None, str, str, int, int]] = []
        for item in payload.get("images") or ():
            if not isinstance(item, dict):
                continue
            src = str(item.get("src") or "")
            label = item.get("label")
            caption = (
                " ".join(str(label).split())
                if isinstance(label, str) and label.strip()
                else (src.rstrip("/").split("/")[-1] or src)
            )
            data_b64, mime, px_w, px_h = _load_local_image(src, cwd=cwd)
            self._items.append((data_b64, mime, caption, px_w, px_h))

        self._rows: list[_FixedBox] = []
        self._row_blocks: list[list[ImageBlock]] = []
        self._row_captions: list[list[Static]] = []
        plan = self._compute_plan(self._avail_width(fold_width or 80))
        self._plan_shape: tuple[Any, ...] = plan["shape"]
        # Build initial rows eagerly into self._rows so compose() mounts real
        # tiles on first layout (not just a title). compose() owns initial
        # mounting; on_resize reconciles in place once laid out.
        _nodes, self._rows, self._row_blocks, self._row_captions = self._build_flow(plan)
        self.styles.height = max(1, int(plan["total_height"]))
        self.set_content("")
        self.finalize()

    # -- layout planning (pure, never mutates widgets) ----------------------

    def _avail_width(self, fallback_hint: int = 0) -> int:
        # content_region already excludes our left SPINE_INDENT padding (and
        # any scrollbar), so never subtract SPINE_INDENT twice after layout.
        if self.is_mounted and self.content_region.width > 0:
            return max(16, self.content_region.width)
        hint = self._fold_hint or fallback_hint or 80
        return max(16, hint - SPINE_INDENT)

    def _compute_plan(self, avail: int) -> dict[str, Any]:
        avail = max(16, int(avail))
        cols = max(1, min(self._requested_columns, max(1, avail // _MIN_COLS_BUDGET)))
        tile_cols = max(8, (avail - _GUTTER_COLS * (cols - 1)) // cols)
        row_specs: list[tuple[int, int, int]] = []
        row_items: list[list[int]] = []
        for start in range(0, len(self._items), cols):
            idxs = list(range(start, min(start + cols, len(self._items))))
            fitted = [
                images_mod.fit_cells(
                    self._items[k][3], self._items[k][4], tile_cols, _GRID_MAX_ROWS
                )[1]
                for k in idxs
                if self._items[k][3] > 0 and self._items[k][4] > 0
            ]
            row_h = max(
                1,
                min(_GRID_MAX_ROWS, max(fitted) if fitted else _DEFAULT_RECEIPT_ROWS),
            )
            cap_rows = 1
            for k in idxs:
                n_lines = len(_wrap_caption(self._items[k][2], tile_cols))
                cap_rows = max(cap_rows, min(_MAX_CAPTION_LINES, n_lines))
            row_specs.append((row_h, cap_rows, len(idxs)))
            row_items.append(idxs)

        # Explicit spacer rows (never CSS margins) keep every y coordinate
        # exact: [title(1), gap(1), row0, (gap(1), row_i)...].
        heights: list[int] = [1, 1]
        for i, (row_h, cap_rows, _n) in enumerate(row_specs):
            if i:
                heights.append(1)
            heights.append(row_h + cap_rows)
        shape = (cols, tile_cols, tuple(row_specs))
        return {
            "avail": avail,
            "cols": cols,
            "tile_cols": tile_cols,
            "rows": row_specs,
            "row_items": row_items,
            "total_height": sum(heights),
            "shape": shape,
        }

    def _make_row(
        self, plan: dict[str, Any], row_index: int
    ) -> tuple[_FixedBox, list[ImageBlock], list[Static]]:
        row_h, cap_rows, _count = plan["rows"][row_index]
        tile_cols = plan["tile_cols"]
        avail = plan["avail"]
        idxs = plan["row_items"][row_index]
        col_boxes: list[_FixedBox] = []
        blocks: list[ImageBlock] = []
        caps: list[Static] = []
        for k, item_index in enumerate(idxs):
            data_b64, mime, caption, _px_w, _px_h = self._items[item_index]
            im = ImageBlock(
                data_b64,
                mime,
                label=caption,
                fold_width=tile_cols,
                max_cols=tile_cols,
                max_rows=row_h,
                indent_cols=0,
                fixed_box=True,
            )
            im.styles.width = tile_cols
            im.styles.height = row_h
            lines = _wrap_caption(caption, tile_cols)
            cap_text = "\n".join(lines + [""] * (cap_rows - len(lines)))
            cap_widget = Static(cap_text, classes="grid-caption")
            cap_widget.styles.width = tile_cols
            cap_widget.styles.height = cap_rows
            # Full label stays available on hover even when clamped.
            cap_widget.tooltip = caption
            col_boxes.append(
                _FixedBox(
                    (im, cap_widget),
                    width=tile_cols,
                    height=row_h + cap_rows,
                    classes="grid-tile",
                )
            )
            blocks.append(im)
            caps.append(cap_widget)

        # Pad odd trailing slots with empty boxes of the exact same geometry so
        # before/after columns above/below keep identical x positions.
        while len(col_boxes) < plan["cols"]:
            col_boxes.append(
                _FixedBox(
                    (
                        _FixedBox((), width=tile_cols, height=row_h),
                        _FixedBox((), width=tile_cols, height=cap_rows),
                    ),
                    width=tile_cols,
                    height=row_h + cap_rows,
                    classes="grid-tile-empty",
                )
            )

        row_children: list[Any] = []
        for j, cb in enumerate(col_boxes):
            if j:
                row_children.append(
                    _FixedBox(
                        (),
                        width=_GUTTER_COLS,
                        height=row_h + cap_rows,
                        classes="grid-col-gutter",
                    )
                )
            row_children.append(cb)
        row = _FixedBox(
            tuple(row_children),
            width=avail,
            height=row_h + cap_rows,
            classes="grid-row",
        )
        return row, blocks, caps

    def _make_gap(self) -> _FixedBox:
        return _FixedBox((), width="1fr", height=1, classes="grid-row-gap")

    def _build_flow(
        self, plan: dict[str, Any]
    ) -> tuple[list[Any], list[_FixedBox], list[list[ImageBlock]], list[list[Static]]]:
        # Pure construction: never mutates self state so a build failure
        # leaves the currently mounted rows intact and consistent.
        nodes: list[Any] = []
        rows: list[_FixedBox] = []
        row_blocks: list[list[ImageBlock]] = []
        row_captions: list[list[Static]] = []
        for i in range(len(plan["rows"])):
            nodes.append(self._make_gap())
            row, blocks, caps = self._make_row(plan, i)
            nodes.append(row)
            rows.append(row)
            row_blocks.append(blocks)
            row_captions.append(caps)
        return nodes, rows, row_blocks, row_captions

    def compose(self) -> Iterable[Any]:
        yield self._title_widget
        for i, row in enumerate(self._rows):
            yield self._make_gap()
            yield row

    def on_mount(self) -> None:
        # Initial layout's first Resize can fire while compose() children are
        # still mounting (guarded below). One post-refresh pass after mount and
        # layout settles reconciles pre-mount fold_hint widths to the real
        # content_region width with zero widget churn on the next resize.
        self.call_after_refresh(self._refit_laid_out)

    def _refit_laid_out(self) -> None:
        if self.is_mounted:
            self.refit_width(self._avail_width())

    # -- width refit --------------------------------------------------------

    def refit_width(self, width: int) -> None:
        if self.is_mounted and any(not r.is_mounted for r in self._rows):
            # compose() is mid-mount; layout's Resize pass reconciles next.
            return
        avail = self._avail_width(width)
        plan = self._compute_plan(avail)
        if plan["shape"] == self._plan_shape:
            return
        old_shape = self._plan_shape
        old_cols, _, old_rows_meta = old_shape
        new_cols = plan["cols"]
        same_topology = old_cols == new_cols and len(old_rows_meta) == len(plan["rows"])

        if same_topology and self._rows and len(self._row_blocks) == len(plan["rows"]):
            # Same column/row topology: retune every widget in place. Zero
            # mount/unmount calls, zero duplicate rows, no layout oscillation.
            self._plan_shape = plan["shape"]
            tile_cols = plan["tile_cols"]
            self.styles.height = max(1, int(plan["total_height"]))
            for i, row in enumerate(self._rows):
                row_h, cap_rows, _count = plan["rows"][i]
                row.styles.width = avail
                row.styles.height = row_h + cap_rows
                blocks = self._row_blocks[i]
                caps = self._row_captions[i]
                tiles_in_row = [
                    ch
                    for ch in row.children
                    if ch.has_class("grid-tile") or ch.has_class("grid-tile-empty")
                ]
                for slot, col_box in enumerate(tiles_in_row):
                    col_box.styles.width = tile_cols
                    col_box.styles.height = row_h + cap_rows
                    sub = list(col_box.children)
                    if slot < len(blocks) and slot < len(caps):
                        im, cap_w = blocks[slot], caps[slot]
                        im._max_cols = tile_cols
                        im._max_rows = row_h
                        im.styles.width = tile_cols
                        im.styles.height = row_h
                        im.set_fold_hint(tile_cols)
                        im._repaint()
                        item_index = plan["row_items"][i][slot]
                        lines = _wrap_caption(self._items[item_index][2], tile_cols)
                        cap_w.update("\n".join(lines + [""] * (cap_rows - len(lines))))
                        cap_w.styles.width = tile_cols
                        cap_w.styles.height = cap_rows
                    else:
                        for sub_w in sub:
                            sub_w.styles.width = tile_cols
                            sub_w.styles.height = (
                                row_h if len(sub) > 1 and sub_w is sub[0] else cap_rows
                            )
                for cb in row.children:
                    if cb.has_class("grid-col-gutter"):
                        cb.styles.height = row_h + cap_rows
            self.refresh(layout=True)
            return

        # Topology changed (e.g. columns clamped 4 -> 2 across a narrow resize):
        # build new nodes first, hide old rows/gaps before mounting so layout
        # never sees old + new rows together, then prune old nodes via app loop.
        old_gaps = [ch for ch in self.children if ch.has_class("grid-row-gap")]
        old_nodes = [*self._rows, *old_gaps]
        for node in old_nodes:
            node.display = False

        new_nodes, new_rows, new_blocks, new_caps = self._build_flow(plan)
        self._plan_shape = plan["shape"]
        self._rows = new_rows
        self._row_blocks = new_blocks
        self._row_captions = new_caps
        self.styles.height = max(1, int(plan["total_height"]))
        if not self.is_mounted:
            return
        try:
            self.mount(*new_nodes)
        except Exception:
            for node in old_nodes:
                node.display = True
            return
        for node in old_nodes:
            node.remove()
        self.refresh(layout=True)

    def on_resize(self, event: object) -> None:
        self.refit_width(self._avail_width())

    def set_navigation_visible(self, visible: bool) -> None:
        super().set_navigation_visible(visible)
        self._navigation_visible = visible
        for blocks in self._row_blocks:
            for im in blocks:
                im.set_navigation_visible(visible)
        self.refresh()

    def all_image_blocks(self) -> list[ImageBlock]:
        """Every tile ImageBlock in row-major order (test/inspection seam)."""
        return [im for row in self._row_blocks for im in row]
