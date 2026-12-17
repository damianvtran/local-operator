"""Strictly read-only visual deliverable preview renderer for completion verification.

Copies the requested file into a private temporary directory before rendering so
neither LibreOffice lock files, PDF page rasters, nor user-profile mutations ever
touch the user's workspace or collide with an open desktop Office session.

Supported deliverable formats:

* Raster images: ``.png``, ``.jpg``, ``.jpeg``, ``.webp``, ``.gif``, ``.bmp``
* Documents: ``.pdf`` (via ``pdftoppm`` with ``gs`` fallback)
* Office documents: ``.pptx``, ``.ppt``, ``.docx``, ``.doc``, ``.xlsx``,
  ``.xls``, ``.odp``, ``.odt``, ``.ods`` (via headless ``soffice`` with an
  isolated ``UserInstallation`` profile and process-group kill, then PDF raster)
* Vector graphics: ``.svg`` (via ``rsvg-convert``, ``cairosvg``, or ``soffice``)
* Video deliverables: ``.mp4``, ``.mkv``, ``.mov``, ``.webm``, ``.avi``, ``.m4v``
  (read-only ``ffprobe`` stream metadata + up to 6 evenly spaced ``ffmpeg``
  frames packed into a labeled 2x3 timestamped contact sheet inside the private
  temporary directory)

Every rendered image is bounded to crisp, model-safe dimensions (``<= 1280`` px
long edge, compact PNG/JPEG bytes) through :func:`local_operator.imaging.bound_image_for_model`,
and the temporary directory is unconditionally removed in ``finally``.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from local_operator.harness.pdf_pages import pdf_page_count
from local_operator.harness.types import ImageContent
from local_operator.helpers import pillow_image_module
from local_operator.imaging import (
    IMAGE_INGEST_MAX_EDGE,
    IMAGE_MAX_PIXELS,
    IMAGE_SCREEN_MAX_EDGE,
    bound_image_for_model,
)
from local_operator.media import sniff_image
from local_operator.procstate import (
    detached_popen_kwargs,
    is_windows,
    terminate_process_tree,
)

#: Hard upper bound on input deliverable size copied for preview rendering.
MAX_PREVIEW_FILE_BYTES = 50 * 1024 * 1024
#: Hard upper bound on read-only video deliverables probed/sampled in place.
MAX_VIDEO_PREVIEW_FILE_BYTES = 512 * 1024 * 1024
#: Maximum pages rendered as individual full-resolution images; requests for
#: more than 4 pages (up to :data:`DEFAULT_MAX_PREVIEW_PAGES`) pack into 2x3
#: labeled contact-sheet grids (at most 4 grid images per call).
MAX_FULL_RES_PREVIEW_PAGES = 4
#: Default and hard ceiling on rendered pages per preview call (4 grids x 6).
DEFAULT_MAX_PREVIEW_PAGES = 24
#: Contact-sheet grid geometry (2 rows x 3 cols = 6 labeled cells per grid).
CONTACT_SHEET_ROWS = 2
CONTACT_SHEET_COLS = 3
CONTACT_SHEET_CELLS = CONTACT_SHEET_ROWS * CONTACT_SHEET_COLS
#: Default per-preview wall timeout (seconds).
DEFAULT_PREVIEW_TIMEOUT_S = 20.0
#: Bounded timeout for ``ffprobe`` metadata inspection (seconds).
DEFAULT_FFPROBE_TIMEOUT_S = 10.0
#: Evenly spaced duration fractions sampled into a 2x3 video contact sheet.
VIDEO_SAMPLE_FRACTIONS: tuple[float, ...] = (0.05, 0.22, 0.40, 0.58, 0.76, 0.94)
#: Raster DPI for individual PDF/SVG page rendering (crisp legible text).
DEFAULT_PREVIEW_DPI = 150
#: Raster DPI for multi-page contact-sheet overview grids (fast & compact).
CONTACT_SHEET_DPI = 110
#: Native-res DPI used when ``crop`` zooms into a single page/SVG region
#: BEFORE downscaling through ``bound_image_for_model``.
CROP_PREVIEW_DPI = 200

RASTER_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})
PDF_EXTENSIONS: frozenset[str] = frozenset({".pdf"})
OFFICE_EXTENSIONS: frozenset[str] = frozenset(
    {".pptx", ".ppt", ".docx", ".doc", ".xlsx", ".xls", ".odp", ".odt", ".ods"}
)
SVG_EXTENSIONS: frozenset[str] = frozenset({".svg"})
VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"})
SUPPORTED_PREVIEW_EXTENSIONS: frozenset[str] = (
    RASTER_EXTENSIONS | PDF_EXTENSIONS | OFFICE_EXTENSIONS | SVG_EXTENSIONS | VIDEO_EXTENSIONS
)


class PreviewRenderError(RuntimeError):
    """Error raised when a deliverable preview renderer fails."""


class PreviewUnavailableError(PreviewRenderError):
    """Error raised when a required preview binary (e.g. ``ffmpeg``/``ffprobe``) is missing."""


#: Minimal non-credential environment variables preserved for preview subprocesses.
_SAFE_RENDER_ENV_KEYS: tuple[str, ...] = ("PATH", "LANG", "LC_ALL", "TZ")
#: Additional Windows runtime variables required to spawn headless tools cleanly.
_WINDOWS_RENDER_ENV_KEYS: tuple[str, ...] = ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT")


@dataclass(frozen=True)
class PreviewRenderResult:
    """Outcome of :func:`render_deliverable_preview`."""

    images: list[ImageContent]
    summary: str
    rendered_pages: tuple[int, ...] = ()
    total_pages: int | None = None
    renderer: str | None = None
    error: str | None = None
    not_dispatched: bool = False
    preview_unavailable: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.images)

    def as_pair(self) -> tuple[list[ImageContent], str]:
        return self.images, self.summary


def _kill_process_group(pid: int | None) -> None:
    """Best-effort cross-platform termination of a preview subprocess tree."""
    if pid is None or pid <= 0:
        return
    try:
        terminate_process_tree(pid, force=True)
    except Exception:  # noqa: BLE001 — best-effort cleanup
        pass


def _isolated_render_env(tmp_root: Path) -> dict[str, str]:
    """Build a credential-free subprocess env whose home/cache live inside ``tmp_root``."""
    keys = _SAFE_RENDER_ENV_KEYS
    if is_windows():
        keys = (*keys, *_WINDOWS_RENDER_ENV_KEYS)
    env: dict[str, str] = {}
    if is_windows():
        # Windows env names can vary in casing (e.g. ``SystemRoot`` vs ``SYSTEMROOT``).
        upper_map = {k.upper(): (k, v) for k, v in os.environ.items() if v}
        for key in keys:
            found = upper_map.get(key.upper())
            if found is not None:
                env[found[0]] = found[1]
    else:
        for key in keys:
            val = os.environ.get(key)
            if val:
                env[key] = val

    lo_home = tmp_root / "home"
    xdg_config = tmp_root / "xdg_config"
    xdg_cache = tmp_root / "xdg_cache"
    lo_home.mkdir(exist_ok=True)
    xdg_config.mkdir(exist_ok=True)
    xdg_cache.mkdir(exist_ok=True)
    env["HOME"] = str(lo_home)
    env["TMPDIR"] = str(tmp_root)
    env["XDG_CONFIG_HOME"] = str(xdg_config)
    env["XDG_CACHE_HOME"] = str(xdg_cache)
    if is_windows():
        env["TEMP"] = str(tmp_root)
        env["TMP"] = str(tmp_root)
        env["USERPROFILE"] = str(lo_home)
    return env


def _run_isolated_subprocess(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_s: float,
) -> tuple[int, bytes, bytes, bool]:
    """Run ``argv`` in an isolated process group/tree and reap it on exit."""
    effective_timeout = max(0.25, float(timeout_s))
    proc = subprocess.Popen(
        list(argv),
        cwd=str(cwd),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **detached_popen_kwargs(),
    )
    timed_out = False
    stdout_bytes = b""
    stderr_bytes = b""
    try:
        stdout_bytes, stderr_bytes = proc.communicate(timeout=effective_timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_group(proc.pid)
        try:
            stdout_bytes, stderr_bytes = proc.communicate(timeout=2.0)
        except Exception:  # noqa: BLE001 — best-effort drain after group SIGKILL
            pass
    except BaseException:
        _kill_process_group(proc.pid)
        try:
            proc.wait(timeout=2.0)
        except Exception:  # noqa: BLE001
            pass
        raise
    finally:
        # Guarantee no lingering child processes remain in the isolated group
        # (e.g. LibreOffice ``oosplash`` helper workers).
        _kill_process_group(proc.pid)
        if proc.poll() is None:
            try:
                proc.wait(timeout=2.0)
            except Exception:  # noqa: BLE001
                pass
    returncode = proc.returncode if proc.returncode is not None else -1
    return returncode, stdout_bytes, stderr_bytes, timed_out


def validate_crop_box(
    crop: Sequence[float] | None,
) -> tuple[float, float, float, float] | None:
    """Validate an optional normalized ``[x1, y1, x2, y2]`` crop box in ``0.0..1.0``."""
    if crop is None:
        return None
    if isinstance(crop, (str, bytes)) or not isinstance(crop, Sequence) or len(crop) != 4:
        raise ValueError("crop must be a 4-number array [x1, y1, x2, y2] in 0.0..1.0")
    coords: list[float] = []
    for item in crop:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError("crop coordinates must be finite numbers in 0.0..1.0")
        val = float(item)
        if not math.isfinite(val):
            raise ValueError("crop coordinates must be finite numbers in 0.0..1.0")
        coords.append(val)
    x1, y1, x2, y2 = coords
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError(
            "crop must satisfy 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0 "
            f"(got [{x1}, {y1}, {x2}, {y2}])"
        )
    return (x1, y1, x2, y2)


def crop_image_bytes(
    raw_bytes: bytes,
    crop: tuple[float, float, float, float],
) -> tuple[bytes, tuple[int, int], tuple[int, int]]:
    """Crop native raster bytes using normalized ``(x1, y1, x2, y2)`` BEFORE downscaling."""
    x1, y1, x2, y2 = validate_crop_box(crop) or crop
    image_mod = pillow_image_module()
    if image_mod is None:
        raise ValueError("Pillow is required to crop preview images")
    with image_mod.open(io.BytesIO(raw_bytes)) as img:
        width, height = img.size
        if width <= 0 or height <= 0 or width * height > IMAGE_MAX_PIXELS:
            raise ValueError(f"unsupported or oversized image dimensions: {width}x{height}")
        left = max(0, min(width - 1, int(math.floor(x1 * width))))
        top = max(0, min(height - 1, int(math.floor(y1 * height))))
        right = max(left + 1, min(width, int(math.ceil(x2 * width))))
        bottom = max(top + 1, min(height, int(math.ceil(y2 * height))))
        cropped = img.crop((left, top, right, bottom))
        out_size = cropped.size
        buf = io.BytesIO()
        cropped.save(buf, format="PNG")
        return buf.getvalue(), (width, height), out_size


def bound_preview_image(
    raw_bytes: bytes,
    *,
    max_edge: int = IMAGE_INGEST_MAX_EDGE,
    crop: tuple[float, float, float, float] | None = None,
) -> tuple[ImageContent, int, int]:
    """Decode, optionally crop at native resolution, and bound raster image bytes."""
    image_mod = pillow_image_module()
    if image_mod is None:
        raise ValueError("Pillow is required to bound preview images")

    payload_in = raw_bytes
    validated_crop = validate_crop_box(crop)
    if validated_crop is not None:
        # Crop native pixels BEFORE downscaling through ``bound_image_for_model``
        # so fine chart labels, seams, and borders stay pixel-sharp.
        payload_in, _orig_size, _crop_size = crop_image_bytes(payload_in, validated_crop)

    info = sniff_image(payload_in)
    if info is None:
        # Support BMP (and other Pillow-readable rasters) by transcoding safely
        # in-memory to PNG after checking header dimensions against bomb limits.
        with image_mod.open(io.BytesIO(payload_in)) as img:
            width, height = img.size
            if width <= 0 or height <= 0 or width * height > IMAGE_MAX_PIXELS:
                raise ValueError(f"unsupported or oversized image dimensions: {width}x{height}")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            payload_in = buf.getvalue()
        info = sniff_image(payload_in)
        if info is None:
            raise ValueError("file is not a recognised image format")

    bounded_bytes, media_type, _summary = bound_image_for_model(payload_in, info, max_edge=max_edge)
    bound_info = sniff_image(bounded_bytes)
    if bound_info is None or bound_info.width is None or bound_info.height is None:
        raise ValueError("bounded preview image did not report readable dimensions")
    return (
        ImageContent(
            data=base64.b64encode(bounded_bytes).decode("ascii"),
            mime_type=media_type,
        ),
        bound_info.width,
        bound_info.height,
    )


def _normalize_pages(
    pages: Sequence[int] | str, max_pages: int = DEFAULT_MAX_PREVIEW_PAGES
) -> tuple[int, ...] | Literal["all"]:
    cap = max(1, min(int(max_pages), DEFAULT_MAX_PREVIEW_PAGES))
    if isinstance(pages, str):
        if pages.strip().lower() == "all":
            return "all"
        raise ValueError(
            "pages must be 'all' or a non-empty list of positive integers "
            f"(1..{DEFAULT_MAX_PREVIEW_PAGES})"
        )
    if not pages:
        return (1,)
    normalized: list[int] = []
    seen: set[int] = set()
    for page in pages:
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            raise ValueError("pages must contain positive integers (>= 1)")
        if page not in seen:
            seen.add(page)
            normalized.append(page)
        if len(normalized) >= cap:
            break
    return tuple(normalized)


def _load_badge_font(size: int = 18) -> object:
    """Load a crisp Pillow font for contact-sheet ``P1``..``P24`` badges."""
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Older Pillow fallback without ``size`` kwarg.
        return ImageFont.load_default()


def _compose_labeled_contact_sheets(
    labeled_rasters: Sequence[tuple[str, bytes]],
    *,
    max_edge: int = IMAGE_SCREEN_MAX_EDGE,
    crop: tuple[float, float, float, float] | None = None,
    compact_cols: bool = False,
    span_formatter: Callable[[Sequence[str]], str] | None = None,
) -> tuple[list[ImageContent], list[str]]:
    """Pack labeled raster frames/pages into 2x3 contact-sheet grids."""
    image_mod = pillow_image_module()
    if image_mod is None:
        raise ValueError("Pillow is required to compose contact-sheet previews")
    from PIL import ImageDraw, ImageOps

    grids: list[ImageContent] = []
    grid_notes: list[str] = []
    resampling = getattr(getattr(image_mod, "Resampling", image_mod), "LANCZOS", 1)
    font = _load_badge_font(18)

    for grid_index, start in enumerate(range(0, len(labeled_rasters), CONTACT_SHEET_CELLS), 1):
        chunk = labeled_rasters[start : start + CONTACT_SHEET_CELLS]
        decoded_cells: list[tuple[str, object]] = []
        aspect_ratios: list[float] = []
        for label, raw_bytes in chunk:
            with image_mod.open(io.BytesIO(raw_bytes)) as src_img:
                w, h = src_img.size
                if w <= 0 or h <= 0 or w * h > IMAGE_MAX_PIXELS:
                    raise ValueError(
                        f"unsupported or oversized frame {label!r} dimensions: {w}x{h}"
                    )
                if src_img.mode in ("RGBA", "LA") or (
                    src_img.mode == "P" and "transparency" in src_img.info
                ):
                    rgba = src_img.convert("RGBA")
                    bg = image_mod.new("RGB", rgba.size, (255, 255, 255))
                    bg.paste(rgba, mask=rgba.split()[-1])
                    rgb = bg
                else:
                    rgb = src_img.convert("RGB")
                decoded_cells.append((label, rgb))
                aspect_ratios.append(h / max(1, w))

        # Adaptive cell height keeps both 16:9 slide decks/videos and US-Letter PDFs
        # crisp inside the 1280px long-edge budget with zero extra downscale.
        cell_w = 408
        median_ratio = sorted(aspect_ratios)[len(aspect_ratios) // 2] if aspect_ratios else 0.75
        cell_h = min(560, max(240, int(round(cell_w * median_ratio))))
        margin = 10
        gap = 10
        cols = (
            min(CONTACT_SHEET_COLS, max(1, len(decoded_cells)))
            if compact_cols
            else CONTACT_SHEET_COLS
        )
        rows = 1 if len(decoded_cells) <= cols else CONTACT_SHEET_ROWS
        canvas_w = margin * 2 + cols * cell_w + (cols - 1) * gap
        canvas_h = margin * 2 + rows * cell_h + (rows - 1) * gap

        canvas = image_mod.new("RGB", (canvas_w, canvas_h), (241, 245, 249))
        draw = ImageDraw.Draw(canvas)

        for idx, (label, pil_img) in enumerate(decoded_cells):
            r, c = divmod(idx, cols)
            x0 = margin + c * (cell_w + gap)
            y0 = margin + r * (cell_h + gap)
            x1 = x0 + cell_w
            y1 = y0 + cell_h
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(255, 255, 255), outline=(203, 213, 225))
            fitted = ImageOps.contain(
                pil_img,  # type: ignore[arg-type]
                (cell_w - 4, cell_h - 4),
                method=resampling,
            )
            paste_x = x0 + (cell_w - fitted.size[0]) // 2
            paste_y = y0 + (cell_h - fitted.size[1]) // 2
            canvas.paste(fitted, (paste_x, paste_y))

            bbox = draw.textbbox((0, 0), label, font=font)  # type: ignore[arg-type]
            text_w = max(1, int(bbox[2] - bbox[0]))
            text_h = max(1, int(bbox[3] - bbox[1]))
            pad_x, pad_y = 7, 4
            bx0, by0 = x0 + 4, y0 + 4
            bx1 = min(x1 - 2, bx0 + text_w + pad_x * 2)
            by1 = min(y1 - 2, by0 + text_h + pad_y * 2)
            draw.rectangle((bx0, by0, bx1, by1), fill=(15, 23, 42))
            draw.text(
                (bx0 + pad_x - int(bbox[0]), by0 + pad_y - int(bbox[1])),
                label,
                fill=(255, 255, 255),
                font=font,  # type: ignore[arg-type]
            )

        out_buf = io.BytesIO()
        canvas.save(out_buf, format="PNG")
        bounded_grid, gw, gh = bound_preview_image(out_buf.getvalue(), max_edge=max_edge, crop=crop)
        grids.append(bounded_grid)
        chunk_labels = [lbl for lbl, _ in chunk]
        if span_formatter is not None:
            span = span_formatter(chunk_labels)
        elif len(chunk_labels) == 1:
            span = chunk_labels[0]
        else:
            span = f"{chunk_labels[0]}..{chunk_labels[-1]}"
        grid_notes.append(f"grid{grid_index}:{span}({gw}x{gh})")

    return grids, grid_notes


def _compose_contact_sheets(
    page_rasters: Sequence[tuple[int, bytes]],
    *,
    max_edge: int = IMAGE_SCREEN_MAX_EDGE,
) -> tuple[list[ImageContent], list[str]]:
    """Pack rendered pages into labeled 2x3 contact-sheet grids (at most 4 grids)."""

    def _page_span(labels: Sequence[str]) -> str:
        nums = [int(lbl[1:]) for lbl in labels]
        if len(nums) == 1:
            return f"P{nums[0]}"
        if nums == list(range(nums[0], nums[-1] + 1)):
            return f"P{nums[0]}-P{nums[-1]}"
        return ",".join(f"P{n}" for n in nums)

    labeled = [(f"P{page_num}", raw_bytes) for page_num, raw_bytes in page_rasters]
    return _compose_labeled_contact_sheets(
        labeled, max_edge=max_edge, compact_cols=False, span_formatter=_page_span
    )


def _find_soffice() -> str | None:
    for candidate in ("soffice", "libreoffice"):
        found = shutil.which(candidate)
        if found:
            return found
    mac_path = Path("/Applications/LibreOffice.app/Contents/MacOS/soffice")
    if mac_path.is_file():
        return str(mac_path)
    return None


def _render_pdf_pages(
    pdf_path: Path,
    *,
    tmp_root: Path,
    env: dict[str, str],
    pages: tuple[int, ...] | Literal["all"],
    max_pages: int = DEFAULT_MAX_PREVIEW_PAGES,
    crop: tuple[float, float, float, float] | None = None,
    deadline: float,
    max_edge: int,
    contact_sheet_max_edge: int | None = None,
    display_name: str,
    renderer_prefix: str = "",
) -> PreviewRenderResult:
    try:
        raw_pdf = pdf_path.read_bytes()
    except OSError as error:
        msg = f"Failed to read PDF for preview ({display_name}): {error}"
        return PreviewRenderResult(images=[], summary=msg, error=msg)

    cap = max(1, min(int(max_pages), DEFAULT_MAX_PREVIEW_PAGES))
    total_pages = pdf_page_count(raw_pdf)
    if pages == "all":
        if total_pages is not None:
            if total_pages <= 0:
                msg = f"PDF {display_name!r} has no renderable pages."
                return PreviewRenderResult(images=[], summary=msg, total_pages=0, error=msg)
            requested: tuple[int, ...] = tuple(range(1, min(total_pages, cap) + 1))
        else:
            requested = (1,)
    else:
        requested = pages[:cap]
        if total_pages is not None:
            if total_pages <= 0:
                msg = f"PDF {display_name!r} has no renderable pages."
                return PreviewRenderResult(images=[], summary=msg, total_pages=0, error=msg)
            requested = tuple(p for p in requested if 1 <= p <= total_pages)
            if not requested:
                msg = (
                    f"Requested page(s) {list(pages)} out of range for {display_name!r} "
                    f"(document has {total_pages} page(s))."
                )
                return PreviewRenderResult(
                    images=[],
                    summary=msg,
                    total_pages=total_pages,
                    error=msg,
                    not_dispatched=True,
                )

    if crop is not None and len(requested) != 1:
        msg = (
            "Invalid preview arguments: 'crop' can only be used with a single page "
            "(e.g. pages=[1]) or raster image."
        )
        return PreviewRenderResult(
            images=[],
            summary=msg,
            total_pages=total_pages,
            error=msg,
            not_dispatched=True,
        )

    pdftoppm = shutil.which("pdftoppm")
    gs = shutil.which("gs")
    if not pdftoppm and not gs:
        msg = (
            f"Unable to render PDF preview for {display_name!r}: neither 'pdftoppm' nor 'gs' "
            "is installed on PATH."
        )
        return PreviewRenderResult(
            images=[],
            summary=msg,
            total_pages=total_pages,
            error=msg,
            not_dispatched=True,
            preview_unavailable=True,
        )

    use_contact_sheet = len(requested) > MAX_FULL_RES_PREVIEW_PAGES
    dpi = (
        CROP_PREVIEW_DPI
        if crop is not None
        else CONTACT_SHEET_DPI if use_contact_sheet else DEFAULT_PREVIEW_DPI
    )
    renderer_name = f"{renderer_prefix}pdftoppm" if pdftoppm else f"{renderer_prefix}gs"
    rendered_images: list[ImageContent] = []
    rendered_page_nums: list[int] = []
    dims_notes: list[str] = []
    sheet_rasters: list[tuple[int, bytes]] = []

    is_contiguous = len(requested) > 1 and requested == tuple(
        range(requested[0], requested[-1] + 1)
    )
    if use_contact_sheet and is_contiguous:
        remaining = deadline - time.monotonic()
        if remaining <= 0.25:
            msg = f"Timed out rendering contact-sheet preview of {display_name!r}."
            return PreviewRenderResult(
                images=[],
                summary=msg,
                total_pages=total_pages,
                renderer=renderer_name,
                error=msg,
            )
        if pdftoppm:
            prefix = tmp_root / "sheet_page"
            argv = [
                pdftoppm,
                "-png",
                "-r",
                str(dpi),
                "-f",
                str(requested[0]),
                "-l",
                str(requested[-1]),
                str(pdf_path),
                str(prefix),
            ]
            rc, _out, err, timed_out = _run_isolated_subprocess(
                argv, cwd=tmp_root, env=env, timeout_s=remaining
            )
            if timed_out:
                msg = (
                    f"Timed out rendering contact-sheet preview of {display_name!r} with pdftoppm."
                )
                return PreviewRenderResult(
                    images=[],
                    summary=msg,
                    total_pages=total_pages,
                    renderer=renderer_name,
                    error=msg,
                )
            if rc != 0:
                detail = err.decode("utf-8", errors="replace").strip()[:240]
                msg = (
                    f"pdftoppm failed on contact-sheet preview of {display_name!r} "
                    f"(exit {rc}): {detail or 'no output produced'}"
                )
                return PreviewRenderResult(
                    images=[],
                    summary=msg,
                    total_pages=total_pages,
                    renderer=renderer_name,
                    error=msg,
                )
            for page_num in requested:
                page_re = re.compile(rf"^sheet_page-0*{page_num}\.png$")
                matches = sorted(
                    p for p in tmp_root.iterdir() if p.is_file() and page_re.match(p.name)
                )
                if not matches:
                    msg = (
                        f"pdftoppm produced no output for page {page_num} of {display_name!r} "
                        "during contact-sheet rendering."
                    )
                    return PreviewRenderResult(
                        images=[],
                        summary=msg,
                        rendered_pages=tuple(rendered_page_nums),
                        total_pages=total_pages,
                        renderer=renderer_name,
                        error=msg,
                    )
                sheet_rasters.append((page_num, matches[0].read_bytes()))
                rendered_page_nums.append(page_num)
        else:
            assert gs is not None
            pattern = tmp_root / "gs_sheet_%d.png"
            argv = [
                gs,
                "-dSAFER",
                "-dBATCH",
                "-dNOPAUSE",
                "-q",
                "-sDEVICE=png16m",
                f"-r{dpi}",
                f"-dFirstPage={requested[0]}",
                f"-dLastPage={requested[-1]}",
                f"-sOutputFile={pattern}",
                str(pdf_path),
            ]
            rc, _out, err, timed_out = _run_isolated_subprocess(
                argv, cwd=tmp_root, env=env, timeout_s=remaining
            )
            if timed_out:
                msg = f"Timed out rendering contact-sheet preview of {display_name!r} with gs."
                return PreviewRenderResult(
                    images=[],
                    summary=msg,
                    total_pages=total_pages,
                    renderer=renderer_name,
                    error=msg,
                )
            if rc != 0:
                detail = err.decode("utf-8", errors="replace").strip()[:240]
                msg = (
                    f"Ghostscript failed on contact-sheet preview of {display_name!r} "
                    f"(exit {rc}): {detail or 'no output produced'}"
                )
                return PreviewRenderResult(
                    images=[],
                    summary=msg,
                    total_pages=total_pages,
                    renderer=renderer_name,
                    error=msg,
                )
            # Ghostscript numbers %d starting from 1 for the extracted slice.
            for idx, page_num in enumerate(requested, 1):
                candidate = tmp_root / f"gs_sheet_{idx}.png"
                if not candidate.is_file():
                    msg = (
                        f"Ghostscript produced no output for page {page_num} of {display_name!r} "
                        "during contact-sheet rendering."
                    )
                    return PreviewRenderResult(
                        images=[],
                        summary=msg,
                        rendered_pages=tuple(rendered_page_nums),
                        total_pages=total_pages,
                        renderer=renderer_name,
                        error=msg,
                    )
                sheet_rasters.append((page_num, candidate.read_bytes()))
                rendered_page_nums.append(page_num)
    else:
        for page_num in requested:
            remaining = deadline - time.monotonic()
            if remaining <= 0.25:
                msg = f"Timed out rendering preview of {display_name!r} before page {page_num}."
                return PreviewRenderResult(
                    images=rendered_images,
                    summary=msg,
                    rendered_pages=tuple(rendered_page_nums),
                    total_pages=total_pages,
                    renderer=renderer_name,
                    error=msg,
                )
            out_png: Path | None = None
            if pdftoppm:
                prefix = tmp_root / f"page_{page_num}"
                argv = [
                    pdftoppm,
                    "-png",
                    "-r",
                    str(dpi),
                    "-f",
                    str(page_num),
                    "-l",
                    str(page_num),
                    "-singlefile",
                    str(pdf_path),
                    str(prefix),
                ]
                rc, _out, err, timed_out = _run_isolated_subprocess(
                    argv, cwd=tmp_root, env=env, timeout_s=remaining
                )
                if timed_out:
                    msg = f"Timed out rendering page {page_num} of {display_name!r} with pdftoppm."
                    return PreviewRenderResult(
                        images=rendered_images,
                        summary=msg,
                        rendered_pages=tuple(rendered_page_nums),
                        total_pages=total_pages,
                        renderer=renderer_name,
                        error=msg,
                    )
                candidate = tmp_root / f"page_{page_num}.png"
                if rc == 0 and candidate.is_file():
                    out_png = candidate
                else:
                    # Some older poppler builds ignore ``-singlefile`` and append ``-<page>.png``.
                    # Match exact page number so ``page_1`` can never match ``page_10.png``.
                    page_re = re.compile(rf"^page_{page_num}-0*{page_num}\.png$")
                    matches = sorted(
                        p for p in tmp_root.iterdir() if p.is_file() and page_re.match(p.name)
                    )
                    if rc == 0 and matches:
                        out_png = matches[0]
                    else:
                        detail = err.decode("utf-8", errors="replace").strip()[:240]
                        msg = (
                            f"pdftoppm failed on page {page_num} of {display_name!r} "
                            f"(exit {rc}): {detail or 'no output produced'}"
                        )
                        return PreviewRenderResult(
                            images=rendered_images,
                            summary=msg,
                            rendered_pages=tuple(rendered_page_nums),
                            total_pages=total_pages,
                            renderer=renderer_name,
                            error=msg,
                        )
            else:
                assert gs is not None
                candidate = tmp_root / f"gs_page_{page_num}.png"
                argv = [
                    gs,
                    "-dSAFER",
                    "-dBATCH",
                    "-dNOPAUSE",
                    "-q",
                    "-sDEVICE=png16m",
                    f"-r{dpi}",
                    f"-dFirstPage={page_num}",
                    f"-dLastPage={page_num}",
                    f"-sOutputFile={candidate}",
                    str(pdf_path),
                ]
                rc, _out, err, timed_out = _run_isolated_subprocess(
                    argv, cwd=tmp_root, env=env, timeout_s=remaining
                )
                if timed_out:
                    msg = f"Timed out rendering page {page_num} of {display_name!r} with gs."
                    return PreviewRenderResult(
                        images=rendered_images,
                        summary=msg,
                        rendered_pages=tuple(rendered_page_nums),
                        total_pages=total_pages,
                        renderer=renderer_name,
                        error=msg,
                    )
                if rc != 0 or not candidate.is_file():
                    detail = err.decode("utf-8", errors="replace").strip()[:240]
                    msg = (
                        f"Ghostscript failed on page {page_num} of {display_name!r} "
                        f"(exit {rc}): {detail or 'no output produced'}"
                    )
                    return PreviewRenderResult(
                        images=rendered_images,
                        summary=msg,
                        rendered_pages=tuple(rendered_page_nums),
                        total_pages=total_pages,
                        renderer=renderer_name,
                        error=msg,
                    )
                out_png = candidate

            raw_page_bytes = out_png.read_bytes()
            if use_contact_sheet:
                sheet_rasters.append((page_num, raw_page_bytes))
                rendered_page_nums.append(page_num)
            else:
                try:
                    bounded_img, width, height = bound_preview_image(
                        raw_page_bytes, max_edge=max_edge, crop=crop
                    )
                except Exception as error:  # noqa: BLE001
                    msg = f"Failed to bound rendered page {page_num} of {display_name!r}: {error}"
                    return PreviewRenderResult(
                        images=rendered_images,
                        summary=msg,
                        rendered_pages=tuple(rendered_page_nums),
                        total_pages=total_pages,
                        renderer=renderer_name,
                        error=msg,
                    )
                rendered_images.append(bounded_img)
                rendered_page_nums.append(page_num)
                dims_notes.append(f"p{page_num}:{width}x{height}")

    if use_contact_sheet:
        sheet_edge = (
            contact_sheet_max_edge if contact_sheet_max_edge is not None else IMAGE_SCREEN_MAX_EDGE
        )
        try:
            grid_images, grid_notes = _compose_contact_sheets(sheet_rasters, max_edge=sheet_edge)
        except Exception as error:  # noqa: BLE001
            msg = f"Failed composing contact-sheet preview of {display_name!r}: {error}"
            return PreviewRenderResult(
                images=[],
                summary=msg,
                rendered_pages=tuple(rendered_page_nums),
                total_pages=total_pages,
                renderer=renderer_name,
                error=msg,
            )
        total_note = f" of {total_pages}" if total_pages is not None else ""
        summary = (
            f"Rendered 2x3 contact-sheet preview of {display_name} via {renderer_name}: "
            f"{len(rendered_page_nums)} page(s){total_note} in {len(grid_images)} grid(s) "
            f"({', '.join(grid_notes)}). Call render_preview with a single page (e.g. pages=[1]) "
            "or crop=[x1,y1,x2,y2] to inspect fine details at full resolution."
        )
        return PreviewRenderResult(
            images=grid_images,
            summary=summary,
            rendered_pages=tuple(rendered_page_nums),
            total_pages=total_pages,
            renderer=renderer_name,
        )

    page_desc = ", ".join(str(p) for p in rendered_page_nums)
    total_note = f" of {total_pages}" if total_pages is not None else ""
    crop_note = (
        f" crop=[{crop[0]:.2f},{crop[1]:.2f},{crop[2]:.2f},{crop[3]:.2f}]@{dpi}dpi"
        if crop is not None
        else ""
    )
    summary = (
        f"Rendered preview of {display_name} via {renderer_name}: "
        f"page(s) {page_desc}{total_note}{crop_note} ({', '.join(dims_notes)})."
    )
    return PreviewRenderResult(
        images=rendered_images,
        summary=summary,
        rendered_pages=tuple(rendered_page_nums),
        total_pages=total_pages,
        renderer=renderer_name,
    )


def _convert_office_to_pdf(
    copied_file: Path,
    *,
    tmp_root: Path,
    env: dict[str, str],
    timeout_s: float,
    display_name: str,
) -> tuple[Path | None, str | None, bool]:
    """Convert an Office file in ``tmp_root`` to PDF using an isolated LibreOffice profile."""
    soffice = _find_soffice()
    if soffice is None:
        return (
            None,
            (
                f"Unable to render Office preview for {display_name!r}: neither 'soffice' "
                "nor 'libreoffice' is installed on PATH."
            ),
            True,
        )
    profile_dir = tmp_root / "lo_profile"
    profile_dir.mkdir(exist_ok=True)
    argv = [
        soffice,
        "--headless",
        "--nologo",
        "--nodefault",
        "--nofirststartwizard",
        "--norestore",
        f"-env:UserInstallation={profile_dir.resolve().as_uri()}",
        "--convert-to",
        "pdf",
        "--outdir",
        str(tmp_root),
        str(copied_file),
    ]
    rc, _out, err, timed_out = _run_isolated_subprocess(
        argv, cwd=tmp_root, env=env, timeout_s=timeout_s
    )
    if timed_out:
        return (
            None,
            f"Timed out converting {display_name!r} to PDF with LibreOffice ({timeout_s:.1f}s).",
            False,
        )
    expected_pdf = tmp_root / f"{copied_file.stem}.pdf"
    if rc == 0 and expected_pdf.is_file():
        return expected_pdf, None, False
    pdfs = sorted(tmp_root.glob("*.pdf"))
    if rc == 0 and pdfs:
        return pdfs[0], None, False
    detail = err.decode("utf-8", errors="replace").strip()[:240]
    return (
        None,
        f"LibreOffice failed converting {display_name!r} to PDF (exit {rc}): "
        f"{detail or 'no PDF produced'}",
        False,
    )


def _render_svg(
    copied_svg: Path,
    *,
    tmp_root: Path,
    env: dict[str, str],
    deadline: float,
    max_edge: int,
    display_name: str,
    crop: tuple[float, float, float, float] | None = None,
) -> PreviewRenderResult:
    dpi = CROP_PREVIEW_DPI if crop is not None else DEFAULT_PREVIEW_DPI
    rsvg = shutil.which("rsvg-convert")
    if rsvg:
        out_png = tmp_root / "svg_preview.png"
        argv = [
            rsvg,
            "-f",
            "png",
            "--dpi-x",
            str(dpi),
            "--dpi-y",
            str(dpi),
            "-o",
            str(out_png),
            str(copied_svg),
        ]
        rc, _out, err, timed_out = _run_isolated_subprocess(
            argv, cwd=tmp_root, env=env, timeout_s=deadline - time.monotonic()
        )
        if timed_out:
            msg = f"Timed out rendering SVG {display_name!r} with rsvg-convert."
            return PreviewRenderResult(images=[], summary=msg, renderer="rsvg-convert", error=msg)
        if rc == 0 and out_png.is_file():
            try:
                bounded_img, width, height = bound_preview_image(
                    out_png.read_bytes(), max_edge=max_edge, crop=crop
                )
            except Exception as error:  # noqa: BLE001
                msg = f"Failed to bound rendered SVG {display_name!r}: {error}"
                return PreviewRenderResult(
                    images=[], summary=msg, renderer="rsvg-convert", error=msg
                )
            summary = (
                f"Rendered SVG preview of {display_name} via rsvg-convert "
                f"({width}x{height}, {bounded_img.mime_type})."
            )
            return PreviewRenderResult(
                images=[bounded_img],
                summary=summary,
                rendered_pages=(1,),
                total_pages=1,
                renderer="rsvg-convert",
            )
        detail = err.decode("utf-8", errors="replace").strip()[:240]
        msg = f"rsvg-convert failed on {display_name!r} (exit {rc}): {detail or 'render error'}"
        return PreviewRenderResult(images=[], summary=msg, renderer="rsvg-convert", error=msg)

    # Secondary fallback: cairosvg (optional Python package).
    try:
        import cairosvg  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001
        cairosvg = None

    if cairosvg is not None:
        try:
            scale = float(dpi) / 96.0
            png_bytes = cairosvg.svg2png(bytestring=copied_svg.read_bytes(), scale=scale)
            if not isinstance(png_bytes, (bytes, bytearray)):
                raise ValueError("cairosvg returned empty output")
            bounded_img, width, height = bound_preview_image(
                bytes(png_bytes), max_edge=max_edge, crop=crop
            )
        except Exception as error:  # noqa: BLE001
            msg = f"cairosvg failed rendering {display_name!r}: {error}"
            return PreviewRenderResult(images=[], summary=msg, renderer="cairosvg", error=msg)
        summary = (
            f"Rendered SVG preview of {display_name} via cairosvg "
            f"({width}x{height}, {bounded_img.mime_type})."
        )
        return PreviewRenderResult(
            images=[bounded_img],
            summary=summary,
            rendered_pages=(1,),
            total_pages=1,
            renderer="cairosvg",
        )

    # Tertiary fallback: LibreOffice -> PDF -> pdftoppm/gs.
    if _find_soffice() is not None:
        pdf_path, err_msg, not_dispatched = _convert_office_to_pdf(
            copied_svg,
            tmp_root=tmp_root,
            env=env,
            timeout_s=deadline - time.monotonic(),
            display_name=display_name,
        )
        if err_msg is not None or pdf_path is None:
            msg = err_msg or f"Failed converting SVG {display_name!r} via LibreOffice."
            return PreviewRenderResult(
                images=[],
                summary=msg,
                renderer="soffice",
                error=msg,
                not_dispatched=not_dispatched,
                preview_unavailable=not_dispatched,
            )
        return _render_pdf_pages(
            pdf_path,
            tmp_root=tmp_root,
            env=env,
            pages=(1,),
            crop=crop,
            deadline=deadline,
            max_edge=max_edge,
            display_name=display_name,
            renderer_prefix="soffice+",
        )

    msg = (
        f"Unable to render SVG preview for {display_name!r}: none of 'rsvg-convert', "
        "'cairosvg', or 'soffice' are available."
    )
    return PreviewRenderResult(
        images=[],
        summary=msg,
        error=msg,
        not_dispatched=True,
        preview_unavailable=True,
    )


def _format_video_timestamp(seconds: float) -> str:
    """Format a video timestamp as ``T=MM:SS.d`` (rounding safely at minute boundaries)."""
    clamped = max(0.0, float(seconds)) if math.isfinite(seconds) else 0.0
    tenths = int(round(clamped * 10.0))
    mins, rem_tenths = divmod(tenths, 600)
    secs = rem_tenths / 10.0
    return f"T={mins:02d}:{secs:04.1f}"


def _parse_non_negative_float(raw: object) -> float | None:
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value < 0.0:
        return None
    return value


def _parse_positive_int(raw: object) -> int | None:
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _parse_rational_fps(raw: object) -> float | None:
    if not isinstance(raw, (str, int, float)) or isinstance(raw, bool):
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        if "/" in text:
            num_s, den_s = text.split("/", 1)
            num = float(num_s)
            den = float(den_s)
            if den <= 0.0 or not math.isfinite(num) or not math.isfinite(den):
                return None
            fps = num / den
        else:
            fps = float(text)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if not math.isfinite(fps) or fps <= 0.0 or fps > 10_000.0:
        return None
    return fps


def _format_fps(fps: float) -> str:
    if abs(fps - round(fps)) < 0.005:
        return f"{int(round(fps))}fps"
    return f"{fps:.2f}".rstrip("0").rstrip(".") + "fps"


def _summarize_ffprobe(payload: dict[str, Any]) -> tuple[float | None, int | None, bool, str]:
    """Extract duration, video frame count, video presence, and concise stream summary."""
    raw_streams = payload.get("streams")
    streams: list[dict[str, Any]] = (
        [s for s in raw_streams if isinstance(s, dict)] if isinstance(raw_streams, list) else []
    )
    fmt = payload.get("format")
    fmt_dict: dict[str, Any] = fmt if isinstance(fmt, dict) else {}

    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    # Prefer the primary moving-picture stream over embedded cover art (attached_pic).
    primary_video: dict[str, Any] | None = None
    for stream in video_streams:
        disp = stream.get("disposition")
        if not (isinstance(disp, dict) and disp.get("attached_pic") == 1):
            primary_video = stream
            break
    if primary_video is None and video_streams:
        primary_video = video_streams[0]

    primary_audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration_s = _parse_non_negative_float(fmt_dict.get("duration"))
    if duration_s is None and primary_video is not None:
        duration_s = _parse_non_negative_float(primary_video.get("duration"))
    if duration_s is None:
        stream_durations = [
            d for s in streams if (d := _parse_non_negative_float(s.get("duration"))) is not None
        ]
        duration_s = max(stream_durations) if stream_durations else None

    nb_frames = (
        _parse_positive_int(primary_video.get("nb_frames")) if primary_video is not None else None
    )

    parts: list[str] = [
        f"duration={duration_s:.2f}s" if duration_s is not None else "duration=unknown"
    ]
    if primary_video is not None:
        v_tokens: list[str] = []
        v_codec = str(primary_video.get("codec_name") or "").strip()
        if v_codec:
            v_tokens.append(v_codec)
        width = _parse_positive_int(primary_video.get("width"))
        height = _parse_positive_int(primary_video.get("height"))
        if width is not None and height is not None:
            v_tokens.append(f"{width}x{height}")
        fps = _parse_rational_fps(primary_video.get("avg_frame_rate")) or _parse_rational_fps(
            primary_video.get("r_frame_rate")
        )
        if fps is not None:
            v_tokens.append(_format_fps(fps))
        parts.append("video=" + (" ".join(v_tokens) or "present"))
    else:
        parts.append("video=none")

    if primary_audio is not None:
        a_tokens: list[str] = []
        a_codec = str(primary_audio.get("codec_name") or "").strip()
        if a_codec:
            a_tokens.append(a_codec)
        sample_rate = _parse_positive_int(primary_audio.get("sample_rate"))
        if sample_rate is not None:
            a_tokens.append(f"{sample_rate}Hz")
        channels = _parse_positive_int(primary_audio.get("channels"))
        if channels is not None:
            a_tokens.append(f"{channels}ch")
        parts.append("audio=" + (" ".join(a_tokens) or "present"))
    else:
        parts.append("audio=none")

    return duration_s, nb_frames, primary_video is not None, ", ".join(parts)


def _video_sample_timestamps(
    duration_s: float | None,
    *,
    nb_frames: int | None = None,
) -> tuple[float, ...]:
    """Compute up to 6 evenly spaced sample timestamps across a video clip."""
    if duration_s is None or not math.isfinite(duration_s) or duration_s <= 0.1:
        return (0.0,)
    if nb_frames is not None and nb_frames <= 1:
        return (0.0,)
    max_samples = len(VIDEO_SAMPLE_FRACTIONS)
    if nb_frames is not None and nb_frames < max_samples:
        max_samples = max(1, nb_frames)
    if duration_s < 0.6:
        max_samples = min(max_samples, 3 if duration_s >= 0.3 else 2)
    if max_samples == 1:
        return (0.0,)
    if max_samples == len(VIDEO_SAMPLE_FRACTIONS):
        fractions = VIDEO_SAMPLE_FRACTIONS
    else:
        fractions = tuple(0.05 + (0.89 * i) / (max_samples - 1) for i in range(max_samples))
    max_ts = max(0.0, duration_s - 0.02)
    timestamps: list[float] = []
    for frac in fractions:
        ts = round(min(max_ts, max(0.0, duration_s * frac)), 3)
        if not timestamps or abs(ts - timestamps[-1]) >= 0.01:
            timestamps.append(ts)
    return tuple(timestamps) or (0.0,)


def _extract_video_frame(
    ffmpeg: str,
    src_resolved: Path,
    *,
    timestamp_s: float,
    out_jpg: Path,
    tmp_root: Path,
    env: dict[str, str],
    deadline: float,
) -> tuple[bytes | None, bool, str | None]:
    """Extract one JPEG frame at ``timestamp_s`` into ``tmp_root``.

    Returns ``(frame_bytes, timed_out, error_detail)``.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0.25:
        return None, True, None

    ts_arg = f"{max(0.0, timestamp_s):.3f}"
    # Fast input seek (-ss before -i) stays sub-second even on long clips.
    argv = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-ss",
        ts_arg,
        "-i",
        str(src_resolved),
        "-frames:v",
        "1",
        "-q:v",
        "3",
        str(out_jpg),
    ]
    rc, _out, err, timed_out = _run_isolated_subprocess(
        argv, cwd=tmp_root, env=env, timeout_s=remaining
    )
    if timed_out:
        return None, True, None
    if rc == 0 and out_jpg.is_file() and out_jpg.stat().st_size > 0:
        return out_jpg.read_bytes(), False, None

    # Some short or VFR containers return 0 frames on fast keyframe seek near EOF;
    # fall back once to accurate output seek (-ss after -i) if time permits.
    if timestamp_s > 0.0:
        retry_remaining = deadline - time.monotonic()
        if retry_remaining > 1.0:
            retry_argv = [
                ffmpeg,
                "-nostdin",
                "-y",
                "-i",
                str(src_resolved),
                "-ss",
                ts_arg,
                "-frames:v",
                "1",
                "-q:v",
                "3",
                str(out_jpg),
            ]
            rc2, _out2, err2, timed_out2 = _run_isolated_subprocess(
                retry_argv, cwd=tmp_root, env=env, timeout_s=retry_remaining
            )
            if timed_out2:
                return None, True, None
            if rc2 == 0 and out_jpg.is_file() and out_jpg.stat().st_size > 0:
                return out_jpg.read_bytes(), False, None
            detail = err2.decode("utf-8", errors="replace").strip()[:240]
            return None, False, detail or f"exit {rc2}"

    detail = err.decode("utf-8", errors="replace").strip()[:240]
    return None, False, detail or f"exit {rc}"


def _render_video_preview(
    video_path: Path,
    *,
    tmp_root: Path,
    env: dict[str, str],
    pages: tuple[int, ...] | Literal["all"] | None = None,
    crop: tuple[float, float, float, float] | None = None,
    deadline: float,
    max_edge: int,
    contact_sheet_max_edge: int | None = None,
    display_name: str,
) -> PreviewRenderResult:
    """Probe stream metadata and render a 2x3 timestamped video contact sheet read-only.

    Never mutates ``video_path`` or writes outside ``tmp_root``. Raises
    :class:`PreviewUnavailableError` when ``ffmpeg`` or ``ffprobe`` is missing on
    PATH so callers mark the inspection ``not_dispatched=True`` without spending a
    command slot.
    """
    ffprobe = shutil.which("ffprobe")
    ffmpeg = shutil.which("ffmpeg")
    if not ffprobe or not ffmpeg:
        missing = [name for name, found in (("ffmpeg", ffmpeg), ("ffprobe", ffprobe)) if not found]
        raise PreviewUnavailableError(
            f"Unable to render video preview for {display_name!r}: "
            f"missing required binary on PATH ({', '.join(missing)})."
        )

    # Resolving gives an absolute path so filenames starting with '-' are never parsed as flags.
    src_resolved = video_path.resolve()
    remaining = deadline - time.monotonic()
    if remaining <= 0.25:
        msg = f"Timed out before probing video metadata for {display_name!r}."
        return PreviewRenderResult(images=[], summary=msg, renderer="ffmpeg+ffprobe", error=msg)

    probe_argv = [
        ffprobe,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(src_resolved),
    ]
    rc, out, err, timed_out = _run_isolated_subprocess(
        probe_argv,
        cwd=tmp_root,
        env=env,
        timeout_s=min(DEFAULT_FFPROBE_TIMEOUT_S, remaining),
    )
    if timed_out:
        msg = f"Timed out probing video metadata for {display_name!r} with ffprobe."
        return PreviewRenderResult(images=[], summary=msg, renderer="ffmpeg+ffprobe", error=msg)
    if rc != 0:
        detail = err.decode("utf-8", errors="replace").strip()[:240]
        msg = (
            f"ffprobe failed on {display_name!r} (exit {rc}): "
            f"{detail or 'unable to read container metadata'}"
        )
        return PreviewRenderResult(images=[], summary=msg, renderer="ffmpeg+ffprobe", error=msg)

    try:
        probe_payload = json.loads(out.decode("utf-8", errors="replace"))
        if not isinstance(probe_payload, dict):
            raise ValueError("ffprobe output was not a JSON object")
    except Exception as error:  # noqa: BLE001
        msg = f"Failed to parse ffprobe metadata for {display_name!r}: {error}"
        return PreviewRenderResult(images=[], summary=msg, renderer="ffmpeg+ffprobe", error=msg)

    duration_s, nb_frames, has_video, metadata_summary = _summarize_ffprobe(probe_payload)
    if not has_video:
        msg = (
            f"Unable to render video frames for {display_name!r}: no video stream found "
            f"({metadata_summary})."
        )
        return PreviewRenderResult(images=[], summary=msg, renderer="ffmpeg+ffprobe", error=msg)

    all_timestamps = _video_sample_timestamps(duration_s, nb_frames=nb_frames)
    total_samples = len(all_timestamps)

    if pages is None or pages == "all":
        selected_slots = tuple(range(1, total_samples + 1))
        use_contact_sheet = True
    else:
        selected_slots = tuple(p for p in pages if 1 <= p <= total_samples)
        if not selected_slots:
            msg = (
                f"Requested frame(s) {list(pages)} out of range for {display_name!r} "
                f"({total_samples} sampled frame(s) available)."
            )
            return PreviewRenderResult(
                images=[],
                summary=msg,
                total_pages=total_samples,
                renderer="ffmpeg+ffprobe",
                error=msg,
                not_dispatched=True,
            )
        if crop is not None and len(selected_slots) != 1:
            msg = (
                f"Invalid preview arguments for {display_name!r}: 'crop' can only be used "
                "with a single frame (e.g. pages=[1]) or the default contact sheet."
            )
            return PreviewRenderResult(
                images=[],
                summary=msg,
                total_pages=total_samples,
                renderer="ffmpeg+ffprobe",
                error=msg,
                not_dispatched=True,
            )
        use_contact_sheet = len(selected_slots) > MAX_FULL_RES_PREVIEW_PAGES

    extracted: list[tuple[int, str, bytes]] = []
    last_err: str | None = None
    for slot in selected_slots:
        ts = all_timestamps[slot - 1]
        out_jpg = tmp_root / f"video_frame_{slot}.jpg"
        frame_bytes, frame_timed_out, frame_err = _extract_video_frame(
            ffmpeg,
            src_resolved,
            timestamp_s=ts,
            out_jpg=out_jpg,
            tmp_root=tmp_root,
            env=env,
            deadline=deadline,
        )
        if frame_timed_out:
            msg = (
                f"Timed out extracting video frame {slot} ({_format_video_timestamp(ts)}) "
                f"from {display_name!r} with ffmpeg."
            )
            return PreviewRenderResult(
                images=[],
                summary=msg,
                rendered_pages=tuple(s for s, _, _ in extracted),
                total_pages=total_samples,
                renderer="ffmpeg+ffprobe",
                error=msg,
            )
        if frame_bytes is not None:
            extracted.append((slot, _format_video_timestamp(ts), frame_bytes))
        else:
            last_err = frame_err

    # If every seek > 0 missed (e.g. bogus container duration), fall back once to t=0.0s.
    if not extracted and (pages is None or pages == "all") and all_timestamps[0] > 0.0:
        fallback_jpg = tmp_root / "video_frame_0.jpg"
        frame_bytes, frame_timed_out, frame_err = _extract_video_frame(
            ffmpeg,
            src_resolved,
            timestamp_s=0.0,
            out_jpg=fallback_jpg,
            tmp_root=tmp_root,
            env=env,
            deadline=deadline,
        )
        if frame_timed_out:
            msg = f"Timed out extracting initial video frame from {display_name!r} with ffmpeg."
            return PreviewRenderResult(
                images=[],
                summary=msg,
                total_pages=total_samples,
                renderer="ffmpeg+ffprobe",
                error=msg,
            )
        if frame_bytes is not None:
            extracted.append((1, _format_video_timestamp(0.0), frame_bytes))
        else:
            last_err = frame_err

    if not extracted:
        msg = (
            f"ffmpeg produced no video frames for {display_name!r} "
            f"({last_err or 'decode failed'}; {metadata_summary})."
        )
        return PreviewRenderResult(
            images=[],
            summary=msg,
            total_pages=total_samples,
            renderer="ffmpeg+ffprobe",
            error=msg,
        )

    rendered_slots = tuple(slot for slot, _, _ in extracted)
    if use_contact_sheet:
        sheet_edge = (
            contact_sheet_max_edge if contact_sheet_max_edge is not None else IMAGE_SCREEN_MAX_EDGE
        )
        try:
            grid_images, grid_notes = _compose_labeled_contact_sheets(
                [(label, raw) for _slot, label, raw in extracted],
                max_edge=sheet_edge,
                crop=crop,
                compact_cols=True,
            )
        except Exception as error:  # noqa: BLE001
            msg = f"Failed composing video contact-sheet preview of {display_name!r}: {error}"
            return PreviewRenderResult(
                images=[],
                summary=msg,
                rendered_pages=rendered_slots,
                total_pages=total_samples,
                renderer="ffmpeg+ffprobe",
                error=msg,
            )
        ts_list = ", ".join(label for _slot, label, _raw in extracted)
        crop_note = (
            f" crop=[{crop[0]:.2f},{crop[1]:.2f},{crop[2]:.2f},{crop[3]:.2f}]"
            if crop is not None
            else ""
        )
        summary = (
            f"Rendered 2x3 video contact-sheet preview of {display_name}{crop_note} via "
            f"ffmpeg+ffprobe ({len(extracted)} frame(s): {ts_list}; {', '.join(grid_notes)}). "
            f"Stream metadata: {metadata_summary}. Call render_preview with a single frame "
            "index (e.g. pages=[1]) and optional crop=[x1,y1,x2,y2] to inspect fine details "
            "at full resolution."
        )
        return PreviewRenderResult(
            images=grid_images,
            summary=summary,
            rendered_pages=rendered_slots,
            total_pages=total_samples,
            renderer="ffmpeg+ffprobe",
        )

    rendered_images: list[ImageContent] = []
    dims_notes: list[str] = []
    for slot, label, raw_bytes in extracted:
        try:
            bounded_img, width, height = bound_preview_image(
                raw_bytes, max_edge=max_edge, crop=crop
            )
        except Exception as error:  # noqa: BLE001
            msg = f"Failed to bound video frame {slot} of {display_name!r}: {error}"
            return PreviewRenderResult(
                images=rendered_images,
                summary=msg,
                rendered_pages=tuple(s for s, _, _ in extracted[: len(rendered_images)]),
                total_pages=total_samples,
                renderer="ffmpeg+ffprobe",
                error=msg,
            )
        rendered_images.append(bounded_img)
        dims_notes.append(f"f{slot}({label}):{width}x{height}")

    crop_note = (
        f" crop=[{crop[0]:.2f},{crop[1]:.2f},{crop[2]:.2f},{crop[3]:.2f}]"
        if crop is not None
        else ""
    )
    summary = (
        f"Rendered video frame preview of {display_name}{crop_note} via ffmpeg+ffprobe "
        f"({', '.join(dims_notes)}). Stream metadata: {metadata_summary}."
    )
    return PreviewRenderResult(
        images=rendered_images,
        summary=summary,
        rendered_pages=rendered_slots,
        total_pages=total_samples,
        renderer="ffmpeg+ffprobe",
    )


def render_deliverable_preview(
    path: Path | str,
    *,
    pages: Sequence[int] | Literal["all"] | None = None,
    max_pages: int = DEFAULT_MAX_PREVIEW_PAGES,
    crop: Sequence[float] | None = None,
    timeout_s: float = DEFAULT_PREVIEW_TIMEOUT_S,
    max_edge: int | None = None,
) -> PreviewRenderResult:
    """Render a strictly read-only visual preview of a deliverable in an isolated tempdir.

    Never writes into the source file's directory: copies non-video targets into a
    fresh ``TemporaryDirectory(prefix="lop-verify-preview-")`` (and probes/samples
    videos strictly read-only, writing temporary frames only inside that directory),
    unconditionally removing the temporary directory in ``finally``.
    """
    src = Path(path).expanduser()
    display_name = src.name or str(src)
    suffix = src.suffix.lower()
    is_video = suffix in VIDEO_EXTENSIONS

    normalized_pages: tuple[int, ...] | Literal["all"] | None
    if pages is None:
        normalized_pages = None if is_video else (1,)
    else:
        try:
            normalized_pages = _normalize_pages(pages, max_pages=max_pages)
        except ValueError as error:
            msg = f"Invalid preview pages for {display_name!r}: {error}"
            return PreviewRenderResult(images=[], summary=msg, error=msg, not_dispatched=True)

    try:
        validated_crop = validate_crop_box(crop)
    except ValueError as error:
        msg = f"Invalid preview crop for {display_name!r}: {error}"
        return PreviewRenderResult(images=[], summary=msg, error=msg, not_dispatched=True)

    if (
        validated_crop is not None
        and normalized_pages is not None
        and (normalized_pages == "all" or len(normalized_pages) != 1)
    ):
        msg = (
            f"Invalid preview arguments for {display_name!r}: 'crop' can only be used with a "
            "single page (e.g. pages=[1]) or raster image."
        )
        return PreviewRenderResult(images=[], summary=msg, error=msg, not_dispatched=True)

    max_file_bytes = MAX_VIDEO_PREVIEW_FILE_BYTES if is_video else MAX_PREVIEW_FILE_BYTES
    try:
        if not src.exists():
            msg = f"Preview target not found: {src}"
            return PreviewRenderResult(images=[], summary=msg, error=msg, not_dispatched=True)
        if not src.is_file():
            msg = f"Preview target is not a regular file: {src}"
            return PreviewRenderResult(images=[], summary=msg, error=msg, not_dispatched=True)
        st = src.stat()
        if st.st_size <= 0:
            msg = f"Preview target is empty (0 bytes): {display_name}"
            return PreviewRenderResult(images=[], summary=msg, error=msg, not_dispatched=True)
        if st.st_size > max_file_bytes:
            msg = (
                f"Preview target exceeds {max_file_bytes} bytes limit "
                f"({st.st_size} bytes): {display_name}"
            )
            return PreviewRenderResult(images=[], summary=msg, error=msg, not_dispatched=True)
    except OSError as error:
        msg = f"Cannot access preview target {display_name!r}: {error}"
        return PreviewRenderResult(images=[], summary=msg, error=msg, not_dispatched=True)

    if suffix not in SUPPORTED_PREVIEW_EXTENSIONS:
        msg = (
            f"Unsupported preview format {suffix or '(no extension)'!r} for {display_name!r}. "
            "Supported: raster images (.png/.jpg/.webp/.gif/.bmp), .pdf, .svg, "
            "Office documents (.pptx/.docx/.xlsx/.od*), and videos "
            "(.mp4/.mkv/.mov/.webm/.avi/.m4v)."
        )
        return PreviewRenderResult(images=[], summary=msg, error=msg, not_dispatched=True)

    # Single-page / non-crop previews default to 1024px (IMAGE_INGEST_MAX_EDGE,
    # cutting ~36% vision tokens), while 2x3 contact sheets and explicit crop
    # zooms keep 1280px (IMAGE_SCREEN_MAX_EDGE) for crisp multi-cell/zoom detail.
    single_max_edge = (
        int(max_edge)
        if max_edge is not None
        else (IMAGE_SCREEN_MAX_EDGE if validated_crop is not None else IMAGE_INGEST_MAX_EDGE)
    )
    sheet_max_edge = int(max_edge) if max_edge is not None else IMAGE_SCREEN_MAX_EDGE

    deadline = time.monotonic() + max(0.5, float(timeout_s))
    tmp_dir_obj = tempfile.TemporaryDirectory(prefix="lop-verify-preview-")
    try:
        tmp_root = Path(tmp_dir_obj.name)
        if is_video:
            env = _isolated_render_env(tmp_root)
            try:
                return _render_video_preview(
                    src,
                    tmp_root=tmp_root,
                    env=env,
                    pages=normalized_pages,
                    crop=validated_crop,
                    deadline=deadline,
                    max_edge=single_max_edge,
                    contact_sheet_max_edge=sheet_max_edge,
                    display_name=display_name,
                )
            except PreviewUnavailableError as error:
                msg = str(error)
                return PreviewRenderResult(
                    images=[],
                    summary=msg,
                    renderer="ffmpeg+ffprobe",
                    error=msg,
                    not_dispatched=True,
                    preview_unavailable=True,
                )
            except PreviewRenderError as error:
                msg = str(error)
                return PreviewRenderResult(
                    images=[],
                    summary=msg,
                    renderer="ffmpeg+ffprobe",
                    error=msg,
                    not_dispatched=False,
                )

        assert normalized_pages is not None
        copied_file = tmp_root / f"deliverable{suffix}"
        try:
            shutil.copyfile(src, copied_file)
        except OSError as error:
            msg = f"Failed to copy {display_name!r} for preview rendering: {error}"
            return PreviewRenderResult(images=[], summary=msg, error=msg, not_dispatched=True)

        if suffix in RASTER_EXTENSIONS:
            try:
                bounded_img, width, height = bound_preview_image(
                    copied_file.read_bytes(), max_edge=single_max_edge, crop=validated_crop
                )
            except Exception as error:  # noqa: BLE001
                msg = f"Unable to decode image preview {display_name!r}: {error}"
                return PreviewRenderResult(
                    images=[], summary=msg, renderer="pillow", error=msg, not_dispatched=True
                )
            crop_note = (
                f" crop=[{validated_crop[0]:.2f},{validated_crop[1]:.2f},"
                f"{validated_crop[2]:.2f},{validated_crop[3]:.2f}]"
                if validated_crop is not None
                else ""
            )
            summary = (
                f"Rendered image preview of {display_name}{crop_note} "
                f"({width}x{height}, {bounded_img.mime_type})."
            )
            return PreviewRenderResult(
                images=[bounded_img],
                summary=summary,
                rendered_pages=(1,),
                total_pages=1,
                renderer="pillow",
            )

        env = _isolated_render_env(tmp_root)

        if suffix in PDF_EXTENSIONS:
            return _render_pdf_pages(
                copied_file,
                tmp_root=tmp_root,
                env=env,
                pages=normalized_pages,
                max_pages=max_pages,
                crop=validated_crop,
                deadline=deadline,
                max_edge=single_max_edge,
                contact_sheet_max_edge=sheet_max_edge,
                display_name=display_name,
            )

        if suffix in OFFICE_EXTENSIONS:
            pdf_path, err_msg, not_dispatched = _convert_office_to_pdf(
                copied_file,
                tmp_root=tmp_root,
                env=env,
                timeout_s=deadline - time.monotonic(),
                display_name=display_name,
            )
            if err_msg is not None or pdf_path is None:
                msg = err_msg or f"Failed to convert {display_name!r} via LibreOffice."
                return PreviewRenderResult(
                    images=[],
                    summary=msg,
                    renderer="soffice",
                    error=msg,
                    not_dispatched=not_dispatched,
                    preview_unavailable=not_dispatched,
                )
            return _render_pdf_pages(
                pdf_path,
                tmp_root=tmp_root,
                env=env,
                pages=normalized_pages,
                max_pages=max_pages,
                crop=validated_crop,
                deadline=deadline,
                max_edge=single_max_edge,
                contact_sheet_max_edge=sheet_max_edge,
                display_name=display_name,
                renderer_prefix="soffice+",
            )

        # SVG path.
        return _render_svg(
            copied_file,
            tmp_root=tmp_root,
            env=env,
            deadline=deadline,
            max_edge=single_max_edge,
            display_name=display_name,
            crop=validated_crop,
        )
    finally:
        tmp_dir_obj.cleanup()
