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

import asyncio
import base64
import hashlib
import io
import json
import math
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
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
#: Dense preflight contact-sheet geometry (3 rows x 3 cols = 9 labeled cells)
#: activated ONLY when preflight has >18 pages so up to 27 pages fit inside
#: the existing 3 Turn-1 inline images at $0 extra vision cost.
CONTACT_SHEET_DENSE_ROWS = 3
CONTACT_SHEET_DENSE_CELLS = CONTACT_SHEET_DENSE_ROWS * CONTACT_SHEET_COLS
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
#: Host preflight timeout (seconds) for LibreOffice ``soffice --convert-to pdf``
#: conversion (decoupled from PDF-to-PNG rasterization so slow renders never
#: impersonate a native Office load failure).
PREFLIGHT_OFFICE_CONVERT_TIMEOUT_S = 25.0
#: Host preflight timeout (seconds) for ``pdftoppm`` / ``gs`` PDF rasterization.
PREFLIGHT_PDF_RASTER_TIMEOUT_S = 20.0
#: Native-res DPI used when ``crop`` zooms into a single page/SVG region
#: BEFORE downscaling through ``bound_image_for_model``.
CROP_PREVIEW_DPI = 200

RASTER_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})
PDF_EXTENSIONS: frozenset[str] = frozenset({".pdf"})
OFFICE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pptx",
        ".ppt",
        ".pptm",
        ".docx",
        ".doc",
        ".docm",
        ".xlsx",
        ".xls",
        ".xlsm",
        ".odp",
        ".odt",
        ".ods",
    }
)
SVG_EXTENSIONS: frozenset[str] = frozenset({".svg"})
VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"})
AUDIO_EXTENSIONS: frozenset[str] = frozenset({".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"})
CAD_3D_EXTENSIONS: frozenset[str] = frozenset({".step", ".stp", ".stl", ".obj", ".ply", ".blend"})
PROJECT_EXTENSIONS: frozenset[str] = frozenset({".mlt"})
DATA_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".csv",
        ".tsv",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".xml",
        ".html",
        ".htm",
        ".tex",
        ".md",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".py",
        ".sh",
        ".ics",
    }
)
SUPPORTED_PREVIEW_EXTENSIONS: frozenset[str] = (
    RASTER_EXTENSIONS | PDF_EXTENSIONS | OFFICE_EXTENSIONS | SVG_EXTENSIONS | VIDEO_EXTENSIONS
)
#: Standard POSIX binary directories appended when probing host render/validation
#: binaries (no new environment variables read).
_EXTENDED_POSIX_BIN_DIRS: tuple[str, ...] = (
    "/snap/bin",
    "/usr/local/bin",
    "/opt/homebrew/bin",
)
#: Hard upper bound on inline Turn-1 preflight contact sheets attached to the
#: cold adversarial verifier.
MAX_PREFLIGHT_INITIAL_IMAGES = 3
#: Maximum pages pre-rendered during host preflight (3 dense 3x3 sheets = 27).
MAX_PREFLIGHT_PREVIEW_PAGES = MAX_PREFLIGHT_INITIAL_IMAGES * CONTACT_SHEET_DENSE_CELLS
#: Hard upper bound on deliverables pre-rendered/validated during host preflight.
MAX_PREFLIGHT_DELIVERABLES = 8
#: Hard character cap on the secret-scrubbed host preflight digest text.
MAX_PREFLIGHT_DIGEST_CHARS = 2_400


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


def _host_extended_path(base_path: str | None = None) -> str:
    """Return ``PATH`` extended with standard POSIX binary directories (deduplicated)."""
    raw = base_path if base_path is not None else os.environ.get("PATH", "")
    parts = [p for p in raw.split(os.pathsep) if p]
    seen = set(parts)
    if not is_windows():
        for extra in _EXTENDED_POSIX_BIN_DIRS:
            if extra not in seen and os.path.isdir(extra):
                parts.append(extra)
                seen.add(extra)
    return os.pathsep.join(parts)


def _isolated_render_env(
    tmp_root: Path,
    *,
    runtime_dir: Path | None = None,
) -> dict[str, str]:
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
        extended_path = _host_extended_path(env.get("PATH"))
        if extended_path:
            env["PATH"] = extended_path

    lo_home = tmp_root / "home"
    xdg_config = tmp_root / "xdg_config"
    xdg_cache = tmp_root / "xdg_cache"
    xdg_data = tmp_root / "xdg_data"
    lo_rt = runtime_dir if runtime_dir is not None else (tmp_root / "rt")
    for directory in (lo_home, xdg_config, xdg_cache, xdg_data, lo_rt):
        directory.mkdir(parents=True, exist_ok=True)
    if not is_windows():
        try:
            os.chmod(lo_rt, 0o700)
        except OSError:
            pass
    env["HOME"] = str(lo_home)
    env["TMPDIR"] = str(tmp_root)
    env["XDG_CONFIG_HOME"] = str(xdg_config)
    env["XDG_CACHE_HOME"] = str(xdg_cache)
    env["XDG_DATA_HOME"] = str(xdg_data)
    env["XDG_RUNTIME_DIR"] = str(lo_rt)
    env["GSETTINGS_BACKEND"] = "memory"
    env["OOO_DISABLE_RECOVERY"] = "1"
    env["LIBREOFFICE_NO_SPLASH"] = "1"
    env["SAL_USE_VCLPLUGIN"] = "svp"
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
    grid_rows: int = CONTACT_SHEET_ROWS,
    grid_cols: int = CONTACT_SHEET_COLS,
) -> tuple[list[ImageContent], list[str]]:
    """Pack labeled raster frames/pages into contact-sheet grids (default 2x3)."""
    image_mod = pillow_image_module()
    if image_mod is None:
        raise ValueError("Pillow is required to compose contact-sheet previews")
    from PIL import ImageDraw, ImageOps

    effective_grid_rows = max(1, int(grid_rows))
    effective_grid_cols = max(1, int(grid_cols))
    cells_per_grid = effective_grid_rows * effective_grid_cols
    cell_h_cap = 560 if effective_grid_cols <= 2 else (400 if effective_grid_rows >= 3 else 560)
    grids: list[ImageContent] = []
    grid_notes: list[str] = []
    resampling = getattr(getattr(image_mod, "Resampling", image_mod), "LANCZOS", 1)
    font = _load_badge_font(18)

    for grid_index, start in enumerate(range(0, len(labeled_rasters), cells_per_grid), 1):
        chunk = labeled_rasters[start : start + cells_per_grid]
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
        # 2-column grids (diff-prioritized high-res 2x2 sheets) use 620px-wide cells
        # (2 * 620 + 20 + 10 = 1270px <= 1280px).
        cell_w = 620 if effective_grid_cols == 2 else 408
        median_ratio = sorted(aspect_ratios)[len(aspect_ratios) // 2] if aspect_ratios else 0.75
        cell_h = min(cell_h_cap, max(240, int(round(cell_w * median_ratio))))
        margin = 10
        gap = 10
        cols = (
            min(effective_grid_cols, max(1, len(decoded_cells)))
            if compact_cols
            else effective_grid_cols
        )
        rows = min(effective_grid_rows, max(1, math.ceil(len(decoded_cells) / cols)))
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
    grid_rows: int = CONTACT_SHEET_ROWS,
    grid_cols: int = CONTACT_SHEET_COLS,
) -> tuple[list[ImageContent], list[str]]:
    """Pack rendered pages into labeled contact-sheet grids (default 2x3)."""

    def _page_span(labels: Sequence[str]) -> str:
        nums = [int(lbl[1:]) for lbl in labels]
        if len(nums) == 1:
            return f"P{nums[0]}"
        if nums == list(range(nums[0], nums[-1] + 1)):
            return f"P{nums[0]}-P{nums[-1]}"
        return ",".join(f"P{n}" for n in nums)

    labeled = [(f"P{page_num}", raw_bytes) for page_num, raw_bytes in page_rasters]
    return _compose_labeled_contact_sheets(
        labeled,
        max_edge=max_edge,
        compact_cols=False,
        span_formatter=_page_span,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
    )


def _find_soffice() -> str | None:
    ext_path = _host_extended_path()
    for candidate in ("soffice", "libreoffice"):
        found = shutil.which(candidate, path=ext_path or None)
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
) -> tuple[Path | None, str | None, bool, bool]:
    """Convert an Office file in ``tmp_root`` to PDF using an isolated LibreOffice profile.

    Returns ``(pdf_path, err_msg, unavailable, timed_out)``.
    """
    soffice = _find_soffice()
    if soffice is None:
        return (
            None,
            (
                f"Unable to render Office preview for {display_name!r}: neither 'soffice' "
                "nor 'libreoffice' is installed on PATH."
            ),
            True,
            False,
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
        "--nolockcheck",
        f"-env:UserInstallation={profile_dir.resolve().as_uri()}",
        "--convert-to",
        "pdf",
        "--outdir",
        str(tmp_root),
        str(copied_file),
    ]
    short_rt_ctx: tempfile.TemporaryDirectory[str] | None = None
    run_env = env
    if not is_windows() and len(env.get("XDG_RUNTIME_DIR", "")) > 40:
        short_rt_ctx = tempfile.TemporaryDirectory(prefix="lo-rt-")
        rt_path = Path(short_rt_ctx.name)
        try:
            os.chmod(rt_path, 0o700)
        except OSError:
            pass
        run_env = {**env, "XDG_RUNTIME_DIR": str(rt_path)}
    try:
        rc, out, err, timed_out = _run_isolated_subprocess(
            argv, cwd=tmp_root, env=run_env, timeout_s=timeout_s
        )
    finally:
        if short_rt_ctx is not None:
            short_rt_ctx.cleanup()
    if timed_out:
        return (
            None,
            f"Timed out converting {display_name!r} to PDF with LibreOffice ({timeout_s:.1f}s).",
            False,
            True,
        )
    expected_pdf = tmp_root / f"{copied_file.stem}.pdf"
    if rc == 0 and expected_pdf.is_file() and expected_pdf.stat().st_size > 0:
        return expected_pdf, None, False, False
    pdfs = sorted(p for p in tmp_root.glob("*.pdf") if p.stat().st_size > 0)
    if rc == 0 and pdfs:
        return pdfs[0], None, False, False
    err_txt = err.decode("utf-8", errors="replace").strip()
    out_txt = out.decode("utf-8", errors="replace").strip()
    detail = (err_txt or out_txt)[:240]
    return (
        None,
        f"LibreOffice failed converting {display_name!r} to PDF (exit {rc}): "
        f"{detail or 'no PDF produced'}",
        False,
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
        pdf_path, err_msg, not_dispatched, _timed_out = _convert_office_to_pdf(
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
    """Extract one JPEG frame at ``timestamp_s`` into ``tmp_root``."""
    # Returns ``(frame_bytes, timed_out, error_detail)``.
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
    """Probe stream metadata and render a 2x3 timestamped video contact sheet read-only."""
    # Never mutates ``video_path`` or writes outside ``tmp_root``. Raises
    # :class:`PreviewUnavailableError` when ``ffmpeg`` or ``ffprobe`` is missing on
    # PATH so callers mark the inspection ``not_dispatched=True`` without spending a
    # command slot.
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
            pdf_path, err_msg, not_dispatched, _timed_out = _convert_office_to_pdf(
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


# ---------------------------------------------------------------------------
# Gen 25 Pillar 1: Unified Host-Side Preflight (Outside Landlock, $0)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HostPreflightArtifact:
    """Host-side pre-render and $0 validation record for one deliverable."""

    source_path: str
    display_path: str
    src_mtime_ns: int
    src_size_bytes: int
    kind: Literal["office", "pdf", "svg", "raster", "video", "cad3d", "project", "data", "other"]
    render_status: Literal["ok", "skipped", "unavailable", "timeout", "error"]
    renderer: str | None = None
    total_pages: int | None = None
    rendered_dpi: int = DEFAULT_PREVIEW_DPI
    page_png_paths: tuple[str, ...] = ()
    contact_sheet_paths: tuple[str, ...] = ()
    render_error: str | None = None
    metadata_summary: str = ""
    validation_findings: tuple[dict[str, Any], ...] = ()
    preview_warnings: tuple[str, ...] = ()
    cad_analytic_digest: str = ""
    changed_slide_note: str = ""


@dataclass(frozen=True)
class HostPreflightBundle:
    """Complete host-side preflight bundle passed into the cold verifier."""

    manifest_path: Path | None
    browser_snapshot_path: Path | None
    browser_summary: str
    digest_text: str
    initial_images: tuple[ImageContent, ...]
    initial_image_labels: tuple[str, ...]
    hard_preflight_failures: tuple[str, ...]
    artifacts: tuple[HostPreflightArtifact, ...] = ()
    render_error_count: int = 0
    preview_warnings: tuple[str, ...] = ()
    xml_consistency_notes: tuple[str, ...] = ()
    cad_analytic_digests: tuple[str, ...] = ()
    changed_slide_notes: tuple[str, ...] = ()


_PPTX_3D_SCAN_MEMBER_RE = re.compile(
    r"^ppt/(?:slides/slide\d+|slideLayouts/slideLayout\d+|slideMasters/slideMaster\d+)\.xml$",
    re.IGNORECASE,
)
_PPTX_3D_BYTE_NEEDLES: tuple[bytes, ...] = (b"scene3d", b"sp3d", b"model3d", b"morph")
_PPTX_3D_MEDIA_EXTS: tuple[str, ...] = (".glb", ".gltf", ".3mf")


def _xml_ns_and_local(tag: str) -> tuple[str, str]:
    if tag.startswith("{") and "}" in tag:
        ns, local = tag[1:].split("}", 1)
        return ns.lower(), local.lower()
    return "", tag.lower()


def detect_presentation_3d_or_morph_xml(path: Path) -> tuple[str, ...]:
    """Return non-empty feature tags when a presentation uses native 3D or Morph XML.

    Pure-stdlib, zip-bomb-safe, strictly fail-open ``$0`` check used to attach a
    non-blocking 2D-flattening caveat to headless office raster previews so an
    agent does not overwrite valid native 3D/transition XML with raster images.
    """
    suffix = path.suffix.lower()
    if suffix not in {".pptx", ".pptm", ".odp"}:
        return ()
    try:
        if path.is_symlink() or not path.is_file():
            return ()
        st = path.stat()
        if st.st_size <= 0 or st.st_size > MAX_PREVIEW_FILE_BYTES:
            return ()
    except OSError:
        return ()

    from local_operator.harness.artifact_integrity import (
        XmlReadBudget,
        _lookup_member,
        _validate_zip_archive,
        safe_parse_xml_bytes,
        safe_read_zip_member,
    )

    features: list[str] = []

    def _add(label: str) -> None:
        if label not in features:
            features.append(label)

    budget = XmlReadBudget(max_total_bytes=4 * 1024 * 1024)
    try:
        with zipfile.ZipFile(path, "r") as zf:
            member_map = _validate_zip_archive(zf)
            if suffix in {".pptx", ".pptm"}:
                xml_infos: list[zipfile.ZipInfo] = []
                for info in member_map.values():
                    norm_name = info.filename.replace("\\", "/").lstrip("/")
                    low_name = norm_name.lower()
                    if low_name.startswith("ppt/model3d/") or (
                        low_name.startswith("ppt/media/") and low_name.endswith(_PPTX_3D_MEDIA_EXTS)
                    ):
                        _add("3D model")
                    elif _PPTX_3D_SCAN_MEMBER_RE.match(norm_name):
                        xml_infos.append(info)
                for info in xml_infos[:100]:
                    raw = safe_read_zip_member(zf, info, budget=budget)
                    raw_low = raw.lower()
                    if not any(needle in raw_low for needle in _PPTX_3D_BYTE_NEEDLES):
                        continue
                    root = safe_parse_xml_bytes(raw, context=info.filename)
                    # Walk with ancestor context so <p159:morph> inside <p:transition>
                    # or <mc:Choice> is recognized reliably without false positives.
                    stack: list[tuple[ET.Element, bool]] = [(root, False)]
                    while stack:
                        elem, in_transition_ctx = stack.pop()
                        ns, local = _xml_ns_and_local(elem.tag)
                        if local in {"scene3d", "sp3d", "model3d"}:
                            _add("native 3D XML (<a:scene3d>/<a:sp3d>)")
                        elif local == "morph" and (
                            "2015/09/main" in ns or "p159" in ns or in_transition_ctx
                        ):
                            _add("Morph transition XML (<p159:morph>)")
                        child_ctx = in_transition_ctx or local in {"transition", "choice"}
                        for child in elem:
                            stack.append((child, child_ctx))
            elif suffix == ".odp":
                for xml_name in ("content.xml", "styles.xml"):
                    info = _lookup_member(member_map, xml_name)
                    if info is None:
                        continue
                    raw = safe_read_zip_member(zf, info, budget=budget)
                    if b"dr3d" not in raw.lower():
                        continue
                    root = safe_parse_xml_bytes(raw, context=xml_name)
                    for elem in root.iter():
                        ns, local = _xml_ns_and_local(elem.tag)
                        if "dr3d" in ns or (local in {"scene", "extrude", "rotate"} and "3d" in ns):
                            _add("native 3D scene XML (dr3d)")
                            break
    except Exception:  # noqa: BLE001 — non-blocking preview caveat is strictly fail-open
        return tuple(features)

    return tuple(features)


def _classify_preflight_kind(
    suffix: str,
) -> Literal["office", "pdf", "svg", "raster", "video", "cad3d", "project", "data", "other"]:
    if suffix in OFFICE_EXTENSIONS:
        return "office"
    if suffix in PDF_EXTENSIONS:
        return "pdf"
    if suffix in SVG_EXTENSIONS:
        return "svg"
    if suffix in RASTER_EXTENSIONS:
        return "raster"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    if suffix in CAD_3D_EXTENSIONS:
        return "cad3d"
    if suffix in PROJECT_EXTENSIONS:
        return "project"
    if suffix in DATA_EXTENSIONS:
        return "data"
    return "other"


def _preflight_slug(path: Path, index: int) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", path.stem).strip("._") or "artifact"
    return f"{index:02d}_{stem[:40]}"


def _find_cad_step_cli(ext_path: str) -> str | None:
    """Discover a headless CAD STEP CLI (``freecadcmd`` / ``FreeCADCmd``) on PATH."""
    for candidate in ("freecadcmd", "FreeCADCmd"):
        found = shutil.which(candidate, path=ext_path or None)
        if found:
            return found
    return None


_STEP_PREFLIGHT_SCRIPT = (
    "import json, math, os, sys\n"
    "src = os.environ.get('LOP_STEP_SRC', '')\n"
    "stl_out = os.environ.get('LOP_STEP_STL', '')\n"
    "def _emit(obj):\n"
    "    print('LOP_STEP_JSON:' + json.dumps(obj, separators=(',', ':')), flush=True)\n"
    "def _axis_lbl(ax, ay, az):\n"
    "    mag = math.sqrt(ax*ax + ay*ay + az*az)\n"
    "    if mag <= 1e-9:\n"
    "        return '?'\n"
    "    ux, uy, uz = abs(ax/mag), abs(ay/mag), abs(az/mag)\n"
    "    if abs(ux - 1.0) <= 1e-3 and uy <= 1e-3 and uz <= 1e-3:\n"
    "        return 'X'\n"
    "    if abs(uy - 1.0) <= 1e-3 and ux <= 1e-3 and uz <= 1e-3:\n"
    "        return 'Y'\n"
    "    if abs(uz - 1.0) <= 1e-3 and ux <= 1e-3 and uy <= 1e-3:\n"
    "        return 'Z'\n"
    "    return f'({round(ax/mag,2)},{round(ay/mag,2)},{round(az/mag,2)})'\n"
    "def _group_cyls(cyl_pairs):\n"
    "    counts = {}\n"
    "    for d, lbl in cyl_pairs:\n"
    "        key = (round(float(d), 3), lbl)\n"
    "        counts[key] = counts.get(key, 0) + 1\n"
    "    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], -kv[0][0], kv[0][1]))\n"
    "    return [[k[0], k[1], v] for k, v in ordered[:6]]\n"
    "# 1) FreeCAD Part module\n"
    "try:\n"
    "    import Part\n"
    "except Exception:\n"
    "    Part = None\n"
    "if Part is not None:\n"
    "    try:\n"
    "        shape = Part.Shape()\n"
    "        shape.read(src)\n"
    "        solids = len(getattr(shape, 'Solids', []) or [])\n"
    "        bb = shape.BoundBox\n"
    "        dims = [float(bb.XLength), float(bb.YLength), float(bb.ZLength)]\n"
    "        ok_box = all(math.isfinite(d) for d in dims) and any(d > 0 for d in dims)\n"
    "        if shape.isNull() or solids <= 0 or not ok_box:\n"
    "            _emit({'status': 'invalid', 'engine': 'freecad', 'solids': solids})\n"
    "            raise SystemExit(0)\n"
    "        face_types = {}\n"
    "        cyl_pairs = []\n"
    "        for f in getattr(shape, 'Faces', []) or []:\n"
    "            surf = getattr(f, 'Surface', None)\n"
    "            sname = type(surf).__name__ if surf is not None else 'Other'\n"
    "            if 'Plane' in sname:\n"
    "                k = 'Plane'\n"
    "            elif 'Cylinder' in sname:\n"
    "                k = 'Cylinder'\n"
    "                try:\n"
    "                    ax = surf.Axis\n"
    "                    cyl_pairs.append(\n"
    "                        (2.0 * float(surf.Radius), _axis_lbl(ax.x, ax.y, ax.z))\n"
    "                    )\n"
    "                except Exception:\n"
    "                    pass\n"
    "            elif 'Cone' in sname:\n"
    "                k = 'Cone'\n"
    "            elif 'Toroid' in sname or 'Torus' in sname:\n"
    "                k = 'Torus'\n"
    "            elif 'Sphere' in sname:\n"
    "                k = 'Sphere'\n"
    "            elif 'BSpline' in sname:\n"
    "                k = 'BSpline'\n"
    "            else:\n"
    "                k = 'Other'\n"
    "            face_types[k] = face_types.get(k, 0) + 1\n"
    "        tess_ok = False\n"
    "        if stl_out:\n"
    "            try:\n"
    "                shape.exportStl(stl_out)\n"
    "                tess_ok = os.path.isfile(stl_out) and os.path.getsize(stl_out) > 0\n"
    "            except Exception:\n"
    "                try:\n"
    "                    import MeshPart\n"
    "                    m = MeshPart.meshFromShape(\n"
    "                        Shape=shape, LinearDeflection=0.2, AngularDeflection=0.5\n"
    "                    )\n"
    "                    m.write(stl_out)\n"
    "                    tess_ok = os.path.isfile(stl_out) and os.path.getsize(stl_out) > 0\n"
    "                except Exception:\n"
    "                    tess_ok = False\n"
    "        _emit({\n"
    "            'status': 'ok',\n"
    "            'engine': 'freecad',\n"
    "            'solids': solids,\n"
    "            'valid': bool(shape.isValid()),\n"
    "            'bbox': [round(d, 3) for d in dims],\n"
    "            'volume': round(float(shape.Volume), 2),\n"
    "            'area': round(float(shape.Area), 2),\n"
    "            'faces': len(getattr(shape, 'Faces', []) or []),\n"
    "            'face_types': face_types,\n"
    "            'cyls': _group_cyls(cyl_pairs),\n"
    "            'tess_ok': tess_ok,\n"
    "        })\n"
    "        raise SystemExit(0)\n"
    "    except SystemExit:\n"
    "        raise\n"
    "    except Exception as exc:\n"
    "        _emit({'status': 'error', 'engine': 'freecad', 'error': str(exc)[:200]})\n"
    "        raise SystemExit(0)\n"
    "# 2) OCP / cadquery B-Rep module\n"
    "ocp_ok = False\n"
    "try:\n"
    "    from OCP.STEPControl import STEPControl_Reader\n"
    "    from OCP.IFSelect import IFSelect_RetDone\n"
    "    from OCP.TopExp import TopExp_Explorer\n"
    "    from OCP.TopAbs import TopAbs_SOLID, TopAbs_FACE\n"
    "    from OCP.TopoDS import TopoDS\n"
    "    from OCP.Bnd import Bnd_Box\n"
    "    from OCP.BRepBndLib import BRepBndLib\n"
    "    from OCP.GProp import GProp_GProps\n"
    "    from OCP.BRepGProp import BRepGProp\n"
    "    from OCP.BRepAdaptor import BRepAdaptor_Surface\n"
    "    from OCP.GeomAbs import (\n"
    "        GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone,\n"
    "        GeomAbs_Torus, GeomAbs_Sphere, GeomAbs_BSplineSurface,\n"
    "    )\n"
    "    from OCP.BRepMesh import BRepMesh_IncrementalMesh\n"
    "    from OCP.StlAPI import StlAPI_Writer\n"
    "    ocp_ok = True\n"
    "except Exception:\n"
    "    ocp_ok = False\n"
    "if ocp_ok:\n"
    "    try:\n"
    "        reader = STEPControl_Reader()\n"
    "        if reader.ReadFile(src) != IFSelect_RetDone:\n"
    "            _emit({'status': 'error', 'engine': 'ocp', 'error': 'STEP read failed'})\n"
    "            raise SystemExit(0)\n"
    "        reader.TransferRoots()\n"
    "        shape = reader.OneShape()\n"
    "        exp_s = TopExp_Explorer(shape, TopAbs_SOLID)\n"
    "        solids = 0\n"
    "        while exp_s.More():\n"
    "            solids += 1\n"
    "            exp_s.Next()\n"
    "        bb = Bnd_Box()\n"
    "        BRepBndLib.Add_s(shape, bb)\n"
    "        if bb.IsVoid() or solids <= 0:\n"
    "            _emit({'status': 'invalid', 'engine': 'ocp', 'solids': solids})\n"
    "            raise SystemExit(0)\n"
    "        xmin, ymin, zmin, xmax, ymax, zmax = bb.Get()\n"
    "        dims = [abs(xmax - xmin), abs(ymax - ymin), abs(zmax - zmin)]\n"
    "        if not all(math.isfinite(d) for d in dims) or not any(d > 0 for d in dims):\n"
    "            _emit({'status': 'invalid', 'engine': 'ocp', 'solids': solids})\n"
    "            raise SystemExit(0)\n"
    "        vprops = GProp_GProps()\n"
    "        BRepGProp.VolumeProperties_s(shape, vprops)\n"
    "        sprops = GProp_GProps()\n"
    "        BRepGProp.SurfaceProperties_s(shape, sprops)\n"
    "        face_types = {}\n"
    "        cyl_pairs = []\n"
    "        total_faces = 0\n"
    "        exp_f = TopExp_Explorer(shape, TopAbs_FACE)\n"
    "        while exp_f.More():\n"
    "            total_faces += 1\n"
    "            face = TopoDS.Face_s(exp_f.Current())\n"
    "            adapt = BRepAdaptor_Surface(face)\n"
    "            st = adapt.GetType()\n"
    "            if st == GeomAbs_Plane:\n"
    "                k = 'Plane'\n"
    "            elif st == GeomAbs_Cylinder:\n"
    "                k = 'Cylinder'\n"
    "                cyl = adapt.Cylinder()\n"
    "                dvec = cyl.Axis().Direction()\n"
    "                lbl = _axis_lbl(dvec.X(), dvec.Y(), dvec.Z())\n"
    "                cyl_pairs.append((2.0 * float(cyl.Radius()), lbl))\n"
    "            elif st == GeomAbs_Cone:\n"
    "                k = 'Cone'\n"
    "            elif st == GeomAbs_Torus:\n"
    "                k = 'Torus'\n"
    "            elif st == GeomAbs_Sphere:\n"
    "                k = 'Sphere'\n"
    "            elif st == GeomAbs_BSplineSurface:\n"
    "                k = 'BSpline'\n"
    "            else:\n"
    "                k = 'Other'\n"
    "            face_types[k] = face_types.get(k, 0) + 1\n"
    "            exp_f.Next()\n"
    "        tess_ok = False\n"
    "        if stl_out:\n"
    "            try:\n"
    "                BRepMesh_IncrementalMesh(shape, 0.2, False, 0.5, True)\n"
    "                writer = StlAPI_Writer()\n"
    "                writer.Write(shape, stl_out)\n"
    "                tess_ok = os.path.isfile(stl_out) and os.path.getsize(stl_out) > 0\n"
    "            except Exception:\n"
    "                tess_ok = False\n"
    "        _emit({\n"
    "            'status': 'ok',\n"
    "            'engine': 'ocp',\n"
    "            'solids': solids,\n"
    "            'valid': True,\n"
    "            'bbox': [round(d, 3) for d in dims],\n"
    "            'volume': round(float(vprops.Mass()), 2),\n"
    "            'area': round(float(sprops.Mass()), 2),\n"
    "            'faces': total_faces,\n"
    "            'face_types': face_types,\n"
    "            'cyls': _group_cyls(cyl_pairs),\n"
    "            'tess_ok': tess_ok,\n"
    "        })\n"
    "        raise SystemExit(0)\n"
    "    except SystemExit:\n"
    "        raise\n"
    "    except Exception as exc:\n"
    "        _emit({'status': 'error', 'engine': 'ocp', 'error': str(exc)[:200]})\n"
    "        raise SystemExit(0)\n"
    "# 3) trimesh (+ cascadio if installed)\n"
    "try:\n"
    "    import trimesh\n"
    "    mesh = trimesh.load(src, force='mesh')\n"
    "    verts = getattr(mesh, 'vertices', None)\n"
    "    faces = getattr(mesh, 'faces', None)\n"
    "    bounds = getattr(mesh, 'bounds', None)\n"
    "    nv = len(verts) if verts is not None else 0\n"
    "    nf = len(faces) if faces is not None else 0\n"
    "    ok_box = (\n"
    "        bounds is not None\n"
    "        and len(bounds) == 2\n"
    "        and all(math.isfinite(float(v)) for row in bounds for v in row)\n"
    "        and any(abs(float(bounds[1][i]) - float(bounds[0][i])) > 0 for i in range(3))\n"
    "    )\n"
    "    if nv > 0 and nf > 0 and ok_box:\n"
    "        tess_ok = False\n"
    "        if stl_out:\n"
    "            try:\n"
    "                mesh.export(stl_out)\n"
    "                tess_ok = os.path.isfile(stl_out) and os.path.getsize(stl_out) > 0\n"
    "            except Exception:\n"
    "                tess_ok = False\n"
    "        dims = [round(abs(float(bounds[1][i]) - float(bounds[0][i])), 3) for i in range(3)]\n"
    "        _emit({\n"
    "            'status': 'ok',\n"
    "            'engine': 'trimesh',\n"
    "            'solids': 1,\n"
    "            'bbox': dims,\n"
    "            'verts': nv,\n"
    "            'faces': nf,\n"
    "            'tess_ok': tess_ok,\n"
    "        })\n"
    "        raise SystemExit(0)\n"
    "except SystemExit:\n"
    "    raise\n"
    "except Exception:\n"
    "    pass\n"
    "_emit({'status': 'unavailable'})\n"
)


def _format_step_analytic_digest(filename: str, payload: Mapping[str, Any]) -> str:
    """Format a compact 1-line B-Rep CAD geometry digest (<= 280 chars)."""
    solids = payload.get("solids", 0)
    bbox = payload.get("bbox") or []
    parts: list[str] = [f"{filename}: solids={solids}", f"bbox={bbox}"]
    vol = payload.get("volume")
    if isinstance(vol, (int, float)) and math.isfinite(float(vol)):
        parts.append(f"vol={round(float(vol), 2)}")
    face_types = payload.get("face_types")
    faces = payload.get("faces")
    if isinstance(face_types, Mapping) and face_types:
        ft_str = ", ".join(f"{k}={v}" for k, v in face_types.items())
        parts.append(f"faces={faces} ({ft_str})")
    elif isinstance(faces, int) and faces > 0:
        verts = payload.get("verts")
        if isinstance(verts, int) and verts > 0:
            parts.append(f"mesh(verts={verts}, faces={faces})")
        else:
            parts.append(f"faces={faces}")
    cyls = payload.get("cyls")
    if isinstance(cyls, list) and cyls:
        cyl_tokens: list[str] = []
        for entry in cyls[:6]:
            if isinstance(entry, list) and len(entry) == 3:
                cyl_tokens.append(f"Ø{entry[0]}({entry[1]})x{entry[2]}")
        if cyl_tokens:
            parts.append(f"cyls=[{', '.join(cyl_tokens)}]")
    return ", ".join(parts)[:280]


def _probe_and_render_step_subprocess(
    src: Path,
    *,
    tmp_root: Path,
    env: dict[str, str],
    timeout_s: float = 12.0,
    render_views: bool = True,
) -> tuple[list[dict[str, Any]], list[str], str, str, list[tuple[str, bytes]]]:
    """Probe a ``.step``/``.stp`` B-Rep model and optionally render 4 orthographic/iso views.

    Returns ``(findings, hard_failures, meta, analytic_digest, labeled_views)``.
    Strictly read-only on ``src``; degrades gracefully to empty/unavailable when
    no STEP engine (``freecadcmd`` / ``OCP`` / ``trimesh+cascadio``) is installed.
    """
    findings: list[dict[str, Any]] = []
    hard_failures: list[str] = []
    meta = ""
    analytic_digest = ""
    labeled_views: list[tuple[str, bytes]] = []
    if src.suffix.lower() not in (".step", ".stp"):
        return findings, hard_failures, meta, analytic_digest, labeled_views

    tmp_root.mkdir(parents=True, exist_ok=True)
    probe_script = tmp_root / "step_probe.py"
    stl_path = tmp_root / "step_tess.stl"
    try:
        probe_script.write_text(_STEP_PREFLIGHT_SCRIPT, encoding="utf-8")
    except OSError:
        return findings, hard_failures, meta, analytic_digest, labeled_views

    ext_path = env.get("PATH") or _host_extended_path()
    cad_cli = _find_cad_step_cli(ext_path)
    sub_env = dict(env)
    sub_env["MPLBACKEND"] = "Agg"
    sub_env["LOP_STEP_SRC"] = str(src.resolve())
    sub_env["LOP_STEP_STL"] = str(stl_path)

    total_deadline = time.monotonic() + max(1.5, float(timeout_s))
    step_timeout = max(1.0, min(8.0, float(timeout_s) * 0.6))

    # Parse sentinel line ``LOP_STEP_JSON:{...}`` (handles freecadcmd banners cleanly).
    sentinel = "LOP_STEP_JSON:"

    def _parse_step_sentinel(out_bytes: bytes, err_bytes: bytes) -> dict[str, Any] | None:
        combined_text = (
            out_bytes.decode("utf-8", errors="replace")
            + "\n"
            + err_bytes.decode("utf-8", errors="replace")
        )
        for line in reversed(combined_text.splitlines()):
            pos = line.find(sentinel)
            if pos != -1:
                raw_json = line[pos + len(sentinel) :].strip()
                try:
                    parsed = json.loads(raw_json)
                    if isinstance(parsed, dict):
                        return parsed
                except Exception:  # noqa: BLE001
                    continue
        return None

    argv = [cad_cli, str(probe_script)] if cad_cli else [sys.executable, str(probe_script)]
    _rc, out, err, timed_out = _run_isolated_subprocess(
        argv, cwd=tmp_root, env=sub_env, timeout_s=step_timeout
    )
    if timed_out:
        msg = f"CAD_GEOMETRY_PROBE_TIMEOUT ({src.name}: timed out probing STEP geometry)"
        findings.append({"code": "CAD_GEOMETRY_PROBE_TIMEOUT", "message": msg, "blocking": False})
        meta = f"STEP probe timed out ({step_timeout:.0f}s)"
        return findings, hard_failures, meta, analytic_digest, labeled_views

    payload = _parse_step_sentinel(out, err)
    # If ``freecadcmd`` exited without emitting a sentinel (e.g. headless X11/libGL
    # crash), fall back to ``sys.executable`` (OCP / cadquery / trimesh) when budget allows.
    if payload is None and cad_cli:
        rem_fallback = total_deadline - time.monotonic()
        if rem_fallback >= 1.0:
            fb_timeout = min(step_timeout, rem_fallback)
            _fb_rc, fb_out, fb_err, fb_timed_out = _run_isolated_subprocess(
                [sys.executable, str(probe_script)],
                cwd=tmp_root,
                env=sub_env,
                timeout_s=fb_timeout,
            )
            if fb_timed_out:
                msg = f"CAD_GEOMETRY_PROBE_TIMEOUT ({src.name}: timed out probing STEP geometry)"
                findings.append(
                    {"code": "CAD_GEOMETRY_PROBE_TIMEOUT", "message": msg, "blocking": False}
                )
                meta = f"STEP probe timed out ({fb_timeout:.0f}s)"
                return findings, hard_failures, meta, analytic_digest, labeled_views
            payload = _parse_step_sentinel(fb_out, fb_err)

    if payload is None:
        # Never infer blocking CAD_GEOMETRY_INVALID from raw stderr substrings when no
        # sentinel was parsed (env/display/loader crashes degrade to unavailable; real
        # corrupt/empty STEP files emit LOP_STEP_JSON:{"status": "invalid"|"error"}).
        return findings, hard_failures, meta, analytic_digest, labeled_views

    status = payload.get("status")
    if status == "unavailable":
        return findings, hard_failures, meta, analytic_digest, labeled_views
    if status == "invalid":
        msg = (
            f"CAD_GEOMETRY_INVALID ({src.name}: solids={payload.get('solids', 0)}, "
            "empty or non-finite STEP bounding box)"
        )
        findings.append({"code": "CAD_GEOMETRY_INVALID", "message": msg, "blocking": True})
        hard_failures.append(msg)
        return findings, hard_failures, meta, analytic_digest, labeled_views
    if status == "error":
        msg = f"CAD_GEOMETRY_INVALID ({src.name}: {payload.get('error', 'STEP load failed')})"
        findings.append({"code": "CAD_GEOMETRY_INVALID", "message": msg, "blocking": True})
        hard_failures.append(msg)
        return findings, hard_failures, meta, analytic_digest, labeled_views

    if status == "ok":
        analytic_digest = _format_step_analytic_digest(src.name, payload)
        meta = analytic_digest
        rem_s = total_deadline - time.monotonic()
        if render_views and stl_path.is_file() and stl_path.stat().st_size > 0 and rem_s >= 1.5:
            _sf, _sh, _sm, stl_views = _probe_and_render_cad_subprocess(
                stl_path,
                tmp_root=tmp_root,
                env=env,
                timeout_s=min(8.0, rem_s),
                render_views=True,
            )
            labeled_views = stl_views
    return findings, hard_failures, meta, analytic_digest, labeled_views


def _find_melt_binary(ext_path: str) -> str | None:
    """Discover a host ``melt`` CLI binary on extended PATH or generic ``/snap/bin/*.melt``."""
    found = shutil.which("melt", path=ext_path or None)
    if found:
        return found
    if not is_windows():
        snap_dir = Path("/snap/bin")
        if snap_dir.is_dir():
            try:
                for cand in sorted(snap_dir.glob("*.melt")):
                    if cand.is_file() and os.access(cand, os.X_OK):
                        return str(cand)
            except OSError:
                pass
    return None


_CAD_PREFLIGHT_SCRIPT = (
    "import json, math, os, pathlib, sys\n"
    "src, out_dir, want_views = sys.argv[1], sys.argv[2], sys.argv[3] == '1'\n"
    "try:\n"
    "    import trimesh\n"
    "except Exception:\n"
    "    print(json.dumps({'status': 'unavailable'}))\n"
    "    raise SystemExit(0)\n"
    "try:\n"
    "    mesh = trimesh.load(src, force='mesh')\n"
    "    verts = getattr(mesh, 'vertices', None)\n"
    "    faces = getattr(mesh, 'faces', None)\n"
    "    bounds = getattr(mesh, 'bounds', None)\n"
    "    nv = len(verts) if verts is not None else 0\n"
    "    nf = len(faces) if faces is not None else 0\n"
    "    ok_box = (\n"
    "        bounds is not None\n"
    "        and len(bounds) == 2\n"
    "        and all(math.isfinite(float(v)) for row in bounds for v in row)\n"
    "        and any(abs(float(bounds[1][i]) - float(bounds[0][i])) > 0 for i in range(3))\n"
    "    )\n"
    "    if nv <= 0 or nf <= 0 or not ok_box:\n"
    "        print(json.dumps({'status': 'invalid', 'verts': nv, 'faces': nf}))\n"
    "        raise SystemExit(0)\n"
    "    extents = [round(abs(float(bounds[1][i]) - float(bounds[0][i])), 3) for i in range(3)]\n"
    "    views_out = []\n"
    "    tris = getattr(mesh, 'triangles', None)\n"
    "    if want_views and tris is not None and len(tris) > 0:\n"
    "        try:\n"
    "            import matplotlib\n"
    "            matplotlib.use('Agg')\n"
    "            import matplotlib.pyplot as plt\n"
    "            from mpl_toolkits.mplot3d.art3d import Poly3DCollection\n"
    "            sample = tris[:4000]\n"
    "            pathlib.Path(out_dir).mkdir(parents=True, exist_ok=True)\n"
    "            for idx, (vn, el, az) in enumerate(\n"
    "                [('Front', 0, 0), ('Right', 0, 90), ('Top', 90, -90), ('Iso', 30, 45)]\n"
    "            ):\n"
    "                fig = plt.figure(figsize=(4, 4), dpi=120)\n"
    "                ax = fig.add_subplot(111, projection='3d')\n"
    "                ax.add_collection3d(\n"
    "                    Poly3DCollection(\n"
    "                        sample,\n"
    "                        facecolor=(0.55, 0.72, 0.88, 0.85),\n"
    "                        edgecolor=(0.2, 0.25, 0.32, 0.35),\n"
    "                        linewidths=0.3,\n"
    "                    )\n"
    "                )\n"
    "                ax.set_xlim(bounds[0][0], bounds[1][0])\n"
    "                ax.set_ylim(bounds[0][1], bounds[1][1])\n"
    "                ax.set_zlim(bounds[0][2], bounds[1][2])\n"
    "                ax.view_init(elev=el, azim=az)\n"
    "                ax.set_title(vn)\n"
    "                vp = os.path.join(out_dir, f'view-{idx}.png')\n"
    "                fig.savefig(vp, format='png', bbox_inches='tight')\n"
    "                plt.close(fig)\n"
    "                views_out.append([vn, vp])\n"
    "        except Exception:\n"
    "            views_out = []\n"
    "    print(json.dumps({'status': 'ok', 'verts': nv, 'faces': nf,\n"
    "        'extents': extents, 'views': views_out}))\n"
    "except Exception as exc:\n"
    "    print(json.dumps({'status': 'error', 'error': str(exc)[:220]}))\n"
)


def _probe_and_render_cad_subprocess(
    src: Path,
    *,
    tmp_root: Path,
    env: dict[str, str],
    timeout_s: float = 10.0,
    render_views: bool = True,
) -> tuple[list[dict[str, Any]], list[str], str, list[tuple[str, bytes]]]:
    """Probe (and optionally 4-view render) a 3D mesh in a timeout-bounded isolated subprocess."""
    findings: list[dict[str, Any]] = []
    hard_failures: list[str] = []
    meta = ""
    labeled_views: list[tuple[str, bytes]] = []
    if src.suffix.lower() not in (".stl", ".obj", ".ply"):
        return findings, hard_failures, meta, labeled_views
    sub_env = dict(env)
    sub_env["MPLBACKEND"] = "Agg"
    views_dir = tmp_root / "cad_views"
    bounded_timeout = max(1.0, min(10.0, float(timeout_s)))
    argv = [
        sys.executable,
        "-c",
        _CAD_PREFLIGHT_SCRIPT,
        str(src.resolve()),
        str(views_dir),
        "1" if render_views else "0",
    ]
    rc, out, err, timed_out = _run_isolated_subprocess(
        argv, cwd=tmp_root, env=sub_env, timeout_s=bounded_timeout
    )
    if timed_out:
        msg = f"CAD_GEOMETRY_PROBE_TIMEOUT ({src.name}: timed out probing 3D mesh)"
        findings.append({"code": "CAD_GEOMETRY_PROBE_TIMEOUT", "message": msg, "blocking": False})
        meta = f"3D mesh probe timed out ({bounded_timeout:.0f}s)"
        return findings, hard_failures, meta, labeled_views
    raw_out = out.decode("utf-8", errors="replace").strip()
    if rc != 0 or not raw_out:
        detail = err.decode("utf-8", errors="replace").strip()[:220]
        if detail and "No module named" not in detail:
            msg = f"CAD_GEOMETRY_INVALID ({src.name}: {detail})"
            findings.append({"code": "CAD_GEOMETRY_INVALID", "message": msg, "blocking": True})
            hard_failures.append(msg)
        return findings, hard_failures, meta, labeled_views
    try:
        payload = json.loads(raw_out.splitlines()[-1])
    except Exception:  # noqa: BLE001
        return findings, hard_failures, meta, labeled_views
    status = payload.get("status") if isinstance(payload, dict) else None
    if status == "invalid":
        msg = (
            f"CAD_GEOMETRY_INVALID ({src.name}: verts={payload.get('verts', 0)}, "
            f"faces={payload.get('faces', 0)}, empty or non-finite bounding box)"
        )
        findings.append({"code": "CAD_GEOMETRY_INVALID", "message": msg, "blocking": True})
        hard_failures.append(msg)
    elif status == "error":
        msg = f"CAD_GEOMETRY_INVALID ({src.name}: {payload.get('error', 'load failed')})"
        findings.append({"code": "CAD_GEOMETRY_INVALID", "message": msg, "blocking": True})
        hard_failures.append(msg)
    elif status == "ok":
        meta = (
            f"mesh verts={payload.get('verts', 0)}, faces={payload.get('faces', 0)}, "
            f"bbox={payload.get('extents', [])}"
        )
        for item in payload.get("views") or ():
            if isinstance(item, list) and len(item) == 2:
                vname, vpath = str(item[0]), Path(str(item[1]))
                if vpath.is_file():
                    try:
                        labeled_views.append((vname, vpath.read_bytes()))
                    except OSError:
                        pass
    return findings, hard_failures, meta, labeled_views


def _run_native_cli_validation(
    src: Path,
    *,
    tmp_root: Path,
    env: dict[str, str],
    timeout_s: float = 10.0,
    skip_cad_cli: bool = False,
) -> tuple[list[dict[str, Any]], list[str], str]:
    """Run read-only native CLI validation purely by file extension (<=10s, $0)."""
    # Returns (finding_dicts, hard_failures, metadata_summary). Never mutates src
    # or writes outside tmp_root.
    suffix = src.suffix.lower()
    ext_path = env.get("PATH") or _host_extended_path()
    findings: list[dict[str, Any]] = []
    hard_failures: list[str] = []
    meta = ""
    bounded_timeout = max(1.0, min(10.0, float(timeout_s)))

    if suffix == ".mlt":
        melt_bin = _find_melt_binary(ext_path)
        if melt_bin is not None:
            tmp_root.mkdir(parents=True, exist_ok=True)
            copied = tmp_root / f"validate_{src.name}"
            try:
                shutil.copyfile(src, copied)
            except OSError:
                return findings, hard_failures, meta
            # MLT's xml consumer prints to stdout by default; pass no_meta=1 as a
            # separate key=value arg (xml:no_assets would bind resource=no_assets).
            argv = [
                melt_bin,
                "-silent",
                str(copied),
                "in=0",
                "out=0",
                "-consumer",
                "xml",
                "no_meta=1",
            ]
            rc, out, err, timed_out = _run_isolated_subprocess(
                argv, cwd=src.parent, env=env, timeout_s=bounded_timeout
            )
            bin_label = Path(melt_bin).name
            out_txt = out.decode("utf-8", errors="replace")
            err_txt = err.decode("utf-8", errors="replace").strip()
            has_timeline = any(
                tok in out_txt for tok in ("<producer", "<chain", "<playlist", "<tractor")
            )
            load_err_re = re.search(
                r"(?:failed to load|unable to open|invalid\s+xml|parse error|not a valid)",
                f"{err_txt}\n{out_txt[:400]}",
                re.IGNORECASE,
            )
            if timed_out:
                msg = f"NATIVE_CLI_VALIDATION_TIMEOUT ({bin_label} timed out on {src.name})"
                findings.append(
                    {"code": "NATIVE_CLI_VALIDATION_TIMEOUT", "message": msg, "blocking": False}
                )
                meta = f"native CLI {bin_label} timed out ({bounded_timeout:.0f}s)"
            elif (
                rc != 0
                or (load_err_re is not None and not has_timeline)
                or (not has_timeline and out_txt.strip() == "")
            ):
                tail = (err_txt or out_txt.strip())[:220]
                msg = (
                    f"NATIVE_CLI_VALIDATION_FAILED ({bin_label} rc={rc} on {src.name}: "
                    f"{tail or 'failed to load project timeline'})"
                )
                findings.append(
                    {"code": "NATIVE_CLI_VALIDATION_FAILED", "message": msg, "blocking": True}
                )
                hard_failures.append(msg)
            else:
                meta = f"native CLI {bin_label} dry-run OK"
        return findings, hard_failures, meta

    if suffix in VIDEO_EXTENSIONS or suffix in AUDIO_EXTENSIONS:
        ffprobe = shutil.which("ffprobe", path=ext_path or None)
        if ffprobe is not None:
            argv = [
                ffprobe,
                "-v",
                "error",
                "-show_format",
                "-show_streams",
                "-of",
                "json",
                str(src.resolve()),
            ]
            rc, out, err, timed_out = _run_isolated_subprocess(
                argv, cwd=tmp_root, env=env, timeout_s=bounded_timeout
            )
            if timed_out:
                msg = f"MEDIA_PROBE_TIMEOUT (ffprobe timed out on {src.name})"
                findings.append({"code": "MEDIA_PROBE_TIMEOUT", "message": msg, "blocking": False})
                meta = f"ffprobe timed out ({bounded_timeout:.0f}s)"
            elif rc != 0:
                tail = err.decode("utf-8", errors="replace").strip()[:220]
                msg = (
                    f"MEDIA_PROBE_FAILED (ffprobe rc={rc} on {src.name}: "
                    f"{tail or 'corrupt media'})"
                )
                findings.append({"code": "MEDIA_PROBE_FAILED", "message": msg, "blocking": True})
                hard_failures.append(msg)
            else:
                try:
                    payload = json.loads(out.decode("utf-8", errors="replace"))
                    streams = payload.get("streams") if isinstance(payload, dict) else None
                    if not isinstance(streams, list) or not streams:
                        msg = f"MEDIA_PROBE_FAILED ({src.name} has 0 streams)"
                        findings.append(
                            {"code": "MEDIA_PROBE_FAILED", "message": msg, "blocking": True}
                        )
                        hard_failures.append(msg)
                    else:
                        _dur, _nbf, _has_v, meta = _summarize_ffprobe(payload)
                except Exception as exc:  # noqa: BLE001
                    msg = f"MEDIA_PROBE_FAILED (invalid ffprobe JSON for {src.name}: {exc})"
                    findings.append(
                        {"code": "MEDIA_PROBE_FAILED", "message": msg, "blocking": True}
                    )
                    hard_failures.append(msg)
        return findings, hard_failures, meta

    if suffix in CAD_3D_EXTENSIONS and not skip_cad_cli:
        cad_f, cad_hard, cad_meta, _views = _probe_and_render_cad_subprocess(
            src, tmp_root=tmp_root, env=env, timeout_s=bounded_timeout, render_views=False
        )
        return cad_f, cad_hard, cad_meta

    return findings, hard_failures, meta


def _capture_active_process_digest(secrets: Sequence[str] = ()) -> list[str]:
    """Return a bounded (<=8), credential-free digest of active desktop/service process names."""
    if is_windows():
        return []
    ps_bin = shutil.which("ps")
    if not ps_bin:
        return []
    try:
        proc = subprocess.run(
            [ps_bin, "-eo", "comm="],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
    except Exception:  # noqa: BLE001
        return []
    if proc.returncode != 0:
        return []
    from local_operator.redaction_shapes import scrub_secrets

    ignore = frozenset(
        {
            "ps",
            "sh",
            "bash",
            "zsh",
            "dash",
            "init",
            "systemd",
            "kthreadd",
            "launchd",
            "loginwindow",
            "kernel_task",
        }
    )
    seen: list[str] = []
    seen_set: set[str] = set()
    for line in proc.stdout.splitlines():
        name = Path(line.strip()).name
        if not name or name.startswith("-") or name.lower() in ignore:
            continue
        cleaned = scrub_secrets(name, secrets)[:48]
        if cleaned and cleaned not in seen_set:
            seen_set.add(cleaned)
            seen.append(cleaned)
            if len(seen) >= 8:
                break
    return seen


def _save_image_content(img: ImageContent, dest_stem: Path) -> Path:
    ext = ".jpg" if "jpeg" in (img.mime_type or "").lower() else ".png"
    out = dest_stem.with_suffix(ext)
    out.write_bytes(base64.b64decode(img.data))
    return out


def _rasterize_pdf_to_dir(
    pdf_path: Path,
    out_dir: Path,
    *,
    tmp_root: Path,
    env: dict[str, str],
    dpi: int,
    max_pages: int,
    timeout_s: float,
) -> tuple[list[Path], int | None, str | None, str | None, bool]:
    """Rasterize up to ``max_pages`` PDF pages into ``out_dir/page-001.png ...``.

    Returns ``(saved_pages, total_pages, renderer_name, error_msg, timed_out)``.
    """
    ext_path = env.get("PATH") or _host_extended_path()
    try:
        total_pages = pdf_page_count(pdf_path.read_bytes())
    except OSError as exc:
        return [], None, None, f"Failed reading PDF {pdf_path.name}: {exc}", False
    if total_pages is not None and total_pages <= 0:
        return [], 0, None, f"PDF {pdf_path.name} has 0 renderable pages", False
    last_page = min(total_pages, max_pages) if total_pages is not None else max_pages
    pdftoppm = shutil.which("pdftoppm", path=ext_path or None)
    gs = shutil.which("gs", path=ext_path or None)
    if not pdftoppm and not gs:
        return [], total_pages, None, None, False  # unavailable

    out_dir.mkdir(parents=True, exist_ok=True)
    if pdftoppm:
        prefix = tmp_root / "pf_page"
        argv = [
            pdftoppm,
            "-png",
            "-r",
            str(dpi),
            "-f",
            "1",
            "-l",
            str(last_page),
            str(pdf_path),
            str(prefix),
        ]
        rc, _out, err, timed_out = _run_isolated_subprocess(
            argv, cwd=tmp_root, env=env, timeout_s=timeout_s
        )
        if timed_out:
            return [], total_pages, "pdftoppm", "Timed out rasterizing PDF via pdftoppm", True
        if rc != 0:
            detail = err.decode("utf-8", errors="replace").strip()[:220]
            return [], total_pages, "pdftoppm", f"pdftoppm failed (rc={rc}): {detail}", False
        raw_pngs = sorted(
            (p for p in tmp_root.glob("pf_page-*.png") if p.is_file() and p.stat().st_size > 0),
            key=lambda p: [int(n) for n in re.findall(r"\d+", p.stem)] or [0],
        )
        renderer = "pdftoppm"
    else:
        assert gs is not None
        pattern = tmp_root / "pf_gs_%d.png"
        argv = [
            gs,
            "-dSAFER",
            "-dBATCH",
            "-dNOPAUSE",
            "-q",
            "-sDEVICE=png16m",
            f"-r{dpi}",
            "-dFirstPage=1",
            f"-dLastPage={last_page}",
            f"-sOutputFile={pattern}",
            str(pdf_path),
        ]
        rc, _out, err, timed_out = _run_isolated_subprocess(
            argv, cwd=tmp_root, env=env, timeout_s=timeout_s
        )
        if timed_out:
            return [], total_pages, "gs", "Timed out rasterizing PDF via gs", True
        if rc != 0:
            detail = err.decode("utf-8", errors="replace").strip()[:220]
            return [], total_pages, "gs", f"gs failed (rc={rc}): {detail}", False
        raw_pngs = sorted(
            (p for p in tmp_root.glob("pf_gs_*.png") if p.is_file() and p.stat().st_size > 0),
            key=lambda p: [int(n) for n in re.findall(r"\d+", p.stem)] or [0],
        )
        renderer = "gs"

    saved_pages: list[Path] = []
    for idx, src_png in enumerate(raw_pngs[:max_pages], start=1):
        dest = out_dir / f"page-{idx:03d}.png"
        shutil.copyfile(src_png, dest)
        saved_pages.append(dest)
    if total_pages is None:
        total_pages = len(saved_pages)
    return saved_pages, total_pages, renderer, None, False


def _pptx_slide_digests(path: Path, *, max_pages: int = 40) -> list[str] | None:
    """Return ordered per-slide SHA-256 digests (slide XML + linked charts & media)."""
    from local_operator.harness.artifact_integrity import (
        XmlReadBudget,
        _lookup_member,
        _validate_zip_archive,
        safe_parse_xml_bytes,
        safe_read_zip_member,
    )

    budget = XmlReadBudget(max_total_bytes=16 * 1024 * 1024)
    try:
        with zipfile.ZipFile(path, "r") as zf:
            member_map = _validate_zip_archive(zf)
            pres_info = _lookup_member(member_map, "ppt/presentation.xml")
            rels_info = _lookup_member(member_map, "ppt/_rels/presentation.xml.rels")
            slide_paths: list[str] = []
            if pres_info is not None and rels_info is not None:
                pres_root = safe_parse_xml_bytes(
                    safe_read_zip_member(zf, pres_info, budget=budget),
                    context="ppt/presentation.xml",
                )
                rels_root = safe_parse_xml_bytes(
                    safe_read_zip_member(zf, rels_info, budget=budget),
                    context="ppt/_rels/presentation.xml.rels",
                )
                rid_to_target: dict[str, str] = {}
                for rel in rels_root.iter():
                    if _xml_ns_and_local(rel.tag)[1] == "relationship":
                        rid = (rel.attrib.get("Id") or "").strip()
                        tgt = (rel.attrib.get("Target") or "").strip()
                        if rid and tgt:
                            rid_to_target[rid] = tgt
                for elem in pres_root.iter():
                    if _xml_ns_and_local(elem.tag)[1] != "sldid":
                        continue
                    # ``<p:sldId id="256" r:id="rId2"/>`` puts unqualified numeric ``id``
                    # before relationships-namespaced ``r:id``; prefer the relationships
                    # namespace (or an attribute value present in ``rid_to_target``).
                    rid = ""
                    fallback_rid = ""
                    for ak, av in elem.attrib.items():
                        ns, local = _xml_ns_and_local(ak)
                        cand = av.strip()
                        if local != "id" or not cand:
                            continue
                        if "relationships" in ns:
                            rid = cand
                            break
                        if not fallback_rid and cand in rid_to_target:
                            fallback_rid = cand
                    rid = rid or fallback_rid
                    tgt = rid_to_target.get(rid, "")
                    if not tgt:
                        continue
                    norm_tgt = posixpath.normpath(
                        tgt.lstrip("/") if tgt.startswith("/") else posixpath.join("ppt", tgt)
                    )
                    if _lookup_member(member_map, norm_tgt) is not None:
                        slide_paths.append(norm_tgt)

            if not slide_paths:
                raw_slides = [
                    info.filename
                    for info in member_map.values()
                    if re.match(r"^ppt/slides/slide\d+\.xml$", info.filename, re.IGNORECASE)
                ]
                raw_slides.sort(key=lambda s: [int(n) for n in re.findall(r"\d+", s)] or [0])
                slide_paths = raw_slides

            if not slide_paths:
                return None

            digests: list[str] = []
            for s_path in slide_paths[:max_pages]:
                s_info = _lookup_member(member_map, s_path)
                if s_info is None:
                    continue
                h = hashlib.sha256()
                s_bytes = safe_read_zip_member(zf, s_info, budget=budget)
                try:
                    canon = ET.canonicalize(s_bytes.decode("utf-8", errors="replace"))
                    h.update(canon.encode("utf-8"))
                except Exception:  # noqa: BLE001
                    h.update(s_bytes)

                # Hash linked chart XML and embedded media assets referenced by this slide.
                s_dir = posixpath.dirname(s_path)
                s_base = posixpath.basename(s_path)
                s_rels_path = posixpath.join(s_dir, "_rels", f"{s_base}.rels")
                s_rels_info = _lookup_member(member_map, s_rels_path)
                if s_rels_info is not None:
                    try:
                        s_rels_root = safe_parse_xml_bytes(
                            safe_read_zip_member(zf, s_rels_info, budget=budget),
                            context=s_rels_path,
                        )
                        linked_targets: list[str] = []
                        for rel in s_rels_root.iter():
                            if _xml_ns_and_local(rel.tag)[1] != "relationship":
                                continue
                            if (rel.attrib.get("TargetMode") or "").strip().lower() == "external":
                                continue
                            tgt = (rel.attrib.get("Target") or "").strip()
                            if not tgt:
                                continue
                            norm = posixpath.normpath(
                                tgt.lstrip("/")
                                if tgt.startswith("/")
                                else posixpath.join(s_dir, tgt)
                            )
                            low = norm.lower()
                            if low.startswith(("ppt/charts/", "ppt/media/")):
                                linked_targets.append(norm)
                        for norm in sorted(set(linked_targets)):
                            t_info = _lookup_member(member_map, norm)
                            if t_info is None or t_info.file_size > 8 * 1024 * 1024:
                                continue
                            t_bytes = safe_read_zip_member(zf, t_info, budget=budget)
                            h.update(b"\x00" + norm.encode("utf-8") + b"\x00")
                            h.update(hashlib.sha256(t_bytes).digest())
                    except Exception:  # noqa: BLE001
                        pass
                digests.append(h.hexdigest())
            return digests
    except Exception:  # noqa: BLE001
        return None


def _odp_page_digests(path: Path, *, max_pages: int = 40) -> list[str] | None:
    """Return ordered per-page SHA-256 digests for ``.odp`` presentations."""
    from local_operator.harness.artifact_integrity import (
        XmlReadBudget,
        _lookup_member,
        _validate_zip_archive,
        safe_parse_xml_bytes,
        safe_read_zip_member,
    )

    budget = XmlReadBudget(max_total_bytes=16 * 1024 * 1024)
    try:
        with zipfile.ZipFile(path, "r") as zf:
            member_map = _validate_zip_archive(zf)
            content_info = _lookup_member(member_map, "content.xml")
            if content_info is None:
                return None
            root = safe_parse_xml_bytes(
                safe_read_zip_member(zf, content_info, budget=budget),
                context="content.xml",
            )
            pages = [el for el in root.iter() if _xml_ns_and_local(el.tag)[1] == "page"]
            if not pages:
                return None
            digests: list[str] = []
            for page in pages[:max_pages]:
                h = hashlib.sha256()
                h.update(ET.tostring(page, encoding="utf-8"))
                hrefs: list[str] = []
                for sub in page.iter():
                    for ak, av in sub.attrib.items():
                        if _xml_ns_and_local(ak)[1] == "href":
                            cleaned = av.strip().lstrip("./")
                            if cleaned and not cleaned.lower().startswith(
                                ("http://", "https://", "mailto:", "data:", "#")
                            ):
                                hrefs.append(posixpath.normpath(cleaned))
                for href in sorted(set(hrefs)):
                    m_info = _lookup_member(member_map, href)
                    if m_info is None or m_info.file_size > 8 * 1024 * 1024:
                        continue
                    try:
                        m_bytes = safe_read_zip_member(zf, m_info, budget=budget)
                        h.update(b"\x00" + href.encode("utf-8") + b"\x00")
                        h.update(hashlib.sha256(m_bytes).digest())
                    except Exception:  # noqa: BLE001
                        pass
                digests.append(h.hexdigest())
            return digests
    except Exception:  # noqa: BLE001
        return None


def _pdf_page_digests(path: Path, *, max_pages: int = 40) -> list[str] | None:
    """Return ordered per-page SHA-256 digests (text + content stream) for ``.pdf``."""
    try:
        from pypdf import PdfReader
    except Exception:  # noqa: BLE001
        return None
    try:
        reader = PdfReader(str(path))
        digests: list[str] = []
        for page in reader.pages[:max_pages]:
            h = hashlib.sha256()
            try:
                txt = page.extract_text() or ""
                h.update(txt.encode("utf-8", errors="replace"))
            except Exception:  # noqa: BLE001
                pass
            h.update(b"\x00")
            try:
                contents = page.get_contents()
                if contents is not None:
                    raw = contents.get_data()
                    if isinstance(raw, (bytes, bytearray)):
                        h.update(raw)
            except Exception:  # noqa: BLE001
                pass
            digests.append(h.hexdigest())
        return digests or None
    except Exception:  # noqa: BLE001
        return None


def _find_changed_page_indices(
    src: Path,
    backup_path: Path,
    *,
    max_pages: int = 40,
) -> tuple[int, ...]:
    """Return 1-based sorted indices of slides/pages changed vs ``backup_path`` ($0, fail-open)."""
    suffix = src.suffix.lower()
    if suffix not in (".pptx", ".pptm", ".odp", ".pdf"):
        return ()
    try:
        if (
            src.is_symlink()
            or backup_path.is_symlink()
            or not src.is_file()
            or not backup_path.is_file()
        ):
            return ()
        if src.stat().st_size > MAX_PREVIEW_FILE_BYTES or (
            backup_path.stat().st_size > MAX_PREVIEW_FILE_BYTES
        ):
            return ()
    except OSError:
        return ()

    if suffix in (".pptx", ".pptm"):
        post = _pptx_slide_digests(src, max_pages=max_pages)
        pre = _pptx_slide_digests(backup_path, max_pages=max_pages)
    elif suffix == ".odp":
        post = _odp_page_digests(src, max_pages=max_pages)
        pre = _odp_page_digests(backup_path, max_pages=max_pages)
    else:
        post = _pdf_page_digests(src, max_pages=max_pages)
        pre = _pdf_page_digests(backup_path, max_pages=max_pages)

    if not post or pre is None:
        return ()
    changed: list[int] = []
    for idx, digest in enumerate(post, start=1):
        if idx > len(pre) or digest != pre[idx - 1]:
            changed.append(idx)
    return tuple(changed)


def _build_preflight_page_sheets(
    saved_pages: list[Path],
    *,
    art_dir: Path,
    display_path: str,
    changed_pages: Sequence[int] = (),
    total_pages: int | None = None,
    max_initial_images: int = 2,
    changed_note_out: list[str] | None = None,
) -> tuple[list[str], list[tuple[ImageContent, str]]]:
    """Assemble bounded single-page sheets (<=2), diff-prioritized high-res sheets, or grids."""
    sheet_paths: list[str] = []
    inline_candidates: list[tuple[ImageContent, str]] = []
    saved_count = len(saved_pages)
    display_total = max(saved_count, int(total_pages)) if total_pages is not None else saved_count
    valid_changed = sorted({int(p) for p in changed_pages if 1 <= int(p) <= saved_count})

    # Diff-prioritized high-resolution mode for >6-page documents/decks where a
    # strict subset of slides/pages changed vs baseline.
    if display_total > 6 and 0 < len(valid_changed) < display_total:
        if len(valid_changed) <= 2:
            for idx, page_num in enumerate(valid_changed, start=1):
                try:
                    b_img, _w, _h = bound_preview_image(
                        saved_pages[page_num - 1].read_bytes(), max_edge=IMAGE_SCREEN_MAX_EDGE
                    )
                    saved_sheet = _save_image_content(b_img, art_dir / f"sheet-changed-{idx:02d}")
                    sheet_paths.append(str(saved_sheet))
                    inline_candidates.append(
                        (b_img, f"{display_path} p{page_num}/{display_total} [changed]")
                    )
                except Exception:  # noqa: BLE001
                    continue
            if inline_candidates:
                if changed_note_out is not None:
                    changed_note_out.append(
                        f"{display_path}: changed slides/pages vs baseline: {valid_changed} "
                        "(attached at high resolution)"
                    )
                return sheet_paths, inline_candidates
        else:
            max_sheets = max(1, min(2, int(max_initial_images)))
            shown_pages = valid_changed[: max_sheets * 4]
            rasters: list[tuple[int, bytes]] = []
            for page_num in shown_pages:
                try:
                    rasters.append((page_num, saved_pages[page_num - 1].read_bytes()))
                except OSError:
                    continue
            if rasters:
                try:
                    grids, grid_notes = _compose_contact_sheets(
                        rasters,
                        max_edge=IMAGE_SCREEN_MAX_EDGE,
                        grid_rows=2,
                        grid_cols=2,
                    )
                    for g_idx, g_img in enumerate(grids[:max_sheets], start=1):
                        saved_sheet = _save_image_content(
                            g_img, art_dir / f"sheet-changed-{g_idx:02d}"
                        )
                        sheet_paths.append(str(saved_sheet))
                        note = (
                            grid_notes[g_idx - 1] if g_idx <= len(grid_notes) else f"sheet {g_idx}"
                        )
                        inline_candidates.append((g_img, f"{display_path} ({note} [changed])"))
                    if inline_candidates:
                        if changed_note_out is not None:
                            if len(valid_changed) > len(shown_pages):
                                changed_note_out.append(
                                    f"{display_path}: changed slides/pages vs baseline: "
                                    f"{valid_changed[:16]} (high-res sheets show "
                                    f"{shown_pages}; inspect remaining if needed)"
                                )
                            else:
                                changed_note_out.append(
                                    f"{display_path}: changed slides/pages vs baseline: "
                                    f"{valid_changed} (attached at high resolution)"
                                )
                        return sheet_paths, inline_candidates
                except Exception:  # noqa: BLE001
                    pass

    if len(saved_pages) <= 2:
        for idx, p_path in enumerate(saved_pages, start=1):
            try:
                b_img, _w, _h = bound_preview_image(
                    p_path.read_bytes(), max_edge=IMAGE_SCREEN_MAX_EDGE
                )
                saved_sheet = _save_image_content(b_img, art_dir / f"sheet-{idx:02d}")
                sheet_paths.append(str(saved_sheet))
                inline_candidates.append((b_img, f"{display_path} p{idx}/{display_total}"))
            except Exception:  # noqa: BLE001
                continue
        return sheet_paths, inline_candidates
    rasters = [(idx, p_path.read_bytes()) for idx, p_path in enumerate(saved_pages, start=1)]
    grid_rows = (
        CONTACT_SHEET_DENSE_ROWS
        if len(saved_pages) > CONTACT_SHEET_CELLS * MAX_PREFLIGHT_INITIAL_IMAGES
        else CONTACT_SHEET_ROWS
    )
    try:
        grids, grid_notes = _compose_contact_sheets(
            rasters, max_edge=IMAGE_SCREEN_MAX_EDGE, grid_rows=grid_rows
        )
        for g_idx, g_img in enumerate(grids, start=1):
            saved_sheet = _save_image_content(g_img, art_dir / f"sheet-{g_idx:02d}")
            sheet_paths.append(str(saved_sheet))
            note = grid_notes[g_idx - 1] if g_idx <= len(grid_notes) else f"sheet {g_idx}"
            inline_candidates.append((g_img, f"{display_path} ({note})"))
    except Exception:  # noqa: BLE001
        pass
    return sheet_paths, inline_candidates


_EXPLICIT_CHART_LABELS_REQUEST_RE = re.compile(
    r"\b(?:data[\s-]+labels?|value[\s-]+labels?|chart[\s-]+labels?|"
    r"percent(?:age)?[\s-]+labels?|numeric[\s-]+labels?|"
    r"bar[\s-]+labels?|slice[\s-]+labels?|point[\s-]+labels?|"
    r"showVal|showPercent|"
    r"(?:(?:show|display|add|include|enable|retain|keep|preserve|put)\s+"
    r"(?:the\s+)?(?:values?|percentages?|numbers?|labels?)|label(?:s|ed|ing)?)\s+"
    r"(?:on|above|inside|over)\s+"
    r"(?:each\s+|every\s+|all\s+|the\s+)?"
    r"(?:bars?|slices?|points?|data\s+points?|series|chart|pie))\b",
    re.IGNORECASE,
)


def _ooxml_bool_val(elem: Any, *, default: bool = True) -> bool:
    """Parse an OOXML ``CT_Boolean`` ``val`` attribute (omitted defaults to True)."""
    raw = elem.attrib.get("val")
    if raw is None:
        return default
    norm = str(raw).strip().lower()
    if norm in ("0", "false", "off", "no"):
        return False
    if norm in ("1", "true", "on", "yes", ""):
        return True
    return default


def _extract_xlsx_formula_error_cells(path: Path) -> set[tuple[str, str, str]]:
    """Collect exact ``(sheet_name, cell_ref, error_val)`` formula error cells (bomb-safe)."""
    from local_operator.harness.artifact_integrity import (
        EXCEL_ERROR_VALUES,
        OOXML_MAX_ENTRIES,
        OoxmlSafetyError,
        XmlReadBudget,
        _local_name,
        _lookup_member,
        _parse_rels,
        safe_parse_xml_bytes,
        safe_read_zip_member,
    )

    errors: set[tuple[str, str, str]] = set()
    budget = XmlReadBudget()
    try:
        with zipfile.ZipFile(path, "r") as zf:
            infos = zf.infolist()
            if len(infos) > OOXML_MAX_ENTRIES:
                return errors
            member_map = {info.filename: info for info in infos}
            wb_info = _lookup_member(member_map, "xl/workbook.xml")
            if wb_info is None:
                return errors
            wb_root = safe_parse_xml_bytes(
                safe_read_zip_member(zf, wb_info, budget=budget),
                context="xl/workbook.xml",
            )
            rels = _parse_rels(zf, member_map, wb_info.filename, budget)
            rel_by_id = {r.rel_id: r.resolved_target for r in rels if not r.external}

            sheet_entries: list[tuple[str, str]] = []
            for elem in wb_root.iter():
                if _local_name(elem.tag) != "sheet":
                    continue
                s_name = elem.attrib.get("name", "Sheet")
                rid = ""
                for attr_k, attr_v in elem.attrib.items():
                    if attr_k.endswith("}id") or attr_k == "id":
                        rid = attr_v
                        break
                target = rel_by_id.get(rid, "")
                if target:
                    sheet_entries.append((s_name, target))

            for sheet_name, sheet_target in sheet_entries:
                s_info = _lookup_member(member_map, sheet_target)
                if s_info is None:
                    continue
                try:
                    s_root = safe_parse_xml_bytes(
                        safe_read_zip_member(zf, s_info, budget=budget),
                        context=sheet_target,
                    )
                except (OSError, zipfile.BadZipFile, OoxmlSafetyError, ValueError, ET.ParseError):
                    continue
                for cell in s_root.iter():
                    if _local_name(cell.tag) != "c":
                        continue
                    cell_type = cell.attrib.get("t", "")
                    has_formula = False
                    v_stripped = ""
                    for child in cell:
                        local = _local_name(child.tag)
                        if local == "f":
                            has_formula = True
                        elif local == "v":
                            v_stripped = (child.text or "").strip()
                    if cell_type == "e" or (has_formula and v_stripped in EXCEL_ERROR_VALUES):
                        ref = cell.attrib.get("r", "?")
                        errors.add((sheet_name, ref, v_stripped or "#ERROR!"))
    except (OSError, zipfile.BadZipFile, OoxmlSafetyError, ValueError, ET.ParseError):
        return errors
    return errors


def _split_chart_sheet_endpoints(
    raw_sheet: str,
    valid_sheets: frozenset[str],
) -> tuple[list[str], bool]:
    """Delegate to the consolidated chart sheet-endpoint parser in ``artifact_integrity``."""
    from local_operator.harness.artifact_integrity import (
        _split_chart_sheet_endpoints as _impl,
    )

    return _impl(raw_sheet, valid_sheets)


def _validate_chart_formula_ref(formula: str, valid_sheets: frozenset[str]) -> str | None:
    """Delegate to the consolidated chart ``<c:f>`` validator in ``artifact_integrity``."""
    from local_operator.harness.artifact_integrity import (
        _validate_chart_formula_ref as _impl,
    )

    return _impl(formula, valid_sheets)


def _inspect_xlsx_charts_xml(
    path: Path,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], bool, int]:
    """Pure-Python OOXML chart series & data-label inspection (bomb-safe, <20ms).

    Returns ``(broken_series_refs, hidden_label_charts, has_visible_labels, chart_count)``.
    """
    from local_operator.harness.artifact_integrity import (
        _XLSX_CHART_RE,
        OOXML_MAX_ENTRIES,
        OoxmlSafetyError,
        XmlReadBudget,
        _local_name,
        _lookup_member,
        _natural_sort_key,
        safe_parse_xml_bytes,
        safe_read_zip_member,
    )

    broken_refs: list[tuple[str, str]] = []
    hidden_labels: list[tuple[str, str]] = []
    has_visible_labels = False
    chart_count = 0
    budget = XmlReadBudget()
    try:
        with zipfile.ZipFile(path, "r") as zf:
            infos = zf.infolist()
            if len(infos) > OOXML_MAX_ENTRIES:
                return broken_refs, hidden_labels, has_visible_labels, chart_count
            member_map = {info.filename: info for info in infos}
            wb_info = _lookup_member(member_map, "xl/workbook.xml")
            if wb_info is None:
                return broken_refs, hidden_labels, has_visible_labels, chart_count
            wb_root = safe_parse_xml_bytes(
                safe_read_zip_member(zf, wb_info, budget=budget),
                context="xl/workbook.xml",
            )
            valid_sheets = frozenset(
                str(elem.attrib.get("name", "")).casefold()
                for elem in wb_root.iter()
                if _local_name(elem.tag) == "sheet" and elem.attrib.get("name")
            )
            chart_members = sorted(
                (name for name in member_map if _XLSX_CHART_RE.match(name)),
                key=_natural_sort_key,
            )
            chart_count = len(chart_members)
            for chart_name in chart_members:
                try:
                    c_root = safe_parse_xml_bytes(
                        safe_read_zip_member(zf, member_map[chart_name], budget=budget),
                        context=chart_name,
                    )
                except (OSError, zipfile.BadZipFile, OoxmlSafetyError, ValueError, ET.ParseError):
                    continue
                ser_idx = 0
                chart_hidden_recorded = False
                for elem in c_root.iter():
                    local = _local_name(elem.tag)
                    if local == "ser":
                        ser_idx += 1
                        val_elem = next(
                            (c for c in elem if _local_name(c.tag) in ("val", "yVal")),
                            None,
                        )
                        if val_elem is None:
                            broken_refs.append((chart_name, f"ser#{ser_idx}: missing val/yVal"))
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
                                f_elem = next(
                                    (c for c in ref_elem if _local_name(c.tag) == "f"),
                                    None,
                                )
                                f_text = (f_elem.text or "") if f_elem is not None else ""
                                reason = _validate_chart_formula_ref(f_text, valid_sheets)
                                if reason is not None:
                                    broken_refs.append((chart_name, f"ser#{ser_idx} val: {reason}"))
                            elif lit_elem is not None:
                                has_pt = any(_local_name(c.tag) == "pt" for c in lit_elem)
                                if not has_pt:
                                    broken_refs.append(
                                        (chart_name, f"ser#{ser_idx} val: empty literal")
                                    )
                            else:
                                broken_refs.append(
                                    (chart_name, f"ser#{ser_idx}: no value ref or literal")
                                )

                        cat_elem = next(
                            (c for c in elem if _local_name(c.tag) in ("cat", "xVal")),
                            None,
                        )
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
                                f_elem = next(
                                    (c for c in cat_ref if _local_name(c.tag) == "f"),
                                    None,
                                )
                                f_text = (f_elem.text or "") if f_elem is not None else ""
                                reason = _validate_chart_formula_ref(f_text, valid_sheets)
                                if reason is not None:
                                    broken_refs.append((chart_name, f"ser#{ser_idx} cat: {reason}"))

                    elif local == "dLbls":
                        is_deleted = False
                        show_flags: dict[str, bool] = {}
                        for child in elem:
                            c_local = _local_name(child.tag)
                            if c_local == "delete" and _ooxml_bool_val(child, default=True):
                                is_deleted = True
                            elif c_local in (
                                "showVal",
                                "showCatName",
                                "showSerName",
                                "showPercent",
                            ):
                                show_flags[c_local] = _ooxml_bool_val(child, default=True)
                        if any(
                            show_flags.get(k) is True
                            for k in ("showVal", "showPercent", "showCatName")
                        ):
                            has_visible_labels = True
                        all_four_explicitly_hidden = all(
                            show_flags.get(k) is False
                            for k in ("showVal", "showCatName", "showSerName", "showPercent")
                        )
                        if (is_deleted or all_four_explicitly_hidden) and not chart_hidden_recorded:
                            chart_hidden_recorded = True
                            reason = (
                                "deleted (<c:delete val='1'/>)"
                                if is_deleted
                                else "all show* flags set to 0"
                            )
                            hidden_labels.append((chart_name, reason))
    except (OSError, zipfile.BadZipFile, OoxmlSafetyError, ValueError, ET.ParseError):
        return broken_refs, hidden_labels, has_visible_labels, chart_count
    return broken_refs, hidden_labels, has_visible_labels, chart_count


def _preflight_validate_xlsx(
    src: Path,
    *,
    display_path: str,
    tmp_root: Path,
    env: dict[str, str],
    backup_path: Path | None,
    request_text: str,
    run_soffice_recalc: bool,
    timeout_s: float,
) -> tuple[list[dict[str, Any]], list[str], str]:
    """Run $0 isolated LibreOffice recalc and OOXML chart checks on ``.xlsx``/``.xlsm``.

    Runs AFTER ``_convert_office_to_pdf`` so it reuses the already-warmed
    ``tmp_root / 'lo_profile'`` and skips redundant doomed recalc calls on
    corrupt/timed-out workbooks. Pure-Python OOXML chart checks always run even
    when LibreOffice is unavailable.
    """
    from local_operator.harness.artifact_integrity import inspect_xlsx

    findings: list[dict[str, Any]] = []
    hard_failures: list[str] = []
    meta_notes: list[str] = []

    # Pre-check ZIP + xl/workbook.xml before spawning soffice so truncated/fake
    # fixtures fail fast without invoking LibreOffice unnecessarily.
    try:
        if not zipfile.is_zipfile(src):
            return findings, hard_failures, ""
        with zipfile.ZipFile(src, "r") as zf:
            if not any(name.lower() == "xl/workbook.xml" for name in zf.namelist()):
                return findings, hard_failures, ""
    except (OSError, zipfile.BadZipFile):
        return findings, hard_failures, ""

    # Subcheck 1: Isolated LibreOffice recalculation -> differential formula error check.
    soffice = _find_soffice() if run_soffice_recalc else None
    if soffice is not None and float(timeout_s) <= 0.5:
        findings.append(
            {
                "code": "XLSX_RECALC_TIMEOUT",
                "severity": "warning",
                "location": display_path,
                "message": (
                    "Skipped LibreOffice recalculation: " "per-file preflight budget exhausted."
                ),
                "blocking": False,
            }
        )
        meta_notes.append("xlsx recalc timed out")
    elif soffice is not None:
        recalc_timeout = min(15.0, float(timeout_s))
        recalc_in = tmp_root / f"recalc_in{src.suffix.lower()}"
        recalc_out = tmp_root / "recalc_out"
        recalc_out.mkdir(exist_ok=True)
        profile_dir = tmp_root / "lo_profile"
        profile_dir.mkdir(exist_ok=True)
        try:
            shutil.copyfile(src, recalc_in)
        except OSError:
            recalc_in = None
        if recalc_in is not None:
            argv = [
                soffice,
                "--headless",
                "--nologo",
                "--nodefault",
                "--nofirststartwizard",
                "--norestore",
                "--nolockcheck",
                f"-env:UserInstallation={profile_dir.resolve().as_uri()}",
                "--convert-to",
                "xlsx",
                "--outdir",
                str(recalc_out),
                str(recalc_in),
            ]
            short_rt_ctx: tempfile.TemporaryDirectory[str] | None = None
            run_env = env
            if not is_windows() and len(env.get("XDG_RUNTIME_DIR", "")) > 40:
                short_rt_ctx = tempfile.TemporaryDirectory(prefix="lo-rt-")
                rt_path = Path(short_rt_ctx.name)
                try:
                    os.chmod(rt_path, 0o700)
                except OSError:
                    pass
                run_env = {**env, "XDG_RUNTIME_DIR": str(rt_path)}
            try:
                rc, out, err, timed_out = _run_isolated_subprocess(
                    argv, cwd=tmp_root, env=run_env, timeout_s=recalc_timeout
                )
            finally:
                if short_rt_ctx is not None:
                    short_rt_ctx.cleanup()

            if timed_out:
                msg = f"LibreOffice recalculation timed out after {recalc_timeout:.1f}s."
                findings.append(
                    {
                        "code": "XLSX_RECALC_TIMEOUT",
                        "severity": "warning",
                        "location": display_path,
                        "message": msg,
                        "blocking": False,
                    }
                )
                meta_notes.append("xlsx recalc timed out")
            else:
                recalc_candidates = sorted(
                    p for p in recalc_out.glob("*.xlsx") if p.is_file() and p.stat().st_size > 0
                )
                if rc != 0 or not recalc_candidates:
                    detail = (
                        err.decode("utf-8", errors="replace").strip()
                        or out.decode("utf-8", errors="replace").strip()
                        or "no recalculated xlsx produced"
                    )[:200]
                    msg = f"LibreOffice failed recalculating {display_path!r} (exit {rc}): {detail}"
                    findings.append(
                        {
                            "code": "OFFICE_NATIVE_LOAD_FAILED",
                            "severity": "error",
                            "location": display_path,
                            "message": msg[:200],
                            "blocking": True,
                        }
                    )
                    hard_failures.append(f"OFFICE_NATIVE_LOAD_FAILED ({display_path}): {msg[:200]}")
                else:
                    recalc_xlsx = recalc_candidates[0]
                    recalc_insp = inspect_xlsx(recalc_xlsx, collect_preview_rows=False)
                    has_formula_errors = any(
                        f.code == "XLSX_FORMULA_ERRORS" for f in recalc_insp.findings
                    ) or any(s.error_count > 0 for s in recalc_insp.sheets)
                    if has_formula_errors:
                        recalc_errors = _extract_xlsx_formula_error_cells(recalc_xlsx)
                        backup_errors: set[tuple[str, str, str]] = (
                            _extract_xlsx_formula_error_cells(backup_path)
                            if (backup_path is not None and backup_path.is_file())
                            else set()
                        )
                        new_errors = sorted(recalc_errors - backup_errors)
                        if new_errors:
                            samples = [f"{sh}!{ref}={val}" for sh, ref, val in new_errors[:6]]
                            msg = f"{len(new_errors)} post-recalc formula error(s): " + "; ".join(
                                samples
                            )
                            findings.append(
                                {
                                    "code": "XLSX_RECALC_FORMULA_ERRORS",
                                    "severity": "error",
                                    "location": display_path,
                                    "message": msg,
                                    "blocking": True,
                                }
                            )
                            hard_failures.append(
                                f"XLSX_RECALC_FORMULA_ERRORS ({display_path}): {msg[:200]}"
                            )
                            meta_notes.append(f"recalc_errors={len(new_errors)}")
                    else:
                        meta_notes.append("recalc=ok")

    # Subcheck 2: Pure-Python OOXML chart series, XML & data-label check.
    from local_operator.harness.artifact_integrity import inspect_xlsx_chart_integrity

    broken_refs, hidden_labels, has_visible_labels, chart_count = _inspect_xlsx_charts_xml(src)
    backup_broken_set: set[tuple[str, str]] = set()
    backup_hidden_charts: set[str] = set()
    backup_had_visible_labels = False
    if backup_path is not None and backup_path.is_file():
        b_broken, b_hidden, b_visible, _b_charts = _inspect_xlsx_charts_xml(backup_path)
        backup_broken_set = set(b_broken)
        backup_hidden_charts = {cname for cname, _reason in b_hidden}
        backup_had_visible_labels = b_visible

    new_broken_refs = [item for item in broken_refs if item not in backup_broken_set]
    if new_broken_refs:
        samples = [f"{cname} ({reason})" for cname, reason in new_broken_refs[:4]]
        msg = f"{len(new_broken_refs)} broken chart series reference(s): " + "; ".join(samples)
        findings.append(
            {
                "code": "XLSX_CHART_BROKEN_SERIES_REF",
                "severity": "error",
                "location": display_path,
                "message": msg,
                "blocking": True,
            }
        )
        hard_failures.append(f"XLSX_CHART_BROKEN_SERIES_REF ({display_path}): {msg[:200]}")
        meta_notes.append(f"broken_chart_refs={len(new_broken_refs)}")

    for chart_finding in inspect_xlsx_chart_integrity(src, backup_path=backup_path):
        if chart_finding.code != "XLSX_CHART_BROKEN_XML":
            continue
        findings.append(
            {
                "code": chart_finding.code,
                "severity": chart_finding.severity,
                "location": display_path,
                "message": chart_finding.message,
                "blocking": chart_finding.blocking,
            }
        )
        hard_failures.append(
            f"{chart_finding.code} ({display_path}): {chart_finding.message[:200]}"
        )
        meta_notes.append(f"broken_chart_xml={chart_finding.affected_count}")

    effective_hidden_labels = [
        item for item in hidden_labels if item[0] not in backup_hidden_charts
    ]
    if (
        not effective_hidden_labels
        and backup_had_visible_labels
        and not has_visible_labels
        and chart_count > 0
    ):
        effective_hidden_labels.append(("charts", "previously visible data labels removed"))

    if effective_hidden_labels:
        labels_requested = bool(_EXPLICIT_CHART_LABELS_REQUEST_RE.search(request_text or ""))
        labels_blocking = labels_requested or backup_had_visible_labels
        samples = [f"{cname} ({reason})" for cname, reason in effective_hidden_labels[:4]]
        msg = "Chart data labels hidden/deleted: " + "; ".join(samples)
        findings.append(
            {
                "code": "XLSX_CHART_LABELS_HIDDEN",
                "severity": "error" if labels_blocking else "warning",
                "location": display_path,
                "message": msg,
                "blocking": labels_blocking,
            }
        )
        meta_notes.append(
            "chart_labels=hidden(blocking)" if labels_blocking else "chart_labels=hidden"
        )
        if labels_blocking:
            hard_failures.append(f"XLSX_CHART_LABELS_HIDDEN ({display_path}): {msg[:200]}")

    return findings, hard_failures, "; ".join(meta_notes)


def _preflight_render_one(
    src: Path,
    *,
    display_path: str,
    slug: str,
    renders_root: Path,
    backup_path: Path | None,
    integrity_findings: list[dict[str, Any]],
    per_file_budget_s: float,
    max_pages: int,
    render_dpi: int,
    request_text: str = "",
) -> tuple[HostPreflightArtifact, list[str], list[tuple[ImageContent, str]]]:
    """Synchronously pre-render & run $0 native validation for one deliverable."""
    st = src.stat()
    src_real = os.path.realpath(str(src))
    suffix = src.suffix.lower()
    kind = _classify_preflight_kind(suffix)
    art_dir = renders_root / slug
    hard_failures: list[str] = []
    preview_warnings_out: list[str] = []
    cad_analytic_digest = ""
    changed_slide_notes_local: list[str] = []
    inline_candidates: list[tuple[ImageContent, str]] = []
    findings_out = list(integrity_findings)
    meta_parts: list[str] = []

    for fdict in integrity_findings:
        if fdict.get("blocking"):
            code = fdict.get("code", "INTEGRITY_ERROR")
            msg = fdict.get("message", "")
            hard_failures.append(f"{code} ({display_path}): {msg[:200]}")

    deadline = time.monotonic() + max(1.0, float(per_file_budget_s))
    with tempfile.TemporaryDirectory(prefix="lop-preflight-") as tmp_str:
        tmp_root = Path(tmp_str)
        env = _isolated_render_env(tmp_root)

        # Run $0 native CLI validation for applicable extensions (CAD is probed+rendered
        # once below inside a single isolated subprocess to avoid double-loading meshes).
        cli_findings, cli_hard, cli_meta = _run_native_cli_validation(
            src,
            tmp_root=tmp_root,
            env=env,
            timeout_s=min(10.0, max(1.0, deadline - time.monotonic())),
            skip_cad_cli=(kind == "cad3d"),
        )
        findings_out.extend(cli_findings)
        hard_failures.extend(cli_hard)
        if cli_meta:
            meta_parts.append(cli_meta)

        page_png_paths: list[str] = []
        sheet_paths: list[str] = []
        render_status: Literal["ok", "skipped", "unavailable", "timeout", "error"] = "skipped"
        renderer: str | None = None
        total_pages: int | None = None
        render_error: str | None = None

        if kind == "office":
            office_load_failed = False
            office_unavailable = False
            if st.st_size <= MAX_PREVIEW_FILE_BYTES:
                copied = tmp_root / f"deliverable{suffix}"
                shutil.copyfile(src, copied)
                pdf_path, err_msg, unavailable, conv_timed_out = _convert_office_to_pdf(
                    copied,
                    tmp_root=tmp_root,
                    env=env,
                    timeout_s=min(
                        PREFLIGHT_OFFICE_CONVERT_TIMEOUT_S,
                        max(1.0, deadline - time.monotonic()),
                    ),
                    display_name=display_path,
                )
                if unavailable:
                    office_unavailable = True
                    render_status = "unavailable"
                    render_error = err_msg
                elif conv_timed_out:
                    # Slow conversion is never proof of a corrupt file; keep
                    # strictly non-blocking so timeouts never poison hard_failures.
                    render_status = "timeout"
                    renderer = "soffice"
                    render_error = err_msg
                    meta_parts.append("soffice conversion timed out")
                elif err_msg is not None or pdf_path is None:
                    office_load_failed = True
                    render_status = "error"
                    renderer = "soffice"
                    render_error = err_msg or f"LibreOffice failed on {display_path}"
                    findings_out.append(
                        {
                            "code": "OFFICE_NATIVE_LOAD_FAILED",
                            "severity": "error",
                            "location": display_path,
                            "message": render_error[:200],
                            "blocking": True,
                        }
                    )
                    hard_failures.append(
                        f"OFFICE_NATIVE_LOAD_FAILED ({display_path}): {render_error[:200]}"
                    )
                else:
                    changed_pages: tuple[int, ...] = ()
                    if (
                        backup_path is not None
                        and backup_path.is_file()
                        and suffix in (".pptx", ".pptm", ".odp")
                    ):
                        changed_pages = _find_changed_page_indices(src, backup_path, max_pages=40)
                    effective_max_pages = (
                        min(40, max(max_pages, max(changed_pages))) if changed_pages else max_pages
                    )
                    saved_pages, total_pages, r_name, r_err, raster_timed_out = (
                        _rasterize_pdf_to_dir(
                            pdf_path,
                            art_dir,
                            tmp_root=tmp_root,
                            env=env,
                            dpi=render_dpi,
                            max_pages=effective_max_pages,
                            timeout_s=min(
                                PREFLIGHT_PDF_RASTER_TIMEOUT_S,
                                max(1.0, deadline - time.monotonic()),
                            ),
                        )
                    )
                    if r_name is None and r_err is None:
                        render_status = "unavailable"
                        render_error = "neither pdftoppm nor gs installed"
                    elif raster_timed_out:
                        # soffice already produced a valid PDF: the Office file IS
                        # natively loadable, so never emit OFFICE_NATIVE_LOAD_FAILED.
                        render_status = "timeout"
                        renderer = f"soffice+{r_name or 'pdf'}"
                        render_error = r_err
                        meta_parts.append(f"soffice PDF OK (pages={total_pages}); raster timed out")
                    elif r_err is not None or not saved_pages:
                        render_status = "error"
                        renderer = f"soffice+{r_name or 'pdf'}"
                        render_error = r_err or "0 pages produced"
                        meta_parts.append(f"soffice PDF OK (pages={total_pages}); raster error")
                    else:
                        render_status = "ok"
                        renderer = f"soffice+{r_name}"
                        page_png_paths = [str(p) for p in saved_pages]
                        meta_parts.append(f"pages={total_pages or len(saved_pages)}")
                        sheet_paths, inline_candidates = _build_preflight_page_sheets(
                            saved_pages,
                            art_dir=art_dir,
                            display_path=display_path,
                            changed_pages=changed_pages,
                            total_pages=total_pages,
                            changed_note_out=changed_slide_notes_local,
                        )
                        if suffix in (".pptx", ".pptm", ".odp"):
                            features_3d = detect_presentation_3d_or_morph_xml(src)
                            if features_3d:
                                meta_parts.append(
                                    "2D-flattened preview (" + ", ".join(features_3d) + ")"
                                )
                                preview_warnings_out.append(
                                    f"{display_path}: contains {' + '.join(features_3d)}; "
                                    "headless preview is 2D-flattened for layout checking only — "
                                    "do NOT replace native 3D or transition XML with flattened "
                                    "raster images to match the preview."
                                )
                                inline_candidates = [
                                    (img, f"{lbl} [2D-flattened preview]")
                                    for img, lbl in inline_candidates
                                ]

            if suffix in (".xlsx", ".xlsm") and st.st_size <= MAX_PREVIEW_FILE_BYTES:
                run_recalc = (
                    render_status != "timeout" and not office_load_failed and not office_unavailable
                )
                xlsx_findings, xlsx_hard, xlsx_meta = _preflight_validate_xlsx(
                    src,
                    display_path=display_path,
                    tmp_root=tmp_root,
                    env=env,
                    backup_path=backup_path,
                    request_text=request_text,
                    run_soffice_recalc=run_recalc,
                    timeout_s=min(15.0, max(0.0, deadline - time.monotonic())),
                )
                findings_out.extend(xlsx_findings)
                hard_failures.extend(xlsx_hard)
                if xlsx_meta:
                    meta_parts.append(xlsx_meta)

        elif kind == "pdf":
            if st.st_size <= MAX_PREVIEW_FILE_BYTES:
                changed_pages_pdf: tuple[int, ...] = ()
                if backup_path is not None and backup_path.is_file():
                    changed_pages_pdf = _find_changed_page_indices(src, backup_path, max_pages=40)
                effective_pdf_max_pages = (
                    min(40, max(max_pages, max(changed_pages_pdf)))
                    if changed_pages_pdf
                    else max_pages
                )
                saved_pages, total_pages, r_name, r_err, raster_timed_out = _rasterize_pdf_to_dir(
                    src,
                    art_dir,
                    tmp_root=tmp_root,
                    env=env,
                    dpi=render_dpi,
                    max_pages=effective_pdf_max_pages,
                    timeout_s=min(
                        PREFLIGHT_PDF_RASTER_TIMEOUT_S,
                        max(1.0, deadline - time.monotonic()),
                    ),
                )
                if r_name is None and r_err is None:
                    render_status = "unavailable"
                    render_error = "neither pdftoppm nor gs installed"
                elif raster_timed_out:
                    render_status = "timeout"
                    renderer = r_name or "pdf"
                    render_error = r_err
                    meta_parts.append("PDF raster timed out")
                elif r_err is not None or not saved_pages:
                    render_status = "error"
                    renderer = r_name or "pdf"
                    render_error = r_err or "0 pages produced"
                else:
                    render_status = "ok"
                    renderer = r_name
                    page_png_paths = [str(p) for p in saved_pages]
                    meta_parts.append(f"pages={total_pages or len(saved_pages)}")
                    sheet_paths, inline_candidates = _build_preflight_page_sheets(
                        saved_pages,
                        art_dir=art_dir,
                        display_path=display_path,
                        changed_pages=changed_pages_pdf,
                        total_pages=total_pages,
                        changed_note_out=changed_slide_notes_local,
                    )

        elif kind in ("raster", "svg"):
            if st.st_size <= MAX_PREVIEW_FILE_BYTES:
                art_dir.mkdir(parents=True, exist_ok=True)
                after_bytes: bytes | None = None
                if kind == "raster":
                    try:
                        after_bytes = src.read_bytes()
                        b_img, w, h = bound_preview_image(
                            after_bytes, max_edge=IMAGE_SCREEN_MAX_EDGE
                        )
                        saved_page = _save_image_content(b_img, art_dir / "page-001")
                        page_png_paths = [str(saved_page)]
                        total_pages = 1
                        render_status = "ok"
                        renderer = "pillow"
                        meta_parts.append(f"{w}x{h}")
                        primary_img = b_img
                    except Exception as exc:  # noqa: BLE001
                        render_status = "error"
                        renderer = "pillow"
                        render_error = str(exc)
                        primary_img = None
                else:
                    copied_svg = tmp_root / "deliverable.svg"
                    shutil.copyfile(src, copied_svg)
                    svg_res = _render_svg(
                        copied_svg,
                        tmp_root=tmp_root,
                        env=env,
                        deadline=deadline,
                        max_edge=IMAGE_SCREEN_MAX_EDGE,
                        display_name=display_path,
                    )
                    if svg_res.ok:
                        primary_img = svg_res.images[0]
                        after_bytes = base64.b64decode(primary_img.data)
                        saved_page = _save_image_content(primary_img, art_dir / "page-001")
                        page_png_paths = [str(saved_page)]
                        total_pages = 1
                        render_status = "ok"
                        renderer = svg_res.renderer or "svg"
                    elif svg_res.preview_unavailable:
                        render_status = "unavailable"
                        render_error = svg_res.error
                        primary_img = None
                    else:
                        render_status = "error"
                        renderer = svg_res.renderer or "svg"
                        render_error = svg_res.error
                        primary_img = None

                if render_status == "ok" and primary_img is not None:
                    # Compose BEFORE | AFTER sheet when a pre-mutation backup exists.
                    before_after_added = False
                    if (
                        backup_path is not None
                        and backup_path.is_file()
                        and after_bytes is not None
                        and kind == "raster"
                    ):
                        try:
                            before_bytes = backup_path.read_bytes()
                            ba_grids, _notes = _compose_labeled_contact_sheets(
                                [("BEFORE", before_bytes), ("AFTER", after_bytes)],
                                max_edge=IMAGE_SCREEN_MAX_EDGE,
                                compact_cols=True,
                            )
                            if ba_grids:
                                ba_saved = _save_image_content(
                                    ba_grids[0], art_dir / "before_after"
                                )
                                sheet_paths.append(str(ba_saved))
                                inline_candidates.append(
                                    (ba_grids[0], f"{display_path} (BEFORE | AFTER)")
                                )
                                before_after_added = True
                        except Exception:  # noqa: BLE001
                            pass
                    if not before_after_added:
                        sheet_paths.append(page_png_paths[0])
                        inline_candidates.append((primary_img, display_path))

        elif kind == "video":
            if st.st_size <= MAX_VIDEO_PREVIEW_FILE_BYTES:
                try:
                    vid_res = _render_video_preview(
                        src,
                        tmp_root=tmp_root,
                        env=env,
                        pages=None,
                        crop=None,
                        deadline=deadline,
                        max_edge=IMAGE_SCREEN_MAX_EDGE,
                        contact_sheet_max_edge=IMAGE_SCREEN_MAX_EDGE,
                        display_name=display_path,
                    )
                    if vid_res.ok:
                        art_dir.mkdir(parents=True, exist_ok=True)
                        for idx, v_img in enumerate(vid_res.images, start=1):
                            saved_sheet = _save_image_content(v_img, art_dir / f"sheet-{idx:02d}")
                            sheet_paths.append(str(saved_sheet))
                            page_png_paths.append(str(saved_sheet))
                            inline_candidates.append((v_img, f"{display_path} (video frames)"))
                        render_status = "ok"
                        renderer = vid_res.renderer or "ffmpeg+ffprobe"
                        total_pages = len(vid_res.images)
                        if vid_res.summary and not meta_parts:
                            meta_parts.append(vid_res.summary[:160])
                    else:
                        render_status = "error"
                        renderer = "ffmpeg+ffprobe"
                        render_error = vid_res.error
                except PreviewUnavailableError as exc:
                    render_status = "unavailable"
                    renderer = "ffmpeg+ffprobe"
                    render_error = str(exc)
                except PreviewRenderError as exc:
                    render_status = "error"
                    renderer = "ffmpeg+ffprobe"
                    render_error = str(exc)

        elif kind == "cad3d":
            render_status = "unavailable"
            if suffix in (".stl", ".obj", ".ply"):
                cad_f, cad_hard, cad_meta, labeled_views = _probe_and_render_cad_subprocess(
                    src,
                    tmp_root=tmp_root,
                    env=env,
                    timeout_s=min(10.0, max(1.0, deadline - time.monotonic())),
                    render_views=True,
                )
                findings_out.extend(cad_f)
                hard_failures.extend(cad_hard)
                if cad_meta:
                    meta_parts.append(cad_meta)
                if labeled_views:
                    try:
                        cad_grids, _notes = _compose_labeled_contact_sheets(
                            labeled_views,
                            max_edge=IMAGE_SCREEN_MAX_EDGE,
                            compact_cols=True,
                        )
                        if cad_grids:
                            art_dir.mkdir(parents=True, exist_ok=True)
                            saved_sheet = _save_image_content(cad_grids[0], art_dir / "sheet-01")
                            sheet_paths.append(str(saved_sheet))
                            page_png_paths.append(str(saved_sheet))
                            inline_candidates.append((cad_grids[0], f"{display_path} (4-view CAD)"))
                            render_status = "ok"
                            renderer = "trimesh+matplotlib"
                            total_pages = 1
                    except Exception:  # noqa: BLE001
                        render_status = "unavailable"
            elif suffix in (".step", ".stp"):
                step_f, step_hard, step_meta, step_digest, step_views = (
                    _probe_and_render_step_subprocess(
                        src,
                        tmp_root=tmp_root,
                        env=env,
                        timeout_s=min(12.0, max(1.5, deadline - time.monotonic())),
                        render_views=True,
                    )
                )
                findings_out.extend(step_f)
                hard_failures.extend(step_hard)
                if step_digest:
                    cad_analytic_digest = step_digest
                if step_meta:
                    meta_parts.append(step_meta)
                if step_views:
                    try:
                        step_grids, _notes = _compose_labeled_contact_sheets(
                            step_views,
                            max_edge=IMAGE_SCREEN_MAX_EDGE,
                            compact_cols=True,
                        )
                        if step_grids:
                            art_dir.mkdir(parents=True, exist_ok=True)
                            saved_sheet = _save_image_content(step_grids[0], art_dir / "sheet-01")
                            sheet_paths.append(str(saved_sheet))
                            page_png_paths.append(str(saved_sheet))
                            inline_candidates.append(
                                (step_grids[0], f"{display_path} (4-view STEP CAD)")
                            )
                            render_status = "ok"
                            renderer = "step+matplotlib"
                            total_pages = 1
                    except Exception:  # noqa: BLE001
                        render_status = "unavailable"

    artifact = HostPreflightArtifact(
        source_path=src_real,
        display_path=display_path,
        src_mtime_ns=st.st_mtime_ns,
        src_size_bytes=st.st_size,
        kind=kind,
        render_status=render_status,
        renderer=renderer,
        total_pages=total_pages,
        rendered_dpi=render_dpi,
        page_png_paths=tuple(page_png_paths),
        contact_sheet_paths=tuple(sheet_paths),
        render_error=render_error,
        metadata_summary="; ".join(p for p in meta_parts if p)[:280],
        validation_findings=tuple(findings_out),
        preview_warnings=tuple(preview_warnings_out),
        cad_analytic_digest=cad_analytic_digest,
        changed_slide_note=changed_slide_notes_local[0] if changed_slide_notes_local else "",
    )
    return artifact, hard_failures, inline_candidates


#: Regex matching explicit user requests to save/write a new filename or copy
#: (leaving the original input file intact). Matches ONLY explicit output-naming
#: clauses (never bare "new <noun>" like "with the new photo" or suffixes inside
#: existing baseline filenames like "deck_v1.pptx").
_EXPLICIT_NEW_FILENAME_RE = re.compile(
    r"\b(?:"
    r"save\s+(?:it\s+|the\s+[\w\s-]{0,20})?as\b"
    r"|save\s+(?:a\s+|an\s+)?(?:[\w-]+\s+){0,2}copy\b"
    r"|make\s+(?:a\s+|an\s+)?(?:[\w-]+\s+){0,2}copy\b"
    r"|create\s+(?:a\s+|an\s+)?(?:new|separate|fresh|standalone|cleaned|filtered|"
    r"updated|modified|edited|derived|backup)\s+"
    r"(?:[\w-]+\s+){0,3}"
    r"(?:file|copy|version|csv|tsv|workbook|spreadsheet|deck|presentation|"
    r"slide\s+deck|document|doc|report|pdf|image|photo|video|audio|table|sheet|"
    r"script|test|unit\s+test|module)\b"
    r"|create\s+(?:a\s+|an\s+)?(?:unit\s+)?test(?:\s+file)?\s+for\b"
    r"|rename(?:\s+[\w\s.-]{0,24})?\s+to\b"
    r"|copy\s+(?:it\s+|the\s+[\w\s-]{0,20})?(?:to|as)\b"
    r"|export\s+(?:it\s+|the\s+[\w\s-]{0,20})?(?:to|as)\b"
    r"|output\s+(?:it\s+)?(?:to|as)\b"
    r"|write\s+(?:the\s+|a\s+|an\s+)?(?:output|result|modified|edited|updated|"
    r"new|separate|cleaned|filtered)\s+(?:[\w-]+\s+){0,2}"
    r"(?:to|as|file|copy|version|csv|workbook|document|report|image|photo)\b"
    r"|write\s+(?:the\s+|a\s+|an\s+)?(?:output|result)\s+to\b"
    r"|modified\s+copy\b"
    r"|do\s+not\s+(?:modify|edit|overwrite|touch|change|alter)\b"
    r"|don't\s+(?:modify|edit|overwrite|touch|change|alter)\b"
    r"|leave\s+(?:the\s+)?(?:original|existing|source)\s+(?:[\w-]+\s+)?"
    r"(?:untouched|intact|unchanged)\b"
    r")",
    re.IGNORECASE,
)
#: Source-code file extensions excluded from ``UNMODIFIED_NAMED_TARGET_WITH_NEW_SIBLING``
#: because software tasks routinely read a source file and create new sibling
#: test/helper modules in the same directory.
_SOURCE_CODE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".pyi",
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        ".ts",
        ".tsx",
        ".rs",
        ".go",
        ".java",
        ".kt",
        ".c",
        ".cc",
        ".cpp",
        ".cxx",
        ".h",
        ".hh",
        ".hpp",
        ".cs",
        ".rb",
        ".php",
        ".swift",
        ".scala",
        ".sh",
        ".bash",
        ".zsh",
        ".ps1",
        ".lua",
        ".r",
        ".pl",
        ".sql",
    }
)
_TEST_SIBLING_STEM_RE = re.compile(
    r"^(?:test_|spec_)|(?:_test|_spec|\.test|\.spec)$",
    re.IGNORECASE,
)
#: In-place mutation verbs indicating the prompt expects an existing deliverable
#: to be updated rather than read purely as an input/reference.
_IN_PLACE_MUTATION_VERB_RE = re.compile(
    r"\b(?:"
    r"update|edit|modify|revise|fix|patch|fill|complete|refresh|populate|"
    r"change|replace|correct|adjust|rewrite|polish|clean\s+up|recalculate|"
    r"recompute|format|reformat|style|restyle|sort|redact|annotate|highlight|"
    r"crop|resize|rotate|blur|sharpen|watermark|trim|normalize|translate|"
    r"add|insert|append|remove|delete|drop|strip|set|merge|reorder"
    r")(?:s|ed|ing|d)?\b",
    re.IGNORECASE,
)
#: Generic English prose words that must never exempt an unrequested sibling
#: via bare stem substring matching (e.g. "add the executive summary" must NOT
#: exempt an unrequested ``summary.pptx``).
_GENERIC_PROSE_OUTPUT_STEMS: frozenset[str] = frozenset(
    {
        "summary",
        "report",
        "output",
        "final",
        "updated",
        "edited",
        "modified",
        "fixed",
        "clean",
        "cleaned",
        "new",
        "draft",
        "notes",
        "deck",
        "slides",
        "budget",
        "data",
        "file",
        "copy",
        "backup",
        "result",
        "results",
        "table",
        "chart",
        "photo",
        "image",
        "video",
        "document",
        "sheet",
        "workbook",
        "presentation",
        "executive",
        "overview",
        "analysis",
        "review",
        "total",
        "totals",
        "version",
        "export",
    }
)
_PROMPT_QUOTED_BARE_FILENAME_RE = re.compile(
    r"""["'`]([^"'`/\r\n\\]{1,120}\.[A-Za-z0-9]{1,8})["'`]"""
)
_PROMPT_BARE_FILENAME_RE = re.compile(
    r"(?<![A-Za-z0-9_./\\-])([A-Za-z0-9][A-Za-z0-9_.-]{0,120}\.[A-Za-z0-9]{1,8})(?![A-Za-z0-9_])"
)
_STEM_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_PRIMARY_USER_SUBDIRS: frozenset[str] = frozenset(
    {"desktop", "documents", "pictures", "videos", "downloads"}
)


@dataclass(frozen=True)
class UnmodifiedNamedTargetMismatch:
    """One prompt-named existing file left unchanged while a new sibling was written."""

    original_path: Path
    sibling_path: Path
    orig_display: str
    sibling_display: str
    failure_line: str


def _format_preflight_display_path(target: Path, *, cwd: Path | None) -> str:
    if cwd is not None:
        try:
            return (
                Path(os.path.realpath(str(target)))
                .relative_to(Path(os.path.realpath(str(cwd))))
                .as_posix()
            )
        except (OSError, ValueError):
            pass
    return target.name


def _is_under_staging_subdir(target: Path, *, cwd: Path | None) -> bool:
    """Return True only when ``target`` lies under a staging/hidden subdir inside ``cwd``."""
    from local_operator.harness.artifact_ledger import INTERMEDIATE_STAGING_DIR_NAMES

    if cwd is None:
        return False
    try:
        real_target = Path(os.path.realpath(str(target)))
        real_cwd = Path(os.path.realpath(str(cwd)))
        rel_parts = real_target.relative_to(real_cwd).parts[:-1]
    except (OSError, ValueError):
        # Never inspect absolute ancestor directories outside cwd (e.g. ~/work/,
        # .worktrees/, or /tmp/ test workspaces).
        return False
    return any(
        (part.lower() in INTERMEDIATE_STAGING_DIR_NAMES)
        or (part.startswith(".") and part not in {".", ".."})
        for part in rel_parts
    )


def _is_read_only_target_framing(orig_path: Path, request_text: str) -> bool:
    """Return True when ``request_text`` frames ``orig_path`` as a read-only input/reference."""
    name_pat = rf"(?:[\w/.-]*[/\\])?{re.escape(orig_path.name)}"
    if (
        re.search(
            rf"\b(?:use|using)\s+(?:the\s+)?(?:file\s+)?{name_pat}\s+as\s+"
            rf"(?:a\s+|an\s+)?(?:reference|template|base|basis|starting\s+point|"
            rf"guide|input|example|model|sample)\b",
            request_text,
            re.IGNORECASE,
        )
        is not None
    ):
        return True
    if (
        re.search(
            rf"\b(?:based\s+on|derived\s+from|modeled\s+(?:on|after)|referencing|"
            rf"as\s+(?:a\s+|an\s+)?(?:reference|template)\s+from)\s+"
            rf"(?:the\s+)?(?:file\s+)?{name_pat}\b",
            request_text,
            re.IGNORECASE,
        )
        is not None
    ):
        return True
    has_explicit_edit_on_target = (
        re.search(
            rf"\b(?:update|edit|modify|revise|fix|patch|overwrite|rewrite)\s+"
            rf"(?:the\s+)?(?:file\s+)?{name_pat}\b",
            request_text,
            re.IGNORECASE,
        )
        is not None
    )
    if not has_explicit_edit_on_target and (
        re.search(
            rf"\b(?:read|load|parse|inspect|open|analyze|analyse|examine|from)\s+"
            rf"(?:the\s+)?(?:file\s+)?{name_pat}\b[^.!?\n]*?"
            rf"\b(?:and\s+)?(?:create|generate|write|build|produce|make|output|"
            rf"export|draft|extract)\b",
            request_text,
            re.IGNORECASE,
        )
        is not None
    ):
        return True
    return False


def _is_sibling_explicitly_named_in_request(
    sib_path: Path,
    orig_path: Path,
    req_lower: str,
) -> bool:
    """Return True only when the sibling filename or a distinct output stem is named."""
    sib_name_low = sib_path.name.lower()
    if (
        re.search(
            rf"(?<![a-z0-9_.\-/\\]){re.escape(sib_name_low)}(?![a-z0-9_])",
            req_lower,
        )
        is not None
    ):
        return True
    sib_stem_low = sib_path.stem.lower()
    if not sib_stem_low:
        return False
    if (
        re.search(
            rf"""\b(?:named|called|as|to)\s+["'`]{re.escape(sib_stem_low)}["'`]""",
            req_lower,
        )
        is not None
    ):
        return True
    # Only allow unquoted bare-stem exemption for non-generic multi-part
    # identifiers (e.g. ``group_photo_2022_modified``), never single English
    # prose words like ``summary`` or ``report``.
    if (
        len(sib_stem_low) >= 5
        and ("_" in sib_stem_low or "-" in sib_stem_low)
        and sib_stem_low not in _GENERIC_PROSE_OUTPUT_STEMS
    ):
        req_without_orig = req_lower.replace(orig_path.name.lower(), " ")
        if (
            re.search(
                rf"(?<![a-z0-9_-]){re.escape(sib_stem_low)}(?![a-z0-9_-])",
                req_without_orig,
            )
            is not None
        ):
            return True
    return False


def find_unmodified_named_targets_with_new_siblings(
    *,
    request_text: str,
    candidate_paths: Sequence[str | Path] = (),
    cwd: Path | None = None,
    baseline_stats: Mapping[str, Any] | None = None,
) -> list[UnmodifiedNamedTargetMismatch]:
    """Detect prompt-named existing deliverables left unchanged while a new sibling appeared.

    Strict zero-FP conjunction:
    1. Exempts prompts with explicit output-naming/copy/leave-untouched clauses
       or lacking an in-place mutation verb.
    2. Excludes source-code files and ``test_*``/``*_test`` siblings, and skips
       targets framed as read-only inputs or templates/references.
    3. Requires the prompt-named target to exist in ``baseline_stats`` with an
       unchanged ``(mtime_ns, size)`` stat on disk right now.
    4. Requires the sibling to be brand-new (absent from ``baseline_stats``),
       non-ephemeral, non-staging, exact same extension, and in the same parent
       directory (or a primary workspace root sharing a stem token).
    5. Exempts any sibling whose full filename or distinct multi-part output
       identifier stem is explicitly named in the prompt.
    """
    if not request_text or not baseline_stats:
        return []
    if _EXPLICIT_NEW_FILENAME_RE.search(request_text) is not None:
        return []
    if _IN_PLACE_MUTATION_VERB_RE.search(request_text) is None:
        return []

    from local_operator.harness.artifact_ledger import (
        _PROMPT_URL_STRIP_RE,
        _is_ephemeral_or_lock_filename,
        extract_prompt_mentioned_paths,
    )

    cwd_path = Path(cwd).expanduser() if cwd is not None and str(cwd).strip() else None
    real_cwd: Path | None = None
    if cwd_path is not None:
        try:
            real_cwd = Path(os.path.realpath(str(cwd_path)))
        except OSError:
            real_cwd = cwd_path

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

    baseline_stat_by_real: dict[str, tuple[int, int]] = {}
    baseline_path_by_real: dict[str, Path] = {}
    for raw_k, raw_v in baseline_stats.items():
        if (
            not isinstance(raw_v, tuple)
            or len(raw_v) != 2
            or not isinstance(raw_v[0], int)
            or not isinstance(raw_v[1], int)
        ):
            continue
        res = _resolve_real(raw_k)
        if res is None:
            continue
        baseline_path_by_real[res[1]] = res[0]
        baseline_stat_by_real[res[1]] = (raw_v[0], raw_v[1])

    if not baseline_stat_by_real:
        return []

    # 1. Collect prompt-named existing targets from explicit paths and unique
    # bare filenames present in baseline_stats.
    named_orig_reals: list[str] = []
    seen_orig: set[str] = set()

    def _add_orig(real_key: str) -> None:
        if real_key in baseline_stat_by_real and real_key not in seen_orig:
            seen_orig.add(real_key)
            named_orig_reals.append(real_key)

    for mentioned in extract_prompt_mentioned_paths(request_text, cwd=cwd_path):
        res = _resolve_real(mentioned)
        if res is not None:
            _add_orig(res[1])

    scrubbed_req = _PROMPT_URL_STRIP_RE.sub(" ", request_text)
    bare_names: list[str] = []
    for rx in (_PROMPT_QUOTED_BARE_FILENAME_RE, _PROMPT_BARE_FILENAME_RE):
        for match in rx.finditer(scrubbed_req):
            cand_name = match.group(1).strip()
            if cand_name:
                bare_names.append(cand_name.lower())

    def _is_preferred_search_loc(p: Path) -> bool:
        if real_cwd is None:
            return True
        try:
            rel = p.relative_to(real_cwd)
        except ValueError:
            return False
        if len(rel.parts) == 1:
            return True
        return rel.parts[0].lower() in _PRIMARY_USER_SUBDIRS

    if bare_names:
        by_name_lower: dict[str, list[str]] = {}
        for real_key, bpath in baseline_path_by_real.items():
            by_name_lower.setdefault(bpath.name.lower(), []).append(real_key)
        for fname_low in dict.fromkeys(bare_names):
            matches = by_name_lower.get(fname_low)
            if not matches:
                continue
            preferred = [
                rk for rk in matches if _is_preferred_search_loc(baseline_path_by_real[rk])
            ]
            chosen = preferred if preferred else matches
            if len(chosen) == 1:
                _add_orig(chosen[0])

    # Also catch unquoted spaced baseline filenames explicitly mentioned in prompt.
    req_lower = request_text.lower()
    for real_key, bpath in baseline_path_by_real.items():
        if real_key in seen_orig or " " not in bpath.name:
            continue
        if bpath.name.lower() in req_lower and _is_preferred_search_loc(bpath):
            _add_orig(real_key)

    if not named_orig_reals:
        return []

    # 2. Keep only prompt-named deliverable files that still exist, are not
    # source code or framed as read-only inputs/references, and are stat-unchanged.
    unchanged_origs: list[tuple[Path, str]] = []
    for orig_real in named_orig_reals:
        orig_path = baseline_path_by_real[orig_real]
        if (
            not orig_path.suffix
            or orig_path.suffix.lower() in _SOURCE_CODE_EXTENSIONS
            or _is_ephemeral_or_lock_filename(orig_path.name)
        ):
            continue
        if _is_under_staging_subdir(orig_path, cwd=real_cwd):
            continue
        if _is_read_only_target_framing(orig_path, request_text):
            continue
        try:
            if not orig_path.is_file():
                continue
            st = orig_path.stat()
        except OSError:
            continue
        if (st.st_mtime_ns, st.st_size) != baseline_stat_by_real[orig_real]:
            continue
        unchanged_origs.append((orig_path, orig_real))

    if not unchanged_origs:
        return []

    # 3. Gather candidate brand-new siblings from candidate_paths + same dirs.
    sibling_pool: dict[str, Path] = {}

    def _register_sibling(p: Path) -> None:
        try:
            real = os.path.realpath(str(p))
        except OSError:
            return
        if real in baseline_stat_by_real or real in sibling_pool:
            return
        rp = Path(real)
        if not rp.suffix or _is_ephemeral_or_lock_filename(rp.name):
            return
        if _is_under_staging_subdir(rp, cwd=real_cwd):
            return
        try:
            if not rp.is_file():
                return
        except OSError:
            return
        sibling_pool[real] = rp

    for raw_cand in candidate_paths:
        res = _resolve_real(raw_cand)
        if res is not None:
            _register_sibling(res[0])

    scanned_dirs: set[str] = set()
    for orig_path, _orig_real in unchanged_origs:
        parent_real = os.path.realpath(str(orig_path.parent))
        if parent_real in scanned_dirs:
            continue
        scanned_dirs.add(parent_real)
        try:
            with os.scandir(parent_real) as it:
                for idx, entry in enumerate(it):
                    if idx >= 256:
                        break
                    try:
                        if entry.is_file(follow_symlinks=False):
                            _register_sibling(Path(entry.path))
                    except OSError:
                        continue
        except OSError:
            continue

    if not sibling_pool:
        return []

    def _stem_tokens(p: Path) -> set[str]:
        return {tok for tok in _STEM_TOKEN_SPLIT_RE.split(p.stem.lower()) if len(tok) >= 3}

    def _is_primary_root_dir(parent: Path) -> bool:
        if real_cwd is None:
            return False
        try:
            rel = parent.relative_to(real_cwd)
        except ValueError:
            return False
        if not rel.parts:
            return True
        return len(rel.parts) == 1 and rel.parts[0].lower() in {"desktop", "documents"}

    mismatches: list[UnmodifiedNamedTargetMismatch] = []
    seen_pairs: set[tuple[str, str]] = set()
    for orig_path, orig_real in unchanged_origs:
        orig_ext = orig_path.suffix.lower()
        orig_parent_real = os.path.realpath(str(orig_path.parent))
        orig_tokens = _stem_tokens(orig_path)
        orig_disp = _format_preflight_display_path(orig_path, cwd=real_cwd)
        for sib_real, sib_path in sibling_pool.items():
            if sib_real == orig_real or (orig_real, sib_real) in seen_pairs:
                continue
            if sib_path.suffix.lower() != orig_ext:
                continue
            if _TEST_SIBLING_STEM_RE.search(sib_path.stem) is not None:
                continue
            sib_parent_real = os.path.realpath(str(sib_path.parent))
            same_dir = sib_parent_real == orig_parent_real
            if not same_dir:
                if not (
                    _is_primary_root_dir(Path(sib_parent_real))
                    and (orig_tokens & _stem_tokens(sib_path))
                ):
                    continue
            # Zero-FP named-output exemption: skip when sibling full filename or
            # distinct multi-part output identifier stem is named in the prompt.
            if _is_sibling_explicitly_named_in_request(sib_path, orig_path, req_lower):
                continue
            seen_pairs.add((orig_real, sib_real))
            new_disp = _format_preflight_display_path(sib_path, cwd=real_cwd)
            failure_line = (
                f"UNMODIFIED_NAMED_TARGET_WITH_NEW_SIBLING ({orig_disp}): "
                f"prompt-named existing file is unchanged while new sibling {new_disp} "
                f"was created; update {orig_disp} in place unless a new filename was requested."
            )
            mismatches.append(
                UnmodifiedNamedTargetMismatch(
                    original_path=orig_path,
                    sibling_path=sib_path,
                    orig_display=orig_disp,
                    sibling_display=new_disp,
                    failure_line=failure_line,
                )
            )
    mismatches.sort(key=lambda m: (m.orig_display, m.sibling_display))
    return mismatches


def check_unmodified_named_target_with_new_sibling(
    *,
    request_text: str,
    candidate_paths: Sequence[str | Path] = (),
    cwd: Path | None = None,
    baseline_stats: Mapping[str, Any] | None = None,
) -> list[str]:
    """Return formatted ``$0`` preflight hard-failure lines for untouched named targets."""
    return [
        m.failure_line
        for m in find_unmodified_named_targets_with_new_siblings(
            request_text=request_text,
            candidate_paths=candidate_paths,
            cwd=cwd,
            baseline_stats=baseline_stats,
        )
    ]


def check_unmodified_named_target_integrity_findings(
    *,
    request_text: str,
    candidate_paths: Sequence[str | Path] = (),
    cwd: Path | None = None,
    baseline_stats: Mapping[str, Any] | None = None,
    existing_orphan_findings: Sequence[Any] = (),
) -> list[Any]:
    """Build blocking Step 2.25 :class:`IntegrityFinding` rows deduped against orphan renames."""
    from local_operator.harness.artifact_integrity import IntegrityFinding

    mismatches = find_unmodified_named_targets_with_new_siblings(
        request_text=request_text,
        candidate_paths=candidate_paths,
        cwd=cwd,
        baseline_stats=baseline_stats,
    )
    if not mismatches:
        return []

    seen_orphan_keys: set[tuple[str, str]] = set()
    for ef in existing_orphan_findings:
        if getattr(ef, "code", "") != "DELIVERABLE_ORPHAN_RENAME":
            continue
        ef_loc = str(getattr(ef, "location", "") or "").strip().lower()
        try:
            ef_real = os.path.realpath(str(getattr(ef, "path", "")))
        except OSError:
            ef_real = str(getattr(ef, "path", ""))
        seen_orphan_keys.add((ef_real, ef_loc))

    findings: list[IntegrityFinding] = []
    for m in mismatches:
        loc = f"{m.original_path.name} -> {m.sibling_path.name}"
        try:
            sib_real = os.path.realpath(str(m.sibling_path))
        except OSError:
            sib_real = str(m.sibling_path)
        if (sib_real, loc.lower()) in seen_orphan_keys:
            continue
        findings.append(
            IntegrityFinding(
                code="UNMODIFIED_NAMED_TARGET_WITH_NEW_SIBLING",
                severity="error",
                path=str(m.sibling_path),
                location=loc,
                message=m.failure_line,
                remediation_hint=(  # i18n: ignore model-facing prompt
                    f"Update '{m.orig_display}' in place and remove the unrequested "
                    f"sibling '{m.sibling_display}' unless a new filename was requested."
                ),
                blocking=True,
            )
        )
    return findings


async def pre_capture_verifier_artifacts(
    verify_dir: Path,
    *,
    candidate_paths: Sequence[str | Path],
    cwd: Path | None = None,
    request_text: str = "",
    pre_mutation_backups: Mapping[str, str | Path] | None = None,
    baseline_stats: Mapping[str, tuple[int, int]] | None = None,
    open_browser_tabs: Sequence[str] = (),
    needs_visual_audit: bool = False,
    secrets: Sequence[str] = (),
    total_budget_s: float = 45.0,
    per_file_budget_s: float = 45.0,
    max_deliverables: int = MAX_PREFLIGHT_DELIVERABLES,
    max_initial_images: int = MAX_PREFLIGHT_INITIAL_IMAGES,
    max_pages: int = MAX_PREFLIGHT_PREVIEW_PAGES,
    render_dpi: int = CONTACT_SHEET_DPI,
    browser_ports: Sequence[int] | None = None,
) -> HostPreflightBundle:
    """Run trusted host-side pre-rendering, $0 native validation, and browser snapshot.

    Writes all outputs strictly inside ``verify_dir`` (``verify_dir/renders/``,
    ``verify_dir/preflight_manifest.json``, and ``verify_dir/browser_snapshot.json``)
    so the read-only Landlock verifier gets instant ``ro_render_pages`` cache hits
    and up to ``max_initial_images`` inline contact sheets on Turn 1 at ``$0.000``.
    """
    from local_operator.harness.artifact_integrity import (
        check_artifacts_batch,
        check_xlsx_uncached_formula_count,
    )
    from local_operator.harness.verifier_browser import (
        pre_capture_browser_snapshot_to_dir,
    )
    from local_operator.redaction_shapes import scrub_secrets

    verify_dir.mkdir(parents=True, exist_ok=True)
    renders_root = verify_dir / "renders"
    renders_root.mkdir(parents=True, exist_ok=True)

    resolved_targets: list[tuple[Path, str]] = []
    seen_real: set[str] = set()
    base_cwd = cwd.resolve() if cwd is not None else None
    for raw in candidate_paths:
        if len(resolved_targets) >= max_deliverables:
            break
        p = Path(raw).expanduser()
        if not p.is_absolute() and base_cwd is not None:
            p = base_cwd / p
        try:
            if not p.is_file() or p.stat().st_size <= 0:
                continue
            real = os.path.realpath(str(p))
        except OSError:
            continue
        if real in seen_real:
            continue
        seen_real.add(real)
        disp = str(p)
        if base_cwd is not None:
            try:
                disp = str(Path(real).relative_to(base_cwd))
            except ValueError:
                disp = p.name
        resolved_targets.append((Path(real), disp))

    backup_map: dict[str, Path] = {}
    if pre_mutation_backups:
        for k, v in pre_mutation_backups.items():
            vp = Path(v)
            backup_map[str(k)] = vp
            try:
                backup_map[os.path.realpath(str(k))] = vp
            except OSError:
                pass

    def _run_sync_preflight() -> tuple[
        list[HostPreflightArtifact],
        list[str],
        list[tuple[ImageContent, str]],
        list[str],
    ]:
        batch_paths = [p for p, _d in resolved_targets]
        integrity_by_real: dict[str, list[dict[str, Any]]] = {}
        if batch_paths:
            raw_findings = check_artifacts_batch(
                batch_paths,
                max_files=max_deliverables,
                max_wall_ms=8000.0,
                request_text=request_text,
                pre_mutation_backups=backup_map or None,
            )
            for f in raw_findings:
                key = os.path.realpath(f.path)
                integrity_by_real.setdefault(key, []).append(
                    {
                        "code": f.code,
                        "severity": f.severity,
                        "location": f.location,
                        "message": f.message,
                        "blocking": f.blocking,
                    }
                )
            for p in batch_paths:
                if p.suffix.lower() in (".xlsx", ".xlsm"):
                    key = os.path.realpath(str(p))
                    uncached = check_xlsx_uncached_formula_count(p)
                    if uncached is not None:
                        integrity_by_real.setdefault(key, []).append(
                            {
                                "code": uncached.code,
                                "severity": uncached.severity,
                                "location": uncached.location,
                                "message": uncached.message,
                                "blocking": uncached.blocking,
                                "affected_count": uncached.affected_count,
                            }
                        )
                    bp = backup_map.get(key) or backup_map.get(str(p))
                    if bp is not None and bp.is_file():
                        from local_operator.harness.artifact_integrity import (
                            _check_xlsx_baseline_diff,
                        )

                        for bf in _check_xlsx_baseline_diff(
                            p,
                            bp,
                            request_text=request_text,
                        ):
                            integrity_by_real.setdefault(key, []).append(
                                {
                                    "code": bf.code,
                                    "severity": bf.severity,
                                    "location": bf.location,
                                    "message": bf.message,
                                    "blocking": bf.blocking,
                                    "affected_count": bf.affected_count,
                                }
                            )

        artifacts: list[HostPreflightArtifact] = []
        hard_failures: list[str] = []
        primary_sheets: list[tuple[ImageContent, str]] = []
        secondary_sheets: list[tuple[ImageContent, str]] = []
        total_deadline = time.monotonic() + max(2.0, float(total_budget_s))

        for idx, (src, disp) in enumerate(resolved_targets, start=1):
            rem = total_deadline - time.monotonic()
            if rem <= 1.0:
                break
            src_real = os.path.realpath(str(src))
            art, art_hard, art_inline = _preflight_render_one(
                src,
                display_path=disp,
                slug=_preflight_slug(src, idx),
                renders_root=renders_root,
                backup_path=backup_map.get(src_real),
                integrity_findings=integrity_by_real.get(src_real, []),
                per_file_budget_s=min(float(per_file_budget_s), rem),
                max_pages=max_pages,
                render_dpi=render_dpi,
                request_text=request_text,
            )
            artifacts.append(art)
            hard_failures.extend(art_hard)
            if art_inline:
                primary_sheets.append(art_inline[0])
                secondary_sheets.extend(art_inline[1:])

        if request_text and baseline_stats:
            hard_failures.extend(
                check_unmodified_named_target_with_new_sibling(
                    request_text=request_text,
                    candidate_paths=[p for p, _d in resolved_targets],
                    cwd=base_cwd,
                    baseline_stats=baseline_stats,
                )
            )

        procs = _capture_active_process_digest(secrets)
        return artifacts, hard_failures, [*primary_sheets, *secondary_sheets], procs

    artifacts, hard_failures, sheet_candidates, active_procs = await asyncio.to_thread(
        _run_sync_preflight
    )

    browser_snapshot_path: Path | None = None
    browser_summary = ""
    browser_pngs: list[Path] = []
    if open_browser_tabs:
        browser_snapshot_path, browser_summary, browser_pngs = (
            await pre_capture_browser_snapshot_to_dir(
                verify_dir,
                open_browser_tabs=open_browser_tabs,
                needs_visual_audit=needs_visual_audit,
                secrets=secrets,
                ports=browser_ports,
            )
        )

    # Select up to ``max_initial_images`` bounded images for Turn 1 inline display.
    initial_images: list[ImageContent] = []
    initial_labels: list[str] = []
    cap_images = max(0, int(max_initial_images))
    for img_content, label in sheet_candidates:
        if len(initial_images) >= cap_images:
            break
        initial_images.append(img_content)
        initial_labels.append(scrub_secrets(label, secrets))
    if needs_visual_audit and browser_pngs and len(initial_images) < cap_images:
        for b_png in browser_pngs:
            if len(initial_images) >= cap_images:
                break
            try:
                b_img, _w, _h = bound_preview_image(
                    b_png.read_bytes(), max_edge=IMAGE_SCREEN_MAX_EDGE
                )
                initial_images.append(b_img)
                initial_labels.append(f"browser tab screenshot ({b_png.name})")
            except Exception:  # noqa: BLE001
                continue

    # Deduplicate hard preflight failures preserving order and scrubbing secrets.
    dedup_hard: list[str] = []
    seen_hard: set[str] = set()
    for hf in hard_failures:
        cleaned = scrub_secrets(hf, secrets)
        if cleaned not in seen_hard:
            seen_hard.add(cleaned)
            dedup_hard.append(cleaned)

    dedup_preview_warnings: list[str] = []
    seen_pw: set[str] = set()
    dedup_xml_notes: list[str] = []
    seen_xml: set[str] = set()
    dedup_cad_digests: list[str] = []
    seen_cad: set[str] = set()
    dedup_changed_slides: list[str] = []
    seen_slides: set[str] = set()
    for art in artifacts:
        for pw in art.preview_warnings:
            cleaned_pw = scrub_secrets(pw, secrets)
            if cleaned_pw and cleaned_pw not in seen_pw:
                seen_pw.add(cleaned_pw)
                dedup_preview_warnings.append(cleaned_pw)
        for vf in art.validation_findings:
            if vf.get("code") == "XML_SIBLING_FILTER_PROPERTY_MISSING":
                raw_xml = f"{art.display_path}: {vf.get('message', '')}".strip()
                cleaned_xml = scrub_secrets(raw_xml, secrets)
                if cleaned_xml and cleaned_xml not in seen_xml:
                    seen_xml.add(cleaned_xml)
                    dedup_xml_notes.append(cleaned_xml)
        if art.cad_analytic_digest:
            cleaned_cad = scrub_secrets(art.cad_analytic_digest, secrets)
            if cleaned_cad and cleaned_cad not in seen_cad:
                seen_cad.add(cleaned_cad)
                dedup_cad_digests.append(cleaned_cad)
        if art.changed_slide_note:
            cleaned_slide = scrub_secrets(art.changed_slide_note, secrets)
            if cleaned_slide and cleaned_slide not in seen_slides:
                seen_slides.add(cleaned_slide)
                dedup_changed_slides.append(cleaned_slide)

    manifest_path: Path | None = verify_dir / "preflight_manifest.json"
    manifest_payload = {
        "schema_version": 1,
        "artifacts": [asdict(a) for a in artifacts],
        "hard_preflight_failures": dedup_hard,
        "preview_warnings": dedup_preview_warnings,
        "xml_consistency_notes": dedup_xml_notes,
        "cad_analytic_digests": dedup_cad_digests,
        "changed_slide_notes": dedup_changed_slides,
        "browser_snapshot_path": str(browser_snapshot_path) if browser_snapshot_path else None,
        "active_processes": active_procs,
        "pre_mutation_backups": {
            scrub_secrets(str(k), secrets): scrub_secrets(str(v), secrets)
            for k, v in list((pre_mutation_backups or {}).items())[:8]
            if Path(v).is_file()
        },
    }
    try:
        manifest_path.write_text(
            json.dumps(manifest_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        manifest_path = None

    # Build bounded, secret-scrubbed digest for Turn-1 cold verifier prompt.
    digest_lines: list[str] = []
    if manifest_path is not None:
        digest_lines.append("Host preflight manifest: RO_SCRATCH_DIR / 'preflight_manifest.json'")
    for art in artifacts:
        status_note = art.render_status
        if art.render_status == "ok":
            rel_pages = [
                f"RO_SCRATCH_DIR / 'renders/{Path(p).parent.name}/{Path(p).name}'"
                for p in art.page_png_paths[:2]
            ]
            extra = (
                f" (+{len(art.page_png_paths) - 2} pages)" if len(art.page_png_paths) > 2 else ""
            )
            render_info = (
                f"rendered {len(art.page_png_paths)} page(s) " f"[{', '.join(rel_pages)}{extra}]"
            )
        elif art.render_error:
            render_info = f"{status_note}: {art.render_error[:120]}"
        else:
            render_info = status_note
        meta_part = f" | {art.metadata_summary}" if art.metadata_summary else ""
        digest_lines.append(f"- {art.display_path} ({art.kind}): {render_info}{meta_part}")
    if initial_labels:
        attached = ", ".join(f"[{i}] {lbl}" for i, lbl in enumerate(initial_labels, start=1))
        digest_lines.append(f"Attached Turn-1 visual sheet(s): {attached}")
    if dedup_preview_warnings:
        digest_lines.append("Visual preview caveat(s) (non-blocking — layout only):")
        for pw in dedup_preview_warnings[:4]:
            digest_lines.append(f"  * {pw[:220]}")
    if dedup_xml_notes:
        digest_lines.append("XML sibling-property consistency note(s) (non-blocking):")
        for xn in dedup_xml_notes[:4]:
            digest_lines.append(f"  * {xn[:220]}")
    if dedup_cad_digests:
        digest_lines.append("CAD B-Rep geometry digest(s):")
        for cd in dedup_cad_digests[:4]:
            digest_lines.append(f"  * {cd[:220]}")
    if dedup_changed_slides:
        digest_lines.append("Changed slides/pages vs baseline:")
        for cs in dedup_changed_slides[:4]:
            digest_lines.append(f"  * {cs[:220]}")
    if browser_summary:
        digest_lines.append(browser_summary)
    if dedup_hard:
        digest_lines.append("HOST PRE-FLIGHT FAILURES (verify or report as hard_violation):")
        for hf in dedup_hard[:6]:
            digest_lines.append(f"  * {hf[:220]}")
    if active_procs:
        digest_lines.append(f"Active host processes (sample): {', '.join(active_procs[:6])}")

    digest_text = scrub_secrets("\n".join(digest_lines), secrets)
    if len(digest_text) > MAX_PREFLIGHT_DIGEST_CHARS:
        digest_text = digest_text[: MAX_PREFLIGHT_DIGEST_CHARS - 3].rstrip() + "..."

    render_error_count = sum(1 for a in artifacts if a.render_status == "error")
    return HostPreflightBundle(
        manifest_path=manifest_path,
        browser_snapshot_path=browser_snapshot_path,
        browser_summary=browser_summary,
        digest_text=digest_text,
        initial_images=tuple(initial_images),
        initial_image_labels=tuple(initial_labels),
        hard_preflight_failures=tuple(dedup_hard),
        artifacts=tuple(artifacts),
        render_error_count=render_error_count,
        preview_warnings=tuple(dedup_preview_warnings),
        xml_consistency_notes=tuple(dedup_xml_notes),
        cad_analytic_digests=tuple(dedup_cad_digests),
        changed_slide_notes=tuple(dedup_changed_slides),
    )
