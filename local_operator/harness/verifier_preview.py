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

Every rendered image is bounded to crisp, model-safe dimensions (``<= 1280`` px
long edge, compact PNG/JPEG bytes) through :func:`local_operator.imaging.bound_image_for_model`,
and the temporary directory is unconditionally removed in ``finally``.
"""

from __future__ import annotations

import base64
import io
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from local_operator.harness.pdf_pages import pdf_page_count
from local_operator.harness.types import ImageContent
from local_operator.helpers import pillow_image_module
from local_operator.imaging import (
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
#: Default and hard ceiling on rendered pages per preview call.
DEFAULT_MAX_PREVIEW_PAGES = 4
#: Default per-preview wall timeout (seconds).
DEFAULT_PREVIEW_TIMEOUT_S = 20.0
#: Raster DPI for PDF/SVG page rendering (crisp legible text, bounded afterwards).
DEFAULT_PREVIEW_DPI = 150

RASTER_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})
PDF_EXTENSIONS: frozenset[str] = frozenset({".pdf"})
OFFICE_EXTENSIONS: frozenset[str] = frozenset(
    {".pptx", ".ppt", ".docx", ".doc", ".xlsx", ".xls", ".odp", ".odt", ".ods"}
)
SVG_EXTENSIONS: frozenset[str] = frozenset({".svg"})
SUPPORTED_PREVIEW_EXTENSIONS: frozenset[str] = (
    RASTER_EXTENSIONS | PDF_EXTENSIONS | OFFICE_EXTENSIONS | SVG_EXTENSIONS
)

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


def bound_preview_image(
    raw_bytes: bytes,
    *,
    max_edge: int = IMAGE_SCREEN_MAX_EDGE,
) -> tuple[ImageContent, int, int]:
    """Decode and bound raster image bytes to ``<= max_edge`` pixels and compact bytes."""
    image_mod = pillow_image_module()
    if image_mod is None:
        raise ValueError("Pillow is required to bound preview images")

    info = sniff_image(raw_bytes)
    payload_in = raw_bytes
    if info is None:
        # Support BMP (and other Pillow-readable rasters) by transcoding safely
        # in-memory to PNG after checking header dimensions against bomb limits.
        with image_mod.open(io.BytesIO(raw_bytes)) as img:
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


def _normalize_pages(pages: Sequence[int], max_pages: int) -> tuple[int, ...]:
    cap = max(1, min(int(max_pages), DEFAULT_MAX_PREVIEW_PAGES))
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
    pages: tuple[int, ...],
    deadline: float,
    max_edge: int,
    display_name: str,
    renderer_prefix: str = "",
) -> PreviewRenderResult:
    try:
        raw_pdf = pdf_path.read_bytes()
    except OSError as error:
        msg = f"Failed to read PDF for preview ({display_name}): {error}"
        return PreviewRenderResult(images=[], summary=msg, error=msg)

    total_pages = pdf_page_count(raw_pdf)
    requested = pages
    if total_pages is not None:
        if total_pages <= 0:
            msg = f"PDF {display_name!r} has no renderable pages."
            return PreviewRenderResult(images=[], summary=msg, total_pages=0, error=msg)
        requested = tuple(p for p in pages if 1 <= p <= total_pages)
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
        )

    renderer_name = f"{renderer_prefix}pdftoppm" if pdftoppm else f"{renderer_prefix}gs"
    rendered_images: list[ImageContent] = []
    rendered_page_nums: list[int] = []
    dims_notes: list[str] = []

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
                str(DEFAULT_PREVIEW_DPI),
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
                f"-r{DEFAULT_PREVIEW_DPI}",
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

        try:
            bounded_img, width, height = bound_preview_image(
                out_png.read_bytes(), max_edge=max_edge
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

    page_desc = ", ".join(str(p) for p in rendered_page_nums)
    total_note = f" of {total_pages}" if total_pages is not None else ""
    summary = (
        f"Rendered preview of {display_name} via {renderer_name}: "
        f"page(s) {page_desc}{total_note} ({', '.join(dims_notes)})."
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
) -> PreviewRenderResult:
    rsvg = shutil.which("rsvg-convert")
    if rsvg:
        out_png = tmp_root / "svg_preview.png"
        argv = [
            rsvg,
            "-f",
            "png",
            "--dpi-x",
            str(DEFAULT_PREVIEW_DPI),
            "--dpi-y",
            str(DEFAULT_PREVIEW_DPI),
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
                    out_png.read_bytes(), max_edge=max_edge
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
            png_bytes = cairosvg.svg2png(bytestring=copied_svg.read_bytes())
            if not isinstance(png_bytes, (bytes, bytearray)):
                raise ValueError("cairosvg returned empty output")
            bounded_img, width, height = bound_preview_image(bytes(png_bytes), max_edge=max_edge)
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
            )
        return _render_pdf_pages(
            pdf_path,
            tmp_root=tmp_root,
            env=env,
            pages=(1,),
            deadline=deadline,
            max_edge=max_edge,
            display_name=display_name,
            renderer_prefix="soffice+",
        )

    msg = (
        f"Unable to render SVG preview for {display_name!r}: none of 'rsvg-convert', "
        "'cairosvg', or 'soffice' are available."
    )
    return PreviewRenderResult(images=[], summary=msg, error=msg, not_dispatched=True)


def render_deliverable_preview(
    path: Path | str,
    *,
    pages: Sequence[int] = (1,),
    max_pages: int = DEFAULT_MAX_PREVIEW_PAGES,
    timeout_s: float = DEFAULT_PREVIEW_TIMEOUT_S,
    max_edge: int = IMAGE_SCREEN_MAX_EDGE,
) -> PreviewRenderResult:
    """Render a strictly read-only visual preview of a deliverable in an isolated tempdir.

    Never writes into the source file's directory: copies the target into a fresh
    ``TemporaryDirectory(prefix="lop-verify-preview-")`` and unconditionally removes
    that directory in ``finally``.
    """
    src = Path(path).expanduser()
    display_name = src.name or str(src)

    try:
        normalized_pages = _normalize_pages(pages, max_pages=max_pages)
    except ValueError as error:
        msg = f"Invalid preview pages for {display_name!r}: {error}"
        return PreviewRenderResult(images=[], summary=msg, error=msg, not_dispatched=True)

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
        if st.st_size > MAX_PREVIEW_FILE_BYTES:
            msg = (
                f"Preview target exceeds {MAX_PREVIEW_FILE_BYTES} bytes limit "
                f"({st.st_size} bytes): {display_name}"
            )
            return PreviewRenderResult(images=[], summary=msg, error=msg, not_dispatched=True)
    except OSError as error:
        msg = f"Cannot access preview target {display_name!r}: {error}"
        return PreviewRenderResult(images=[], summary=msg, error=msg, not_dispatched=True)

    suffix = src.suffix.lower()
    if suffix not in SUPPORTED_PREVIEW_EXTENSIONS:
        msg = (
            f"Unsupported preview format {suffix or '(no extension)'!r} for {display_name!r}. "
            "Supported: raster images (.png/.jpg/.webp/.gif/.bmp), .pdf, .svg, and "
            "Office documents (.pptx/.docx/.xlsx/.od*)."
        )
        return PreviewRenderResult(images=[], summary=msg, error=msg, not_dispatched=True)

    deadline = time.monotonic() + max(0.5, float(timeout_s))
    tmp_dir_obj = tempfile.TemporaryDirectory(prefix="lop-verify-preview-")
    try:
        tmp_root = Path(tmp_dir_obj.name)
        copied_file = tmp_root / f"deliverable{suffix}"
        try:
            shutil.copyfile(src, copied_file)
        except OSError as error:
            msg = f"Failed to copy {display_name!r} for preview rendering: {error}"
            return PreviewRenderResult(images=[], summary=msg, error=msg, not_dispatched=True)

        if suffix in RASTER_EXTENSIONS:
            try:
                bounded_img, width, height = bound_preview_image(
                    copied_file.read_bytes(), max_edge=max_edge
                )
            except Exception as error:  # noqa: BLE001
                msg = f"Unable to decode image preview {display_name!r}: {error}"
                return PreviewRenderResult(
                    images=[], summary=msg, renderer="pillow", error=msg, not_dispatched=True
                )
            summary = (
                f"Rendered image preview of {display_name} "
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
                deadline=deadline,
                max_edge=max_edge,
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
                )
            return _render_pdf_pages(
                pdf_path,
                tmp_root=tmp_root,
                env=env,
                pages=normalized_pages,
                deadline=deadline,
                max_edge=max_edge,
                display_name=display_name,
                renderer_prefix="soffice+",
            )

        # SVG path.
        return _render_svg(
            copied_file,
            tmp_root=tmp_root,
            env=env,
            deadline=deadline,
            max_edge=max_edge,
            display_name=display_name,
        )
    finally:
        tmp_dir_obj.cleanup()
