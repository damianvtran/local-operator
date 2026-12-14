"""Unit and real-path tests for ``local_operator.harness.verifier_preview``."""

from __future__ import annotations

import base64
import io
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pypdf import PdfWriter

from local_operator.harness import verifier_preview as preview_mod
from local_operator.harness.verifier_preview import (
    DEFAULT_MAX_PREVIEW_PAGES,
    SUPPORTED_PREVIEW_EXTENSIONS,
    VIDEO_EXTENSIONS,
    PreviewUnavailableError,
    render_deliverable_preview,
)


def _write_png(
    path: Path, size: tuple[int, int], color: tuple[int, int, int] = (30, 140, 220)
) -> None:
    img = Image.new("RGB", size, color)
    img.save(path, format="PNG")


def _write_multipage_pdf(path: Path, num_pages: int = 3) -> None:
    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=612, height=792)
    with path.open("wb") as handle:
        writer.write(handle)


def _decode_size(data_b64: str) -> tuple[int, int]:
    raw = base64.b64decode(data_b64)
    with Image.open(io.BytesIO(raw)) as img:
        img.load()
        return img.size


def _snapshot_dir(root: Path) -> dict[str, tuple[int, int]]:
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
    }


def test_real_png_and_bmp_preview_bounds_large_image_without_mutating_workspace(
    tmp_path: Path,
) -> None:
    large_png = tmp_path / "poster.png"
    _write_png(large_png, (2600, 1600), color=(20, 90, 180))
    bmp_path = tmp_path / "diagram.bmp"
    Image.new("RGB", (400, 300), (200, 60, 40)).save(bmp_path, format="BMP")

    before = _snapshot_dir(tmp_path)

    res_png = render_deliverable_preview(large_png)
    assert res_png.ok is True, res_png.error
    assert res_png.renderer == "pillow"
    assert len(res_png.images) == 1
    w, h = _decode_size(res_png.images[0].data)
    assert max(w, h) <= 1280
    assert "poster.png" in res_png.summary

    res_bmp = render_deliverable_preview(bmp_path)
    assert res_bmp.ok is True, res_bmp.error
    assert len(res_bmp.images) == 1
    bw, bh = _decode_size(res_bmp.images[0].data)
    assert (bw, bh) == (400, 300)

    # Workspace directory must be completely untouched.
    assert _snapshot_dir(tmp_path) == before


@pytest.mark.skipif(shutil.which("rsvg-convert") is None, reason="rsvg-convert not installed")
def test_real_svg_preview_via_rsvg_convert(tmp_path: Path) -> None:
    svg_path = tmp_path / "badge.svg"
    svg_path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="160">'
        '<rect width="320" height="160" fill="#2266cc"/>'
        '<text x="20" y="90" font-size="32" fill="#ffffff">OK</text>'
        "</svg>",
        encoding="utf-8",
    )
    before = _snapshot_dir(tmp_path)

    result = render_deliverable_preview(svg_path)
    assert result.ok is True, result.error
    assert result.renderer == "rsvg-convert"
    assert len(result.images) == 1
    w, h = _decode_size(result.images[0].data)
    assert w > 0 and h > 0 and max(w, h) <= 1280
    assert _snapshot_dir(tmp_path) == before


@pytest.mark.skipif(shutil.which("pdftoppm") is None, reason="pdftoppm not installed")
def test_real_multipage_pdf_preview_via_pdftoppm(tmp_path: Path) -> None:
    pdf_path = tmp_path / "report.pdf"
    _write_multipage_pdf(pdf_path, num_pages=3)
    before = _snapshot_dir(tmp_path)

    result = render_deliverable_preview(pdf_path, pages=[1, 3])
    assert result.ok is True, result.error
    assert result.renderer == "pdftoppm"
    assert result.total_pages == 3
    assert result.rendered_pages == (1, 3)
    assert len(result.images) == 2
    for img in result.images:
        w, h = _decode_size(img.data)
        assert w > 0 and h > 0 and max(w, h) <= 1280
    assert "page(s) 1, 3 of 3" in result.summary
    assert _snapshot_dir(tmp_path) == before

    # Out-of-range page request fails cleanly with not_dispatched=True.
    oor = render_deliverable_preview(pdf_path, pages=[9])
    assert oor.ok is False
    assert oor.not_dispatched is True
    assert "out of range" in (oor.error or "")


@pytest.mark.skipif(shutil.which("gs") is None, reason="gs not installed")
def test_real_pdf_preview_falls_back_to_ghostscript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "fallback.pdf"
    _write_multipage_pdf(pdf_path, num_pages=2)
    real_which = shutil.which

    def fake_which(name: str, *args: Any, **kwargs: Any) -> str | None:
        if name == "pdftoppm":
            return None
        return real_which(name, *args, **kwargs)

    monkeypatch.setattr(preview_mod.shutil, "which", fake_which)
    result = render_deliverable_preview(pdf_path, pages=[2])
    assert result.ok is True, result.error
    assert result.renderer == "gs"
    assert result.rendered_pages == (2,)
    assert len(result.images) == 1
    w, h = _decode_size(result.images[0].data)
    assert w > 0 and h > 0 and max(w, h) <= 1280


def test_office_preview_uses_isolated_profile_copies_file_and_cleans_tempdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pptx = tmp_path / "slides.pptx"
    pptx.write_bytes(b"PK\x03\x04fake-pptx-bytes")
    before = _snapshot_dir(tmp_path)

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-must-not-leak")
    captured_calls: list[dict[str, Any]] = []
    seen_temp_dirs: list[Path] = []

    monkeypatch.setattr(preview_mod, "_find_soffice", lambda: "/usr/bin/soffice")
    real_which = shutil.which
    monkeypatch.setattr(
        preview_mod.shutil,
        "which",
        lambda name, *a, **kw: (
            "/usr/bin/pdftoppm"
            if name == "pdftoppm"
            else (None if name == "gs" else real_which(name, *a, **kw))
        ),
    )

    def fake_run(
        argv: list[str], *, cwd: Path, env: dict[str, str], timeout_s: float
    ) -> tuple[int, bytes, bytes, bool]:
        captured_calls.append(
            {"argv": list(argv), "cwd": cwd, "env": dict(env), "timeout_s": timeout_s}
        )
        seen_temp_dirs.append(cwd)
        if argv[0] == "/usr/bin/soffice":
            out_idx = argv.index("--outdir") + 1
            out_dir = Path(argv[out_idx])
            src_arg = Path(argv[-1])
            # Must convert the copied file inside temp dir, NEVER the workspace file!
            assert src_arg.parent == cwd
            assert src_arg != pptx
            _write_multipage_pdf(out_dir / f"{src_arg.stem}.pdf", num_pages=2)
            return 0, b"", b"", False
        # pdftoppm call
        prefix = Path(argv[-1])
        _write_png(Path(f"{prefix}.png"), (1600, 900), color=(10, 200, 120))
        return 0, b"", b"", False

    monkeypatch.setattr(preview_mod, "_run_isolated_subprocess", fake_run)

    result = render_deliverable_preview(pptx, pages=[1, 2])
    assert result.ok is True, result.error
    assert result.renderer == "soffice+pdftoppm"
    assert result.rendered_pages == (1, 2)
    assert len(result.images) == 2

    soffice_call = captured_calls[0]
    argv = soffice_call["argv"]
    assert "--headless" in argv
    assert "--norestore" in argv
    assert any(a.startswith("-env:UserInstallation=file://") and "lo_profile" in a for a in argv)
    assert "ANTHROPIC_API_KEY" not in soffice_call["env"]
    assert soffice_call["env"]["HOME"].startswith(str(soffice_call["cwd"]))

    # Private TemporaryDirectory MUST be deleted after render returns!
    assert seen_temp_dirs and not seen_temp_dirs[0].exists()
    # Workspace completely untouched.
    assert _snapshot_dir(tmp_path) == before


def test_office_timeout_kills_process_group_and_cleans_tempdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docx = tmp_path / "memo.docx"
    docx.write_bytes(b"PK\x03\x04fake-docx")
    terminated: list[tuple[int, bool]] = []
    created_cwd: list[Path] = []
    popen_kwargs_seen: list[dict[str, Any]] = []

    monkeypatch.setattr(preview_mod, "_find_soffice", lambda: "/usr/bin/soffice")

    class HangingProc:
        pid = 424242
        returncode: int | None = None

        def communicate(self, timeout: float | None = None) -> tuple[bytes, bytes]:
            if timeout is not None and timeout <= 2.0 and terminated:
                self.returncode = -9
                return b"", b""
            raise subprocess.TimeoutExpired(cmd="soffice", timeout=timeout or 1.0)

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            self.returncode = -9
            return -9

    def fake_popen(argv: list[str], **kwargs: Any) -> HangingProc:
        popen_kwargs_seen.append(dict(kwargs))
        created_cwd.append(Path(kwargs["cwd"]))
        return HangingProc()

    def fake_terminate(pid: int, *, force: bool = False) -> bool:
        terminated.append((pid, force))
        return True

    monkeypatch.setattr(preview_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(preview_mod, "terminate_process_tree", fake_terminate)

    result = render_deliverable_preview(docx, timeout_s=0.5)
    assert result.ok is False
    assert "Timed out" in (result.error or "")
    assert (424242, True) in terminated
    assert popen_kwargs_seen
    if preview_mod.is_windows():
        assert "creationflags" in popen_kwargs_seen[0]
    else:
        assert popen_kwargs_seen[0].get("start_new_session") is True
    assert created_cwd and not created_cwd[0].exists()


def test_windows_isolated_render_env_preserves_required_runtime_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(preview_mod, "is_windows", lambda: True)
    monkeypatch.setenv("SYSTEMROOT", r"C:\Windows")
    monkeypatch.setenv("WINDIR", r"C:\Windows")
    monkeypatch.setenv("COMSPEC", r"C:\Windows\System32\cmd.exe")
    monkeypatch.setenv("PATHEXT", ".COM;.EXE;.BAT")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-never-leak")

    env = preview_mod._isolated_render_env(tmp_path)
    upper_keys = {k.upper(): v for k, v in env.items()}
    assert upper_keys["SYSTEMROOT"] == r"C:\Windows"
    assert upper_keys["WINDIR"] == r"C:\Windows"
    assert upper_keys["COMSPEC"] == r"C:\Windows\System32\cmd.exe"
    assert upper_keys["PATHEXT"] == ".COM;.EXE;.BAT"
    assert upper_keys["TEMP"] == str(tmp_path)
    assert upper_keys["TMP"] == str(tmp_path)
    assert upper_keys["USERPROFILE"] == str(tmp_path / "home")
    assert "ANTHROPIC_API_KEY" not in upper_keys


def test_pdftoppm_fallback_matches_exact_page_number_never_page_10(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "multi.pdf"
    _write_multipage_pdf(pdf_path, num_pages=10)

    real_which = shutil.which
    monkeypatch.setattr(
        preview_mod.shutil,
        "which",
        lambda name, *a, **kw: (
            "/usr/bin/pdftoppm"
            if name == "pdftoppm"
            else (None if name == "gs" else real_which(name, *a, **kw))
        ),
    )

    def fake_run(
        argv: list[str], *, cwd: Path, env: dict[str, str], timeout_s: float
    ) -> tuple[int, bytes, bytes, bool]:
        del env, timeout_s
        # Simulate a stale ``page_10.png`` already present in ``cwd`` when
        # rendering page 1 without ``-singlefile`` (writes ``page_1-01.png``).
        _write_png(cwd / "page_10.png", (100, 100), color=(255, 0, 0))
        page_num = int(argv[argv.index("-f") + 1])
        if page_num == 1:
            _write_png(cwd / "page_1-01.png", (240, 180), color=(0, 200, 0))
        return 0, b"", b"", False

    monkeypatch.setattr(preview_mod, "_run_isolated_subprocess", fake_run)

    result = render_deliverable_preview(pdf_path, pages=[1])
    assert result.ok is True, result.error
    assert len(result.images) == 1
    assert _decode_size(result.images[0].data) == (240, 180)


def test_validation_and_missing_renderer_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Missing file.
    missing = render_deliverable_preview(tmp_path / "nope.pdf")
    assert not missing.ok and missing.not_dispatched is True

    # Unsupported format.
    archive = tmp_path / "bundle.zip"
    archive.write_bytes(b"PK\x03\x04")
    unsupported = render_deliverable_preview(archive)
    assert not unsupported.ok and unsupported.not_dispatched is True
    assert "Unsupported preview format" in (unsupported.error or "")

    # Invalid pages (non-positive / bool).
    png = tmp_path / "a.png"
    _write_png(png, (64, 64))
    bad_page = render_deliverable_preview(png, pages=[0])
    assert not bad_page.ok and bad_page.not_dispatched is True
    bad_bool = render_deliverable_preview(png, pages=[True])
    assert not bad_bool.ok and bad_bool.not_dispatched is True

    # Missing PDF renderers gives informative not_dispatched error.
    pdf = tmp_path / "doc.pdf"
    _write_multipage_pdf(pdf, num_pages=1)
    real_which = shutil.which
    monkeypatch.setattr(
        preview_mod.shutil,
        "which",
        lambda name, *a, **kw: None if name in ("pdftoppm", "gs") else real_which(name, *a, **kw),
    )
    no_pdf = render_deliverable_preview(pdf)
    assert not no_pdf.ok and no_pdf.not_dispatched is True
    assert "pdftoppm" in (no_pdf.error or "")

    # Missing Office renderer gives informative not_dispatched error.
    pptx = tmp_path / "deck.pptx"
    pptx.write_bytes(b"PK\x03\x04")
    monkeypatch.setattr(preview_mod, "_find_soffice", lambda: None)
    no_office = render_deliverable_preview(pptx)
    assert not no_office.ok and no_office.not_dispatched is True
    assert "soffice" in (no_office.error or "")

    # Pages are capped at DEFAULT_MAX_PREVIEW_PAGES (24), and "all" normalizes cleanly.
    assert DEFAULT_MAX_PREVIEW_PAGES == 24
    assert preview_mod._normalize_pages(list(range(1, 30)), max_pages=30) == tuple(
        range(1, DEFAULT_MAX_PREVIEW_PAGES + 1)
    )
    assert preview_mod._normalize_pages("all", max_pages=24) == "all"
    with pytest.raises(ValueError, match="pages"):
        preview_mod._normalize_pages("some", max_pages=24)
    assert os.path.exists(png)


@pytest.mark.skipif(shutil.which("pdftoppm") is None, reason="pdftoppm not installed")
def test_real_24_page_contact_sheet_packs_into_four_labeled_2x3_grids(tmp_path: Path) -> None:
    pdf_21 = tmp_path / "deck21.pdf"
    _write_multipage_pdf(pdf_21, num_pages=21)
    before = _snapshot_dir(tmp_path)

    res21 = render_deliverable_preview(pdf_21, pages="all")
    assert res21.ok is True, res21.error
    assert res21.total_pages == 21
    assert res21.rendered_pages == tuple(range(1, 22))
    assert len(res21.images) == 4  # ceil(21 / 6) = 4 2x3 grids
    assert "2x3 contact-sheet" in res21.summary
    assert "grid1:P1-P6" in res21.summary
    assert "grid4:P19-P21" in res21.summary
    for img in res21.images:
        w, h = _decode_size(img.data)
        assert w > 0 and h > 0 and max(w, h) <= 1280
        # Verify the dark navy P-badge is actually rendered in cell 0 top-left.
        raw = base64.b64decode(img.data)
        with Image.open(io.BytesIO(raw)) as pil:
            px = pil.convert("RGB").getpixel((16, 16))
            assert isinstance(px, tuple) and len(px) >= 3
            assert px[0] < 60 and px[1] < 60 and px[2] < 80, f"expected dark badge pixel, got {px}"

    # 26-page PDF with pages="all" caps cleanly at first 24 pages in 4 grids.
    pdf_26 = tmp_path / "deck26.pdf"
    _write_multipage_pdf(pdf_26, num_pages=26)
    res26 = render_deliverable_preview(pdf_26, pages="all")
    assert res26.ok is True, res26.error
    assert res26.total_pages == 26
    assert res26.rendered_pages == tuple(range(1, 25))
    assert len(res26.images) == 4

    # 7-page PDF final single-page grid label renders as P7 (never P7-P7).
    pdf_7 = tmp_path / "deck7.pdf"
    _write_multipage_pdf(pdf_7, num_pages=7)
    res7 = render_deliverable_preview(pdf_7, pages="all")
    assert res7.ok is True, res7.error
    assert len(res7.images) == 2
    assert "grid1:P1-P6(" in res7.summary
    assert "grid2:P7(" in res7.summary
    assert "P7-P7" not in res7.summary

    # <= 4 pages still renders individual full-resolution page images.
    res4 = render_deliverable_preview(pdf_21, pages=[1, 2, 3, 4])
    assert res4.ok is True, res4.error
    assert len(res4.images) == 4
    assert "contact-sheet" not in res4.summary

    # Workspace directory untouched (ignoring the second PDF we created).
    assert (tmp_path / "deck21.pdf").stat().st_size == before["deck21.pdf"][0]


def test_native_resolution_crop_on_raster_and_single_page_pdf_plus_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build a 2400x1600 4-quadrant PNG so we can prove crop happens BEFORE downscaling!
    quad = Image.new("RGB", (2400, 1600), (0, 0, 0))
    quad.paste(Image.new("RGB", (1200, 800), (220, 20, 20)), (0, 0))  # TL red
    quad.paste(Image.new("RGB", (1200, 800), (20, 200, 40)), (1200, 0))  # TR green
    quad.paste(Image.new("RGB", (1200, 800), (20, 60, 220)), (0, 800))  # BL blue
    quad.paste(Image.new("RGB", (1200, 800), (235, 220, 20)), (1200, 800))  # BR yellow
    quad_path = tmp_path / "quadrants.png"
    quad.save(quad_path, format="PNG")

    res = render_deliverable_preview(quad_path, crop=(0.5, 0.5, 1.0, 1.0))
    assert res.ok is True, res.error
    assert len(res.images) == 1
    w, h = _decode_size(res.images[0].data)
    # Cropped native 1200x800 BEFORE downscaling (<= 1280, so full 1200x800 preserved!).
    assert (w, h) == (1200, 800)
    with Image.open(io.BytesIO(base64.b64decode(res.images[0].data))) as cropped_img:
        px = cropped_img.convert("RGB").getpixel((600, 400))
        assert isinstance(px, tuple) and len(px) >= 3
        r, g, b = px[0], px[1], px[2]
        assert r > 200 and g > 190 and b < 60, f"expected yellow BR quadrant, got {(r, g, b)}"

    # Invalid crop boxes and multi-page + crop fail cleanly with not_dispatched=True.
    for bad_crop in (
        (-0.1, 0.0, 0.5, 0.5),
        (0.5, 0.0, 0.5, 0.5),
        (0.6, 0.0, 0.4, 0.5),
        (0.0, 0.0, 1.1, 1.0),
        (0.0, 0.8, 1.0, 0.2),
        (True, 0.0, 1.0, 1.0),  # type: ignore[arg-type]
        (0.0, 0.0, 1.0),  # type: ignore[arg-type]
    ):
        bad = render_deliverable_preview(quad_path, crop=bad_crop)
        assert bad.ok is False and bad.not_dispatched is True, bad_crop

    pdf = tmp_path / "single_crop.pdf"
    _write_multipage_pdf(pdf, num_pages=3)
    bad_multi = render_deliverable_preview(pdf, pages=[1, 2], crop=(0.0, 0.0, 0.5, 0.5))
    assert bad_multi.ok is False and bad_multi.not_dispatched is True
    bad_all = render_deliverable_preview(pdf, pages="all", crop=(0.0, 0.0, 0.5, 0.5))
    assert bad_all.ok is False and bad_all.not_dispatched is True

    # Single-page PDF crop renders at 200 DPI before cropping and bounding.
    seen_dpi: list[str] = []
    real_which = shutil.which
    monkeypatch.setattr(
        preview_mod.shutil,
        "which",
        lambda name, *a, **kw: (
            "/usr/bin/pdftoppm"
            if name == "pdftoppm"
            else (None if name == "gs" else real_which(name, *a, **kw))
        ),
    )

    def fake_run(
        argv: list[str], *, cwd: Path, env: dict[str, str], timeout_s: float
    ) -> tuple[int, bytes, bytes, bool]:
        del env, timeout_s
        seen_dpi.append(argv[argv.index("-r") + 1])
        prefix = Path(argv[-1])
        _write_png(Path(f"{prefix}.png"), (1700, 2200), color=(30, 180, 90))
        return 0, b"", b"", False

    monkeypatch.setattr(preview_mod, "_run_isolated_subprocess", fake_run)
    cropped_pdf = render_deliverable_preview(pdf, pages=[2], crop=(0.0, 0.0, 0.5, 0.5))
    assert cropped_pdf.ok is True, cropped_pdf.error
    assert seen_dpi == [str(preview_mod.CROP_PREVIEW_DPI)]
    assert _decode_size(cropped_pdf.images[0].data) == (850, 1100)
    assert "@200dpi" in cropped_pdf.summary


def _generate_real_mp4(path: Path, *, duration_s: float = 6.0, with_audio: bool = True) -> None:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    argv = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=640x360:rate=25:duration={duration_s}",
    ]
    if with_audio:
        argv += [
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=44100:duration={duration_s}",
            "-c:a",
            "aac",
            "-ac",
            "2",
        ]
    argv += [
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    subprocess.run(argv, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def test_video_extensions_timestamps_and_ffprobe_metadata_helpers() -> None:
    assert VIDEO_EXTENSIONS == frozenset({".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"})
    assert VIDEO_EXTENSIONS <= SUPPORTED_PREVIEW_EXTENSIONS

    # Timestamp formatting handles minute rollovers cleanly (never T=00:60.0).
    assert preview_mod._format_video_timestamp(0.0) == "T=00:00.0"
    assert preview_mod._format_video_timestamp(1.23) == "T=00:01.2"
    assert preview_mod._format_video_timestamp(59.96) == "T=01:00.0"
    assert preview_mod._format_video_timestamp(65.4) == "T=01:05.4"
    assert preview_mod._format_video_timestamp(-3.0) == "T=00:00.0"

    # Evenly spaced 6-point sampling (5%, 22%, 40%, 58%, 76%, 94%) + short/zero fallbacks.
    assert preview_mod._video_sample_timestamps(10.0) == (0.5, 2.2, 4.0, 5.8, 7.6, 9.4)
    assert preview_mod._video_sample_timestamps(0.0) == (0.0,)
    assert preview_mod._video_sample_timestamps(None) == (0.0,)
    assert preview_mod._video_sample_timestamps(5.0, nb_frames=1) == (0.0,)
    assert len(preview_mod._video_sample_timestamps(0.25)) == 2
    assert len(preview_mod._video_sample_timestamps(0.4)) == 3

    # ffprobe metadata summary: prefers real video stream over attached_pic, formats fractional fps.
    dur, nbf, has_vid, text = preview_mod._summarize_ffprobe(
        {
            "format": {"duration": "12.500"},
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "mjpeg",
                    "width": 500,
                    "height": 500,
                    "disposition": {"attached_pic": 1},
                },
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": 1920,
                    "height": 1080,
                    "avg_frame_rate": "30000/1001",
                    "nb_frames": "375",
                },
                {
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "sample_rate": "48000",
                    "channels": 2,
                },
            ],
        }
    )
    assert dur == pytest.approx(12.5)
    assert nbf == 375
    assert has_vid is True
    assert text == "duration=12.50s, video=h264 1920x1080 29.97fps, audio=aac 48000Hz 2ch"

    # Audio-only container reports has_video=False cleanly.
    _d2, _n2, has_vid2, text2 = preview_mod._summarize_ffprobe(
        {
            "format": {"duration": "3.0"},
            "streams": [
                {"codec_type": "audio", "codec_name": "opus", "sample_rate": "48000", "channels": 1}
            ],
        }
    )
    assert has_vid2 is False
    assert "video=none" in text2
    assert "audio=opus 48000Hz 1ch" in text2


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)
def test_real_video_preview_renders_2x3_timestamped_contact_sheet_and_ffprobe_metadata(
    tmp_path: Path,
) -> None:
    clip = tmp_path / "demo.mp4"
    _generate_real_mp4(clip, duration_s=6.0, with_audio=True)
    before = _snapshot_dir(tmp_path)

    # Default render_deliverable_preview on video produces 1 2x3 6-frame timestamped contact sheet.
    res = render_deliverable_preview(clip)
    assert res.ok is True, res.error
    assert res.renderer == "ffmpeg+ffprobe"
    assert res.total_pages == 6
    assert res.rendered_pages == (1, 2, 3, 4, 5, 6)
    assert len(res.images) == 1
    w, h = _decode_size(res.images[0].data)
    assert w > 0 and h > 0 and max(w, h) <= 1280
    # Verify dark-navy timestamp badge rendered in cell 0 top-left.
    with Image.open(io.BytesIO(base64.b64decode(res.images[0].data))) as pil:
        px = pil.convert("RGB").getpixel((16, 16))
        assert isinstance(px, tuple) and len(px) >= 3
        assert px[0] < 60 and px[1] < 60 and px[2] < 80, f"expected dark badge pixel, got {px}"

    assert "2x3 video contact-sheet" in res.summary
    assert "Stream metadata:" in res.summary
    assert "h264" in res.summary
    assert "640x360" in res.summary
    assert "25fps" in res.summary
    assert "aac" in res.summary
    assert "44100Hz" in res.summary
    assert "2ch" in res.summary
    assert "T=00:00.3" in res.summary
    assert "T=00:05.6" in res.summary

    # Single-frame full-res zoom + native-res crop.
    frame2 = render_deliverable_preview(clip, pages=[2])
    assert frame2.ok is True, frame2.error
    assert len(frame2.images) == 1
    assert _decode_size(frame2.images[0].data) == (640, 360)

    cropped_frame2 = render_deliverable_preview(clip, pages=[2], crop=(0.0, 0.0, 0.5, 0.5))
    assert cropped_frame2.ok is True, cropped_frame2.error
    assert _decode_size(cropped_frame2.images[0].data) == (320, 180)
    assert "crop=[0.00,0.00,0.50,0.50]" in cropped_frame2.summary

    # Contact-sheet crop (pages omitted) works cleanly too.
    cropped_sheet = render_deliverable_preview(clip, crop=(0.0, 0.0, 0.5, 0.5))
    assert cropped_sheet.ok is True, cropped_sheet.error
    assert len(cropped_sheet.images) == 1

    # Out-of-range frame index fails cleanly with not_dispatched=True.
    oor = render_deliverable_preview(clip, pages=[9])
    assert oor.ok is False and oor.not_dispatched is True
    assert "out of range" in (oor.error or "")

    # Source video & workspace directory must be completely untouched.
    assert _snapshot_dir(tmp_path) == before

    # Single-frame / very short clip falls back cleanly to 1 frame at T=00:00.0.
    short_clip = tmp_path / "short.mp4"
    _generate_real_mp4(short_clip, duration_s=0.04, with_audio=False)
    short_res = render_deliverable_preview(short_clip)
    assert short_res.ok is True, short_res.error
    assert short_res.rendered_pages == (1,)
    assert "T=00:00.0" in short_res.summary
    assert "audio=none" in short_res.summary


def test_video_preview_missing_ffmpeg_or_ffprobe_sets_not_dispatched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = tmp_path / "render.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42fake")
    before = _snapshot_dir(tmp_path)
    real_which = shutil.which

    # Missing ffmpeg -> PreviewUnavailableError -> not_dispatched=True.
    monkeypatch.setattr(
        preview_mod.shutil,
        "which",
        lambda name, *a, **kw: None if name == "ffmpeg" else real_which(name, *a, **kw),
    )
    res_no_ffmpeg = render_deliverable_preview(clip)
    assert res_no_ffmpeg.ok is False
    assert res_no_ffmpeg.not_dispatched is True
    assert "ffmpeg" in (res_no_ffmpeg.error or "")

    with pytest.raises(PreviewUnavailableError, match="ffmpeg"):
        preview_mod._render_video_preview(
            clip,
            tmp_root=tmp_path,
            env={},
            deadline=9_999_999_999.0,
            max_edge=1280,
            display_name="render.mp4",
        )

    # Missing ffprobe -> not_dispatched=True.
    monkeypatch.setattr(
        preview_mod.shutil,
        "which",
        lambda name, *a, **kw: None if name == "ffprobe" else real_which(name, *a, **kw),
    )
    res_no_ffprobe = render_deliverable_preview(clip)
    assert res_no_ffprobe.ok is False
    assert res_no_ffprobe.not_dispatched is True
    assert "ffprobe" in (res_no_ffprobe.error or "")

    assert _snapshot_dir(tmp_path) == before


def test_video_preview_timeout_kills_process_group_and_cleans_tempdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = tmp_path / "hang.mkv"
    clip.write_bytes(b"\x1a\x45\xdf\xa3fake-mkv")
    terminated: list[tuple[int, bool]] = []
    created_cwd: list[Path] = []
    popen_kwargs_seen: list[dict[str, Any]] = []
    real_which = shutil.which

    monkeypatch.setattr(
        preview_mod.shutil,
        "which",
        lambda name, *a, **kw: (
            f"/usr/bin/{name}" if name in ("ffmpeg", "ffprobe") else real_which(name, *a, **kw)
        ),
    )

    class HangingProc:
        pid = 515151
        returncode: int | None = None

        def communicate(self, timeout: float | None = None) -> tuple[bytes, bytes]:
            if timeout is not None and timeout <= 2.0 and terminated:
                self.returncode = -9
                return b"", b""
            raise subprocess.TimeoutExpired(cmd="ffprobe", timeout=timeout or 1.0)

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            self.returncode = -9
            return -9

    def fake_popen(argv: list[str], **kwargs: Any) -> HangingProc:
        del argv
        popen_kwargs_seen.append(dict(kwargs))
        created_cwd.append(Path(kwargs["cwd"]))
        return HangingProc()

    def fake_terminate(pid: int, *, force: bool = False) -> bool:
        terminated.append((pid, force))
        return True

    monkeypatch.setattr(preview_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(preview_mod, "terminate_process_tree", fake_terminate)

    result = render_deliverable_preview(clip, timeout_s=0.5)
    assert result.ok is False
    assert "Timed out" in (result.error or "")
    assert (515151, True) in terminated
    assert popen_kwargs_seen
    if preview_mod.is_windows():
        assert "creationflags" in popen_kwargs_seen[0]
    else:
        assert popen_kwargs_seen[0].get("start_new_session") is True
    assert created_cwd and not created_cwd[0].exists()


def test_gen11_preview_edge_bounds_1024_default_vs_1280_contact_sheet_and_crop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.imaging import IMAGE_INGEST_MAX_EDGE, IMAGE_SCREEN_MAX_EDGE

    # 1) bound_preview_image defaults to 1024px (IMAGE_INGEST_MAX_EDGE).
    big_png = tmp_path / "big.png"
    _write_png(big_png, (2400, 1600), color=(30, 120, 200))
    bounded, bw, bh = preview_mod.bound_preview_image(big_png.read_bytes())
    assert bounded.data
    assert max(bw, bh) == IMAGE_INGEST_MAX_EDGE == 1024

    # 2) Single raster preview without crop caps at 1024px, while explicit crop preserves 1280px!
    res_single = render_deliverable_preview(big_png)
    assert res_single.ok is True
    sw, sh = _decode_size(res_single.images[0].data)
    assert max(sw, sh) == IMAGE_INGEST_MAX_EDGE == 1024

    res_crop = render_deliverable_preview(big_png, crop=(0.0, 0.0, 0.75, 0.75))
    assert res_crop.ok is True
    cw, ch = _decode_size(res_crop.images[0].data)
    assert max(cw, ch) == IMAGE_SCREEN_MAX_EDGE == 1280

    # 3) Multi-page 2x3 contact sheet keeps 1280px, while single PDF page uses 1024px.
    pdf = tmp_path / "deck6.pdf"
    _write_multipage_pdf(pdf, num_pages=6)
    real_which = shutil.which
    monkeypatch.setattr(
        preview_mod.shutil,
        "which",
        lambda name, *a, **kw: (
            "/usr/bin/pdftoppm"
            if name == "pdftoppm"
            else (None if name == "gs" else real_which(name, *a, **kw))
        ),
    )

    def fake_run(
        argv: list[str], *, cwd: Path, env: dict[str, str], timeout_s: float
    ) -> tuple[int, bytes, bytes, bool]:
        del env, timeout_s
        prefix = Path(argv[-1])
        if "-singlefile" in argv:
            _write_png(Path(f"{prefix}.png"), (1800, 1200), color=(20, 160, 100))
        else:
            for p in range(1, 7):
                _write_png(Path(f"{prefix}-{p}.png"), (1200, 800), color=(20, 160, 100))
        return 0, b"", b"", False

    monkeypatch.setattr(preview_mod, "_run_isolated_subprocess", fake_run)
    p1 = render_deliverable_preview(pdf, pages=[1])
    assert p1.ok is True
    assert max(_decode_size(p1.images[0].data)) == IMAGE_INGEST_MAX_EDGE == 1024

    sheet = render_deliverable_preview(pdf, pages="all")
    assert sheet.ok is True
    assert max(_decode_size(sheet.images[0].data)) > IMAGE_INGEST_MAX_EDGE
    assert max(_decode_size(sheet.images[0].data)) <= IMAGE_SCREEN_MAX_EDGE == 1280

    # 4) Missing binaries set preview_unavailable=True on PreviewRenderResult.
    real_which = shutil.which
    monkeypatch.setattr(
        preview_mod.shutil,
        "which",
        lambda name, *a, **kw: (
            None if name in ("pdftoppm", "gs", "ffmpeg", "ffprobe") else real_which(name, *a, **kw)
        ),
    )
    monkeypatch.setattr(preview_mod, "_find_soffice", lambda: None)
    no_pdf = render_deliverable_preview(pdf)
    assert no_pdf.preview_unavailable is True
    pptx = tmp_path / "deck.pptx"
    pptx.write_bytes(b"PK\x03\x04")
    no_office = render_deliverable_preview(pptx)
    assert no_office.preview_unavailable is True
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42fake")
    no_vid = render_deliverable_preview(clip)
    assert no_vid.preview_unavailable is True
