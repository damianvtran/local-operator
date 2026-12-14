"""Unit and real-path tests for ``local_operator.harness.verifier_tools``."""

from __future__ import annotations

import asyncio
import shutil
import time
from pathlib import Path

import pytest
from PIL import Image
from pypdf import PdfWriter

from local_operator.harness import verifier_tools as tools_mod
from local_operator.harness.types import ImageContent, TextContent, ToolContext
from local_operator.harness.verifier import NOT_DISPATCHED_DETAIL, counted_host_tools
from local_operator.harness.verifier_evidence import VerifierEvidence, assess_completion
from local_operator.harness.verifier_tools import (
    build_local_verifier_inspector,
    obvious_write,
)


def _write_png(path: Path, size: tuple[int, int] = (320, 200)) -> None:
    Image.new("RGB", size, (45, 130, 210)).save(path, format="PNG")


def _write_pdf(path: Path, pages: int = 2) -> None:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=612, height=792)
    with path.open("wb") as handle:
        writer.write(handle)


def test_obvious_write_allows_reads_and_blocks_writes() -> None:
    assert obvious_write("cat report.txt") is False
    assert obvious_write("python3 -c \"open('a.xlsx','rb').read()\"") is False
    assert obvious_write("awk '$3 > 5' data.csv") is False
    assert obvious_write("git log -n 5 --oneline 2>&1") is False

    assert obvious_write("echo hacked > report.txt") is True
    assert obvious_write("soffice --headless --convert-to pdf deck.pptx") is True
    assert obvious_write("rm -f temp.txt") is True
    assert obvious_write("git push origin main") is True
    assert obvious_write("python3 -c \"open('a.txt', 'w').write('x')\"") is True


@pytest.mark.asyncio
async def test_inspect_target_argument_validation_and_write_refusal(tmp_path: Path) -> None:
    inspector = build_local_verifier_inspector(cwd=tmp_path)
    ctx = ToolContext(cwd=str(tmp_path))

    # Zero modes or multiple mutually exclusive modes rejected without charging budget.
    for bad_args in (
        {},
        {"command": "ls", "image_path": "a.png"},
        {"command": "ls", "render_preview": "a.pdf"},
        {"image_path": "a.png", "render_preview": "a.pdf"},
        {"image_path": "a.png", "timeout_s": 5},
        {"image_path": "a.png", "pages": [1]},
        {"render_preview": "a.pdf", "timeout_s": 5},
        {"command": "ls", "pages": [1]},
        {"render_preview": "a.pdf", "pages": []},
        {"render_preview": "a.pdf", "pages": [0]},
        {"render_preview": "a.pdf", "pages": [True]},
        {"render_preview": "a.pdf", "pages": list(range(1, 26))},
        {"render_preview": "a.pdf", "pages": "some"},
        {"render_preview": "a.pdf", "pages": [1, 2], "crop": [0.0, 0.0, 0.5, 0.5]},
        {"render_preview": "a.pdf", "pages": "all", "crop": [0.0, 0.0, 0.5, 0.5]},
        {"image_path": "a.png", "crop": [0.5, 0.0, 0.2, 1.0]},
        {"command": "ls", "crop": [0.0, 0.0, 0.5, 0.5]},
        {"browser_inspect": "list", "timeout_s": 5},
        {"browser_inspect": "list", "pages": [1]},
        {"browser_inspect": "list", "crop": [0.0, 0.0, 0.5, 0.5]},
        {"browser_inspect": "   "},
        {"command": "ls", "browser_inspect": "list"},
        {"command": "ls", "unknown_arg": 1},
        {"command": "   "},
        {"command": "ls", "timeout_s": 0},
        {"command": "ls", "timeout_s": 31},
        {"command": "ls", "timeout_s": True},
    ):
        res = await inspector.execute("c-bad", bad_args, None, None, ctx)
        assert res.is_error is True, bad_args
        assert res.details and res.details.get(NOT_DISPATCHED_DETAIL) is True, bad_args

    # Write-like command refused without charging budget and suggests render_preview.
    refused = await inspector.execute(
        "c-write", {"command": "soffice --headless --convert-to pdf deck.pptx"}, None, None, ctx
    )
    assert refused.is_error is True
    assert refused.details and refused.details.get(NOT_DISPATCHED_DETAIL) is True
    assert "render_preview" in refused.text

    # Expired deadline returns not-dispatched error.
    expired_tool = build_local_verifier_inspector(cwd=tmp_path, deadline=time.monotonic() - 1.0)
    late = await expired_tool.execute("c-late", {"command": "ls"}, None, None, ctx)
    assert late.is_error is True
    assert late.details and late.details.get(NOT_DISPATCHED_DETAIL) is True


@pytest.mark.asyncio
async def test_inspect_target_command_image_and_render_preview_with_typed_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "metrics.txt").write_text("revenue=1250\n", encoding="utf-8")
    _write_png(tmp_path / "chart.png", (640, 480))
    _write_pdf(tmp_path / "deliverable.pdf", pages=2)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-verifier-secret-123")

    evidence = VerifierEvidence(required_modalities=frozenset({"image"}))
    inspector = build_local_verifier_inspector(
        cwd=tmp_path,
        excluded_env_names=frozenset({"OPENAI_API_KEY"}),
        secrets=("sk-openai-verifier-secret-123",),
    )
    wrapped, used = counted_host_tools(
        [inspector],
        limit=3,
        on_call=lambda _n: None,
        on_exhausted=lambda: None,
        on_result=evidence.record_result,
    )
    tool = wrapped[0]
    ctx = ToolContext(cwd=str(tmp_path))

    # 1) Read-only shell command.
    cmd_res = await tool.execute(
        "c1",
        {"command": "cat metrics.txt; printf 'API=%s' \"${OPENAI_API_KEY:-NONE}\""},
        None,
        None,
        ctx,
    )
    assert cmd_res.is_error is False
    assert used() == 1
    assert "revenue=1250" in cmd_res.text
    assert "API=NONE" in cmd_res.text
    assert "sk-openai-verifier-secret-123" not in cmd_res.text
    assert evidence.registry["inspection-1"].modality == "text"

    # 2) Direct image_path inspection.
    img_res = await tool.execute("c2", {"image_path": "chart.png"}, None, None, ctx)
    assert img_res.is_error is False
    assert used() == 2
    assert any(isinstance(block, ImageContent) for block in img_res.content)
    assert evidence.registry["inspection-2"].modality == "image"

    # 3) render_preview on PDF (or PNG fallback if neither pdftoppm nor gs installed).
    preview_target = (
        "deliverable.pdf" if (shutil.which("pdftoppm") or shutil.which("gs")) else "chart.png"
    )
    preview_args = (
        {"render_preview": preview_target, "pages": [1, 2]}
        if preview_target.endswith(".pdf")
        else {"render_preview": preview_target}
    )
    prev_res = await tool.execute("c3", preview_args, None, None, ctx)
    assert prev_res.is_error is False, prev_res.text
    assert used() == 3
    text_blocks = [b for b in prev_res.content if isinstance(b, TextContent)]
    image_blocks = [b for b in prev_res.content if isinstance(b, ImageContent)]
    assert text_blocks and image_blocks
    if preview_target.endswith(".pdf"):
        assert len(image_blocks) == 2
    # Registered image Evidence IDs can be cited directly in assess_completion.
    image_ids = [ref for ref, item in evidence.registry.items() if item.modality == "image"]
    assert len(image_ids) >= 2

    import json

    verdict_json = json.dumps(
        {
            "requirements": [
                {
                    "requirement": "metrics.txt has revenue=1250",
                    "status": "MET",
                    "modality": "text",
                    "evidence_ids": ["inspection-1"],
                    "findings": "Observed revenue=1250.",
                },
                {
                    "requirement": "Visual deliverable renders cleanly",
                    "status": "MET",
                    "modality": "image",
                    "evidence_ids": [image_ids[-1]],
                    "findings": "Inspected rendered preview image.",
                },
            ]
        }
    )
    status, findings = assess_completion(verdict_json, evidence)
    assert status == "PASS", findings


@pytest.mark.asyncio
async def test_inspect_target_accepts_explicit_none_optional_args_and_offloads_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "metrics.txt").write_text("ok=1\n", encoding="utf-8")
    _write_png(tmp_path / "chart.png", (320, 200))

    to_thread_calls: list[str] = []
    real_to_thread = asyncio.to_thread

    async def tracking_to_thread(func, *args, **kwargs):  # type: ignore[no-untyped-def]
        to_thread_calls.append(getattr(func, "__name__", str(func)))
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(tools_mod.asyncio, "to_thread", tracking_to_thread)

    tool = build_local_verifier_inspector(cwd=tmp_path)
    ctx = ToolContext(cwd=str(tmp_path))

    # Explicit None on unused optional args must behave identically to omitting them.
    img_res = await tool.execute(
        "n1",
        {"image_path": "chart.png", "timeout_s": None, "pages": None},
        None,
        None,
        ctx,
    )
    assert img_res.is_error is False, img_res.text
    assert "_load_bounded_image" in to_thread_calls

    cmd_res = await tool.execute(
        "n2",
        {"command": "cat metrics.txt", "timeout_s": None, "pages": None},
        None,
        None,
        ctx,
    )
    assert cmd_res.is_error is False, cmd_res.text
    assert "ok=1" in cmd_res.text

    prev_res = await tool.execute(
        "n3",
        {"render_preview": "chart.png", "timeout_s": None, "pages": None},
        None,
        None,
        ctx,
    )
    assert prev_res.is_error is False, prev_res.text


@pytest.mark.asyncio
async def test_windows_shell_resolution_and_cross_platform_termination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools_mod, "is_windows", lambda: True)
    monkeypatch.setattr(tools_mod.shutil, "which", lambda _name: None)

    # 1) When no bash exists on Windows, return clean not-dispatched refusal (no FileNotFoundError).
    monkeypatch.delenv("ProgramFiles", raising=False)
    monkeypatch.delenv("ProgramFiles(x86)", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    assert tools_mod._resolve_inspect_shell() is None

    tool = build_local_verifier_inspector(cwd=tmp_path)
    res = await tool.execute("w1", {"command": "ls"}, None, None, ToolContext(cwd=str(tmp_path)))
    assert res.is_error is True
    assert res.details and res.details.get(NOT_DISPATCHED_DETAIL) is True
    assert "Git for Windows" in res.text

    # 2) Resolves Git for Windows bash.exe from ProgramFiles when installed.
    git_bash = tmp_path / "Git" / "bin" / "bash.exe"
    git_bash.parent.mkdir(parents=True)
    git_bash.write_text("", encoding="utf-8")
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    assert tools_mod._resolve_inspect_shell() == str(git_bash)

    # 3) _terminate_process_group delegates to cross-platform terminate_process_tree.
    killed: list[tuple[int, bool]] = []
    monkeypatch.setattr(
        tools_mod,
        "terminate_process_tree",
        lambda pid, *, force=False: killed.append((pid, force)) or True,
    )
    tools_mod._terminate_process_group(12345)
    assert killed == [(12345, True)]


@pytest.mark.asyncio
async def test_inspect_target_head_tail_20k_truncation_crop_contact_sheet_and_browser_fallback(
    tmp_path: Path,
) -> None:
    import base64
    import io
    import socket

    # 1) Head+tail 20,000-char truncation preserves first 14,000 + last 6,000 chars.
    assert tools_mod.INSPECT_OUTPUT_CHARS == 20_000
    assert tools_mod.INSPECT_OUTPUT_HEAD_CHARS == 14_000
    assert tools_mod.INSPECT_OUTPUT_TAIL_CHARS == 6_000
    big_text = "HEAD_MARKER_" + ("A" * 15_000) + ("M" * 10_000) + ("Z" * 5_500) + "_TAIL_MARKER"
    truncated = tools_mod.truncate_inspect_output(big_text)
    assert truncated.startswith("HEAD_MARKER_")
    assert truncated.endswith("_TAIL_MARKER")
    assert "omitted" in truncated
    assert "showing first 14000 + last 6000" in truncated

    # Real command output truncation preserves tail marker.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        dead_port = int(sock.getsockname()[1])

    inspector = build_local_verifier_inspector(cwd=tmp_path, cdp_ports=(dead_port,))
    wrapped, used = counted_host_tools(
        [inspector],
        limit=4,
        on_call=lambda _n: None,
        on_exhausted=lambda: None,
    )
    tool = wrapped[0]
    ctx = ToolContext(cwd=str(tmp_path))

    cmd_res = await tool.execute(
        "t-trunc",
        {"command": ("python3 -c \"print('HEAD_START_' + 'x'*25000 + '_TAIL_SUMMARY_OK')\"")},
        None,
        None,
        ctx,
    )
    assert cmd_res.is_error is False
    assert used() == 1
    assert "HEAD_START_" in cmd_res.text
    assert "_TAIL_SUMMARY_OK" in cmd_res.text
    assert "omitted" in cmd_res.text

    # 2) image_path + crop crops native pixels before downscaling.
    wide = Image.new("RGB", (2000, 1000), (10, 20, 30))
    wide.paste(Image.new("RGB", (1000, 500), (240, 240, 20)), (1000, 500))
    wide.save(tmp_path / "wide.png", format="PNG")
    crop_res = await tool.execute(
        "t-crop",
        {"image_path": "wide.png", "crop": [0.5, 0.5, 1.0, 1.0]},
        None,
        None,
        ctx,
    )
    assert crop_res.is_error is False, crop_res.text
    assert used() == 2
    img_block = next(b for b in crop_res.content if isinstance(b, ImageContent))
    with Image.open(io.BytesIO(base64.b64decode(img_block.data))) as cropped:
        assert cropped.size == (1000, 500)

    # 3) browser_inspect fails gracefully with NOT_DISPATCHED_DETAIL when no CDP port is open,
    #    so command budget is NOT charged!
    browser_res = await tool.execute("t-cdp", {"browser_inspect": "list"}, None, None, ctx)
    assert browser_res.is_error is True
    assert browser_res.details and browser_res.details.get(NOT_DISPATCHED_DETAIL) is True
    assert used() == 2  # NOT charged!

    # 4) render_preview with pages="all" on a 7-page PDF packs into 2 contact-sheet grids.
    if shutil.which("pdftoppm") or shutil.which("gs"):
        _write_pdf(tmp_path / "deck7.pdf", pages=7)
        sheet_res = await tool.execute(
            "t-sheet",
            {"render_preview": "deck7.pdf", "pages": "all"},
            None,
            None,
            ctx,
        )
        assert sheet_res.is_error is False, sheet_res.text
        assert used() == 3
        imgs = [b for b in sheet_res.content if isinstance(b, ImageContent)]
        assert len(imgs) == 2  # 7 pages -> 2 2x3 grids (P1-P6 + P7)


@pytest.mark.asyncio
async def test_inspect_target_video_render_preview_and_missing_ffmpeg_not_dispatched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import subprocess

    from local_operator.harness import verifier_preview as preview_mod

    inspector = build_local_verifier_inspector(cwd=tmp_path)
    assert ".mp4" in inspector.description
    assert "ffprobe" in inspector.description
    render_desc = inspector.parameters["properties"]["render_preview"]["description"]
    assert ".mp4" in render_desc

    evidence = VerifierEvidence(required_modalities=frozenset({"image"}))
    wrapped, used = counted_host_tools(
        [inspector],
        limit=3,
        on_call=lambda _n: None,
        on_exhausted=lambda: None,
        on_result=evidence.record_result,
    )
    tool = wrapped[0]
    ctx = ToolContext(cwd=str(tmp_path))

    clip = tmp_path / "timeline_export.mp4"
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")

    if ffmpeg_bin and ffprobe_bin:
        subprocess.run(
            [
                ffmpeg_bin,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=640x360:rate=25:duration=4",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(clip),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        vid_res = await tool.execute(
            "v-ok", {"render_preview": "timeline_export.mp4"}, None, None, ctx
        )
        assert vid_res.is_error is False, vid_res.text
        assert used() == 1
        assert "Stream metadata:" in vid_res.text
        assert "640x360" in vid_res.text
        assert "T=00:" in vid_res.text
        imgs = [b for b in vid_res.content if isinstance(b, ImageContent)]
        assert len(imgs) == 1
        img_ids = [ref for ref, item in evidence.registry.items() if item.modality == "image"]
        assert len(img_ids) == 1
        verdict_json = json.dumps(
            {
                "requirements": [
                    {
                        "requirement": "Exported MP4 renders 640x360 frames across duration",
                        "status": "MET",
                        "modality": "image",
                        "evidence_ids": [img_ids[0]],
                        "findings": "Observed 2x3 contact sheet and ffprobe metadata.",
                    }
                ]
            }
        )
        status, findings = assess_completion(verdict_json, evidence)
        assert status == "PASS", findings
    else:
        clip.write_bytes(b"\x00\x00\x00\x18ftypmp42fake")

    before_used = used()
    real_which = shutil.which
    monkeypatch.setattr(
        preview_mod.shutil,
        "which",
        lambda name, *a, **kw: None if name == "ffmpeg" else real_which(name, *a, **kw),
    )
    missing_res = await tool.execute(
        "v-miss", {"render_preview": "timeline_export.mp4"}, None, None, ctx
    )
    assert missing_res.is_error is True
    assert missing_res.details and missing_res.details.get(NOT_DISPATCHED_DETAIL) is True
    assert "ffmpeg" in missing_res.text
    assert used() == before_used  # Missing ffmpeg never wastes a counted command slot!
