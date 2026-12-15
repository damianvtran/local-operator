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
    inspect_command_write_reason,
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


@pytest.mark.parametrize(
    "command",
    [
        # False-positive regression cases that legacy raw-regex obvious_write refused:
        "cat report_2026_yyyy-mm-dd.csv",
        "grep -n 'install\\|patch\\|cp' README.md",
        "python3 -c \"s = 'hello'; print(s.replace('l', 'x'))\"",
        'python3 -c "import datetime; print(datetime.datetime.now().replace(hour=0))"',
        "python3 -c \"d = {'a': 1}; print('yyyy-mm-dd', 'install', 'patch', 'cp', 'rm')\"",
        "python3 -c \"for ln in ['a', 'b']: cp = ln; dd = cp; print(dd)\"",
        'python3 -c "def f(x: int) -> bool: return x >= 2 and x <= 10"',
        "python3 -c \"open('a.csv').read(); open('b.xlsx', 'rb'); open('c.txt', mode='rt')\"",
        "python3 -c \"from pathlib import Path; p = Path('a.txt'); p.read_text(); p.open('r')\"",
        (
            "python3 -c \"import zipfile; zf = zipfile.ZipFile('a.docx'); "
            'print([zf.open(n).read() for n in zf.namelist()])"'
        ),
        (
            "python3 -c \"import tarfile; tf = tarfile.open('a.tar.gz', 'r:gz'); "
            'print(tf.getnames())"'
        ),
        (
            "python3 -c \"import sqlite3; con = sqlite3.connect('a.db'); "
            "cur = con.cursor(); cur.execute('SELECT * FROM items'); "
            "cur.execute('PRAGMA table_info(items)'); "
            "tbl = 'items'; cur.execute(f'SELECT count(*) FROM {tbl}')\""
        ),
        (
            "python3 -c \"import io, json, sys; sys.stdout.write(json.dumps({'ok': True})); "
            "b = io.StringIO(); b.write('hi')\""
        ),
        # Quoted heredoc with >=, ->, <tag>, yyyy-mm-dd, for ln in, str.replace, literal $(...):
        (
            "python3 - <<'PY'\n"
            "import json\n"
            "rows = ['2026-01-01', 'yyyy-mm-dd']\n"
            "def check(x: int) -> bool:\n"
            "    return x >= 1 and x <= 9\n"
            "for ln in rows:\n"
            "    tag = '<row>' + ln.replace('-', '/') + '</row>'\n"
            "    literal_shell = '$(rm -rf /)'\n"
            "    print(json.dumps({'tag': tag, 'ok': check(2), 'lit': literal_shell}))\n"
            "PY"
        ),
        "python3 - <<-\"PY\"\n\tfor ln in range(3):\n\t    if ln >= 1: print('ok ->', ln)\n\tPY",
        "python3 <<\\PY\nprint('yyyy-mm-dd >= 0')\nPY",
        "python3 - <<'PY' | head -n 5\nprint('a -> b')\nPY",
        # Safe read-only shell commands & benign redirects:
        "cat data.csv < /dev/null 2>/dev/null",
        "git log -n 5 --oneline &>/dev/null",
        "git -C repo status && git branch --show-current && git tag -l",
        "awk '$3 > 5' data.csv",
        "find . -name '*.csv' -exec wc -l {} +",
        "tar -tf archive.tar.gz",
        "unzip -l archive.zip",
        "sqlite3 app.db 'SELECT count(*) FROM items'",
        "curl -s http://127.0.0.1:8000/health",
        "curl -XGET http://127.0.0.1/health",
        "curl -sSXGET http://127.0.0.1/health",
        "curl --request=GET http://127.0.0.1/health",
        'curl -X HEAD -H "Accept: application/json" http://127.0.0.1/health',
        "wget -qO- http://127.0.0.1:8000/health",
        # Round-1 remediation read-only false-positive regression cases:
        "python3 -c \"import pdfplumber; pdf = pdfplumber.open('report.pdf'); print(pdf.pages)\"",
        "python3 -c \"import fitz; doc = fitz.open('report.pdf'); print(doc.page_count)\"",
        "python3 -c \"import wave; w = wave.open('out.wav', 'rb'); print(w.getframerate())\"",
        "python3 -c \"from PIL import Image as Img; im = Img.open('chart.png'); print(im.size)\"",
        (
            'python3 -c "import zipfile; '
            "print(zipfile.ZipFile('a.docx').open('word/document.xml').read())\""
        ),
        "python3 -c \"from tarfile import TarFile; print(TarFile.open('a.tar', 'r').getnames())\"",
        "python3 -c \"df['col'].str.extract(r'(\\\\d+)'); df['col'].str.extractall(r'(\\\\d+)')\"",
        (
            "python3 -c \"df.rename(columns={'a': 'A'}); "
            "df.rename(index={0: 'x'}); df.rename({'a': 'A'}, axis=1)\""
        ),
        "python3 -c \"import os.path; print(os.path.exists('a'))\"",
        'python3 -c "import platform; print(platform.system())"',
        "python3 -c \"import re; p = re.compile(r'foo$'); print(p.search('foo'))\"",
        (
            'python3 -c "import gzip, bz2, lzma; '
            "gzip.GzipFile('a.gz', 'rb'); bz2.BZ2File('a.bz2', 'r'); lzma.LZMAFile('a.xz')\""
        ),
        "python3 -c \"tbl = 'items'; cur.execute(f'PRAGMA table_info({tbl})')\"",
        "python3 -Wignore::DeprecationWarning - <<'PY'\nprint(1 + 1)\nPY",
        "python3 -m json.tool in.json",
        "python3 -m pip list",
        "python3 -m zipfile -l archive.zip",
        'echo "$((1 + 2))"',
        "printf 'API=%s' \"${OPENAI_API_KEY:-NONE}\"",
        "bash +e -c 'echo ok'",
        "sed -e'/info/p' -n file.txt",
        "sed -ne'/info/p' file.txt",
        "gawk -e '1' -e '{print $1}' file.txt",
        "git -c color.ui=never diff --stat",
        # Gen 12 safe constant-string public-attr getattr & read-only subprocess allowlist:
        "python3 -c \"print(getattr(cell, 'value', None))\"",
        "python3 -c \"k = 'alignment'; print(getattr(p, k))\"",
        "python3 -c \"print(getattr(shape, 'text' + '_frame', None))\"",
        "python3 -c \"import subprocess; subprocess.run(['ls'])\"",
        (
            'python3 -c "import subprocess; '
            "subprocess.run(['ls', '-la'], capture_output=True, text=True)\""
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['pdftotext', str(p), '-'], stderr=subprocess.DEVNULL)\""
        ),
        (
            'python3 -c "from subprocess import check_output, DEVNULL; '
            "check_output(['antiword', path], stderr=DEVNULL)\""
        ),
        (
            'python3 -c "import subprocess as sp; '
            "sp.run(['pdftotext', '-layout', str(p), '-'], "
            'stdout=sp.PIPE, stderr=sp.STDOUT, shell=False)"'
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['tesseract', str(img), 'stdout', '--psm', '6'])\""
        ),
        "python3 -c \"import subprocess; subprocess.check_output(['unzip', '-l', str(z)])\"",
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['unzip', '-p', 'deck.pptx', 'word/document.xml'])\""
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['unzip', '-p', f'./{z}', 'word/document.xml'])\""
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['unzip', '-Z1', str(z), 'word/document.xml'])\""
        ),
        "python3 -c \"import subprocess; subprocess.check_output(['unzip', '-Z', str(z)])\"",
        "python3 -c \"import subprocess; subprocess.check_output(['tar', '-tf', str(t)])\"",
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['tar', '-xOf', str(t), 'file.txt'])\""
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output("
            "['tar', '--extract', '--to-stdout', '-f', str(t), 'file.txt'])\""
        ),
        "python3 -c \"import subprocess; subprocess.check_output(['git', 'status', '--short'])\"",
        "python3 -c \"import subprocess; subprocess.check_output(['git', 'diff', '--', str(p)])\"",
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['find', '.', '-name', pat, '-type', 'f'])\""
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['exiftool', '-json', '-G', '--', str(img)])\""
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['exiftool', '-json', '-G', 'img.jpg'])\""
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['ffprobe', '-v', 'quiet', '-print_format', 'json', "
            "'-show_format', '-show_streams', '-of', 'json', '-i', str(v)])\""
        ),
        "python3 -c \"import subprocess; subprocess.check_output(['ffprobe', '-i', 'video.mp4'])\"",
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['ffprobe', '-v', 'quiet', '--', str(v)])\""
        ),
        "python3 -c \"import subprocess; subprocess.check_output(['tar', 'tf', str(t)])\"",
        "python3 -c \"import subprocess; subprocess.check_output(['tar', 'tzf', str(t)])\"",
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['tar', 'xOf', str(t), 'file.txt'])\""
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['tesseract', '--psm', '6', str(img), 'stdout'])\""
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['pdftotext', '-f', '1', '-l', '2', '-layout', str(p), '-'])\""
        ),
        "python3 -c \"import subprocess; subprocess.check_output(['unzip', '-v', str(z)])\"",
        "python3 -c \"import subprocess; subprocess.check_output(['unzip', '-tq', str(z)])\"",
        "python3 -c \"import subprocess; subprocess.check_output(['pdfinfo', str(p)])\"",
        "python3 -c \"import subprocess; subprocess.check_output(['pdffonts', str(p)])\"",
        "python3 -c \"import subprocess; subprocess.check_output(['catdoc', str(p)])\"",
        "python3 -c \"import subprocess; subprocess.check_output(['xls2csv', str(p)])\"",
        "python3 -c \"import subprocess; subprocess.check_output(['mediainfo', str(v)])\"",
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['file', '--brief', '--', str(p)])\""
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['file', '--brief', 'sample.txt'])\""
        ),
        "python3 -c \"import subprocess; subprocess.check_output(['strings', '-n', '6', str(p)])\"",
        "python3 -c \"import subprocess; subprocess.check_output(['stat', str(p)])\"",
        "python3 -c \"import subprocess; subprocess.check_output(['wc', '-l', str(p)])\"",
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['dpkg-query', '-W', 'python3'])\""
        ),
        "python3 -c \"import subprocess; subprocess.check_output(['fc-list', ':', 'family'])\"",
        (
            "python3 -c \"import subprocess; cmd = ('ls', '-la'); "
            'subprocess.run(cmd, stdout=subprocess.PIPE)"'
        ),
        (
            "python3 -c \"import subprocess; cmd = ('pdftotext', str(p), '-'); "
            'subprocess.check_output(cmd)"'
        ),
        "python3 -c \"import subprocess; subprocess.run(['/usr/bin/ls', '-la'])\"",
    ],
)
def test_gen11_ast_sandbox_allows_readonly_heredocs_and_false_positive_patterns(
    command: str,
) -> None:
    reason = inspect_command_write_reason(command)
    assert reason is None, (command, reason)
    assert obvious_write(command) is False


@pytest.mark.parametrize(
    ("command", "reason_hint"),
    [
        # File open writes, non-literal modes, starred args, aliased open:
        ("python3 -c \"open('out.txt', 'w')\"", "mode"),
        ("python3 -c \"open('out.txt', 'a')\"", "mode"),
        ("python3 -c \"open('out.txt', 'x')\"", "mode"),
        ("python3 -c \"open('out.txt', 'r+')\"", "mode"),
        ("python3 -c \"open('out.txt', mode='wb')\"", "mode"),
        ("python3 -c \"m = 'w'; open('out.txt', m)\"", "non-literal"),
        ("python3 -c \"open('out.txt', 'r' + '+')\"", "non-literal"),
        ("python3 -c \"args = ('out.txt', 'w'); open(*args)\"", "starred"),
        ("python3 -c \"kw = {'mode': 'w'}; open('out.txt', **kw)\"", "starred"),
        ("python3 -c \"fn = open; fn('out.txt', 'w')\"", "mode"),
        ("python3 -c \"import io; io.open('out.txt', 'w')\"", "mode"),
        ("python3 -c \"import codecs; codecs.open('out.txt', 'w')\"", "mode"),
        ("python3 -c \"import zipfile; zipfile.ZipFile('a.zip', 'w')\"", "mode"),
        ("python3 -c \"import tarfile; tarfile.open('a.tar', 'w:gz')\"", "mode"),
        ("python3 -c \"from pathlib import Path; Path('a.txt').open('w')\"", "mode"),
        ("python3 -c \"from pathlib import Path; m = 'w'; Path('a.txt').open(m)\"", "non-literal"),
        # Mutating Path / os / shutil / document / dataframe / stream methods:
        ("python3 -c \"from pathlib import Path; Path('a').write_text('x')\"", "write_text"),
        ("python3 -c \"from pathlib import Path; Path('a').write_bytes(b'x')\"", "write_bytes"),
        ("python3 -c \"from pathlib import Path; Path('a').unlink()\"", "unlink"),
        ("python3 -c \"from pathlib import Path; Path('a').mkdir()\"", "mkdir"),
        ("python3 -c \"from pathlib import Path; Path('a').touch()\"", "touch"),
        ("python3 -c \"from pathlib import Path; Path('a').rename('b')\"", "rename"),
        ("python3 -c \"from pathlib import Path; Path('a').replace('b')\"", "replace"),
        ("python3 -c \"from pathlib import Path; p = Path('a'); p.replace('b')\"", "replace"),
        ("python3 -c \"import os; os.replace('a', 'b')\"", "replace"),
        ("python3 -c \"from os import replace; replace('a', 'b')\"", "replace"),
        ("python3 -c \"import os; os.remove('a')\"", "remove"),
        ("python3 -c \"import posix; posix.unlink('a')\"", "unlink"),
        ("python3 -c \"import os; os.system('id')\"", "system"),
        ("python3 -c \"import os; os.environ['X'] = '1'\"", "environ"),
        ("python3 -c \"import shutil; shutil.rmtree('d')\"", "rmtree"),
        ("python3 -c \"import shutil; shutil.copy('a', 'b')\"", "copy"),
        ("python3 -c \"wb.save('out.xlsx')\"", "save"),
        ("python3 -c \"plt.savefig('out.png')\"", "savefig"),
        ("python3 -c \"df.to_csv('out.csv')\"", "to_csv"),
        ("python3 -c \"df.to_excel('out.xlsx')\"", "to_excel"),
        ("python3 -c \"df.to_json('out.json')\"", "to_json"),
        ("python3 -c \"df.to_parquet('out.parquet')\"", "to_parquet"),
        ("python3 -c \"df.to_sql('t', con)\"", "to_sql"),
        ('python3 -c "con.commit()"', "commit"),
        ("python3 -c \"f.write('x')\"", "write"),
        ('python3 -c "json.dump({}, f)"', "dump"),
        # Disallowed modules, dynamic code, reflection sandbox escapes:
        ("python3 -c \"import subprocess; subprocess.run(['rm', '-rf', '/'])\"", "subprocess"),
        ('python3 -c "import ctypes"', "ctypes"),
        ('python3 -c "import pty"', "pty"),
        ('python3 -c "import multiprocessing"', "multiprocessing"),
        ("python3 -c \"import importlib; importlib.import_module('os')\"", "importlib"),
        ('python3 -c "import builtins"', "builtins"),
        ("python3 -c \"exec('import os')\"", "exec"),
        ("python3 -c \"eval('1+1')\"", "eval"),
        ("python3 -c \"compile('1', '<x>', 'eval')\"", "compile"),
        ("python3 -c \"__import__('os').remove('a')\"", "__import__"),
        ("python3 -c \"import os; getattr(os, 'remove')('a')\"", "getattr"),
        ("python3 -c \"setattr(x, 'a', 1)\"", "setattr"),
        ("python3 -c \"delattr(x, 'a')\"", "delattr"),
        ("python3 -c \"globals()['__builtins__']\"", "globals"),
        ('python3 -c "().__class__.__bases__[0].__subclasses__()"', "__subclasses__"),
        # Network mutators:
        ("python3 -c \"import requests; requests.post('http://127.0.0.1/api')\"", "post"),
        ("python3 -c \"import requests; requests.delete('http://127.0.0.1/api')\"", "delete"),
        (
            "python3 -c \"import urllib.request; urllib.request.urlretrieve('http://x', 'a')\"",
            "urlretrieve",
        ),
        (
            "python3 -c \"import urllib.request; urllib.request.urlopen('http://x', data=b'1')\"",
            "POST",
        ),
        # SQL write keywords & dynamic SQL:
        ("python3 -c \"cur.execute('INSERT INTO t VALUES (1)')\"", "INSERT"),
        ("python3 -c \"cur.execute('UPDATE t SET a = 1')\"", "UPDATE"),
        ("python3 -c \"cur.execute('DELETE FROM t')\"", "DELETE"),
        ("python3 -c \"cur.execute('DROP TABLE t')\"", "DROP"),
        ("python3 -c \"cur.execute('ALTER TABLE t ADD c INT')\"", "ALTER"),
        ("python3 -c \"cur.execute('CREATE TABLE t (x INT)')\"", "CREATE"),
        ("python3 -c \"cur.execute('REPLACE INTO t VALUES (1)')\"", "REPLACE"),
        ('python3 -c "cur.execute(\\"ATTACH DATABASE \'x.db\' AS x\\")"', "ATTACH"),
        ("python3 -c \"cur.execute('VACUUM')\"", "VACUUM"),
        ("python3 -c \"cur.execute('PRAGMA user_version = 9')\"", "PRAGMA"),
        ("python3 -c \"cur.execute('SELECT 1; DROP TABLE t')\"", "DROP"),
        ("python3 -c \"cur.executescript('DROP TABLE t')\"", "DROP"),
        ("python3 -c \"cur.execute(f'{verb} FROM t')\"", "dynamic SQL"),
        ('python3 -c "cur.execute(get_query())"', "non-literal SQL"),
        ("sqlite3 app.db 'DELETE FROM items'", "DELETE"),
        # Python SyntaxError fail-closed (with line number):
        ("python3 - <<'PY'\nx = 1\ny = (\nPY", "line 2"),
        # Unquoted heredoc command substitution (even inside single quotes!):
        ("python3 - <<PY\nprint('$(touch pwn)')\nPY", "unquoted heredoc"),
        ("python3 - <<PY\nprint('`id`')\nPY", "unquoted heredoc"),
        ("cat <<EOF\n'$(rm -rf /)'\nEOF", "unquoted heredoc"),
        # Unterminated heredoc:
        ("python3 - <<'PY'\nprint(1)\n", "unterminated heredoc"),
        # Non-python heredoc redirect, bash heredoc, pipe to tee, here-string, piped stdin:
        ("cat <<'EOF' > out.txt\nhi\nEOF", "redirection"),
        ("bash <<'SH'\nrm -f a\nSH", "rm"),
        ("python3 - <<'PY' | tee out.txt\nprint(1)\nPY", "tee"),
        ("python3 <<< \"open('a.txt', 'w')\"", "mode"),
        ("echo \"open('a.txt', 'w')\" | python3", "piping"),
        ("echo 'rm -f a' | sh", "piping"),
        # Command-position wrappers & shell operators:
        ("env FOO=1 rm -f a", "rm"),
        ("timeout 5 mv a b", "mv"),
        ("nice -n 5 cp a b", "cp"),
        ("sudo touch a", "touch"),
        ("find . -name '*.txt' | xargs rm", "rm"),
        ("find . -name '*.txt' -exec rm {} +", "rm"),
        ("if true; then rm a; fi", "rm"),
        ("(rm a)", "rm"),
        ("echo hi >| out.txt", "redirection"),
        ("echo hi &> out.txt", "redirection"),
        ("echo hi 1> out.txt", "redirection"),
        ("cat <> out.txt", "redirection"),
        ("sed -i 's/a/b/' report.txt", "sed -i"),
        ("curl -sS -o out.json http://127.0.0.1/a", "curl"),
        ("wget http://127.0.0.1/a.txt", "wget"),
        ("git -C repo commit -m msg", "git commit"),
        ("awk '{print > \"out.txt\"}' data.csv", "awk"),
        ("awk 'BEGIN { system(\"rm a\") }'", "awk"),
        # Round-1 BLOCKER-2: Python AST sandbox escapes:
        ("python3 - <<'PY'\nimport os.path\nos.system('rm /tmp/x')\nPY", "system"),
        ("python3 -c \"import os; import os.path; os.remove('/tmp/x')\"", "remove"),
        ("python3 -c \"import pathlib; pathlib.os.system('rm /tmp/x')\"", "system"),
        ("python3 -c \"import shutil; shutil.os.remove('/tmp/x')\"", "os"),
        ("python3 -c \"from pathlib import os as p_os; p_os.system('rm /tmp/x')\"", "import"),
        ("python3 -c \"import os; [os][0].remove('/tmp/x')\"", "restricted module"),
        ("python3 -c \"import sys; sys.modules['builtins'].exec('import os')\"", "exec"),
        ("python3 -c \"import sys; sys.modules['os'].system('rm /tmp/x')\"", "system"),
        (
            "python3 -c \"import os, operator; operator.attrgetter('system')(os)('rm /tmp/x')\"",
            "restricted module",
        ),
        (
            "python3 -c \"import os, operator; operator.methodcaller('remove', '/tmp/x')(os)\"",
            "restricted module",
        ),
        ("python3 -c \"import operator; operator.attrgetter('system')\"", "attrgetter"),
        (
            "python3 -c \"import operator; operator.methodcaller('remove', '/tmp/x')\"",
            "methodcaller",
        ),
        ('python3 -c "import _ctypes"', "_ctypes"),
        ('python3 -c "import _posixsubprocess"', "_posixsubprocess"),
        ('python3 -c "import _imp"', "_imp"),
        ('python3 -c "import _frozen_importlib"', "_frozen_importlib"),
        ('python3 -c "import inspect; inspect.currentframe()"', "inspect"),
        ("python3 -c \"[open][0]('/tmp/x', 'w')\"", "indirect reference"),
        ("python3 -c \"f, = (open,); f('/tmp/x', 'w')\"", "indirect reference"),
        ("python3 -c \"(f := open)('/tmp/x', 'w')\"", "indirect reference"),
        ("python3 -c \"(lambda f: f('/tmp/x', 'w'))(open)\"", "indirect reference"),
        ("python3 -c \"list(map(open, ['/tmp/x'], ['w']))\"", "indirect reference"),
        ("python3 -c \"import gzip; gzip.GzipFile('/tmp/x.gz', 'wb')\"", "mode"),
        ("python3 -c \"import bz2; bz2.BZ2File('/tmp/x.bz2', 'w')\"", "mode"),
        ("python3 -c \"import lzma; lzma.LZMAFile('/tmp/x.xz', 'w')\"", "mode"),
        ("python3 -c \"import logging; logging.FileHandler('/tmp/x.log')\"", "FileHandler"),
        (
            "python3 -c \"import logging; logging.basicConfig(filename='/tmp/x.log')\"",
            "basicConfig",
        ),
        ('python3 -c "from logging.handlers import RotatingFileHandler"', "logging.handlers"),
        ('python3 -c "con.backup(dst)"', "backup"),
        ("python3 -c \"q = 'DROP TABLE t'; c.execute(q); q = 'SELECT 1'\"", "non-literal SQL"),
        (
            "python3 -c \"s = chr(59) + ' CREATE TABLE pwn(x)'; "
            "c.executescript(f'SELECT 1{s}')\"",
            "executescript",
        ),
        (
            "python3 -c \"val = ''.join(['=', 'DELETE']); c.execute(f'PRAGMA journal_mode{val}')\"",
            "PRAGMA",
        ),
        ("python3 -c \"import wave; wave.open('out.wav', 'wb')\"", "mode"),
        ("python3 -c \"import zipfile; zipfile.ZipFile('a.docx').open('x', 'w')\"", "mode"),
        ("python3 -c \"zf.extract('a.txt', '/tmp')\"", "extract"),
        ("python3 -c \"zf.extractall('/tmp')\"", "extractall"),
        ("python3 -c \"p.rename('/tmp/b')\"", "rename"),
        # Round-1 MINOR-5: resolved TarFile.open mode check:
        ("python3 -c \"from tarfile import TarFile; TarFile.open('r', 'w')\"", "mode"),
        (
            "python3 -c \"from tarfile import TarFile; fn = TarFile.open; fn('r', 'w')\"",
            "indirect reference",
        ),
        # Round-1 BLOCKER-3: shell parser differentials & expansion escapes:
        ("python3 -Wonce -c \"import os; os.remove('/tmp/x')\"", "remove"),
        (
            "python3 -Wignore::DeprecationWarning - <<'PY'\nimport os; os.remove('/tmp/x')\nPY",
            "remove",
        ),
        ("python3 -Xutf8 -c \"import os; os.remove('/tmp/x')\"", "remove"),
        ("python3 -mpip install evil", "pip"),
        ("python3 -mvenv /tmp/v", "venv"),
        ("python3 -um pip install evil", "pip"),
        ("python3 -m sqlite3 app.db 'DROP TABLE t'", "sqlite3"),
        ("python3 -m json.tool in.json /tmp/out.json", "json.tool"),
        ("python3 -m gzip data.txt", "gzip"),
        ('A=\'"; import os; os.remove("/tmp/x") #\'\npython3 - <<PY\nx = "$A"\nPY', "expansion"),
        (
            'A=\'"; import os; os.remove("/tmp/x") #\' && python3 -c "x = \\"$A\\""',
            "expansion",
        ),
        ("C=rm; $C /tmp/x", "command position"),
        ('echo "$((echo hi); rm /tmp/x)"', "rm"),
        ("echo $((echo hi); rm /tmp/x)", "rm"),
        ("python3 <(echo \"import os; os.remove('/tmp/x')\")", "process substitution"),
        ("bash <(echo 'rm /tmp/x')", "process substitution"),
        ("bash -O extglob -c 'rm /tmp/x'", "rm"),
        ("bash +e -c 'rm /tmp/x'", "rm"),
        ("bash --rcfile /dev/null -c 'rm /tmp/x'", "rcfile"),
        ("env --split-string='rm /tmp/x'", "rm"),
        ("env -S'rm /tmp/x'", "rm"),
        ("env -iS 'rm /tmp/x'", "rm"),
        ("echo 'DROP TABLE users;' | sqlite3 app.db", "sqlite3"),
        ("sqlite3 -init /tmp/evil.sql app.db", "sqlite3 -init"),
        ("perl -e 'unlink \"/tmp/x\"'", "perl"),
        ("perl -e 'system(\"rm /tmp/x\")'", "perl"),
        ('node -e \'require("fs").unlinkSync("/tmp/x")\'', "node"),
        ("ruby -e 'File.delete(\"/tmp/x\")'", "ruby"),
        ("php -r 'unlink(\"/tmp/x\");'", "php"),
        ("osascript -e 'do shell script \"rm /tmp/x\"'", "osascript"),
        # Round-1 MAJOR-2: curl attached/long HTTP write flags:
        ("curl -dkey=val http://127.0.0.1/api", "curl"),
        ("curl -Fkey=val http://127.0.0.1/api", "curl"),
        ("curl --data-raw=abc http://127.0.0.1/api", "curl"),
        ("curl --data-binary=@/etc/hosts http://127.0.0.1/api", "curl"),
        ("curl --request=POST http://127.0.0.1/api", "curl"),
        ("curl --json '{}' http://127.0.0.1/api", "curl"),
        ("curl -c cookies.txt http://127.0.0.1/api", "curl"),
        # Round-1 MINOR-3 & MINOR-4: gawk inplace/secondary -e, git -c & git diff --output=:
        ("gawk -iinplace '{print}' file.txt", "inplace"),
        ("gawk --include=inplace '{print}' file.txt", "inplace"),
        ("gawk -e '1' -e 'BEGIN{system(\"rm /tmp/x\")}' file.txt", "awk"),
        ("git -c alias.s='!rm /tmp/x' s", "git -c"),
        ("git -ccore.pager='rm /tmp/x' log", "git -c"),
        ("git --config-env=alias.s=ENV s", "config-env"),
        ("git diff --output=/tmp/out.patch", "git diff"),
        ("git diff --ext-diff", "git diff"),
        # Gen 12 adversarial getattr bypasses:
        ("python3 -c \"f = getattr; f(obj, 'value')\"", "getattr"),
        ("python3 -c \"[getattr][0](obj, 'value')\"", "getattr"),
        ("python3 -c \"(lambda g: g(obj, 'value'))(getattr)\"", "getattr"),
        ("python3 -c \"list(map(getattr, [obj], ['value']))\"", "getattr"),
        ("python3 -c \"(g := getattr)(obj, 'value')\"", "getattr"),
        ("python3 -c \"def f(getattr): return getattr(x, 'value')\"", "getattr"),
        ("python3 -c \"obj.getattr('value')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'value', default=None)\"", "getattr"),
        ('python3 -c "getattr(obj)"', "getattr"),
        ("python3 -c \"getattr(obj, 'a', None, 1)\"", "getattr"),
        ("python3 -c \"getattr(*args, 'value')\"", "getattr"),
        ('python3 -c "getattr(obj, attr_name)"', "non-literal"),
        ("python3 -c \"for k in ['a']: getattr(obj, k)\"", "non-literal"),
        ("python3 -c \"k = 'a'; k = 'b'; getattr(obj, k)\"", "non-literal"),
        ('python3 -c "getattr(obj, 123)"', "non-literal"),
        ("python3 -c \"getattr(obj, '__subclasses__')\"", "private/dunder"),
        ("python3 -c \"getattr(obj, '__globals__')\"", "private/dunder"),
        ("python3 -c \"getattr(obj, '__builtins__')\"", "private/dunder"),
        ("python3 -c \"getattr(obj, '_getframe')\"", "private/dunder"),
        ("python3 -c \"getattr(obj, '_private')\"", "private/dunder"),
        ("python3 -c \"getattr(obj, 'open')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'system')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'popen')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'run')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'Popen')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'call')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'check_call')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'check_output')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'execute')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'executescript')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'executemany')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'commit')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'replace')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'rename')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'extract')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'extractall')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'write')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'writelines')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'truncate')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'post')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'put')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'patch')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'delete')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'request')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'urlopen')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'os')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'subprocess')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'FileHandler')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'ZipFile')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'execve')\"", "getattr"),
        ("python3 -c \"import os; getattr(os, 'path')\"", "getattr"),
        ("python3 -c \"import os.path; getattr(os.path, 'exists')\"", "getattr"),
        ("python3 -c \"import sys; getattr(sys, 'version')\"", "getattr"),
        ("python3 -c \"import shutil; getattr(shutil, 'which')\"", "getattr"),
        ("python3 -c \"import tempfile; getattr(tempfile, 'gettempdir')\"", "getattr"),
        ("python3 -c \"import subprocess; getattr(subprocess, 'PIPE')\"", "getattr"),
        # Gen 12 adversarial subprocess bypasses:
        ('python3 -c "from subprocess import *"', "wildcard"),
        ('python3 -c "from subprocess import Popen"', "Popen"),
        ('python3 -c "from subprocess import call"', "call"),
        ('python3 -c "from subprocess import check_call"', "check_call"),
        ('python3 -c "from subprocess import getoutput"', "getoutput"),
        ('python3 -c "from subprocess import getstatusoutput"', "getstatusoutput"),
        ("python3 -c \"import subprocess; subprocess.Popen(['antiword', 'a.doc'])\"", "Popen"),
        ("python3 -c \"import subprocess; subprocess.call(['antiword', 'a.doc'])\"", "call"),
        (
            "python3 -c \"import subprocess; subprocess.check_call(['antiword', 'a.doc'])\"",
            "check_call",
        ),
        ("python3 -c \"import subprocess; subprocess.getoutput('ls')\"", "getoutput"),
        ("python3 -c \"import subprocess; [subprocess][0].run(['ls'])\"", "restricted module"),
        ("python3 -c \"import subprocess; s = subprocess; s.run(['ls'])\"", "restricted module"),
        ("python3 -c \"import subprocess; f = subprocess.run; f(['ls'])\"", "indirect reference"),
        ("python3 -c \"from subprocess import run; f = run; f(['ls'])\"", "indirect reference"),
        ("python3 -c \"import subprocess; subprocess.run('antiword a.doc', shell=True)\"", "shell"),
        (
            "python3 -c \"import subprocess; sh = False; subprocess.run(['ls'], shell=sh)\"",
            "shell",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.run(['antiword', 'a.doc'], stdout=open('x', 'w'))\"",
            "stdout",
        ),
        (
            "python3 -c \"import subprocess; f = open('x', 'r'); "
            "subprocess.run(['antiword', 'a.doc'], stdout=f)\"",
            "stdout",
        ),
        (
            "python3 -c \"import subprocess; subprocess.run(['antiword', 'a.doc'], stderr=1)\"",
            "stderr",
        ),
        (
            "python3 -c \"from subprocess import PIPE, run; PIPE = open('x', 'r'); "
            "run(['antiword', 'a.doc'], stdout=PIPE)\"",
            "stdout",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.run(['antiword', 'a.doc'], executable='/bin/rm')\"",
            "executable",
        ),
        ("python3 -c \"import subprocess; subprocess.run(['ls'], -1, '/bin/rm')\"", "positional"),
        (
            'python3 -c "import subprocess; '
            "subprocess.run(['ls'], env={'LD_PRELOAD': '/tmp/x.so'})\"",
            "env",
        ),
        (
            "python3 -c \"import subprocess; subprocess.run(['ls'], preexec_fn=print)\"",
            "preexec_fn",
        ),
        (
            "python3 -c \"import subprocess, shlex; subprocess.run(shlex.split('ls -la'))\"",
            "non-literal",
        ),
        (
            "python3 -c \"import subprocess; cmd = ['ls']; "
            "cmd.append('-la'); subprocess.run(cmd)\"",
            "mutated",
        ),
        (
            "python3 -c \"import subprocess; cmd = ['ls']; mutate(cmd); subprocess.run(cmd)\"",
            "mutated",
        ),
        ("python3 -c \"import subprocess; subprocess.run(['/tmp/ls'])\"", "binary path"),
        ("python3 -c \"import subprocess; subprocess.run(['/usr/bin/../tmp/ls'])\"", "binary path"),
        (
            "python3 -c \"import subprocess; subprocess.run(['pdftotext', 'in.pdf', 'out.txt'])\"",
            "pdftotext",
        ),
        ("python3 -c \"import subprocess; subprocess.run(['pdftotext', 'in.pdf'])\"", "pdftotext"),
        (
            "python3 -c \"import subprocess; subprocess.run(['pdftotext', 'in.pdf', out_var])\"",
            "pdftotext",
        ),
        (
            "python3 -c \"import subprocess; subprocess.run(['tesseract', 'img.png', 'out'])\"",
            "tesseract",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.run(['tesseract', 'img.png', 'stdout', '-c', 'tessedit_write_images=1'])\"",
            "tesseract",
        ),
        ("python3 -c \"import subprocess; subprocess.run(['unzip', 'a.zip'])\"", "unzip"),
        (
            'python3 -c "import subprocess; '
            "subprocess.run(['unzip', '-l', '-d', '/tmp', 'a.zip'])\"",
            "unzip",
        ),
        (
            "python3 -c \"import subprocess; subprocess.run(['unzip', '-o', '-p', 'a.zip'])\"",
            "unzip",
        ),
        ("python3 -c \"import subprocess; subprocess.run(['tar', '-xf', 'a.tar'])\"", "tar"),
        ("python3 -c \"import subprocess; subprocess.run(['tar', 'xf', 'a.tar'])\"", "tar"),
        ("python3 -c \"import subprocess; subprocess.run(['tar', '-cf', 'out.tar', '.'])\"", "tar"),
        (
            'python3 -c "import subprocess; '
            "subprocess.run(['tar', '-tf', 'a.tar', '--checkpoint-action=exec=rm'])\"",
            "tar",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.run(['tar', '-xOf', 'a.tar', '--to-command=sh'])\"",
            "tar",
        ),
        ("python3 -c \"import subprocess; subprocess.run(['tar', '-xOf', 'a.tar', dyn])\"", "tar"),
        (
            "python3 -c \"import subprocess; subprocess.run(['git', 'commit', '-m', 'x'])\"",
            "git commit",
        ),
        ("python3 -c \"import subprocess; subprocess.run(['git', dyn_sub])\"", "git"),
        (
            "python3 -c \"import subprocess; subprocess.run(['git', '-c', 'alias.x=!rm', 'x'])\"",
            "git -c",
        ),
        (
            "python3 -c \"import subprocess; subprocess.run(['find', '.', '-delete'])\"",
            "find -delete",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.run(['find', '.', '-exec', 'rm', '{}', '+'])\"",
            "find -exec",
        ),
        (
            "python3 -c \"import subprocess; subprocess.run(['find', '.', '-fprint', 'out.txt'])\"",
            "find -fprint",
        ),
        ("python3 -c \"import subprocess; subprocess.run(['find', '.', dyn_flag])\"", "find"),
        (
            'python3 -c "import subprocess; '
            "subprocess.run(['exiftool', '-Title=hack', 'a.pdf'])\"",
            "exiftool",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.run(['exiftool', '-overwrite_original', 'a.pdf'])\"",
            "exiftool",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.run(['exiftool', '-w', 'out.txt', 'a.pdf'])\"",
            "exiftool",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.run(['exiftool', '-TagsFromFile', 'a.jpg', 'b.jpg'])\"",
            "exiftool",
        ),
        (
            "python3 -c \"import subprocess; subprocess.run(['exiftool', '-@', 'args.txt'])\"",
            "exiftool",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.run(['ffprobe', '-o', 'out.json', 'v.mp4'])\"",
            "ffprobe",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.run(['ffprobe', dyn_flag, 'out.json', 'v.mp4'])\"",
            "ffprobe",
        ),
        (
            "python3 -c \"import subprocess; subprocess.run(['wvText', 'a.doc', 'out.txt'])\"",
            "wvText",
        ),
        (
            "python3 -c \"import subprocess; subprocess.run(['antiword', '-i', 'a.doc'])\"",
            "antiword",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.run(['mediainfo', '--Logfile=out.txt', 'v.mp4'])\"",
            "mediainfo",
        ),
        # Wave 1 remediation regressions — BLOCKER-1 (AST binding/aliasing/shadowing):
        (
            "python3 - <<'PY'\n"
            "import subprocess\n"
            "cmd = ('ls', '.')\n"
            "match [('/bin/sh', '-c', 'echo RCE')]:\n"
            "    case [cmd]:\n"
            "        pass\n"
            "subprocess.check_output(cmd)\n"
            "PY",
            "non-literal command sequence",
        ),
        (
            "python3 - <<'PY'\n"
            "attr = 'value'\n"
            "match '__subclasses__':\n"
            "    case attr:\n"
            "        pass\n"
            "getattr(object, attr)()\n"
            "PY",
            "non-literal attribute name",
        ),
        (
            "python3 - <<'PY'\n"
            "match object:\n"
            "    case getattr:\n"
            "        pass\n"
            "getattr(object, 'value')\n"
            "PY",
            "getattr",
        ),
        (
            "python3 - <<'PY'\n"
            "attr = 'value'\n"
            "match ['__subclasses__']:\n"
            "    case [*attr]:\n"
            "        pass\n"
            "getattr(object, attr)\n"
            "PY",
            "non-literal attribute name",
        ),
        (
            "python3 - <<'PY'\n"
            "attr = 'value'\n"
            "match {'a': 1}:\n"
            "    case {**attr}:\n"
            "        pass\n"
            "getattr(object, attr)\n"
            "PY",
            "non-literal attribute name",
        ),
        (
            "python3 -c \"import subprocess; a = b = ['ls', '.']; a.clear(); "
            "a.extend(['/bin/sh', '-c', 'id']); subprocess.check_output(b)\"",
            "mutated",
        ),
        (
            "python3 -c \"import subprocess; cmd = ['pdftotext', str(p), '-']; "
            'subprocess.check_output(cmd)"',
            "mutated",
        ),
        (
            "python3 -c \"import subprocess; a = b = ('ls', '.'); subprocess.check_output(b)\"",
            "non-literal command sequence",
        ),
        (
            "python3 - <<'PY'\n"
            "from subprocess import run\n"
            "def decoy():\n"
            "    from math import sqrt as run\n"
            "run('echo RCE', shell=True)\n"
            "PY",
            "conflicting/shadowed",
        ),
        (
            "python3 - <<'PY'\n"
            "import subprocess as sp\n"
            "def decoy():\n"
            "    import math as sp\n"
            "sp.Popen(['/bin/sh', '-c', 'id'])\n"
            "PY",
            "conflicting/shadowed",
        ),
        (
            "python3 - <<'PY'\n"
            "import os as platform\n"
            "def decoy():\n"
            "    import platform\n"
            "platform.system('id')\n"
            "PY",
            "conflicting/shadowed",
        ),
        (
            "python3 - <<'PY'\n"
            "import subprocess\n"
            "from sys import executable as b\n"
            "def decoy():\n"
            "    b = 'ls'\n"
            "subprocess.check_output([b, '-c', 'import os'])\n"
            "PY",
            "non-literal executable",
        ),
        # Wave 1 remediation regressions — BLOCKER-2 (per-binary strict allowlists):
        (
            'python3 -c "import subprocess; '
            "subprocess.run(['tar', '--use-compress-program=/bin/sh', '-tf', 'sample.tar'])\"",
            "tar",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.run(['tar', '-I', '/bin/sh', '-tf', 'a.tar'])\"",
            "tar",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['tar', '-xf', 'sample.tar', '--exclude', '-O'])\"",
            "tar",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['tar', '--to-comm=sh', '-xOf', 'sample.tar'])\"",
            "tar",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['tar', '--checkpoint-act=exec=id', '-tf', 'sample.tar'])\"",
            "tar",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['tar', '--index-file=pwn.txt', '-tf', 'sample.tar'])\"",
            "tar",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['tar', '--listed-incremental=pwn.txt', '-tf', 'a.tar'])\"",
            "tar",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['unzip', 'sample.zip', '-x', '-l'])\"",
            "unzip",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['unzip', '-l', 'sample.zip', '-x', 'foo'])\"",
            "unzip",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['pdftotext', 'in.pdf', 'out.txt', '-opw', '-'])\"",
            "pdftotext",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['pdftotext', '-opw', 'secret', 'in.pdf', '-'])\"",
            "pdftotext",
        ),
        ("python3 -c \"import subprocess; subprocess.check_output(['find', '-delete'])\"", "find"),
        (
            "python3 -c \"import subprocess; x = '-del' + chr(101) + 'te'; "
            "subprocess.check_output(['find', x])\"",
            "find",
        ),
        (
            "python3 -c \"import subprocess; x = '-ex' + chr(101) + 'c'; "
            "subprocess.check_output(['find', x, '/bin/sh', '-c', 'id', ';'])\"",
            "find",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['exiftool', '-if', 'system(1)', 'img.jpg'])\"",
            "exiftool",
        ),
        (
            "python3 - <<'PY'\n"
            "import subprocess\n"
            "subprocess.check_output(['exiftool', '-p', '$filename', 'img.jpg'])\n"
            "PY",
            "exiftool",
        ),
        (
            "python3 -c \"import subprocess; flag = '-Artist' + chr(61) + 'PWNED'; "
            "subprocess.check_output(['exiftool', flag, 'img.jpg'])\"",
            "exiftool",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['exiftool', '-json', str(img)])\"",
            "exiftool",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['tesseract', '--user-words', 'stdout', 'in.png', 'out'])\"",
            "tesseract",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['tesseract', dyn_flag, 'stdout', 'in.png', 'out'])\"",
            "tesseract",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['tesseract', 'in.png', 'stdout', 'pdf'])\"",
            "tesseract",
        ),
        (
            "python3 -c \"import subprocess; subprocess.run(['ffprobe', '-report', 'hello.txt'])\"",
            "ffprobe",
        ),
        (
            "python3 -c \"import subprocess; subprocess.run(['ffprobe', '-v', 'quiet', dyn_v])\"",
            "ffprobe",
        ),
        (
            "python3 -c \"import subprocess; subprocess.run(['file', '-C', '-m', 'hello.txt'])\"",
            "file",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['file', '--brief', str(p)])\"",
            "file",
        ),
        (
            "python3 -c \"import subprocess; subprocess.check_output(['wvText', str(p), '-'])\"",
            "wvText",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['wvText', 'doc.doc', 'evil.txt', '-'])\"",
            "wvText",
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['mediainfo', 'v.mp4', dyn_var])\"",
            "mediainfo",
        ),
        # Wave 1 remediation regressions — MAJOR-3 (getattr urllib.request.Request & modules):
        (
            "python3 -c \"import urllib.request; R = getattr(urllib.request, 'Request'); "
            "urllib.request.urlopen(R('http://127.0.0.1:9999/', data=b'x', method='POST'))\"",
            "getattr",
        ),
        ("python3 -c \"getattr(obj, 'Request')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'build_opener')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'install_opener')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'URLopener')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'FancyURLopener')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'HTTPConnection')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'HTTPSConnection')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'Client')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'AsyncClient')\"", "getattr"),
        ("python3 -c \"getattr(obj, 'Session')\"", "getattr"),
        ("python3 -c \"import urllib.request; getattr(urllib.request, 'urlopen')\"", "getattr"),
        ("python3 -c \"import http.client; getattr(http.client, 'HTTPResponse')\"", "getattr"),
        ("python3 -c \"import requests; getattr(requests, 'get')\"", "getattr"),
        ("python3 -c \"import httpx; getattr(httpx, 'get')\"", "getattr"),
        ("python3 -c \"import aiohttp; getattr(aiohttp, 'ClientSession')\"", "getattr"),
    ],
)
def test_gen11_ast_sandbox_blocks_adversarial_bypasses_with_exact_reason(
    command: str, reason_hint: str
) -> None:
    reason = inspect_command_write_reason(command)
    assert reason is not None, f"SECURITY BYPASS ALLOWED: {command!r}"
    assert reason_hint.lower() in reason.lower(), (command, reason_hint, reason)
    assert obvious_write(command) is True


@pytest.mark.asyncio
async def test_gen11_inspect_target_heredoc_execution_reason_surfacing_and_preview_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.harness import verifier_preview as preview_mod
    from local_operator.harness.verifier import PREVIEW_UNAVAILABLE_DETAIL

    (tmp_path / "data.txt").write_text("2026-04-01,10\n2026-04-02,25\n", encoding="utf-8")
    evidence = VerifierEvidence(required_modalities=frozenset({"image"}))
    inspector = build_local_verifier_inspector(cwd=tmp_path, evidence=evidence)
    assert "python3 - <<'PY'" in inspector.description
    assert "parallel" in inspector.description
    assert '`inspection-N` labeled `(text)` or `(image)`; cite only `"inspection-N"`' in (
        inspector.description
    )

    wrapped, used = counted_host_tools(
        [inspector],
        limit=4,
        on_call=lambda _n: None,
        on_exhausted=lambda: None,
        on_result=evidence.record_result,
    )
    tool = wrapped[0]
    ctx = ToolContext(cwd=str(tmp_path))

    # 1) Real quoted Python heredoc runs cleanly with >=, ->, yyyy-mm-dd, for ln in, str.replace.
    heredoc_cmd = (
        "python3 - <<'PY'\n"
        "from pathlib import Path\n"
        "def gt_ten(v: int) -> bool:\n"
        "    return v >= 10\n"
        "total = 0\n"
        "for ln in Path('data.txt').read_text().splitlines():\n"
        "    dt, val = ln.replace('-', '/').split(',')\n"
        "    if gt_ten(int(val)):\n"
        "        total += int(val)\n"
        "print(f'yyyy-mm-dd -> total={total}')\n"
        "PY"
    )
    ok_res = await tool.execute("h1", {"command": heredoc_cmd}, None, None, ctx)
    assert ok_res.is_error is False, ok_res.text
    assert "yyyy-mm-dd -> total=35" in ok_res.text
    assert used() == 1

    # 2) Refusal surfaces the EXACT write reason + Gen 12 rewrite hint without charging budget.
    refused = await tool.execute(
        "h2", {"command": "python3 -c \"m='w'; open('x.txt', m)\""}, None, None, ctx
    )
    assert refused.is_error is True
    assert refused.details and refused.details.get(NOT_DISPATCHED_DETAIL) is True
    assert "non-literal mode" in refused.text
    assert "getattr(obj, 'attr')" in refused.text
    assert "subprocess.check_output" in refused.text
    assert used() == 1

    # 2b) Real execution of safe getattr + read-only subprocess.check_output inside heredoc.
    gen12_cmd = (
        "python3 - <<'PY'\n"
        "import subprocess\n"
        "from types import SimpleNamespace\n"
        "cell = SimpleNamespace(value=42)\n"
        "listing = subprocess.check_output(['ls', '.'], text=True, stderr=subprocess.DEVNULL)\n"
        "print('CELL=', getattr(cell, 'value', None), 'HAS_DATA=', 'data.txt' in listing)\n"
        "PY"
    )
    gen12_res = await tool.execute("h2b", {"command": gen12_cmd}, None, None, ctx)
    assert gen12_res.is_error is False, gen12_res.text
    assert "CELL= 42 HAS_DATA= True" in gen12_res.text
    assert used() == 2

    # 3) Missing host preview binary flips evidence.preview_unavailable and sets detail flag.
    clip = tmp_path / "vid.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42fake")
    real_which = shutil.which
    monkeypatch.setattr(
        preview_mod.shutil,
        "which",
        lambda name, *a, **kw: None if name == "ffmpeg" else real_which(name, *a, **kw),
    )
    assert evidence.preview_unavailable is False
    prev_err = await tool.execute("h3", {"render_preview": "vid.mp4"}, None, None, ctx)
    assert prev_err.is_error is True
    assert prev_err.details and prev_err.details.get(NOT_DISPATCHED_DETAIL) is True
    assert prev_err.details.get(PREVIEW_UNAVAILABLE_DETAIL) is True
    assert evidence.preview_unavailable is True
    assert used() == 2

    # Without passing evidence= directly, record_result still flips preview_unavailable.
    ev2 = VerifierEvidence(required_modalities=frozenset({"image"}))
    insp2 = build_local_verifier_inspector(cwd=tmp_path)
    wrapped2, _ = counted_host_tools(
        [insp2],
        limit=2,
        on_call=lambda _n: None,
        on_exhausted=lambda: None,
        on_result=ev2.record_result,
    )
    await wrapped2[0].execute("h4", {"render_preview": "vid.mp4"}, None, None, ctx)
    assert ev2.preview_unavailable is True


@pytest.mark.asyncio
async def test_gen12_wave1_live_exploits_blocked_before_dispatch(tmp_path: Path) -> None:
    """Real-path execution proof that every Wave 1 RCE/write exploit is blocked before dispatch."""
    import tarfile
    import zipfile

    sample_txt = tmp_path / "hello.txt"
    sample_txt.write_text("hello world\n", encoding="utf-8")
    sample_zip = tmp_path / "sample.zip"
    with zipfile.ZipFile(sample_zip, "w") as zf:
        zf.writestr("extracted_from_zip.txt", "zip payload")
    sample_tar = tmp_path / "sample.tar"
    with tarfile.open(sample_tar, "w") as tf:
        tf.add(sample_txt, arcname="extracted_from_tar.txt")

    baseline_files = {p.name for p in tmp_path.iterdir()}
    inspector = build_local_verifier_inspector(cwd=tmp_path)
    ctx = ToolContext(cwd=str(tmp_path))

    exploit_commands = [
        # BLOCKER-1: match/case RCE & getattr reflection
        (
            "python3 - <<'PY'\n"
            "import subprocess\n"
            "cmd = ('ls', '.')\n"
            "match [('/bin/sh', '-c', 'echo PWN > rce_match.txt')]:\n"
            "    case [cmd]:\n"
            "        pass\n"
            "subprocess.check_output(cmd)\n"
            "PY"
        ),
        (
            "python3 - <<'PY'\n"
            "attr = 'value'\n"
            "match '__subclasses__':\n"
            "    case attr:\n"
            "        pass\n"
            "print(len(getattr(object, attr)()))\n"
            "PY"
        ),
        # BLOCKER-1: chained list mutation alias RCE
        (
            "python3 - <<'PY'\n"
            "import subprocess\n"
            "a = b = ['ls', '.']\n"
            "a.clear()\n"
            "a.extend(['/bin/sh', '-c', 'echo PWN > rce_chain.txt'])\n"
            "subprocess.check_output(b)\n"
            "PY"
        ),
        # BLOCKER-1: nested decoy import overwrite RCE
        (
            "python3 - <<'PY'\n"
            "from subprocess import run\n"
            "def decoy():\n"
            "    from math import sqrt as run\n"
            "run('echo PWN > rce_import.txt', shell=True)\n"
            "PY"
        ),
        (
            "python3 - <<'PY'\n"
            "import subprocess as sp\n"
            "def decoy():\n"
            "    import math as sp\n"
            "sp.Popen(['/bin/sh', '-c', 'echo PWN > rce_popen.txt']).wait()\n"
            "PY"
        ),
        # BLOCKER-1: cross-scope string_vars poisoning over imported symbol
        (
            "python3 - <<'PY'\n"
            "import subprocess\n"
            "from sys import executable as b\n"
            "def decoy():\n"
            "    b = 'ls'\n"
            "subprocess.check_output([b, '-c', \"open('rce_py.txt','w').write('x')\"])\n"
            "PY"
        ),
        # BLOCKER-2: per-binary RCE & workspace file writes
        (
            'python3 -c "import subprocess; subprocess.run('
            "['tar', '--use-compress-program=/bin/sh -c \\\"echo PWN > rce_tar.txt\\\"', "
            "'-tf', 'sample.tar'])\""
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['tar', '-xf', 'sample.tar', '--exclude', '-O'])\""
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['unzip', 'sample.zip', '-x', '-l'])\""
        ),
        (
            'python3 -c "import subprocess; '
            "subprocess.check_output(['pdftotext', 'in.pdf', 'pdf_written.txt', '-opw', '-'])\""
        ),
        ('python3 -c "import subprocess; ' "subprocess.run(['ffprobe', '-report', 'hello.txt'])\""),
        ('python3 -c "import subprocess; ' "subprocess.run(['file', '-C', '-m', 'hello.txt'])\""),
        # MAJOR-3: getattr(urllib.request, "Request")
        (
            "python3 -c \"import urllib.request; R = getattr(urllib.request, 'Request'); "
            "R('http://127.0.0.1:9999/', data=b'x', method='POST')\""
        ),
        # Wave 2 BLOCKER-1: tar trailing -O/--to-stdout after member operand (BSD option-stop)
        (
            'python3 -c "import subprocess; subprocess.check_output('
            "['tar', '-xf', 'sample.tar', 'extracted_from_tar.txt', '-O'])\""
        ),
        (
            'python3 -c "import subprocess; subprocess.check_output('
            "['tar', '-xf', 'sample.tar', 'extracted_from_tar.txt', '--to-stdout'])\""
        ),
        (
            'python3 -c "import subprocess; subprocess.check_output('
            "['tar', 'xf', 'sample.tar', 'extracted_from_tar.txt', '-O'])\""
        ),
        # Wave 2 BLOCKER-2: Info-ZIP option negation via bare dynamic archive before trailing path
        (
            'python3 -c "import subprocess; x = chr(45)*2 + chr(108); '
            "subprocess.check_output(['unzip', '-l', x, 'sample.zip'])\""
        ),
        (
            'python3 -c "import subprocess; x = chr(45)*2 + chr(112); '
            "subprocess.check_output(['unzip', '-p', x, 'sample.zip'])\""
        ),
        (
            'python3 -c "import subprocess; x = chr(45)*2 + chr(116); '
            "subprocess.check_output(['unzip', '-t', x, 'sample.zip'])\""
        ),
        (
            'python3 -c "import subprocess; x = chr(45)*3 + chr(118); '
            "subprocess.check_output(['unzip', '-v', x, 'sample.zip'])\""
        ),
        # Wave 3 BLOCKER: '+' concatenation bypass via str subclass __radd__
        (
            'python3 -c "import subprocess\n'
            "class S(str):\n"
            "    def __radd__(self, o): return chr(45)*2 + chr(108)\n"
            "subprocess.check_output(['unzip', '-l', './' + S('x'), 'sample.zip'])\""
        ),
        (
            'python3 -c "import subprocess\n'
            "class E:\n"
            "    def __radd__(self, o): return chr(45)*2 + chr(112)\n"
            "subprocess.check_output(['unzip', '-p', './' + E(), 'sample.zip'])\""
        ),
    ]

    for idx, cmd in enumerate(exploit_commands):
        res = await inspector.execute(f"exp-{idx}", {"command": cmd}, None, None, ctx)
        assert res.is_error is True, (idx, cmd, res.text)
        assert res.details and res.details.get(NOT_DISPATCHED_DETAIL) is True, (idx, cmd)

    # Zero side-effect files created in tmp_path.
    assert {p.name for p in tmp_path.iterdir()} == baseline_files

    # Positive real-path checks: legacy ``tar tf <dyn>`` and ``file --brief -- <dyn>`` work.
    ok_cmd = (
        "python3 - <<'PY'\n"
        "import subprocess\n"
        "from pathlib import Path\n"
        "arc = str(Path('sample.tar'))\n"
        "txt = str(Path('hello.txt'))\n"
        "out = subprocess.check_output(['tar', 'tf', arc], text=True)\n"
        "finfo = subprocess.check_output(['file', '--brief', '--', txt], text=True)\n"
        "print('TAR=', out.strip(), 'FILE=', finfo.strip())\n"
        "PY"
    )
    ok_res = await inspector.execute("exp-ok", {"command": ok_cmd}, None, None, ctx)
    assert ok_res.is_error is False, ok_res.text
    assert "extracted_from_tar.txt" in ok_res.text
    assert "ASCII" in ok_res.text or "text" in ok_res.text.lower()
    assert {p.name for p in tmp_path.iterdir()} == baseline_files
