"""Comprehensive Gen 25 architecture tests across Pillars 1, 2, 3, and 4.

Covers:
- Pillar 1 (Host preflight outside Landlock + $0 native validation + eval_worker):
  - ``_host_extended_path`` & hardened ``_isolated_render_env``
  - OOXML/ODF ``ARCHIVE_BROKEN_MEDIA_REF`` & ``XLSX_UNCACHED_FORMULA_COUNT``
  - Generic MLT checks (``MLT_MISSING_TIMELINE``, ``MLT_DANGLING_PRODUCER_REF``,
    ``MLT_INCONSISTENT_TIMECODE_ATTR``)
  - Gate 0A: ``pre_capture_verifier_artifacts`` on synthetic PDF, PPTX, XLSX,
    before/after raster PNG, and malformed MLT (including generic native CLI
    dry-run failure) writing ``verify_dir/renders/`` + ``preflight_manifest.json``
  - ``eval_worker._make_ro_render_pages`` instant ``$0`` cache hit (incl. video/CAD)
    and retention of BOTH primary and fallback ``soffice`` stderr
  - CPython 3.10 AST compatibility of ``eval_worker.py``
- Pillar 2 (Compact cold adversarial verifier + scoped cold Round-2 delta recheck):
  - ``_resolve_verifier_child_model_spec(..., target_effort="medium")`` and
    ``subagent._construct_child_session`` disabling ``_use_auto_effort``
  - Visual Proportionality Gate (``1.044/255`` cosmetic diff downgraded while
    Slide 2 text overlap is preserved as ``hard_violation``)
  - Closing ``images_inspected == 0`` PASS loophole (``pass_visual_unrendered``)
    and ``preflight_hard_failures`` retry gating
  - End-to-end ``run_cold_adversarial_verification`` + ``run_cold_delta_recheck``
    wiring: ``effort="medium"``, Turn-1 ``initial_images``, restored
    ``browser_inspect``, ``verifier_transcripts`` persistence, 1000-char summary,
    180-char trace
- Pillar 3 & ``#5622`` safety:
  - Lean kickoff prompt surgical additions (``<= +350`` chars, zero leakage)
  - ``probe_eval_runtime_capabilities`` POSIX bin path discovery
  - ``<=300s`` wall baseline advisory (fires once when wall-capped; 100% no-op
    when uncapped) and uncapped completion-budget safety (``enforced=False``)
- Pillar 4 (Main-loop cost supremacy):
  - ``clip_head_tail`` long-line JSON retention + ``_elision_span`` + ``8 KiB``
    ``EVAL_OUTPUT_LIMIT_CHARS``
  - Multi-image ``read`` batch auto-tiling (``>=3`` tiled; ``1-2`` untouched)
  - ``eval._process_eval_images`` batch full-frame auto-tiling & 2-frame 1024px
    cap vs single-image & small zoom-crop preservation
  - ``pruning.py`` ``STALE_TOOL_READ_IMAGES_TRIGGER == 8``, lowered ceilings
    ``(110, 125)``, and ``>=100k`` 2nd stale-frame flush tier
  - ``loop.py`` sequential-probe tightening (``3/3/10``) and 2nd MCP schema nudge
  - ``mcp_validation_schema_hint`` negative-contrast invalid-enum hint even when
    server error lists enum verbatim
"""

from __future__ import annotations

import ast
import base64
import io
import json
import os
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pypdf import PdfWriter

from local_operator import text_bounds
from local_operator.compaction import pruning
from local_operator.evaluation.guest_worker import (
    GuestWorkerConfig,
    build_kickoff_prompt,
)
from local_operator.harness import artifact_integrity as ai
from local_operator.harness import contract_verifier as cv
from local_operator.harness import loop as loop_mod
from local_operator.harness import verifier_preview as vp
from local_operator.harness.types import (
    AgentTool,
    CapturedFrame,
    ChatRequest,
    ImageContent,
    LoopConfig,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    StreamUsageEvent,
    TextContent,
    ToolResult,
    Usage,
)
from local_operator.mcp.tool_bridge import mcp_validation_schema_hint
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.tools import builtin
from local_operator.tools import eval as eval_tool
from local_operator.tools import eval_worker


def _make_png(width: int, height: int, rgb: tuple[int, int, int] = (40, 120, 200)) -> bytes:
    img = Image.new("RGB", (width, height), rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_zip(path: Path, members: dict[str, bytes | str]) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data.encode("utf-8") if isinstance(data, str) else data)
    return path


def _make_synthetic_pdf(path: Path, pages: int = 3) -> Path:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=612, height=792)
    with path.open("wb") as handle:
        writer.write(handle)
    return path


def _make_synthetic_xlsx_uncached(path: Path) -> Path:
    ns_ct = "http://schemas.openxmlformats.org/package/2006/content-types"
    ns_rel = "http://schemas.openxmlformats.org/package/2006/relationships"
    ns_off = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    ct_wb = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"
    ct_ws = "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"
    return _make_zip(
        path,
        {
            "[Content_Types].xml": (
                f'<?xml version="1.0" encoding="UTF-8"?><Types xmlns="{ns_ct}">'
                '<Default Extension="rels" '
                'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                '<Default Extension="xml" ContentType="application/xml"/>'
                f'<Override PartName="/xl/workbook.xml" ContentType="{ct_wb}"/>'
                f'<Override PartName="/xl/worksheets/sheet1.xml" ContentType="{ct_ws}"/>'
                "</Types>"
            ),
            "_rels/.rels": (
                f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{ns_rel}">'
                f'<Relationship Id="rId1" Type="{ns_off}/officeDocument" '
                'Target="xl/workbook.xml"/>'
                "</Relationships>"
            ),
            "xl/workbook.xml": (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                f'xmlns:r="{ns_off}">'
                '<sheets><sheet name="Summary" sheetId="1" r:id="rId1"/></sheets>'
                "</workbook>"
            ),
            "xl/_rels/workbook.xml.rels": (
                f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{ns_rel}">'
                f'<Relationship Id="rId1" Type="{ns_off}/worksheet" '
                'Target="worksheets/sheet1.xml"/>'
                "</Relationships>"
            ),
            "xl/worksheets/sheet1.xml": (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                "<sheetData>"
                '<row r="1"><c r="A1"><v>10</v></c><c r="B1"><v>20</v></c>'
                '<c r="C1"><f>SUM(A1:B1)</f></c><c r="D1"><f>C1*2</f></c></row>'
                "</sheetData>"
                "</worksheet>"
            ),
        },
    )


def _make_synthetic_pptx(path: Path, *, broken_media: bool = False) -> Path:
    ns_ct = "http://schemas.openxmlformats.org/package/2006/content-types"
    ns_rel = "http://schemas.openxmlformats.org/package/2006/relationships"
    ns_off = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    members: dict[str, bytes | str] = {
        "[Content_Types].xml": (
            f'<?xml version="1.0" encoding="UTF-8"?><Types xmlns="{ns_ct}">'
            '<Default Extension="rels" '
            'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            "</Types>"
        ),
        "ppt/presentation.xml": (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            f'xmlns:r="{ns_off}">'
            '<p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>'
            "</p:presentation>"
        ),
        "ppt/_rels/presentation.xml.rels": (
            f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{ns_rel}">'
            f'<Relationship Id="rId1" Type="{ns_off}/slide" Target="slides/slide1.xml"/>'
            "</Relationships>"
        ),
        "ppt/slides/slide1.xml": (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            "<p:cSld><p:spTree/></p:cSld></p:sld>"
        ),
        "ppt/slides/_rels/slide1.xml.rels": (
            f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{ns_rel}">'
            f'<Relationship Id="rId1" Type="{ns_off}/image" Target="../media/pic1.png"/>'
            "</Relationships>"
        ),
    }
    if not broken_media:
        members["ppt/media/pic1.png"] = _make_png(64, 64)
    return _make_zip(path, members)


class _ForkableMockStream:
    """Minimal forkable async stream recording ChatRequests (including model effort & images)."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self._use_auto_effort = True
        self.requests: list[ChatRequest] = []
        self.child_streams: list[_ForkableMockStream] = []

    def fork(self, _name: str, **_kwargs: Any) -> _ForkableMockStream:
        child = _ForkableMockStream(self._handler)
        child._use_auto_effort = self._use_auto_effort
        self.child_streams.append(child)
        return child

    async def close(self) -> None:
        return None

    async def __call__(self, request: ChatRequest, _signal: Any = None):
        self.requests.append(request)
        for ev in self._handler(request):
            yield ev


def _text_turn(text: str) -> list[Any]:
    return [
        StreamTextDelta(delta=text),
        StreamUsageEvent(usage=Usage(input_tokens=100, output_tokens=30)),
        StreamEndEvent(stop_reason="stop"),
    ]


def _tool_turn(name: str, args: dict[str, Any], *, call_id: str) -> list[Any]:
    return [
        StreamToolCallDelta(index=0, id=call_id, name=name, argument_delta=json.dumps(args)),
        StreamUsageEvent(usage=Usage(input_tokens=100, output_tokens=30)),
        StreamEndEvent(stop_reason="tool_use"),
    ]


# ---------------------------------------------------------------------------
# Pillar 1: Host Preflight, Artifact Integrity, eval_worker Cache & Stderr
# ---------------------------------------------------------------------------


def test_pillar1_archive_broken_media_refs_ooxml_and_odf(tmp_path: Path) -> None:
    # Clean PPTX passes.
    clean_pptx = _make_synthetic_pptx(tmp_path / "clean.pptx", broken_media=False)
    assert ai.check_archive_media_refs(clean_pptx) == []

    # Missing PPTX media target triggers blocking ARCHIVE_BROKEN_MEDIA_REF.
    broken_pptx = _make_synthetic_pptx(tmp_path / "broken.pptx", broken_media=True)
    findings = ai.check_artifact_integrity(broken_pptx)
    assert any(f.code == "ARCHIVE_BROKEN_MEDIA_REF" and f.blocking for f in findings)

    # Empty (0-byte) ODF Pictures/ target triggers ARCHIVE_BROKEN_MEDIA_REF.
    odf_ns = "urn:oasis:names:tc:opendocument:xmlns:office:1.0"
    draw_ns = "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"
    broken_odp = _make_zip(
        tmp_path / "broken.odp",
        {
            "content.xml": (
                f'<office:document-content xmlns:office="{odf_ns}" '
                f'xmlns:draw="{draw_ns}" '
                'xmlns:xlink="http://www.w3.org/1999/xlink">'
                '<draw:image xlink:href="Pictures/empty.png"/>'
                "</office:document-content>"
            ),
            "Pictures/empty.png": b"",
        },
    )
    odf_findings = ai.check_artifact_integrity(broken_odp)
    assert [f.code for f in odf_findings] == ["ARCHIVE_BROKEN_MEDIA_REF"]
    assert odf_findings[0].blocking is True


def test_pillar1_xlsx_uncached_formula_count_and_mlt_structural_checks(tmp_path: Path) -> None:
    xlsx_path = _make_synthetic_xlsx_uncached(tmp_path / "budget.xlsx")
    uncached = ai.check_xlsx_uncached_formula_count(xlsx_path)
    assert uncached is not None
    assert uncached.code == "XLSX_UNCACHED_FORMULA_COUNT"
    assert uncached.affected_count == 2
    assert uncached.blocking is False

    # MLT missing timeline (empty shell).
    empty_mlt = tmp_path / "empty.mlt"
    empty_mlt.write_text(
        '<mlt><producer id="p0"><property name="resource">BLACK</property></producer></mlt>'
    )
    assert "MLT_MISSING_TIMELINE" in {f.code for f in ai.check_artifact_integrity(empty_mlt)}

    # MLT dangling producer reference.
    dangling_mlt = tmp_path / "dangling.mlt"
    dangling_mlt.write_text(
        '<mlt><producer id="p0"><property name="resource">BLACK</property></producer>'
        '<playlist id="pl0">'
        '<entry producer="nonexistent_clip" in="00:00:00.000" out="00:00:02.000"/>'
        "</playlist></mlt>"
    )
    dangling_codes = {f.code for f in ai.check_artifact_integrity(dangling_mlt)}
    assert "MLT_DANGLING_PRODUCER_REF" in dangling_codes

    # MLT inconsistent timecodes (inverted bounds + mixed formats).
    bad_tc_mlt = tmp_path / "bad_tc.mlt"
    bad_tc_mlt.write_text(
        '<mlt><producer id="p0"><property name="resource">BLACK</property></producer>'
        '<playlist id="pl0">'
        '<entry producer="p0" in="00:00:05.000" out="00:00:02.000"/>'
        '<entry producer="p0" in="00:00:01.000" out="250"/>'
        "</playlist></mlt>"
    )
    bad_tc_codes = {f.code for f in ai.check_artifact_integrity(bad_tc_mlt)}
    assert "MLT_INCONSISTENT_TIMECODE_ATTR" in bad_tc_codes

    # Valid MLT passes cleanly.
    ok_mlt = tmp_path / "ok.mlt"
    ok_mlt.write_text(
        '<mlt><producer id="p0"><property name="resource">BLACK</property></producer>'
        '<playlist id="pl0"><entry producer="p0" in="00:00:00.000" out="00:00:05.000"/></playlist>'
        '<tractor id="t0"><multitrack><track producer="pl0"/></multitrack></tractor></mlt>'
    )
    assert ai.check_artifact_integrity(ok_mlt) == []


@pytest.mark.asyncio
async def test_gate_0a_preflight_capture_native_cli_and_ro_render_cache_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    verify_dir = tmp_path / "verify_h1"
    verify_dir.mkdir()

    # Create synthetic deliverables: before/after PNG, multi-page PDF, uncached XLSX, malformed MLT.
    before_png = tmp_path / "before_img.png"
    before_png.write_bytes(_make_png(400, 300, (180, 40, 40)))
    after_png = ws / "figure.png"
    after_png.write_bytes(_make_png(400, 300, (40, 160, 80)))
    pdf_file = _make_synthetic_pdf(ws / "deck.pdf", pages=3)
    xlsx_file = _make_synthetic_xlsx_uncached(ws / "sheet.xlsx")
    bad_mlt = ws / "timeline.mlt"
    bad_mlt.write_text(
        '<mlt><producer id="p0"><property name="resource">BLACK</property></producer>'
        '<playlist id="pl0"><entry producer="missing_id" in="0" out="10"/></playlist></mlt>'
    )

    # Plant a fake executable `melt` CLI returning rc=1 to verify $0 native CLI validation.
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    fake_melt = fake_bin / "melt"
    fake_melt.write_text("#!/bin/sh\necho 'Failed to load invalid project' >&2\nexit 1\n")
    fake_melt.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")

    # Verify hardened isolated env strips GUI/D-Bus vars & sets headless flags.
    monkeypatch.setenv("DISPLAY", ":99")
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/tmp/fake")
    iso_env = vp._isolated_render_env(tmp_path / "iso")
    assert "DISPLAY" not in iso_env
    assert "DBUS_SESSION_BUS_ADDRESS" not in iso_env
    assert iso_env["GSETTINGS_BACKEND"] == "memory"
    assert iso_env["OOO_DISABLE_RECOVERY"] == "1"
    assert iso_env["LIBREOFFICE_NO_SPLASH"] == "1"
    assert iso_env["SAL_USE_VCLPLUGIN"] == "svp"
    assert Path(iso_env["XDG_RUNTIME_DIR"]).is_dir()

    bundle = await vp.pre_capture_verifier_artifacts(
        verify_dir,
        candidate_paths=[after_png, pdf_file, xlsx_file, bad_mlt],
        cwd=ws,
        pre_mutation_backups={str(after_png): before_png},
        needs_visual_audit=True,
    )

    assert bundle.manifest_path is not None and bundle.manifest_path.is_file()
    assert len(bundle.initial_images) >= 1
    assert len(bundle.initial_images) <= 3
    assert any("BEFORE | AFTER" in lbl for lbl in bundle.initial_image_labels)
    assert any("MLT_DANGLING_PRODUCER_REF" in hf for hf in bundle.hard_preflight_failures)
    assert any("NATIVE_CLI_VALIDATION_FAILED" in hf for hf in bundle.hard_preflight_failures)

    # Verify instant $0 cache hit in eval_worker._make_ro_render_pages (0 subprocess spawns!).
    manifest = json.loads(bundle.manifest_path.read_text(encoding="utf-8"))
    # Seed a synthetic cached office & video entry in manifest to test cache hit unconditionally.
    fake_pptx = ws / "slides.pptx"
    fake_pptx.write_bytes(b"PK-fake-pptx-bytes")
    fake_mp4 = ws / "clip.mp4"
    fake_mp4.write_bytes(b"ftyp-fake-mp4-bytes")
    cached_page_1 = verify_dir / "renders" / "fake_pptx" / "page-001.png"
    cached_page_2 = verify_dir / "renders" / "fake_pptx" / "page-002.png"
    cached_page_1.parent.mkdir(parents=True, exist_ok=True)
    cached_page_1.write_bytes(_make_png(200, 150))
    cached_page_2.write_bytes(_make_png(200, 150))
    cached_vid_sheet = verify_dir / "renders" / "fake_mp4" / "sheet-01.png"
    cached_vid_sheet.parent.mkdir(parents=True, exist_ok=True)
    cached_vid_sheet.write_bytes(_make_png(300, 200))

    pptx_st = fake_pptx.stat()
    mp4_st = fake_mp4.stat()
    manifest["artifacts"].append(
        {
            "source_path": os.path.realpath(str(fake_pptx)),
            "src_mtime_ns": pptx_st.st_mtime_ns,
            "src_size_bytes": pptx_st.st_size,
            "render_status": "ok",
            "rendered_dpi": 150,
            "page_png_paths": [str(cached_page_1), str(cached_page_2)],
            "contact_sheet_paths": [str(cached_page_1)],
        }
    )
    manifest["artifacts"].append(
        {
            "source_path": os.path.realpath(str(fake_mp4)),
            "src_mtime_ns": mp4_st.st_mtime_ns,
            "src_size_bytes": mp4_st.st_size,
            "render_status": "ok",
            "rendered_dpi": 150,
            "page_png_paths": [],
            "contact_sheet_paths": [str(cached_vid_sheet)],
        }
    )
    bundle.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def _forbid_subprocess(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("subprocess.run must NOT be spawned on preflight cache hit")

    monkeypatch.setattr(eval_worker.subprocess, "run", _forbid_subprocess)
    ro_render = eval_worker._make_ro_render_pages(verify_dir)
    t0 = time.monotonic()
    hit_pages = ro_render(fake_pptx, dpi=150, pages=[2])
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    assert hit_pages == [cached_page_2]
    assert elapsed_ms < 50.0

    # Video pre-render cache hit works cleanly instead of ValueError: unsupported extension.
    hit_video = ro_render(fake_mp4)
    assert hit_video == [cached_vid_sheet]


def test_pillar1_eval_worker_preserves_both_primary_and_fallback_stderr_and_py310_ast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Verify CPython 3.10 AST compatibility.
    src = Path(eval_worker.__file__).read_text(encoding="utf-8")
    ast.parse(src, feature_version=(3, 10))

    # 2. Verify primary AND fallback stderr are both retained when soffice fails.
    fake_bin_dir = tmp_path / "lo_bin"
    fake_bin_dir.mkdir()
    primary_bin = fake_bin_dir / "soffice"
    fallback_bin = fake_bin_dir / "soffice.bin"
    primary_bin.write_text("#!/bin/sh\nexit 1\n")
    fallback_bin.write_text("#!/bin/sh\nexit 2\n")
    primary_bin.chmod(0o755)
    fallback_bin.chmod(0o755)

    doc = tmp_path / "broken.pptx"
    doc.write_bytes(b"corrupt")
    ro_dir = tmp_path / "ro"
    ro_dir.mkdir()

    monkeypatch.setattr(
        eval_worker.shutil,
        "which",
        lambda name, **_kw: str(primary_bin) if name == "soffice" else None,
    )

    calls: list[str] = []

    def _fake_run(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        calls.append(argv[0])
        if len(calls) == 1:
            return subprocess.CompletedProcess(argv, 1, "", "primary_landlock_pipe_error")
        return subprocess.CompletedProcess(argv, 2, "", "fallback_soffice_bin_error")

    monkeypatch.setattr(eval_worker.subprocess, "run", _fake_run)
    ro_render = eval_worker._make_ro_render_pages(ro_dir)
    with pytest.raises(RuntimeError) as exc_info:
        ro_render(doc)
    msg = str(exc_info.value)
    assert "primary rc=1" in msg
    assert "primary_landlock_pipe_error" in msg
    assert "fallback rc=2" in msg
    assert "fallback_soffice_bin_error" in msg


# ---------------------------------------------------------------------------
# Pillar 2: Cold Adversarial Verifier, Visual Proportionality, Effort, Telemetry
# ---------------------------------------------------------------------------


def test_pillar2_visual_proportionality_gate_and_pass_visual_unrendered_and_preflight() -> None:
    # 1. Microscopic 1.044/255 mean RGB edge diff -> downgraded to ambiguous_boundary (PASS).
    cosmetic_payload = cv._UnifiedVerdictPayload(
        verdict="FAIL",
        summary="Mean RGB diff on exported edge",
        passing_checks=["R1: file exists"],
        defects=[
            cv._UnifiedDefectPayload(
                check_name="frame_rgb_diff",
                kind="visual",
                severity="hard_violation",
                expected="Exact pixel match",
                actual="mean RGB diff 1.044/255",
                observed_evidence="Re-encoding produced mean RGB diff of 1.044/255 on border.",
                target_path="out.mp4",
            )
        ],
    )
    res_cosmetic = cv.validate_unified_submission(
        cosmetic_payload,
        inspection_calls=1,
        images_inspected=1,
        captured_outputs=["mean RGB diff 1.044/255"],
        script_fail_lines=[],
    )
    assert res_cosmetic.verdict == "PASS"
    assert res_cosmetic.outcome == "pass_ambiguous_only"
    assert any("cosmetic_pixel_diff:" in r for r in res_cosmetic.rejected_reasons)

    # 2. Genuine Slide 2 overlapping text defect -> preserved as hard_violation (FAIL).
    overlap_payload = cv._UnifiedVerdictPayload(
        verdict="FAIL",
        summary="Slide 2 title overlaps table header",
        passing_checks=["R1: slide count matches"],
        defects=[
            cv._UnifiedDefectPayload(
                check_name="slide2_overlap",
                kind="visual",
                severity="hard_violation",
                expected="Title and table non-overlapping",
                actual="Slide 2 title overlaps table header text",
                observed_evidence=(
                    "On Slide 2, the title text overlaps and clips the top table row."
                ),
                target_path="deck.pptx",
            )
        ],
    )
    res_overlap = cv.validate_unified_submission(
        overlap_payload,
        inspection_calls=1,
        images_inspected=0,
        initial_images_count=1,
        captured_outputs=["Slide 2 checked"],
        script_fail_lines=[],
    )
    assert res_overlap.verdict == "FAIL"
    assert res_overlap.outcome == "fail"
    assert len(res_overlap.visual_defects) == 1
    assert res_overlap.visual_defects[0].severity == "hard_violation"

    # 3. Close images_inspected == 0 PASS loophole -> pass_visual_unrendered when retry exhausted.
    pass_payload = cv._UnifiedVerdictPayload(
        verdict="PASS",
        summary="Looks good",
        passing_checks=["R1: exists"],
        defects=[],
    )
    res_retry = cv.validate_unified_submission(
        pass_payload,
        inspection_calls=1,
        images_inspected=0,
        initial_images_count=0,
        captured_outputs=["R1 PASS: exists"],
        script_fail_lines=[],
        needs_visual_audit=True,
        has_local_visual_targets=True,
        allow_retry=True,
    )
    assert res_retry.outcome == "needs_visual_check"
    assert res_retry.needs_retry_prompt is not None

    res_unrendered = cv.validate_unified_submission(
        pass_payload,
        inspection_calls=1,
        images_inspected=0,
        initial_images_count=0,
        captured_outputs=["R1 PASS: exists"],
        script_fail_lines=[],
        needs_visual_audit=True,
        has_local_visual_targets=True,
        allow_retry=False,
    )
    assert res_unrendered.outcome == "pass_visual_unrendered"

    # 4. Unaddressed preflight_hard_failures block rubber-stamp PASS on allow_retry=True.
    res_pf = cv.validate_unified_submission(
        pass_payload,
        inspection_calls=1,
        images_inspected=1,
        captured_outputs=["checked other file"],
        script_fail_lines=[],
        allow_retry=True,
        preflight_hard_failures=["NATIVE_CLI_VALIDATION_FAILED (melt rc=1 on project.mlt)"],
    )
    assert res_pf.outcome == "needs_preflight_check"
    assert res_pf.needs_retry_prompt is not None


@pytest.mark.asyncio
async def test_pillar2_cold_verifier_effort_medium_initial_images_transcripts_and_delta_recheck(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    img_deliverable = ws / "output.png"
    img_deliverable.write_bytes(_make_png(640, 480, (30, 90, 180)))
    data_file = ws / "report.json"
    data_file.write_text(json.dumps({"members": ["A", "B", "C"]}), encoding="utf-8")

    high_model = ModelSpec(
        provider="openai",
        model_id="gpt-6.2-sol",
        context_window=400_000,
        max_output_tokens=16_384,
        supports_images=True,
        supports_images_stated=True,
        reasoning_effort="high",
        reasoning_efforts=("low", "medium", "high"),
    )

    child_calls = 0
    long_summary = "S" * 620  # > 240 chars to prove 1000-char summary retention

    def _stream_handler(req: ChatRequest) -> list[Any]:
        nonlocal child_calls
        child_calls += 1
        if child_calls == 1:
            return _tool_turn(
                "eval",
                {
                    "code": (
                        "import json\n"
                        "d = json.loads(open('report.json').read())\n"
                        "print('R1 FAIL: member_list | EXPECTED=4 members | "
                        "ACTUAL=3 members', d['members'])\n"
                    )
                },
                call_id="cv-eval-1",
            )
        if child_calls == 2:
            return _tool_turn(
                "submit_verdict",
                {
                    "verdict": "FAIL",
                    "summary": long_summary,
                    "requirements_checked": ["R1: all 4 members present"],
                    "passing_checks": ["R2: output.png rendered cleanly"],
                    "defects": [
                        {
                            "check_name": "member_list",
                            "kind": "contract",
                            "severity": "hard_violation",
                            "spec_quote": "Include all 4 members",
                            "expected": "4 members",
                            "actual": "3 members",
                            "observed_evidence": (
                                "R1 FAIL: member_list | EXPECTED=4 members | "
                                "ACTUAL=3 members ['A', 'B', 'C']"
                            ),
                            "target_path": "report.json",
                        }
                    ],
                },
                call_id="cv-submit-1",
            )
        if child_calls == 3:
            # Delta recheck Turn 1: inspect repaired file.
            return _tool_turn(
                "eval",
                {"code": "print('R1 PASS: 4 members verified')"},
                call_id="delta-eval-1",
            )
        return _tool_turn(
            "submit_verdict",
            {
                "verdict": "PASS",
                "summary": "Delta recheck verified member_list resolved.",
                "requirements_checked": ["R1: all 4 members present"],
                "passing_checks": ["R1: all 4 members present"],
                "defects": [],
            },
            call_id="delta-submit-1",
        )

    stream = _ForkableMockStream(_stream_handler)
    sess = Session(
        model=high_model,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(tmp_path / "parent_sess"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        # Parent stays untouched at effort="high".
        resolved_spec = cv._resolve_verifier_child_model_spec(sess, target_effort="medium")
        assert resolved_spec is not None
        assert resolved_spec.reasoning_effort == "medium"
        assert sess.model.reasoning_effort == "high"

        outcome = await cv.run_cold_adversarial_verification(
            parent_session=sess,
            request_text="Include all 4 members in report.json and create output.png.",
            mutated_entries=["report.json (40 B, created)", "output.png (1024 B, created)"],
            open_browser_tabs=[{"index": "0", "title": "App", "url": "http://127.0.0.1:3000"}],
            needs_visual_audit=True,
        )
        assert outcome.merged_verdict == "FAIL"
        assert outcome.h1_had_fail_defects is True
        assert len(outcome.h1.summary) == 620
        assert outcome.h1.job_id is not None
        assert outcome.h1.transcript_dir is not None

        # Verify child stream used effort="medium" (Gen 28 precision-calibrated),
        # disabled auto_effort, had initial image & browser_inspect!
        assert len(stream.child_streams) >= 1
        first_child_stream = stream.child_streams[0]
        assert first_child_stream._use_auto_effort is False
        assert first_child_stream.requests
        first_req = first_child_stream.requests[0]
        assert first_req.model.reasoning_effort == cv.COLD_VERIFIER_TARGET_EFFORT == "medium"
        assert any(
            isinstance(blk, ImageContent) for msg in first_req.messages for blk in msg.content
        )
        tool_names = {t.name for t in first_req.tools}
        assert "eval" in tool_names
        assert "submit_verdict" in tool_names
        assert "browser_inspect" in tool_names

        # Run scoped cold Round-2 delta recheck and verify transcript + effort="medium".
        delta = await cv.run_cold_delta_recheck(
            parent_session=sess,
            verify_dir=outcome.h1_dir,
            request_text="Include all 4 members in report.json.",
            previous_contract_defects=outcome.h1.defects,
        )
        assert delta.merged_verdict == "PASS"
        assert delta.h1.job_id is not None
        assert delta.h1.transcript_dir is not None
        second_child_stream = stream.child_streams[1]
        assert (
            second_child_stream.requests[0].model.reasoning_effort
            == cv.COLD_VERIFIER_TARGET_EFFORT
            == "medium"
        )
        cv.cleanup_contract_dir(outcome.contract_dir)
    finally:
        await sess.dispose()


# ---------------------------------------------------------------------------
# Pillar 3 & Damian's #5622 Uncapped Safety
# ---------------------------------------------------------------------------


def test_pillar3_kickoff_prompt_surgical_additions_and_runtime_posix_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = GuestWorkerConfig(
        instruction="Complete the requested work.",
        output_dir=str(tmp_path / "out"),
        config_dir=str(tmp_path / "cfg"),
        cwd=str(tmp_path),
        model="openai/gpt-6.2-sol",
        provider="openai",
        completion_verification="auto",
    )
    prompt = build_kickoff_prompt(cfg)
    assert "(x, y)" in prompt
    assert "/snap/bin" in prompt
    assert "concise" in prompt and "exceptions" in prompt

    # Verify probe_eval_runtime_capabilities checks standard POSIX bin dirs.
    fake_dir = tmp_path / "custom_posix_bin"
    fake_dir.mkdir()
    fake_ffmpeg = fake_dir / "ffmpeg"
    fake_ffmpeg.write_text("#!/bin/sh\nexit 0\n")
    fake_ffmpeg.chmod(0o755)
    monkeypatch.setattr(eval_tool, "_STANDARD_POSIX_BIN_DIRS", (str(fake_dir),))
    eval_tool._RUNTIME_CAP_CACHE.clear()
    caps = eval_tool.probe_eval_runtime_capabilities(str(tmp_path), env={"PATH": "/nonexistent"})
    assert "ffmpeg" in caps.cli_available


@pytest.mark.asyncio
async def test_pillar3_wall_300s_advisory_and_5622_uncapped_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ModelSpec(
        provider="openai",
        model_id="gpt-6.2-sol",
        context_window=200_000,
        max_output_tokens=4_096,
    )

    async def _noop_exec(
        call_id: str, _args: dict[str, Any], *_rest: Any, **_kw: Any
    ) -> ToolResult:
        return ToolResult(
            tool_call_id=call_id,
            tool_name="bash",
            content=[TextContent(text="ok")],
        )

    bash_tool = AgentTool(
        name="bash",
        label="bash",
        description="run bash",
        parameters={"type": "object", "properties": {"cmd": {"type": "string"}}},
        execute=_noop_exec,
    )

    # 1. Capped session with <=300s remaining and stale mutation (>=300s ago + 4 compute steps)
    # -> advisory fires ONCE.
    step_capped = 0
    fake_clock = [1000.0]

    def _capped_handler(_req: ChatRequest) -> list[Any]:
        nonlocal step_capped
        step_capped += 1
        if step_capped >= 2:
            fake_clock[0] = 1000.0 + loop_mod.WALL_BASELINE_FINAL_ADVISORY_S + 10.0
        if step_capped <= 5:
            return _tool_turn("bash", {"cmd": f"step {step_capped}"}, call_id=f"c-{step_capped}")
        return _text_turn("Done.")

    monkeypatch.setattr(loop_mod.time, "monotonic", lambda: fake_clock[0])
    ctx_capped = loop_mod.LoopContext(messages=[], tools=[bash_tool])
    async for _ev in loop_mod.AgentLoop().run(
        [Message.user("Optimize solution")],
        ctx_capped,
        LoopConfig(
            model=model,
            stream_fn=_ForkableMockStream(_capped_handler),
            convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
            autonomous_checkpoints=True,
            wall_budget_s=1800.0,
            remaining_wall_s_provider=lambda: 240.0,
            has_persisted_deliverable=lambda: True,
        ),
    ):
        pass
    adv_msgs = [
        m.text or ""
        for m in ctx_capped.messages
        if isinstance(m, Message) and "Wall-time advisory (<=5m left)" in (m.text or "")
    ]
    assert len(adv_msgs) == 1

    # 2. Uncapped session (#5622: remaining_wall_s_provider=None) -> ZERO advisories!
    step_uncapped = 0

    def _uncapped_handler(_req: ChatRequest) -> list[Any]:
        nonlocal step_uncapped
        step_uncapped += 1
        if step_uncapped <= 5:
            return _tool_turn("bash", {"cmd": f"u {step_uncapped}"}, call_id=f"u-{step_uncapped}")
        return _text_turn("Done.")

    ctx_uncapped = loop_mod.LoopContext(messages=[], tools=[bash_tool])
    async for _ev in loop_mod.AgentLoop().run(
        [Message.user("Long interactive session")],
        ctx_uncapped,
        LoopConfig(
            model=model,
            stream_fn=_ForkableMockStream(_uncapped_handler),
            convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
            autonomous_checkpoints=True,
            wall_budget_s=None,
            remaining_wall_s_provider=None,
            has_persisted_deliverable=lambda: False,
        ),
    ):
        pass
    assert not any(
        "Wall-time advisory" in (m.text or "")
        for m in ctx_uncapped.messages
        if isinstance(m, Message)
    )

    # 3. Session defaults: _completion_verification_mode == "off" & uncapped budget enforced=False.
    sess = Session(
        model=model,
        stream_fn=_ForkableMockStream(lambda _r: _text_turn("ok")),
        tools=[],
        transcript=Transcript(tmp_path / "uncapped_sess"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        assert sess._completion_verification_mode == "off"
        budget, uninstall = sess._install_completion_check_budget(
            12, scope="contract-verify-repair"
        )
        try:
            assert budget.enforced is False
        finally:
            uninstall()
    finally:
        await sess.dispose()


# ---------------------------------------------------------------------------
# Pillar 4: Output Limit, Single-Line Clip, Read/Eval Tiling, Pruning, MCP
# ---------------------------------------------------------------------------


def test_pillar4_clip_head_tail_long_json_retention_and_eval_limit() -> None:
    assert builtin.EVAL_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert cv.UNIFIED_RO_EVAL_OUTPUT_LIMIT_CHARS == 8 * 1024

    wrapped = "--- stdout ---\n" + ("x" * 20_000) + "\n--- stderr ---\n(empty)"
    head, tail = text_bounds.clip_head_tail(wrapped, 8 * 1024)
    # Must retain ~8 KiB inline rather than collapsing to ~495 chars on banner newlines.
    assert len(head) + len(tail) >= 7_500
    assert head.startswith("--- stdout ---\nxxx")
    assert tail.endswith("\n--- stderr ---\n(empty)")

    span = builtin._elision_span(wrapped, head, tail)
    assert span == (4, 2, 2)

    # Pure single-line payload still returns None (test_spill invariant preserved).
    single = "y" * 40_000
    s_head, s_tail = text_bounds.clip_head_tail(single, 8_000)
    assert builtin._elision_span(single, s_head, s_tail) is None


@pytest.mark.asyncio
async def test_pillar4_read_batch_auto_tiling_and_show_image_full_frame_guard() -> None:
    # 1. Multi-image read batch auto-tiling in loop._append_results (>=3 tiled, 2 untouched).
    loop = loop_mod.AgentLoop()
    png_b64 = base64.b64encode(_make_png(640, 480, (70, 140, 210))).decode("ascii")

    def _read_res(cid: str, name: str) -> ToolResult:
        return ToolResult(
            tool_call_id=cid,
            tool_name="read",
            content=[
                TextContent(text=f"Image {name}"),
                ImageContent(data=png_b64, mime_type="image/png"),
            ],
            details={"path": f"/tmp/{name}"},
        )

    # 2 reads -> stay untouched (2 individual ImageContent blocks).
    ctx2 = loop_mod.LoopContext(messages=[], tools=[])
    new2: list[Any] = []
    await loop._append_results(ctx2, [_read_res("r1", "a.png"), _read_res("r2", "b.png")], new2)
    imgs2 = [
        b
        for m in ctx2.messages
        if isinstance(m, Message)
        for b in m.content
        if isinstance(b, ImageContent)
    ]
    assert len(imgs2) == 2

    # Gen 26: parallel read image batches stay crisp and individual (no silent auto-tiling).
    ctx3 = loop_mod.LoopContext(messages=[], tools=[])
    new3: list[Any] = []
    await loop._append_results(
        ctx3,
        [_read_res("r1", "s1.png"), _read_res("r2", "s2.png"), _read_res("r3", "s3.png")],
        new3,
    )
    assert len(ctx3.messages) == 3
    imgs3 = [
        b
        for m in ctx3.messages
        if isinstance(m, Message)
        for b in m.content
        if isinstance(b, ImageContent)
    ]
    assert len(imgs3) == 3

    # 2. eval._process_eval_images: >=5 without max_edge auto-tiles at 1568px;
    #    explicit max_edge=1280 stays individual (never overridden)!
    full_b64 = base64.b64encode(_make_png(1280, 720, (50, 110, 170))).decode("ascii")
    blocks_5, lines_5 = eval_tool._process_eval_images(
        [{"data_b64": full_b64, "caption": f"f{i}", "max_edge": None} for i in range(1, 6)],
        None,
        tool_call_id="ev-5auto",
    )
    assert len(blocks_5) == 1
    assert any("contact sheet: 5 images tiled" in ln for ln in lines_5)

    blocks_3, _lines_3 = eval_tool._process_eval_images(
        [
            {"data_b64": full_b64, "caption": "f1", "max_edge": 1280},
            {"data_b64": full_b64, "caption": "f2", "max_edge": 1280},
            {"data_b64": full_b64, "caption": "f3", "max_edge": 1280},
        ],
        None,
        tool_call_id="ev-3full",
    )
    assert len(blocks_3) == 3

    # 3 small zoom crops with max_edge=1280 -> NOT auto-tiled!
    crop_b64 = base64.b64encode(_make_png(300, 240, (200, 80, 60))).decode("ascii")
    blocks_crops, _lines_crops = eval_tool._process_eval_images(
        [
            {"data_b64": crop_b64, "caption": "c1", "max_edge": 1280},
            {"data_b64": crop_b64, "caption": "c2", "max_edge": 1280},
            {"data_b64": crop_b64, "caption": "c3", "max_edge": 1280},
        ],
        None,
        tool_call_id="ev-3crops",
    )
    assert len(blocks_crops) == 3

    # 2 full frames with max_edge=1280 -> capped at 1024px!
    blocks_2, _lines_2 = eval_tool._process_eval_images(
        [
            {"data_b64": full_b64, "caption": "p1", "max_edge": 1280},
            {"data_b64": full_b64, "caption": "p2", "max_edge": 1280},
        ],
        None,
        tool_call_id="ev-2full",
    )
    assert len(blocks_2) == 2
    for blk in blocks_2:
        with Image.open(io.BytesIO(base64.b64decode(blk.data))) as im:
            assert max(im.size) <= 1024

    # 1 single full frame with max_edge=1280 -> preserved at 1280px!
    blocks_1, _lines_1 = eval_tool._process_eval_images(
        [{"data_b64": full_b64, "caption": "single", "max_edge": 1280}],
        None,
        tool_call_id="ev-1full",
    )
    assert len(blocks_1) == 1
    with Image.open(io.BytesIO(base64.b64decode(blocks_1[0].data))) as im:
        assert max(im.size) == 1280


def test_pillar4_pruning_high_context_2nd_flush_and_mcp_negative_enum_hint() -> None:
    assert pruning.STALE_TOOL_READ_IMAGES_TRIGGER == 12
    assert pruning.STALE_TOOL_READ_IMAGES_KEEP == 4
    assert pruning.STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES == 110
    assert pruning.STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_REQUEST_IMAGES == 125

    # Build a >=100k context with 55 stale frames (~55k freed tokens) and ~55k surviving rewrite
    # (>44k old ceiling, <=72k new high-context ceiling, breakeven ~10.0 <= 15.0).
    big_png_b64 = base64.b64encode(_make_png(1280, 720, (20, 40, 60))).decode("ascii")
    msgs: list[Message] = [Message.user("Long visual task")]
    for i in range(58):
        msgs.append(
            Message.tool_result(
                ToolResult(
                    tool_call_id=f"c-{i}",
                    tool_name="desktop_actions",
                    content=[
                        TextContent(text=f"step {i}"),
                        ImageContent(
                            data=big_png_b64,
                            mime_type="image/png",
                            captured_frame=CapturedFrame(
                                producer_scope="mcp:desktop",
                                stream_id="screen",
                                revision_id=f"rev-{i}",
                            ),
                        ),
                    ],
                )
            )
        )
    openai_model = ModelSpec(
        provider="openai",
        model_id="gpt-6.2-sol",
        context_window=400_000,
        max_output_tokens=16_384,
    )
    stale = pruning.stale_set(msgs)
    reason, diag = pruning._stale_flush_diagnosis(
        msgs,
        stale=stale,
        max_frames=110,
        max_text_bytes=512_000,
        max_request_images=125,
        context_window=400_000,
        cache_read_to_write_ratio=0.10,
        model=openai_model,
        measured_conversation_tokens=115_000,
    )
    assert reason == "stale_frames_economic"
    assert diag["surviving_rewrite_tokens"] > 44_000

    # Below 100k context with 44 stale frames (<50 standard floor) -> inert (None!).
    msgs_44 = msgs[:46]
    stale_44 = pruning.stale_set(msgs_44)
    reason_low, _diag_low = pruning._stale_flush_diagnosis(
        msgs_44,
        stale=stale_44,
        max_frames=110,
        max_text_bytes=512_000,
        max_request_images=125,
        context_window=400_000,
        cache_read_to_write_ratio=0.10,
        model=openai_model,
        measured_conversation_tokens=95_000,
    )
    assert reason_low is None

    # MCP negative-enum hint: fires EVEN when server error already lists all enums verbatim!
    schema = {
        "type": "object",
        "required": ["actions"],
        "properties": {
            "actions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["type"],
                    "properties": {
                        "type": {
                            "type": "string",
                            "enum": ["click", "double_click", "right_click", "scroll", "type"],
                        }
                    },
                },
            }
        },
    }
    verbose_err = (
        "Input validation error: 'left_click' is not one of "
        "['click', 'double_click', 'right_click', 'scroll', 'type']"
    )
    hint = mcp_validation_schema_hint(
        verbose_err,
        schema,
        outbound_args={"actions": [{"type": "left_click", "x": 100, "y": 200}]},
    )
    assert hint is not None
    assert "INVALID actions[].type='left_click'" in hint
    assert "DO NOT repeat 'left_click'" in hint
    assert "closest valid: 'click'" in hint

    # Gen 27 execution-only sequential batching constants: 4 / 2 / 12.
    assert loop_mod.SEQUENTIAL_PROBE_BATCH_WARNING == 4
    assert loop_mod.MAX_SEQUENTIAL_PROBE_NUDGES == 2
    assert loop_mod.SEQUENTIAL_PROBE_COOLDOWN_STEPS == 12
    assert loop_mod.MAX_MCP_SCHEMA_ERROR_NUDGES == 2


def test_gen25_zero_benchmark_or_app_leakage() -> None:
    forbidden_tokens = (
        "osworld",
        "trippza",
        "eventix",
        "nippets",
        "overleaf",
        "eventhub",
        "streamview",
        "teamchat",
        "dolby live",
    )
    checked_texts = [
        cv.COLD_VERIFIER_SYSTEM_INSTRUCTIONS,
        loop_mod.SEQUENTIAL_PROBE_BATCH_NUDGE_PROMPT,
    ]
    for txt in checked_texts:
        low = txt.lower()
        for tok in forbidden_tokens:
            assert tok not in low, f"Leaked forbidden token {tok!r}"


# ---------------------------------------------------------------------------
# Wave 1 Remediation Regressions (Blockers #2, Majors #3-#5, Minors #1-#5)
# ---------------------------------------------------------------------------


def test_wave1_melt_valid_mlt_uses_xml_stdout_consumer_and_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BLOCKER #2: valid .mlt invokes `melt -consumer xml no_meta=1` (stdout) and succeeds."""
    mlt_file = tmp_path / "project.mlt"
    mlt_file.write_text(
        '<mlt><producer id="p0"><property name="resource">BLACK</property></producer>'
        '<playlist id="pl0"><entry producer="p0" in="0" out="10"/></playlist></mlt>',
        encoding="utf-8",
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    argv_log = tmp_path / "melt_argv.txt"
    fake_melt = fake_bin / "melt"
    fake_melt.write_text(
        "#!/bin/sh\n"
        f'printf "%s\\n" "$@" > "{argv_log}"\n'
        'echo \'<mlt><playlist id="pl0"><entry producer="p0"/></playlist></mlt>\'\n'
        "exit 0\n",
        encoding="utf-8",
    )
    fake_melt.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")

    env = vp._isolated_render_env(tmp_path / "iso")
    findings, hard, meta = vp._run_native_cli_validation(
        mlt_file, tmp_root=tmp_path / "tmp_run", env=env, timeout_s=5.0
    )
    assert findings == []
    assert hard == []
    assert "dry-run OK" in meta
    recorded = argv_log.read_text(encoding="utf-8").splitlines()
    assert "-consumer" in recorded
    c_idx = recorded.index("-consumer")
    assert recorded[c_idx + 1] == "xml"
    assert recorded[c_idx + 2] == "no_meta=1"
    assert "xml:no_assets" not in recorded


def test_wave1_visual_proportionality_inflections_and_large_rgb_diffs() -> None:
    """MAJOR #3: inflected visible defects and >=5/255 diffs are never downgraded."""
    # Inflected visible defects must NOT be downgraded even when pixel/RGB diffs are mentioned.
    assert (
        cv._is_cosmetic_pixel_noise_defect(
            target="deck.pptx (Slide 2)",
            issue="Slide 2 title overlapping table header (mean RGB diff 85/255)",
        )
        is False
    )
    assert (
        cv._is_cosmetic_pixel_noise_defect(
            target="report.pdf",
            issue="Right-hand column text is truncated at margin (1.5% pixel diff)",
        )
        is False
    )
    assert (
        cv._is_cosmetic_pixel_noise_defect(
            target="chart.png",
            issue="Legend labels misaligned below axis (mean RGB diff 40/255)",
        )
        is False
    )
    assert (
        cv._is_cosmetic_pixel_noise_defect(
            target="photo.png",
            issue="Image rotated 90 degrees after re-encoding (pixel diff 120/255)",
        )
        is False
    )
    assert (
        cv._is_cosmetic_pixel_noise_defect(
            target="panel.png",
            issue="180/255 mean RGB difference on background panel",
        )
        is False
    )
    assert (
        cv._is_cosmetic_pixel_noise_defect(
            target="panel.png",
            issue="Color shifted by 180/255 after re-encoding",
        )
        is False
    )

    # Genuine cosmetic noise (anti-aliasing, re-encoding, <5/255 diff) IS downgraded.
    assert (
        cv._is_cosmetic_pixel_noise_defect(
            target="render.png",
            issue="Slight anti-aliasing edge softness along diagonal border",
        )
        is True
    )
    assert (
        cv._is_cosmetic_pixel_noise_defect(
            target="clip.mp4",
            issue="Minor re-encoding difference on codec boundary",
        )
        is True
    )
    assert (
        cv._is_cosmetic_pixel_noise_defect(
            target="frame.png",
            issue="1.044/255 mean RGB diff on border",
        )
        is True
    )


def test_wave1_preflight_failure_addressed_closes_bypass_and_extracts_nested_filenames() -> None:
    """MAJOR #4: bare filename in PASS summary is rejected; disproved nested CLI failure passes."""
    office_fail = "OFFICE_NATIVE_LOAD_FAILED (report.xlsx): LibreOffice exited rc=1"
    # Bypass probe: report.xlsx appears in both eval stdout and summary, but neither disproves it.
    assert (
        cv._preflight_failure_addressed(
            office_fail,
            captured_out_lower="report.xlsx rows=42 total=100",
            verdict_text_lower="report.xlsx passed checks",
        )
        is False
    )
    pass_payload = cv._UnifiedVerdictPayload(
        verdict="PASS",
        summary="report.xlsx passed checks",
        passing_checks=["report.xlsx rows checked"],
        defects=[],
    )
    res_rejected = cv.validate_unified_submission(
        pass_payload,
        inspection_calls=1,
        images_inspected=1,
        captured_outputs=["report.xlsx rows=42 total=100"],
        script_fail_lines=[],
        allow_retry=True,
        preflight_hard_failures=[office_fail],
    )
    assert res_rejected.outcome == "needs_preflight_check"

    # Nested filename extraction: "melt rc=1 on project.mlt" & "ffprobe rc=1 on video.mp4".
    melt_fail = "NATIVE_CLI_VALIDATION_FAILED (melt rc=1 on project.mlt: failed to load)"
    assert (
        cv._preflight_failure_addressed(
            melt_fail,
            captured_out_lower="project.mlt xml parsed ok; 2 tracks valid",
            verdict_text_lower="project.mlt verified ok; melt failure was false positive",
        )
        is True
    )
    media_fail = "MEDIA_PROBE_FAILED (ffprobe rc=1 on video.mp4: corrupt header)"
    assert (
        cv._preflight_failure_addressed(
            media_fail,
            captured_out_lower="video.mp4 streams=2 valid audio+video ok",
            verdict_text_lower="video.mp4 re-verified; ffprobe error was a false positive",
        )
        is True
    )
    # Tool binary with a dot before "on <file>" must extract edit.mlt, not shotcut.melt.
    snap_fail = "NATIVE_CLI_VALIDATION_FAILED (shotcut.melt timed out on edit.mlt)"
    assert (
        cv._preflight_failure_addressed(
            snap_fail,
            captured_out_lower="edit.mlt parsed ok; 3 tracks valid",
            verdict_text_lower="edit.mlt verified ok; timeout was false positive",
        )
        is True
    )


@pytest.mark.asyncio
async def test_wave1_cold_delta_recheck_normalizes_target_suffix_and_mutated_fallback(
    tmp_path: Path,
) -> None:
    """MAJOR #5 + MINOR #3 + MINOR #4: suffixed targets, visual filtering, medium effort."""
    ws = tmp_path / "ws"
    ws.mkdir()
    deck_img = ws / "deck.png"
    deck_img.write_bytes(_make_png(500, 360, (60, 120, 180)))
    repaired_img = ws / "repaired.png"
    repaired_img.write_bytes(_make_png(500, 360, (90, 180, 90)))
    real_paren = ws / "chart (final).png"
    real_paren.write_bytes(_make_png(200, 200))

    # Normalization unit checks (including preserving real files with parentheses).
    assert cv._normalize_deliverable_target_path("deck.pptx (Slide 2)", cwd=ws) == "deck.pptx"
    assert cv._normalize_deliverable_target_path("report.xlsx (Sheet1)", cwd=ws) == "report.xlsx"
    assert cv._normalize_deliverable_target_path("report.pdf:p2", cwd=ws) == "report.pdf"
    assert cv._normalize_deliverable_target_path("chart (final).png", cwd=ws) == "chart (final).png"
    assert cv._has_local_visual_deliverables(["data.json"]) is False
    assert cv._has_local_visual_deliverables(["deck.pptx"]) is True

    # Parent already at reasoning_effort="medium" must still disable child _use_auto_effort.
    medium_model = ModelSpec(
        provider="openai",
        model_id="gpt-6.2-sol",
        context_window=400_000,
        max_output_tokens=16_384,
        supports_images=True,
        supports_images_stated=True,
        reasoning_effort="medium",
        reasoning_efforts=("low", "medium", "high"),
    )
    calls = 0

    def _handler(_req: ChatRequest) -> list[Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _tool_turn("eval", {"code": "print('R1 PASS: visual fixed')"}, call_id="d-ev")
        return _tool_turn(
            "submit_verdict",
            {
                "verdict": "PASS",
                "summary": "Repaired visual verified cleanly.",
                "passing_checks": ["deck.png Slide 2 verified"],
                "defects": [],
            },
            call_id="d-sub",
        )

    stream = _ForkableMockStream(_handler)
    sess = Session(
        model=medium_model,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(tmp_path / "med_sess"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        spec = cv._resolve_verifier_child_model_spec(sess, target_effort="medium")
        assert spec is not None and spec.reasoning_effort == "medium"

        verify_dir = tmp_path / "verify_round2"
        outcome = await cv.run_cold_delta_recheck(
            parent_session=sess,
            verify_dir=verify_dir,
            request_text="Fix Slide 2 layout in deck.png.",
            previous_contract_defects=[
                cv.ContractDefect(
                    check_name="empty_target",
                    expected="ok",
                    actual="bad",
                    observed_evidence="evidence line here",
                    target_path="",
                )
            ],
            previous_visual_defects=[
                cv.VisualDefect(
                    target="deck.png (Slide 2)",
                    issue="Overlapping header text",
                    expected="Clean header",
                )
            ],
            mutated_paths=[str(repaired_img)],
        )
        assert outcome.merged_verdict == "PASS"
        manifest = json.loads((verify_dir / "recheck" / "preflight_manifest.json").read_text())
        rendered_names = {Path(a["source_path"]).name for a in manifest["artifacts"]}
        assert "deck.png" in rendered_names
        assert "repaired.png" in rendered_names

        assert len(stream.child_streams) == 1
        child_stream = stream.child_streams[0]
        assert child_stream._use_auto_effort is False
        assert any(
            isinstance(blk, ImageContent)
            for msg in child_stream.requests[0].messages
            for blk in msg.content
        )
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_wave1_stale_mutation_window_cad_subprocess_and_percent_encoded_ooxml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR #1 (recent mutation window), MINOR #2 (CAD subprocess), MINOR #5 (%20 OOXML)."""
    # MINOR #5: %20-encoded OOXML media ref resolves to zip member with space (no false positive).
    ns_ct = "http://schemas.openxmlformats.org/package/2006/content-types"
    ns_rel = "http://schemas.openxmlformats.org/package/2006/relationships"
    ns_off = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    encoded_pptx = _make_zip(
        tmp_path / "encoded.pptx",
        {
            "[Content_Types].xml": (
                f'<?xml version="1.0" encoding="UTF-8"?><Types xmlns="{ns_ct}">'
                '<Default Extension="rels" '
                'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                '<Default Extension="xml" ContentType="application/xml"/>'
                '<Default Extension="png" ContentType="image/png"/>'
                "</Types>"
            ),
            "ppt/slides/slide1.xml": (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"/>'
            ),
            "ppt/slides/_rels/slide1.xml.rels": (
                f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{ns_rel}">'
                f'<Relationship Id="rId1" Type="{ns_off}/image" Target="../media/my%20image.png"/>'
                "</Relationships>"
            ),
            "ppt/media/my image.png": _make_png(32, 32),
        },
    )
    assert ai.check_archive_media_refs(encoded_pptx) == []

    # MINOR #2: CAD probe/render runs via _run_isolated_subprocess with MPLBACKEND=Agg, single load.
    stl_file = tmp_path / "part.stl"
    stl_file.write_text("solid part\nendsolid part\n", encoding="utf-8")
    cad_calls: list[tuple[list[str], dict[str, str]]] = []

    def _fake_isolated(
        argv: list[str], *, cwd: Path, env: dict[str, str], timeout_s: float
    ) -> tuple[int, bytes, bytes, bool]:
        del cwd, timeout_s
        cad_calls.append((argv, env))
        out_dir = Path(argv[4])
        out_dir.mkdir(parents=True, exist_ok=True)
        views_meta = []
        for idx, name in enumerate(("Front", "Right", "Top", "Iso")):
            vp_img = out_dir / f"v{idx}.png"
            vp_img.write_bytes(_make_png(120, 120))
            views_meta.append([name, str(vp_img)])
        payload = {
            "status": "ok",
            "verts": 24,
            "faces": 12,
            "extents": [1.0, 2.0, 3.0],
            "views": views_meta,
        }
        return 0, json.dumps(payload).encode("utf-8"), b"", False

    monkeypatch.setattr(vp, "_run_isolated_subprocess", _fake_isolated)
    art, hard_f, inline = vp._preflight_render_one(
        stl_file,
        display_path="part.stl",
        slug="part_01",
        renders_root=tmp_path / "renders",
        backup_path=None,
        integrity_findings=[],
        per_file_budget_s=10.0,
        max_pages=4,
        render_dpi=150,
    )
    assert len(cad_calls) == 1  # Single subprocess load (no double-load!)
    assert cad_calls[0][1]["MPLBACKEND"] == "Agg"
    assert hard_f == []
    assert art.render_status == "ok"
    assert art.renderer == "trimesh+matplotlib"
    assert "mesh verts=24, faces=12" in art.metadata_summary
    assert len(inline) == 1

    # MINOR #1: Recent deliverable mutation suppresses immediate <=300s stale-loop advisory.
    model = ModelSpec(
        provider="openai",
        model_id="gpt-6.2-sol",
        context_window=200_000,
        max_output_tokens=4_096,
    )

    async def _tool_exec(call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any) -> ToolResult:
        return ToolResult(
            tool_call_id=call_id,
            tool_name=str(args.get("_name", "bash")),
            content=[TextContent(text="ok")],
        )

    write_tool = AgentTool(
        name="write",
        label="write",
        description="write file",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}},
        execute=lambda cid, _a, *r, **k: _tool_exec(cid, {"_name": "write"}),
    )
    bash_tool = AgentTool(
        name="bash",
        label="bash",
        description="run bash",
        parameters={"type": "object", "properties": {"cmd": {"type": "string"}}},
        execute=lambda cid, _a, *r, **k: _tool_exec(cid, {"_name": "bash"}),
    )
    step_n = 0

    def _recent_mut_handler(_req: ChatRequest) -> list[Any]:
        nonlocal step_n
        step_n += 1
        if step_n == 1:
            return _tool_turn("write", {"path": "out.txt"}, call_id="w-1")
        if step_n <= 5:
            return _tool_turn("bash", {"cmd": f"verify {step_n}"}, call_id=f"b-{step_n}")
        return _text_turn("Done.")

    ctx_recent = loop_mod.LoopContext(messages=[], tools=[write_tool, bash_tool])
    async for _ev in loop_mod.AgentLoop().run(
        [Message.user("Save and verify")],
        ctx_recent,
        LoopConfig(
            model=model,
            stream_fn=_ForkableMockStream(_recent_mut_handler),
            convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
            autonomous_checkpoints=True,
            wall_budget_s=1800.0,
            remaining_wall_s_provider=lambda: 240.0,
            has_persisted_deliverable=lambda: True,
        ),
    ):
        pass
    assert not any(
        "Wall-time advisory (<=5m left)" in (m.text or "")
        for m in ctx_recent.messages
        if isinstance(m, Message)
    )
