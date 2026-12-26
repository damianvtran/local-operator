"""Gen 32 architecture unit tests — structural accuracy, cold verifier depth & compaction polish.

Covers all 4 Gen 32 pillars:
- Pillar 1: Cold Verifier depth (4 base turns / 9 max reqs, fast clean exit, 7-turn ceiling),
  eval_worker.py-free RO-eval env/PYTHONPATH/bypass_cache/lo_profile fixes, 1-shot
  anti-rationalization PASS gate & Round-2 coupled-artifact recheck directive,
  verifier_preview open_browser_tabs bug fix, and read-only same-origin ``peek_url``.
- Pillar 2: Native MLT track/producer schema integrity (``MLT_INVALID_TRACK_SCHEMA``,
  including color/generator producers omitting ``in="..."`` when ``out="..."`` is set) and
  $0 deterministic ``build_structural_preservation_diff`` (.xlsx, .tex, .md, .pptx).
- Pillar 3: Pass (e) ``eval`` ``{"_elided": ...}`` wire compatibility across all 6 serializers
  + Transcript & Mobile DurableFoldCache (``lost_money_rows() == False``), ultra-slim pruned
  frame stubs (preserving ``read`` file-path captions), and unstranded ``min_index=0`` flush
  (preserving Radient Saver frozen frontier and ``flush=False`` immutability).
- Pillar 4: Repair Rule #5 unpaid-leg scope, <100k 1-shot +4 active-progress repair grace
  (strictly capped at 10 for >=100k and no-op for uncapped #5622), $0 pre-CV Pattern-5
  abandoned-transaction check, escalating GUI-wait clamp (strictly #5622-isolated, zero
  mutation of stored assistant ToolCall), 1-shot full-screen ``desktop_inspect_region`` tip,
  and atomic-replace guard in late-wall advisories.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import subprocess
import sys
import zipfile
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from local_operator.compaction import CompactionSettings, pruning
from local_operator.harness import artifact_integrity as ai
from local_operator.harness import completion_gate as cg
from local_operator.harness import contract_verifier as cv
from local_operator.harness import loop as loop_mod
from local_operator.harness import request_admission as ra
from local_operator.harness import verifier_browser as vb
from local_operator.harness import verifier_preview as vp
from local_operator.harness.artifact_ledger import ExecutionArtifactLedger
from local_operator.harness.loop import AgentLoop, LoopConfig, LoopContext
from local_operator.harness.types import (
    AgentTool,
    CapturedFrame,
    ChatRequest,
    ImageContent,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamToolCallDelta,
    TextContent,
    ToolCall,
    ToolContext,
    ToolResult,
    Usage,
)
from local_operator.mobile import durable as mobile_durable
from local_operator.providers.bedrock.client import BedrockAnthropicClient
from local_operator.providers.bedrock.converse import project_conversation
from local_operator.providers.bedrock.models import capabilities_for
from local_operator.providers.clients import (
    AnthropicClient,
    GoogleClient,
    _message_to_openai,
    _messages_to_openai_responses,
)
from local_operator.providers.replay import (
    credential_scope,
    native_payload,
    replay_items,
)
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.tools import eval as eval_tool

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_png(
    width: int = 120, height: int = 80, color: tuple[int, int, int] = (40, 90, 140)
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _tool_turn(calls: list[tuple[str, dict[str, Any], str]]) -> list[Any]:
    events: list[Any] = [
        StreamToolCallDelta(
            index=idx,
            id=cid,
            name=name,
            argument_delta=json.dumps(args),
        )
        for idx, (name, args, cid) in enumerate(calls)
    ]
    events.append(
        StreamEndEvent(
            stop_reason="tool_use",
            usage=Usage(input_tokens=150, output_tokens=50),
        )
    )
    return events


class _ForkableCaptureStream:
    """Minimal forkable fake stream for Session / Cold Verifier tests."""

    def __init__(
        self,
        handler: Callable[[ChatRequest], list[Any]],
        *,
        fork_log: list[dict[str, Any]] | None = None,
    ) -> None:
        self._handler = handler
        self.requests: list[ChatRequest] = []
        self.fork_log: list[dict[str, Any]] = fork_log if fork_log is not None else []

    def fork(
        self,
        session_key: str,
        *,
        inherit_route_state: bool = False,
        primary_selector: str | None = None,
        cache_lineage_id: str | None = None,
    ) -> _ForkableCaptureStream:
        self.fork_log.append(
            {
                "session_key": session_key,
                "inherit_route_state": inherit_route_state,
                "primary_selector": primary_selector,
                "cache_lineage_id": cache_lineage_id,
            }
        )
        return _ForkableCaptureStream(self._handler, fork_log=self.fork_log)

    def __call__(self, request: ChatRequest, _signal: Any = None) -> AsyncIterator[Any]:
        self.requests.append(request)
        events = self._handler(request)

        async def _gen() -> AsyncIterator[Any]:
            for ev in events:
                yield ev

        return _gen()

    async def close(self) -> None:
        return None


def _write_minimal_xlsx(
    path: Path,
    sheets: list[tuple[str, list[tuple[str, str]]]],
) -> None:
    """Write a valid minimal OOXML .xlsx with sharedStrings and cell labels."""
    shared: list[str] = []
    shared_idx: dict[str, int] = {}

    def _intern(val: str) -> int:
        if val not in shared_idx:
            shared_idx[val] = len(shared)
            shared.append(val)
        return shared_idx[val]

    sheet_xmls: list[tuple[str, str]] = []
    wb_sheet_tags: list[str] = []
    wb_rel_tags: list[str] = []
    for idx, (name, cells) in enumerate(sheets, start=1):
        rows_by_num: dict[int, list[tuple[str, int]]] = {}
        for ref, text_val in cells:
            digits = "".join(ch for ch in ref if ch.isdigit())
            rnum = int(digits) if digits else 1
            rows_by_num.setdefault(rnum, []).append((ref, _intern(text_val)))
        row_xml_parts: list[str] = []
        for rnum in sorted(rows_by_num):
            c_tags = "".join(
                f'<c r="{ref}" t="s"><v>{sidx}</v></c>' for ref, sidx in rows_by_num[rnum]
            )
            row_xml_parts.append(f'<row r="{rnum}">{c_tags}</row>')
        ws_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<sheetData>{"".join(row_xml_parts)}</sheetData>'
            "</worksheet>"
        )
        sheet_xmls.append((f"xl/worksheets/sheet{idx}.xml", ws_xml))
        wb_sheet_tags.append(
            f'<sheet name="{name}" sheetId="{idx}" '
            f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            f'r:id="rId{idx}"/>'
        )
        wb_rel_tags.append(
            f'<Relationship Id="rId{idx}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{idx}.xml"/>'
        )

    ss_items = "".join(f"<si><t>{s}</t></si>" for s in shared)
    ss_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"{ss_items}</sst>"
    )
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheets>{"".join(wb_sheet_tags)}</sheets></workbook>'
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'{"".join(wb_rel_tags)}</Relationships>'
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/sharedStrings.xml", ss_xml)
        for member, content in sheet_xmls:
            zf.writestr(member, content)


def _write_minimal_pptx(path: Path, slide_specs: list[tuple[int, int]]) -> None:
    """Write a minimal valid OOXML .pptx with ``(shape_count, image_count)`` per slide."""
    sld_id_tags: list[str] = []
    pres_rel_tags: list[str] = []
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, (shapes, images) in enumerate(slide_specs, start=1):
            sld_id_tags.append(
                f'<p:sldId id="{255 + idx}" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
                f'r:id="rId{idx}"/>'
            )
            pres_rel_tags.append(
                f'<Relationship Id="rId{idx}" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
                f'Target="slides/slide{idx}.xml"/>'
            )
            sp_tags = "".join(
                f'<p:sp><p:nvSpPr><p:cNvPr id="{k + 2}" name="Shape {k}"/>'
                "<p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr/></p:sp>"
                for k in range(shapes)
            )
            pic_tags = "".join(
                f'<p:pic><p:nvPicPr><p:cNvPr id="{100 + k}" name="Pic {k}"/>'
                "<p:cNvPicPr/><p:nvPr/></p:nvPicPr>"
                f'<p:blipFill><a:blip r:embed="rImg{k}"/></p:blipFill><p:spPr/></p:pic>'
                for k in range(images)
            )
            slide_xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                f"<p:cSld><p:spTree>{sp_tags}{pic_tags}</p:spTree></p:cSld></p:sld>"
            )
            zf.writestr(f"ppt/slides/slide{idx}.xml", slide_xml)
            if images > 0:
                img_rel_type = (
                    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
                )
                img_rels = "".join(
                    f'<Relationship Id="rImg{k}" '
                    f'Type="{img_rel_type}" '
                    f'Target="../media/image{idx}_{k}.png"/>'
                    for k in range(images)
                )
                zf.writestr(
                    f"ppt/slides/_rels/slide{idx}.xml.rels",
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    "<Relationships "
                    'xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    f"{img_rels}</Relationships>",
                )
        pres_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            f'<p:sldIdLst>{"".join(sld_id_tags)}</p:sldIdLst></p:presentation>'
        )
        pres_rels = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'{"".join(pres_rel_tags)}</Relationships>'
        )
        zf.writestr("ppt/presentation.xml", pres_xml)
        zf.writestr("ppt/_rels/presentation.xml.rels", pres_rels)


# ---------------------------------------------------------------------------
# Pillar 1 Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen32_p1_cv_depth_arithmetic_clean_fast_pass_and_7_turn_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cv.COLD_VERIFIER_MAX_INSPECTION_TURNS == 4
    assert cv.COLD_VERIFIER_MAX_REQUESTS == 9
    assert cv.COLD_DELTA_RECHECK_MAX_REQUESTS == 4
    assert cv.COLD_VERIFIER_TARGET_EFFORT == "medium"

    ws = tmp_path / "ws_cv_depth"
    ws.mkdir()
    (ws / "deliverable.txt").write_text("ok=1\n", encoding="utf-8")

    model = ModelSpec(
        provider="openai",
        model_id="gpt-6.2-sol",
        context_window=400_000,
        supports_prompt_cache=True,
    )

    # 1. Clean PASS exits in 2 requests ($0 extra cost) with static lop-cv-<16hex> cache key.
    fast_turns = {"n": 0}

    def _fast_pass_handler(_req: ChatRequest) -> list[Any]:
        fast_turns["n"] += 1
        if fast_turns["n"] == 1:
            return _tool_turn([("eval", {"code": "print('R1 PASS: ok=1')"}, "ev-1")])
        return _tool_turn(
            [
                (
                    "submit_verdict",
                    {
                        "verdict": "PASS",
                        "summary": "All requirements verified cleanly.",
                        "passing_checks": ["R1"],
                        "defects": [],
                    },
                    "sv-1",
                )
            ]
        )

    stream_fast = _ForkableCaptureStream(_fast_pass_handler)
    sess_fast = Session(
        model=model,
        stream_fn=stream_fast,
        tools=[],
        transcript=Transcript(tmp_path / "s_fast"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        out_fast = await cv.run_cold_adversarial_verification(
            parent_session=sess_fast,
            request_text="Verify deliverable.txt.",
            mutated_entries=["deliverable.txt (5 B)"],
        )
        assert out_fast.merged_verdict == "PASS"
        assert out_fast.h1.requests == 2
        assert any(
            isinstance(entry.get("cache_lineage_id"), str)
            and entry["cache_lineage_id"].startswith("lop-cv-")
            for entry in stream_fast.fork_log
        )
        cv.cleanup_contract_dir(out_fast.contract_dir)
    finally:
        await sess_fast.dispose()

    # 2. Multi-source deep inspection reaches 4 base + 3 adaptive = 7 inspection turns
    #    (solo browser +1, crash recovery +1, FAIL-confirm +1), refuses Turn 8 cleanly,
    #    and settles submit_verdict inside reserved_verdict_slots=2 (0 fail_open_no_verdict).
    def _fake_browser(**_kw: Any) -> AgentTool:
        async def _exec(cid: str, _a: dict[str, Any], *_r: Any) -> ToolResult:
            return ToolResult(
                tool_call_id=cid,
                tool_name="browser_inspect",
                content=[TextContent(text="Tab 0: loaded")],
            )

        return AgentTool(name="browser_inspect", label="BI", description="bi", execute=_exec)

    monkeypatch.setattr(cv, "build_browser_inspect_tool", _fake_browser)
    deep_state: dict[str, Any] = {"n": 0, "refused": None}

    def _deep_handler(req: ChatRequest) -> list[Any]:
        deep_state["n"] += 1
        t = deep_state["n"]
        if any(
            isinstance(b, TextContent) and "HARD STOP" in (b.text or "")
            for m in req.messages
            if isinstance(m, Message) and m.role == "tool"
            for b in m.content
        ):
            if deep_state["refused"] is None:
                deep_state["refused"] = t - 1
            return _tool_turn(
                [
                    (
                        "submit_verdict",
                        {
                            "verdict": "PASS",
                            "summary": "All 7 inspection turns verified.",
                            "passing_checks": ["R1"],
                            "defects": [],
                        },
                        f"sv-deep-{t}",
                    )
                ]
            )
        if t == 1:
            return _tool_turn([("browser_inspect", {"target": "0"}, "b-1")])
        if t == 2:
            return _tool_turn([("eval", {"code": "raise ImportError('missing dep')"}, "e-2")])
        if t == 3:
            return _tool_turn(
                [("eval", {"code": "print('R1 FAIL: check_x | EXPECTED=2 | ACTUAL=1')"}, "e-3")]
            )
        return _tool_turn([("eval", {"code": f"print('R{t} PASS: ok')"}, f"e-{t}")])

    sess_deep = Session(
        model=model,
        stream_fn=_ForkableCaptureStream(_deep_handler),
        tools=[],
        transcript=Transcript(tmp_path / "s_deep"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        out_deep = await cv.run_cold_adversarial_verification(
            parent_session=sess_deep,
            request_text="Verify deliverable.txt and browser.",
            mutated_entries=["deliverable.txt (5 B)"],
            open_browser_tabs=[{"index": "0", "title": "App", "url": "http://127.0.0.1:8080/"}],
        )
        assert out_deep.merged_verdict == "PASS"
        assert out_deep.h1.outcome != "fail_open_no_verdict"
        assert deep_state["refused"] == 8
        assert out_deep.h1.requests <= cv.COLD_VERIFIER_MAX_REQUESTS
        cv.cleanup_contract_dir(out_deep.contract_dir)
    finally:
        await sess_deep.dispose()


@pytest.mark.asyncio
async def test_gen32_p1_ro_eval_env_pythonpath_bypass_cache_and_lo_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 0. Forbidden file check: eval_worker.py MUST remain 100% untouched.
    worker_diff = subprocess.run(
        ["git", "diff", "--", "local_operator/tools/eval_worker.py"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert worker_diff == ""

    # 1. Manifest explicitly documents ro_render_pages + direct soffice profile/HOME args.
    manifest = eval_tool.RuntimeCapabilities(
        python_executable=sys.executable,
        python_installed=("PIL",),
        python_missing=("nibabel",),
        cli_available=("soffice",),
    ).format_verifier_manifest()
    assert "ro_render_pages(path, dpi=150)" in manifest
    assert "lo_profile" in manifest
    assert "lo_home" in manifest

    # 2. _discover_ro_extra_site_packages & _apply_ro_pythonpath:
    #    - strips PYTHONNOUSERSITE
    #    - excludes paths inside ro_root and lop's own private venv
    #    - includes exact-ABI workspace/user site-packages
    major, minor = sys.version_info[0], sys.version_info[1]
    py_xy = f"python{major}.{minor}"
    ws = tmp_path / "ws_ro"
    ws.mkdir()
    ro_root = tmp_path / "ro_scratch"
    ro_root.mkdir()
    inside_ro_site = ro_root / "evil_site"
    inside_ro_site.mkdir()

    fake_home = tmp_path / "fake_home"
    if os.name == "nt":
        user_site = fake_home / "AppData" / "Python" / f"Python{major}{minor}" / "site-packages"
    else:
        user_site = fake_home / ".local" / "lib" / py_xy / "site-packages"
    user_site.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    ext_venv = ws / ".venv"
    (ext_venv / "pyvenv.cfg").parent.mkdir(parents=True, exist_ok=True)
    (ext_venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    ws_site = (
        ext_venv / "Lib" / "site-packages"
        if os.name == "nt"
        else ext_venv / "lib" / py_xy / "site-packages"
    )
    ws_site.mkdir(parents=True)

    resolved_ext = eval_tool._ResolvedPython(
        executable=str(ext_venv / "bin" / "python"),
        version=(major, minor),
        is_self=False,
    )
    env_dict: dict[str, str] = {
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": str(inside_ro_site),
        "APPDATA": str(fake_home / "AppData"),
    }
    eval_tool._apply_ro_pythonpath(env_dict, resolved=resolved_ext, cwd=str(ws), ro_root=ro_root)
    assert "PYTHONNOUSERSITE" not in env_dict
    py_entries = env_dict.get("PYTHONPATH", "").split(os.pathsep)
    real_entries = {os.path.realpath(p) for p in py_entries if p}
    assert os.path.realpath(str(ws_site)) in real_entries
    assert os.path.realpath(str(user_site)) in real_entries
    assert os.path.realpath(str(inside_ro_site)) not in real_entries
    # Never includes lop's private sys.prefix site-packages when running in a venv.
    if os.path.realpath(sys.prefix) != os.path.realpath(sys.base_prefix):
        assert all(
            not eval_tool._is_path_within(entry, os.path.realpath(sys.prefix))
            for entry in real_entries
        )

    # 3. Live RO-eval spawn creates lo_profile / lo_home / state / numba dirs and exports env vars.
    ro_dir = tmp_path / "ro_live"
    ro_dir.mkdir()
    ro_tool = eval_tool.build_readonly_eval_tool(ro_dir)
    ctx = ToolContext(cwd=str(ws), session_id="gen32-ro-env")
    try:
        res = await ro_tool.execute(
            "call-ro-env",
            {
                "code": (
                    "import json, os\n"
                    "keys = ['XDG_STATE_HOME', 'NUMBA_CACHE_DIR', "
                    "'MPLBACKEND', 'SAL_USE_VCLPLUGIN']\n"
                    "print('ENV_JSON:' + json.dumps({k: os.environ.get(k, '') for k in keys}))\n"
                )
            },
            None,
            None,
            ctx,
        )
        assert not res.is_error, res.text
        env_line = next(
            ln.split("ENV_JSON:", 1)[1] for ln in res.text.splitlines() if "ENV_JSON:" in ln
        )
        env_seen = json.loads(env_line)
        assert env_seen["MPLBACKEND"] == "Agg"
        assert env_seen["SAL_USE_VCLPLUGIN"] == "svp"
        assert env_seen["XDG_STATE_HOME"].startswith(str(ro_dir.resolve()))
        assert env_seen["NUMBA_CACHE_DIR"].startswith(str(ro_dir.resolve()))
        assert (ro_dir / "lo_profile").is_dir()
        assert (ro_dir / "lo_home").is_dir()
        assert (ro_dir / "state").is_dir()
    finally:
        for key in list(eval_tool._KERNELS.keys()):
            await eval_tool._close_kernel(eval_tool._KERNELS[key])
        eval_tool._KERNELS.clear()

    # 4. probe_eval_runtime_capabilities(..., bypass_cache=True) observes fresh installs.
    probe_dir = tmp_path / "probe_ws"
    probe_dir.mkdir()
    fake_find_state = {"has_nibabel": False}
    orig_find_spec = eval_tool.importlib.util.find_spec

    def _mock_find_spec(name: str, *a: Any, **kw: Any) -> Any:
        if name == "nibabel":
            return object() if fake_find_state["has_nibabel"] else None
        return orig_find_spec(name, *a, **kw)

    monkeypatch.setattr(eval_tool.importlib.util, "find_spec", _mock_find_spec)
    caps_before = eval_tool.probe_eval_runtime_capabilities(str(probe_dir), bypass_cache=True)
    assert "nibabel" in caps_before.python_missing

    fake_find_state["has_nibabel"] = True
    caps_cached = eval_tool.probe_eval_runtime_capabilities(str(probe_dir), bypass_cache=False)
    assert "nibabel" in caps_cached.python_missing  # stale cache still returned without bypass
    caps_fresh = eval_tool.probe_eval_runtime_capabilities(str(probe_dir), bypass_cache=True)
    assert "nibabel" in caps_fresh.python_installed


def test_gen32_p1_anti_rationalization_pass_gate_and_r2_coupled_artifact() -> None:
    # 1. Confessed unresolved issue -> rejected ONCE on allow_retry=True.
    p_unres = cv._UnifiedVerdictPayload(
        verdict="PASS",
        summary="Checked primary file; 2 points remain unresolved in the table.",
        passing_checks=["R1"],
        defects=[],
    )
    v_unres = cv.validate_unified_submission(
        p_unres,
        inspection_calls=1,
        images_inspected=0,
        captured_outputs=("R1 PASS: ok",),
        script_fail_lines=(),
        allow_retry=True,
    )
    assert v_unres.outcome == "needs_rationalization_review"
    assert v_unres.needs_retry_prompt is not None
    assert "hard_violation" in v_unres.needs_retry_prompt

    # Anti-loop guarantee: allow_retry=False accepts without looping.
    v_unres_2 = cv.validate_unified_submission(
        p_unres,
        inspection_calls=1,
        images_inspected=0,
        captured_outputs=("R1 PASS: ok",),
        script_fail_lines=(),
        allow_retry=False,
    )
    assert v_unres_2.outcome == "pass"

    # 2. Dismissive rationalization + concrete non-zero spatial offset -> caught!
    p_offset = cv._UnifiedVerdictPayload(
        verdict="PASS",
        summary="Header box is 6 px above the requested guide, close enough for PASS.",
        passing_checks=["R1"],
        defects=[],
    )
    v_offset = cv.validate_unified_submission(
        p_offset,
        inspection_calls=1,
        images_inspected=1,
        captured_outputs=("R1 PASS: ok",),
        script_fail_lines=(),
        allow_retry=True,
    )
    assert v_offset.outcome == "needs_rationalization_review"

    # 3. Zero FP on negated/clean summaries and 0-px exact matches.
    for clean_summary in (
        "All checks verified; no issues remain unresolved and zero defects remain open.",
        "All layout coordinates match with 0 px offset and exact alignment.",
        "Verified all 8 requirements directly against disk deliverables.",
    ):
        p_ok = cv._UnifiedVerdictPayload(
            verdict="PASS",
            summary=clean_summary,
            passing_checks=["R1"],
            defects=[],
        )
        v_ok = cv.validate_unified_submission(
            p_ok,
            inspection_calls=1,
            images_inspected=1,
            captured_outputs=("R1 PASS: ok",),
            script_fail_lines=(),
            allow_retry=True,
        )
        assert v_ok.outcome == "pass", f"False trigger on clean summary: {clean_summary!r}"

    # 4. Prompt surfaces contain anti-rationalization + Round-2 coupled-artifact directives.
    assert (
        "Never rationalize away an observed unresolved issue"
        in cv.COLD_VERIFIER_SYSTEM_INSTRUCTIONS
    )
    assert "peek_url" in cv.COLD_VERIFIER_SYSTEM_INSTRUCTIONS
    assert "same_origin_get" in cv.COLD_VERIFIER_SYSTEM_INSTRUCTIONS
    assert "peek_url" in cv._BROWSER_INSPECT_PARAMETERS["properties"]


@pytest.mark.asyncio
async def test_gen32_p1_r2_coupled_artifact_prompt_and_browser_peek_url_and_preflight_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Round-2 delta prompt carries the coupled-artifact verification directive.
    ws = tmp_path / "ws_r2"
    ws.mkdir()
    (ws / "seg.nii").write_bytes(b"data")
    captured_r2_prompt: list[str] = []

    def _r2_handler(req: ChatRequest) -> list[Any]:
        if not captured_r2_prompt:
            captured_r2_prompt.append("\n".join(m.text for m in req.messages))
            return _tool_turn([("eval", {"code": "print('R1 PASS: seg + report synced')"}, "r2-1")])
        return _tool_turn(
            [
                (
                    "submit_verdict",
                    {
                        "verdict": "PASS",
                        "summary": "Repaired artifact and companion report verified.",
                        "passing_checks": ["R1"],
                        "defects": [],
                    },
                    "r2-sv",
                )
            ]
        )

    model = ModelSpec(provider="openai", model_id="gpt-6.2-sol", context_window=400_000)
    sess_r2 = Session(
        model=model,
        stream_fn=_ForkableCaptureStream(_r2_handler),
        tools=[],
        transcript=Transcript(tmp_path / "s_r2"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        out_r2 = await cv.run_cold_delta_recheck(
            parent_session=sess_r2,
            request_text="Repair segmentation and update report.json.",
            previous_contract_defects=(
                cv.ContractDefect(
                    check_name="seg_volume",
                    spec_quote="Match volume",
                    expected="120",
                    actual="100",
                    observed_evidence="FAIL: 100 != 120",
                ),
            ),
            mutated_paths=["seg.nii"],
        )
        assert out_r2.merged_verdict == "PASS"
        assert "companion report" in captured_r2_prompt[0]
        cv.cleanup_contract_dir(out_r2.contract_dir)
    finally:
        await sess_r2.dispose()

    # 2. Latent verifier_preview.py:4298 fix: open_browser_tabs IS forwarded to
    #    pre_capture_browser_snapshot_to_dir and materializes browser_snapshot.json!
    verify_dir = tmp_path / "verify_preflight"
    verify_dir.mkdir()
    seen_tabs_arg: list[Any] = []

    async def _fake_pre_capture(
        vdir: Path,
        *,
        open_browser_tabs: Any = (),
        needs_visual_audit: bool = False,
        secrets: Any = (),
        ports: Any = None,
    ) -> tuple[Path | None, str, list[Path]]:
        del needs_visual_audit, secrets, ports
        seen_tabs_arg.append(list(open_browser_tabs))
        if not open_browser_tabs:
            return None, "", []
        snap = vdir / "browser_snapshot.json"
        snap.write_text('{"tabs": [{"index": 0, "title": "Bookings"}]}', encoding="utf-8")
        return snap, "Tab 0: Bookings", []

    monkeypatch.setattr(vb, "pre_capture_browser_snapshot_to_dir", _fake_pre_capture)
    bundle = await vp.pre_capture_verifier_artifacts(
        verify_dir,
        candidate_paths=(),
        open_browser_tabs=["Bookings http://127.0.0.1:8080/"],
        needs_visual_audit=False,
    )
    assert seen_tabs_arg == [["Bookings http://127.0.0.1:8080/"]]
    assert bundle.browser_snapshot_path is not None
    assert bundle.browser_snapshot_path.is_file()

    # 3. browser_inspect(..., peek_url=...) security + cleanup invariants.
    tab = vb.CdpTabInfo(
        index=0,
        port=9222,
        title="Home",
        url="http://127.0.0.1:8080/index.html",
        ws_url="ws://127.0.0.1:9222/devtools/page/1",
    )
    monkeypatch.setattr(vb, "_discover_loopback_cdp_tabs", lambda **_kw: ((tab,), (9222,), None))
    monkeypatch.setattr(
        vb,
        "_fetch_browser_ws_url_loopback",
        lambda _p, _t: ("ws://127.0.0.1:9222/devtools/browser/abc", None),
    )

    # 3a. Rejects cross-origin, file://, mutating paths, and target='all'/'list'.
    for bad_target, bad_url in (
        ("all", "/bookings.html"),
        ("list", "/bookings.html"),
        ("0", "https://evil.example/steal"),
        ("0", "file:///etc/passwd"),
        ("0", "/logout"),
        ("0", "/api/pay"),
        ("0", "/orders/delete"),
    ):
        res_bad = await vb.inspect_local_browser(bad_target, peek_url=bad_url)
        assert not res_bad.ok
        assert res_bad.not_dispatched is True

    # 3b. Valid same-origin peek_url scrubs secrets & inline auth, enforces <=4 KiB cap,
    #     and closes temporary background target unconditionally!
    ws_calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeWs:
        def __init__(self, *, final_url: str, body_text: str, fail_on_dom: bool = False) -> None:
            self._final_url = final_url
            self._body_text = body_text
            self._fail_on_dom = fail_on_dom
            self._queue: list[str] = []

        async def __aenter__(self) -> _FakeWs:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def send(self, raw: str) -> None:
            req = json.loads(raw)
            mid = req["id"]
            method = req["method"]
            params = req.get("params") or {}
            sid = req.get("sessionId")
            ws_calls.append((method, params))
            if method == "Target.createTarget":
                self._queue.append(json.dumps({"id": mid, "result": {"targetId": "tmp-tab-1"}}))
            elif method == "Target.attachToTarget":
                self._queue.append(json.dumps({"id": mid, "result": {"sessionId": "sess-1"}}))
            elif method in ("Page.enable", "Page.navigate", "Target.closeTarget"):
                self._queue.append(json.dumps({"id": mid, "sessionId": sid, "result": {}}))
            elif method == "Runtime.evaluate":
                expr = str(params.get("expression") or "")
                if "document.readyState" in expr:
                    self._queue.append(
                        json.dumps(
                            {
                                "id": mid,
                                "sessionId": sid,
                                "result": {
                                    "result": {
                                        "value": {
                                            "ready": "complete",
                                            "href": self._final_url,
                                        }
                                    }
                                },
                            }
                        )
                    )
                elif self._fail_on_dom:
                    raise asyncio.TimeoutError("simulated dom timeout")
                else:
                    self._queue.append(
                        json.dumps(
                            {
                                "id": mid,
                                "sessionId": sid,
                                "result": {
                                    "result": {
                                        "value": {
                                            "title": "Bookings",
                                            "url": self._final_url,
                                            "text": self._body_text,
                                        }
                                    }
                                },
                            }
                        )
                    )

        async def recv(self) -> str:
            return self._queue.pop(0)

    import websockets.asyncio.client as ws_client_mod

    long_body = "Leg 2 pending_payment token=SUPERSECRET_VAL Bearer abcdef123456 " + (
        "padding_text " * 500
    )
    monkeypatch.setattr(
        ws_client_mod,
        "connect",
        lambda *_a, **_kw: _FakeWs(
            final_url="http://127.0.0.1:8080/bookings.html",
            body_text=long_body,
        ),
    )
    res_ok = await vb.inspect_local_browser(
        "0",
        peek_url="/bookings.html",
        secrets=("SUPERSECRET_VAL",),
    )
    assert res_ok.ok
    assert res_ok.images == []
    assert len(res_ok.summary) <= vb.MAX_PEEK_URL_TEXT_CHARS
    assert "SUPERSECRET_VAL" not in res_ok.summary
    assert "abcdef123456" not in res_ok.summary
    assert "Leg 2 pending_payment" in res_ok.summary
    assert any(m == "Target.closeTarget" and p.get("targetId") == "tmp-tab-1" for m, p in ws_calls)

    # 3c. Cross-origin 302 redirect discards DOM text completely and closes target!
    ws_calls.clear()
    monkeypatch.setattr(
        ws_client_mod,
        "connect",
        lambda *_a, **_kw: _FakeWs(
            final_url="https://external-evil.example/secret-dashboard",
            body_text="CONFIDENTIAL_OFF_ORIGIN_DATA",
        ),
    )
    res_redir = await vb.inspect_local_browser("0", peek_url="/redirect-me")
    assert "CONFIDENTIAL_OFF_ORIGIN_DATA" not in res_redir.summary
    assert "redirected off-origin" in res_redir.summary.lower()
    assert any(m == "Target.closeTarget" for m, _p in ws_calls)

    # 3d. Timeout during DOM evaluation STILL calls Target.closeTarget in finally!
    ws_calls.clear()
    monkeypatch.setattr(
        ws_client_mod,
        "connect",
        lambda *_a, **_kw: _FakeWs(
            final_url="http://127.0.0.1:8080/slow.html",
            body_text="slow",
            fail_on_dom=True,
        ),
    )
    res_to = await vb.inspect_local_browser("0", peek_url="/slow.html")
    assert not res_to.ok
    assert any(m == "Target.closeTarget" and p.get("targetId") == "tmp-tab-1" for m, p in ws_calls)


# ---------------------------------------------------------------------------
# Pillar 2 Tests
# ---------------------------------------------------------------------------


def test_gen32_p2_mlt_track_schema_integrity(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fake-mp4")

    # 1. Marked MLT timeline missing track-type property AND color/media producers with
    #    out="..." omitting in="..." -> blocking MLT_INVALID_TRACK_SCHEMA (generic message!).
    bad_mlt = tmp_path / "bad.mlt"
    bad_mlt.write_text(
        f"""<?xml version="1.0" encoding="utf-8"?>
<mlt>
  <producer id="black" out="00:00:10.000">
    <property name="mlt_service">color</property>
    <property name="resource">0</property>
  </producer>
  <producer id="title0" out="00:00:05.000">
    <property name="mlt_service">color</property>
    <property name="resource">0x00000000</property>
  </producer>
  <producer id="clip0" out="00:00:10.000">
    <property name="resource">{clip}</property>
  </producer>
  <playlist id="background">
    <entry producer="black" in="00:00:00.000" out="00:00:10.000"/>
  </playlist>
  <playlist id="playlist0">
    <entry producer="clip0" in="00:00:00.000" out="00:00:10.000"/>
  </playlist>
  <tractor id="tractor0" in="00:00:00.000" out="00:00:10.000">
    <property name="shotcut">1</property>
    <track producer="background"/>
    <track producer="playlist0"/>
  </tractor>
</mlt>
""",
        encoding="utf-8",
    )
    findings_bad = ai._check_mlt_integrity(bad_mlt)
    schema_findings = [f for f in findings_bad if f.code == "MLT_INVALID_TRACK_SCHEMA"]
    assert len(schema_findings) == 1
    sf = schema_findings[0]
    assert sf.blocking is True
    assert sf.severity == "error"
    assert sf.affected_count == 4  # playlist0 + black + title0 + clip0
    assert "shotcut" not in sf.message.lower()
    assert "shotcut" not in sf.remediation_hint.lower()
    assert "MLT_INVALID_TRACK_SCHEMA" in cv._PROMOTABLE_PREFLIGHT_HARD_CODES

    # 2. Properly typed playlist + explicit in="..." on ALL producers -> 0 schema findings!
    good_mlt = tmp_path / "good.mlt"
    good_mlt.write_text(
        f"""<?xml version="1.0" encoding="utf-8"?>
<mlt>
  <producer id="black" in="00:00:00.000" out="00:00:10.000">
    <property name="mlt_service">color</property>
    <property name="resource">0</property>
  </producer>
  <producer id="clip0" in="00:00:00.000" out="00:00:10.000">
    <property name="resource">{clip}</property>
  </producer>
  <playlist id="background">
    <entry producer="black" in="00:00:00.000" out="00:00:10.000"/>
  </playlist>
  <playlist id="playlist0">
    <property name="shotcut:video">1</property>
    <entry producer="clip0" in="00:00:00.000" out="00:00:10.000"/>
  </playlist>
  <tractor id="tractor0" in="00:00:00.000" out="00:00:10.000">
    <property name="shotcut">1</property>
    <track producer="background"/>
    <track producer="playlist0"/>
  </tractor>
</mlt>
""",
        encoding="utf-8",
    )
    assert [
        f for f in ai._check_mlt_integrity(good_mlt) if f.code == "MLT_INVALID_TRACK_SCHEMA"
    ] == []

    # 3. Unmarked generic MLT file -> 0 FP!
    generic_mlt = tmp_path / "generic.mlt"
    generic_mlt.write_text(
        f"""<?xml version="1.0" encoding="utf-8"?>
<mlt>
  <producer id="clip0" out="100">
    <property name="resource">{clip}</property>
  </producer>
  <playlist id="playlist0">
    <entry producer="clip0" in="0" out="100"/>
  </playlist>
  <tractor id="tractor0">
    <track producer="playlist0"/>
  </tractor>
</mlt>
""",
        encoding="utf-8",
    )
    assert [
        f for f in ai._check_mlt_integrity(generic_mlt) if f.code == "MLT_INVALID_TRACK_SCHEMA"
    ] == []


@pytest.mark.asyncio
async def test_gen32_p2_structural_preservation_diff_xlsx_tex_md_pptx(tmp_path: Path) -> None:
    ws = tmp_path / "ws_diff"
    bak = tmp_path / "bak_diff"
    ws.mkdir()
    bak.mkdir()

    # 1. .xlsx: sheet rename + Row-1 header change + Col-A label rename.
    pre_xlsx = bak / "budget.xlsx"
    post_xlsx = ws / "budget.xlsx"
    _write_minimal_xlsx(
        pre_xlsx,
        [
            ("Summary", [("A1", "Metric"), ("B1", "Q1 Revenue"), ("A2", "Operating Margin")]),
            ("OldAppendix", [("A1", "Notes")]),
        ],
    )
    _write_minimal_xlsx(
        post_xlsx,
        [
            ("Summary", [("A1", "Metric"), ("B1", "Q1 Rev"), ("A2", "Op Margin")]),
            ("NewAppendix", [("A1", "Notes")]),
        ],
    )

    # 2. .tex: deleted section + added samepage wrapper + untouched section body drift.
    pre_tex = bak / "paper.tex"
    post_tex = ws / "paper.tex"
    pre_tex.write_text(
        "\\section{Introduction}\nOriginal intro body.\n"
        "\\section{Methods}\nOriginal methods body.\n"
        "\\section{Appendix}\nOriginal appendix.\n",
        encoding="utf-8",
    )
    post_tex.write_text(
        "\\section{Introduction}\nRewritten intro body with SECRET_TOKEN_99.\n"
        "\\begin{samepage}\n\\section{Methods}\nOriginal methods body.\n\\end{samepage}\n",
        encoding="utf-8",
    )

    # 3. .md: heading rename.
    pre_md = bak / "notes.md"
    post_md = ws / "notes.md"
    pre_md.write_text("# Overview\nHello\n## Findings\nDetails\n", encoding="utf-8")
    post_md.write_text("# Overview\nHello\n## Summary\nDetails\n", encoding="utf-8")

    # 4. .pptx: Slide 5 image/shape strip.
    pre_pptx = bak / "deck.pptx"
    post_pptx = ws / "deck.pptx"
    _write_minimal_pptx(pre_pptx, [(2, 0), (2, 0), (2, 0), (2, 0), (4, 2)])
    _write_minimal_pptx(post_pptx, [(2, 0), (2, 0), (2, 0), (2, 0), (2, 0)])

    backups = {
        str(post_xlsx): pre_xlsx,
        str(post_tex): pre_tex,
        str(post_md): pre_md,
        str(post_pptx): pre_pptx,
    }
    diff_out = ai.build_structural_preservation_diff(
        backups,
        [post_xlsx, post_tex, post_md, post_pptx],
        cwd=ws,
        secrets=("SECRET_TOKEN_99",),
    )
    assert diff_out
    assert len(diff_out) <= ai.MAX_STRUCTURAL_DIFF_CHARS
    assert "SECRET_TOKEN_99" not in diff_out
    assert "Operating Margin" in diff_out and "Op Margin" in diff_out
    assert "OldAppendix" in diff_out
    assert "Appendix" in diff_out and "layout wrappers 0->1" in diff_out
    assert "Introduction" in diff_out
    assert "Findings" in diff_out and "Summary" in diff_out
    assert "Slide 5: shapes 6->2, images 2->0" in diff_out

    # 5. Identical files -> empty string "".
    same_xlsx = ws / "same.xlsx"
    same_bak = bak / "same.xlsx"
    _write_minimal_xlsx(same_bak, [("Data", [("A1", "Metric"), ("A2", "Revenue")])])
    _write_minimal_xlsx(same_xlsx, [("Data", [("A1", "Metric"), ("A2", "Revenue")])])
    assert (
        ai.build_structural_preservation_diff({str(same_xlsx): same_bak}, [same_xlsx], cwd=ws) == ""
    )

    # 6. Wired into Cold Verifier Turn-1 brief when pre_mutation_backups is supplied.
    captured_prompt: list[str] = []

    def _capture_handler(req: ChatRequest) -> list[Any]:
        if not captured_prompt:
            captured_prompt.append("\n".join(m.text for m in req.messages))
            return _tool_turn([("eval", {"code": "print('R1 PASS: checked')"}, "e-1")])
        return _tool_turn(
            [
                (
                    "submit_verdict",
                    {
                        "verdict": "PASS",
                        "summary": "Checked structural diff.",
                        "passing_checks": ["R1"],
                        "defects": [],
                    },
                    "sv-1",
                )
            ]
        )

    model = ModelSpec(provider="openai", model_id="gpt-6.2-sol", context_window=400_000)
    sess = Session(
        model=model,
        stream_fn=_ForkableCaptureStream(_capture_handler),
        tools=[],
        transcript=Transcript(tmp_path / "s_diff"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        out = await cv.run_cold_adversarial_verification(
            parent_session=sess,
            request_text="Update budget.xlsx.",
            mutated_entries=["budget.xlsx (1 KB, modified)"],
            pre_mutation_backups={str(post_xlsx): pre_xlsx},
        )
        assert out.merged_verdict == "PASS"
        assert "PRE-MUTATION STRUCTURAL DIFF" in captured_prompt[0]
        assert "Operating Margin" in captured_prompt[0]
        cv.cleanup_contract_dir(out.contract_dir)
    finally:
        await sess.dispose()


# ---------------------------------------------------------------------------
# Pillar 3 Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen32_p3_pass_e_eval_elided_wire_all_6_serializers_and_persistence(
    tmp_path: Path,
) -> None:
    long_code = "\n".join(
        f"result_{i} = sum(range({i + 10}))  # computation line with descriptive comment {i}"
        for i in range(60)
    )
    eval_args = {"code": long_code, "timeout": 30}
    eval_raw = json.dumps(eval_args)
    oai_model = ModelSpec(provider="openai", model_id="gpt-6.2-sol", context_window=400_000)
    anth_model = ModelSpec(
        provider="anthropic", model_id="claude-sonnet-5.5", context_window=1_000_000
    )
    anth_client = AnthropicClient()
    anth_scope = credential_scope(None)

    old_eval_asst = Message(
        id="asst_old_eval",
        role="assistant",
        content=[TextContent(text="Keep assistant prose intact!")],
        usage=Usage(input_tokens=500, output_tokens=100, usd_cost=0.015),
        tool_calls=[
            ToolCall(
                id="call_old_eval",
                name="eval",
                arguments=dict(eval_args),
                raw_arguments=eval_raw,
            )
        ],
        provider_payload=native_payload(
            oai_model,
            endpoint="",
            protocol="openai-responses",
            items=[
                {"type": "reasoning", "id": "rs_ev", "encrypted_content": "ENC_EVAL_OLD"},
                {
                    "type": "function_call",
                    "call_id": "call_old_eval",
                    "name": "eval",
                    "arguments": eval_raw,
                },
            ],
            text="Keep assistant prose intact!",
            calls=[{"id": "call_old_eval", "name": "eval", "args": dict(eval_args)}],
            scope=None,
        ),
    )
    old_eval_res = Message.tool_result(
        ToolResult(
            tool_call_id="call_old_eval",
            tool_name="eval",
            content=[TextContent(text="done")],
        )
    )
    history = (
        [Message.user("Run analysis"), old_eval_asst, old_eval_res]
        + [Message(role="assistant", content=[TextContent(text=f"turn {i}")]) for i in range(16)]
        + [Message.user("Next")]
    )

    _, changed = pruning.prune_tool_outputs(
        history, now_ms=10_000, last_activity_ms=9_000, flush=True
    )
    assert changed is True
    tc = old_eval_asst.tool_calls[0]
    assert tc.raw_arguments is None
    assert "code" not in tc.arguments
    assert "_elided" in tc.arguments
    assert "[eval code elided during flush:" in tc.arguments["_elided"]
    assert replay_items(old_eval_asst, oai_model, "", "openai-responses", None) is None

    # 1. OpenAI Chat Completions
    oai_chat = _message_to_openai(old_eval_asst)
    assert isinstance(oai_chat, dict)
    chat_args = json.loads(oai_chat["tool_calls"][0]["function"]["arguments"])
    assert "_elided" in chat_args and "code" not in chat_args

    # 2. OpenAI Responses API
    resp_items = _messages_to_openai_responses(history, oai_model)
    fn_item = next(
        it
        for it in resp_items
        if isinstance(it, dict)
        and it.get("type") == "function_call"
        and it.get("call_id") == "call_old_eval"
    )
    resp_args = json.loads(fn_item["arguments"])
    assert "_elided" in resp_args and "code" not in resp_args

    # 3. Direct Anthropic Messages API
    anth_body = anth_client._build_body(
        ChatRequest(model=anth_model, system_blocks=["sys"], messages=history),
        scope=anth_scope,
    )
    anth_tu = next(
        blk
        for m in anth_body["messages"]
        for blk in (m["content"] if isinstance(m["content"], list) else [])
        if isinstance(blk, dict)
        and blk.get("type") == "tool_use"
        and blk.get("id") == "call_old_eval"
    )
    assert "_elided" in anth_tu["input"] and "code" not in anth_tu["input"]

    # 4. AWS Bedrock Anthropic Messages API
    br_model = ModelSpec(
        provider="bedrock", model_id="us.anthropic.claude-sonnet-5-5-v1:0", context_window=1_000_000
    )
    br_body = BedrockAnthropicClient(region="us-east-1")._build_body(
        ChatRequest(model=br_model, system_blocks=["sys"], messages=history)
    )
    br_tu = next(
        blk
        for m in br_body["messages"]
        for blk in (m["content"] if isinstance(m["content"], list) else [])
        if isinstance(blk, dict)
        and blk.get("type") == "tool_use"
        and blk.get("id") == "call_old_eval"
    )
    assert "_elided" in br_tu["input"] and "code" not in br_tu["input"]

    # 5. AWS Bedrock Converse API
    nova_model = ModelSpec(
        provider="bedrock", model_id="us.amazon.nova-pro-v1:0", context_window=300_000
    )
    _sys, conv_rows, _sel, _proof = project_conversation(
        ChatRequest(model=nova_model, system_blocks=["sys"], messages=history),
        capabilities_for(nova_model.model_id),
        "https://bedrock-runtime.us-east-1.amazonaws.com",
        "test-scope",
    )
    conv_tu = next(
        blk["toolUse"]
        for row in conv_rows
        for blk in row.get("content", [])
        if isinstance(blk, dict)
        and isinstance(blk.get("toolUse"), dict)
        and blk["toolUse"].get("toolUseId") == "call_old_eval"
    )
    assert "_elided" in conv_tu["input"] and "code" not in conv_tu["input"]

    # 6. Google Gemini generateContent API
    gem_model = ModelSpec(provider="google", model_id="gemini-2.5-pro", context_window=1_000_000)
    gem_body = GoogleClient()._build_body(
        ChatRequest(model=gem_model, system_blocks=["sys"], messages=history)
    )
    gem_fc = next(
        part["functionCall"]
        for content in gem_body["contents"]
        for part in content.get("parts", [])
        if isinstance(part, dict)
        and isinstance(part.get("functionCall"), dict)
        and part["functionCall"].get("id") == "call_old_eval"
    )
    assert "_elided" in gem_fc["args"] and "code" not in gem_fc["args"]

    # 7. Transcript + Mobile DurableFoldCache round-trip preserves prose & billing rows.
    tr_dir = tmp_path / "tr_eval_elided"
    tr = Transcript(tr_dir)
    for msg in history:
        await tr.append_message(msg)
    await tr.append_prune(
        old_eval_asst.id,
        "",
        tool_calls_arguments={"call_old_eval": dict(tc.arguments)},
    )
    tr_reloaded = Transcript(tr_dir)
    assert tr_reloaded.lost_money_rows() is False
    rebuilt = tr_reloaded.build_llm_history()
    rebuilt_asst = next(m for m in rebuilt if isinstance(m, Message) and m.id == old_eval_asst.id)
    assert rebuilt_asst.text == "Keep assistant prose intact!"
    assert rebuilt_asst.tool_calls[0].arguments == tc.arguments
    assert "code" not in rebuilt_asst.tool_calls[0].arguments

    mob_state = mobile_durable.DurableFoldCache().load(tr_dir)
    assert mob_state is not None


@pytest.mark.asyncio
async def test_gen32_p3_ultra_slim_pruned_frame_stubs_and_unstranded_min_index(
    tmp_path: Path,
) -> None:
    # 1. STALE_FRAME_NOTICE shrunk to "[screenshot omitted]" (<= 24 chars).
    assert pruning.STALE_FRAME_NOTICE == "[screenshot omitted]"
    assert len(pruning.STALE_FRAME_NOTICE) <= 24

    png_b64 = base64.b64encode(_make_png(100, 80)).decode("ascii")

    # 2. _blank_frames drops redundant GUI capture boilerplate while preserving `read` captions.
    gui_msg = Message.tool_result(
        ToolResult(
            tool_call_id="gui-1",
            tool_name="mcp__desktop_actions",
            content=[
                TextContent(
                    text=(
                        "Executed 2 action(s). model_visible=1280x720, native=1920x1080, "
                        "screen_changed=true, sha256=abcdef123456."
                    )
                ),
                ImageContent(
                    data=png_b64,
                    mime_type="image/png",
                    captured_frame=CapturedFrame(
                        producer_scope="mcp:desktop",
                        stream_id="display:0",
                        revision_id="rev-1",
                    ),
                ),
            ],
        )
    )
    read_msg = Message.tool_result(
        ToolResult(
            tool_call_id="read-1",
            tool_name="read",
            content=[
                TextContent(text="Image: /workspace/chart.png (100x80)"),
                ImageContent(data=png_b64, mime_type="image/png"),
            ],
        )
    )
    assert pruning._blank_frames(gui_msg) == 1
    assert gui_msg.text == pruning.STALE_FRAME_NOTICE
    assert "sha256=" not in gui_msg.text

    assert pruning._blank_frames(read_msg) == 1
    assert "Image: /workspace/chart.png" in read_msg.text
    assert pruning.STALE_FRAME_NOTICE in read_msg.text

    # 3. Session._sweep_stale_outputs(..., flush=True) compacts pre-victim aged Pass (d)/(e)
    #    at idx >= 0 while preserving Radient Saver llm_history[:frontier] and flush=False!
    long_code = "\n".join(f"x_{k} = 'payload_value_{k}_0123456789abcdef'" for k in range(45))
    long_out = "PRE_VICTIM_EVAL_OUT " + " ".join(f"tok_{i}" for i in range(400))

    frozen_asst = Message(
        id="frozen_asst",
        role="assistant",
        content=[TextContent(text="Behind frontier")],
        tool_calls=[ToolCall(id="frz-1", name="eval", arguments={"code": long_code})],
    )
    frozen_tool = Message.tool_result(
        ToolResult(tool_call_id="frz-1", tool_name="eval", content=[TextContent(text=long_out)])
    )
    pre_victim_asst = Message(
        id="pre_vic_asst",
        role="assistant",
        content=[TextContent(text="Pre-victim eval")],
        tool_calls=[ToolCall(id="pv-1", name="eval", arguments={"code": long_code})],
    )
    pre_victim_tool = Message.tool_result(
        ToolResult(tool_call_id="pv-1", tool_name="eval", content=[TextContent(text=long_out)])
    )

    model = ModelSpec(
        provider="anthropic",
        model_id="claude-sonnet-5.5",
        context_window=200_000,
    )
    sess = Session(
        model=model,
        stream_fn=_ForkableCaptureStream(lambda _r: []),
        tools=[],
        transcript=Transcript(tmp_path / "s_unstrand"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        msgs: list[Message] = [
            Message.user("Task"),
            frozen_asst,
            frozen_tool,
            # Frontier sits at index 3: frozen_asst/frozen_tool MUST stay byte-identical.
            pre_victim_asst,
            pre_victim_tool,
        ]
        # Append 28 realistic desktop frames AFTER pre_victim so earliest stale frame sits
        # after idx 4 AND mid-turn stale_flush_due triggers genuinely while cache is warm!
        big_png_b64 = base64.b64encode(_make_png(1568, 1176)).decode("ascii")
        for j in range(28):
            msgs.append(Message(role="assistant", content=[TextContent(text=f"step {j}")]))
            msgs.append(
                Message.tool_result(
                    ToolResult(
                        tool_call_id=f"f-{j}",
                        tool_name="mcp__desktop_actions",
                        content=[
                            TextContent(text=f"Executed 1 action(s). sha256=deadbeef{j:04d}."),
                            ImageContent(
                                data=big_png_b64,
                                mime_type="image/png",
                                captured_frame=CapturedFrame(
                                    producer_scope="mcp:desktop",
                                    stream_id="display:0",
                                    revision_id=f"rev-{j}",
                                ),
                            ),
                        ],
                    )
                )
            )
        sess._context.messages = list(msgs)
        # Simulate Radient Saver frozen frontier at index 3.
        import time as _time

        sess._last_provider_request_ms = int(_time.time() * 1000)
        sess._saver_frontier = lambda _h: 3  # type: ignore[method-assign]

        # Warm (below flush threshold): zero mutations on pre-victim messages!
        small_msgs = list(msgs[:7])  # frozen + pre_victim + 1 frame (not enough to flush)
        flushed_warm = await sess._sweep_stale_outputs(
            pruning, CompactionSettings(), small_msgs, only_if_due=True
        )
        assert flushed_warm is False
        assert pre_victim_asst.tool_calls[0].arguments.get("code") == long_code
        assert "PRE_VICTIM_EVAL_OUT" in pre_victim_tool.text

        # Flush=True (genuine stale_flush_due while warm): pre-victim Pass (d)/(e)
        # unstranded & compacted while Radient Saver frozen prefix stays byte-identical!
        flushed_due = await sess._sweep_stale_outputs(
            pruning, CompactionSettings(), msgs, only_if_due=True
        )
        assert flushed_due is True
        assert frozen_asst.tool_calls[0].arguments.get("code") == long_code
        assert "PRE_VICTIM_EVAL_OUT" in frozen_tool.text
        assert "_elided" in pre_victim_asst.tool_calls[0].arguments
        assert "code" not in pre_victim_asst.tool_calls[0].arguments
        assert (pre_victim_tool.provider_payload or {}).get("pruned") is True
        # Pruned captured desktop frames collapsed to ultra-slim "[screenshot omitted]"!
        assert msgs[6].text == pruning.STALE_FRAME_NOTICE
    finally:
        await sess.dispose()


# ---------------------------------------------------------------------------
# Pillar 4 Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen32_p4_repair_rule5_scope_progress_grace_and_pre_cv_abandoned_tx(
    tmp_path: Path,
) -> None:
    # 1. Repair Rule #5 forbids abandoning remaining unpaid legs/items.
    handoff = cv.build_contract_repair_handoff(
        cv.H1Verdict(
            ran=True,
            verdict="FAIL",
            outcome="fail",
            summary="Leg 2 unpaid.",
            defects=(
                cv.ContractDefect(
                    check_name="leg2_unpaid",
                    spec_quote="Book both legs",
                    expected="Leg 2 paid",
                    actual="Leg 2 pending",
                    observed_evidence="FAIL: Leg 2 pending",
                ),
            ),
        ),
        None,
    )
    assert "5. Irreversible / non-refundable transaction lock:" in handoff
    assert "NEVER invoke Rule 5 to abandon remaining unpaid" in handoff

    # 2. ScopedRequestBudget.grant_repair_progress_grace unit invariants + #5622 uncapped safety.
    uncapped = ra.ScopedRequestBudget(12, scope="contract-verify-repair", enforced=False)
    assert uncapped.grant_repair_progress_grace(4, max_cap=16) == 0
    assert uncapped.max_requests == 12

    enforced_b = ra.ScopedRequestBudget(12, scope="contract-verify-repair", enforced=True)
    assert enforced_b.grant_repair_progress_grace(4, max_cap=16) == 4
    assert enforced_b.max_requests == 16
    assert enforced_b.grant_repair_progress_grace(4, max_cap=16) == 0  # strictly 1-shot!

    # 3. Session._consume_scoped_budget_wrapup_notice grants +4 on <100k active progress,
    #    and refuses >=100k context (stays capped at 10).
    model = ModelSpec(provider="openai", model_id="gpt-6.2-sol", context_window=400_000)
    sess = Session(
        model=model,
        stream_fn=_ForkableCaptureStream(lambda _r: []),
        tools=[
            AgentTool(
                name="bash",
                label="Bash",
                description="bash",
                execute=lambda *_a, **_kw: asyncio.sleep(0),  # type: ignore[arg-type]
            )
        ],
        transcript=Transcript(tmp_path / "s_p4"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        # Session.__init__ keeps _completion_verification_mode == "off" (#5622).
        assert sess._completion_verification_mode == "off"

        ledger = ExecutionArtifactLedger()
        for step_i in range(3):
            ledger.record_tool_execution(
                "mcp__desktop_actions",
                {"actions": [{"type": "click", "x": 100 + step_i, "y": 200}]},
                result_text="ok",
                is_error=False,
                details={},
                has_image_content=True,
            )
        assert ledger.gui_mutation_count >= 2
        sess._turn_artifact_ledger = ledger
        sess._turn_contract_verify_repair_start_gui_mutations = 1
        sess._recent_repair_mutation_steps.append(True)

        # >=100k context stays strictly capped at 10!
        sess._last_usage = Usage(input_tokens=120_000, output_tokens=500, context_tokens=120_500)
        b_hi = ra.ScopedRequestBudget(10, scope="contract-verify-repair", enforced=True)
        b_hi.used = 8  # rem_tools == 0
        sess._scoped_request_budgets = [b_hi]
        assert sess._consume_scoped_budget_wrapup_notice() is None
        assert b_hi.max_requests == 10

        # <100k context with active recent progress grants +4 (12 -> 16) ONCE!
        sess._last_usage = Usage(input_tokens=55_000, output_tokens=500, context_tokens=55_500)
        b_lo = ra.ScopedRequestBudget(12, scope="contract-verify-repair", enforced=True)
        b_lo.used = 10  # rem_tools == 0
        sess._scoped_request_budgets = [b_lo]
        notice = sess._consume_scoped_budget_wrapup_notice()
        assert notice is not None and "Repair progress grace (+4 requests)" in notice
        assert b_lo.max_requests == 16
        assert b_lo._repair_progress_grace_used is True

        # 4. $0 pre-CV Pattern-5 check fires BEFORE Step 2.35 on abandoned checkout confessions.
        sess._scoped_request_budgets = []
        sess._completion_verification_mode = "auto"
        sess._completion_verification_strategy = "deterministic"
        sess._ask_user = None
        sess._context.messages = [
            Message.user("Book and pay for both train tickets."),
            Message.assistant(
                "Seat letter could not be guaranteed, so no payment was submitted and "
                "no tickets were booked."
            ),
        ]
        # Verify Pattern-5 only_abandoned_transaction matcher.
        assert cg.detect_skipped_verification_admissions(
            "No payment was submitted.", no_ask=True, only_abandoned_transaction=True
        )
        assert not cg.detect_skipped_verification_admissions(
            "I didn't inspect the rendered PDF.", no_ask=True, only_abandoned_transaction=True
        )
        assert not cg.detect_skipped_verification_admissions(
            "No payment was submitted.", no_ask=False, only_abandoned_transaction=True
        )

        # Below CV eligibility, pre-CV defers cleanly to Step 2.45 (no double-gate).
        sess._turn_pre_cv_abandoned_tx_attempted = False
        sess._turn_contract_verify_attempted = False
        sess._turn_executed_tool_calls = 1
        assert await sess._pre_cv_abandoned_tx_continuation() == []

        # Once CV-eligible, fires pre-CV continuation BEFORE Step 2.35 and installs
        # pre-cv-abandoned-tx budget (enforced only if explicitly capped), while
        # suppressing Step 2.45 so Pattern 5 never double-fires on the same turn.
        sess._turn_executed_tool_calls = cv.CONTRACT_VERIFY_MIN_TOOL_CALLS
        pre_cv_msgs = await sess._pre_cv_abandoned_tx_continuation()
        assert len(pre_cv_msgs) == 1
        assert sess._turn_pre_cv_abandoned_tx_attempted is True
        assert sess._turn_in_pre_cv_abandoned_tx is True
        assert sess._turn_pre_cv_abandoned_tx_budget is not None
        assert sess._turn_pre_cv_abandoned_tx_budget.scope == "pre-cv-abandoned-tx"
        assert sess._turn_pre_cv_abandoned_tx_budget.enforced is False  # uncapped #5622!
        # Hard 1/turn latch: second call returns [] and Step 2.45 is suppressed.
        assert await sess._pre_cv_abandoned_tx_continuation() == []
        assert await sess._skipped_verification_continuation() == []
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_gen32_p4_gui_wait_clamp_inspect_region_tip_atomic_replace_and_5622_isolation() -> (
    None
):
    # 1. Pure helper _clamp_gui_wait_actions never mutates caller's dict/list.
    orig_args: dict[str, Any] = {
        "actions": [
            {"type": "click", "x": 100, "y": 200},
            {"type": "wait", "seconds": 60},
            {"type": "wait", "seconds": 2.0},
        ]
    }
    clamped, req_s, eff_s = loop_mod._clamp_gui_wait_actions(orig_args)
    assert req_s == 62.0
    assert eff_s == 5.0  # 3.0 + 2.0
    assert clamped["actions"][1]["seconds"] == 3.0
    assert orig_args["actions"][1]["seconds"] == 60  # caller dict untouched!

    # 2. Full-screen desktop_inspect_region advisory fires 1-shot at 4 calls.
    tracker = loop_mod._RuntimeAdvisoryTracker(initial_user_prompt="Inspect page")
    for idx in range(4):
        tc = ToolCall(
            id=f"ir-{idx}",
            name="mcp__desktop_inspect_region",
            arguments={"x1": 0, "y1": 0, "x2": 1280, "y2": 720},
        )
        tr = ToolResult(
            tool_call_id=f"ir-{idx}", tool_name=tc.name, content=[TextContent(text="ok")]
        )
        got = tracker.collect_prompts(
            calls=[tc],
            results=[tr],
            tools=[],
            model=ModelSpec(provider="openai", model_id="gpt-6.2-sol", context_window=400_000),
            gui_preserving_batch_hint=False,
        )
        if idx < 3:
            assert loop_mod.FULL_SCREEN_INSPECT_REGION_ADVISORY_PROMPT not in got
        else:
            assert loop_mod.FULL_SCREEN_INSPECT_REGION_ADVISORY_PROMPT in got
    # 5th call does NOT re-fire (strictly 1-shot).
    tc5 = ToolCall(
        id="ir-5",
        name="mcp__desktop_inspect_region",
        arguments={"x1": 0.0, "y1": 0.0, "x2": 1.0, "y2": 1.0},
    )
    assert loop_mod.FULL_SCREEN_INSPECT_REGION_ADVISORY_PROMPT not in tracker.collect_prompts(
        calls=[tc5],
        results=[
            ToolResult(tool_call_id="ir-5", tool_name=tc5.name, content=[TextContent(text="ok")])
        ],
        tools=[],
        model=ModelSpec(provider="openai", model_id="gpt-6.2-sol", context_window=400_000),
        gui_preserving_batch_hint=False,
    )

    # 3. End-to-end AgentLoop proof:
    #    (a) Capped autonomous run clamps wait(60) -> 3.0s once cumulative >= 360s,
    #        appends clamp notice, does NOT mutate assistant ToolCall.arguments,
    #        and fires atomic-replace advisory at <=180s even when has_deliverable=True!
    #    (b) Uncapped (#5622: remaining_wall_s_provider=None) NEVER clamps wait(60)!
    observed_seconds_capped: list[float] = []

    async def _exec_gui_capped(
        call_id: str,
        args: dict[str, Any],
        *_rest: Any,
    ) -> ToolResult:
        for act in args.get("actions") or []:
            if isinstance(act, dict) and act.get("type") == "wait":
                observed_seconds_capped.append(float(act["seconds"]))
        return ToolResult(
            tool_call_id=call_id,
            tool_name="mcp__desktop_actions",
            content=[TextContent(text="ok")],
        )

    gui_tool_capped = AgentTool(
        name="mcp__desktop_actions",
        label="Desktop",
        description="gui",
        parameters={"type": "object", "properties": {"actions": {"type": "array"}}},
        execute=_exec_gui_capped,
    )

    turn_capped = {"n": 0}

    async def _stream_capped(_req: ChatRequest, _sig: Any = None) -> AsyncIterator[Any]:
        turn_capped["n"] += 1
        t = turn_capped["n"]
        if t == 1:
            # Accumulate 360s cumulative GUI wait cleanly (not wait-dominated: includes type).
            for ev in _tool_turn(
                [
                    (
                        "mcp__desktop_actions",
                        {
                            "actions": [
                                {"type": "type", "text": "a"},
                                {"type": "wait", "seconds": 360},
                            ]
                        },
                        "g-1",
                    )
                ]
            ):
                yield ev
        elif t == 2:
            # Second turn asks for wait(60) -> MUST be clamped to 3.0s!
            for ev in _tool_turn(
                [
                    (
                        "mcp__desktop_actions",
                        {
                            "actions": [
                                {"type": "type", "text": "b"},
                                {"type": "wait", "seconds": 60},
                            ]
                        },
                        "g-2",
                    )
                ]
            ):
                yield ev
        else:
            yield StreamEndEvent(
                stop_reason="stop", usage=Usage(input_tokens=100, output_tokens=10)
            )

    model = ModelSpec(provider="openai", model_id="gpt-6.2-sol", context_window=400_000)
    ctx_capped = LoopContext(
        system_blocks=["sys"],
        messages=[],
        tools=[gui_tool_capped],
    )
    cfg_capped = LoopConfig(
        model=model,
        convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
        stream_fn=_stream_capped,
        autonomous_checkpoints=True,
        wall_budget_s=600.0,
        remaining_wall_s_provider=lambda: 150.0,  # <= 180s atomic-replace threshold!
        has_persisted_deliverable=lambda: True,  # deliverable ALREADY exists!
    )
    async for _ev in AgentLoop().run([Message.user("Finish GUI workflow")], ctx_capped, cfg_capped):
        pass

    assert observed_seconds_capped == [360.0, 3.0]
    capped_msgs = [m for m in ctx_capped.messages if isinstance(m, Message)]
    # Stored assistant ToolCall.arguments stays 100% immutable (still 60)!
    g2_asst = next(
        m
        for m in capped_msgs
        if m.role == "assistant" and any(tc.id == "g-2" for tc in m.tool_calls)
    )
    assert g2_asst.tool_calls[0].arguments["actions"][1]["seconds"] == 60
    # Clamp notice appended to tool result!
    g2_res = next(m for m in capped_msgs if m.role == "tool" and m.tool_call_id == "g-2")
    assert "explicit GUI wait clamped from 60.0s to 3.0s" in g2_res.text
    # Atomic-replace advisory fired at <=180s even though has_deliverable=True!
    user_injections = [m.text for m in capped_msgs if m.role == "user"]
    assert any(
        "Wall-time advisory (<=5m left)" in txt and "Never `rm` or truncate" in txt
        for txt in user_injections
    )

    # (b) Uncapped (#5622): remaining_wall_s_provider=None -> ZERO clamping!
    observed_seconds_uncapped: list[float] = []

    async def _exec_gui_uncapped(
        call_id: str,
        args: dict[str, Any],
        *_rest: Any,
    ) -> ToolResult:
        for act in args.get("actions") or []:
            if isinstance(act, dict) and act.get("type") == "wait":
                observed_seconds_uncapped.append(float(act["seconds"]))
        return ToolResult(
            tool_call_id=call_id,
            tool_name="mcp__desktop_actions",
            content=[TextContent(text="ok")],
        )

    gui_tool_uncapped = AgentTool(
        name="mcp__desktop_actions",
        label="Desktop",
        description="gui",
        parameters={"type": "object", "properties": {"actions": {"type": "array"}}},
        execute=_exec_gui_uncapped,
    )
    turn_uncapped = {"n": 0}

    async def _stream_uncapped(_req: ChatRequest, _sig: Any = None) -> AsyncIterator[Any]:
        turn_uncapped["n"] += 1
        t = turn_uncapped["n"]
        if t == 1:
            for ev in _tool_turn(
                [
                    (
                        "mcp__desktop_actions",
                        {
                            "actions": [
                                {"type": "type", "text": "a"},
                                {"type": "wait", "seconds": 360},
                            ]
                        },
                        "u-1",
                    )
                ]
            ):
                yield ev
        elif t == 2:
            for ev in _tool_turn(
                [
                    (
                        "mcp__desktop_actions",
                        {
                            "actions": [
                                {"type": "type", "text": "b"},
                                {"type": "wait", "seconds": 60},
                            ]
                        },
                        "u-2",
                    )
                ]
            ):
                yield ev
        else:
            yield StreamEndEvent(
                stop_reason="stop", usage=Usage(input_tokens=100, output_tokens=10)
            )

    ctx_uncapped = LoopContext(
        system_blocks=["sys"],
        messages=[],
        tools=[gui_tool_uncapped],
    )
    cfg_uncapped = LoopConfig(
        model=model,
        convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
        stream_fn=_stream_uncapped,
        autonomous_checkpoints=True,
        remaining_wall_s_provider=None,
    )
    async for _ev in AgentLoop().run(
        [Message.user("Interactive GUI workflow")], ctx_uncapped, cfg_uncapped
    ):
        pass
    assert observed_seconds_uncapped == [360.0, 60.0]


# ---------------------------------------------------------------------------
# Wave 1 Remediation Regression Tests (B1, M1, M2, m1-m4)
# ---------------------------------------------------------------------------


def test_gen32_remediation_b1_m1_ro_pythonpath_isolation_sanitize_precedence_and_win_abi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    major, minor = sys.version_info[0], sys.version_info[1]
    py_xy = f"python{major}.{minor}"
    ws = tmp_path / "ws_iso"
    ws.mkdir()
    ro_root = tmp_path / "ro_iso"
    ro_root.mkdir()
    evil_ro_site = ro_root / "injected_site"
    evil_ro_site.mkdir()

    # 1. [m1.1] Always scrub ro_root entries from PYTHONPATH even when extra_dirs is empty.
    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()
    env_empty_extra: dict[str, str] = {
        "HOME": str(empty_home),
        "PYTHONPATH": str(evil_ro_site),
    }
    monkeypatch.setattr(eval_tool, "_discover_ro_extra_site_packages", lambda *_a, **_kw: [])
    resolved_fake = eval_tool._ResolvedPython(
        executable=str(tmp_path / "no_such_bin" / "python3"),
        version=(major, minor),
        is_self=False,
    )
    eval_tool._apply_ro_pythonpath(
        env_empty_extra, resolved=resolved_fake, cwd=str(ws), ro_root=ro_root
    )
    assert "PYTHONPATH" not in env_empty_extra

    # Also preserves valid external entries while stripping only ro_root entries.
    good_ext = tmp_path / "good_ext_site"
    good_ext.mkdir()
    env_mixed: dict[str, str] = {
        "HOME": str(empty_home),
        "PYTHONPATH": os.pathsep.join([str(evil_ro_site), str(good_ext)]),
    }
    eval_tool._apply_ro_pythonpath(env_mixed, resolved=resolved_fake, cwd=str(ws), ro_root=ro_root)
    assert env_mixed.get("PYTHONPATH") == str(good_ext)
    monkeypatch.undo()

    # 2. [B1 + m1.3] POSIX env["HOME"] wins over Path.home(), AND non-venv system prefix
    #    is placed AFTER ~/.local user-site (preserving Python site.py precedence),
    #    while a venv prefix stays AHEAD of user-site!
    if os.name != "nt":
        host_home = tmp_path / "host_home"
        host_user_site = host_home / ".local" / "lib" / py_xy / "site-packages"
        host_user_site.mkdir(parents=True)
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: host_home))

        iso_home = tmp_path / "isolated_home"
        iso_user_site = iso_home / ".local" / "lib" / py_xy / "site-packages"
        iso_user_site.mkdir(parents=True)

        sys_prefix = tmp_path / "fake_sys_prefix"
        sys_site = sys_prefix / "lib" / py_xy / "site-packages"
        sys_site.mkdir(parents=True)
        resolved_sys = eval_tool._ResolvedPython(
            executable=str(sys_prefix / "bin" / "python3"),
            version=(major, minor),
            is_self=False,
        )
        discovered_sys = eval_tool._discover_ro_extra_site_packages(
            resolved_sys, str(ws), {"HOME": str(iso_home)}, ro_root
        )
        real_sys_disc = [os.path.realpath(p) for p in discovered_sys]
        assert os.path.realpath(str(host_user_site)) not in real_sys_disc
        assert os.path.realpath(str(iso_user_site)) in real_sys_disc
        assert os.path.realpath(str(sys_site)) in real_sys_disc
        assert real_sys_disc.index(os.path.realpath(str(iso_user_site))) < real_sys_disc.index(
            os.path.realpath(str(sys_site))
        )

        # Venv resolved prefix precedes ~/.local user-site.
        venv_prefix = tmp_path / "fake_venv_prefix"
        venv_site = venv_prefix / "lib" / py_xy / "site-packages"
        venv_site.mkdir(parents=True)
        (venv_prefix / "pyvenv.cfg").write_text(f"version = {major}.{minor}.1\n", encoding="utf-8")
        resolved_venv = eval_tool._ResolvedPython(
            executable=str(venv_prefix / "bin" / "python"),
            version=(major, minor),
            is_self=False,
        )
        discovered_venv = eval_tool._discover_ro_extra_site_packages(
            resolved_venv, str(ws), {"HOME": str(iso_home)}, ro_root
        )
        real_venv_disc = [os.path.realpath(p) for p in discovered_venv]
        assert real_venv_disc.index(os.path.realpath(str(venv_site))) < real_venv_disc.index(
            os.path.realpath(str(iso_user_site))
        )

    # 3. [m1.2] Windows venv ABI verification helper rejects mismatched pyvenv.cfg
    #    and accepts exact (major, minor) match.
    win_bad = tmp_path / "win_venv_bad"
    win_bad.mkdir()
    (win_bad / "pyvenv.cfg").write_text("version = 3.11.9\n", encoding="utf-8")
    assert eval_tool._windows_venv_matches_abi(win_bad, (3, 12)) is False

    win_good = tmp_path / "win_venv_good"
    win_good.mkdir()
    (win_good / "pyvenv.cfg").write_text("version_info = 3.12.7.final.0\n", encoding="utf-8")
    assert eval_tool._windows_venv_matches_abi(win_good, (3, 12)) is True

    win_unverified = tmp_path / "win_venv_no_ver"
    win_unverified.mkdir()
    (win_unverified / "pyvenv.cfg").write_text("home = C:\\Python\n", encoding="utf-8")
    assert eval_tool._windows_venv_matches_abi(win_unverified, (3, 12)) is False


@pytest.mark.asyncio
async def test_gen32_remediation_m1_preserve_eval_and_non_gui_mcp_text_collapse_gui_only(
    tmp_path: Path,
) -> None:
    png_b64 = base64.b64encode(_make_png(100, 80)).decode("ascii")

    # 1. eval + show_image (producer_scope="builtin:eval", stream_id="show_image")
    #    MUST preserve print(...) stdout across BOTH _blank_frames AND
    #    Session._prune_elided_duplicates_for_anchors!
    def _make_eval_msg(msg_id: str) -> Message:
        return Message(
            id=msg_id,
            role="tool",
            tool_call_id=f"tc-{msg_id}",
            tool_name="eval",
            content=[
                TextContent(text="TOTAL_REVENUE=42981.50\nINVOICE_ID=INV-9921\n[chart.png]"),
                ImageContent(
                    data=png_b64,
                    mime_type="image/png",
                    captured_frame=CapturedFrame(
                        producer_scope="builtin:eval",
                        stream_id="show_image",
                        revision_id=f"{msg_id}:0",
                    ),
                ),
            ],
        )

    # 2. Generic non-GUI MCP tool returning captured_frame + rich text MUST preserve text!
    def _make_non_gui_mcp_msg(msg_id: str) -> Message:
        return Message(
            id=msg_id,
            role="tool",
            tool_call_id=f"tc-{msg_id}",
            tool_name="mcp__analytics_render_report",
            content=[
                TextContent(text='{"rows": 42, "status": "verified", "delta": -0.04}'),
                ImageContent(
                    data=png_b64,
                    mime_type="image/png",
                    captured_frame=CapturedFrame(
                        producer_scope="mcp:sess-42:analytics:render_report",
                        stream_id="chart",
                        revision_id=f"{msg_id}:0",
                    ),
                ),
            ],
        )

    # 3. Real live GUI mcp__desktop_actions (capture_producer_scope format) DOES collapse!
    def _make_live_desktop_msg(msg_id: str) -> Message:
        return Message(
            id=msg_id,
            role="tool",
            tool_call_id=f"tc-{msg_id}",
            tool_name="mcp__desktop_actions",
            content=[
                TextContent(
                    text=(
                        "Executed 1 action(s). model_visible=1280x720, native=1920x1080, "
                        "screen_changed=true, sha256=deadbeef1234."
                    )
                ),
                ImageContent(
                    data=png_b64,
                    mime_type="image/png",
                    captured_frame=CapturedFrame(
                        producer_scope="mcp:sess-42:desktop:desktop_actions",
                        stream_id="desktop",
                        revision_id="frame-000001-deadbeef1234",
                    ),
                ),
            ],
        )

    # 3b. Real live GUI mcp__desktop_inspect_region DOES collapse!
    def _make_live_crop_msg(msg_id: str) -> Message:
        return Message(
            id=msg_id,
            role="tool",
            tool_call_id=f"tc-{msg_id}",
            tool_name="mcp__desktop_inspect_region",
            content=[
                TextContent(text="Region crop: requested model_visible=(10,20,300x200)."),
                ImageContent(
                    data=png_b64,
                    mime_type="image/png",
                    captured_frame=CapturedFrame(
                        producer_scope="mcp:sess-42:desktop:desktop_inspect_region",
                        stream_id="desktop_crop",
                        revision_id="crop-000001-abcdef123456",
                    ),
                ),
            ],
        )

    # Verify via pruning._blank_frames
    ev_blank = _make_eval_msg("ev-blank")
    assert pruning._is_captured_stream_frame_message(ev_blank) is False
    assert pruning._blank_frames(ev_blank) == 1
    assert "TOTAL_REVENUE=42981.50" in ev_blank.text
    assert "INVOICE_ID=INV-9921" in ev_blank.text
    assert pruning.STALE_FRAME_NOTICE in ev_blank.text

    mcp_blank = _make_non_gui_mcp_msg("mcp-blank")
    assert pruning._is_captured_stream_frame_message(mcp_blank) is False
    assert pruning._blank_frames(mcp_blank) == 1
    assert '"rows": 42' in mcp_blank.text
    assert pruning.STALE_FRAME_NOTICE in mcp_blank.text

    gui_blank = _make_live_desktop_msg("gui-blank")
    assert pruning._is_captured_stream_frame_message(gui_blank) is True
    assert pruning._blank_frames(gui_blank) == 1
    assert gui_blank.text == pruning.STALE_FRAME_NOTICE

    crop_blank = _make_live_crop_msg("crop-blank")
    assert pruning._is_captured_stream_frame_message(crop_blank) is True
    assert pruning._blank_frames(crop_blank) == 1
    assert crop_blank.text == pruning.STALE_FRAME_NOTICE

    # Verify via Session._prune_elided_duplicates_for_anchors
    model = ModelSpec(provider="anthropic", model_id="claude-sonnet-5.5", context_window=200_000)
    sess = Session(
        model=model,
        stream_fn=_ForkableCaptureStream(lambda _r: []),
        tools=[],
        transcript=Transcript(tmp_path / "s_m1"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        ev_dup = _make_eval_msg("ev-dup")
        mcp_dup = _make_non_gui_mcp_msg("mcp-dup")
        gui_dup = _make_live_desktop_msg("gui-dup")
        anchor = _make_live_desktop_msg("anchor-msg")
        swept = [ev_dup, mcp_dup, gui_dup, anchor]
        sess._context.messages = list(swept)
        sess._duplicate_frame_wire_elisions = {
            (ev_dup.id, 1): ("builtin:eval", "show_image", anchor.id),
            (mcp_dup.id, 1): ("mcp:sess-42:analytics:render_report", "chart", anchor.id),
            (gui_dup.id, 1): ("mcp:sess-42:desktop:desktop_actions", "desktop", anchor.id),
        }
        sess._prune_elided_duplicates_for_anchors(
            swept,
            {
                (anchor.id, "builtin:eval", "show_image"),
                (anchor.id, "mcp:sess-42:analytics:render_report", "chart"),
                (anchor.id, "mcp:sess-42:desktop:desktop_actions", "desktop"),
            },
            pruning,
            notice_override=None,
        )
        assert "TOTAL_REVENUE=42981.50" in ev_dup.text
        assert pruning.STALE_FRAME_NOTICE in ev_dup.text
        assert (ev_dup.provider_payload or {}).get("pruned") is True
        assert '"rows": 42' in mcp_dup.text
        assert pruning.STALE_FRAME_NOTICE in mcp_dup.text
        assert (mcp_dup.provider_payload or {}).get("pruned") is True
        assert gui_dup.text == pruning.STALE_FRAME_NOTICE
        assert (gui_dup.provider_payload or {}).get("pruned") is True
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_gen32_remediation_m2_m4_peek_url_navigation_races_errors_and_exclusivity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tab = vb.CdpTabInfo(
        index=0,
        port=9222,
        title="Home",
        url="http://127.0.0.1:8080/index.html",
        ws_url="ws://127.0.0.1:9222/devtools/page/1",
    )
    monkeypatch.setattr(vb, "_discover_loopback_cdp_tabs", lambda **_kw: ((tab,), (9222,), None))
    monkeypatch.setattr(
        vb,
        "_fetch_browser_ws_url_loopback",
        lambda _p, _t: ("ws://127.0.0.1:9222/devtools/browser/abc", None),
    )

    # [m4] Mutual exclusivity: peek_url + css_selector / same_origin_get rejected explicitly!
    res_sel = await vb.inspect_local_browser("0", peek_url="/bookings.html", css_selector="#main")
    assert not res_sel.ok
    assert res_sel.not_dispatched is True
    assert "mutually exclusive" in (res_sel.error or "").lower()

    res_get = await vb.inspect_local_browser(
        "0", peek_url="/bookings.html", same_origin_get="/api/state"
    )
    assert not res_get.ok
    assert res_get.not_dispatched is True
    assert "mutually exclusive" in (res_get.error or "").lower()

    import websockets.asyncio.client as ws_client_mod

    ws_calls: list[tuple[str, dict[str, Any]]] = []

    class _RaceFakeWs:
        def __init__(
            self,
            *,
            nav_response: dict[str, Any] | None = None,
            ready_sequence: list[dict[str, str]] | None = None,
            dom_url: str = "http://127.0.0.1:8080/bookings.html",
            dom_text: str = "BOOKINGS_READY_OK",
        ) -> None:
            self._nav_response = nav_response
            self._ready_sequence = list(ready_sequence or [])
            self._dom_url = dom_url
            self._dom_text = dom_text
            self._queue: list[str] = []
            self.ready_polls = 0

        async def __aenter__(self) -> _RaceFakeWs:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def send(self, raw: str) -> None:
            req = json.loads(raw)
            mid = req["id"]
            method = req["method"]
            params = req.get("params") or {}
            sid = req.get("sessionId")
            ws_calls.append((method, params))
            if method == "Target.createTarget":
                self._queue.append(json.dumps({"id": mid, "result": {"targetId": "tmp-race-1"}}))
            elif method == "Target.attachToTarget":
                self._queue.append(json.dumps({"id": mid, "result": {"sessionId": "sess-r1"}}))
            elif method in ("Page.enable", "Target.closeTarget"):
                self._queue.append(json.dumps({"id": mid, "sessionId": sid, "result": {}}))
            elif method == "Page.navigate":
                payload = dict(self._nav_response or {"result": {"frameId": "F-1"}})
                payload["id"] = mid
                if sid is not None:
                    payload["sessionId"] = sid
                self._queue.append(json.dumps(payload))
            elif method == "Runtime.evaluate":
                expr = str(params.get("expression") or "")
                if "document.readyState" in expr:
                    self.ready_polls += 1
                    val = (
                        self._ready_sequence.pop(0)
                        if self._ready_sequence
                        else {"ready": "complete", "href": self._dom_url}
                    )
                    self._queue.append(
                        json.dumps(
                            {
                                "id": mid,
                                "sessionId": sid,
                                "result": {"result": {"value": val}},
                            }
                        )
                    )
                else:
                    self._queue.append(
                        json.dumps(
                            {
                                "id": mid,
                                "sessionId": sid,
                                "result": {
                                    "result": {
                                        "value": {
                                            "title": "Bookings",
                                            "url": self._dom_url,
                                            "text": self._dom_text,
                                        }
                                    }
                                },
                            }
                        )
                    )

        async def recv(self) -> str:
            return self._queue.pop(0)

    # [M2a] Initial about:blank with readyState=="complete" MUST NOT exit early; waits for commit!
    ws_calls.clear()
    race_ws = _RaceFakeWs(
        ready_sequence=[
            {"ready": "complete", "href": "about:blank"},
            {"ready": "loading", "href": "http://127.0.0.1:8080/bookings.html"},
            {"ready": "complete", "href": "http://127.0.0.1:8080/bookings.html"},
        ],
        dom_url="http://127.0.0.1:8080/bookings.html",
        dom_text="BOOKINGS_COMMITTED_DATA",
    )
    monkeypatch.setattr(ws_client_mod, "connect", lambda *_a, **_kw: race_ws)
    res_commit = await vb.inspect_local_browser("0", peek_url="/bookings.html")
    assert res_commit.ok, res_commit.summary
    assert race_ws.ready_polls == 3
    assert "BOOKINGS_COMMITTED_DATA" in res_commit.summary
    assert any(m == "Target.closeTarget" and p.get("targetId") == "tmp-race-1" for m, p in ws_calls)

    # [M2b] Page.navigate errorText returns explicit error BrowserInspectResult & closes target!
    ws_calls.clear()
    monkeypatch.setattr(
        ws_client_mod,
        "connect",
        lambda *_a, **_kw: _RaceFakeWs(
            nav_response={"result": {"frameId": "F-1", "errorText": "net::ERR_CONNECTION_REFUSED"}}
        ),
    )
    res_nav_err = await vb.inspect_local_browser("0", peek_url="/down.html")
    assert not res_nav_err.ok
    assert res_nav_err.error is not None
    assert "ERR_CONNECTION_REFUSED" in res_nav_err.error
    assert "redirected off-origin" not in res_nav_err.summary.lower()
    assert any(m == "Target.closeTarget" and p.get("targetId") == "tmp-race-1" for m, p in ws_calls)

    # [M2c] chrome-error:// error page returns explicit error (NOT off-origin redirect!)
    ws_calls.clear()
    monkeypatch.setattr(
        ws_client_mod,
        "connect",
        lambda *_a, **_kw: _RaceFakeWs(
            ready_sequence=[{"ready": "complete", "href": "chrome-error://chromewebdata/"}],
            dom_url="chrome-error://chromewebdata/",
        ),
    )
    res_chrome_err = await vb.inspect_local_browser("0", peek_url="/broken.html")
    assert not res_chrome_err.ok
    assert res_chrome_err.error is not None
    assert "chrome-error://" in res_chrome_err.error
    assert "redirected off-origin" not in res_chrome_err.summary.lower()
    assert any(m == "Target.closeTarget" and p.get("targetId") == "tmp-race-1" for m, p in ws_calls)


def test_gen32_remediation_m2_pass_negation_and_m3_structural_diff_edges(tmp_path: Path) -> None:
    # [m2] "All ..." confessions MUST be caught (not suppressed as negations).
    for bad_summary in (
        "All requirements are missing.",
        "All items remain broken.",
    ):
        p_bad = cv._UnifiedVerdictPayload(
            verdict="PASS",
            summary=bad_summary,
            passing_checks=["R1"],
            defects=[],
        )
        v_bad = cv.validate_unified_submission(
            p_bad,
            inspection_calls=1,
            images_inspected=0,
            captured_outputs=("R1 PASS: ok",),
            script_fail_lines=(),
            allow_retry=True,
        )
        assert v_bad.outcome == "needs_rationalization_review", f"Missed: {bad_summary!r}"

    # [m2] "Nothing ..." and "None of the/these ..." MUST NOT false-positive!
    for clean_summary in (
        "Nothing remains unresolved.",
        "Nothing is left unresolved.",
        "None of the items remain broken.",
        "None of these issues remain unresolved.",
    ):
        p_ok = cv._UnifiedVerdictPayload(
            verdict="PASS",
            summary=clean_summary,
            passing_checks=["R1"],
            defects=[],
        )
        v_ok = cv.validate_unified_submission(
            p_ok,
            inspection_calls=1,
            images_inspected=0,
            captured_outputs=("R1 PASS: ok",),
            script_fail_lines=(),
            allow_retry=True,
        )
        assert v_ok.outcome == "pass", f"False trigger on: {clean_summary!r}"

    # [m3] Relative backup_path resolves against cwd AND tiny max_chars strictly bounds length.
    ws = tmp_path / "ws_m3"
    bak_rel_dir = ws / ".backups"
    bak_rel_dir.mkdir(parents=True)
    (bak_rel_dir / "notes.md").write_text("# Intro\n## Findings\nBody\n", encoding="utf-8")
    (ws / "notes.md").write_text("# Intro\n## Summary\nBody\n", encoding="utf-8")

    diff_rel = ai.build_structural_preservation_diff(
        {"notes.md": ".backups/notes.md"},
        ["notes.md"],
        cwd=ws,
    )
    assert "Findings" in diff_rel and "Summary" in diff_rel

    for tiny_cap in (1, 5, 10, 14, 15, 16, 25):
        truncated = ai.build_structural_preservation_diff(
            {"notes.md": ".backups/notes.md"},
            ["notes.md"],
            cwd=ws,
            max_chars=tiny_cap,
        )
        assert len(truncated) <= tiny_cap, f"cap={tiny_cap} got len={len(truncated)}"
