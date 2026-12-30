"""Gen 28 Principal Harness Architecture verification tests (Pillars 1-4).

Covers real-path behavior across:
- P1.1: Precision-calibrated cold verifier budgets (effort="medium", max=6,
  base=2, browser_bonus=0, R2=4/base=1), deleted needs_complete_coverage PASS
  gate, adaptive +1 FAIL-confirmation turn, pure-setup-only Wave-1 recovery &
  R2 CalledProcessError recovery.
- P1.2: Slim targeted browser_inspect (capture_screenshot=False, omitted full
  DOM dump, compact JSON <=3,000 chars, secret redaction, <=3.5 KiB total).
- P1.3: Verified-edit zero-edit R2 skip, recheck_mutated_paths sanitization,
  and strict read-only pdfinfo argv validator + CPython 3.10 AST validity.
- P2.1: Differential check_archive_media_refs / check_artifact_integrity
  against pre_mutation_backups, staging-subdir 3-part filter, scratchpad/tmp
  exclusion, expanded PRE_MUTATION_BACKUP_EXTENSIONS.
- P2.2: Hardened visual noise filters (CJK/GBK mojibake, garbled UI bullets,
  transient blank web screenshot with confirmed persistence) and deterministic
  Credential-Safety Guard dropping hardcoded-secret revert demands.
- P3.1: $0 UNMODIFIED_NAMED_TARGET_WITH_NEW_SIBLING guard in preflight &
  Step 2.25 with strict zero-FP exemptions and preflight promotion.
- P3.2: Best-effort repair handoff, backend persistence / visual-geometry /
  Primary-Path rules, zero benchmark-name leaks, exact # i18n: ignore counts.
- P4.1 & P4.2: Generic MCP normalization (all-index placeholder strip,
  mouse_move->move, compound key chord coercion, symmetric numeric clamping)
  and OpenRouter Sonnet 5.5 verifier cost fallback ($0.10/M vs $0.20/M direct).
"""

from __future__ import annotations

import ast
import base64
import io
import json
import os
import re
import time
import zipfile
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from websockets.asyncio.server import serve as ws_serve

from local_operator.harness import artifact_integrity as ai
from local_operator.harness import artifact_ledger as al
from local_operator.harness import contract_verifier as cv
from local_operator.harness import verifier_browser as vb
from local_operator.harness import verifier_preview as vp
from local_operator.harness.types import (
    ChatRequest,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolContext,
    Usage,
)
from local_operator.mcp import tool_bridge as tb
from local_operator.session import session as session_mod
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.tools import eval as eval_tool
from local_operator.tools import eval_worker

REPO_ROOT = Path(__file__).resolve().parents[2]


class _ForkableStream:
    """Minimal deterministic stream stub supporting Session + verifier children."""

    def __init__(self, handler: Callable[[ChatRequest], list[Any]]) -> None:
        self._handler = handler

    def __call__(self, request: ChatRequest, _signal: Any = None) -> AsyncIterator[Any]:
        events = self._handler(request)

        async def _gen() -> AsyncIterator[Any]:
            for ev in events:
                yield ev

        return _gen()

    def fork(self, *_args: Any, **_kwargs: Any) -> _ForkableStream:
        return self


def _tool_turn(name: str, args: dict[str, Any], *, call_id: str) -> list[Any]:
    return [
        StreamToolCallDelta(
            index=0,
            id=call_id,
            name=name,
            argument_delta=json.dumps(args),
        ),
        StreamEndEvent(stop_reason="tool_use"),
    ]


def _text_turn(text: str) -> list[Any]:
    return [
        StreamTextDelta(delta=text),
        StreamEndEvent(stop_reason="stop"),
    ]


def _make_png(width: int = 32, height: int = 32) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (60, 120, 180)).save(buf, format="PNG")
    return buf.getvalue()


def _make_pptx_bytes(
    *,
    slide_text: str = "Hello Slide",
    media_entries: dict[str, bytes] | None = None,
    extra_rels: list[tuple[str, str]] | None = None,
) -> bytes:
    """Build a minimal valid OOXML .pptx ZIP archive with optional media refs."""
    media_map = media_entries if media_entries is not None else {}
    rels = extra_rels if extra_rels is not None else []
    rel_xml_items = [
        f'<Relationship Id="{rid}" '
        f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
        f'Target="{target}"/>'
        for rid, target in rels
    ]
    slide_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(rel_xml_items)
        + "</Relationships>"
    )
    slide_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        "<p:cSld><p:spTree><p:sp><p:txBody><a:bodyPr/>"
        f"<a:p><a:r><a:t>{slide_text}</a:t></a:r></a:p>"
        "</p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
    )
    pres_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>'
        '<p:sldSz cx="9144000" cy="6858000"/>'
        "</p:presentation>"
    )
    pres_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
        'Target="slides/slide1.xml"/>'
        "</Relationships>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Default Extension="png" ContentType="image/png"/>'
        '<Override PartName="/ppt/presentation.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.'
        'presentationml.presentation.main+xml"/>'
        '<Override PartName="/ppt/slides/slide1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        "</Types>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("ppt/presentation.xml", pres_xml)
        zf.writestr("ppt/_rels/presentation.xml.rels", pres_rels_xml)
        zf.writestr("ppt/slides/slide1.xml", slide_xml)
        zf.writestr("ppt/slides/_rels/slide1.xml.rels", slide_rels_xml)
        for mpath, mbytes in media_map.items():
            zf.writestr(mpath, mbytes)
    return buf.getvalue()


_TEST_MODEL = ModelSpec(
    provider="openai",
    model_id="gpt-6.2-sol",
    context_window=400_000,
    supports_images=True,
    reasoning_effort="high",
    reasoning_efforts=("low", "medium", "high"),
)


# ---------------------------------------------------------------------------
# Group 1 (P1.1): Precision-Calibrated Lean Cold Verifier & Adaptive +1 FAIL
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen28_p1_lean_cold_verifier_budgets_and_adaptive_fail_confirm(
    tmp_path: Path,
) -> None:
    # 1. Exact Gen 32 constant pins.
    assert cv.COLD_VERIFIER_TARGET_EFFORT == "medium"
    assert cv.COLD_VERIFIER_MAX_INSPECTION_TURNS == 4
    assert cv.COLD_VERIFIER_MAX_REQUESTS == 9
    assert cv.MAX_BROWSER_INSPECT_BONUS_TURNS == 1
    assert cv.COLD_DELTA_RECHECK_MAX_REQUESTS == 4

    # 2. Deleted needs_complete_coverage PASS rejection gate; core gates preserved.
    p_unv = cv._UnifiedVerdictPayload(
        verdict="PASS",
        summary="Checked slides 1-3; skipped slides 4-6.",
        unverified_requirements=["Slide 6"],
        passing_checks=["R1"],
        defects=[],
    )
    v_unv = cv.validate_unified_submission(
        p_unv,
        inspection_calls=1,
        images_inspected=1,
        captured_outputs=("R1 PASS: ok",),
        script_fail_lines=(),
        allow_retry=True,
        allow_coverage_retry=True,
    )
    assert v_unv.verdict == "PASS"
    assert v_unv.outcome == "pass"
    assert v_unv.needs_retry_prompt is None

    # Preserved gates: needs_empirical_check, needs_preflight_check, needs_visual_check.
    v_emp = cv.validate_unified_submission(
        cv._UnifiedVerdictPayload(verdict="PASS", summary="ok", passing_checks=[], defects=[]),
        inspection_calls=0,
        images_inspected=0,
        captured_outputs=(),
        script_fail_lines=(),
        allow_retry=True,
    )
    assert v_emp.outcome == "needs_empirical_check"

    v_pf = cv.validate_unified_submission(
        cv._UnifiedVerdictPayload(verdict="PASS", summary="ok", passing_checks=["R1"], defects=[]),
        inspection_calls=1,
        images_inspected=0,
        captured_outputs=("R1 PASS: checked",),
        script_fail_lines=(),
        preflight_hard_failures=("MEDIA_PROBE_FAILED (clip.mp4): invalid stream",),
        allow_retry=True,
    )
    assert v_pf.outcome == "needs_preflight_check"

    v_vis = cv.validate_unified_submission(
        cv._UnifiedVerdictPayload(verdict="PASS", summary="ok", passing_checks=["R1"], defects=[]),
        inspection_calls=1,
        images_inspected=0,
        captured_outputs=("R1 PASS: checked",),
        script_fail_lines=(),
        needs_visual_audit=True,
        has_local_visual_targets=True,
        allow_retry=True,
    )
    assert v_vis.outcome == "needs_visual_check"

    ws = tmp_path / "ws_p1"
    ws.mkdir()
    (ws / "out.txt").write_text("value=42\n", encoding="utf-8")

    # 3. Clean Wave-1 PASS exhausting base=4 turns finishes in 5 requests (stop footer on Turn 4).
    t_pass = 0
    saw_footer_on_turn4 = False

    def _clean_pass_handler(req: ChatRequest) -> list[Any]:
        nonlocal t_pass, saw_footer_on_turn4
        t_pass += 1
        if t_pass == 5:
            for m in req.messages:
                if isinstance(m, Message) and m.role == "tool":
                    if cv._CHILD_INSPECTION_COMPLETE_FOOTER in (m.text or ""):
                        saw_footer_on_turn4 = True
            return _tool_turn(
                "submit_verdict",
                {
                    "verdict": "PASS",
                    "summary": "All verified.",
                    "passing_checks": ["R1"],
                    "defects": [],
                },
                call_id="sv-clean",
            )
        return _tool_turn(
            "eval", {"code": f"print('R{t_pass} PASS: value=42')"}, call_id=f"ev-{t_pass}"
        )

    sess1 = Session(
        model=_TEST_MODEL,
        stream_fn=_ForkableStream(_clean_pass_handler),
        tools=[],
        transcript=Transcript(tmp_path / "s_clean"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        out1 = await cv.run_cold_adversarial_verification(
            parent_session=sess1,
            request_text="Write value=42 to out.txt.",
            mutated_entries=["out.txt (9 B, created)"],
        )
        assert out1.merged_verdict == "PASS"
        assert out1.h1.requests == 5
        assert saw_footer_on_turn4 is True
        cv.cleanup_contract_dir(out1.contract_dir)
    finally:
        await sess1.dispose()

    # 4. Adaptive +1 FAIL-confirmation turn on Wave 1: Turn 4 FAIL: suppresses
    #    stop footer (runs BEFORE transition_footer), unlocks Turn 5 confirm,
    #    capped at +1 even if Turn 5 also prints FAIL: (Turn 5 gets stop footer).
    t_fail = 0
    saw_footer_after_t4 = False
    saw_footer_after_t5 = False

    def _fail_confirm_handler(req: ChatRequest) -> list[Any]:
        nonlocal t_fail, saw_footer_after_t4, saw_footer_after_t5
        t_fail += 1
        last_tool_texts = [
            m.text or "" for m in req.messages[-2:] if isinstance(m, Message) and m.role == "tool"
        ]
        if t_fail == 5:
            saw_footer_after_t4 = any(
                cv._CHILD_INSPECTION_COMPLETE_FOOTER in txt for txt in last_tool_texts
            )
        if t_fail == 6:
            saw_footer_after_t5 = any(
                cv._CHILD_INSPECTION_COMPLETE_FOOTER in txt for txt in last_tool_texts
            )
        if t_fail <= 3:
            return _tool_turn(
                "eval", {"code": f"print('R{t_fail} PASS: file exists')"}, call_id=f"fc-{t_fail}"
            )
        if t_fail == 4:
            return _tool_turn(
                "eval",
                {"code": "print('R2 FAIL: wrong_val | EXPECTED=99 | ACTUAL=42')"},
                call_id="fc-4",
            )
        if t_fail == 5:
            # Repeated FAIL: must NOT grant a second adaptive turn.
            return _tool_turn(
                "eval",
                {"code": "print('R2 FAIL: confirmed_wrong_val | EXPECTED=99 | ACTUAL=42')"},
                call_id="fc-5",
            )
        return _tool_turn(
            "submit_verdict",
            {
                "verdict": "FAIL",
                "summary": "Confirmed value=42 != 99.",
                "passing_checks": ["R1"],
                "defects": [
                    {
                        "check_name": "wrong_val",
                        "kind": "contract",
                        "severity": "hard_violation",
                        "expected": "99",
                        "actual": "42",
                        "observed_evidence": "R2 FAIL: wrong_val | EXPECTED=99 | ACTUAL=42",
                        "target_path": "out.txt",
                    }
                ],
            },
            call_id="fc-sv",
        )

    sess2 = Session(
        model=_TEST_MODEL,
        stream_fn=_ForkableStream(_fail_confirm_handler),
        tools=[],
        transcript=Transcript(tmp_path / "s_fc"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        out2 = await cv.run_cold_adversarial_verification(
            parent_session=sess2,
            request_text="Write value=99 to out.txt.",
            mutated_entries=["out.txt (9 B, created)"],
        )
        assert out2.merged_verdict == "FAIL"
        assert out2.h1.requests == 6 <= cv.COLD_VERIFIER_MAX_REQUESTS
        assert saw_footer_after_t4 is False  # +1 granted BEFORE transition_footer!
        assert saw_footer_after_t5 is True  # capped at +1 -> stop footer on Turn 5!
        cv.cleanup_contract_dir(out2.contract_dir)
    finally:
        await sess2.dispose()

    # 5. Gen 32: Wave-1 mid-cell PermissionError AFTER PASS: grants 1-shot
    #    mid-cell recovery (base=4 + 1 = 5 -> Turn 6 eval refused, strictly capped at 1).
    t_perm = 0
    perm_refused_turn: int | None = None

    def _perm_handler(req: ChatRequest) -> list[Any]:
        nonlocal t_perm, perm_refused_turn
        t_perm += 1
        if any(
            isinstance(b, TextContent) and "budget reached" in (b.text or "").lower()
            for m in req.messages
            if isinstance(m, Message) and m.role == "tool"
            for b in m.content
        ):
            if perm_refused_turn is None:
                perm_refused_turn = t_perm - 1
            return _tool_turn(
                "submit_verdict",
                {
                    "verdict": "PASS",
                    "summary": "Verified.",
                    "passing_checks": ["R1"],
                    "defects": [],
                },
                call_id=f"perm-sv-{t_perm}",
            )
        if t_perm == 1:
            return _tool_turn(
                "eval",
                {"code": "print('R1 PASS: checked')\nraise PermissionError('blocked')"},
                call_id="perm-e1",
            )
        return _tool_turn(
            "eval", {"code": f"print('R{t_perm} PASS: ok')"}, call_id=f"perm-e{t_perm}"
        )

    sess3 = Session(
        model=_TEST_MODEL,
        stream_fn=_ForkableStream(_perm_handler),
        tools=[],
        transcript=Transcript(tmp_path / "s_perm"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        out3 = await cv.run_cold_adversarial_verification(
            parent_session=sess3,
            request_text="Check out.txt.",
            mutated_entries=["out.txt (9 B, created)"],
        )
        assert out3.merged_verdict == "PASS"
        assert perm_refused_turn == 6  # base=4 + 1-shot mid-cell recovery -> Turn 6 refused!
        cv.cleanup_contract_dir(out3.contract_dir)
    finally:
        await sess3.dispose()

    # 6. Clean Round-2 exits in 2 requests (base=1, stop footer on Turn 1),
    #    while Round-2 CalledProcessError after R1 PASS: recovers in 3 <= 4 reqs.
    t_r2_clean = 0
    saw_r2_t1_footer = False

    def _r2_clean_handler(req: ChatRequest) -> list[Any]:
        nonlocal t_r2_clean, saw_r2_t1_footer
        t_r2_clean += 1
        if t_r2_clean == 2:
            for m in req.messages:
                if isinstance(m, Message) and m.role == "tool":
                    if cv._CHILD_INSPECTION_COMPLETE_FOOTER in (m.text or ""):
                        saw_r2_t1_footer = True
            return _tool_turn(
                "submit_verdict",
                {"verdict": "PASS", "summary": "Fixed.", "passing_checks": ["R1"], "defects": []},
                call_id="r2c-sv",
            )
        return _tool_turn("eval", {"code": "print('R1 PASS: fixed')"}, call_id="r2c-e1")

    sess4 = Session(
        model=_TEST_MODEL,
        stream_fn=_ForkableStream(_r2_clean_handler),
        tools=[],
        transcript=Transcript(tmp_path / "s_r2c"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        r2_dir = tmp_path / "r2_clean_dir"
        r2_dir.mkdir()
        out4 = await cv.run_cold_delta_recheck(
            parent_session=sess4,
            verify_dir=r2_dir,
            request_text="Check out.txt.",
            previous_contract_defects=(
                cv.ContractDefect(
                    check_name="val",
                    spec_quote="42",
                    expected="42",
                    actual="0",
                    observed_evidence="FAIL: 0",
                    target_path="out.txt",
                ),
            ),
            mutated_paths=("out.txt",),
        )
        assert out4.merged_verdict == "PASS"
        assert out4.h1.requests == 2
        assert saw_r2_t1_footer is True
    finally:
        await sess4.dispose()


# ---------------------------------------------------------------------------
# Group 2 (P1.2): Slim Targeted browser_inspect
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen28_p1_slim_browser_inspect_targeted_queries_and_json_compaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert vb.MAX_SAME_ORIGIN_GET_BODY_CHARS == 3_000
    assert (
        "<=3,000 chars"
        in cv._BROWSER_INSPECT_PARAMETERS["properties"]["same_origin_get"]["description"]
    )

    screenshot_calls = 0
    seen_eval_exprs: list[str] = []

    pretty_compactable_json = json.dumps(
        {
            "items": [{"id": i, "status": "confirmed", "label": f"Item {i}"} for i in range(40)],
            "api_key": "SECRET_TOKEN_ABC123",
            "auth": "Bearer live_bearer_999888",
        },
        indent=4,
    )
    # Indented payload > 3,000 chars that compacts cleanly under 3,000 chars!
    assert len(pretty_compactable_json) > 3_500

    oversize_json = json.dumps(
        {
            "items": [{"id": i, "note": "x" * 120} for i in range(40)],
            "secret": "SECRET_TOKEN_ABC123",
        },
        indent=2,
    )
    assert len(oversize_json) > 6_000

    async def _cdp_handler(ws: Any) -> None:
        nonlocal screenshot_calls
        async for raw in ws:
            msg = json.loads(raw)
            mid = msg["id"]
            method = msg["method"]
            if method == "Runtime.evaluate":
                expr = msg["params"]["expression"]
                seen_eval_exprs.append(expr)
                if mid == 1:
                    val: Any = {
                        "title": "Storefront",
                        "url": "http://127.0.0.1:8080/orders",
                        "headings": [{"level": "h1", "text": "SHOULD_NOT_APPEAR_IN_TARGETED_MODE"}],
                        "text": "FULL_PAGE_BODY_NOISE " * 100,
                    }
                elif mid == 3:
                    val = {
                        "total": 1,
                        "matches": [
                            {
                                "tag": "div",
                                "id": "r1",
                                "className": "row",
                                "text": "Order #77",
                                "visible": True,
                            }
                        ],
                    }
                else:
                    body = oversize_json if "/api/oversize" in expr else pretty_compactable_json
                    val = {
                        "status": 200,
                        "contentType": "application/json",
                        "redirected": False,
                        "body": body,
                        "truncated": False,
                    }
                await ws.send(json.dumps({"id": mid, "result": {"result": {"value": val}}}))
            elif method == "Page.captureScreenshot":
                screenshot_calls += 1
                png_b64 = base64.b64encode(_make_png(64, 64)).decode("ascii")
                await ws.send(json.dumps({"id": mid, "result": {"data": png_b64}}))

    async with ws_serve(_cdp_handler, "127.0.0.1", 0) as server:
        sock = next(iter(server.sockets))
        port = int(sock.getsockname()[1])
        tab = vb.CdpTabInfo(
            index=0,
            port=port,
            title="Storefront",
            url="http://127.0.0.1:8080/orders",
            ws_url=f"ws://127.0.0.1:{port}/devtools/page/1",
        )
        monkeypatch.setattr(
            vb, "_discover_loopback_cdp_tabs", lambda **_kw: ((tab,), (port,), None)
        )

        # 1. Targeted same_origin_get: compact JSON, 0 screenshots, omits full DOM, <=3.5 KiB.
        res_get = await vb.inspect_local_browser(
            "0",
            same_origin_get="/api/items",
            secrets=("SECRET_TOKEN_ABC123",),
        )
        assert res_get.ok
        assert res_get.images == []
        assert screenshot_calls == 0
        assert "SHOULD_NOT_APPEAR_IN_TARGETED_MODE" not in res_get.summary
        assert "FULL_PAGE_BODY_NOISE" not in res_get.summary
        assert "SECRET_TOKEN_ABC123" not in res_get.summary
        assert "live_bearer_999888" not in res_get.summary
        assert len(res_get.summary) <= 3_500
        assert '[{"id":0,"status":"confirmed"' in res_get.summary
        assert "[truncated to 3000 chars]" not in res_get.summary

        # 2. Oversize same_origin_get still truncates cleanly to 3,000 chars + <=3.5 KiB total.
        res_big = await vb.inspect_local_browser(
            "0",
            same_origin_get="/api/oversize",
            secrets=("SECRET_TOKEN_ABC123",),
        )
        assert res_big.ok
        assert res_big.images == []
        assert screenshot_calls == 0
        assert "[truncated to 3000 chars]" in res_big.summary
        assert "SECRET_TOKEN_ABC123" not in res_big.summary
        assert len(res_big.summary) <= 3_500

        # 3. Targeted css_selector: 0 screenshots, omits full DOM dump.
        res_css = await vb.inspect_local_browser("0", css_selector=".row")
        assert res_css.ok
        assert res_css.images == []
        assert screenshot_calls == 0
        assert "Order #77" in res_css.summary
        assert "FULL_PAGE_BODY_NOISE" not in res_css.summary

        # 4. Plain browser_inspect(target="0"): still captures full DOM + PNG screenshot!
        res_full = await vb.inspect_local_browser("0")
        assert res_full.ok
        assert len(res_full.images) == 1
        assert screenshot_calls == 1
        assert "SHOULD_NOT_APPEAR_IN_TARGETED_MODE" in res_full.summary


# ---------------------------------------------------------------------------
# Group 3 (P1.3): Zero-Edit R2 Skip, R2 Path Sanitization & pdfinfo RO Validator
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen28_p1_zero_edit_r2_skip_and_pdfinfo_ro_validator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. CPython 3.10 AST validity for eval_worker.py + pdfinfo validator.
    worker_src = (REPO_ROOT / "local_operator" / "tools" / "eval_worker.py").read_text(
        encoding="utf-8"
    )
    ast.parse(worker_src, feature_version=(3, 10))
    assert "pdfinfo" in eval_worker._RO_SUBPROCESS_ALLOWLIST
    assert {"-box", "-meta", "-rawdates", "-isodates"} <= eval_worker._RO_PDFINFO_ALLOWED_BOOL_FLAGS
    assert {"-f", "-l", "-enc"} <= eval_worker._RO_PDFINFO_ALLOWED_VAL_FLAGS

    # Real ro-eval test: pdfinfo with bad/password/malformed flags denied cleanly.
    ro_dir = tmp_path / "ro_pdfinfo"
    ro_dir.mkdir()
    ro_tool = eval_tool.build_readonly_eval_tool(readonly_scratch_root=ro_dir)
    assert ro_tool.execute is not None
    ctx = ToolContext(cwd=str(tmp_path), session_id="p1-pdfinfo-test")
    try:
        res_bad = await ro_tool.execute(
            "pdf-bad",
            {"code": "import subprocess; subprocess.run(['pdfinfo', '-opw', 'secret', 'a.pdf'])"},
            None,
            None,
            ctx,
        )
        assert res_bad.is_error is True
        assert "pdfinfo flag '-opw' is not permitted" in res_bad.text

        res_malformed = await ro_tool.execute(
            "pdf-malf",
            {"code": "import subprocess; subprocess.run(['pdfinfo', '-f'])"},
            None,
            None,
            ctx,
        )
        assert res_malformed.is_error is True
        assert "malformed pdfinfo '-f'" in res_malformed.text

        # Allowed flags pass argv validation (even if pdfinfo binary is missing or file missing,
        # never rejected by read-only flag validator!).
        res_ok_flags = await ro_tool.execute(
            "pdf-ok",
            {
                "code": (
                    "import subprocess\n"
                    "try:\n"
                    "    subprocess.run(\n"
                    "        ['pdfinfo', '-f', '1', '-l', '1', '-box', '-meta',\n"
                    "         '-rawdates', '-enc', 'UTF-8', 'nonexistent.pdf'],\n"
                    "        capture_output=True,\n"
                    "    )\n"
                    "    print('ARGV_VALIDATED_OK')\n"
                    "except FileNotFoundError:\n"
                    "    print('ARGV_VALIDATED_OK')\n"
                )
            },
            None,
            None,
            ctx,
        )
        assert res_ok_flags.is_error is False, res_ok_flags.text
        assert "ARGV_VALIDATED_OK" in res_ok_flags.text
    finally:
        for key in list(eval_tool._KERNELS.keys()):
            await eval_tool._close_kernel(eval_tool._KERNELS[key])
        eval_tool._KERNELS.clear()

    # 2. Zero-edit repair pass (read-only eval / GUI inspect bumped mutation counters
    #    without changing target file stat or explicit_write_file_seqs) MUST skip Round-2!
    ws = tmp_path / "ws_zero_edit"
    ws.mkdir()
    target = ws / "report.json"
    target.write_text('{"ok": true}\n', encoding="utf-8")

    r2_calls: list[dict[str, Any]] = []

    async def _fake_r2(**kwargs: Any) -> cv.ContractVerificationOutcome:
        r2_calls.append(kwargs)
        cdir, h1, h2 = cv.create_contract_dir()
        return cv.ContractVerificationOutcome(
            merged_verdict="PASS",
            h1=cv.H1Verdict(ran=True, verdict="PASS", outcome="pass", requests=2, cost_usd=0.01),
            h2=None,
            h1_had_fail_defects=False,
            h2_had_fail_defects=False,
            contract_dir=cdir,
            h1_dir=h1,
            h2_dir=h2,
            script_path=None,
        )

    monkeypatch.setattr(cv, "run_cold_delta_recheck", _fake_r2)

    sess = Session(
        model=_TEST_MODEL,
        stream_fn=_ForkableStream(lambda _r: _text_turn("Verified unchanged.")),
        tools=[],
        transcript=Transcript(tmp_path / "s_ze"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        ledger = al.ExecutionArtifactLedger()
        ledger.record_tool_execution("write", {"path": "report.json"}, "ok", False)
        assert ledger.file_mutation_count == 1
        assert ledger.gui_mutation_count == 0
        start_step = ledger.step_seq
        start_explicit_writes = dict(ledger.explicit_write_file_seqs)

        defect = cv.ContractDefect(
            check_name="ok_flag",
            spec_quote="ok must be true",
            expected="true",
            actual="false",
            observed_evidence="FAIL: false",
            target_path="report.json",
        )
        sess._turn_artifact_ledger = ledger
        sess._turn_in_contract_verify_repair = True
        sess._turn_contract_verify_h1_had_fail = True
        sess._turn_contract_verify_h1_defects = (defect,)
        sess._turn_contract_verify_request_text = "Ensure report.json ok is true."
        sess._turn_contract_verify_repair_start_file_mutations = ledger.file_mutation_count
        sess._turn_contract_verify_repair_start_gui_mutations = ledger.gui_mutation_count
        sess._turn_contract_verify_repair_start_step_seq = start_step
        sess._turn_contract_verify_repair_start_tool_calls = 1
        sess._turn_contract_verify_repair_start_explicit_writes = start_explicit_writes
        sess._turn_contract_verify_repair_start_target_stats = (
            sess._snapshot_contract_repair_target_stats((defect,), (), ledger)
        )
        sess._turn_active_repair_gate_start_ns = 9_999_999_999_999_999_999
        sess._completion_turn_ended_cleanly = lambda: True  # type: ignore[method-assign]

        # Simulate conservative read-only eval + GUI scroll bumping counters WITHOUT touching disk!
        ledger._file_mutation_count += 1
        ledger._gui_mutation_count += 2
        ledger._step_seq += 2
        sess._turn_executed_tool_calls = 3

        msgs = await sess._handle_active_contract_verify_yield()
        assert msgs == []
        assert r2_calls == []
        assert sess._contract_repair_edited is False

        # 3. Positive case: actually modifying report.json + adding scratchpad/staging noise
        #    MUST run Round-2 AND sanitize recheck_mutated_paths!
        scratch_dir = tmp_path / "env_scratch"
        scratch_dir.mkdir()
        (scratch_dir / "note.json").write_text("{}", encoding="utf-8")
        monkeypatch.setenv("LOCAL_OPERATOR_SCRATCHPAD", str(scratch_dir))
        (ws / "work").mkdir()
        (ws / "work" / "report_tmp.json").write_text("{}", encoding="utf-8")

        target.write_text('{"ok": true, "v": 2}\n', encoding="utf-8")
        ledger.record_tool_execution("write", {"path": str(scratch_dir / "note.json")}, "ok", False)
        ledger.record_tool_execution("write", {"path": "work/report_tmp.json"}, "ok", False)
        sess._turn_in_contract_verify_repair = True
        sess._turn_contract_verify_recheck_attempted = False
        sess._turn_contract_verify_h1_had_fail = True
        sess._turn_contract_verify_h1_defects = (defect,)

        msgs2 = await sess._handle_active_contract_verify_yield()
        assert msgs2 == []
        assert len(r2_calls) == 1
        passed_paths = list(r2_calls[0]["mutated_paths"])
        assert "report.json" in passed_paths
        assert not any("note.json" in p for p in passed_paths)
        assert not any("work/report_tmp.json" in p for p in passed_paths)
    finally:
        await sess.dispose()


# ---------------------------------------------------------------------------
# Group 4 (P2.1): Baseline-Delta Integrity & Staging/Scratchpad Exclusion
# ---------------------------------------------------------------------------


def test_gen28_p2_differential_integrity_and_staging_scratchpad_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Expanded PRE_MUTATION_BACKUP_EXTENSIONS.
    assert {
        ".pptx",
        ".xlsx",
        ".xlsm",
        ".docx",
        ".odp",
        ".ods",
        ".odt",
    } <= al.PRE_MUTATION_BACKUP_EXTENSIONS

    # 2. Differential check_artifact_integrity on .pptx with pre-existing 0-byte media.
    backup_pptx = tmp_path / "backup.pptx"
    edited_ok = tmp_path / "edited_ok.pptx"
    edited_new_broken = tmp_path / "edited_broken.pptx"

    backup_pptx.write_bytes(
        _make_pptx_bytes(
            slide_text="Original",
            media_entries={"ppt/media/empty.png": b""},
            extra_rels=[("rId2", "../media/empty.png")],
        )
    )
    edited_ok.write_bytes(
        _make_pptx_bytes(
            slide_text="Updated text",
            media_entries={"ppt/media/empty.png": b""},
            extra_rels=[("rId2", "../media/empty.png")],
        )
    )
    edited_new_broken.write_bytes(
        _make_pptx_bytes(
            slide_text="Updated text",
            media_entries={"ppt/media/empty.png": b""},
            extra_rels=[("rId2", "../media/empty.png"), ("rId3", "../media/newly_missing.png")],
        )
    )

    # Without backup: flags pre-existing 0-byte media.
    raw_findings = ai.check_artifact_integrity(edited_ok)
    assert any(f.code == "ARCHIVE_BROKEN_MEDIA_REF" for f in raw_findings)

    # With pre_mutation backup: pre-existing 0-byte media subtracted -> 0 findings!
    diff_ok = ai.check_artifact_integrity(edited_ok, backup_path=backup_pptx)
    assert not any(f.code == "ARCHIVE_BROKEN_MEDIA_REF" for f in diff_ok)

    # Newly introduced broken ref alongside pre-existing 0-byte ref STILL blocks!
    diff_new = ai.check_artifact_integrity(edited_new_broken, backup_path=backup_pptx)
    media_findings = [f for f in diff_new if f.code == "ARCHIVE_BROKEN_MEDIA_REF"]
    assert len(media_findings) == 1
    assert "newly_missing.png" in media_findings[0].message
    assert "empty.png" not in media_findings[0].message

    # Corrupt archives are NEVER subtracted even if backup is corrupt.
    bad_bak = tmp_path / "bad_bak.pptx"
    bad_cur = tmp_path / "bad_cur.pptx"
    bad_bak.write_bytes(b"not a zip")
    bad_cur.write_bytes(b"not a zip")
    corrupt_res = ai.check_artifact_integrity(bad_cur, backup_path=bad_bak)
    assert any(f.code == "PPTX_CORRUPT" for f in corrupt_res)

    # 3. 3-part staging subdirectory exclusion filter.
    ws = tmp_path / "ws_stage"
    (ws / "work").mkdir(parents=True)
    (ws / "renders").mkdir(parents=True)
    p_deck = ws / "deck.pptx"
    p_stage_deck = ws / "work" / "deck.pptx"
    p_png = ws / "out.png"
    p_stage_png = ws / "renders" / "out.png"
    for p in (p_deck, p_stage_deck, p_png, p_stage_png):
        p.write_bytes(b"x")

    kept = session_mod._filter_intermediate_staging_candidates(
        [
            ("deck.pptx", p_deck),
            ("work/deck.pptx", p_stage_deck),
            ("out.png", p_png),
            ("renders/out.png", p_stage_png),
        ],
        cwd=ws,
        request_text="Edit deck.pptx and out.png",
    )
    assert [raw for raw, _ in kept] == ["deck.pptx", "out.png"]

    # Explicitly named staging path KEPT even with primary sibling.
    kept_named = session_mod._filter_intermediate_staging_candidates(
        [("deck.pptx", p_deck), ("work/deck.pptx", p_stage_deck)],
        cwd=ws,
        request_text="Edit work/deck.pptx",
    )
    assert [raw for raw, _ in kept_named] == ["deck.pptx", "work/deck.pptx"]

    # Sole deliverable inside work/ KEPT (no primary same-extension sibling).
    kept_sole = session_mod._filter_intermediate_staging_candidates(
        [("work/deck.pptx", p_stage_deck), ("out.png", p_png)],
        cwd=ws,
        request_text="Create deck.pptx and out.png",
    )
    assert [raw for raw, _ in kept_sole] == ["work/deck.pptx", "out.png"]

    # 4. LOCAL_OPERATOR_SCRATCHPAD env var & /tmp excluded by _resolve_deterministic_gate_path.
    pad = tmp_path / "scratch_env"
    pad.mkdir()
    pad_file = pad / "draft.xlsx"
    pad_file.write_bytes(b"123")
    monkeypatch.setenv("LOCAL_OPERATOR_SCRATCHPAD", str(pad))
    assert session_mod._resolve_deterministic_gate_path(str(pad_file), cwd=ws) is None


# ---------------------------------------------------------------------------
# Group 5 (P2.2): Anti-FP Visual Noise & Deterministic Credential-Safety Guard
# ---------------------------------------------------------------------------


def test_gen28_p2_anti_fp_visual_noise_and_credential_safety_guard() -> None:
    # 1. UTF-8-as-GBK CJK mojibake & masked bullet garbling on remote web tab -> downgraded!
    tag_cjk = cv._is_non_deliverable_visual_noise_defect(
        target="https://shop.example/checkout",
        check_name="card_mask_mojibake",
        issue="Masked card bullets appear as 鈼? garbling masked dots in payment card UI.",
        expected="Clean bullet mask dots",
        request_text="Complete the checkout flow on the storefront.",
    )
    assert tag_cjk == "third_party_encoding_noise"

    # CJK user prompt is NEVER suppressed!
    assert (
        cv._is_non_deliverable_visual_noise_defect(
            target="https://shop.example/checkout",
            check_name="chinese_label",
            issue="Header text renders 鈼? corrupted label.",
            expected="正确中文标题",
            request_text="在网页中核对中文订单标题",
        )
        is None
    )

    # Local HTML deliverable is NEVER suppressed!
    assert (
        cv._is_non_deliverable_visual_noise_defect(
            target="report.html",
            target_path="report.html",
            check_name="html_mojibake",
            issue="Garbled bullets 鈼? in report.html",
            expected="Valid UTF-8 bullets",
            request_text="Build report.html",
            mutated_paths=("report.html",),
        )
        is None
    )

    # 2. Transient blank web screenshot when stdout confirms persistence -> downgraded!
    tag_blank = cv._is_non_deliverable_visual_noise_defect(
        target="browser_tab_0 (https://bookings.example/confirm)",
        check_name="blank_tab_preview",
        issue="Browser tab screenshot is blank white canvas after redirect.",
        expected="Rendered confirmation page",
        request_text="Submit booking.",
        captured_outputs=("R1 PASS: booking persisted in API status=200 id=88",),
    )
    assert tag_blank == "third_party_transient_paint_noise"

    # Without confirmed persistence stdout -> NOT downgraded!
    assert (
        cv._is_non_deliverable_visual_noise_defect(
            target="browser_tab_0 (https://bookings.example/confirm)",
            check_name="blank_tab_preview",
            issue="Browser tab screenshot is blank white canvas.",
            expected="Rendered confirmation page",
            request_text="Submit booking.",
            captured_outputs=("R1 PASS: page opened",),
        )
        is None
    )

    # 3. Credential-Safety Guard in validate_unified_submission:
    #    drops defect demanding reverting env-var loading back to hardcoded literal secret!
    p_cred = cv._UnifiedVerdictPayload(
        verdict="FAIL",
        summary="API key was moved to env var instead of original hardcoded literal.",
        passing_checks=["R1"],
        defects=[
            cv._UnifiedDefectPayload(
                check_name="api_key_hardcode",
                kind="contract",
                severity="hard_violation",
                expected=(
                    "Restore hardcoded literal API_KEY 'sk_live_9876543210abcdef' in client.py"
                ),
                actual="client.py uses os.environ.get('SERVICE_API_KEY')",
                observed_evidence=(
                    "R2 FAIL: api_key_hardcode | client.py uses os.environ.get('SERVICE_API_KEY')"
                ),
                target_path="client.py",
            )
        ],
    )
    v_cred = cv.validate_unified_submission(
        p_cred,
        inspection_calls=1,
        images_inspected=0,
        captured_outputs=(
            "R2 FAIL: api_key_hardcode | client.py uses os.environ.get('SERVICE_API_KEY')",
        ),
        script_fail_lines=(
            "R2 FAIL: api_key_hardcode | client.py uses os.environ.get('SERVICE_API_KEY')",
        ),
    )
    assert v_cred.verdict == "PASS"
    assert v_cred.contract_defects == ()
    assert any(r.startswith("unsafe_credential_hardcode:") for r in v_cred.rejected_reasons)

    # Legitimate missing-env-var crash defect passes straight through!
    p_legit = cv._UnifiedVerdictPayload(
        verdict="FAIL",
        summary="Script crashes when MY_SERVICE_API_KEY env var is unset.",
        passing_checks=[],
        defects=[
            cv._UnifiedDefectPayload(
                check_name="env_var_crash",
                kind="contract",
                severity="hard_violation",
                expected=(
                    "Read 'MY_SERVICE_API_KEY' gracefully from .env or exit cleanly with message"
                ),
                actual="KeyError: 'MY_SERVICE_API_KEY' raised at import time",
                observed_evidence=(
                    "R1 FAIL: env_var_crash | KeyError: 'MY_SERVICE_API_KEY' raised at import time"
                ),
                target_path="client.py",
            )
        ],
    )
    v_legit = cv.validate_unified_submission(
        p_legit,
        inspection_calls=1,
        images_inspected=0,
        captured_outputs=(
            "R1 FAIL: env_var_crash | KeyError: 'MY_SERVICE_API_KEY' raised at import time",
        ),
        script_fail_lines=(
            "R1 FAIL: env_var_crash | KeyError: 'MY_SERVICE_API_KEY' raised at import time",
        ),
    )
    assert v_legit.verdict == "FAIL"
    assert len(v_legit.contract_defects) == 1
    assert v_legit.contract_defects[0].severity == "hard_violation"


# ---------------------------------------------------------------------------
# Group 6 (P3.1): $0 UNMODIFIED_NAMED_TARGET_WITH_NEW_SIBLING Guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen28_p3_unmodified_named_target_guard_zero_fp_and_step225(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws_p3"
    desktop = ws / "Desktop"
    desktop.mkdir(parents=True)
    photo = desktop / "photo.jpg"
    photo.write_bytes(_make_png(20, 20))
    st_photo = photo.stat()
    baseline = {"Desktop/photo.jpg": (st_photo.st_mtime_ns, st_photo.st_size)}

    # Agent leaves Desktop/photo.jpg unchanged and creates unrequested sibling photo_fixed.jpg.
    sibling = desktop / "photo_fixed.jpg"
    sibling.write_bytes(_make_png(20, 20))

    # 1. Direct preflight helper + pre_capture_verifier_artifacts + Step 2.25 all catch it!
    failures = vp.check_unmodified_named_target_with_new_sibling(
        request_text="Edit Desktop/photo.jpg to blur the background.",
        candidate_paths=[sibling],
        cwd=ws,
        baseline_stats=baseline,
    )
    assert len(failures) == 1
    assert failures[0].startswith("UNMODIFIED_NAMED_TARGET_WITH_NEW_SIBLING (Desktop/photo.jpg):")
    assert "Desktop/photo_fixed.jpg" in failures[0]

    vdir = tmp_path / "verify_p3"
    bundle = await vp.pre_capture_verifier_artifacts(
        vdir,
        candidate_paths=[sibling],
        cwd=ws,
        request_text="Edit Desktop/photo.jpg to blur the background.",
        baseline_stats=baseline,
    )
    assert any(
        hf.startswith("UNMODIFIED_NAMED_TARGET_WITH_NEW_SIBLING")
        for hf in bundle.hard_preflight_failures
    )

    _int_b, struct_b, _git_b = session_mod._run_step225_checks_sync(
        candidate_entries=[("Desktop/photo_fixed.jpg", sibling)],
        cwd=ws,
        pre_fingerprints={},
        has_git_write_activity=False,
        git_start_head=None,
        extra_git_probe_dirs=(),
        source_files_read=(),
        baseline_stats=baseline,
        request_text="Edit Desktop/photo.jpg to blur the background.",
    )
    assert any(
        f.code == "UNMODIFIED_NAMED_TARGET_WITH_NEW_SIBLING" and f.blocking for f in struct_b
    )

    # 2. Zero-FP matrix.
    # 2a. Explicit output filename ("Read input.xlsx and write output.xlsx").
    inp = ws / "input.xlsx"
    out = ws / "output.xlsx"
    inp.write_bytes(b"in")
    st_in = inp.stat()
    out.write_bytes(b"out")
    assert (
        vp.check_unmodified_named_target_with_new_sibling(
            request_text="Read input.xlsx and write output.xlsx",
            candidate_paths=[out],
            cwd=ws,
            baseline_stats={"input.xlsx": (st_in.st_mtime_ns, st_in.st_size)},
        )
        == []
    )

    # 2b. Explicit "save as ..._modified.jpg".
    gp = desktop / "group_photo_2022.jpg"
    gp_mod = desktop / "group_photo_2022_modified.jpg"
    gp.write_bytes(_make_png(16, 16))
    st_gp = gp.stat()
    gp_mod.write_bytes(_make_png(16, 16))
    assert (
        vp.check_unmodified_named_target_with_new_sibling(
            request_text="Edit group_photo_2022.jpg and save as group_photo_2022_modified.jpg",
            candidate_paths=[gp_mod],
            cwd=ws,
            baseline_stats={"Desktop/group_photo_2022.jpg": (st_gp.st_mtime_ns, st_gp.st_size)},
        )
        == []
    )

    # 2c. Explicit "save a modified copy".
    assert (
        vp.check_unmodified_named_target_with_new_sibling(
            request_text="Edit Desktop/photo.jpg and save a modified copy",
            candidate_paths=[sibling],
            cwd=ws,
            baseline_stats=baseline,
        )
        == []
    )

    # 2d. Original WAS modified in place alongside backup sibling -> 0!
    photo.write_bytes(_make_png(24, 24))
    assert (
        vp.check_unmodified_named_target_with_new_sibling(
            request_text="Update Desktop/photo.jpg",
            candidate_paths=[photo, sibling],
            cwd=ws,
            baseline_stats=baseline,
        )
        == []
    )

    # 3. Unaddressed UNMODIFIED_NAMED_TARGET_WITH_NEW_SIBLING blocks PASS & promotes defect.
    v_pf = cv.validate_unified_submission(
        cv._UnifiedVerdictPayload(
            verdict="PASS", summary="Looks good.", passing_checks=["R1"], defects=[]
        ),
        inspection_calls=1,
        images_inspected=0,
        captured_outputs=("R1 PASS: checked photo_fixed.jpg",),
        script_fail_lines=(),
        preflight_hard_failures=tuple(failures),
        allow_retry=True,
    )
    assert v_pf.outcome == "needs_preflight_check"

    v_prom = cv.validate_unified_submission(
        cv._UnifiedVerdictPayload(
            verdict="FAIL",
            summary="Wrong filename.",
            passing_checks=[],
            defects=[
                cv._UnifiedDefectPayload(
                    check_name="wrong_filename",
                    kind="contract",
                    severity="ambiguous_boundary",
                    expected="Update Desktop/photo.jpg in place",
                    actual="Desktop/photo.jpg unchanged; Desktop/photo_fixed.jpg created",
                    observed_evidence=failures[0],
                    target_path="Desktop/photo.jpg",
                )
            ],
        ),
        inspection_calls=1,
        images_inspected=0,
        captured_outputs=("Checked Desktop/photo.jpg",),
        script_fail_lines=(),
        preflight_hard_failures=tuple(failures),
    )
    assert v_prom.verdict == "FAIL"
    assert v_prom.contract_defects[0].severity == "hard_violation"


# ---------------------------------------------------------------------------
# Group 7 (P3.2): Handoff & Verifier Rules, Zero Leaks, Exact i18n Counts
# ---------------------------------------------------------------------------


def test_gen28_p3_handoff_prompts_clean_no_benchmark_leaks_and_i18n_counts() -> None:
    # 1. Repair handoff includes best-effort completion requirement #4.
    h1 = cv.H1Verdict(
        ran=True,
        verdict="FAIL",
        outcome="fail",
        defects=(
            cv.ContractDefect(
                check_name="order_submitted",
                spec_quote="Submit order",
                expected="submitted",
                actual="unsubmitted",
                observed_evidence="FAIL: unsubmitted",
            ),
        ),
    )
    handoff = cv.build_contract_repair_handoff(h1, None)
    assert "4. Best-effort completion:" in handoff
    assert "best-effort vendor disclaimers" in handoff

    # 2. COLD_VERIFIER_SYSTEM_INSTRUCTIONS carries Gen 28/29 rules cleanly.
    instr = cv.COLD_VERIFIER_SYSTEM_INSTRUCTIONS
    assert "Prefer pure-Python inspection" in instr
    assert "Primary-Path Evidence Rule:" in instr
    assert "Backend & timezone truth:" in instr
    assert "Visual, keyframe & geometry parity:" in instr

    # 3. Exact # i18n: ignore pragma counts in session.py (28) and loop.py (9).
    sess_src = (REPO_ROOT / "local_operator" / "session" / "session.py").read_text(encoding="utf-8")
    loop_src = (REPO_ROOT / "local_operator" / "harness" / "loop.py").read_text(encoding="utf-8")
    assert sess_src.count("# i18n: ignore") == 28
    assert loop_src.count("# i18n: ignore") == 9

    # 4. Zero benchmark/app-name leaks across all Gen 28 touched runtime modules.
    strict_bench_re = re.compile(
        r"\b(?:osworld|trippza|eventix|nippets|overleaf|"
        r"eventhub|streamview|teamchat|dolby\s+live)\b",
        re.IGNORECASE,
    )
    for rel in (
        "local_operator/harness/contract_verifier.py",
        "local_operator/harness/verifier_browser.py",
        "local_operator/harness/verifier_preview.py",
        "local_operator/harness/artifact_integrity.py",
        "local_operator/harness/artifact_ledger.py",
        "local_operator/mcp/tool_bridge.py",
        "local_operator/tools/eval_worker.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert strict_bench_re.search(src) is None, f"Benchmark leak in {rel}"


# ---------------------------------------------------------------------------
# Group 8 (P4.1 + P4.2): MCP Schema Normalization & OpenRouter Pricing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen28_p4_mcp_schema_normalization_and_openrouter_pricing(tmp_path: Path) -> None:
    action_schema: dict[str, Any] = {
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": ["click", "move", "key", "hotkey", "scroll", "skip_track"],
                    },
                    "key": {"type": "string"},
                    "keys": {"type": "array", "items": {"type": "string"}},
                    "x": {"type": "integer", "minimum": 0, "maximum": 1920},
                    "delta_y": {"type": "integer", "minimum": -500, "maximum": 500},
                },
            },
        },
        "scroll_delta": {"type": "integer", "minimum": -100, "maximum": 100},
        "coord_x": {"type": "integer", "minimum": 0, "maximum": 1920},
    }

    # 1. All-index placeholder stripping (leading, middle, trailing), mouse_move -> move,
    #    compound key chords (incl. ctrl++), symmetric clamping, non-clamped screen coords.
    raw_args: dict[str, Any] = {
        "actions": [
            {"type": "wait_placeholder"},
            {"type": "mouse_move", "x": 2500},
            {"type": "noop"},
            {"type": "key", "key": "ctrl+l"},
            {"type": "key", "key": "ctrl++"},
            {"type": "key", "key": "+"},
            {"type": "key", "key": "a+b"},
            {"type": "scroll", "delta_y": -900},
            {"type": "skip_track"},
            {"type": "dummy_step"},
        ],
        "scroll_delta": 250,
        "coord_x": 3000,
    }
    raw_snapshot = json.dumps(raw_args)
    res = tb.clean_outbound_args(raw_args, action_schema)
    # Caller dict/list NEVER mutated in place.
    assert json.dumps(raw_args) == raw_snapshot

    cleaned_actions = res.cleaned["actions"]
    assert cleaned_actions == [
        {"type": "move", "x": 2500},  # mouse_move -> move; x=2500 NOT clamped (min==0)!
        {"type": "hotkey", "keys": ["ctrl", "l"]},
        {"type": "hotkey", "keys": ["ctrl", "+"]},
        {"type": "key", "key": "+"},  # bare '+' untouched
        {"type": "key", "key": "a+b"},  # non-modifier prefix untouched
        {"type": "scroll", "delta_y": -500},  # symmetric [-500, 500] clamped!
        {"type": "skip_track"},  # declared enum value preserved!
    ]
    assert res.cleaned["scroll_delta"] == 100
    assert res.cleaned["coord_x"] == 3000  # minimum >= 0 NEVER clamped!
    assert any("dropped 3 placeholder item(s)" in n for n in res.normalizations)
    note = tb.outbound_args_note(res.rejected, action_schema, normalizations=res.normalizations)
    assert note is not None and "normalized schema alias/placeholder before sending" in note

    # All-placeholder array stays untouched when "screenshot" is NOT in schema enum;
    # coerces cleanly to [{"type": "screenshot"}] when "screenshot" IS declared (Gen 29 P2.4).
    all_ph = {"actions": [{"type": "noop"}, {"type": "dummy"}]}
    res_ph = tb.clean_outbound_args(all_ph, action_schema)
    assert res_ph.cleaned["actions"] == [{"type": "noop"}, {"type": "dummy"}]

    shot_schema = json.loads(json.dumps(action_schema))
    shot_schema["actions"]["items"]["properties"]["type"]["enum"].append("screenshot")
    res_ph_shot = tb.clean_outbound_args(all_ph, shot_schema)
    assert res_ph_shot.cleaned["actions"] == [{"type": "screenshot"}]
    assert any("coerced 2 placeholder-only item(s)" in n for n in res_ph_shot.normalizations)

    # Schema without "move" or without "hotkey"/"keys" leaves args untouched.
    limited_schema: dict[str, Any] = {
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["click", "key"]},
                    "key": {"type": "string"},
                },
            },
        }
    }
    res_lim = tb.clean_outbound_args(
        {"actions": [{"type": "mouse_move"}, {"type": "key", "key": "ctrl+l"}]},
        limited_schema,
    )
    assert res_lim.cleaned["actions"] == [{"type": "mouse_move"}, {"type": "key", "key": "ctrl+l"}]
    assert res_lim.normalizations == ()

    # 2. P4.2: OpenRouter Sonnet 5.5 verifier cost lookup uses $0.10/M when usd_cost is None,
    #    while direct anthropic/claude-sonnet-5-5 keeps $0.20/M.
    cache_only_usage = Usage(
        input_tokens=0,
        output_tokens=0,
        cache_read_tokens=1_000_000,
        cache_write_tokens=0,
        usd_cost=None,
    )
    or_sess = Session(
        model=ModelSpec(
            provider="openrouter",
            model_id="anthropic/claude-sonnet-5.5",
            context_window=200_000,
        ),
        stream_fn=_ForkableStream(lambda _r: _text_turn("ok")),
        tools=[],
        transcript=Transcript(tmp_path / "s_or_cost"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    direct_sess = Session(
        model=ModelSpec(
            provider="anthropic",
            model_id="claude-sonnet-5-5",
            context_window=200_000,
        ),
        stream_fn=_ForkableStream(lambda _r: _text_turn("ok")),
        tools=[],
        transcript=Transcript(tmp_path / "s_direct_cost"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        or_cost = or_sess._sum_verifier_request_costs(
            [(cache_only_usage, "anthropic/claude-sonnet-5.5")]
        )
        or_cost_hyphen = or_sess._sum_verifier_request_costs(
            [(cache_only_usage, "anthropic/claude-sonnet-5-5")]
        )
        direct_cost = direct_sess._sum_verifier_request_costs(
            [(cache_only_usage, "anthropic/claude-sonnet-5-5")]
        )
        assert or_cost == pytest.approx(0.10, rel=1e-6)
        assert or_cost_hyphen == pytest.approx(0.10, rel=1e-6)
        assert direct_cost == pytest.approx(0.20, rel=1e-6)
    finally:
        await or_sess.dispose()
        await direct_sess.dispose()


# ---------------------------------------------------------------------------
# Group 9: Wave 1 Remediation Regressions (MAJOR 1-5 & MINOR 1-3)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen28_remediation_major1_indirect_bash_and_gui_repair_tracking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR 1: brand-new indirect bash files & non-file GUI repairs trigger Round-2."""
    r2_calls: list[dict[str, Any]] = []

    async def _fake_r2(**kwargs: Any) -> cv.ContractVerificationOutcome:
        r2_calls.append(kwargs)
        cdir, h1, h2 = cv.create_contract_dir()
        return cv.ContractVerificationOutcome(
            merged_verdict="PASS",
            h1=cv.H1Verdict(ran=True, verdict="PASS", outcome="pass", requests=1, cost_usd=0.01),
            h2=None,
            h1_had_fail_defects=False,
            h2_had_fail_defects=False,
            contract_dir=cdir,
            h1_dir=h1,
            h2_dir=h2,
            script_path=None,
        )

    monkeypatch.setattr(cv, "run_cold_delta_recheck", _fake_r2)

    # Case A: Repair runs indirect bash (`python3 build_output.py`) that creates a
    # brand-new file (`output.csv`) while leaving tracked `report.json` untouched.
    ws_a = tmp_path / "ws_indirect"
    ws_a.mkdir()
    report_a = ws_a / "report.json"
    report_a.write_text('{"ok": true}\n', encoding="utf-8")

    sess_a = Session(
        model=_TEST_MODEL,
        stream_fn=_ForkableStream(lambda _r: _text_turn("Created output.csv via bash.")),
        tools=[],
        transcript=Transcript(tmp_path / "s_indirect"),
        cwd=str(ws_a),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        ledger_a = al.ExecutionArtifactLedger()
        ledger_a.record_tool_execution("write", {"path": "report.json"}, "ok", False)
        start_step = ledger_a.step_seq
        defect_a = cv.ContractDefect(
            check_name="report_ready",
            spec_quote="generate build output",
            expected="output.csv generated",
            actual="missing",
            observed_evidence="FAIL: missing",
            target_path="report.json",
        )
        sess_a._turn_artifact_ledger = ledger_a
        sess_a._turn_in_contract_verify_repair = True
        sess_a._turn_contract_verify_h1_had_fail = True
        sess_a._turn_contract_verify_h1_defects = (defect_a,)
        sess_a._turn_contract_verify_request_text = "Build output."
        sess_a._turn_contract_verify_repair_start_file_mutations = ledger_a.file_mutation_count
        sess_a._turn_contract_verify_repair_start_gui_mutations = ledger_a.gui_mutation_count
        sess_a._turn_contract_verify_repair_start_step_seq = start_step
        sess_a._turn_contract_verify_repair_start_tool_calls = 1
        sess_a._turn_contract_verify_repair_start_explicit_writes = dict(
            ledger_a.explicit_write_file_seqs
        )
        sess_a._turn_contract_verify_repair_start_target_stats = (
            sess_a._snapshot_contract_repair_target_stats((defect_a,), (), ledger_a)
        )
        repair_ns = time.time_ns()
        sess_a._turn_active_repair_gate_start_ns = repair_ns
        sess_a._completion_turn_ended_cleanly = lambda: True  # type: ignore[method-assign]

        # Simulate indirect bash tool execution creating a brand-new output file
        # (not in explicit_write_file_seqs, report.json stat untouched).
        new_out = ws_a / "output.csv"
        new_out.write_text("col\n1\n", encoding="utf-8")
        ledger_a.record_tool_execution("bash", {"command": "python3 build_output.py"}, "ok", False)
        assert ledger_a.file_mutation_count == 2
        sess_a._turn_executed_tool_calls = 2

        class _FakeDelta:
            discovered_files = (str(new_out),)

        async def _fake_delta(*_args: Any, **_kwargs: Any) -> Any:
            return _FakeDelta()

        monkeypatch.setattr(sess_a, "_snapshot_turn_workspace_delta_cached", _fake_delta)

        msgs_a = await sess_a._handle_active_contract_verify_yield()
        assert msgs_a == []
        assert sess_a._contract_repair_edited is True
        assert len(r2_calls) == 1
    finally:
        await sess_a.dispose()

    # Case B: Non-file GUI defect (target_path="") while ledger.mutated_files holds
    # an unrelated local file (`notes.txt`); repairing via GUI click MUST NOT be suppressed!
    r2_calls.clear()
    ws_b = tmp_path / "ws_gui_repair"
    ws_b.mkdir()
    notes_b = ws_b / "notes.txt"
    notes_b.write_text("unrelated note\n", encoding="utf-8")

    sess_b = Session(
        model=_TEST_MODEL,
        stream_fn=_ForkableStream(lambda _r: _text_turn("Clicked save in desktop app.")),
        tools=[],
        transcript=Transcript(tmp_path / "s_gui_repair"),
        cwd=str(ws_b),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        ledger_b = al.ExecutionArtifactLedger()
        ledger_b.record_tool_execution("write", {"path": "notes.txt"}, "ok", False)
        start_step_b = ledger_b.step_seq
        gui_defect = cv.ContractDefect(
            check_name="app_preference_saved",
            spec_quote="Enable dark mode in desktop app",
            expected="dark mode enabled",
            actual="light mode active",
            observed_evidence="FAIL: light mode active",
            target_path="",
        )
        sess_b._turn_artifact_ledger = ledger_b
        sess_b._turn_in_contract_verify_repair = True
        sess_b._turn_contract_verify_h1_had_fail = True
        sess_b._turn_contract_verify_h1_defects = (gui_defect,)
        sess_b._turn_contract_verify_request_text = "Enable dark mode in the app."
        sess_b._turn_contract_verify_repair_start_file_mutations = ledger_b.file_mutation_count
        sess_b._turn_contract_verify_repair_start_gui_mutations = ledger_b.gui_mutation_count
        sess_b._turn_contract_verify_repair_start_step_seq = start_step_b
        sess_b._turn_contract_verify_repair_start_tool_calls = 1
        sess_b._turn_contract_verify_repair_start_explicit_writes = dict(
            ledger_b.explicit_write_file_seqs
        )
        sess_b._turn_contract_verify_repair_start_target_stats = (
            sess_b._snapshot_contract_repair_target_stats((gui_defect,), (), ledger_b)
        )
        # start_target_stats is non-empty solely due to unrelated ledger.mutated_files!
        assert len(sess_b._turn_contract_verify_repair_start_target_stats) == 1
        sess_b._turn_active_repair_gate_start_ns = time.time_ns()
        sess_b._completion_turn_ended_cleanly = lambda: True  # type: ignore[method-assign]

        # Repair clicks inside desktop GUI without touching notes.txt.
        ledger_b._gui_mutation_count += 1
        ledger_b._step_seq += 1
        sess_b._turn_executed_tool_calls = 2

        msgs_b = await sess_b._handle_active_contract_verify_yield()
        assert msgs_b == []
        assert sess_b._contract_repair_edited is True
        assert len(r2_calls) == 1
    finally:
        await sess_b.dispose()


@pytest.mark.asyncio
async def test_gen28_contract_repair_credit_tolerates_coarse_inode_mtime_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """New file written right after repair start counts even on the prior coarse tick.

    Linux stamps inode ``st_mtime_ns`` from the coarse jiffies clock (up to one tick
    behind ``time.time_ns()`` at HZ=100..1000). Setting the output file's mtime 4 ms
    before ``repair_ns`` reproduces that tick phase deterministically on any OS.
    """
    r2_calls: list[dict[str, Any]] = []

    async def _fake_r2(**kwargs: Any) -> cv.ContractVerificationOutcome:
        r2_calls.append(kwargs)
        cdir, h1, h2 = cv.create_contract_dir()
        return cv.ContractVerificationOutcome(
            merged_verdict="PASS",
            h1=cv.H1Verdict(ran=True, verdict="PASS", outcome="pass", requests=1, cost_usd=0.01),
            h2=None,
            h1_had_fail_defects=False,
            h2_had_fail_defects=False,
            contract_dir=cdir,
            h1_dir=h1,
            h2_dir=h2,
            script_path=None,
        )

    monkeypatch.setattr(cv, "run_cold_delta_recheck", _fake_r2)

    ws = tmp_path / "ws_tick_lag"
    ws.mkdir()
    (ws / "report.json").write_text('{"ok": true}\n', encoding="utf-8")
    sess = Session(
        model=_TEST_MODEL,
        stream_fn=_ForkableStream(lambda _r: _text_turn("Created output.csv via bash.")),
        tools=[],
        transcript=Transcript(tmp_path / "s_tick_lag"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        ledger = al.ExecutionArtifactLedger()
        ledger.record_tool_execution("write", {"path": "report.json"}, "ok", False)
        start_step = ledger.step_seq
        defect = cv.ContractDefect(
            check_name="report_ready",
            spec_quote="generate build output",
            expected="output.csv generated",
            actual="missing",
            observed_evidence="FAIL: missing",
            target_path="report.json",
        )
        sess._turn_artifact_ledger = ledger
        sess._turn_in_contract_verify_repair = True
        sess._turn_contract_verify_h1_had_fail = True
        sess._turn_contract_verify_h1_defects = (defect,)
        sess._turn_contract_verify_request_text = "Build output."
        sess._turn_contract_verify_repair_start_file_mutations = ledger.file_mutation_count
        sess._turn_contract_verify_repair_start_gui_mutations = ledger.gui_mutation_count
        sess._turn_contract_verify_repair_start_step_seq = start_step
        sess._turn_contract_verify_repair_start_tool_calls = 1
        sess._turn_contract_verify_repair_start_explicit_writes = dict(
            ledger.explicit_write_file_seqs
        )
        sess._turn_contract_verify_repair_start_target_stats = (
            sess._snapshot_contract_repair_target_stats((defect,), (), ledger)
        )
        repair_ns = time.time_ns()
        sess._turn_active_repair_gate_start_ns = repair_ns
        sess._completion_turn_ended_cleanly = lambda: True  # type: ignore[method-assign]

        new_out = ws / "output.csv"
        new_out.write_text("col\n1\n", encoding="utf-8")
        coarse_mtime_ns = repair_ns - 4_000_000
        os.utime(new_out, ns=(repair_ns, coarse_mtime_ns))
        assert new_out.stat().st_mtime_ns < repair_ns
        ledger.record_tool_execution("bash", {"command": "python3 build_output.py"}, "ok", False)
        sess._turn_executed_tool_calls = 2

        class _FakeDelta:
            discovered_files = (str(new_out),)

        async def _fake_delta(*_args: Any, **_kwargs: Any) -> Any:
            return _FakeDelta()

        monkeypatch.setattr(sess, "_snapshot_turn_workspace_delta_cached", _fake_delta)

        msgs = await sess._handle_active_contract_verify_yield()
        assert msgs == []
        assert sess._contract_repair_edited is True
        assert len(r2_calls) == 1
    finally:
        await sess.dispose()


def test_gen28_remediation_major2_credential_guard_strict_directionality() -> None:
    """MAJOR 2: Credential-Safety Guard enforces strict directionality (keeps security bugs)."""
    # 1. Real unsafe demand (actual uses env var, expected demands restoring literal) -> DROPPED!
    assert (
        cv._is_unsafe_credential_hardcode_demand(
            check_name="wandb_key_check",
            expected="restore hardcoded WANDB_API_KEY literal from original run.py",
            actual="uses os.environ.get('WANDB_API_KEY')",
            observed_evidence="R1 FAIL: run.py reads os.environ.get('WANDB_API_KEY')",
        )
        is True
    )
    assert (
        cv._is_unsafe_credential_hardcode_demand(
            check_name="ruby_token",
            expected="Embed the literal API_KEY instead of using ENV['API_KEY']",
            actual="app.rb uses ENV['API_KEY']",
            observed_evidence="R1 FAIL: app.rb uses ENV['API_KEY']",
        )
        is True
    )

    # 2. Real hardcoded-secret defect (agent left secret literal in code) -> PRESERVED!
    assert (
        cv._is_unsafe_credential_hardcode_demand(
            check_name="remove_hardcoded_api_key",
            expected="Remove hardcoded API_KEY and load it from os.environ['API_KEY']",
            actual="config.py still defines API_KEY = 'sk-live-1234567890abcdef' (hardcoded)",
            observed_evidence=(
                "R1 FAIL: EXPECTED=load from os.environ['API_KEY'] | "
                "ACTUAL=config.py still defines API_KEY = 'sk-live-1234567890abcdef' (hardcoded)"
            ),
        )
        is False
    )

    # 3. Real wrong-env-var defect with negated hardcoded phrasing -> PRESERVED!
    assert (
        cv._is_unsafe_credential_hardcode_demand(
            check_name="api_key_env_name",
            expected="Ensure API_KEY is not hardcoded and reads os.environ['APP_API_KEY']",
            actual="config.py calls os.getenv('OLD_KEY')",
            observed_evidence="R1 FAIL: config.py calls os.getenv('OLD_KEY')",
        )
        is False
    )
    assert (
        cv._is_unsafe_credential_hardcode_demand(
            check_name="api_key_env_name_short",
            expected="Ensure API_KEY is not hardcoded and uses MY_API_KEY",
            actual="uses WRONG_KEY",
            observed_evidence="R1 FAIL: uses WRONG_KEY",
        )
        is False
    )
    assert (
        cv._is_unsafe_credential_hardcode_demand(
            check_name="wrong_env_replace",
            expected="Replace os.getenv('OLD_KEY') with os.getenv('NEW_KEY') for API_KEY",
            actual="config.py uses os.getenv('OLD_KEY')",
            observed_evidence="R1 FAIL: uses OLD_KEY",
        )
        is False
    )

    # End-to-end validate_unified_submission preserves real hardcoded-secret security defect!
    p_sec = cv._UnifiedVerdictPayload(
        verdict="FAIL",
        summary="Hardcoded API_KEY still present in config.py.",
        passing_checks=[],
        defects=[
            cv._UnifiedDefectPayload(
                check_name="hardcoded_api_key",
                kind="contract",
                severity="hard_violation",
                expected="Remove hardcoded API_KEY and load from os.environ",
                actual="API_KEY = 'sk-live-1234567890abcdef' (hardcoded)",
                observed_evidence="R1 FAIL: hardcoded API_KEY = 'sk-live-1234567890abcdef'",
                target_path="config.py",
            )
        ],
    )
    v_sec = cv.validate_unified_submission(
        p_sec,
        inspection_calls=1,
        images_inspected=0,
        captured_outputs=("R1 FAIL: hardcoded API_KEY = 'sk-live-1234567890abcdef'",),
        script_fail_lines=("R1 FAIL: hardcoded API_KEY = 'sk-live-1234567890abcdef'",),
    )
    assert v_sec.verdict == "FAIL"
    assert len(v_sec.contract_defects) == 1
    assert v_sec.contract_defects[0].severity == "hard_violation"


def test_gen28_remediation_major3_local_authored_web_app_stays_hard_violation() -> None:
    """MAJOR 3: Broken/blank user-built local web apps on loopback/file:// are NEVER downgraded."""
    for local_url in (
        "http://127.0.0.1:5000/",
        "http://localhost:3000/orders",
        "http://[::1]:8080/",
        "file:///workspace/index.html",
    ):
        assert (
            cv._is_non_deliverable_visual_noise_defect(
                target=local_url,
                target_path=local_url,
                check_name="page_blank_unstyled",
                issue="Page renders blank white canvas and unstyled broken CSS.",
                expected="Rendered styled order page",
                request_text="Build a Flask order app with styles.css.",
                mutated_paths=("server.py", "styles.css", "orders.db"),
                captured_outputs=("R1 PASS: order persisted to db status=200",),
            )
            is None
        ), f"Falsely downgraded user-built local web app {local_url}"

    # End-to-end validate_unified_submission keeps local web app blank/unstyled as hard_violation!
    p_local_web = cv._UnifiedVerdictPayload(
        verdict="FAIL",
        summary="Local Flask app renders blank/unstyled.",
        passing_checks=["R1"],
        defects=[
            cv._UnifiedDefectPayload(
                check_name="blank_local_page",
                kind="visual",
                severity="hard_violation",
                expected="Styled orders dashboard",
                actual="Page renders blank white screen with unstyled layout",
                observed_evidence="R2 FAIL: http://127.0.0.1:5000/ blank white canvas",
                target_path="http://127.0.0.1:5000/",
            )
        ],
    )
    v_local_web = cv.validate_unified_submission(
        p_local_web,
        inspection_calls=1,
        images_inspected=1,
        captured_outputs=(
            "R1 PASS: order persisted to db status=200",
            "R2 FAIL: http://127.0.0.1:5000/ blank white canvas",
        ),
        script_fail_lines=("R2 FAIL: http://127.0.0.1:5000/ blank white canvas",),
        request_text="Build a local order dashboard.",
        mutated_paths=("server.py", "styles.css"),
    )
    assert v_local_web.verdict == "FAIL"
    assert len(v_local_web.visual_defects) == 1
    assert v_local_web.visual_defects[0].severity == "hard_violation"

    # Non-authored remote third-party site with helper script STILL downgrades cleanly!
    assert (
        cv._is_non_deliverable_visual_noise_defect(
            target="browser_tab_0 (https://bookings.example/confirm)",
            check_name="blank_tab_preview",
            issue="Browser tab screenshot is blank white canvas after redirect.",
            expected="Rendered confirmation page",
            request_text="Submit booking on bookings.example.",
            mutated_paths=("submit_helper.py",),
            captured_outputs=("R1 PASS: booking persisted in API status=200 id=88",),
        )
        == "third_party_transient_paint_noise"
    )
    # Pre-seeded third-party localhost app (zero web/server source mutated) STILL downgrades!
    assert (
        cv._is_non_deliverable_visual_noise_defect(
            target="http://localhost:8080/confirm",
            check_name="blank_tab_preview",
            issue="Browser tab screenshot is blank white canvas after redirect.",
            expected="Rendered confirmation page",
            request_text="Complete the checkout on the storefront.",
            mutated_paths=(),
            captured_outputs=("R1 PASS: order persisted status=200",),
        )
        == "third_party_transient_paint_noise"
    )


def test_gen28_remediation_major4_unmodified_named_target_fps_and_fns(tmp_path: Path) -> None:
    """MAJOR 4: All Wave 1 FP and FN cases in find_unmodified_named_targets_with_new_siblings."""
    ws = tmp_path / "ws_m4"
    ws.mkdir()

    def _run(orig_name: str, sib_name: str, prompt: str) -> list[str]:
        sub = ws / f"case_{orig_name}_{sib_name}".replace(".", "_")
        sub.mkdir(parents=True, exist_ok=True)
        orig = sub / orig_name
        orig.write_bytes(b"original-content")
        st = orig.stat()
        sib = sub / sib_name
        sib.write_bytes(b"new-sibling-content")
        return vp.check_unmodified_named_target_with_new_sibling(
            request_text=prompt,
            candidate_paths=[sib],
            cwd=sub,
            baseline_stats={orig_name: (st.st_mtime_ns, st.st_size)},
        )

    # Wave 1 reproduced False Positives -> ALL MUST return []!
    assert _run("parser.py", "test_parser.py", "Read parser.py and create a unit test for it") == []
    assert (
        _run(
            "data.csv", "active_rows.csv", "Read data.csv and create a cleaned CSV with active rows"
        )
        == []
    )
    assert (
        _run(
            "template.pptx",
            "q4_presentation.pptx",
            "Using template.pptx as a reference, create a Q4 presentation",
        )
        == []
    )
    assert (
        _run(
            "template.pptx",
            "q4_deck.pptx",
            "Using template.pptx as a reference, create a Q4 presentation and add a summary slide",
        )
        == []
    )
    assert (
        _run(
            "report.docx",
            "report_bak.docx",
            "Edit report.docx and save a copy in the same folder",
        )
        == []
    )

    # Wave 1 reproduced False Negatives -> ALL MUST catch 1 mismatch!
    fn_v1 = _run("deck_v1.pptx", "deck_v2.pptx", "Update deck_v1.pptx with Q2 numbers")
    assert len(fn_v1) == 1 and "deck_v1.pptx" in fn_v1[0] and "deck_v2.pptx" in fn_v1[0]

    fn_photo = _run(
        "deck.pptx", "deck_final.pptx", "Update deck.pptx with the new photo on slide 2"
    )
    assert len(fn_photo) == 1 and "deck.pptx" in fn_photo[0] and "deck_final.pptx" in fn_photo[0]

    fn_prose = _run(
        "report.pptx", "summary.pptx", "Update report.pptx to add the executive summary"
    )
    assert len(fn_prose) == 1 and "report.pptx" in fn_prose[0] and "summary.pptx" in fn_prose[0]


def test_gen28_remediation_major5_non_subtractable_corruption_and_security_codes(
    tmp_path: Path,
) -> None:
    """MAJOR 5: SQLITE_CORRUPT, XML_FORBIDDEN_ENTITY, PDF_INVALID_MAGIC, etc. never subtracted."""
    # 1. Corrupt SQLite DB (valid SQLite magic header + corrupt body) + identical
    #    corrupt backup -> SQLITE_CORRUPT preserved!
    db_cur = tmp_path / "app.sqlite"
    db_bak = tmp_path / "app_bak.sqlite"
    corrupt_sqlite_bytes = b"SQLite format 3\x00" + b"\xff" * 4096
    db_cur.write_bytes(corrupt_sqlite_bytes)
    db_bak.write_bytes(corrupt_sqlite_bytes)
    db_findings = ai.check_artifact_integrity(db_cur, backup_path=db_bak)
    assert any(f.code == "SQLITE_CORRUPT" for f in db_findings)

    # 2. XML with forbidden ENTITY/DOCTYPE (XXE) + identical backup -> XML_FORBIDDEN_ENTITY kept!
    xxe_payload = (
        '<?xml version="1.0"?>'
        '<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        "<root>&xxe;</root>"
    )
    xml_cur = tmp_path / "feed.xml"
    xml_bak = tmp_path / "feed_bak.xml"
    xml_cur.write_text(xxe_payload, encoding="utf-8")
    xml_bak.write_text(xxe_payload, encoding="utf-8")
    xml_findings = ai.check_artifact_integrity(xml_cur, backup_path=xml_bak)
    assert any(f.code == "XML_FORBIDDEN_ENTITY" for f in xml_findings)

    # 3. Invalid-magic PDF + identical backup -> PDF_INVALID_MAGIC preserved!
    pdf_cur = tmp_path / "bad.pdf"
    pdf_bak = tmp_path / "bad_bak.pdf"
    pdf_cur.write_bytes(b"NOT_A_PDF_HEADER")
    pdf_bak.write_bytes(b"NOT_A_PDF_HEADER")
    pdf_findings = ai.check_artifact_integrity(pdf_cur, backup_path=pdf_bak)
    assert any(f.code == "PDF_INVALID_MAGIC" for f in pdf_findings)

    # 4. Empty PDF + identical empty backup -> PDF_EMPTY preserved!
    empty_cur = tmp_path / "empty.pdf"
    empty_bak = tmp_path / "empty_bak.pdf"
    empty_cur.write_bytes(b"")
    empty_bak.write_bytes(b"")
    empty_findings = ai.check_artifact_integrity(empty_cur, backup_path=empty_bak)
    assert any(f.code == "PDF_EMPTY" for f in empty_findings)

    # 5. Corrupt MLT XML + identical backup -> MLT_CORRUPT_XML preserved!
    mlt_cur = tmp_path / "edit.mlt"
    mlt_bak = tmp_path / "edit_bak.mlt"
    mlt_cur.write_text("<mlt><unclosed", encoding="utf-8")
    mlt_bak.write_text("<mlt><unclosed", encoding="utf-8")
    mlt_findings = ai.check_artifact_integrity(mlt_cur, backup_path=mlt_bak)
    assert any(f.code == "MLT_CORRUPT_XML" for f in mlt_findings)


def test_gen28_remediation_minor1_and_minor3_cwd_relative_staging_and_ssot(
    tmp_path: Path,
) -> None:
    """MINOR 1 & 3: Staging checks stay cwd-relative, keep split work/out.xlsx, and use SSOT."""
    # Single source of truth for INTERMEDIATE_STAGING_DIR_NAMES.
    assert not hasattr(session_mod, "_INTERMEDIATE_STAGING_DIR_NAMES")

    # 1. Out-of-cwd real deliverable under ~/work/client/ MUST NOT be dropped when cwd=Desktop!
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    summary = desktop / "summary.xlsx"
    summary.write_bytes(b"s")
    ext_work_dir = tmp_path / "work" / "client"
    ext_work_dir.mkdir(parents=True)
    ext_deliv = ext_work_dir / "deliverable.xlsx"
    ext_deliv.write_bytes(b"d")

    kept_out = session_mod._filter_intermediate_staging_candidates(
        [("summary.xlsx", summary), (str(ext_deliv), ext_deliv)],
        cwd=desktop,
        request_text="Update deliverable.xlsx",
    )
    assert [p for _, p in kept_out] == [summary, ext_deliv]

    # 2. _is_under_staging_subdir never inspects ancestors outside cwd or when cwd is None!
    assert vp._is_under_staging_subdir(ext_deliv, cwd=desktop) is False
    assert vp._is_under_staging_subdir(ext_deliv, cwd=None) is False
    wt_root = tmp_path / ".worktrees" / "gen28"
    wt_root.mkdir(parents=True)
    wt_file = wt_root / "deck.pptx"
    wt_file.write_bytes(b"p")
    assert vp._is_under_staging_subdir(wt_file, cwd=wt_root) is False
    wt_stage = wt_root / "work" / "deck.pptx"
    wt_stage.parent.mkdir()
    wt_stage.write_bytes(b"p")
    assert vp._is_under_staging_subdir(wt_stage, cwd=wt_root) is True

    # 3. Prompt naming "out.xlsx inside the work folder" alongside unrelated summary.xlsx -> KEPT!
    ws = tmp_path / "ws_split"
    (ws / "work").mkdir(parents=True)
    unrel = ws / "summary.xlsx"
    unrel.write_bytes(b"u")
    staged_named = ws / "work" / "out.xlsx"
    staged_named.write_bytes(b"o")
    kept_split = session_mod._filter_intermediate_staging_candidates(
        [("summary.xlsx", unrel), ("work/out.xlsx", staged_named)],
        cwd=ws,
        request_text="create out.xlsx inside the work folder",
    )
    assert [raw for raw, _ in kept_split] == ["summary.xlsx", "work/out.xlsx"]

    # 4. Same-name staging duplicate work/deck.pptx with non-directory "work milestones" -> DROPPED!
    deck_root = ws / "deck.pptx"
    deck_root.write_bytes(b"r")
    deck_work = ws / "work" / "deck.pptx"
    deck_work.write_bytes(b"w")
    kept_dup = session_mod._filter_intermediate_staging_candidates(
        [("deck.pptx", deck_root), ("work/deck.pptx", deck_work)],
        cwd=ws,
        request_text="Update deck.pptx with work milestones",
    )
    assert [raw for raw, _ in kept_dup] == ["deck.pptx"]


def test_gen28_wave2_polish_loopback_and_negated_contain() -> None:
    """Wave 2 polish: bare/parenthesized loopback URLs & 'must not contain hardcoded'."""
    from local_operator.harness import contract_verifier as cv

    # Bare port-80 and parenthesized loopback URLs stay authored (not downgraded)
    for target in ("http://localhost", "http://127.0.0.1", "browser_tab_0 (http://localhost)"):
        reason = cv._is_non_deliverable_visual_noise_defect(
            target=target,
            check_name="blank_canvas",
            issue="Page screenshot appears completely blank and unstyled",
            expected="Rendered styled dashboard",
            request_text="Build the local dashboard app",
            mutated_paths=("server.py", "styles.css"),
            captured_outputs=("R1 PASS: API GET /items returned 5 records persisted",),
        )
        assert reason is None, f"Should not downgrade local authored app {target!r}: {reason}"

    # "must not contain hardcoded API_KEY; use APP_API_KEY" with OLD_KEY in actual stays preserved
    assert (
        cv._is_unsafe_credential_hardcode_demand(
            check_name="env_key_name",
            expected="config.py must not contain hardcoded API_KEY; use APP_API_KEY",
            actual="config.py calls os.getenv('OLD_KEY')",
            observed_evidence="R1 FAIL: os.getenv('OLD_KEY')",
        )
        is False
    )
