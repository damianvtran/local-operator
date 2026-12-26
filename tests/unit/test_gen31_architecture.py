"""Gen 31 Principal Harness Architecture regression suite.

Covers all four Gen 31 pillars end-to-end:
- Pillar 1: Solo-``browser_inspect`` conditional bonus (``MAX_BROWSER_INSPECT_BONUS_TURNS=1``),
  unified 1-shot mid-cell crash recovery, ``is_error=True`` HARD-STOP refusal cue +
  non-premature ``overshoot`` (``used >= max_requests``), ``COLD_VERIFIER_MAX_REQUESTS=7``,
  and Turn-1 batching / allowlist guidance in ``COLD_VERIFIER_SYSTEM_INSTRUCTIONS``.
- Pillar 2: Summary-aware unverified-inference proof gate in ``_is_incomplete_inspection_defect``
  (plus multi-defect & hard-artifact negative controls), broadened Repair Rule #4 & new Rule #5
  irreversible transaction lock, and dynamic ``3x3`` preflight contact sheets for ``>18`` pages
  while keeping ``render_deliverable_preview`` at ``2x3``.
- Pillar 3: Pass (d) ``min_index = earliest_victim`` prefix guard + deep-age ``512``-char
  ``eval``/``bash`` output tier, Pass (e) ``flush=True``-only historical ``tool_calls`` argument
  compaction (clearing ``raw_arguments=None``), combined ``>=100k`` economic flush tier,
  all 5 wire serializers, append-only ``ENTRY_PRUNE`` + ``compact_file`` + Mobile Relay replay
  preserving assistant prose & ``lost_money_rows() == False``, and high-context repair cap.
- Pillar 4: Active-invocation ``P4_SCRIPTED_GUI_ADVISORY`` with 6-turn rolling window,
  periodic re-arm of ``P4_GUI_PRESERVING_BATCH`` (every 40 GUI turns, max 3), 1-shot OCR
  install/download re-arm, ``P4_RAPID_POLL_ADVISORY`` (45s sleep, pipe formatters, passive
  ``read`` streak preservation), once-per-run ``>=300s`` cumulative GUI ``wait`` tip, and
  strict ``autonomous_checkpoints=False`` (``#5622``) isolation.
"""

from __future__ import annotations

import base64
import io
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from local_operator.compaction import CompactionSettings, pruning
from local_operator.harness import contract_verifier as cv
from local_operator.harness import loop as loop_mod
from local_operator.harness import verifier_preview as vp
from local_operator.harness.loop import LoopConfig
from local_operator.harness.types import (
    AgentTool,
    CapturedFrame,
    ChatRequest,
    ImageContent,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolCall,
    ToolResult,
    Usage,
)
from local_operator.mobile import durable as mobile_durable
from local_operator.providers.bedrock.client import BedrockAnthropicClient
from local_operator.providers.bedrock.converse import project_conversation
from local_operator.providers.bedrock.models import capabilities_for
from local_operator.providers.clients import (
    AnthropicClient,
    _message_to_openai,
    _messages_to_openai_responses,
)
from local_operator.providers.replay import (
    credential_scope,
    native_payload,
    replay_items,
)
from local_operator.session.session import Session
from local_operator.session.transcript import (
    ENTRY_PRUNE,
    Transcript,
    TranscriptEntry,
    fold_transcript_file_lines,
)


def _make_png(width: int, height: int, color: tuple[int, int, int] = (40, 110, 190)) -> bytes:
    im = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _make_jpeg(width: int, height: int, color: tuple[int, int, int] = (60, 120, 180)) -> bytes:
    im = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def _make_pdf_bytes(num_pages: int, *, width: int = 800, height: int = 450) -> bytes:
    pages = [
        Image.new("RGB", (width, height), ((30 * i) % 240, (60 * i) % 240, 180))
        for i in range(1, num_pages + 1)
    ]
    buf = io.BytesIO()
    pages[0].save(buf, format="PDF", save_all=True, append_images=pages[1:])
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
        StreamEndEvent(stop_reason="tool_use", usage=Usage(input_tokens=100, output_tokens=30))
    )
    return events


def _text_turn(text: str) -> list[Any]:
    return [
        StreamTextDelta(delta=text),
        StreamEndEvent(stop_reason="stop", usage=Usage(input_tokens=100, output_tokens=20)),
    ]


class _ForkableCaptureStream:
    def __init__(self, handler: Callable[[ChatRequest], list[Any]]) -> None:
        self._handler = handler
        self.requests: list[ChatRequest] = []

    def __call__(self, request: ChatRequest, _signal: Any = None) -> AsyncIterator[Any]:
        self.requests.append(request)
        events = self._handler(request)

        async def _gen() -> AsyncIterator[Any]:
            for ev in events:
                yield ev

        return _gen()

    def fork(
        self,
        session_key: str,
        *,
        inherit_route_state: bool = False,
        primary_selector: str | None = None,
        cache_lineage_id: str | None = None,
    ) -> "_ForkableCaptureStream":
        del session_key, inherit_route_state, primary_selector, cache_lineage_id
        return _ForkableCaptureStream(self._handler)

    async def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Pillar 1: Solo browser bonus, 1-shot mid-cell recovery, HARD STOP & no premature overshoot
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen31_p1_solo_browser_bonus_mid_cell_recovery_and_hard_stop_no_overshoot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cv.COLD_VERIFIER_MAX_REQUESTS == 9
    assert cv.COLD_VERIFIER_MAX_INSPECTION_TURNS == 4
    assert cv.MAX_BROWSER_INSPECT_BONUS_TURNS == 1
    assert cv.COLD_DELTA_RECHECK_MAX_REQUESTS == 4

    instr = cv.COLD_VERIFIER_SYSTEM_INSTRUCTIONS
    assert "batch `browser_inspect(target='all')`" in instr
    assert "`ffmpeg` and `ffprobe`" in instr
    assert "`melt`" in instr
    assert "Primary-source candidate selection" in instr
    assert "spot-check" in instr
    assert "native project XML" in instr
    assert "Authoritative map & backend guard" in instr
    # Zero forbidden benchmark/app names.
    for forbidden in ("osworld", "trippza", "eventix", "shotcut", "overleaf", "gimp"):
        assert forbidden not in instr.lower()

    ws = tmp_path / "ws_p1"
    ws.mkdir()
    (ws / "out.txt").write_text("value=42\n", encoding="utf-8")
    (ws / "sample.png").write_bytes(_make_png(200, 120))

    def _fake_browser(**_kw: Any) -> AgentTool:
        async def _exec(cid: str, _a: dict[str, Any], *_r: Any) -> ToolResult:
            return ToolResult(
                tool_call_id=cid,
                tool_name="browser_inspect",
                content=[TextContent(text="Tab 0: loaded")],
            )

        return AgentTool(name="browser_inspect", label="BI", description="bi", execute=_exec)

    monkeypatch.setattr(cv, "build_browser_inspect_tool", _fake_browser)
    model = ModelSpec(provider="openai", model_id="gpt-6.2-sol", context_window=400_000)

    # 1a. Solo Turn-1 browser_inspect (without eval) grants +1 bonus -> Turn 4 refused.
    solo_state: dict[str, Any] = {"n": 0, "refused": None}

    def _solo_browser_handler(req: ChatRequest) -> list[Any]:
        solo_state["n"] += 1
        t = solo_state["n"]
        if any(
            isinstance(b, TextContent) and "HARD STOP" in (b.text or "")
            for m in req.messages
            if isinstance(m, Message) and m.role == "tool"
            for b in m.content
        ):
            if solo_state["refused"] is None:
                solo_state["refused"] = t - 1
            return _tool_turn(
                [
                    (
                        "submit_verdict",
                        {
                            "verdict": "PASS",
                            "summary": "Solo browser + eval verified.",
                            "passing_checks": ["R1"],
                            "defects": [],
                        },
                        f"sv-solo-{t}",
                    )
                ]
            )
        if t == 1:
            return _tool_turn([("browser_inspect", {"target": "all"}, "b-1")])
        return _tool_turn([("eval", {"code": f"print('R{t} PASS: ok')"}, f"e-{t}")])

    sess_solo = Session(
        model=model,
        stream_fn=_ForkableCaptureStream(_solo_browser_handler),
        tools=[],
        transcript=Transcript(tmp_path / "s_solo"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        out_solo = await cv.run_cold_adversarial_verification(
            parent_session=sess_solo,
            request_text="Check out.txt and browser tab.",
            mutated_entries=["out.txt (9 B)"],
            open_browser_tabs=[{"index": "0", "title": "App", "url": "http://127.0.0.1:8080/"}],
        )
        assert out_solo.merged_verdict == "PASS"
        assert solo_state["refused"] == 6
        cv.cleanup_contract_dir(out_solo.contract_dir)
    finally:
        await sess_solo.dispose()

    # 1b. Batched Turn-1 eval + browser_inspect grants 0 bonus -> Turn 3 refused ($0 Sonnet cost).
    batched_state: dict[str, Any] = {"n": 0, "refused": None}

    def _batched_handler(req: ChatRequest) -> list[Any]:
        batched_state["n"] += 1
        t = batched_state["n"]
        if any(
            isinstance(b, TextContent) and "HARD STOP" in (b.text or "")
            for m in req.messages
            if isinstance(m, Message) and m.role == "tool"
            for b in m.content
        ):
            if batched_state["refused"] is None:
                batched_state["refused"] = t - 1
            return _tool_turn(
                [
                    (
                        "submit_verdict",
                        {
                            "verdict": "PASS",
                            "summary": "Batched Turn 1 verified.",
                            "passing_checks": ["R1"],
                            "defects": [],
                        },
                        f"sv-bat-{t}",
                    )
                ]
            )
        if t == 1:
            return _tool_turn(
                [
                    ("browser_inspect", {"target": "all"}, "bb-1"),
                    ("eval", {"code": "print('R1 PASS: ok')"}, "be-1"),
                ]
            )
        return _tool_turn([("eval", {"code": f"print('R{t} PASS: ok')"}, f"be-{t}")])

    sess_bat = Session(
        model=model,
        stream_fn=_ForkableCaptureStream(_batched_handler),
        tools=[],
        transcript=Transcript(tmp_path / "s_bat"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        out_bat = await cv.run_cold_adversarial_verification(
            parent_session=sess_bat,
            request_text="Check out.txt and browser tab.",
            mutated_entries=["out.txt (9 B)"],
            open_browser_tabs=[{"index": "0", "title": "App", "url": "http://127.0.0.1:8080/"}],
        )
        assert out_bat.merged_verdict == "PASS"
        assert batched_state["refused"] == 5
        cv.cleanup_contract_dir(out_bat.contract_dir)
    finally:
        await sess_bat.dispose()

    # 1c. Round-2 delta recheck solo browser_inspect gets 0 bonus -> Turn 1 footer, 2 reqs.
    r2_state = {"n": 0, "saw_t1_footer": False}

    def _r2_handler(req: ChatRequest) -> list[Any]:
        r2_state["n"] += 1
        t = r2_state["n"]
        if t == 1:
            return _tool_turn([("browser_inspect", {"target": "all"}, "r2-b-1")])
        r2_state["saw_t1_footer"] = any(
            isinstance(b, TextContent) and "Inspection budget complete" in (b.text or "")
            for m in req.messages
            if isinstance(m, Message) and m.role == "tool"
            for b in m.content
        )
        return _tool_turn(
            [
                (
                    "submit_verdict",
                    {
                        "verdict": "PASS",
                        "summary": "Delta recheck verified.",
                        "passing_checks": ["R1"],
                        "defects": [],
                    },
                    "r2-sv",
                )
            ]
        )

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
            request_text="Check tab.",
            previous_contract_defects=(
                cv.ContractDefect(
                    check_name="tab_ok",
                    spec_quote="Tab ok",
                    expected="loaded",
                    actual="missing",
                    observed_evidence="FAIL: missing",
                ),
            ),
            previous_visual_defects=(),
            mutated_paths=["out.txt"],
            open_browser_tabs=[{"index": "0", "title": "App", "url": "http://127.0.0.1:8080/"}],
        )
        assert out_r2.merged_verdict == "PASS"
        assert r2_state["saw_t1_footer"] is True
        assert out_r2.h1.requests == 2
        cv.cleanup_contract_dir(out_r2.contract_dir)
    finally:
        await sess_r2.dispose()

    # 1d. Mid-cell crash after show_image() (cell_raised=True, is_error=False, img_count=1)
    #     grants 1-shot recovery AND increments inspection_calls; 2nd crash gets 0 extra turns.
    mc_state: dict[str, Any] = {"n": 0, "refused": None}

    def _mid_cell_handler(req: ChatRequest) -> list[Any]:
        mc_state["n"] += 1
        t = mc_state["n"]
        if any(
            isinstance(b, TextContent) and "HARD STOP" in (b.text or "")
            for m in req.messages
            if isinstance(m, Message) and m.role == "tool"
            for b in m.content
        ):
            if mc_state["refused"] is None:
                mc_state["refused"] = t - 1
            return _tool_turn(
                [
                    (
                        "submit_verdict",
                        {
                            "verdict": "PASS",
                            "summary": "Recovered after mid-cell crash.",
                            "passing_checks": ["R1"],
                            "defects": [],
                        },
                        f"mc-sv-{t}",
                    )
                ]
            )
        if t == 1:
            return _tool_turn(
                [
                    (
                        "eval",
                        {
                            "code": (
                                "show_image('sample.png')\n"
                                "print('R1 PASS: partial')\n"
                                "raise RuntimeError('mid-cell boom')"
                            )
                        },
                        "mc-e1",
                    )
                ]
            )
        if t == 2:
            # 2nd crash must NOT grant a 2nd recovery turn.
            return _tool_turn(
                [
                    (
                        "eval",
                        {
                            "code": (
                                "print('R2 PASS: partial2')\n" "raise RuntimeError('second boom')"
                            )
                        },
                        "mc-e2",
                    )
                ]
            )
        return _tool_turn([("eval", {"code": f"print('R{t} PASS: ok')"}, f"mc-e{t}")])

    sess_mc = Session(
        model=model,
        stream_fn=_ForkableCaptureStream(_mid_cell_handler),
        tools=[],
        transcript=Transcript(tmp_path / "s_mc"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        out_mc = await cv.run_cold_adversarial_verification(
            parent_session=sess_mc,
            request_text="Check sample.png and out.txt.",
            mutated_entries=["out.txt (9 B)", "sample.png (img)"],
        )
        assert out_mc.merged_verdict == "PASS"
        assert mc_state["refused"] == 6  # base=4 + 1 (capped at 1 despite 2 crashes!)
        assert out_mc.h1.inspection_calls >= 5
        cv.cleanup_contract_dir(out_mc.contract_dir)
    finally:
        await sess_mc.dispose()

    # 1e. Stubborn child ignoring 1 refusal cue at used=3 < 7 is NOT prematurely cancelled by
    #     overshoot (settles PASS on Turn 5 instead of fail_open_no_verdict), while a
    #     pathological child still calling eval on Turn 7 IS cancelled cleanly.
    stubborn_state = {"n": 0, "refusal_errors": 0}

    def _stubborn_handler(req: ChatRequest) -> list[Any]:
        stubborn_state["n"] += 1
        t = stubborn_state["n"]
        last_tool = next(
            (m for m in reversed(req.messages) if isinstance(m, Message) and m.role == "tool"),
            None,
        )
        if last_tool is not None and "HARD STOP" in (last_tool.text or ""):
            assert last_tool.is_error is True
            stubborn_state["refusal_errors"] += 1
        if t <= 6:
            # Turns 1..4 execute; Turn 5 refused (used=5 < 9); Turn 6 STILL calls eval
            # (used=6 < 9 -> refused again instead of premature overshoot cancel!).
            return _tool_turn([("eval", {"code": f"print('R{t} PASS: ok')"}, f"st-{t}")])
        return _tool_turn(
            [
                (
                    "submit_verdict",
                    {
                        "verdict": "PASS",
                        "summary": "Settled after HARD STOP.",
                        "passing_checks": ["R1"],
                        "defects": [],
                    },
                    "st-sv",
                )
            ]
        )

    sess_st = Session(
        model=model,
        stream_fn=_ForkableCaptureStream(_stubborn_handler),
        tools=[],
        transcript=Transcript(tmp_path / "s_st"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        out_st = await cv.run_cold_adversarial_verification(
            parent_session=sess_st,
            request_text="Check out.txt.",
            mutated_entries=["out.txt (9 B)"],
        )
        assert out_st.merged_verdict == "PASS"
        assert out_st.h1.outcome == "pass"
        assert stubborn_state["refusal_errors"] == 2
        assert out_st.h1.requests == 7 <= cv.COLD_VERIFIER_MAX_REQUESTS
        cv.cleanup_contract_dir(out_st.contract_dir)
    finally:
        await sess_st.dispose()

    # Pathological child that NEVER submits even at Turn 7 IS cancelled cleanly at max_requests=7.
    path_n = {"n": 0}

    def _never_submit_handler(_req: ChatRequest) -> list[Any]:
        path_n["n"] += 1
        return _tool_turn([("eval", {"code": "print('R1 PASS: loop')"}, f"loop-{path_n['n']}")])

    sess_path = Session(
        model=model,
        stream_fn=_ForkableCaptureStream(_never_submit_handler),
        tools=[],
        transcript=Transcript(tmp_path / "s_path"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        out_path = await cv.run_cold_adversarial_verification(
            parent_session=sess_path,
            request_text="Check out.txt.",
            mutated_entries=["out.txt (9 B)"],
        )
        assert out_path.h1.outcome == "fail_open_no_verdict"
        assert out_path.h1.requests <= cv.COLD_VERIFIER_MAX_REQUESTS
        cv.cleanup_contract_dir(out_path.contract_dir)
    finally:
        await sess_path.dispose()


# ---------------------------------------------------------------------------
# Pillar 2: Unverified-inference gate, Repair Rules #4/#5, dynamic 3x3 preflight
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen31_p2_unverified_inference_gate_repair_rules_and_3x3_preflight(
    tmp_path: Path,
) -> None:
    # 1. Summary-aware unverified venue/seat-map inference downgrades EVEN with quoted IDs.
    assert (
        cv._is_incomplete_inspection_defect(
            actual="Booked seats ['B12', 'B14'] appear non-adjacent",
            observed_evidence="observed seat_ids=['B12', 'B14']",
            summary=(
                "Booked B12 and B14. I could not check this against the venue seat map, "
                "so the verdict rests on the seat IDs alone."
            ),
            check_name="adjacent_seats",
            total_defects=1,
        )
        is True
    )
    # 2. Summary-aware local-timezone UI-only view + direct API 404 downgrades.
    assert (
        cv._is_incomplete_inspection_defect(
            actual="Event rendered on Aug 15 instead of Aug 14",
            observed_evidence="observed month grid date=Aug 15",
            summary=(
                "I could only check the calendar month view, which was in HK time. "
                "Direct API access failed with a 404."
            ),
            check_name="event_date",
            total_defects=1,
        )
        is True
    )
    # 3. Negative control: genuine empty-UI failure after API 404 without timezone/only-view caveat.
    assert (
        cv._is_incomplete_inspection_defect(
            actual="0 orders rendered on Orders page",
            observed_evidence=(
                "Direct API access failed with 404; inspected Orders tab DOM and observed 0 orders"
            ),
            summary=(
                "Direct API access failed with 404; inspected Orders tab DOM and found 0 orders."
            ),
            check_name="order_created",
            total_defects=1,
        )
        is False
    )
    # 4. Negative control: hard disk/parse errors NEVER downgrade.
    assert (
        cv._is_incomplete_inspection_defect(
            actual="FileNotFoundError: deliverable.xlsx missing",
            observed_evidence="FileNotFoundError: [Errno 2] No such file or directory",
            summary="Could not check against backend store.",
            check_name="deliverable_exists",
            total_defects=1,
        )
        is False
    )
    # 5. Multi-defect verdict: concrete defect survives while unverified defect downgrades.
    multi_summary = (
        "report.xlsx sum was 300 instead of 400. "
        "I could only check the calendar month view, which was in HK time. "
        "Direct API access failed with a 404."
    )
    assert (
        cv._is_incomplete_inspection_defect(
            actual="ACTUAL=300",
            observed_evidence="FAIL: report_sum | EXPECTED=400 | ACTUAL=300",
            summary=multi_summary,
            check_name="report_sum_mismatch",
            target_path="report.xlsx",
            total_defects=2,
        )
        is False
    )
    assert (
        cv._is_incomplete_inspection_defect(
            actual="Event shown on wrong day",
            observed_evidence="Calendar month view shows Aug 15",
            summary=multi_summary,
            check_name="calendar_event_date",
            target_path="calendar",
            total_defects=2,
        )
        is True
    )
    # 6. Wave-1 MAJOR adversarial repros (zero false downgrades while preserving positive controls):
    # 6a. Multi-defect: unrelated seat-map admission on Defect 1 + API 404 on Defect 2 without
    #     timezone caveat must NEVER downgrade Defect 2!
    mixed_no_tz_summary = (
        "I could not check this against the venue seat map, so the verdict rests on the seat IDs "
        "alone. Direct API access failed with 404 on the orders endpoint and 0 orders appeared."
    )
    assert (
        cv._is_incomplete_inspection_defect(
            actual="0 orders rendered",
            observed_evidence="Orders tab shows 0 orders",
            summary=mixed_no_tz_summary,
            check_name="orders_missing",
            target_path="orders",
            total_defects=2,
        )
        is False
    )
    assert (
        cv._is_incomplete_inspection_defect(
            actual="Seats B12 and B14 appear non-adjacent",
            observed_evidence="seat_ids=['B12', 'B14']",
            summary=mixed_no_tz_summary,
            check_name="seat_adjacency",
            target_path="venue",
            total_defects=2,
        )
        is True
    )
    # 6b. Whole-token matching: 'rest' must NOT match 'rests' and 'base' must NOT match 'based'!
    assert (
        cv._is_incomplete_inspection_defect(
            actual="Status 500 returned by endpoint",
            observed_evidence="observed status=400",
            summary=(
                "I could not check this against the venue seat map, so the verdict rests on "
                "the seat IDs alone. Endpoint response failed."
            ),
            check_name="rest_endpoint_status",
            target_path="rest",
            total_defects=2,
        )
        is False
    )
    assert (
        cv._is_incomplete_inspection_defect(
            actual="Base price 120 != 100",
            observed_evidence="observed price=120",
            summary=(
                "The seat finding is based on the seat labels alone without checking the map. "
                "Pricing table showed 120."
            ),
            check_name="base_price_mismatch",
            target_path="base",
            total_defects=2,
        )
        is False
    )
    # 6c. Bare 'could only check ... UI' + API 404 WITHOUT timezone/local-time caveat -> False!
    assert (
        cv._is_incomplete_inspection_defect(
            actual="0 orders rendered on Orders page",
            observed_evidence="Orders page displayed 0 rows",
            summary=(
                "Direct API access failed with 404. I could only check the Orders page in the UI, "
                "which showed 0 orders."
            ),
            check_name="orders_empty",
            total_defects=1,
        )
        is False
    )
    # 6d. Scoped 'based on ... alone' + expanded _HARD_ARTIFACT_ERROR_RE: concrete test/runtime
    #     failures NEVER downgrade even when paired with 'based on test stdout alone'!
    assert (
        cv._is_incomplete_inspection_defect(
            actual="AssertionError: expected 5 got 3",
            observed_evidence="FAILED tests/test_calc.py::test_sum (exit_code=1)",
            summary="Failure is based on test stdout alone.",
            check_name="pytest_suite",
            total_defects=1,
        )
        is False
    )
    assert (
        cv._is_incomplete_inspection_defect(
            actual="output mismatch 3 != 5",
            observed_evidence="stdout printed 3",
            summary="Failure is based on test stdout alone.",
            check_name="stdout_check",
            total_defects=1,
        )
        is False
    )
    for hard_err in (
        "Traceback (most recent call last): RuntimeError: boom",
        "TypeError: bad operand",
        "ValueError: invalid literal",
        "KeyError: 'total'",
        "AttributeError: missing attr",
        "HTTP 502 Bad Gateway",
        "exit code: 2",
        "FAILED tests/test_mod.py::test_x",
    ):
        assert (
            cv._is_incomplete_inspection_defect(
                actual=hard_err,
                observed_evidence=hard_err,
                summary=(
                    "I could not check this against the venue seat map, so the verdict rests on "
                    "the seat IDs alone."
                ),
                check_name="hard_err_check",
                total_defects=1,
            )
            is False
        )

    # End-to-end validate_unified_submission downgrades single-defect unverified inference to PASS.
    payload_unv = cv._UnifiedVerdictPayload(
        verdict="FAIL",
        summary=(
            "I could not check this against the venue seat map, so the verdict rests "
            "on the seat IDs alone."
        ),
        passing_checks=["booking_confirmed"],
        defects=[
            cv._UnifiedDefectPayload(
                check_name="adjacent_seats",
                kind="contract",
                severity="hard_violation",
                spec_quote="book two adjacent seats",
                expected="adjacent seats",
                actual="observed seat_ids=['B12', 'B14']",
                observed_evidence="FAIL: adjacent_seats | seat_ids=['B12', 'B14']",
            )
        ],
    )
    uv_res = cv.validate_unified_submission(
        payload_unv,
        inspection_calls=1,
        images_inspected=1,
        captured_outputs=("FAIL: adjacent_seats | seat_ids=['B12', 'B14']",),
        script_fail_lines=("FAIL: adjacent_seats | seat_ids=['B12', 'B14']",),
        allow_retry=False,
    )
    assert uv_res.verdict == "PASS"
    assert uv_res.contract_defects == ()
    assert any("incomplete_inspection_defect:adjacent_seats" in r for r in uv_res.rejected_reasons)

    # Repair handoff contains broadened Rule #4 AND Rule #5 irreversible transaction lock.
    h1_fail = cv.H1Verdict(
        ran=True,
        verdict="FAIL",
        outcome="fail",
        defects=(
            cv.ContractDefect(
                check_name="checkout_done",
                spec_quote="Complete booking",
                expected="booked",
                actual="unsubmitted",
                observed_evidence="FAIL: unsubmitted",
            ),
        ),
    )
    handoff = cv.build_contract_repair_handoff(h1_fail, None)
    assert "4. Best-effort completion:" in handoff
    assert "best-effort or non-guaranteed selection prior to checkout" in handoff
    assert "5. Irreversible / non-refundable transaction lock:" in handoff
    assert "NEVER submit a second duplicate order or transaction" in handoff

    # Dynamic 3x3 preflight packing (>18 pages) vs 2x3 (<=18 pages) & render_deliverable_preview.
    assert vp.CONTACT_SHEET_ROWS == 2
    assert vp.CONTACT_SHEET_DENSE_ROWS == 3
    assert vp.MAX_PREFLIGHT_PREVIEW_PAGES == 27

    def _make_pages(root: Path, count: int) -> list[Path]:
        root.mkdir(parents=True, exist_ok=True)
        out: list[Path] = []
        raw = _make_png(640, 360)
        for i in range(1, count + 1):
            p = root / f"page-{i:03d}.png"
            p.write_bytes(raw)
            out.append(p)
        return out

    # 18 pages -> 3 sheets of 2x3 (P1-P6, P7-P12, P13-P18).
    p18 = _make_pages(tmp_path / "p18", 18)
    art18 = tmp_path / "art18"
    art18.mkdir()
    sheets18, cands18 = vp._build_preflight_page_sheets(
        p18, art_dir=art18, display_path="deck18.pdf"
    )
    assert len(sheets18) == 3
    assert "P1-P6" in cands18[0][1]
    assert "P7-P12" in cands18[1][1]
    assert "P13-P18" in cands18[2][1]

    # 21 pages -> 3 sheets of 3x3 (P1-P9, P10-P18, P19-P21), all <= 1280px edge!
    p21 = _make_pages(tmp_path / "p21", 21)
    art21 = tmp_path / "art21"
    art21.mkdir()
    sheets21, cands21 = vp._build_preflight_page_sheets(
        p21, art_dir=art21, display_path="deck21.pdf"
    )
    assert len(sheets21) == 3
    assert "P1-P9" in cands21[0][1]
    assert "P10-P18" in cands21[1][1]
    assert "P19-P21" in cands21[2][1]
    for img, _lbl in cands21:
        with Image.open(io.BytesIO(base64.b64decode(img.data))) as im:
            assert max(im.size) <= 1280

    # 27 pages -> 3 sheets of 3x3 (P1-P9, P10-P18, P19-P27).
    p27 = _make_pages(tmp_path / "p27", 27)
    art27 = tmp_path / "art27"
    art27.mkdir()
    sheets27, cands27 = vp._build_preflight_page_sheets(
        p27, art_dir=art27, display_path="deck27.pdf"
    )
    assert len(sheets27) == 3
    assert "P19-P27" in cands27[2][1]

    # Default _compose_contact_sheets (used by render_deliverable_preview) stays 4 grids of 2x3
    # unconditionally, even on CI runners without pdftoppm/gs on PATH.
    default_grids, default_notes = vp._compose_contact_sheets(
        [(idx, path.read_bytes()) for idx, path in enumerate(p21, start=1)],
        max_edge=1280,
    )
    assert len(default_grids) == 4
    assert "P1-P6" in default_notes[0]
    assert "P19-P21" in default_notes[3]

    # When pdftoppm/gs is available locally, verify full render_deliverable_preview too.
    pdf21 = tmp_path / "deck21.pdf"
    pdf21.write_bytes(_make_pdf_bytes(21))
    prev21 = vp.render_deliverable_preview(pdf21, pages="all")
    if not prev21.preview_unavailable:
        assert len(prev21.images) == 4
        assert "P1-P6" in prev21.summary
        assert "P19-P21" in prev21.summary


# ---------------------------------------------------------------------------
# Pillar 3: Prefix guard, tiered Pass (d), Pass (e) args, >=100k flush, serializers,
#           durable transcript/Mobile replay & context-aware repair cap
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen31_p3_min_index_pass_d_e_wire_serialization_transcript_replay_and_repair_cap(
    tmp_path: Path,
) -> None:
    from local_operator.compaction import api as compaction_api

    # 1. Context-aware repair budget cap.
    assert cv.compute_contract_repair_budget(3, context_tokens=94_000) == 16
    assert cv.compute_contract_repair_budget(3, context_tokens=100_000) == 10
    assert cv.compute_contract_repair_budget(1, context_tokens=120_000) == 10
    assert cv.compute_contract_repair_budget(1, context_tokens=None) == 12
    assert cv.compute_contract_repair_budget(2, context_tokens=None) == 16

    # 2. Prefix immunity + tiered Pass (d) + Pass (e) + flush=False zero-mutation proof.
    gui_actions = [{"type": "click", "x": 100 + k, "y": 200 + k} for k in range(12)] + [
        {"type": "wait", "seconds": 1.5}
    ]
    gui_args = {"actions": gui_actions}
    gui_raw = json.dumps(gui_args)
    long_eval_code = (
        "import json\n"
        + "\n".join(f"row_{k} = 'payload_data_{k}_value_abcdef'" for k in range(25))
        + "\nprint('DONE_EVAL')"
    )
    eval_args = {"code": long_eval_code, "timeout": 30}
    eval_raw = json.dumps(eval_args)
    deep_eval_out = "EVAL_HEAD " + " ".join(f"tok_{k}" for k in range(120)) + " EVAL_TAIL"
    assert 512 <= len(deep_eval_out) < 1536

    # Build a 24-turn history with pre-victim messages at idx 1..2 (must NEVER be mutated when
    # piggyback_min_index=3!) and post-victim messages at idx >= 3.
    pre_victim_asst = Message(
        role="assistant",
        content=[TextContent(text="pre-victim prose")],
        tool_calls=[
            ToolCall(id="pre-c", name="eval", arguments=dict(eval_args), raw_arguments=eval_raw)
        ],
    )
    pre_victim_tool = Message.tool_result(
        ToolResult(
            tool_call_id="pre-c",
            tool_name="eval",
            content=[TextContent(text="PRE_START " + ("a " * 1200) + " PRE_END")],
        )
    )
    post_gui_asst = Message(
        role="assistant",
        content=[TextContent(text="Preserve this assistant prose verbatim!")],
        tool_calls=[
            ToolCall(
                id="gui-c",
                name="mcp__desktop_actions",
                arguments=dict(gui_args),
                raw_arguments=gui_raw,
            )
        ],
        usage=Usage(input_tokens=5_000, output_tokens=120, usd_cost=0.02),
    )
    post_eval_asst = Message(
        role="assistant",
        content=[TextContent(text="Running long eval")],
        tool_calls=[
            ToolCall(
                id="eval-c",
                name="eval",
                arguments=dict(eval_args),
                raw_arguments=eval_raw,
            )
        ],
    )
    post_deep_eval_res = Message.tool_result(
        ToolResult(
            tool_call_id="eval-c",
            tool_name="eval",
            content=[TextContent(text=deep_eval_out)],
        )
    )
    post_deep_read_res = Message.tool_result(
        ToolResult(
            tool_call_id="read-c",
            tool_name="read",
            content=[TextContent(text=deep_eval_out)],
        )
    )
    recent_gui_asst = Message(
        role="assistant",
        content=[TextContent(text="Recent GUI call stays intact")],
        tool_calls=[
            ToolCall(
                id="recent-gui-c",
                name="mcp__desktop_actions",
                arguments=dict(gui_args),
                raw_arguments=gui_raw,
            )
        ],
    )

    msgs: list[Message] = [
        Message.user("Start long session"),
        pre_victim_asst,
        pre_victim_tool,
        post_gui_asst,
        Message.tool_result(
            ToolResult(
                tool_call_id="gui-c",
                tool_name="mcp__desktop_actions",
                content=[TextContent(text="ok")],
            )
        ),
        post_eval_asst,
        post_deep_eval_res,
        post_deep_read_res,
    ]
    # Add 22 more assistant turns after post_deep_eval_res (>=20 turns deep, >=15 turns for args)
    for k in range(21):
        msgs.append(Message(role="assistant", content=[TextContent(text=f"step {k}")]))
    msgs.append(recent_gui_asst)
    msgs.append(
        Message.tool_result(
            ToolResult(
                tool_call_id="recent-gui-c",
                tool_name="mcp__desktop_actions",
                content=[TextContent(text="ok")],
            )
        )
    )

    # Warm flush=False: ZERO mutation!
    _, changed_warm = pruning.prune_tool_outputs(
        msgs, now_ms=10_000, last_activity_ms=9_000, flush=False, piggyback_min_index=3
    )
    assert changed_warm is False
    assert post_gui_asst.tool_calls[0].raw_arguments == gui_raw
    assert post_deep_eval_res.text == deep_eval_out

    # Flush=True with piggyback_min_index=3: pre-victim idx < 3 is BYTE-IDENTICAL!
    _, changed_flush = pruning.prune_tool_outputs(
        msgs, now_ms=10_000, last_activity_ms=9_000, flush=True, piggyback_min_index=3
    )
    assert changed_flush is True
    assert pre_victim_asst.tool_calls[0].raw_arguments == eval_raw
    assert pre_victim_asst.tool_calls[0].arguments["code"] == long_eval_code
    assert not (pre_victim_asst.provider_payload or {}).get("tool_args_pruned")
    assert "PRE_START" in pre_victim_tool.text
    assert not (pre_victim_tool.provider_payload or {}).get("pruned")

    # Post-victim Pass (d) deep-age eval (512..1535 chars, >=20 turns) elided; non-eval read kept!
    assert "eval output elided during flush:" in post_deep_eval_res.text
    assert (post_deep_eval_res.provider_payload or {}).get("pruned") is True
    assert post_deep_read_res.text == deep_eval_out
    assert not (post_deep_read_res.provider_payload or {}).get("pruned")

    # Post-victim Pass (e) compacted GUI actions & eval code, cleared raw_arguments=None,
    # preserved assistant prose & usage, and left recent <15-turn assistant untouched!
    assert post_gui_asst.text == "Preserve this assistant prose verbatim!"
    assert post_gui_asst.usage is not None and post_gui_asst.usage.usd_cost == 0.02
    assert (post_gui_asst.provider_payload or {}).get("tool_args_pruned") is True
    assert not (post_gui_asst.provider_payload or {}).get("pruned")
    assert post_gui_asst.tool_calls[0].raw_arguments is None
    assert "_elided" in post_gui_asst.tool_calls[0].arguments
    assert "13 actions elided during flush:" in post_gui_asst.tool_calls[0].arguments["_elided"]
    assert "1.5s wait" in post_gui_asst.tool_calls[0].arguments["_elided"]

    assert post_eval_asst.tool_calls[0].raw_arguments is None
    assert "_elided" in post_eval_asst.tool_calls[0].arguments
    assert "code" not in post_eval_asst.tool_calls[0].arguments
    assert "[eval code elided during flush:" in post_eval_asst.tool_calls[0].arguments["_elided"]
    assert recent_gui_asst.tool_calls[0].raw_arguments == gui_raw
    assert "actions" in recent_gui_asst.tool_calls[0].arguments

    # 3. ALL 5 wire serializers emit compacted arguments (NOT stale raw_arguments / native_replay)
    #    while newer <15-turn assistant messages retain their signed thinking blocks intact!
    oai_model = ModelSpec(provider="openai", model_id="gpt-6.2-sol", context_window=400_000)
    anth_model = ModelSpec(
        provider="anthropic",
        model_id="claude-sonnet-5.5",
        context_window=1_000_000,
    )
    anth_client = AnthropicClient()
    anth_scope = credential_scope(None)

    wire_old = Message(
        role="assistant",
        content=[TextContent(text="Old turn prose")],
        tool_calls=[
            ToolCall(
                id="call_old_gui",
                name="mcp__desktop_actions",
                arguments=dict(gui_args),
                raw_arguments=gui_raw,
            )
        ],
        provider_payload=native_payload(
            oai_model,
            endpoint="",
            protocol="openai-responses",
            items=[
                {"type": "reasoning", "id": "rs_old", "encrypted_content": "OLD_ENC_BLOB"},
                {
                    "type": "function_call",
                    "call_id": "call_old_gui",
                    "name": "mcp__desktop_actions",
                    "arguments": gui_raw,
                },
            ],
            text="Old turn prose",
            calls=[{"id": "call_old_gui", "name": "mcp__desktop_actions", "args": dict(gui_args)}],
            scope=None,
        ),
    )
    # Prove native_replay WAS active before compaction!
    assert replay_items(wire_old, oai_model, "", "openai-responses", None) is not None

    wire_old_res = Message.tool_result(
        ToolResult(
            tool_call_id="call_old_gui",
            tool_name="mcp__desktop_actions",
            content=[TextContent(text="ok")],
        )
    )
    wire_recent = Message(
        role="assistant",
        content=[TextContent(text="Recent turn")],
        tool_calls=[
            ToolCall(
                id="call_recent",
                name="bash",
                arguments={"command": "echo hi"},
                raw_arguments='{"command": "echo hi"}',
            )
        ],
        provider_payload=native_payload(
            anth_model,
            endpoint=anth_client._base_url,
            protocol="anthropic-messages",
            items=[
                {"type": "thinking", "thinking": "recent thought", "signature": "sig_recent_ok"},
                {"type": "text", "text": "Recent turn"},
                {
                    "type": "tool_use",
                    "id": "call_recent",
                    "name": "bash",
                    "input": {"command": "echo hi"},
                },
            ],
            text="Recent turn",
            calls=[{"id": "call_recent", "name": "bash", "args": {"command": "echo hi"}}],
            scope=anth_scope,
        ),
    )
    wire_recent_res = Message.tool_result(
        ToolResult(tool_call_id="call_recent", tool_name="bash", content=[TextContent(text="hi")])
    )
    wire_history = (
        [Message.user("Task"), wire_old, wire_old_res]
        + [Message(role="assistant", content=[TextContent(text=f"mid {i}")]) for i in range(15)]
        + [wire_recent, wire_recent_res, Message.user("Continue")]
    )
    pruning.prune_tool_outputs(wire_history, now_ms=10_000, last_activity_ms=9_000, flush=True)
    assert wire_old.tool_calls[0].raw_arguments is None
    assert "_elided" in wire_old.tool_calls[0].arguments
    # Compacted arguments cleanly invalidate the stale native_replay fingerprint!
    assert replay_items(wire_old, oai_model, "", "openai-responses", None) is None

    # 3a. OpenAI Chat Completions
    oai_chat = _message_to_openai(wire_old)
    assert isinstance(oai_chat, dict)
    oai_tc_args = json.loads(oai_chat["tool_calls"][0]["function"]["arguments"])
    assert "_elided" in oai_tc_args

    # 3b. OpenAI Responses API
    oai_resp_items = _messages_to_openai_responses(wire_history, oai_model)
    old_fn_item = next(
        it
        for it in oai_resp_items
        if isinstance(it, dict)
        and it.get("type") == "function_call"
        and it.get("call_id") == "call_old_gui"
    )
    assert "_elided" in json.loads(old_fn_item["arguments"])
    assert not any(
        isinstance(it, dict) and it.get("encrypted_content") == "OLD_ENC_BLOB"
        for it in oai_resp_items
    )

    # 3c. Direct Anthropic Messages API
    anth_body = anth_client._build_body(
        ChatRequest(model=anth_model, system_blocks=["sys"], messages=wire_history),
        scope=anth_scope,
    )
    anth_old_tu = next(
        blk
        for msg in anth_body["messages"]
        for blk in (msg["content"] if isinstance(msg["content"], list) else [])
        if isinstance(blk, dict)
        and blk.get("type") == "tool_use"
        and blk.get("id") == "call_old_gui"
    )
    assert isinstance(anth_old_tu["input"], dict) and "_elided" in anth_old_tu["input"]
    assert any(
        isinstance(blk, dict)
        and blk.get("type") == "thinking"
        and blk.get("signature") == "sig_recent_ok"
        for msg in anth_body["messages"]
        for blk in (msg["content"] if isinstance(msg["content"], list) else [])
    )

    # 3d. AWS Bedrock Anthropic Messages API
    br_model = ModelSpec(
        provider="bedrock",
        model_id="us.anthropic.claude-sonnet-5-5-v1:0",
        context_window=1_000_000,
    )
    br_body = BedrockAnthropicClient(region="us-east-1")._build_body(
        ChatRequest(model=br_model, system_blocks=["sys"], messages=wire_history)
    )
    br_old_tu = next(
        blk
        for msg in br_body["messages"]
        for blk in (msg["content"] if isinstance(msg["content"], list) else [])
        if isinstance(blk, dict)
        and blk.get("type") == "tool_use"
        and blk.get("id") == "call_old_gui"
    )
    assert isinstance(br_old_tu["input"], dict) and "_elided" in br_old_tu["input"]

    # 3e. AWS Bedrock Converse API
    nova_model = ModelSpec(
        provider="bedrock", model_id="us.amazon.nova-pro-v1:0", context_window=300_000
    )
    _sys, conv_rows, _sel, _proof = project_conversation(
        ChatRequest(model=nova_model, system_blocks=["sys"], messages=wire_history),
        capabilities_for(nova_model.model_id),
        "https://bedrock-runtime.us-east-1.amazonaws.com",
        "test-scope",
    )
    conv_old_tu = next(
        blk["toolUse"]
        for row in conv_rows
        for blk in row.get("content", [])
        if isinstance(blk, dict)
        and isinstance(blk.get("toolUse"), dict)
        and blk["toolUse"].get("toolUseId") == "call_old_gui"
    )
    assert isinstance(conv_old_tu["input"], dict) and "_elided" in conv_old_tu["input"]

    # 4. Combined >=100k economic flush tier (piggyback_freed_arg_tokens > 0) + negative controls.
    sheet_b64 = base64.b64encode(_make_jpeg(1568, 1176)).decode("ascii")
    combo_msgs: list[Message] = [Message.user("Long GUI + eval run")]
    # First stale frame at idx 2 establishes earliest_victim=2.
    combo_msgs.append(Message(role="assistant", content=[TextContent(text="f0")]))
    combo_msgs.append(
        Message.tool_result(
            ToolResult(
                tool_call_id="cs-0",
                tool_name="eval",
                content=[
                    TextContent(text="sheet 0"),
                    ImageContent(
                        data=sheet_b64,
                        mime_type="image/jpeg",
                        captured_frame=CapturedFrame(
                            producer_scope="builtin:eval",
                            stream_id="show_image",
                            revision_id="cs-0",
                        ),
                    ),
                ],
            )
        )
    )
    # 28 verbose GUI + eval turns after earliest_victim (>=15 turns old) -> ~65k+ freed text+args,
    # plus 8 stale contact sheets (~16k freed images) = ~80k total freed at 105k ctx
    # (surviving ~25k <= 50k, breakeven ~7.8 <= 12.0) — proving >=100k unlock with <12 images!
    big_actions = [{"type": "click", "x": 100 + k, "y": 200 + k} for k in range(45)]
    big_code = "\n".join(
        f"val_{k} = 'long_computation_payload_string_{k}_abcdef0123456789'" for k in range(55)
    )
    for j in range(28):
        combo_msgs.append(
            Message(
                role="assistant",
                content=[TextContent(text=f"work {j}")],
                tool_calls=[
                    ToolCall(
                        id=f"c-gui-{j}",
                        name="mcp__desktop_actions",
                        arguments={"actions": big_actions},
                    ),
                    ToolCall(id=f"c-ev-{j}", name="eval", arguments={"code": big_code}),
                ],
            )
        )
        combo_msgs.append(
            Message.tool_result(
                ToolResult(
                    tool_call_id=f"c-ev-{j}",
                    tool_name="eval",
                    content=[
                        TextContent(
                            text=f"OUT_{j} " + " ".join(f"item_{j}_{m}" for m in range(520))
                        )
                    ],
                )
            )
        )
    # 16 trailing turns (11 contact sheets total -> 8 stale images = 16k < 35k image tokens alone,
    # proving the >=100k combined tier fires via images + Pass (d) text + Pass (e) args!).
    for t in range(16):
        combo_msgs.append(Message(role="assistant", content=[TextContent(text=f"tail {t}")]))
        if t < 10:
            combo_msgs.append(
                Message.tool_result(
                    ToolResult(
                        tool_call_id=f"cs-tail-{t}",
                        tool_name="eval",
                        content=[
                            TextContent(text=f"sheet tail {t}"),
                            ImageContent(
                                data=sheet_b64,
                                mime_type="image/jpeg",
                                captured_frame=CapturedFrame(
                                    producer_scope="builtin:eval",
                                    stream_id="show_image",
                                    revision_id=f"cs-tail-{t}",
                                ),
                            ),
                        ],
                    )
                )
            )
    reason_combo, diag_combo = pruning._stale_flush_diagnosis(
        combo_msgs,
        max_frames=110,
        max_request_images=125,
        context_window=1_000_000,
        cache_read_to_write_ratio=0.04,
        model=anth_model,
        measured_conversation_tokens=105_000,
    )
    assert reason_combo == "stale_frames_economic"
    assert diag_combo["piggyback_freed_arg_tokens"] > 5_000
    assert diag_combo["piggyback_freed_text_tokens"] > 5_000
    assert diag_combo["surviving_rewrite_tokens"] <= 50_000

    # Negative: 0-victim text-only history returns None even at 120k context.
    no_victim_msgs = [Message.user("text only")] + [
        Message(role="assistant", content=[TextContent(text=f"m {i}")]) for i in range(25)
    ]
    assert (
        pruning._stale_flush_diagnosis(
            no_victim_msgs,
            context_window=1_000_000,
            cache_read_to_write_ratio=0.04,
            model=anth_model,
            measured_conversation_tokens=120_000,
        )[0]
        is None
    )

    # 5. Durable Session -> Transcript -> compact_file -> Mobile Relay round-trip.
    tr_dir = tmp_path / "tr_p3_roundtrip"
    tr = Transcript(tr_dir)
    # Seed usage & cost so first_context_tokens + all_usage_rows/lost_money_rows are exercised!
    target_asst = combo_msgs[3]
    assert target_asst.role == "assistant" and target_asst.tool_calls
    target_asst.usage = Usage(
        input_tokens=4_000, output_tokens=200, context_tokens=1_000, usd_cost=0.05
    )
    for m in combo_msgs:
        await tr.append_message(m)

    # Validation checks on append_prune.
    with pytest.raises(ValueError, match="cannot combine"):
        await tr.append_prune(
            target_asst.id,
            "",
            replacement=Message.tool_result(
                ToolResult(tool_call_id="x", tool_name="eval", content=[TextContent(text="x")])
            ),
            tool_calls_arguments={"c": {}},
        )
    with pytest.raises(ValueError, match="must not be empty"):
        await tr.append_prune(target_asst.id, "", tool_calls_arguments={})
    with pytest.raises(ValueError, match="must target an assistant message"):
        await tr.append_prune(combo_msgs[2].id, "", tool_calls_arguments={"c": {"_elided": "x"}})

    sess_rt = Session(
        model=ModelSpec(
            provider="openrouter",
            model_id="anthropic/claude-sonnet-5.5",
            context_window=1_000_000,
            supports_images=True,
            supports_prompt_cache=True,
        ),
        stream_fn=_ForkableCaptureStream(lambda _req: _text_turn("ok")),
        tools=[],
        transcript=tr,
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        sess_rt._context.messages = list(combo_msgs)
        sess_rt._last_provider_request_ms = int(__import__("time").time() * 1000)
        sess_rt._last_usage = Usage(
            input_tokens=106_000,
            cache_read_tokens=95_000,
            context_tokens=106_000,
            provider="openrouter",
            model_id="anthropic/claude-sonnet-5.5",
        )
        flushed_rt = await sess_rt._sweep_stale_outputs(
            compaction_api, CompactionSettings(), combo_msgs, only_if_due=True
        )
        assert flushed_rt is True
        assert (target_asst.provider_payload or {}).get("tool_args_pruned") is True
        assert target_asst.text == "work 0"

        # Reload via fresh Transcript.build_llm_history() (even after auto compact_file!).
        tr_reloaded = Transcript(tr_dir)
        assert tr_reloaded.lost_money_rows() is False
        reloaded_hist = tr_reloaded.build_llm_history()
        reloaded_asst = next(
            m for m in reloaded_hist if isinstance(m, Message) and m.id == target_asst.id
        )
        assert reloaded_asst.text == "work 0"  # Assistant prose 100% preserved!
        assert (reloaded_asst.provider_payload or {}).get("tool_args_pruned") is True
        assert "_elided" in reloaded_asst.tool_calls[0].arguments
        assert reloaded_asst.tool_calls[0].raw_arguments is None
        assert reloaded_asst.usage is not None and reloaded_asst.usage.usd_cost == 0.05

        # Mobile Relay DurableFoldCache load preserves assistant prose & compacted args!
        mob_cache_rt = mobile_durable.DurableFoldCache()
        mob_state_rt = mob_cache_rt.load(tr_dir)
        mob_cached_rt = next(
            m for m in mob_state_rt.history if isinstance(m, Message) and m.id == target_asst.id
        )
        assert mob_cached_rt.text == "work 0"
        assert "_elided" in mob_cached_rt.tool_calls[0].arguments

        # #5622 uncapped isolation: session without explicit cap leaves repair budget unenforced.
        assert sess_rt._run_explicitly_capped() is False
    finally:
        await sess_rt.dispose()

    # 6. Unfolded append-only ENTRY_PRUNE row verification: prior line untouched, no "notice" key,
    #    Mobile Relay replay/fold, simulated pre-Gen-31 no-op, and explicit compact_file() fold!
    tr_unfolded_dir = tmp_path / "tr_p3_unfolded"
    tr_unfolded = Transcript(tr_unfolded_dir)
    unfolded_asst = Message(
        role="assistant",
        content=[TextContent(text="Keep this exact prose across append_prune and Mobile Relay!")],
        tool_calls=[
            ToolCall(
                id="unf-call-1",
                name="mcp__desktop_actions",
                arguments={"actions": big_actions},
                raw_arguments=json.dumps({"actions": big_actions}),
            )
        ],
        usage=Usage(input_tokens=3_000, output_tokens=100, context_tokens=3_000, usd_cost=0.04),
    )
    await tr_unfolded.append_message(Message.user("Run GUI task"))
    await tr_unfolded.append_message(unfolded_asst)
    # Warm DurableFoldCache before append_prune so the second .load() exercises _apply_tail!
    mob_cache_tail = mobile_durable.DurableFoldCache()
    mob_cache_tail.load(tr_unfolded_dir)
    before_lines = (tr_unfolded_dir / "transcript.jsonl").read_text(encoding="utf-8").splitlines()
    compacted_stub = {"_elided": "[45 actions elided during flush: clickx45; 2,000 chars omitted]"}
    await tr_unfolded.append_prune(
        unfolded_asst.id,
        "",
        tool_calls_arguments={"unf-call-1": compacted_stub},
    )
    after_lines = (tr_unfolded_dir / "transcript.jsonl").read_text(encoding="utf-8").splitlines()
    # Append-only invariant: every prior line is byte-identical!
    assert after_lines[: len(before_lines)] == before_lines
    assert len(after_lines) == len(before_lines) + 1
    prune_row = json.loads(after_lines[-1])
    assert prune_row["type"] == ENTRY_PRUNE
    assert "notice" not in prune_row["payload"]
    prune_replacement = prune_row["payload"]["replacement"]
    assert prune_replacement["kind"] == "tool_calls_arguments"
    assert prune_replacement["tool_calls_arguments"] == {"unf-call-1": compacted_stub}

    # Replay via Transcript, Mobile _replay_with_prefix, _apply_tail, _rebuild & _journal_prunes!
    tr_unf_reload = Transcript(tr_unfolded_dir)
    unf_replayed = next(
        m
        for m in tr_unf_reload.build_llm_history()
        if isinstance(m, Message) and m.id == unfolded_asst.id
    )
    assert unf_replayed.text == "Keep this exact prose across append_prune and Mobile Relay!"
    assert unf_replayed.tool_calls[0].arguments == compacted_stub
    assert unf_replayed.tool_calls[0].raw_arguments is None
    assert unf_replayed.usage is not None and unf_replayed.usage.usd_cost == 0.04

    entries_for_mobile = [
        e for ln in after_lines if (e := TranscriptEntry.from_json(ln)) is not None
    ]
    mob_hist, _keep_id, _pref = mobile_durable._replay_with_prefix(entries_for_mobile)
    mob_asst = next(m for m in mob_hist if isinstance(m, Message) and m.id == unfolded_asst.id)
    assert mob_asst.text == "Keep this exact prose across append_prune and Mobile Relay!"
    assert mob_asst.tool_calls[0].arguments == compacted_stub

    # Incremental _apply_tail load preserves assistant prose!
    mob_state_tail = mob_cache_tail.load(tr_unfolded_dir)
    mob_tail_asst = next(
        m for m in mob_state_tail.history if isinstance(m, Message) and m.id == unfolded_asst.id
    )
    assert mob_tail_asst.text == "Keep this exact prose across append_prune and Mobile Relay!"
    assert mob_tail_asst.tool_calls[0].arguments == compacted_stub

    # Fresh cold _rebuild load preserves assistant prose!
    mob_cache_unf = mobile_durable.DurableFoldCache()
    mob_state_unf = mob_cache_unf.load(tr_unfolded_dir)
    mob_cached_unf = next(
        m for m in mob_state_unf.history if isinstance(m, Message) and m.id == unfolded_asst.id
    )
    assert mob_cached_unf.text == "Keep this exact prose across append_prune and Mobile Relay!"
    assert mob_cached_unf.tool_calls[0].arguments == compacted_stub

    # Legacy verify=False _journal_prunes preserves structured tool_calls_arguments dict!
    jp_map = mobile_durable._journal_prunes(tr_unfolded_dir, fallback={})
    jp_entry = jp_map.get(unfolded_asst.id)
    assert isinstance(jp_entry, dict)
    assert jp_entry["kind"] == "tool_calls_arguments"

    # Simulated pre-Gen-31 _apply_prune (only handles role == "tool") safely no-ops!
    old_sim_msg = Message(
        role="assistant",
        content=[TextContent(text="pre-Gen-31 prose")],
        tool_calls=[
            ToolCall(
                id="unf-call-1", name="mcp__desktop_actions", arguments={"actions": big_actions}
            )
        ],
    )
    assert prune_replacement.get("role") != "tool"
    if old_sim_msg.role == prune_replacement.get("role") == "tool":
        old_sim_msg.content = []
    assert old_sim_msg.text == "pre-Gen-31 prose"

    # Streaming fold_transcript_file_lines(Path) materializes compacted args & preserves prose!
    needs_fold, folded_iter = fold_transcript_file_lines(tr_unfolded_dir / "transcript.jsonl")
    assert needs_fold is True and folded_iter is not None
    folded_blob = b"".join(folded_iter).decode("utf-8")
    assert "Keep this exact prose across append_prune and Mobile Relay!" in folded_blob
    assert "_elided" in folded_blob

    # Explicit compact_file() folds cleanly without losing money rows or assistant prose!
    reclaimed = await tr_unf_reload.compact_file(min_reclaim_bytes=1)
    assert reclaimed > 0
    assert tr_unf_reload.lost_money_rows() is False
    tr_after_compact = Transcript(tr_unfolded_dir)
    after_asst = next(
        m
        for m in tr_after_compact.build_llm_history()
        if isinstance(m, Message) and m.id == unfolded_asst.id
    )
    assert after_asst.text == "Keep this exact prose across append_prune and Mobile Relay!"
    assert after_asst.tool_calls[0].arguments == compacted_stub
    assert after_asst.usage is not None and after_asst.usage.usd_cost == 0.04

    # 7. Wave-1 MINOR #3: Sequential disjoint tool_calls_arguments prunes on the SAME assistant
    #    message MUST merge both c1 and c2 (preserving untouched c3) across Transcript replay,
    #    streaming fold_transcript_file_lines, compact_file, AND Mobile Relay durable paths!
    tr_merge_dir = tmp_path / "tr_p3_merge_disjoint"
    tr_merge = Transcript(tr_merge_dir)
    multi_call_asst = Message(
        role="assistant",
        content=[TextContent(text="Multi-call assistant prose stays intact!")],
        tool_calls=[
            ToolCall(
                id="c1",
                name="mcp__desktop_actions",
                arguments={"actions": big_actions},
                raw_arguments=json.dumps({"actions": big_actions}),
            ),
            ToolCall(
                id="c2",
                name="eval",
                arguments={"code": big_code},
                raw_arguments=json.dumps({"code": big_code}),
            ),
            ToolCall(
                id="c3",
                name="bash",
                arguments={"command": "echo keep"},
                raw_arguments='{"command": "echo keep"}',
            ),
        ],
        usage=Usage(input_tokens=2_000, output_tokens=80, context_tokens=2_000, usd_cost=0.03),
    )
    await tr_merge.append_message(Message.user("Run multi-call turn"))
    await tr_merge.append_message(multi_call_asst)
    # Warm Mobile DurableFoldCache before both prunes to exercise incremental _apply_tail merging.
    mob_merge_tail = mobile_durable.DurableFoldCache()
    mob_merge_tail.load(tr_merge_dir)

    stub_c1 = {"_elided": "[c1 actions elided]"}
    stub_c2 = {"code": "# [c2 eval elided]"}
    await tr_merge.append_prune(multi_call_asst.id, "", tool_calls_arguments={"c1": stub_c1})
    # Load after first prune so second prune arrives on a separate _apply_tail call!
    mob_merge_tail.load(tr_merge_dir)
    await tr_merge.append_prune(multi_call_asst.id, "", tool_calls_arguments={"c2": stub_c2})

    def _assert_both_merged(msg: Message) -> None:
        assert msg.text == "Multi-call assistant prose stays intact!"
        by_id = {tc.id: tc for tc in msg.tool_calls}
        assert by_id["c1"].arguments == stub_c1 and by_id["c1"].raw_arguments is None
        assert by_id["c2"].arguments == stub_c2 and by_id["c2"].raw_arguments is None
        assert by_id["c3"].arguments == {"command": "echo keep"}

    # 7a. Fresh Transcript.build_llm_history()
    tr_merge_reload = Transcript(tr_merge_dir)
    _assert_both_merged(
        next(
            m
            for m in tr_merge_reload.build_llm_history()
            if isinstance(m, Message) and m.id == multi_call_asst.id
        )
    )
    # 7b. Mobile Relay _replay_with_prefix()
    merge_entries = [
        e
        for ln in (tr_merge_dir / "transcript.jsonl").read_text(encoding="utf-8").splitlines()
        if (e := TranscriptEntry.from_json(ln)) is not None
    ]
    mob_merge_hist, _, _ = mobile_durable._replay_with_prefix(merge_entries)
    _assert_both_merged(
        next(m for m in mob_merge_hist if isinstance(m, Message) and m.id == multi_call_asst.id)
    )
    # 7c. Mobile Relay incremental _apply_tail + state.prunes merge
    mob_tail_state = mob_merge_tail.load(tr_merge_dir)
    _assert_both_merged(
        next(
            m
            for m in mob_tail_state.history
            if isinstance(m, Message) and m.id == multi_call_asst.id
        )
    )
    tail_prune = mob_tail_state.prunes[multi_call_asst.id]
    assert isinstance(tail_prune, dict)
    assert tail_prune["tool_calls_arguments"] == {
        "c1": stub_c1,
        "c2": stub_c2,
    }
    # 7d. Mobile Relay cold _rebuild + _journal_prunes (verify=False)
    mob_cold_state = mobile_durable.DurableFoldCache().load(tr_merge_dir)
    _assert_both_merged(
        next(
            m
            for m in mob_cold_state.history
            if isinstance(m, Message) and m.id == multi_call_asst.id
        )
    )
    jp_merge = mobile_durable._journal_prunes(tr_merge_dir, fallback={})
    jp_merge_val = jp_merge[multi_call_asst.id]
    assert isinstance(jp_merge_val, dict)
    assert jp_merge_val["tool_calls_arguments"] == {"c1": stub_c1, "c2": stub_c2}
    # 7e. Streaming fold_transcript_file_lines()
    needs_merge_fold, merge_fold_iter = fold_transcript_file_lines(
        tr_merge_dir / "transcript.jsonl"
    )
    assert needs_merge_fold is True and merge_fold_iter is not None
    merged_fold_entries = [
        e
        for ln in b"".join(merge_fold_iter).decode("utf-8").splitlines()
        if (e := TranscriptEntry.from_json(ln)) is not None
    ]
    merged_asst_entry = next(e for e in merged_fold_entries if e.id == multi_call_asst.id)
    folded_calls_by_id = {tc["id"]: tc for tc in merged_asst_entry.payload["tool_calls"]}
    assert folded_calls_by_id["c1"]["arguments"] == stub_c1
    assert folded_calls_by_id["c2"]["arguments"] == stub_c2
    assert folded_calls_by_id["c3"]["arguments"] == {"command": "echo keep"}
    # 7f. Transcript.compact_file() preserves BOTH c1 and c2 + prose + usage!
    reclaimed_merge = await tr_merge_reload.compact_file(min_reclaim_bytes=1)
    assert reclaimed_merge > 0
    assert tr_merge_reload.lost_money_rows() is False
    tr_merge_after = Transcript(tr_merge_dir)
    after_merge_msg = next(
        m
        for m in tr_merge_after.build_llm_history()
        if isinstance(m, Message) and m.id == multi_call_asst.id
    )
    _assert_both_merged(after_merge_msg)
    assert after_merge_msg.usage is not None and after_merge_msg.usage.usd_cost == 0.03


# ---------------------------------------------------------------------------
# Pillar 4: Scripted-GUI misfire elimination, batch re-arm, OCR install re-arm,
#           rapid poll fixes, >=300s cumulative GUI wait tip & #5622 isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen31_p4_advisories_misfire_elimination_rearm_and_5622_isolation() -> None:
    vision_model = ModelSpec(
        provider="openai", model_id="gpt-6.2-sol", context_window=200_000, supports_images=True
    )

    async def _noop(cid: str, _a: dict[str, Any], *_r: Any) -> ToolResult:
        return ToolResult(tool_call_id=cid, tool_name="noop", content=[TextContent(text="ok")])

    read_t = AgentTool(name="read", label="Read", description="r", execute=_noop)
    bash_t = AgentTool(name="bash", label="Bash", description="b", execute=_noop)
    gui_t = AgentTool(name="mcp__desktop_actions", label="GUI", description="g", execute=_noop)

    def _ok(cid: str, name: str = "bash") -> ToolResult:
        return ToolResult(tool_call_id=cid, tool_name=name, content=[TextContent(text="ok")])

    # 1. P4_SCRIPTED_GUI_ADVISORY: passive probes & scattered hits -> 0 firings!
    passive_calls = [
        ToolCall(id="p1", name="bash", arguments={"command": "command -v xdotool"}),
        ToolCall(
            id="p2",
            name="bash",
            arguments={"command": "which scrot && ls -l /usr/bin/gnome-screenshot"},
        ),
        ToolCall(id="p3", name="bash", arguments={"command": "gnome-screenshot --help"}),
        ToolCall(id="p4", name="bash", arguments={"command": "dpkg -l | grep xdotool"}),
        ToolCall(
            id="p5",
            name="eval",
            arguments={
                "code": "# pyautogui.click(10, 20)\nimport shutil\nprint(shutil.which('xdotool'))"
            },
        ),
        ToolCall(id="p6", name="eval", arguments={"code": "import pyautogui\nprint('loaded')"}),
    ]
    tr_passive = loop_mod._RuntimeAdvisoryTracker("Inspect desktop app")
    for c in passive_calls:
        assert loop_mod._matches_active_scripted_gui_invocation(c) is False
        assert (
            tr_passive.collect_prompts(
                calls=[c],
                results=[_ok(c.id, c.name)],
                tools=[bash_t, gui_t],
                model=vision_model,
                gui_preserving_batch_hint=False,
            )
            == []
        )

    # Active scripted invocations scattered across >6-turn window -> 0 firings!
    active_1 = ToolCall(id="a1", name="bash", arguments={"command": "DISPLAY=:0 xdotool click 1"})
    active_2 = ToolCall(
        id="a2", name="bash", arguments={"command": "gnome-screenshot -f /tmp/s.png"}
    )
    active_3 = ToolCall(
        id="a3", name="eval", arguments={"code": "import pyautogui; pyautogui.click(10, 20)"}
    )
    noop_work = ToolCall(id="nw", name="bash", arguments={"command": "echo working"})
    assert loop_mod._matches_active_scripted_gui_invocation(active_1) is True
    assert loop_mod._matches_active_scripted_gui_invocation(active_2) is True
    assert loop_mod._matches_active_scripted_gui_invocation(active_3) is True

    tr_scatter = loop_mod._RuntimeAdvisoryTracker("Inspect desktop app")
    # Turn 1 active, Turns 2..5 work (4 turns), Turn 6 active, Turn 7 work, Turn 8 active ->
    # At Turn 8 window of last 6 turns is [T3(F), T4(F), T5(F), T6(T), T7(F), T8(T)] -> sum=2 < 3!
    scatter_seq = [
        active_1,
        noop_work,
        noop_work,
        noop_work,
        noop_work,
        active_2,
        noop_work,
        active_3,
    ]
    for c in scatter_seq:
        assert (
            tr_scatter.collect_prompts(
                calls=[c],
                results=[_ok(c.id, c.name)],
                tools=[bash_t, gui_t],
                model=vision_model,
                gui_preserving_batch_hint=False,
            )
            == []
        )

    # 3 active invocations inside 6 turns -> fires ONCE!
    tr_dense = loop_mod._RuntimeAdvisoryTracker("Inspect desktop app")
    dense_seq = [active_1, noop_work, active_2, noop_work, active_3]
    fired_dense: list[str] = []
    for c in dense_seq:
        fired_dense.extend(
            tr_dense.collect_prompts(
                calls=[c],
                results=[_ok(c.id, c.name)],
                tools=[bash_t, gui_t],
                model=vision_model,
                gui_preserving_batch_hint=False,
            )
        )
    assert fired_dense == [loop_mod.SCRIPTED_GUI_LOOP_ADVISORY_PROMPT]

    # 2. P4_GUI_PRESERVING_BATCH: re-arm every 40 GUI turns with >=4 trailing shots (max 3).
    gui_trailing = ToolCall(
        id="gt",
        name="mcp__desktop_actions",
        arguments={"actions": [{"type": "click", "x": 10, "y": 10}, {"type": "screenshot"}]},
    )
    gui_clean = ToolCall(
        id="gc",
        name="mcp__desktop_actions",
        arguments={"actions": [{"type": "click", "x": 10, "y": 10}, {"type": "type", "text": "a"}]},
    )
    tr_batch = loop_mod._RuntimeAdvisoryTracker("Edit app")
    # Fire #1 on initial gui_preserving_batch_hint=True.
    f1 = tr_batch.collect_prompts(
        calls=[gui_trailing],
        results=[_ok("gt", gui_trailing.name)],
        tools=[gui_t],
        model=vision_model,
        gui_preserving_batch_hint=True,
    )
    assert f1 == [loop_mod.GUI_PRESERVING_BATCH_HINT_PROMPT]
    # 45 clean GUI turns without trailing shots -> stays silent!
    for _ in range(45):
        assert (
            tr_batch.collect_prompts(
                calls=[gui_clean],
                results=[_ok("gc", gui_clean.name)],
                tools=[gui_t],
                model=vision_model,
                gui_preserving_batch_hint=True,
            )
            == []
        )
    # 4 trailing-shot GUI turns -> fires #2!
    rearm_2: list[str] = []
    for _ in range(4):
        rearm_2.extend(
            tr_batch.collect_prompts(
                calls=[gui_trailing],
                results=[_ok("gt", gui_trailing.name)],
                tools=[gui_t],
                model=vision_model,
                gui_preserving_batch_hint=True,
            )
        )
    assert rearm_2 == [loop_mod.GUI_PRESERVING_BATCH_HINT_PROMPT]
    # Another 40 trailing-shot turns -> fires #3, then capped at max 3!
    rearm_3: list[str] = []
    for _ in range(85):
        rearm_3.extend(
            tr_batch.collect_prompts(
                calls=[gui_trailing],
                results=[_ok("gt", gui_trailing.name)],
                tools=[gui_t],
                model=vision_model,
                gui_preserving_batch_hint=True,
            )
        )
    assert rearm_3 == [loop_mod.GUI_PRESERVING_BATCH_HINT_PROMPT]
    assert tr_batch.gui_preserving_batch_fires == 3

    # Wave-1 MINOR #1: 4 trailing shots on T5-T8 followed by 36 clean turns -> MUST NOT re-arm
    # on clean T44; re-arms cleanly only when a trailing shot actually occurs at/after T44!
    tr_stale = loop_mod._RuntimeAdvisoryTracker("Edit app cleanly")
    assert tr_stale.collect_prompts(
        calls=[gui_trailing],
        results=[_ok("gt", gui_trailing.name)],
        tools=[gui_t],
        model=vision_model,
        gui_preserving_batch_hint=True,
    ) == [loop_mod.GUI_PRESERVING_BATCH_HINT_PROMPT]
    for _ in range(4):
        assert (
            tr_stale.collect_prompts(
                calls=[gui_trailing],
                results=[_ok("gt", gui_trailing.name)],
                tools=[gui_t],
                model=vision_model,
                gui_preserving_batch_hint=True,
            )
            == []
        )
    # 36 clean GUI turns (total 40 turns since fire #1, 4 trailing shots already banked) -> silent!
    for _ in range(36):
        assert (
            tr_stale.collect_prompts(
                calls=[gui_clean],
                results=[_ok("gc", gui_clean.name)],
                tools=[gui_t],
                model=vision_model,
                gui_preserving_batch_hint=True,
            )
            == []
        )
    assert tr_stale.gui_preserving_batch_fires == 1
    # Next trailing shot at turn 41 (>=40) DOES re-arm cleanly!
    assert tr_stale.collect_prompts(
        calls=[gui_trailing],
        results=[_ok("gt", gui_trailing.name)],
        tools=[gui_t],
        model=vision_model,
        gui_preserving_batch_hint=True,
    ) == [loop_mod.GUI_PRESERVING_BATCH_HINT_PROMPT]
    assert tr_stale.gui_preserving_batch_fires == 2

    # 3. P4_OCR_ADVISORY: re-arms ONCE on explicit apt-get download/pip install after probe!
    tr_ocr = loop_mod._RuntimeAdvisoryTracker("Read booking receipt")
    probe_ocr = ToolCall(
        id="oc1",
        name="eval",
        arguments={"code": "import shutil; print(shutil.which('tesseract')); p='shot.png'"},
    )
    dl_ocr = ToolCall(
        id="oc2",
        name="bash",
        arguments={"command": "apt-get download tesseract-ocr"},
    )
    o1 = tr_ocr.collect_prompts(
        calls=[probe_ocr],
        results=[_ok("oc1", "eval")],
        tools=[read_t, bash_t],
        model=vision_model,
        gui_preserving_batch_hint=False,
    )
    assert o1 == [loop_mod.LOCAL_IMAGE_OCR_ADVISORY_PROMPT]
    o2 = tr_ocr.collect_prompts(
        calls=[dl_ocr],
        results=[_ok("oc2", "bash")],
        tools=[read_t, bash_t],
        model=vision_model,
        gui_preserving_batch_hint=False,
    )
    assert o2 == [loop_mod.LOCAL_IMAGE_OCR_INSTALL_ADVISORY_PROMPT]
    # Never fires a 3rd time!
    assert (
        tr_ocr.collect_prompts(
            calls=[dl_ocr],
            results=[_ok("oc2", "bash")],
            tools=[read_t, bash_t],
            model=vision_model,
            gui_preserving_batch_hint=False,
        )
        == []
    )
    # If Turn 1 already installed OCR, do NOT double-fire the follow-up install reminder.
    tr_ocr_first = loop_mod._RuntimeAdvisoryTracker("Read receipt")
    assert tr_ocr_first.collect_prompts(
        calls=[dl_ocr],
        results=[_ok("oc2", "bash")],
        tools=[read_t, bash_t],
        model=vision_model,
        gui_preserving_batch_hint=False,
    ) == [loop_mod.LOCAL_IMAGE_OCR_ADVISORY_PROMPT]
    assert (
        tr_ocr_first.collect_prompts(
            calls=[dl_ocr],
            results=[_ok("oc2", "bash")],
            tools=[read_t, bash_t],
            model=vision_model,
            gui_preserving_batch_hint=False,
        )
        == []
    )

    # 4. P4_RAPID_POLL_ADVISORY: 45s sleep, pipe formatters (tr/head/awk/sed), passive read keep.
    assert loop_mod.RAPID_POLL_MAX_SLEEP_S == 45.0
    assert (
        loop_mod._is_non_mutating_status_poll_cmd(
            "sleep 35 && tr '\\r' '\\n' < infer.log | tail -13"
        )
        is True
    )
    assert loop_mod._is_non_mutating_status_poll_cmd("sleep 44 && ps -p 123") is True
    assert loop_mod._is_non_mutating_status_poll_cmd("sleep 60 && ps -p 123") is False
    assert loop_mod._is_non_mutating_status_poll_cmd("cat app.py") is False
    # Wave-1 MINOR #2: reject in-place sed mutations (-i / --in-place / bundled short flags)
    # while preserving read-only sed formatting pipelines.
    for mutating_sed in (
        "sed -i 's/a/b/' foo.txt && ls foo.txt",
        "sed -Ei 's/a/b/' foo.txt && tail log",
        "sed -ni 's/a/b/' foo.txt && tail log",
        "sed -ri 's/a/b/' foo.txt && tail log",
        "sed -i.bak 's/a/b/' foo.txt && ls foo.txt",
        "sed --in-place 's/a/b/' foo.txt && ls foo.txt",
        "sed --in-place=.bak 's/a/b/' foo.txt && ls foo.txt",
    ):
        assert loop_mod._is_non_mutating_status_poll_cmd(mutating_sed) is False
    assert loop_mod._is_non_mutating_status_poll_cmd("sed -n '1,20p' log | tail -5") is True
    assert loop_mod._is_non_mutating_status_poll_cmd("sed -e 's/foo/bar/i' log | tail -5") is True

    tr_poll = loop_mod._RuntimeAdvisoryTracker("Monitor training")
    poll_c = ToolCall(
        id="rp",
        name="bash",
        arguments={"command": "sleep 30 && tr '\\r' '\\n' < infer.log | tail -13"},
    )
    read_c = ToolCall(id="rd", name="read", arguments={"path": "infer.log"})
    assert (
        tr_poll.collect_prompts(
            calls=[poll_c],
            results=[_ok("rp", "bash")],
            tools=[read_t, bash_t],
            model=vision_model,
            gui_preserving_batch_hint=False,
            now_s=10.0,
        )
        == []
    )
    # Passive read between polls preserves streak!
    assert (
        tr_poll.collect_prompts(
            calls=[read_c],
            results=[_ok("rd", "read")],
            tools=[read_t, bash_t],
            model=vision_model,
            gui_preserving_batch_hint=False,
            now_s=20.0,
        )
        == []
    )
    assert (
        tr_poll.collect_prompts(
            calls=[poll_c],
            results=[_ok("rp", "bash")],
            tools=[read_t, bash_t],
            model=vision_model,
            gui_preserving_batch_hint=False,
            now_s=30.0,
        )
        == []
    )
    fired_rp = tr_poll.collect_prompts(
        calls=[poll_c],
        results=[_ok("rp", "bash")],
        tools=[read_t, bash_t],
        model=vision_model,
        gui_preserving_batch_hint=False,
        now_s=50.0,
    )
    assert fired_rp == [loop_mod.RAPID_POLL_BACKOFF_ADVISORY_PROMPT]

    # 5. Cumulative GUI wait padding tip (>=300s, ignores drag duration & errored calls,
    #    fires ONCE, and stays 0 when autonomous_checkpoints=False [#5622]).
    wait_drag_call = ToolCall(
        id="wd",
        name="mcp__desktop_actions",
        arguments={
            "actions": [
                {
                    "type": "drag",
                    "from_x": 0,
                    "from_y": 0,
                    "to_x": 100,
                    "to_y": 100,
                    "duration": 200.0,
                },
                {"type": "type", "text": "hello", "interval": 50.0},
                {"type": "wait", "seconds": 150.0},
            ]
        },
    )
    assert loop_mod._gui_actions_explicit_wait_seconds(wait_drag_call) == 150.0
    tr_wait = loop_mod._RuntimeAdvisoryTracker("Long desktop workflow")
    # Errored call does NOT count.
    err_res = ToolResult(
        tool_call_id="wd",
        tool_name="mcp__desktop_actions",
        content=[TextContent(text="err")],
        is_error=True,
    )
    assert (
        tr_wait.collect_prompts(
            calls=[wait_drag_call],
            results=[err_res],
            tools=[gui_t],
            model=vision_model,
            gui_preserving_batch_hint=False,
        )
        == []
    )
    assert tr_wait.cumulative_gui_wait_s == 0.0
    # 150s -> silent; 300s -> fires ONCE; 450s -> silent.
    assert (
        tr_wait.collect_prompts(
            calls=[wait_drag_call],
            results=[_ok("wd", wait_drag_call.name)],
            tools=[gui_t],
            model=vision_model,
            gui_preserving_batch_hint=False,
        )
        == []
    )
    assert tr_wait.collect_prompts(
        calls=[wait_drag_call],
        results=[_ok("wd", wait_drag_call.name)],
        tools=[gui_t],
        model=vision_model,
        gui_preserving_batch_hint=False,
    ) == [loop_mod.GUI_CUMULATIVE_WAIT_ADVISORY_PROMPT]
    assert (
        tr_wait.collect_prompts(
            calls=[wait_drag_call],
            results=[_ok("wd", wait_drag_call.name)],
            tools=[gui_t],
            model=vision_model,
            gui_preserving_batch_hint=False,
        )
        == []
    )

    # Full AgentLoop #5622 isolation proof: fires ONCE when autonomous_checkpoints=True,
    # ZERO times when autonomous_checkpoints=False!
    for autonomous_flag, expect_n in ((True, 1), (False, 0)):
        step = 0

        def _stream(_req: ChatRequest) -> list[Any]:
            nonlocal step
            step += 1
            if step in (1, 2):
                return _tool_turn(
                    [
                        (
                            "mcp__desktop_actions",
                            {"actions": [{"type": "wait", "seconds": 160.0}]},
                            f"w-{step}",
                        )
                    ]
                )
            return _text_turn("Finished.")

        lctx = loop_mod.LoopContext(messages=[], tools=[gui_t])
        async for _ev in loop_mod.AgentLoop().run(
            [Message.user("Run GUI steps")],
            lctx,
            LoopConfig(
                model=vision_model,
                stream_fn=_ForkableCaptureStream(_stream),
                convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
                autonomous_checkpoints=autonomous_flag,
            ),
        ):
            pass
        wait_tips = [
            m
            for m in lctx.messages
            if isinstance(m, Message)
            and m.role == "user"
            and m.text == loop_mod.GUI_CUMULATIVE_WAIT_ADVISORY_PROMPT
        ]
        assert len(wait_tips) == expect_n
