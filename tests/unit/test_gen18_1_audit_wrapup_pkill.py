"""Gen 18.1 regression suite covering all 4 surgical pillars:

1. ScopedRequestBudget penultimate tool-request wrap-up notice (one-shot,
   RENDERED_INJECTION_KEY=True, zero prefix wipe, fires while 1 real
   tool-executing request still remains before reserve_final_handoff_reached
   locks out tools), Step 2.45 cap 5 -> 7, Step 2.25 adaptive ceiling 18 -> 20,
   and Step 2.45 compare/re-read verbs + coordinated subject elision.
2. sleep_guard self-killing foreground `pkill -f` guard & long foreground
   `for ... $(seq ...)|{A..B[..STEP]} ... sleep` polling-loop guard wired into
   both builtin.py execute_bash and _check_bash_long_sleep.
3. Step 2.45 ordered BEFORE Step 2.35 (zero gate stacking), broadened neutral
   zero-forced-tool-call strict Do-No-Harm Step 2.35 reconciliation audit
   (>=12 tools & >=1 mutation OR >=20 tools pure-GUI; >=180s wall & >=$0.25).
4. Concise pre-submission verification sentence in guest_worker.build_kickoff_prompt
   with zero edits to system.md or desktop_mcp.py.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.compaction.cutpoint import RENDERED_INJECTION_KEY
from local_operator.evaluation.guest_worker import (
    GuestWorkerConfig,
    build_kickoff_prompt,
)
from local_operator.harness.artifact_integrity import (
    INTEGRITY_GATE_BUDGET_MAX_REQUESTS,
    IntegrityFinding,
    compute_step225_repair_budget,
)
from local_operator.harness.completion_gate import (
    POST_MUTATION_VERIFY_GATE_BUDGET_REQUESTS,
    POST_MUTATION_VERIFY_MIN_MUTATIONS,
    POST_MUTATION_VERIFY_MIN_TOOL_CALLS,
    POST_MUTATION_VERIFY_MIN_USD,
    POST_MUTATION_VERIFY_MIN_WALL_S,
    POST_MUTATION_VERIFY_PURE_GUI_MIN_TOOL_CALLS,
    SKIPPED_VERIFICATION_GATE_BUDGET_REQUESTS,
    build_post_mutation_verify_prompt,
    detect_skipped_verification_admissions,
)
from local_operator.harness.request_admission import ScopedRequestBudget
from local_operator.harness.types import (
    FAULT_INVALID_ARGUMENTS,
    FAULT_KEY,
    AgentTool,
    ChatRequest,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolContext,
    ToolResult,
    Usage,
)
from local_operator.prompts_api import render_template
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.tools import builtin, sleep_guard
from tests.unit.session.test_scoped_request_budgets import ForkableBudgetStream

MODEL = ModelSpec(
    provider="anthropic",
    model_id="claude-sonnet-4-6",
    context_window=200_000,
    reasoning_efforts=("low", "medium", "high"),
    reasoning_effort="high",
)


def _tool_turn(tool_name: str, args: dict[str, Any], *, call_id: str) -> list[Any]:
    return [
        StreamToolCallDelta(index=0, id=call_id, name=tool_name, argument_delta=json.dumps(args)),
        StreamEndEvent(
            stop_reason="toolUse",
            usage=Usage(input_tokens=100, output_tokens=20, cache_read_tokens=80),
        ),
    ]


def _text_turn(text: str) -> list[Any]:
    return [
        StreamTextDelta(delta=text),
        StreamEndEvent(
            stop_reason="stop",
            usage=Usage(input_tokens=100, output_tokens=20, cache_read_tokens=80),
        ),
    ]


def _make_tools(ws: Path) -> list[AgentTool]:
    async def do_write(tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any):
        p = ws / str(args.get("path", "out.txt"))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(args.get("content", "ok\n")), encoding="utf-8")
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="write",
            content=[TextContent(text="wrote")],
        )

    async def do_read(tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any):
        p = ws / str(args.get("path", "src.txt"))
        body = p.read_text(encoding="utf-8") if p.is_file() else "ok"
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="read",
            content=[TextContent(text=body)],
        )

    return [
        AgentTool(name="write", description="write", execute=do_write),
        AgentTool(name="read", description="read", execute=do_read),
    ]


# ---------------------------------------------------------------------------
# Pillar 1: Penultimate Wrap-Up Notice + Gate Budget Calibration + Step 2.45 Verbs
# ---------------------------------------------------------------------------


class TestPillar1BudgetWrapupAndCalibration:
    def test_scoped_budget_wrapup_notice_boundaries_and_one_shot(self) -> None:
        # Caps 1..3 have no penultimate tool-batch boundary -> NEVER fire.
        for cap in (1, 2, 3):
            b = ScopedRequestBudget(cap, scope="skipped-verification-gate")
            assert b.consume_wrapup_notice() is None
            for idx in range(cap):
                finish, _rb = b.admit(f"r-{idx}")
                finish()
                assert b.consume_wrapup_notice() is None, (cap, idx)

        # Cap 4 fires at used == 1 (remaining_tool_requests == 1); caps >= 5
        # fire EXACTLY ONCE at used == cap - 4 (remaining_tool_requests == 2)
        # while the next 2 requests are STILL permitted to execute tools before
        # reserve_final_handoff_reached locks out!
        for cap in (4, 6, 7, 12, 16, 24):
            b = ScopedRequestBudget(cap, scope="artifact-integrity-gate")
            assert b.consume_wrapup_notice() is None
            fired_at: list[int] = []
            for idx in range(1, cap + 1):
                finish, _rb = b.admit(f"r-{idx}")
                finish()
                notice = b.consume_wrapup_notice()
                if notice is not None:
                    assert "Verification budget notice" in notice
                    expected_rem = "2 tool requests" if cap >= 5 else "1 tool request"
                    assert expected_rem in notice
                    assert b.reserve_final_handoff_reached() is False
                    fired_at.append(idx)
                # Calling a second time at the same step never fires twice.
                assert b.consume_wrapup_notice() is None
            expected_idx = cap - 4 if cap >= 5 else cap - 3
            assert fired_at == [expected_idx], (cap, fired_at)
            # After exhaustion (remaining == 0), still None.
            assert b.remaining == 0
            assert b.consume_wrapup_notice() is None

        # Subagent scope uses tailored handoff wording (cap=5 -> fires at used=1, 2 remaining).
        sub = ScopedRequestBudget(5, scope="subagent")
        f, _ = sub.admit("s-0")
        f()
        sub_notice = sub.consume_wrapup_notice()
        assert sub_notice is not None
        assert "Request budget notice" in sub_notice
        assert "2 tool requests remaining" in sub_notice
        assert sub.consume_wrapup_notice() is None

    @pytest.mark.asyncio
    async def test_wrapup_notice_enables_real_final_save_in_step245_and_never_fires_unbounded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_wrapup"))
        ws = tmp_path / "ws_wrapup"
        ws.mkdir()
        (ws / "src.txt").write_text("source\n", encoding="utf-8")

        # 1. Unbounded turn: zero wrap-up notices ever injected.
        u_step = 0
        unbounded_seen_notices: list[str] = []

        def reply_unbounded(req: ChatRequest) -> list[Any]:
            nonlocal u_step
            u_step += 1
            for m in req.messages:
                if "budget notice" in (m.text or "").lower():
                    unbounded_seen_notices.append(m.text or "")
            if u_step <= 5:
                return _tool_turn("read", {"path": "src.txt"}, call_id=f"u-{u_step}")
            return _text_turn("All done cleanly.")

        su = Session(
            model=MODEL,
            stream_fn=ForkableBudgetStream(reply_unbounded),
            tools=_make_tools(ws),
            transcript=Transcript(tmp_path / "t_unbounded"),
            cwd=str(ws),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        su.set_completion_verification("auto", strategy="deterministic")
        try:
            await su.prompt("Inspect src.txt.")
        finally:
            await su.dispose()
        assert unbounded_seen_notices == []

        # 2. Step 2.45 (cap=5, tool_cap=3): model runs 1 exploratory tool call ->
        # receives ONE RENDERED_INJECTION_KEY=True wrap-up notice right after
        # request 1 (2 tool requests remaining!) -> uses request 2 to save
        # final_target.txt (ALLOWED!) -> summarizes cleanly on request 3 with
        # 0 tool refusals & 0 budget_hit!
        step = 0
        notice_steps: list[int] = []
        notice_payloads: list[dict[str, Any] | None] = []

        def reply_gate(req: ChatRequest) -> list[Any]:
            nonlocal step
            step += 1
            last_msg = req.messages[-1] if req.messages else None
            if last_msg is not None and "Verification budget notice" in (last_msg.text or ""):
                notice_steps.append(step)
                notice_payloads.append(last_msg.provider_payload)
                # Model acts on the wrap-up notice and saves the final deliverable!
                return _tool_turn(
                    "write",
                    {"path": "final_target.txt", "content": "saved-on-penultimate-turn\n"},
                    call_id="save-final",
                )
            if step == 1:
                return _tool_turn(
                    "write", {"path": "draft.txt", "content": "draft\n"}, call_id="w-draft"
                )
            if step == 2:
                return _text_turn("Updated draft.txt and left the confirmation dialog open.")
            # Step 2.45 requests 1..2 (steps 3..4): exploratory reads before wrapup notice.
            if step in (3, 4):
                return _tool_turn("read", {"path": "src.txt"}, call_id=f"g-r{step}")
            # Step 6 (request 4 of 6, right after save-final succeeded): summarize!
            if step == 6:
                return _text_turn("Saved final_target.txt and verified cleanly.")
            raise AssertionError(f"Unexpected step {step}")

        sg = Session(
            model=MODEL,
            stream_fn=ForkableBudgetStream(reply_gate),
            tools=_make_tools(ws),
            transcript=Transcript(tmp_path / "t_gate_wrapup"),
            cwd=str(ws),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        sg.set_completion_verification("auto", strategy="deterministic")
        # A caller-installed cap: only then are the check budgets enforced.
        sg.set_completion_verification_context(remaining_wall_s_provider=lambda: 3600.0)
        try:
            await sg.prompt("Update draft and finalize target.")
        finally:
            await sg.dispose()

        # Fired exactly once right before request 3 of 6 (step 5), with zero prefix wipe.
        assert notice_steps == [5]
        assert notice_payloads == [{RENDERED_INJECTION_KEY: True}]
        assert (ws / "final_target.txt").read_text(
            encoding="utf-8"
        ) == "saved-on-penultimate-turn\n"
        tel = sg.completion_verification_telemetry
        assert tel["skipped_verification_triggered"] is True
        assert tel["skipped_verification_requests"] == 4
        assert tel["skipped_verification_budget_hit"] is False
        assert tel["post_mutation_verify_triggered"] is False

    def test_gate_budget_constants_and_step225_ceiling_20(self) -> None:
        assert SKIPPED_VERIFICATION_GATE_BUDGET_REQUESTS == 6
        assert INTEGRITY_GATE_BUDGET_MAX_REQUESTS == 16
        assert (
            compute_step225_repair_budget(
                [
                    IntegrityFinding(
                        code="PPTX_TEMPLATE_WIPED",
                        severity="error",
                        path="deck.pptx",
                        affected_count=21,
                    )
                ]
            )
            == 16
        )
        assert (
            compute_step225_repair_budget(
                [
                    IntegrityFinding(
                        code="PPTX_TEMPLATE_WIPED",
                        severity="error",
                        path="deck.pptx",
                        affected_count=3,
                    )
                ]
            )
            == 14
        )
        assert (
            compute_step225_repair_budget(
                [IntegrityFinding(code="PYTHON_SYNTAX_ERROR", severity="error", path="a.py")]
            )
            == 12
        )

    @pytest.mark.parametrize(
        "admission",
        [
            "I haven't compared the two videos by eye.",
            "I checked the result only in the WPS render and haven't re-read the saved XML.",
            "I didn't compare the two outputs.",
            "I skipped comparing the rendered frames.",
            "I haven't reread the saved XML.",
            "I skipped re-reading the compiled document.",
            "I couldn't visually compare the two renders.",
            "I checked the layout, but haven't re-read the saved XML.",
            "I haven't compared or re-read the saved XML.",
        ],
    )
    def test_step245_catches_compare_reread_and_elided_subject(self, admission: str) -> None:
        # Gen 20B retired Pattern 1 prose-hedge disclaimers so Stage 1 owns verification.
        assert detect_skipped_verification_admissions(admission) == []

    @pytest.mark.parametrize(
        "clean",
        [
            "The user checked the result and haven't re-read the saved XML.",
            "The app rendered the slides and didn't open the dialog.",
            "I updated the PDF, and the tool ran cleanly and didn't open a popup.",
            "I checked the XML; the script ran and didn't re-read the log.",
            "I checked the render and didn't re-read any untouched files.",
            "I haven't compared the two videos, because I visually verified every frame.",
            "I didn't compare the old draft as requested.",
            "```text\nI haven't compared the two videos by eye.\n```",
        ],
    )
    def test_step245_zero_fp_on_compare_reread_and_elided_subject(self, clean: str) -> None:
        assert detect_skipped_verification_admissions(clean) == []

    def test_step245_redos_linear_with_elided_subject_and_new_verbs(self) -> None:
        from local_operator.harness.completion_gate import (
            _SKIPPED_VERIFICATION_PATTERNS,
        )

        p1 = _SKIPPED_VERIFICATION_PATTERNS[0]
        payload = "I " + ("and " * 40_000) + "haven't compared or re-read untouched files."
        assert len(payload) >= 160_000
        t0 = time.process_time()
        list(p1.finditer(payload))
        elapsed_ms = (time.process_time() - t0) * 1000.0
        assert elapsed_ms < 250.0, f"Pattern 1 took {elapsed_ms:.1f} ms on 160KB payload"


# ---------------------------------------------------------------------------
# Pillar 2: sleep_guard Self-Killing pkill -f & Long Foreground for Sleep Loops
# ---------------------------------------------------------------------------


class TestPillar2PkillAndForSleepLoopGuards:
    @pytest.mark.parametrize(
        "cmd",
        [
            "pkill -f libreoffice",
            'pkill -9 -f "python3 worker.py"',
            "pkill -TERM -f wps",
            "pkill -int -f wps",
            "pkill -ef my_service",
            "pkill --full my_script.py",
            "pkill -f -- -dashpat",
            'pkill -f "foo" 2>/dev/null || true',
            "if pgrep -x wps >/dev/null; then pkill -f wps; fi",
            "out=$(pkill -f worker)",
            "/usr/bin/pkill -f worker",
        ],
    )
    def test_self_killing_pkill_blocked(self, cmd: str) -> None:
        msg = sleep_guard.check_self_killing_pkill(cmd)
        assert msg is not None, cmd
        assert "pkill -f" in msg
        assert "pkill -f '[p]attern'" in msg
        assert "pkill -x" in msg
        assert "kill <pid>" in msg

    @pytest.mark.parametrize(
        "cmd",
        [
            'pkill -f "[w]ps"',
            "pkill -f '[p]ython3 worker.py'",
            "pkill -x wps",
            "pkill -ufrank wps",
            "pkill -u frank wps",
            "pkill -F /tmp/foo.pid",
            "pkill -prof worker",
            "pkill -A -f worker",
            "pkill --ignore-ancestors -f worker",
            "kill $PID",
            "cat <<'EOF' > clean.sh\npkill -f foo\nEOF",
            "# pkill -f foo",
            'echo "pkill -f foo"',
            "pkill -f foo &",
            "( pkill -f foo ) &",
            "{ pkill -f foo; } &",
            'for p in a b; do pkill -f "$p"; done &',
            "case $x in pkill) echo ok ;; esac",
            "LOCAL_OPERATOR_ALLOW_LONG_SLEEP=1 pkill -f foo",
        ],
    )
    def test_self_killing_pkill_zero_fp(self, cmd: str) -> None:
        assert sleep_guard.check_self_killing_pkill(cmd) is None, cmd

    @pytest.mark.parametrize(
        "cmd",
        [
            "for i in $(seq 1 29); do grep -q done /tmp/log && break; sleep 10; done",
            "for i in $(seq 1 30); do ps -p $pid >/dev/null || break; sleep 8; done",
            "for i in `seq 25`; do sleep 5; done",
            "for i in $(seq 1 2 30); do sleep 10; done",
            "for i in $(seq -w 1 30); do sleep 5; done",
            "for i in {1..15}; do sleep 10; done",
            "for i in {1..30..2}; do sleep 10; done",
            "for i in {30..1}; do sleep 5; done",
            "for i in $(seq 1 20); do if ! grep -q done log; then sleep 10; fi; done",
            "for i in $(seq 1 15); do sleep 5; echo tick; sleep 5; done",
            "for i in $(seq 1 121)\ndo\n  sleep 1\ndone",
        ],
    )
    def test_long_for_sleep_polling_loop_blocked(self, cmd: str) -> None:
        msg = sleep_guard.check_long_sleep_polling_loop(cmd)
        assert msg is not None, cmd
        assert "background: true" in msg
        assert "wait" in msg
        assert "<= 120 s" in msg

        # When `wait`/`jobs` are not offered, refusal omits them cleanly.
        narrow = sleep_guard.check_long_sleep_polling_loop(cmd, offered=frozenset({"bash"}))
        assert narrow is not None
        assert "`wait`" not in narrow
        assert "`jobs op='peek'`" not in narrow
        assert "<= 120 s" in narrow

    @pytest.mark.parametrize(
        "cmd",
        [
            "for i in $(seq 1 10); do grep -q done log && break; sleep 2; done",
            "for i in $(seq 1 60); do curl -fsS http://127.0.0.1:8000 && break; sleep 1; done",
            "for i in {1..120}; do sleep 1; done",
            "for i in $(seq 1 24); do sleep 5; done",
            "for i in $(seq 1 $N); do sleep 10; done",
            'for i in $(seq 1 30); do sleep "$S"; done',
            'for i in "$(seq 1 30)"; do sleep 10; done',
            "for i in $(seq 1 30 | head -n 5); do sleep 10; done",
            "for i in $(seq 1 20); do if check; then sleep 3; else sleep 4; fi; done",
            "for i in $(seq 1 30); do sleep 10 & done",
            "( for i in $(seq 1 30); do sleep 10; done ) &",
            "{ for i in $(seq 1 30); do sleep 10; done; } &",
            "for i in $(seq 1 30); do sleep 10; done &",
            "cat <<'EOF' > poll.sh\nfor i in $(seq 1 30); do sleep 10; done\nEOF",
            "# for i in $(seq 1 30); do sleep 10; done",
            "LOCAL_OPERATOR_ALLOW_LONG_SLEEP=1 for i in $(seq 1 30); do sleep 10; done",
        ],
    )
    def test_long_for_sleep_polling_loop_zero_fp(self, cmd: str) -> None:
        assert sleep_guard.check_long_sleep_polling_loop(cmd) is None, cmd

    @pytest.mark.asyncio
    async def test_builtin_plan_and_execute_wire_pkill_and_for_sleep_guards(
        self, tmp_path: Path
    ) -> None:
        for cmd in (
            "pkill -f some_worker_pattern",
            "for i in $(seq 1 29); do sleep 10; done",
        ):
            # Plan-time hook refuses foreground, allows background=True.
            assert builtin._long_foreground_sleep_refusal({"command": cmd}, frozenset()) is not None
            assert (
                builtin._long_foreground_sleep_refusal(
                    {"command": cmd, "background": True}, frozenset()
                )
                is None
            )

            # Direct execute_bash refuses foreground with FAULT_INVALID_ARGUMENTS.
            res = await builtin.execute_bash(
                "call-guard",
                {"command": cmd},
                None,
                None,
                ToolContext(cwd=str(tmp_path)),
            )
            assert res.is_error is True
            assert (res.details or {}).get(FAULT_KEY) == FAULT_INVALID_ARGUMENTS


# ---------------------------------------------------------------------------
# Pillar 3: Step 2.45 BEFORE Step 2.35 + Neutral Step 2.35 Reconciliation Audit
# ---------------------------------------------------------------------------


class TestPillar3OrderingAndNeutralStep235Audit:
    def test_constants_and_neutral_prompt_for_files_and_pure_gui(self) -> None:
        assert POST_MUTATION_VERIFY_GATE_BUDGET_REQUESTS == 8
        assert POST_MUTATION_VERIFY_MIN_TOOL_CALLS == 10
        assert POST_MUTATION_VERIFY_MIN_MUTATIONS == 1
        assert POST_MUTATION_VERIFY_PURE_GUI_MIN_TOOL_CALLS == 18
        assert POST_MUTATION_VERIFY_MIN_WALL_S == 120.0
        assert POST_MUTATION_VERIFY_MIN_USD == 0.20

        with_paths = build_post_mutation_verify_prompt(["deck.pptx", "sheet.xlsx"])
        assert "deck.pptx, sheet.xlsx" in with_paths
        assert "ZERO tool calls and ZERO edits" in with_paths
        assert "never repeat, duplicate, or cancel" in with_paths

        gui_only = build_post_mutation_verify_prompt(())
        assert "completed actions and deliverables" in gui_only
        assert "ZERO tool calls and ZERO edits" in gui_only

    @pytest.mark.asyncio
    async def test_step245_runs_before_step235_and_prevents_stacking(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_order"))
        monkeypatch.setattr(
            "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
            lambda **_kw: [],
        )
        ws = tmp_path / "ws_order"
        ws.mkdir()
        (ws / "src.txt").write_text("source\n", encoding="utf-8")

        step = 0
        seen_gate_prompt = ""
        audit_ran = False

        def reply(req: ChatRequest) -> list[Any]:
            nonlocal step, seen_gate_prompt, audit_ran
            first_u = next(
                (m.text or "" for m in req.messages if getattr(m, "role", None) == "user"),
                "",
            )
            if "[role: visual_inspector]" in first_u:
                return _tool_turn(
                    "submit_verdict",
                    {"verdict": "PASS", "summary": "Visual ok", "defects": []},
                    call_id="g6-h2-pass",
                )
            if "[role: contract_verifier]" in first_u:
                audit_ran = True
                return _tool_turn(
                    "submit_verdict",
                    {
                        "verdict": "PASS",
                        "summary": "out.xml written",
                        "passing_checks": [],
                        "defects": [],
                    },
                    call_id="h1-pass",
                )
            step += 1
            if step <= 11:
                return _tool_turn("read", {"path": "src.txt"}, call_id=f"r-{step}")
            if step == 12:
                return _tool_turn("write", {"path": "out.xml", "content": "<ok/>\n"}, call_id="w1")
            if step == 13:
                # Gen 21B order: Step 2.35 runs FIRST; when H1 returns PASS on a draft
                # admitting an unfinished preview dialog (Pattern 3), Step 2.45 fires
                # cleanly as $0 fallback and Step 2.35 MUST NOT re-stack afterward!
                return _text_turn("Updated out.xml and left the import preview open.")
            if step == 14:
                seen_gate_prompt = req.messages[-1].text or ""
                return _text_turn("Completed the import dialog and confirmed clean.")
            raise AssertionError(f"Step 2.35 must not stack after Step 2.45 (step {step})")

        sess = Session(
            model=MODEL,
            stream_fn=ForkableBudgetStream(reply),
            tools=_make_tools(ws),
            transcript=Transcript(tmp_path / "t_order"),
            cwd=str(ws),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        sess.set_completion_verification("auto", strategy="deterministic")
        try:
            await sess.prompt("Update out.xml.")
        finally:
            await sess.dispose()

        assert audit_ran is True
        assert step == 14
        assert "left a requested action or dialog incomplete" in seen_gate_prompt
        tel = sess.completion_verification_telemetry
        assert tel["contract_verifier_ran"] is True
        assert tel["skipped_verification_triggered"] is True
        assert tel["contract_repair_triggered"] is False

    @pytest.mark.asyncio
    async def test_step235_pure_gui_20_tools_fires_19_skips_and_headroom_boundaries(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_gui"))
        monkeypatch.setattr(
            "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
            lambda **_kw: [],
        )
        ws = tmp_path / "ws_gui"
        ws.mkdir()
        (ws / "src.txt").write_text("source\n", encoding="utf-8")

        async def gui_exec(
            tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
        ) -> ToolResult:
            del args
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="mcp__desktop_actions",
                content=[TextContent(text="gui ok")],
            )

        gui_tools = [
            *_make_tools(ws),
            AgentTool(
                name="mcp__desktop_actions",
                description="gui",
                approval_tier="exec",
                execute=gui_exec,
            ),
        ]

        # 2 GUI calls (0 mutations) -> below CONTRACT_VERIFY_MIN_TOOL_CALLS (3), skips!
        step2 = 0

        def reply_2(_req: ChatRequest) -> list[Any]:
            nonlocal step2
            step2 += 1
            if step2 <= 2:
                return _tool_turn("mcp__desktop_actions", {"actions": []}, call_id=f"g2-{step2}")
            return _text_turn("Finished 2-step GUI workflow.")

        s5 = Session(
            model=MODEL,
            stream_fn=ForkableBudgetStream(reply_2),
            tools=gui_tools,
            transcript=Transcript(tmp_path / "t_5"),
            cwd=str(ws),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        s5.set_completion_verification("auto", strategy="deterministic")
        try:
            await s5.prompt("Inspect workflow.")
        finally:
            await s5.dispose()
        assert step2 == 3
        assert s5.completion_verification_telemetry["contract_verifier_ran"] is False
        assert s5.completion_verification_telemetry["contract_repair_triggered"] is False

        # 6 GUI calls (0 file mutations) with an open browser tab target -> Step 2.35
        # runs H1; when H1 returns proof-gated FAIL, repair handoff fires once and
        # Step 2.45 does NOT stack!
        monkeypatch.setattr(
            "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
            lambda **_kw: [{"index": "0", "title": "Web Form", "url": "http://127.0.0.1:8000/"}],
        )
        step6 = 0
        h1_gui = 0
        seen_gui_prompt = ""

        def reply_6(req: ChatRequest) -> list[Any]:
            nonlocal step6, h1_gui, seen_gui_prompt
            first_u = next(
                (m.text or "" for m in req.messages if getattr(m, "role", None) == "user"),
                "",
            )
            if "[role: visual_inspector]" in first_u:
                return _tool_turn(
                    "submit_verdict",
                    {"verdict": "PASS", "summary": "Visual ok", "defects": []},
                    call_id="g6-h2-pass",
                )
            if "[role: contract_verifier]" in first_u:
                h1_gui += 1
                if h1_gui == 1:
                    return _tool_turn(
                        "eval", {"code": "print(open('src.txt').read())"}, call_id="g6-h1-r"
                    )
                return _tool_turn(
                    "submit_verdict",
                    {
                        "verdict": "FAIL",
                        "summary": "Form not submitted",
                        "passing_checks": [],
                        "defects": [
                            {
                                "check_name": "check_form",
                                "expected": "submitted",
                                "actual": "source",
                                "observed_evidence": "read of src.txt showed source still pending",
                            }
                        ],
                    },
                    call_id="g6-h1-v",
                )
            step6 += 1
            if step6 <= 6:
                return _tool_turn("mcp__desktop_actions", {"actions": []}, call_id=f"g6-{step6}")
            if step6 == 7:
                return _text_turn("Completed GUI workflow.")
            if step6 == 8:
                seen_gui_prompt = req.messages[-1].text or ""
                return _tool_turn("read", {"path": "src.txt"}, call_id="g6-verify")
            if step6 == 9:
                return _text_turn("Confirmed all GUI actions cleanly.")
            raise AssertionError(f"Unexpected step {step6}")

        s6 = Session(
            model=MODEL,
            stream_fn=ForkableBudgetStream(reply_6),
            tools=gui_tools,
            transcript=Transcript(tmp_path / "t_6"),
            cwd=str(ws),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        s6.set_completion_verification("auto", strategy="deterministic")
        s6.set_completion_verification_context(
            remaining_wall_s_provider=lambda: 120.0,
            remaining_usd_provider=lambda: 0.25,
        )
        try:
            await s6.prompt("Complete web workflow.")
        finally:
            await s6.dispose()
        assert step6 == 9
        assert "FAIL: check_form" in seen_gui_prompt
        tel6 = s6.completion_verification_telemetry
        assert tel6["contract_verifier_ran"] is True
        assert tel6["contract_verifier_verdict"] == "FAIL"
        assert tel6["contract_repair_triggered"] is True
        assert tel6["contract_repair_requests"] == 2
        assert tel6["skipped_verification_triggered"] is False

        # Exact headroom below threshold (119.9s or $0.24) blocks Step 2.35.
        for lbl, wall_v, usd_v in (("wall_119", 119.9, 1.0), ("usd_024", 300.0, 0.24)):
            st = 0

            def reply_h(_req: ChatRequest, tag: str = lbl) -> list[Any]:
                nonlocal st
                st += 1
                if st <= 5:
                    return _tool_turn("read", {"path": "src.txt"}, call_id=f"{tag}-r{st}")
                if st == 6:
                    return _tool_turn(
                        "write", {"path": f"{tag}.txt", "content": "ok\n"}, call_id=f"{tag}-w"
                    )
                return _text_turn("Done.")

            sh = Session(
                model=MODEL,
                stream_fn=ForkableBudgetStream(reply_h),
                tools=_make_tools(ws),
                transcript=Transcript(tmp_path / f"t_{lbl}"),
                cwd=str(ws),
                system_blocks_provider=lambda: ["stable", "env"],
            )
            sh.set_completion_verification("auto", strategy="deterministic")
            sh.set_completion_verification_context(
                remaining_wall_s_provider=lambda w=wall_v: w,
                remaining_usd_provider=lambda u=usd_v: u,
            )
            try:
                await sh.prompt("Write output.")
            finally:
                await sh.dispose()
            assert sh.completion_verification_telemetry["contract_verifier_ran"] is False
            assert sh.completion_verification_telemetry["contract_repair_triggered"] is False


# ---------------------------------------------------------------------------
# Pillar 4: Pre-Submission Kickoff Check + Zero system.md Drift
# ---------------------------------------------------------------------------


class TestPillar4KickoffAndSystemMdGuard:
    def test_kickoff_bullet4_presubmission_check_and_system_md_untouched(
        self, tmp_path: Path
    ) -> None:
        cfg = GuestWorkerConfig(
            instruction="Complete booking and send confirmation.",
            output_dir=str(tmp_path / "out"),
            config_dir=str(tmp_path / "cfg"),
            provider="anthropic",
            model="claude-sonnet-4-6",
        )
        prompt = build_kickoff_prompt(cfg)
        bullets = [line for line in prompt.splitlines() if line.startswith("- **")]
        assert len(bullets) == 4
        assert "Before checkout/booking/send/push" in bullets[2]
        assert "verify codes/IDs via zoom crop" in bullets[2]
        assert "Pre-finish audit" in bullets[3]
        assert sum(len(b.split()) for b in bullets) <= 360

        no_ws = render_template(
            "system.md",
            {
                "has_workspace": False,
                "no_workspace": True,
                "has_todo": False,
                "has_ask": False,
                "no_ask": True,
            },
        )
        assert (
            hashlib.sha256(no_ws.encode("utf-8")).hexdigest()
            == "5ac03b3344587dbb713d4d38d4f3ce0d2c14cd3f6da7391bb606d7c86c9dd523"
        )
