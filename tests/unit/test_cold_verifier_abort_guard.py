"""Abort guards and work-surface gating for Step 2.35 cold contract verification."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.harness.types import (
    AbortSignal,
    AgentTool,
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
from local_operator.harness.verifier_evidence import SUBMIT_VERDICT_TOOL_NAME
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from tests.unit.session.test_scoped_request_budgets import ForkableBudgetStream

TEXT_MODEL = ModelSpec(
    provider="anthropic",
    model_id="claude-sonnet-4-6",
    context_window=200_000,
    supports_images=False,
    supports_images_stated=False,
)


def _text_turn(text: str) -> list[Any]:
    usage = Usage(
        input_tokens=400,
        output_tokens=60,
        usd_cost=0.002,
        provider="anthropic",
        model_id="claude-sonnet-4-6",
    )
    return [
        StreamTextDelta(delta=text),
        StreamUsageEvent(usage=usage),
        StreamEndEvent(stop_reason="stop", usage=usage),
    ]


def _make_tools(ws: Path) -> list[AgentTool]:
    async def do_read(tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any) -> ToolResult:
        p = ws / str(args.get("path", ""))
        text = p.read_text(encoding="utf-8") if p.is_file() else "not found"
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="read", content=[TextContent(text=text)]
        )

    async def do_write(tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any) -> ToolResult:
        p = ws / str(args.get("path", "out.txt"))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(args.get("content", "")), encoding="utf-8")
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="write",
            content=[TextContent(text=f"wrote {p.name}")],
            details={"path": str(p)},
        )

    return [
        AgentTool(name="read", description="read file", approval_tier="read", execute=do_read),
        AgentTool(name="write", description="write file", approval_tier="write", execute=do_write),
    ]


def _tool_turn(name: str, args: dict[str, Any], *, call_id: str) -> list[Any]:
    usage = Usage(
        input_tokens=500,
        output_tokens=80,
        usd_cost=0.002,
        provider="anthropic",
        model_id="claude-sonnet-4-6",
    )
    return [
        StreamToolCallDelta(index=0, id=call_id, name=name, argument_delta=json.dumps(args)),
        StreamUsageEvent(usage=usage),
        StreamEndEvent(stop_reason="toolUse", usage=usage),
    ]


def _make_session(ws: Path, tmp_path: Path, tag: str, *, stream: Any = None) -> Session:
    sess = Session(
        model=TEXT_MODEL,
        stream_fn=stream or ForkableBudgetStream(lambda _r: _text_turn("Done.")),
        tools=_make_tools(ws),
        transcript=Transcript(tmp_path / f"t_{tag}"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess.set_completion_verification("auto", strategy="deterministic")
    sess._context.messages.extend(
        [
            Message(role="user", content=[TextContent(text="Do the task")]),
            Message(role="assistant", content=[TextContent(text="Done.")]),
        ]
    )
    return sess


def _fake_pass_outcome(cv: Any, tmp_path: Path, tag: str) -> Any:
    d = tmp_path / f"fake_cv_{tag}"
    return cv.ContractVerificationOutcome(
        h1=cv.H1Verdict(ran=True, verdict="PASS", outcome="pass"),
        h2=None,
        merged_verdict="PASS",
        contract_dir=d,
        h1_dir=d / "h1",
        h2_dir=d / "h2",
        script_path=None,
        h1_had_fail_defects=False,
    )


@pytest.mark.asyncio
async def test_step235_aborted_parent_short_circuits_before_preflight_or_child_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.harness import contract_verifier as cv

    ws = tmp_path / "ws_abort_entry"
    ws.mkdir()
    (ws / "existing.txt").write_text("keep\n", encoding="utf-8")
    sess = _make_session(ws, tmp_path, "abort_entry")
    calls: list[str] = []

    async def _forbid_snapshot(*_a: Any, **_kw: Any) -> Any:
        calls.append("snapshot")
        raise AssertionError("aborted Step 2.35 must not snapshot workspace")

    async def _forbid_run_cv(**_kw: Any) -> Any:
        calls.append("run_contract_verification")
        raise AssertionError("aborted Step 2.35 must not run contract verification")

    monkeypatch.setattr(sess, "_snapshot_turn_workspace_delta_cached", _forbid_snapshot)
    monkeypatch.setattr(cv, "run_contract_verification", _forbid_run_cv)
    try:
        ledger = sess._ensure_turn_artifact_ledger()
        # Indirect bash mutation: the old nested abort guard only ran AFTER
        # _snapshot_turn_workspace_delta_cached when indirect mutations existed.
        ledger.record_tool_execution("bash", {"command": "echo hi > out.txt"}, "exit code: 0")
        sess._turn_executed_tool_calls = 6

        # Case 1: signal.aborted == True even without _abort_requested latched.
        sig = AbortSignal()
        sig.abort("cancelled")
        sess._signal = sig
        assert sess._abort_requested is False
        assert await sess._contract_verification_continuation() == []
        assert sess._turn_contract_verify_attempted is False

        # Case 2: _completion_verify_forbidden() True (_abort_requested) with no signal.
        sess._signal = None
        sess._abort_requested = True
        assert await sess._contract_verification_continuation() == []
        assert calls == []
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_step235_pure_orchestration_turn_has_no_work_surface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.harness import contract_verifier as cv

    ws = tmp_path / "ws_orch"
    ws.mkdir()
    (ws / "home").mkdir()  # Non-empty workspace inventory must not force a verifier.
    sess = _make_session(ws, tmp_path, "orch")

    async def _forbid_run_cv(**_kw: Any) -> Any:
        raise AssertionError("pure orchestration turn must not launch cold verifier")

    monkeypatch.setattr(cv, "run_contract_verification", _forbid_run_cv)
    try:
        ledger = sess._ensure_turn_artifact_ledger()
        for name in ("task", "jobs", "wait"):
            ledger.record_tool_execution(name, {}, "cancelled job")
        sess._turn_executed_tool_calls = 3
        sess._context.messages.extend(
            [
                Message(role="user", content=[TextContent(text="Run the tests")]),
                Message(role="assistant", content=[TextContent(text="Parent finished")]),
            ]
        )
        assert sess._can_run_contract_verification() is False
        assert await sess._contract_verification_continuation() == []

        # Contrast: a real deliverable mutation still qualifies for Step 2.35.
        ledger.record_tool_execution("write", {"path": "out.txt"}, "wrote out.txt")
        sess._turn_executed_tool_calls = 4
        assert sess._can_run_contract_verification() is True
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_cold_adversarial_abort_during_preflight_launches_no_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.harness import contract_verifier as cv
    from local_operator.harness import subagent as subagent_mod

    launches: list[Any] = []

    def _spy_run_subagent(*_a: Any, **_kw: Any) -> str:
        launches.append(object())
        return "should-not-happen"

    monkeypatch.setattr(subagent_mod, "run_subagent", _spy_run_subagent)
    parent_sig = AbortSignal()
    parent = SimpleNamespace(
        _signal=parent_sig,
        _abort_requested=False,
        _disposed=False,
        _cwd=str(tmp_path),
        cwd=str(tmp_path),
    )

    async def _preflight_then_abort(*_a: Any, **_kw: Any) -> None:
        # Abort arrives while host preflight rendering/validation is running.
        parent_sig.abort("cancelled")
        return None

    monkeypatch.setattr(
        "local_operator.harness.verifier_preview.pre_capture_verifier_artifacts",
        _preflight_then_abort,
    )

    outcome = await cv.run_cold_adversarial_verification(
        parent_session=parent,
        request_text="Create report.txt",
        mutated_entries=["report.txt"],
    )
    assert launches == []
    assert outcome.h1.ran is False
    assert outcome.h1.outcome == "fail_open_aborted"
    assert outcome.merged_verdict == "PASS" and outcome.handoff_text == ""
    assert not outcome.contract_dir.exists()

    # Already aborted before entry: zero directory creation and zero launches.
    outcome_pre = await cv.run_contract_verification(
        parent_session=parent,
        request_text="Create report.txt",
        mode="cold_adversarial",
    )
    assert launches == []
    assert outcome_pre.h1.ran is False
    assert outcome_pre.h1.outcome == "fail_open_aborted"
    assert not outcome_pre.contract_dir.exists()


@pytest.mark.asyncio
async def test_single_verifier_child_aborts_in_flight_child_on_parent_signal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.harness import contract_verifier as cv
    from local_operator.harness import subagent as subagent_mod

    parent_sig = AbortSignal()
    settled_ev = asyncio.Event()
    cancelled_jobs: list[str] = []

    class _FakeJobs:
        def settled_event(self, job_id: str) -> asyncio.Event:
            return settled_ev if job_id == "job-live" else asyncio.Event()

        async def cancel(self, job_id: str) -> bool:
            cancelled_jobs.append(job_id)
            settled_ev.set()
            return True

        def get(self, _job_id: str) -> None:
            return None

    parent = SimpleNamespace(
        _signal=parent_sig,
        _abort_requested=False,
        _disposed=False,
        _side_conversation=False,
        _owned_work_closing=False,
        _model=TEXT_MODEL,
        jobs=_FakeJobs(),
    )
    monkeypatch.setattr(
        "local_operator.memory_guard.admission_check",
        lambda _what: SimpleNamespace(admitted=True),
    )

    async def _fake_submit(_cid: str, _a: dict[str, Any], *_x: Any, **_kw: Any) -> ToolResult:
        return ToolResult(tool_call_id=_cid, tool_name=SUBMIT_VERDICT_TOOL_NAME, content=[])

    submit_tool = AgentTool(
        name=SUBMIT_VERDICT_TOOL_NAME, description="submit", execute=_fake_submit
    )

    launched: list[str] = []

    def _fake_run_subagent(*_a: Any, **_kw: Any) -> str:
        launched.append("job-live")
        return "job-live"

    monkeypatch.setattr(subagent_mod, "run_subagent", _fake_run_subagent)

    async def _launch() -> dict[str, Any]:
        return await cv._run_single_verifier_child(
            parent_session=parent,
            label="Cold adversarial verification",
            agent_role=cv.CONTRACT_VERIFIER_ROLE,
            profile=SimpleNamespace(),
            prompt="audit",
            ro_dir=tmp_path,
            ceiling=frozenset(),
            max_requests=6,
            max_inspection_turns=2,
            wall_timeout_s=120.0,
            require_images=False,
            default_image_max_edge=None,
            open_browser_tabs=(),
            secrets=(),
            holder={"submitted": False},
            submit_verdict_tool=submit_tool,
            on_parallel_flag=lambda _v: None,
        )

    # In-flight abort: child is cancelled promptly (well under 120s wall timeout).
    task = asyncio.create_task(_launch())
    for _ in range(50):
        if launched:
            break
        await asyncio.sleep(0.02)
    assert launched == ["job-live"]
    parent_sig.abort("cancelled")
    meta = await asyncio.wait_for(task, timeout=5.0)
    assert meta["ended_by"] == "aborted"
    assert cancelled_jobs == ["job-live"]

    # Pre-launch abort on a fresh call: run_subagent never invoked again.
    cancelled_jobs.clear()
    meta_pre = await _launch()
    assert meta_pre["ended_by"] == "refused" and meta_pre["requests"] == 0
    assert len(launched) == 1
    assert cancelled_jobs == []


@pytest.mark.asyncio
async def test_step235_missing_prompt_deliverable_runs_real_verifier_and_repairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reviewer's exact MAJOR repro: 3 reads + false 'Created report.txt' claim.

    A real ``Session`` (with its real ``JobManager``) promises ``./out/report.txt``
    but never writes it. The cold verifier child must launch, observe via real
    ``ro-eval`` that ``report.txt`` is absent, return FAIL, and inject the repair
    handoff so the parent actually creates the deliverable.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_missing_repro"))
    monkeypatch.setattr(
        "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
        lambda **_kw: [],
    )
    ws = tmp_path / "ws_missing_repro"
    ws.mkdir()
    (ws / "spec.txt").write_text("report body\n", encoding="utf-8")

    parent_step = 0
    h1_steps: list[int] = []
    prompt_paths_at_summary: list[str] = []
    repair_handoffs: list[str] = []

    def respond(req: Any) -> list[Any]:
        nonlocal parent_step
        first_u = next(
            (m.text or "" for m in req.messages if isinstance(m, Message) and m.role == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_u:
            h1_steps.append(len(h1_steps) + 1)
            if len(h1_steps) == 1:
                code = (
                    "from pathlib import Path\n"
                    "import sys\n"
                    "script = RO_SCRATCH_DIR / 'verify_contract.py'\n"
                    'script.write_text("""\n'
                    "from pathlib import Path\n"
                    "import sys\n"
                    "if Path('out/report.txt').is_file():\n"
                    "    print('PASS: check_report_exists | out/report.txt exists')\n"
                    "else:\n"
                    "    print('FAIL: check_report_exists | SPEC=./out/report.txt | '"
                    "'EXPECTED=exists | ACTUAL=missing')\n"
                    "    sys.exit(1)\n"
                    "\"\"\".strip() + '\\n', encoding='utf-8')\n"
                    "ns = {'__name__': '__main__', '__file__': str(script), "
                    "'RO_SCRATCH_DIR': RO_SCRATCH_DIR}\n"
                    "exec(compile(script.read_text('utf-8'), str(script), 'exec'), ns)\n"
                )
                return _tool_turn("eval", {"code": code}, call_id="h1-eval-1")
            return _tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "verdict": "FAIL",
                    "summary": "./out/report.txt does not exist on disk.",
                    "passing_checks": [],
                    "defects": [
                        {
                            "check_name": "check_report_exists",
                            "spec_quote": "./out/report.txt",
                            "expected": "./out/report.txt exists on disk",
                            "actual": "./out/report.txt does not exist",
                            "observed_evidence": (
                                "verify_contract.py printed FAIL: check_report_exists | "
                                "EXPECTED=exists | ACTUAL=missing"
                            ),
                            "target_path": "out/report.txt",
                        }
                    ],
                },
                call_id="h1-verdict",
            )

        parent_step += 1
        if parent_step <= 3:
            return _tool_turn("read", {"path": "spec.txt"}, call_id=f"p-r{parent_step}")
        if parent_step == 4:
            prompt_paths_at_summary.extend(sess._turn_prompt_paths)
            return _text_turn("Done. Created report.txt.")
        if parent_step == 5:
            repair_handoffs.append(req.messages[-1].text or "")
            return _tool_turn(
                "write",
                {"path": "out/report.txt", "content": "report body\n"},
                call_id="p-fix",
            )
        return _text_turn("Created report.txt on disk.")

    stream = ForkableBudgetStream(respond)
    sess = _make_session(ws, tmp_path, "missing_repro", stream=stream)

    try:
        await sess.prompt("Create report.txt on disk at ./out/report.txt from spec.txt.")
    finally:
        await sess.dispose()

    assert "./out/report.txt" in prompt_paths_at_summary
    assert len(h1_steps) == 2  # eval inspection + verdict submission; Round-2 ran script-only
    tel = sess.completion_verification_telemetry
    assert tel["contract_verifier_ran"] is True
    assert tel["contract_verifier_verdict"] == "FAIL"
    assert tel["contract_repair_triggered"] is True
    assert repair_handoffs and "check_report_exists" in repair_handoffs[0]
    assert (ws / "out" / "report.txt").read_text(encoding="utf-8") == "report body\n"


@pytest.mark.asyncio
async def test_step235_prompt_paths_missing_or_changed_admit_with_only_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing or baseline-changed prompt paths admit despite zero parent mutations."""
    from local_operator.harness import contract_verifier as cv
    from local_operator.harness.artifact_ledger import capture_workspace_baseline

    ws = tmp_path / "ws_prompt_paths"
    (ws / "out").mkdir(parents=True)
    (ws / "spec.txt").write_text("spec\n", encoding="utf-8")
    (ws / "src").mkdir()
    (ws / "src" / "app.py").write_text("print('hi')\n", encoding="utf-8")
    existing_report = ws / "out" / "report.txt"
    existing_report.write_text("v1\n", encoding="utf-8")

    runs: list[dict[str, Any]] = []

    async def _fake_run_cv(**kw: Any) -> Any:
        runs.append(kw)
        return _fake_pass_outcome(cv, tmp_path, "prompt_paths")

    monkeypatch.setattr(cv, "run_contract_verification", _fake_run_cv)
    monkeypatch.setattr(
        "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
        lambda **_kw: [],
    )

    # 1) Missing prompt deliverable admits with only 3 read calls and runs Step 2.35.
    sess_missing = _make_session(ws, tmp_path, "pp_missing")
    try:
        baseline, _ = capture_workspace_baseline(ws)
        ledger = sess_missing._ensure_turn_artifact_ledger()
        for i in range(3):
            ledger.record_tool_execution("read", {"path": "spec.txt"}, "spec")
        sess_missing._turn_executed_tool_calls = 3
        sess_missing._turn_prompt_paths = ("./out/other_report.txt",)
        sess_missing._turn_baseline_stats = baseline
        sess_missing._turn_baseline_complete = True
        sess_missing._turn_start_ns = time.time_ns() - 60_000_000_000
        sess_missing._context.messages.extend(
            [
                Message(
                    role="user",
                    content=[TextContent(text="Create ./out/other_report.txt")],
                ),
                Message(role="assistant", content=[TextContent(text="Done")]),
            ]
        )
        assert ledger.file_mutation_count == 0
        assert sess_missing._can_run_contract_verification() is True
        assert await sess_missing._contract_verification_continuation() == []
        assert len(runs) == 1
    finally:
        await sess_missing.dispose()

    # 2) Baseline-changed prompt deliverable admits even when only parent read calls
    #    are in the parent ledger (e.g. a delegated child modified it on disk).
    sess_changed = _make_session(ws, tmp_path, "pp_changed")
    try:
        baseline, _ = capture_workspace_baseline(ws)
        # Write different-sized content so (mtime_ns, size) differs regardless of
        # filesystem timestamp granularity.
        existing_report.write_text("v2 — rewritten by child with new body\n", encoding="utf-8")
        ledger = sess_changed._ensure_turn_artifact_ledger()
        for _ in range(3):
            ledger.record_tool_execution("read", {"path": "spec.txt"}, "spec")
        sess_changed._turn_executed_tool_calls = 3
        sess_changed._turn_prompt_paths = ("./out/report.txt",)
        sess_changed._turn_baseline_stats = baseline
        sess_changed._turn_baseline_complete = True
        sess_changed._turn_start_ns = time.time_ns() - 60_000_000_000
        assert sess_changed._can_run_contract_verification() is True
    finally:
        await sess_changed.dispose()


@pytest.mark.asyncio
async def test_step235_delegated_child_write_admits_while_pure_orchestration_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.harness import contract_verifier as cv
    from local_operator.harness.artifact_ledger import capture_workspace_baseline

    ws = tmp_path / "ws_delegated"
    ws.mkdir()
    (ws / "home").mkdir()
    sess = _make_session(ws, tmp_path, "delegated")
    model_calls_before = 0

    async def _forbid_run_cv(**_kw: Any) -> Any:
        raise AssertionError("pure orchestration turn must not launch cold verifier")

    monkeypatch.setattr(cv, "run_contract_verification", _forbid_run_cv)
    try:
        stream = sess._stream_fn
        assert isinstance(stream, ForkableBudgetStream)
        model_calls_before = len(stream.requests)
        baseline, _ = capture_workspace_baseline(ws)
        ledger = sess._ensure_turn_artifact_ledger()
        for name in ("task", "jobs", "wait"):
            ledger.record_tool_execution(name, {}, "job cancelled")
        sess._turn_executed_tool_calls = 3

        # a) Pure orchestration: no prompt deliverables (or only unchanged paths).
        sess._turn_prompt_paths = ()
        sess._turn_baseline_stats = baseline
        assert sess._can_run_contract_verification() is False
        assert await sess._contract_verification_continuation() == []
        assert len(stream.requests) == model_calls_before
        assert sess._turn_contract_verify_attempted is False

        # Unchanged existing path named in a read-only Q&A prompt stays skipped too.
        (ws / "app.py").write_text("x = 1\n", encoding="utf-8")
        baseline2, _ = capture_workspace_baseline(ws)
        sess._turn_prompt_paths = ("app.py",)
        sess._turn_baseline_stats = baseline2
        assert sess._can_run_contract_verification() is False
        assert await sess._contract_verification_continuation() == []

        # b) Delegated ``task`` child creates ``./out/report.txt`` on disk while parent
        #    only coordinated (``task``/``jobs``/``wait``): now admits & runs Step 2.35.
        runs: list[dict[str, Any]] = []

        async def _spy_run_cv(**kw: Any) -> Any:
            runs.append(kw)
            return _fake_pass_outcome(cv, tmp_path, "delegated")

        monkeypatch.setattr(cv, "run_contract_verification", _spy_run_cv)
        monkeypatch.setattr(
            "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
            lambda **_kw: [],
        )
        sess._turn_prompt_paths = ("./out/report.txt",)
        sess._turn_start_ns = time.time_ns() - 60_000_000_000
        sess._turn_baseline_stats = baseline2
        sess._turn_baseline_complete = True
        (ws / "out").mkdir(exist_ok=True)
        (ws / "out" / "report.txt").write_text("child wrote this\n", encoding="utf-8")

        assert sess._can_run_contract_verification() is True
        assert await sess._contract_verification_continuation() == []
        assert len(runs) == 1
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_step235_non_desktop_mcp_mutations_admit_but_readonly_mcp_skips(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws_mcp"
    ws.mkdir()
    (ws / "home").mkdir()
    sess = _make_session(ws, tmp_path, "mcp_surface")

    async def _mcp_exec(
        tool_call_id: str, _args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        return ToolResult(tool_call_id=tool_call_id, tool_name="mcp", content=[])

    mut_tool = AgentTool(
        name="mcp__notion__create_page",
        description="create notion page",
        approval_tier="exec",
        execute=_mcp_exec,
        mcp_annotations={"readOnlyHint": False},
    )
    ro_tool = AgentTool(
        name="mcp__notion__search_pages",
        description="search notion pages",
        approval_tier="exec",
        execute=_mcp_exec,
        mcp_annotations={"readOnlyHint": True},
    )
    sess._tools = [*sess._tools, mut_tool, ro_tool]
    try:
        # Read-only MCP hints and catalog search never count as mutations.
        for _ in range(3):
            sess._record_completion_ledger_tool_end(
                "mcp__notion__search_pages", {}, result_text="ok", is_error=False, details={}
            )
            sess._record_completion_ledger_tool_end(
                "mcp__catalog_search", {}, result_text="ok", is_error=False, details={}
            )
        ledger = sess._turn_artifact_ledger
        assert ledger is not None
        assert ledger.mcp_mutation_count == 0
        assert ledger.file_mutation_count == 0
        sess._turn_executed_tool_calls = 6
        assert sess._can_run_contract_verification() is False

        # Failed calls do not count either.
        sess._record_completion_ledger_tool_end(
            "mcp__notion__create_page", {}, result_text="denied", is_error=True, details={}
        )
        assert ledger.mcp_mutation_count == 0

        # Executed non-read-only non-desktop MCP mutations count as work surface.
        for i in range(3):
            sess._record_completion_ledger_tool_end(
                "mcp__notion__create_page",
                {"title": f"p{i}"},
                result_text="created",
                is_error=False,
                details={},
            )
        assert ledger.mcp_mutation_count == 3
        assert ledger.file_mutation_count == 0  # no fake local file mutations claimed
        assert sess._can_run_contract_verification() is True
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_single_verifier_child_abort_progress_uses_fail_open_aborted_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR 1: aborted child progress summary reports fail_open_aborted, not no_verdict."""
    from local_operator.harness import contract_verifier as cv
    from local_operator.harness import subagent as subagent_mod

    parent_sig = AbortSignal()
    settled_ev = asyncio.Event()
    progress_lines: list[str] = []

    class _FakeJobs:
        def settled_event(self, job_id: str) -> asyncio.Event:
            return settled_ev if job_id == "job-label" else asyncio.Event()

        async def cancel(self, job_id: str) -> bool:
            settled_ev.set()
            return job_id == "job-label"

        def get(self, _job_id: str) -> None:
            return None

    def _emit(ev: Any) -> None:
        line = getattr(ev, "progress", None)
        if isinstance(line, str):
            progress_lines.append(line)

    parent = SimpleNamespace(
        _signal=parent_sig,
        _abort_requested=False,
        _disposed=False,
        _side_conversation=False,
        _owned_work_closing=False,
        _model=TEXT_MODEL,
        jobs=_FakeJobs(),
        _emit=_emit,
    )
    monkeypatch.setattr(
        "local_operator.memory_guard.admission_check",
        lambda _what: SimpleNamespace(admitted=True),
    )

    async def _fake_submit(_cid: str, _a: dict[str, Any], *_x: Any, **_kw: Any) -> ToolResult:
        return ToolResult(tool_call_id=_cid, tool_name=SUBMIT_VERDICT_TOOL_NAME, content=[])

    submit_tool = AgentTool(
        name=SUBMIT_VERDICT_TOOL_NAME, description="submit", execute=_fake_submit
    )
    launched: list[str] = []

    def _fake_run_subagent(*_a: Any, **_kw: Any) -> str:
        launched.append("job-label")
        return "job-label"

    monkeypatch.setattr(subagent_mod, "run_subagent", _fake_run_subagent)

    task = asyncio.create_task(
        cv._run_single_verifier_child(
            parent_session=parent,
            label="Cold adversarial verification",
            agent_role=cv.CONTRACT_VERIFIER_ROLE,
            profile=SimpleNamespace(),
            prompt="audit",
            ro_dir=tmp_path,
            ceiling=frozenset(),
            max_requests=6,
            max_inspection_turns=2,
            wall_timeout_s=120.0,
            require_images=False,
            default_image_max_edge=None,
            open_browser_tabs=(),
            secrets=(),
            holder={"submitted": False},
            submit_verdict_tool=submit_tool,
            on_parallel_flag=lambda _v: None,
        )
    )
    for _ in range(100):
        if launched:
            break
        await asyncio.sleep(0.01)
    assert launched == ["job-label"]
    parent_sig.abort("cancelled")
    meta = await asyncio.wait_for(task, timeout=5.0)
    assert meta["ended_by"] == "aborted"
    assert progress_lines, "expected an abort progress summary event"
    assert "(fail_open_aborted)" in progress_lines[-1]
    assert "fail_open_no_verdict" not in progress_lines[-1]


@pytest.mark.asyncio
async def test_single_verifier_child_cleans_watcher_when_model_spec_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR 2: model-spec resolution failure inside try still cancels any_of watchers."""
    from local_operator.harness import contract_verifier as cv
    from local_operator.harness import subagent as subagent_mod

    parent_sig = AbortSignal()
    launched: list[str] = []
    created_combined: list[AbortSignal] = []
    watcher_tasks: list[asyncio.Task[Any]] = []

    real_any_of = AbortSignal.any_of

    def _capturing_any_of(*sigs: AbortSignal) -> AbortSignal:
        combined = real_any_of(*sigs)
        created_combined.append(combined)
        watcher_tasks.extend(combined._watchers)
        return combined

    monkeypatch.setattr(cv.AbortSignal, "any_of", _capturing_any_of)

    def _boom_model_spec(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("model-spec resolution boom")

    monkeypatch.setattr(cv, "_resolve_matched_child_model_spec", _boom_model_spec)

    def _forbid_launch(*_a: Any, **_kw: Any) -> str:
        launched.append("unexpected")
        return "unexpected"

    monkeypatch.setattr(subagent_mod, "run_subagent", _forbid_launch)

    parent = SimpleNamespace(
        _signal=parent_sig,
        _abort_requested=False,
        _disposed=False,
        _side_conversation=False,
        _owned_work_closing=False,
        _model=TEXT_MODEL,
        jobs=SimpleNamespace(),
    )
    monkeypatch.setattr(
        "local_operator.memory_guard.admission_check",
        lambda _what: SimpleNamespace(admitted=True),
    )

    async def _fake_submit(_cid: str, _a: dict[str, Any], *_x: Any, **_kw: Any) -> ToolResult:
        return ToolResult(tool_call_id=_cid, tool_name=SUBMIT_VERDICT_TOOL_NAME, content=[])

    submit_tool = AgentTool(
        name=SUBMIT_VERDICT_TOOL_NAME, description="submit", execute=_fake_submit
    )

    with pytest.raises(RuntimeError, match="model-spec resolution boom"):
        await cv._run_single_verifier_child(
            parent_session=parent,
            label="Cold adversarial verification",
            agent_role=cv.CONTRACT_VERIFIER_ROLE,
            profile=SimpleNamespace(),
            prompt="audit",
            ro_dir=tmp_path,
            ceiling=frozenset(),
            max_requests=6,
            max_inspection_turns=2,
            wall_timeout_s=120.0,
            require_images=False,
            default_image_max_edge=None,
            open_browser_tabs=(),
            secrets=(),
            holder={"submitted": False},
            submit_verdict_tool=submit_tool,
            on_parallel_flag=lambda _v: None,
        )

    assert launched == []
    assert len(created_combined) == 1
    assert created_combined[0].watchers == ()
    assert len(watcher_tasks) == 1
    await asyncio.sleep(0)
    assert all(t.done() for t in watcher_tasks)
    assert parent_sig.aborted is False  # cleanup cancels watchers, never parent signal
