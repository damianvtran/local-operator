"""Abort guards and work-surface gating for Step 2.35 cold contract verification."""

from __future__ import annotations

import asyncio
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


def _make_session(ws: Path, tmp_path: Path, tag: str) -> Session:
    sess = Session(
        model=TEXT_MODEL,
        stream_fn=ForkableBudgetStream(lambda _r: _text_turn("Done.")),
        tools=_make_tools(ws),
        transcript=Transcript(tmp_path / f"t_{tag}"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess.set_completion_verification("auto", strategy="deterministic")
    return sess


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
