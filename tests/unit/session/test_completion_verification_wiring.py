"""Targeted unit & real-Session integration tests for Gen 9 PR 3 completion verification.

Covers:
1. ``should_verify_completion`` trigger gate (off / auto / on, budgets, caveats, mutations, clean).
2. ``is_visual_unmet_finding`` visual-only defect gating (ignoring visual keywords inside MET rows).
3. Real ``Session._guardrail_continuations`` ordering (``_todo_continuation`` before verification),
   1/turn hard latch, single ``AgentEndEvent``, ``ExecutionArtifactLedger`` delta & manifest,
   ``PASS`` / ``INCONCLUSIVE`` / ``FAIL`` handling, ``ScopedRequestBudget(18)`` bounding & cleanup,
   visual-only ``completion_screenshot_provider`` attachment, and repair ``cache_read_share``.
4. ``lop exec`` CLI flags (``--verify`` / ``--no-verify``), background worker argv forwarding,
   workspace vs no-workspace defaults, and TUI/SDK default ``"off"``.
5. ``automation_pipeline`` hard invariance: ``no_workspace=True`` + ``completion_verification=off``
   -> ``auxiliary_usage == 0``, exact 1:1 ``turn_end == wire_receipt``, zero filesystem scans.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from local_operator import cli, exec_mode, exec_startup, exec_worker, sdk
from local_operator.harness.artifact_ledger import ExecutionArtifactLedger
from local_operator.harness.types import (
    AgentEndEvent,
    AgentTool,
    ChatRequest,
    ImageContent,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolResult,
    TurnEndEvent,
    Usage,
)
from local_operator.harness.verifier import (
    COMPLETION_REPAIR_MAX_REQUESTS,
    CRITIC_V2_LIMITS,
    MANIFEST_BEGIN,
    VERDICT_CHALLENGE_HEAD,
    compute_cache_read_share,
    is_visual_unmet_finding,
    should_verify_completion,
    summarize_verdict_findings,
)
from local_operator.session.session import Session
from local_operator.session.spec import ApprovalPolicy, SessionSpec
from local_operator.session.transcript import Transcript
from local_operator.tools.builtin import TODO_STORE, build_todo_tool
from tests.unit.session.test_launch_subagent import MODEL
from tests.unit.session.test_verify_completion import TreeStream
from tests.unit.session.test_verify_completion import config_dir as _config_dir
from tests.unit.session.test_verify_completion import (
    first_user_text,
    is_verifier,
    text_turn,
    tool_turn,
)

config_dir = _config_dir


@pytest.fixture(autouse=True)
def _clean_todo_store() -> Any:
    """Keep process-wide ``TODO_STORE`` isolated from other session tests on the same worker."""
    TODO_STORE.clear()
    yield
    TODO_STORE.clear()


def _make_session(
    sess_dir: Path,
    stream: TreeStream,
    *,
    tools: list[AgentTool],
    cwd: Path,
) -> Session:
    return Session(
        model=MODEL,
        stream_fn=stream,
        tools=tools,
        transcript=Transcript(sess_dir),
        cwd=str(cwd),
        system_blocks_provider=lambda: ["stable"],
    )


def _png_bytes(
    width: int = 32, height: int = 24, color: tuple[int, int, int] = (20, 40, 80)
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _usage_text_turn(
    text: str,
    *,
    provider: str = "anthropic",
    input_tokens: int = 100,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    output_tokens: int = 25,
) -> list[Any]:
    return [
        StreamTextDelta(delta=text),
        StreamEndEvent(
            stop_reason="stop",
            usage=Usage(
                provider=provider,
                input_tokens=input_tokens,
                cache_read_tokens=cache_read_tokens,
                cache_write_tokens=cache_write_tokens,
                output_tokens=output_tokens,
            ),
        ),
    ]


def _usage_tool_turn(
    name: str,
    args: dict[str, Any],
    *,
    call_id: str,
    provider: str = "anthropic",
    input_tokens: int = 100,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    output_tokens: int = 25,
) -> list[Any]:
    return [
        StreamToolCallDelta(index=0, id=call_id, name=name),
        StreamToolCallDelta(index=0, argument_delta=json.dumps(args)),
        StreamEndEvent(
            stop_reason="toolUse",
            usage=Usage(
                provider=provider,
                input_tokens=input_tokens,
                cache_read_tokens=cache_read_tokens,
                cache_write_tokens=cache_write_tokens,
                output_tokens=output_tokens,
            ),
        ),
    ]


def _make_workspace_tools(cwd: Path) -> list[AgentTool]:
    """Minimal real write + read + todo tools scoped to ``cwd`` for Session tests."""

    async def write_exec(
        tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
    ) -> ToolResult:
        rel = str(args.get("path") or "out.txt")
        content = str(args.get("content") or "")
        target = cwd / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="write",
            content=[TextContent(text=f"wrote {rel}")],
            details={"path": str(target)},
        )

    async def read_exec(
        tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
    ) -> ToolResult:
        rel = str(args.get("path") or "")
        target = cwd / rel
        text = target.read_text(encoding="utf-8") if target.is_file() else "(missing)"
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="read",
            content=[TextContent(text=text)],
            details={"path": str(target)},
        )

    return [
        AgentTool(
            name="write",
            label="Write",
            description="Write a file in the workspace.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
            approval_tier="read",
            execute=write_exec,
        ),
        AgentTool(
            name="read",
            label="Read",
            description="Read a file in the workspace.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            approval_tier="read",
            execute=read_exec,
        ),
        build_todo_tool(),
    ]


class _ScopedTreeStream(TreeStream):
    """TreeStream extended with ``install_scoped_request_budget`` for real budget checks."""

    def __init__(self, reply: Any, *, root: "TreeStream | None" = None) -> None:
        super().__init__(reply, root=root)
        self._scoped_request_budgets: list[Any] = []

    def fork(self, _name: str) -> "_ScopedTreeStream":
        child = _ScopedTreeStream(self.reply, root=self.root)
        child._scoped_request_budgets = list(self._scoped_request_budgets)
        return child

    def install_scoped_request_budget(self, budget: Any):
        self._scoped_request_budgets.append(budget)
        active = True

        def uninstall() -> None:
            nonlocal active
            if active:
                active = False
                if budget in self._scoped_request_budgets:
                    self._scoped_request_budgets.remove(budget)

        return uninstall

    def __call__(self, request: ChatRequest, signal: Any):
        import asyncio
        from types import SimpleNamespace

        finishes: list[Any] = []
        rollbacks: list[Any] = []
        try:
            for budget in tuple(self._scoped_request_budgets):
                finish, rollback = budget.admit(f"req-{len(self.root.rows)}")
                finishes.append(finish)
                rollbacks.append(rollback)
        except Exception:
            for rb in reversed(rollbacks):
                rb()
            raise

        root = self.root
        root.requests.append(request)
        root.by_job.setdefault(self.job_id, []).append(request)
        events = self.reply(request)
        stream = self

        async def wrapped():
            last_usage: Usage | None = None
            try:
                for event in events:
                    if isinstance(event, float):
                        await asyncio.sleep(event)
                        continue
                    if isinstance(event, StreamEndEvent) and event.usage is not None:
                        last_usage = event.usage
                    yield event
            finally:
                for fin in finishes:
                    fin()
                row = SimpleNamespace(
                    request_id=f"r{len(root.rows)}",
                    job_id=stream.job_id,
                    actor_role=stream.actor_role,
                    usage=last_usage,
                    status="ok",
                    duration_s=0.01,
                    cache_read_tokens=last_usage.cache_read_tokens if last_usage else 0,
                    input_tokens=last_usage.input_tokens if last_usage else 0,
                )
                root.rows.append(row)
                for observer in list(root.observers):
                    observer(row)

        return wrapped()


# ---------------------------------------------------------------------------
# 1. Pure trigger-gate, visual-defect, summary & cache-share unit tests
# ---------------------------------------------------------------------------


def test_should_verify_completion_covers_all_modes_thresholds_and_budgets() -> None:
    # Off always skips.
    assert should_verify_completion(
        mode="off",
        already_attempted=False,
        clean_turn_end=True,
        has_workspace=True,
        mutation_count=10,
        turn_tool_calls=20,
        final_text="I could not verify the output.",
        remaining_wall_s=600.0,
        remaining_usd=5.0,
    ) == (False, "mode-off")

    # Already attempted this turn skips (1/turn latch).
    assert should_verify_completion(
        mode="on",
        already_attempted=True,
        clean_turn_end=True,
        has_workspace=True,
        mutation_count=5,
        turn_tool_calls=5,
        final_text="Done.",
    ) == (False, "already-attempted")

    # Unclean turn end always skips.
    assert should_verify_completion(
        mode="on",
        already_attempted=False,
        clean_turn_end=False,
        has_workspace=True,
        mutation_count=5,
        turn_tool_calls=5,
        final_text="Done.",
    ) == (False, "unclean-turn-end")

    # Wall and USD budget thresholds (both when capped and uncapped).
    assert should_verify_completion(
        mode="on",
        already_attempted=False,
        clean_turn_end=True,
        has_workspace=True,
        mutation_count=0,
        turn_tool_calls=0,
        final_text="Done.",
        remaining_wall_s=119.9,
        remaining_usd=1.0,
    ) == (False, "insufficient-wall-time")
    assert should_verify_completion(
        mode="on",
        already_attempted=False,
        clean_turn_end=True,
        has_workspace=True,
        mutation_count=0,
        turn_tool_calls=0,
        final_text="Done.",
        remaining_wall_s=120.0,
        remaining_usd=0.34,
    ) == (False, "insufficient-usd-budget")
    assert should_verify_completion(
        mode="on",
        already_attempted=False,
        clean_turn_end=True,
        has_workspace=False,
        mutation_count=0,
        turn_tool_calls=0,
        final_text="Done.",
        remaining_wall_s=120.0,
        remaining_usd=0.35,
    ) == (True, "mode-on")
    # Uncapped budgets (None) permit verification.
    assert should_verify_completion(
        mode="on",
        already_attempted=False,
        clean_turn_end=True,
        has_workspace=True,
        mutation_count=0,
        turn_tool_calls=0,
        final_text="Done.",
        remaining_wall_s=None,
        remaining_usd=None,
    ) == (True, "mode-on")

    # Auto mode requires workspace.
    assert should_verify_completion(
        mode="auto",
        already_attempted=False,
        clean_turn_end=True,
        has_workspace=False,
        mutation_count=5,
        turn_tool_calls=10,
        final_text="I could not verify this.",
    ) == (False, "no-workspace")

    # Auto mode threshold checks: mutation_count >= 2 AND turn_tool_calls >= 3.
    assert should_verify_completion(
        mode="auto",
        already_attempted=False,
        clean_turn_end=True,
        has_workspace=True,
        mutation_count=1,
        turn_tool_calls=5,
        final_text="Updated file cleanly.",
    ) == (False, "auto-below-threshold")
    assert should_verify_completion(
        mode="auto",
        already_attempted=False,
        clean_turn_end=True,
        has_workspace=True,
        mutation_count=2,
        turn_tool_calls=2,
        final_text="Updated files cleanly.",
    ) == (False, "auto-below-threshold")
    assert should_verify_completion(
        mode="auto",
        already_attempted=False,
        clean_turn_end=True,
        has_workspace=True,
        mutation_count=2,
        turn_tool_calls=3,
        final_text="Updated files cleanly.",
    ) == (True, "auto-mutations")

    # Auto mode triggers on self-reported caveats even with zero mutations.
    assert should_verify_completion(
        mode="auto",
        already_attempted=False,
        clean_turn_end=True,
        has_workspace=True,
        mutation_count=0,
        turn_tool_calls=1,
        final_text="Done, though I was unable to verify the rendered PDF.",
    ) == (True, "auto-caveat")


def test_is_visual_unmet_finding_ignores_met_rows_and_matches_visual_unmet() -> None:
    # Visual word inside MET row must NOT trigger screenshot for a non-visual UNMET row.
    mixed = (
        "UNMET: Column B total in report.csv is 41 instead of 42\n"
        "Summed rows 2..5 and observed 41.\n"
        "MET: Slide deck layout and chart rendering match template\n"
        "Observed crisp slides."
    )
    assert is_visual_unmet_finding(mixed) is False

    # Visual keywords in UNMET requirement or UNMET observation trigger True.
    for sample in (
        "UNMET: Bar chart legend overlaps axis labels\nObserved overlap in chart.png",
        "UNMET: Slide 2 title clipped\nText extends outside frame in deck.pptx",
        "UNMET: Report formatting\nThe rendered PDF layout overflows page 1",
        "UNMET: Desktop UI toggle not saved\nScreen still shows dark theme disabled",
        "UNMET: Update architecture diagram\nMissing node in diagram.svg",
        "UNMET: Export Word document\ndocx table border missing",
    ):
        assert is_visual_unmet_finding(sample) is True, sample


def test_summarize_verdict_findings_and_cache_read_share() -> None:
    findings = (
        "UNMET: Wrong total in B2\nObserved 10 instead of 12.\n"
        "UNVERIFIED: Remote webhook delivery\nNo network access.\n"
        "MET: Output CSV saved to exact path\nObserved report.csv.\n"
        "MET: Header row matches schema\nObserved expected columns."
    )
    unmet_n, met_n, unverified_n, summary = summarize_verdict_findings(findings)
    assert (unmet_n, met_n, unverified_n) == (1, 2, 1)
    assert summary.startswith("UNMET: Wrong total in B2")
    assert compute_cache_read_share(100, 9500, 400) == pytest.approx(0.95)
    assert compute_cache_read_share(0, 0, 0) is None


# ---------------------------------------------------------------------------
# 2. Real Session._guardrail_continuations & Critic v2 end-to-end tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_session_todo_continuation_runs_before_completion_verification_and_latches_once(
    tmp_path: Path, config_dir: Path
) -> None:
    """Step 1 (``_todo_continuation``) resolves open todos BEFORE Step 3
    (``_completion_verification_continuation``) runs; on FAIL, warm repair runs
    bounded by ``ScopedRequestBudget(18)`` inside the SAME turn (1 AgentEndEvent),
    cleans up the budget afterward, never verifies twice, and records telemetry."""
    del config_dir
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "source.csv").write_text("item,val\na,10\nb,32\n", encoding="utf-8")

    parent_step = 0
    verifier_calls: list[ChatRequest] = []
    screenshot_calls = 0

    def screenshot_provider() -> bytes:
        nonlocal screenshot_calls
        screenshot_calls += 1
        return _png_bytes()

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal parent_step
        if is_verifier(request):
            verifier_calls.append(request)
            has_tool_result = any(m.role in ("tool", "toolResult") for m in request.messages)
            if not has_tool_result:
                return tool_turn(
                    "inspect_target",
                    {"command": "cat report.txt"},
                )
            # Non-visual UNMET + MET row.
            return text_turn(
                json.dumps(
                    {
                        "requirements": [
                            {
                                "requirement": "Total in report.txt must be 42",
                                "status": "UNMET",
                                "modality": "text",
                                "evidence_ids": ["inspection-1"],
                                "findings": "Observed total=40 in report.txt instead of 42.",
                            },
                            {
                                "requirement": "report.txt exists in workspace",
                                "status": "MET",
                                "modality": "text",
                                "evidence_ids": ["inspection-1"],
                                "findings": "Observed report.txt with content.",
                            },
                        ]
                    }
                )
            )

        parent_step += 1
        if parent_step == 1:
            return _usage_tool_turn(
                "todo",
                {"op": "init", "items": ["Compute total and write report.txt"]},
                call_id="p-1",
            )
        if parent_step == 2:
            return _usage_tool_turn("read", {"path": "source.csv"}, call_id="p-2")
        if parent_step == 3:
            return _usage_tool_turn(
                "write", {"path": "report.txt", "content": "total=40\n"}, call_id="p-3"
            )
        if parent_step == 4:
            return _usage_tool_turn(
                "write", {"path": "notes.txt", "content": "draft\n"}, call_id="p-4"
            )
        if parent_step == 5:
            # First yield while todo is still pending -> _todo_continuation MUST fire first!
            assert verifier_calls == [], "verifier must not run before open todos settle"
            return _usage_text_turn("Draft written.")
        if parent_step == 6:
            # Todo reminder received; mark todo done.
            assert verifier_calls == [], "verifier must still wait until todo is resolved"
            return _usage_tool_turn(
                "todo",
                {"op": "done", "items": ["Compute total and write report.txt"]},
                call_id="p-5",
            )
        if parent_step == 7:
            # Clean yield with todos settled -> now verifier fires!
            return _usage_text_turn("Finished report.txt with total.")
        if parent_step == 8:
            # Repair turn received after FAIL verdict!
            last_user = next(m for m in reversed(request.messages) if m.role == "user")
            assert VERDICT_CHALLENGE_HEAD in (last_user.text or "")
            assert "leave the passing artifact untouched" in (last_user.text or "")
            # Non-visual UNMET -> NO screenshot attached!
            assert not any(isinstance(b, ImageContent) for b in last_user.content)
            return _usage_tool_turn(
                "write",
                {"path": "report.txt", "content": "total=42\n"},
                call_id="p-6",
                input_tokens=150,
                cache_read_tokens=9_500,
                cache_write_tokens=350,
            )
        return _usage_text_turn(
            "Fixed report.txt so total=42.",
            input_tokens=100,
            cache_read_tokens=9_600,
            cache_write_tokens=300,
        )

    stream = _ScopedTreeStream(reply)
    session = _make_session(
        tmp_path / "sess",
        stream,
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
    )
    session.set_completion_verification(
        "auto",
        effort="medium",
        screenshot_provider=screenshot_provider,
    )

    agent_ends: list[AgentEndEvent] = []
    session.subscribe(lambda ev: agent_ends.append(ev) if isinstance(ev, AgentEndEvent) else None)

    try:
        await session.prompt("Sum source.csv and write total=42 into report.txt.")
    finally:
        await session.dispose()

    # Single AgentEndEvent across todo continuation + Critic v2 + warm repair.
    assert len(agent_ends) == 1
    assert not agent_ends[0].error
    assert not agent_ends[0].aborted

    # Verifier ran ONCE (2 requests: 1 inspect_target + 1 JSON verdict) with Artifact Manifest.
    # Because screenshot_provider is configured and no visual file deliverables exist,
    # Critic v2.1 receives frame:final_screen (1 capture), while the non-visual repair
    # challenge does NOT attach a screenshot to the parent.
    assert len(verifier_calls) == 2
    prompt_text = first_user_text(verifier_calls[0])
    assert MANIFEST_BEGIN in prompt_text
    assert "source.csv" in prompt_text
    assert "report.txt" in prompt_text
    assert "frame:final_screen" in prompt_text
    assert screenshot_calls == 1

    # Deliverable was actually repaired on disk.
    assert (workspace / "report.txt").read_text(encoding="utf-8") == "total=42\n"

    # ScopedRequestBudget was cleaned up unconditionally at turn end.
    assert session._scoped_request_budgets == []
    assert stream._scoped_request_budgets == []

    # Structured telemetry is populated cleanly.
    tel = session.completion_verification_telemetry
    assert tel["mode"] == "auto"
    assert tel["triggered"] is True
    assert tel["repair_attempted"] is True
    assert tel["repair_budget_hit"] is False
    assert tel["todo_calls"] == 2
    assert tel["artifact_ledger_mutation_count"] >= 2
    # Repair requests: (9500 + 9600) / (150+9500+350 + 100+9600+300) = 19100 / 20000 = 0.955
    assert tel["repair_cache_read_share"] == pytest.approx(0.955)
    assert len(tel["verdicts"]) == 1
    v0 = tel["verdicts"][0]
    assert v0["status"] == "FAIL"
    assert v0["unmet_count"] == 1
    assert v0["met_count"] == 1
    assert v0["unverified_count"] == 0
    assert v0["commands"] == 1
    assert v0["repair_requests"] == 2
    assert v0["repair_attached_screenshot"] is False


@pytest.mark.asyncio
async def test_session_visual_fail_invokes_screenshot_provider_and_attaches_image(
    tmp_path: Path, config_dir: Path
) -> None:
    """When a ``FAIL`` verdict names a visual ``UNMET`` defect, the session invokes
    ``completion_screenshot_provider`` lazily and attaches the image to the repair prompt."""
    del config_dir
    workspace = tmp_path / "ws_vis"
    workspace.mkdir()
    shot_path = tmp_path / "desktop_frame.png"
    shot_path.write_bytes(_png_bytes(64, 48, (120, 40, 20)))

    provider_calls = 0
    repair_saw_image = False

    async def provide_path() -> str:
        nonlocal provider_calls
        provider_calls += 1
        return str(shot_path)

    parent_step = 0

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal parent_step, repair_saw_image
        if is_verifier(request):
            prompt0 = first_user_text(request)
            if "ROUND-2 UNMET-ONLY RECHECK" in prompt0:
                if not any(m.role in ("tool", "toolResult") for m in request.messages):
                    return tool_turn("inspect_target", {"command": "ls -la"})
                return text_turn(
                    json.dumps(
                        {
                            "requirements": [
                                {
                                    "requirement": (
                                        "Chart legend in chart.png must not overlap bars"
                                    ),
                                    "status": "MET",
                                    "modality": "image",
                                    "evidence_ids": ["frame:final_screen"],
                                    "findings": "Legend now cleanly separated from bars.",
                                }
                            ]
                        }
                    )
                )
            if not any(m.role in ("tool", "toolResult") for m in request.messages):
                return tool_turn("inspect_target", {"command": "ls -la"})
            return text_turn(
                json.dumps(
                    {
                        "requirements": [
                            {
                                "requirement": "Chart legend in chart.png must not overlap bars",
                                "status": "UNMET",
                                "modality": "text",
                                "evidence_ids": ["inspection-1"],
                                "findings": "Visual layout overlap detected on chart.png.",
                            }
                        ]
                    }
                )
            )
        parent_step += 1
        if parent_step == 1:
            return _usage_tool_turn("write", {"path": "a.txt", "content": "1"}, call_id="v-1")
        if parent_step == 2:
            return _usage_tool_turn("write", {"path": "b.txt", "content": "2"}, call_id="v-2")
        if parent_step == 3:
            return _usage_tool_turn("read", {"path": "a.txt"}, call_id="v-3")
        if parent_step == 4:
            return _usage_text_turn("Chart saved.")
        last_user = next(m for m in reversed(request.messages) if m.role == "user")
        repair_saw_image = any(isinstance(b, ImageContent) for b in last_user.content)
        return _usage_text_turn("Fixed chart legend layout.")

    stream = _ScopedTreeStream(reply)
    session = _make_session(
        tmp_path / "sess_vis",
        stream,
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
    )
    session.set_completion_verification(
        "auto",
        effort="medium",
        screenshot_provider=provide_path,
    )
    try:
        await session.prompt("Generate chart.png cleanly.")
    finally:
        await session.dispose()

    # Captured once for Round 1 (reused on R1 visual repair) and once fresh for Round 2 recheck.
    assert provider_calls == 2
    assert repair_saw_image is True
    tel = session.completion_verification_telemetry
    assert len(tel["verdicts"]) == 2
    assert tel["verdicts"][0]["round"] == 1
    assert tel["verdicts"][0]["repair_attached_screenshot"] is True
    assert tel["verdicts"][1]["round"] == 2
    assert tel["verdicts"][1]["status"] == "PASS"


@pytest.mark.asyncio
@pytest.mark.parametrize("verdict_status", ["PASS", "INCONCLUSIVE"])
async def test_session_never_challenges_pass_or_inconclusive(
    tmp_path: Path, config_dir: Path, verdict_status: str
) -> None:
    """PASS and INCONCLUSIVE verdicts MUST NOT trigger repair turns or screenshot capture."""
    del config_dir
    workspace = tmp_path / f"ws_{verdict_status.lower()}"
    workspace.mkdir()
    screenshot_calls = 0

    def screenshot_provider() -> bytes:
        nonlocal screenshot_calls
        screenshot_calls += 1
        return _png_bytes()

    parent_calls = 0

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal parent_calls
        if is_verifier(request):
            if not any(m.role in ("tool", "toolResult") for m in request.messages):
                return tool_turn("inspect_target", {"command": "ls"})
            if verdict_status == "PASS":
                return text_turn(
                    json.dumps(
                        {
                            "requirements": [
                                {
                                    "requirement": "a.txt written",
                                    "status": "MET",
                                    "modality": "text",
                                    "evidence_ids": ["inspection-1"],
                                    "findings": "Observed a.txt.",
                                },
                                {
                                    "requirement": "b.txt written",
                                    "status": "MET",
                                    "modality": "text",
                                    "evidence_ids": ["inspection-1"],
                                    "findings": "Observed b.txt.",
                                },
                                {
                                    "requirement": "Files non-empty",
                                    "status": "MET",
                                    "modality": "text",
                                    "evidence_ids": ["inspection-1"],
                                    "findings": "Observed non-empty files.",
                                },
                                {
                                    "requirement": "Peripheral check",
                                    "status": "UNVERIFIED",
                                    "modality": "text",
                                    "evidence_ids": [],
                                    "findings": "Peripheral item not checked.",
                                },
                            ]
                        }
                    )
                )
            return text_turn(
                json.dumps(
                    {
                        "requirements": [
                            {
                                "requirement": "Could not inspect remote state",
                                "status": "UNVERIFIED",
                                "modality": "text",
                                "evidence_ids": [],
                                "findings": "Unreachable.",
                            }
                        ]
                    }
                )
            )
        parent_calls += 1
        if parent_calls == 1:
            return _usage_tool_turn("write", {"path": "a.txt", "content": "1"}, call_id="n-1")
        if parent_calls == 2:
            return _usage_tool_turn("write", {"path": "b.txt", "content": "2"}, call_id="n-2")
        if parent_calls == 3:
            return _usage_tool_turn("read", {"path": "a.txt"}, call_id="n-3")
        return _usage_text_turn("All done.")

    stream = _ScopedTreeStream(reply)
    session = _make_session(
        tmp_path / f"sess_{verdict_status.lower()}",
        stream,
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
    )
    session.set_completion_verification(
        "auto",
        effort="medium",
        screenshot_provider=screenshot_provider,
    )
    try:
        await session.prompt("Write a.txt and b.txt.")
    finally:
        await session.dispose()

    # Exactly 4 parent requests (3 tools + 1 final text) — zero repair requests!
    assert parent_calls == 4
    # Critic captured frame:final_screen once (no visual files + screenshot_provider set),
    # and never attached a repair screenshot or launched a repair turn.
    assert screenshot_calls == 1
    tel = session.completion_verification_telemetry
    assert tel["triggered"] is True
    assert tel["repair_attempted"] is False
    assert tel["verdicts"][0]["status"] == verdict_status
    assert tel["verdicts"][0]["repair_attached_screenshot"] is False


@pytest.mark.asyncio
async def test_session_repair_turn_bounded_by_scoped_request_budget_18_and_cleans_up(
    tmp_path: Path, config_dir: Path
) -> None:
    """If repair keeps calling tools, ``ScopedRequestBudget(18, scope='verifier-repair')``
    gates tools at request 17 so request 18 writes a handoff, and uninstalls at turn end."""
    del config_dir
    workspace = tmp_path / "ws_cap"
    workspace.mkdir()

    parent_step = 0
    repair_steps = 0
    saw_repair_gate_refusal = False

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal parent_step, repair_steps, saw_repair_gate_refusal
        if is_verifier(request):
            if not any(m.role in ("tool", "toolResult") for m in request.messages):
                return tool_turn("inspect_target", {"command": "ls"})
            return text_turn(
                json.dumps(
                    {
                        "requirements": [
                            {
                                "requirement": "Fix bug in app.txt",
                                "status": "UNMET",
                                "modality": "text",
                                "evidence_ids": ["inspection-1"],
                                "findings": "app.txt is wrong.",
                            }
                        ]
                    }
                )
            )
        parent_step += 1
        if parent_step == 1:
            return _usage_tool_turn("write", {"path": "app.txt", "content": "v1"}, call_id="c-1")
        if parent_step == 2:
            return _usage_tool_turn("write", {"path": "b.txt", "content": "v1"}, call_id="c-2")
        if parent_step == 3:
            return _usage_tool_turn("read", {"path": "app.txt"}, call_id="c-3")
        if parent_step == 4:
            return _usage_text_turn("Done.")

        # Inside repair turn: keep calling write until tool_gate refuses at 17/18.
        repair_steps += 1
        tool_texts = [m.text or "" for m in request.messages if m.role == "tool"]
        if any("Repair request budget reached" in t for t in tool_texts):
            saw_repair_gate_refusal = True
            return _usage_text_turn("Stopped at repair request budget and reported status.")
        return _usage_tool_turn(
            "write",
            {"path": "app.txt", "content": f"try-{repair_steps}"},
            call_id=f"rep-{repair_steps}",
        )

    stream = _ScopedTreeStream(reply)
    session = _make_session(
        tmp_path / "sess_cap",
        stream,
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
    )
    session.set_completion_verification("auto", effort="medium")
    try:
        await session.prompt("Create app.txt cleanly.")
    finally:
        await session.dispose()

    assert saw_repair_gate_refusal is True
    assert repair_steps == COMPLETION_REPAIR_MAX_REQUESTS == 18
    assert session._scoped_request_budgets == []
    assert stream._scoped_request_budgets == []
    assert session.completion_verification_telemetry["verdicts"][0]["repair_requests"] == 18


@pytest.mark.asyncio
async def test_session_skips_verification_when_wall_or_usd_budget_low(
    tmp_path: Path, config_dir: Path
) -> None:
    del config_dir
    workspace = tmp_path / "ws_low"
    workspace.mkdir()

    def reply(request: ChatRequest) -> list[Any]:
        assert not is_verifier(request), "verifier must be skipped under tight budget"
        return _usage_text_turn("Done.")

    stream = _ScopedTreeStream(reply)
    session = _make_session(
        tmp_path / "sess_low",
        stream,
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
    )
    session.set_completion_verification("on", effort="medium")
    session.set_completion_verification_context(
        remaining_wall_s_provider=lambda: 60.0,
        remaining_usd_provider=lambda: 5.0,
    )
    try:
        await session.prompt("Do work.")
    finally:
        await session.dispose()

    assert session.completion_verification_telemetry["triggered"] is False


# ---------------------------------------------------------------------------
# 3. lop exec CLI flags, worker argv forwarding, and surface defaults
# ---------------------------------------------------------------------------


def test_lop_exec_cli_flags_worker_argv_and_apply_startup_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parser = cli.build_cli_parser()

    bare = parser.parse_args(["exec", "do work"])
    assert bare.completion_verification is None

    verified = parser.parse_args(["exec", "--verify", "do work"])
    assert verified.completion_verification == "on"

    unverified = parser.parse_args(["exec", "--no-verify", "do work"])
    assert unverified.completion_verification == "off"

    # Mutually exclusive flags fail cleanly with exit 2.
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["exec", "--verify", "--no-verify", "do work"])
    assert excinfo.value.code == 2

    # Background worker argv serialization & round-trip parsing.
    worker_parser = exec_worker.build_parser()
    argv_default = exec_mode.build_worker_argv("task", exec_mode.ExecArgs())
    assert "--verify" not in argv_default and "--no-verify" not in argv_default

    argv_on = exec_mode.build_worker_argv("task", exec_mode.ExecArgs(completion_verification="on"))
    assert "--verify" in argv_on
    parsed_on = worker_parser.parse_args(argv_on[argv_on.index("local_operator.exec_worker") + 1 :])
    assert parsed_on.completion_verification == "on"

    argv_off = exec_mode.build_worker_argv(
        "task", exec_mode.ExecArgs(completion_verification="off")
    )
    assert "--no-verify" in argv_off
    parsed_off = worker_parser.parse_args(
        argv_off[argv_off.index("local_operator.exec_worker") + 1 :]
    )
    assert parsed_off.completion_verification == "off"

    # apply_startup resolves "auto" on workspace runs, "off" on no-workspace runs,
    # and respects --verify / --no-verify overrides.
    class _StubSession:
        def __init__(self, has_ws: bool) -> None:
            self._has_ws = has_ws
            self.cv_mode: str | None = None
            self.attached_profile_tools: tuple[str, ...] = ()

        def has_workspace_tools(self) -> bool:
            return self._has_ws

        def set_completion_verification(self, mode: str, **_kw: Any) -> None:
            self.cv_mode = mode

    ws_sess = _StubSession(has_ws=True)
    exec_startup.apply_startup(ws_sess, exec_mode.ExecArgs(), team=None)
    assert ws_sess.cv_mode == "auto"

    no_ws_sess = _StubSession(has_ws=False)
    exec_startup.apply_startup(no_ws_sess, exec_mode.ExecArgs(), team=None)
    assert no_ws_sess.cv_mode == "off"

    ws_off = _StubSession(has_ws=True)
    exec_startup.apply_startup(ws_off, exec_mode.ExecArgs(completion_verification="off"), team=None)
    assert ws_off.cv_mode == "off"

    no_ws_on = _StubSession(has_ws=False)
    exec_startup.apply_startup(
        no_ws_on, exec_mode.ExecArgs(completion_verification="on"), team=None
    )
    assert no_ws_on.cv_mode == "on"

    # --status refuses --verify / --no-verify as run options.
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
    for flag in ("--verify", "--no-verify"):
        monkeypatch.setattr(sys, "argv", ["lop", "exec", "--status", "abc123", flag])
        assert cli.main() == 1


# ---------------------------------------------------------------------------
# 4. automation_pipeline hard invariance guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_automation_pipeline_no_workspace_zero_aux_exact_1to1_receipts_and_zero_scans(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pins the ``benchmarks/automation_pipeline/_lop_worker.py`` hard invariants:
    ``no_workspace=True`` + default ``completion_verification="off"`` produces:
    - ``auxiliary_usage == []`` (0 auxiliary requests),
    - exact 1:1 ``turn_end == wire_receipt``,
    - 0 verifier calls,
    - 0 ``ExecutionArtifactLedger.snapshot_workspace_delta`` calls (0 filesystem scans).
    """
    del config_dir
    workspace = tmp_path / "ap_ws"
    workspace.mkdir()

    # Exact tools from benchmarks/automation_pipeline/_lop_worker.py:33
    ap_tools_spec = ("mcp__catalog_search", "mcp__catalog_fetch")
    spec = SessionSpec(
        hosting="openrouter",
        model="anthropic/claude-sonnet-4-6",
        birth_effort="medium",
        tools=ap_tools_spec,
        approvals=ApprovalPolicy.declared(ap_tools_spec),
        mcp_ready_timeout_s=30.0,
    )
    assert spec.completion_verification == "off"

    async def catalog_search(
        tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
    ) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="mcp__catalog_search",
            content=[TextContent(text='{"matches": ["item-1"]}')],
        )

    async def catalog_fetch(
        tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
    ) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="mcp__catalog_fetch",
            content=[TextContent(text='{"id": "item-1", "price": 19}')],
        )

    mcp_tools = [
        AgentTool(
            name="mcp__catalog_search",
            label="Catalog search",
            description="Search catalog.",
            parameters={"type": "object", "properties": {"q": {"type": "string"}}},
            approval_tier="read",
            execute=catalog_search,
        ),
        AgentTool(
            name="mcp__catalog_fetch",
            label="Catalog fetch",
            description="Fetch catalog item.",
            parameters={"type": "object", "properties": {"id": {"type": "string"}}},
            approval_tier="read",
            execute=catalog_fetch,
        ),
    ]

    # Fail loudly if ANY filesystem workspace scan or verifier spawn runs.
    monkeypatch.setattr(
        ExecutionArtifactLedger,
        "snapshot_workspace_delta",
        lambda *_a, **_kw: pytest.fail("automation_pipeline must never scan workspace delta"),
    )

    step = 0

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal step
        assert not is_verifier(request), "automation_pipeline must never launch verifier"
        step += 1
        if step == 1:
            return _usage_tool_turn(
                "mcp__catalog_search",
                {"q": "widget"},
                call_id="ap-1",
                input_tokens=200,
                cache_read_tokens=0,
                cache_write_tokens=50,
                output_tokens=20,
            )
        if step == 2:
            return _usage_tool_turn(
                "mcp__catalog_fetch",
                {"id": "item-1"},
                call_id="ap-2",
                input_tokens=50,
                cache_read_tokens=250,
                cache_write_tokens=0,
                output_tokens=15,
            )
        return _usage_text_turn(
            '{"id": "item-1", "price": 19}',
            input_tokens=40,
            cache_read_tokens=300,
            cache_write_tokens=0,
            output_tokens=12,
        )

    stream = _ScopedTreeStream(reply)
    session = _make_session(
        tmp_path / "ap_sess",
        stream,
        tools=mcp_tools,
        cwd=workspace,
    )
    # Apply spec defaults as sdk._build_session does.
    session.set_completion_verification(
        spec.completion_verification,
        effort=spec.completion_verification_effort,
        screenshot_provider=spec.completion_screenshot_provider,
    )
    assert session.completion_verification_mode == "off"
    assert session.has_workspace_tools() is False

    monkeypatch.setattr(
        session,
        "verify_completion",
        lambda **_kw: pytest.fail("automation_pipeline must never call verify_completion"),
    )

    turn_ends: list[TurnEndEvent] = []
    wire_receipts: list[Any] = []
    session.subscribe(lambda ev: turn_ends.append(ev) if isinstance(ev, TurnEndEvent) else None)
    unsub_req = session.subscribe_requests(lambda row: wire_receipts.append(row))
    try:
        await session.prompt("Find widget price.")
        aux = await sdk.auxiliary_usage(session)
    finally:
        unsub_req()
        await session.dispose()

    # Exact 1:1 turn_end == wire_receipt parity, zero auxiliary usage, zero ledger allocations.
    assert len(turn_ends) == 3
    assert len(wire_receipts) == len(turn_ends) == 3
    assert aux == []
    assert session._turn_artifact_ledger is None
    assert session.completion_verification_telemetry["triggered"] is False
    assert session.completion_verification_telemetry["artifact_ledger_mutation_count"] == 0
    assert CRITIC_V2_LIMITS.wall_s == 120.0


@pytest.mark.asyncio
async def test_session_fail_without_concrete_unmet_lines_does_not_repair(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``FAIL`` verdict lacking concrete ``UNMET:`` rows must NOT trigger repair."""
    del config_dir
    workspace = tmp_path / "ws_nounmet"
    workspace.mkdir()
    parent_calls = 0

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal parent_calls
        parent_calls += 1
        return _usage_text_turn("Done.")

    stream = _ScopedTreeStream(reply)
    session = _make_session(
        tmp_path / "sess_nounmet",
        stream,
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
    )
    session.set_completion_verification("on", effort="medium")

    from local_operator.harness.verifier import VerifierVerdict

    async def fake_verify(**_kw: Any) -> VerifierVerdict:
        return VerifierVerdict(
            status="FAIL",
            findings="General concern with no structured UNMET lines.",
            ended_by="verdict",
        )

    monkeypatch.setattr(session, "verify_completion", fake_verify)
    try:
        await session.prompt("Do work.")
    finally:
        await session.dispose()

    assert parent_calls == 1
    tel = session.completion_verification_telemetry
    assert tel["triggered"] is True
    assert tel["repair_attempted"] is False
    assert tel["verdicts"][0]["status"] == "FAIL"
    assert tel["verdicts"][0]["unmet_count"] == 0


@pytest.mark.asyncio
async def test_session_factory_config_opt_in_and_sdk_default_off_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TUI/Desktop/Mobile default ``"off"``, opt in via ``config.yml``, while SDK
    ``SessionSpec()`` default ``"off"`` always overrides ambient ``config.yml``."""
    cfg_dir = tmp_path / "cfg_optin"
    cfg_dir.mkdir()
    agent_home = tmp_path / "home_optin"
    agent_home.mkdir()
    ws = tmp_path / "ws_optin"
    ws.mkdir()

    (cfg_dir / "config.yml").write_text(
        "values:\n"
        "  hosting: test\n"
        "  model_name: mock\n"
        "  completion_verification: on\n"
        "  completion_verification_effort: high\n",
        encoding="utf-8",
    )

    from local_operator.config import ConfigManager
    from local_operator.session.spec import SessionRoots
    from local_operator.session_factory import _config_completion_verification

    cm = ConfigManager(cfg_dir)

    # Default Session starts "off".
    captured_session = _make_session(
        tmp_path / "fake_s",
        _ScopedTreeStream(lambda _r: text_turn("ok")),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    assert captured_session.completion_verification_mode == "off"

    # PyYAML 1.1 parses unquoted `completion_verification: on` as True;
    # `_config_completion_verification` must normalize True -> "on", False -> "off",
    # and accept "auto" / "on" / "off" strings cleanly.
    cfg_vals = cm.get_config().values
    resolved = _config_completion_verification(cfg_vals)
    assert resolved == ("on", "high")
    assert resolved is not None
    assert _config_completion_verification({"completion_verification": False}) == ("off", "medium")
    assert _config_completion_verification({"completion_verification": "auto"}) == (
        "auto",
        "medium",
    )
    assert _config_completion_verification({}) is None
    assert _config_completion_verification({"completion_verification": "bogus"}) is None

    captured_session.set_completion_verification(resolved[0], effort=resolved[1])
    assert captured_session.completion_verification_mode == "on"

    # Verify sdk._build_session explicitly applies SessionSpec().completion_verification ("off")
    # over any session returned by create_session (even if config.yml opted in).
    async def fake_create_session(*_a: Any, **_kw: Any) -> Session:
        return captured_session

    monkeypatch.setattr("local_operator.session_factory.create_session", fake_create_session)
    roots = SessionRoots(cfg_dir, agent_home, ws, allow_volatile=True)
    built = await sdk._build_session(SessionSpec(), roots, mode="own")
    assert built is captured_session
    assert built.completion_verification_mode == "off"
    await captured_session.dispose()


@pytest.mark.asyncio
async def test_guest_worker_real_session_core_verification_end_to_end(
    tmp_path: Path, config_dir: Path
) -> None:
    """Real ``run_guest_worker`` + real ``Session`` end-to-end with Gen 9 defaults:
    runs core Critic v2 inside ``_guardrail_continuations``, repairs a visual FAIL
    with desktop screenshot attached, copies the scrubbed verifier transcript into
    ``output_dir/verifier/``, and persists all Gen 9 telemetry to ``outcome.json``."""
    del config_dir
    from contextlib import asynccontextmanager

    from local_operator.evaluation.guest_worker import (
        GuestWorkerConfig,
        run_guest_worker,
    )

    workspace = tmp_path / "gw_ws"
    workspace.mkdir()
    out_dir = tmp_path / "gw_out"
    cfg_dir = tmp_path / "gw_cfg"

    parent_step = 0
    repair_had_screenshot = False

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal parent_step, repair_had_screenshot
        if is_verifier(request):
            prompt0 = first_user_text(request)
            if "ROUND-2 UNMET-ONLY RECHECK" in prompt0:
                if not any(m.role in ("tool", "toolResult") for m in request.messages):
                    return tool_turn("inspect_target", {"command": "cat slide.txt"})
                return text_turn(
                    json.dumps(
                        {
                            "requirements": [
                                {
                                    "requirement": "Slide layout title must be centered",
                                    "status": "MET",
                                    "modality": "text",
                                    "evidence_ids": ["inspection-1"],
                                    "findings": "Observed align=center in slide.txt.",
                                }
                            ]
                        }
                    )
                )
            if not any(m.role in ("tool", "toolResult") for m in request.messages):
                return tool_turn("inspect_target", {"command": "cat slide.txt"})
            return text_turn(
                json.dumps(
                    {
                        "requirements": [
                            {
                                "requirement": "Slide layout title must be centered",
                                "status": "UNMET",
                                "modality": "text",
                                "evidence_ids": ["inspection-1"],
                                "findings": "Observed left-aligned slide layout in slide.txt.",
                            }
                        ]
                    }
                )
            )
        parent_step += 1
        if parent_step == 1:
            return _usage_tool_turn(
                "todo",
                {"op": "init", "items": ["Center slide layout"]},
                call_id="gw-1",
            )
        if parent_step == 2:
            return _usage_tool_turn(
                "write", {"path": "slide.txt", "content": "align=left\n"}, call_id="gw-2"
            )
        if parent_step == 3:
            return _usage_tool_turn(
                "write", {"path": "meta.txt", "content": "v1\n"}, call_id="gw-3"
            )
        if parent_step == 4:
            return _usage_tool_turn(
                "todo",
                {"op": "done", "items": ["Center slide layout"]},
                call_id="gw-4",
            )
        if parent_step == 5:
            return _usage_text_turn("Slide created.")
        if parent_step == 6:
            last_user = next(m for m in reversed(request.messages) if m.role == "user")
            repair_had_screenshot = any(isinstance(b, ImageContent) for b in last_user.content)
            return _usage_tool_turn(
                "write",
                {"path": "slide.txt", "content": "align=center\n"},
                call_id="gw-5",
                input_tokens=100,
                cache_read_tokens=9_600,
                cache_write_tokens=300,
            )
        return _usage_text_turn(
            "Centered the slide layout.",
            input_tokens=80,
            cache_read_tokens=9_700,
            cache_write_tokens=220,
        )

    stream = _ScopedTreeStream(reply)
    real_session = _make_session(
        tmp_path / "gw_sess",
        stream,
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
    )

    @asynccontextmanager
    async def opener(spec: SessionSpec, *, roots: Any, mode: str = "own"):
        del roots, mode
        real_session.set_completion_verification(
            spec.completion_verification,
            effort=spec.completion_verification_effort,
            screenshot_provider=spec.completion_screenshot_provider,
        )
        try:
            yield real_session
        finally:
            await real_session.dispose()

    cfg = GuestWorkerConfig.model_validate(
        {
            "instruction": "Create slide.txt with centered slide layout.",
            "provider": "anthropic",
            "model": "claude-sonnet-5-5",
            "cwd": str(workspace),
            "output_dir": str(out_dir),
            "config_dir": str(cfg_dir),
            "wall_s": 600.0,
        }
    )
    outcome = await run_guest_worker(
        cfg,
        session_opener=opener,
        capture_screen_fn=lambda: _png_bytes(64, 48),
    )

    assert outcome["status"] == "completed"
    assert (workspace / "slide.txt").read_text(encoding="utf-8") == "align=center\n"
    assert repair_had_screenshot is True
    assert outcome["completion_verification_mode"] == "auto"
    assert outcome["completion_verification_triggered"] is True
    assert outcome["completion_verification_repair_attempted"] is True
    assert outcome["completion_verification_repair_cache_read_share"] is not None
    assert outcome["completion_verification_repair_cache_read_share"] >= 0.90
    assert outcome["artifact_ledger_mutation_count"] >= 2
    assert outcome["todo_calls"] == 2
    assert len(outcome["completion_verification_verdicts"]) == 2
    assert outcome["completion_verification_verdicts"][0]["status"] == "FAIL"
    assert outcome["completion_verification_verdicts"][1]["status"] == "PASS"
    job_id = outcome["completion_verification_verdicts"][0]["job_id"]
    assert job_id and job_id in outcome["verifier_transcripts"]
    assert (out_dir / outcome["verifier_transcripts"][job_id]).is_file()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured_effort", "expected_effort"),
    [
        (None, None),
        ("inherit", None),
        ("  INHERIT  ", None),
        ("", None),
        ("high", "high"),
    ],
)
async def test_session_completion_verification_effort_none_and_inherit_forward_none(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    configured_effort: str | None,
    expected_effort: str | None,
) -> None:
    """MAJOR #1 regression: ``effort=None`` / ``'inherit'`` / ``''`` must forward
    ``reasoning_effort=None`` to ``verify_completion`` (never silently coercing
    back to ``'medium'``) so the verifier child inherits the parent model's effort."""
    del config_dir
    from local_operator.harness.types import ModelSpec
    from local_operator.harness.verifier import VerifierVerdict

    workspace = tmp_path / "ws_effort"
    workspace.mkdir()
    parent_model = ModelSpec(
        provider="anthropic",
        model_id="claude-opus-4-6",
        context_window=200_000,
        reasoning_effort="high",
    )
    stream = _ScopedTreeStream(lambda _req: _usage_text_turn("All done."))
    session = Session(
        model=parent_model,
        stream_fn=stream,
        tools=_make_workspace_tools(workspace),
        transcript=Transcript(tmp_path / "sess_effort"),
        cwd=str(workspace),
        system_blocks_provider=lambda: ["stable"],
    )
    session.set_completion_verification("on", effort=configured_effort)
    assert session.completion_verification_telemetry["effort"] == expected_effort

    observed_efforts: list[Any] = []

    async def fake_verify(**kw: Any) -> VerifierVerdict:
        observed_efforts.append(kw.get("reasoning_effort"))
        return VerifierVerdict(status="PASS", findings="MET: ok", ended_by="verdict")

    monkeypatch.setattr(session, "verify_completion", fake_verify)
    try:
        await session.prompt("Verify effort inheritance.")
    finally:
        await session.dispose()

    assert observed_efforts == [expected_effort]
    # _resolve_verifier_model returns None when inheriting parent effort (no override),
    # and caps a high-effort parent down when an explicit lower rung is requested.
    if expected_effort is None:
        assert session._resolve_verifier_model(reasoning_effort=None) is None
    capped = session._resolve_verifier_model(reasoning_effort="medium")
    assert capped is not None and capped.reasoning_effort == "medium"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "usage_kwargs", "expected_share"),
    [
        (
            "anthropic",
            {
                "provider": "anthropic",
                "input_tokens": 5_000,
                "cache_read_tokens": 95_000,
                "cache_write_tokens": 0,
            },
            0.95,
        ),
        (
            "openai",
            {
                "provider": "openai",
                "input_tokens": 100_000,
                "cache_read_tokens": 95_000,
                "cache_write_tokens": 0,
                "context_tokens": 100_000,
            },
            0.95,
        ),
        (
            "openrouter",
            {
                "provider": "openrouter",
                "input_tokens": 100_000,
                "cache_read_tokens": 95_000,
                "cache_write_tokens": 0,
                "context_tokens": 0,
            },
            0.95,
        ),
    ],
)
async def test_repair_cache_read_share_handles_anthropic_and_openai_openrouter_wire(
    tmp_path: Path,
    config_dir: Path,
    provider: str,
    usage_kwargs: dict[str, Any],
    expected_share: float,
) -> None:
    """MAJOR #2 regression: ``repair_cache_read_share`` uses provider-normalized
    prompt tokens so OpenAI/OpenRouter inclusive ``input_tokens`` reports ``0.95``
    instead of double-counting cached tokens to ``0.4872``."""
    del config_dir
    from local_operator.harness.types import ModelSpec

    # Direct helper checks for both wire conventions.
    assert compute_cache_read_share(5_000, 95_000, 0, cache_inside_input=False) == 0.95
    assert compute_cache_read_share(100_000, 95_000, 0, cache_inside_input=True) == 0.95
    assert compute_cache_read_share(0, 95_000, total_prompt_tokens=100_000) == 0.95

    workspace = tmp_path / f"ws_share_{provider}"
    workspace.mkdir()
    parent_step = 0

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal parent_step
        if is_verifier(request):
            if not any(m.role in ("tool", "toolResult") for m in request.messages):
                return tool_turn("inspect_target", {"command": "ls"})
            return text_turn(
                json.dumps(
                    {
                        "requirements": [
                            {
                                "requirement": "Write final output",
                                "status": "UNMET",
                                "modality": "text",
                                "evidence_ids": ["inspection-1"],
                                "findings": "Missing expected value.",
                            }
                        ]
                    }
                )
            )
        parent_step += 1
        if parent_step == 1:
            return _usage_text_turn("Initial draft.")
        return [
            StreamTextDelta(delta="Repaired output."),
            StreamEndEvent(stop_reason="stop", usage=Usage(**usage_kwargs)),
        ]

    model = ModelSpec(provider=provider, model_id="m", context_window=200_000)
    stream = _ScopedTreeStream(reply)
    session = Session(
        model=model,
        stream_fn=stream,
        tools=_make_workspace_tools(workspace),
        transcript=Transcript(tmp_path / f"sess_share_{provider}"),
        cwd=str(workspace),
        system_blocks_provider=lambda: ["stable"],
    )
    session.set_completion_verification("on", effort="medium")
    try:
        await session.prompt("Produce output.")
    finally:
        await session.dispose()

    tel = session.completion_verification_telemetry
    assert tel["repair_attempted"] is True
    assert tel["repair_cache_read_share"] == pytest.approx(expected_share)
    assert tel["verdicts"][0]["repair_cache_read_share"] == pytest.approx(expected_share)


@pytest.mark.asyncio
async def test_exec_startup_preserves_config_completion_verification_effort(
    tmp_path: Path, config_dir: Path
) -> None:
    """MINOR #1 regression: ``exec_startup.apply_startup`` must preserve
    ``completion_verification_effort`` loaded from ``config.yml`` instead of
    clobbering it back to ``'medium'``."""
    del config_dir
    from local_operator.session_factory import _config_completion_verification

    ws = tmp_path / "ws_exec_effort"
    ws.mkdir()

    # Case 1: config.yml opts into completion_verification + effort: high.
    s1 = _make_session(
        tmp_path / "sess_e1",
        _ScopedTreeStream(lambda _r: text_turn("ok")),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    resolved_both = _config_completion_verification(
        {"completion_verification": True, "completion_verification_effort": "high"}
    )
    assert resolved_both == ("on", "high")
    assert resolved_both is not None
    s1.set_completion_verification(resolved_both[0], effort=resolved_both[1])
    exec_startup.apply_startup(s1, exec_mode.ExecArgs(), team=None)
    assert s1.completion_verification_mode == "auto"
    assert s1.completion_verification_telemetry["effort"] == "high"
    # Even explicit --no-verify preserves the configured effort value.
    exec_startup.apply_startup(s1, exec_mode.ExecArgs(completion_verification="off"), team=None)
    assert s1.completion_verification_mode == "off"
    assert s1.completion_verification_telemetry["effort"] == "high"
    await s1.dispose()

    # Case 2: config.yml sets ONLY completion_verification_effort: inherit (TUI stays off).
    s2 = _make_session(
        tmp_path / "sess_e2",
        _ScopedTreeStream(lambda _r: text_turn("ok")),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    resolved_effort_only = _config_completion_verification(
        {"completion_verification_effort": "inherit"}
    )
    assert resolved_effort_only == ("off", "inherit")
    assert resolved_effort_only is not None
    s2.set_completion_verification(resolved_effort_only[0], effort=resolved_effort_only[1])
    assert s2.completion_verification_mode == "off"
    assert s2.completion_verification_telemetry["effort"] is None
    exec_startup.apply_startup(s2, exec_mode.ExecArgs(), team=None)
    assert s2.completion_verification_mode == "auto"
    assert s2.completion_verification_telemetry["effort"] is None
    await s2.dispose()


@pytest.mark.asyncio
async def test_mid_repair_telemetry_does_not_leak_prior_turn_cache_share(
    tmp_path: Path, config_dir: Path
) -> None:
    """MINOR #2 regression: while Turn 2 is actively mid-repair,
    ``Session.completion_verification_telemetry['repair_cache_read_share']``
    must reflect ONLY Turn 2's live repair receipts (``None`` before Turn 2's
    first repair turn ends, then Turn 2's own share) — never Turn 1's share."""
    del config_dir
    from local_operator.harness.types import ModelSpec

    workspace = tmp_path / "ws_mid_repair"
    workspace.mkdir()
    parent_step = 0
    observed_mid_turn2_before_receipt: list[float | None] = []
    observed_mid_turn2_after_first_receipt: list[float | None] = []
    session_holder: list[Session] = []

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal parent_step
        if is_verifier(request):
            if not any(m.role in ("tool", "toolResult") for m in request.messages):
                return tool_turn("inspect_target", {"command": "ls"})
            return text_turn(
                json.dumps(
                    {
                        "requirements": [
                            {
                                "requirement": "Fix output file",
                                "status": "UNMET",
                                "modality": "text",
                                "evidence_ids": ["inspection-1"],
                                "findings": "Still missing expected content.",
                            }
                        ]
                    }
                )
            )
        parent_step += 1
        # Turn 1: draft -> FAIL -> 1 repair turn with 0.95 cache-read share.
        if parent_step == 1:
            return _usage_text_turn("Turn 1 draft.")
        if parent_step == 2:
            return [
                StreamTextDelta(delta="Turn 1 repaired."),
                StreamEndEvent(
                    stop_reason="stop",
                    usage=Usage(
                        provider="openai",
                        input_tokens=100_000,
                        cache_read_tokens=95_000,
                        context_tokens=100_000,
                    ),
                ),
            ]
        # Turn 2: draft -> FAIL -> 2 repair requests (tool + final).
        if parent_step == 3:
            return _usage_text_turn("Turn 2 draft.")
        if parent_step == 4:
            # Inside Turn 2's FIRST repair request (no Turn 2 repair receipt yet):
            # must NOT leak Turn 1's 0.95 share!
            observed_mid_turn2_before_receipt.append(
                session_holder[0].completion_verification_telemetry["repair_cache_read_share"]
            )
            return [
                StreamToolCallDelta(index=0, id="rep2-1", name="write"),
                StreamToolCallDelta(
                    index=0, argument_delta=json.dumps({"path": "out.txt", "content": "v2"})
                ),
                StreamEndEvent(
                    stop_reason="toolUse",
                    usage=Usage(
                        provider="openai",
                        input_tokens=100_000,
                        cache_read_tokens=50_000,
                        context_tokens=100_000,
                    ),
                ),
            ]
        # Inside Turn 2's SECOND repair request (after first repair receipt = 0.50):
        # must report live 0.50, NOT Turn 1's 0.95!
        observed_mid_turn2_after_first_receipt.append(
            session_holder[0].completion_verification_telemetry["repair_cache_read_share"]
        )
        return [
            StreamTextDelta(delta="Turn 2 repaired."),
            StreamEndEvent(
                stop_reason="stop",
                usage=Usage(
                    provider="openai",
                    input_tokens=100_000,
                    cache_read_tokens=70_000,
                    context_tokens=100_000,
                ),
            ),
        ]

    model = ModelSpec(provider="openai", model_id="gpt-5.4", context_window=200_000)
    stream = _ScopedTreeStream(reply)
    session = Session(
        model=model,
        stream_fn=stream,
        tools=_make_workspace_tools(workspace),
        transcript=Transcript(tmp_path / "sess_mid_repair"),
        cwd=str(workspace),
        system_blocks_provider=lambda: ["stable"],
    )
    session_holder.append(session)
    session.set_completion_verification("on", effort="medium")
    try:
        await session.prompt("Turn 1 work.")
        assert session.completion_verification_telemetry[
            "repair_cache_read_share"
        ] == pytest.approx(0.95)
        await session.prompt("Turn 2 work.")
    finally:
        await session.dispose()

    assert observed_mid_turn2_before_receipt == [None]
    assert observed_mid_turn2_after_first_receipt == [pytest.approx(0.50)]
    # Final Turn 2 share: (50_000 + 70_000) / (100_000 + 100_000) = 0.60
    assert session.completion_verification_telemetry["repair_cache_read_share"] == pytest.approx(
        0.60
    )


# ---------------------------------------------------------------------------
# 5. Gen 9.1 PR B Critic v2.1 real-Session integration tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_verify_completion_one_shot_child_continuation_turns_lazy_check_into_real_verdict(
    tmp_path: Path, config_dir: Path
) -> None:
    """When a Critic v2.1 child returns INCONCLUSIVE (e.g. 1/4 MET = 25%) with
    commands, requests, and wall time remaining, ``verify_completion`` sends ONE
    warm follow-up inside the SAME child session naming the gap and remaining
    command budget, turning a lazy 1-cmd check into a decisive verdict."""
    del config_dir
    from local_operator.harness.verifier_evidence import VerifierEvidence
    from local_operator.harness.verifier_tools import build_local_verifier_inspector

    workspace = tmp_path / "ws_cont"
    workspace.mkdir()
    (workspace / "out.txt").write_text("total=40\n", encoding="utf-8")

    verifier_requests: list[ChatRequest] = []
    continuation_prompts: list[str] = []

    def reply(request: ChatRequest) -> list[Any]:
        verifier_requests.append(request)
        user_msgs = [m for m in request.messages if m.role == "user"]
        tool_msgs = [m for m in request.messages if m.role in ("tool", "toolResult")]
        if len(tool_msgs) == 0:
            return tool_turn("inspect_target", {"command": "ls"})
        if len(user_msgs) == 1:
            # First answer: lazy 1 MET + 3 UNVERIFIED (25% -> INCONCLUSIVE).
            return text_turn(
                json.dumps(
                    {
                        "requirements": [
                            {
                                "requirement": "out.txt exists",
                                "status": "MET",
                                "modality": "text",
                                "evidence_ids": ["inspection-1"],
                                "findings": "Observed out.txt in ls.",
                            },
                            {
                                "requirement": "total equals 42",
                                "status": "UNVERIFIED",
                                "modality": "text",
                                "evidence_ids": [],
                                "findings": "Did not read contents yet.",
                            },
                            {
                                "requirement": "no trailing errors",
                                "status": "UNVERIFIED",
                                "modality": "text",
                                "evidence_ids": [],
                                "findings": "Unchecked.",
                            },
                            {
                                "requirement": "clean formatting",
                                "status": "UNVERIFIED",
                                "modality": "text",
                                "evidence_ids": [],
                                "findings": "Unchecked.",
                            },
                        ]
                    }
                )
            )
        # Warm continuation follow-up arrived inside the SAME child session!
        continuation_prompts.append(user_msgs[-1].text or "")
        if len(tool_msgs) == 1:
            return tool_turn("inspect_target", {"command": "cat out.txt"})
        return text_turn(
            json.dumps(
                {
                    "requirements": [
                        {
                            "requirement": "out.txt exists",
                            "status": "MET",
                            "modality": "text",
                            "evidence_ids": ["inspection-1"],
                            "findings": "Observed out.txt.",
                        },
                        {
                            "requirement": "total equals 42",
                            "status": "UNMET",
                            "modality": "text",
                            "evidence_ids": ["inspection-2"],
                            "findings": "Observed total=40 instead of 42.",
                        },
                    ]
                }
            )
        )

    stream = _ScopedTreeStream(reply)
    session = _make_session(
        tmp_path / "sess_cont",
        stream,
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
    )
    try:
        verdict = await session.verify_completion(
            request="Write total=42 into out.txt.",
            claim="Done.",
            artifact_manifest="Files created/modified:\n- out.txt",
            host_tools=[build_local_verifier_inspector(cwd=workspace)],
            typed_evidence=VerifierEvidence(allow_minor_unverified=True),
            limits=CRITIC_V2_LIMITS,
        )
    finally:
        await session.dispose()

    assert verdict.status == "FAIL", verdict
    assert verdict.commands == 2
    assert "UNMET: total equals 42" in verdict.findings
    assert len(continuation_prompts) >= 1
    nudge = continuation_prompts[0]
    assert "1/4 MET = 25%" in nudge
    assert "total equals 42" in nudge
    assert "3 command(s) remain" in nudge
    # All 4 requests ran inside ONE verifier child job (same warm KV cache)!
    assert verdict.job_id is not None
    assert len(stream.by_job[verdict.job_id]) == 4
    # MINOR-1 regression: follow-up prompt carries explicit delegated message_id.
    followup_user_msgs = [m for m in stream.by_job[verdict.job_id][-1].messages if m.role == "user"]
    assert len(followup_user_msgs) == 2
    assert followup_user_msgs[1].id == f"subagent-followup:{verdict.job_id}"

    # 2) Continuation fires AT MOST ONCE even if the child stays INCONCLUSIVE after the nudge.
    stubborn_calls = 0

    def stubborn_reply(_req: ChatRequest) -> list[Any]:
        nonlocal stubborn_calls
        stubborn_calls += 1
        return text_turn(
            json.dumps(
                {
                    "requirements": [
                        {
                            "requirement": "item A",
                            "status": "UNVERIFIED",
                            "modality": "text",
                            "evidence_ids": [],
                            "findings": "Still unchecked.",
                        }
                    ]
                }
            )
        )

    stream2 = _ScopedTreeStream(stubborn_reply)
    session2 = _make_session(
        tmp_path / "sess_cont_once",
        stream2,
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
    )
    try:
        v2 = await session2.verify_completion(
            request="Check item A.",
            claim="Done.",
            host_tools=[build_local_verifier_inspector(cwd=workspace)],
            typed_evidence=VerifierEvidence(allow_minor_unverified=True),
            limits=CRITIC_V2_LIMITS,
        )
    finally:
        await session2.dispose()
    assert v2.status == "INCONCLUSIVE"
    assert stubborn_calls == 2  # initial answer + exactly 1 warm nudge, never more!


@pytest.mark.asyncio
async def test_final_screen_attached_for_gui_turns_and_skipped_for_pure_visual_file_or_no_provider(
    tmp_path: Path, config_dir: Path
) -> None:
    """``frame:final_screen`` is attached when ``screenshot_provider`` is wired AND
    either GUI/browser tools ran OR no visual deliverable file exists; it is
    skipped when ``screenshot_provider is None`` OR when a visual deliverable
    file was written with zero GUI/browser calls."""
    del config_dir

    async def _run_case(*, use_provider: bool, write_visual_file: bool, call_gui_tool: bool):
        ws = tmp_path / f"ws_{use_provider}_{write_visual_file}_{call_gui_tool}"
        ws.mkdir()
        shots = 0
        seen_first_req: list[ChatRequest] = []

        def provider() -> bytes:
            nonlocal shots
            shots += 1
            return _png_bytes(48, 36, (90, 140, 210))

        async def browser_exec(
            tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
        ) -> ToolResult:
            del args
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="browser",
                content=[TextContent(text="clicked submit")],
            )

        tools = list(_make_workspace_tools(ws))
        tools.append(
            AgentTool(
                name="browser",
                label="Browser",
                description="Control browser.",
                parameters={"type": "object", "properties": {"action": {"type": "string"}}},
                approval_tier="read",
                execute=browser_exec,
            )
        )

        step = 0

        def reply(request: ChatRequest) -> list[Any]:
            nonlocal step
            if is_verifier(request):
                if not seen_first_req:
                    seen_first_req.append(request)
                if not any(m.role in ("tool", "toolResult") for m in request.messages):
                    return tool_turn("inspect_target", {"command": "ls"})
                return text_turn(
                    json.dumps(
                        {
                            "requirements": [
                                {
                                    "requirement": "Deliverable verified",
                                    "status": "MET",
                                    "modality": "text",
                                    "evidence_ids": ["inspection-1"],
                                    "findings": "Verified.",
                                }
                            ]
                        }
                    )
                )
            step += 1
            if step == 1:
                fname = "chart.png" if write_visual_file else "out.txt"
                return _usage_tool_turn("write", {"path": fname, "content": "x"}, call_id="f-1")
            if step == 2:
                if call_gui_tool:
                    return _usage_tool_turn("browser", {"action": "click"}, call_id="f-2")
                return _usage_tool_turn("write", {"path": "b.txt", "content": "y"}, call_id="f-2")
            if step == 3:
                return _usage_tool_turn("read", {"path": "b.txt"}, call_id="f-3")
            return _usage_text_turn("Done.")

        stream = _ScopedTreeStream(reply)
        sess = _make_session(
            tmp_path / f"sess_{use_provider}_{write_visual_file}_{call_gui_tool}",
            stream,
            tools=tools,
            cwd=ws,
        )
        sess.set_completion_verification(
            "auto",
            effort="medium",
            screenshot_provider=provider if use_provider else None,
        )
        try:
            await sess.prompt("Complete task.")
        finally:
            await sess.dispose()
        assert len(seen_first_req) == 1
        req = seen_first_req[0]
        user0 = next(m for m in req.messages if m.role == "user")
        has_img = any(isinstance(b, ImageContent) for b in user0.content)
        return shots, has_img, user0.text or "", sess.completion_verification_telemetry

    # Case 1: Non-GUI CLI run (screenshot_provider=None) -> 0 overhead, no frame:final_screen.
    shots1, has_img1, text1, tel1 = await _run_case(
        use_provider=False, write_visual_file=False, call_gui_tool=False
    )
    assert shots1 == 0 and has_img1 is False and "frame:final_screen" not in text1
    assert tel1["verdicts"][0]["verifier_attached_final_screen"] is False

    # Case 2: Provider wired + visual file written + 0 GUI calls -> skip desktop screenshot.
    shots2, has_img2, text2, tel2 = await _run_case(
        use_provider=True, write_visual_file=True, call_gui_tool=False
    )
    assert shots2 == 0 and has_img2 is False and "frame:final_screen" not in text2
    assert tel2["verdicts"][0]["verifier_attached_final_screen"] is False

    # Case 3: Provider wired + GUI tool called (even with visual file) -> attach frame:final_screen!
    shots3, has_img3, text3, tel3 = await _run_case(
        use_provider=True, write_visual_file=True, call_gui_tool=True
    )
    assert shots3 == 1 and has_img3 is True
    assert '"frame:final_screen" (image): Final desktop screenshot' in text3
    assert tel3["verdicts"][0]["verifier_attached_final_screen"] is True

    # MINOR-2 regression: _can_send_verifier_images() checks effective_model,
    # so a text-only active fallback suppresses frame:final_screen even when
    # the primary model supports images.
    from local_operator.harness.types import ModelSpec

    fb_ws = tmp_path / "ws_text_fallback"
    fb_ws.mkdir()
    fb_sess = _make_session(
        tmp_path / "sess_text_fallback",
        _ScopedTreeStream(lambda _r: _usage_text_turn("ok")),
        tools=_make_workspace_tools(fb_ws),
        cwd=fb_ws,
    )
    try:
        assert fb_sess._can_send_verifier_images() is True
        fb_sess._active_fallback = ModelSpec(
            provider="test",
            model_id="text-only-fallback",
            context_window=100_000,
            supports_images=False,
            supports_images_stated=True,
        )
        assert fb_sess._can_send_verifier_images() is False
    finally:
        await fb_sess.dispose()


@pytest.mark.asyncio
async def test_selective_round2_recheck_fires_on_multi_unmet_caps_r2_repair_at_8_and_hard_latches(
    tmp_path: Path, config_dir: Path
) -> None:
    """When Round 1 returns >= 2 UNMET items and budgets allow (>=90s, >=$0.40),
    Round 2 fires with ``CRITIC_V2_RECHECK_LIMITS`` (2 cmds / 4 reqs / 45s),
    scopes strictly to Round 1's UNMET items, and on persistent FAIL bounds
    Round-2 repair with ``ScopedRequestBudget(8, scope='verifier-repair-r2')``
    and hard-latches after Round 2 with a single ``AgentEndEvent``."""
    del config_dir
    from local_operator.harness.verifier import COMPLETION_REPAIR_R2_MAX_REQUESTS

    workspace = tmp_path / "ws_r2"
    workspace.mkdir()
    parent_step = 0
    r2_repair_steps = 0
    saw_r2_budget_refusal = False
    r2_prompts: list[str] = []

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal parent_step, r2_repair_steps, saw_r2_budget_refusal
        if is_verifier(request):
            prompt0 = first_user_text(request)
            if "ROUND-2 UNMET-ONLY RECHECK" in prompt0:
                if not any(m.role in ("tool", "toolResult") for m in request.messages):
                    r2_prompts.append(prompt0)
                    return tool_turn("inspect_target", {"command": "cat a.txt"})
                # Persistent FAIL on one remaining item in Round 2.
                return text_turn(
                    json.dumps(
                        {
                            "requirements": [
                                {
                                    "requirement": "a.txt must equal 42",
                                    "status": "MET",
                                    "modality": "text",
                                    "evidence_ids": ["inspection-1"],
                                    "findings": "a.txt now holds 42.",
                                },
                                {
                                    "requirement": "b.txt must equal 99",
                                    "status": "UNMET",
                                    "modality": "text",
                                    "evidence_ids": ["inspection-1"],
                                    "findings": "b.txt still holds 1 instead of 99.",
                                },
                            ]
                        }
                    )
                )
            # Round 1: 2 non-visual UNMET items -> eligible for Round 2!
            if not any(m.role in ("tool", "toolResult") for m in request.messages):
                return tool_turn("inspect_target", {"command": "ls"})
            return text_turn(
                json.dumps(
                    {
                        "requirements": [
                            {
                                "requirement": "a.txt must equal 42",
                                "status": "UNMET",
                                "modality": "text",
                                "evidence_ids": ["inspection-1"],
                                "findings": "a.txt is 0.",
                            },
                            {
                                "requirement": "b.txt must equal 99",
                                "status": "UNMET",
                                "modality": "text",
                                "evidence_ids": ["inspection-1"],
                                "findings": "b.txt is 1.",
                            },
                        ]
                    }
                )
            )

        parent_step += 1
        if parent_step == 1:
            return _usage_tool_turn("write", {"path": "a.txt", "content": "0"}, call_id="r2-1")
        if parent_step == 2:
            return _usage_tool_turn("write", {"path": "b.txt", "content": "1"}, call_id="r2-2")
        if parent_step == 3:
            return _usage_tool_turn("read", {"path": "a.txt"}, call_id="r2-3")
        if parent_step == 4:
            return _usage_text_turn("Initial work complete.")
        if parent_step == 5:
            # Round-1 repair fixes only a.txt cleanly (2 requests total).
            return _usage_tool_turn("write", {"path": "a.txt", "content": "42"}, call_id="r2-4")
        if parent_step == 6:
            return _usage_text_turn("Fixed a.txt.")

        # Round-2 repair keeps calling tools until ScopedRequestBudget(8) refuses!
        r2_repair_steps += 1
        tool_texts = [m.text or "" for m in request.messages if m.role == "tool"]
        if any("Repair request budget reached" in t for t in tool_texts):
            saw_r2_budget_refusal = True
            return _usage_text_turn("Hit Round-2 repair budget cap.")
        return _usage_tool_turn(
            "write",
            {"path": "b.txt", "content": f"try-{r2_repair_steps}"},
            call_id=f"r2rep-{r2_repair_steps}",
        )

    stream = _ScopedTreeStream(reply)
    session = _make_session(
        tmp_path / "sess_r2",
        stream,
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
    )
    session.set_completion_verification("auto", effort="medium")
    session.set_completion_verification_context(
        remaining_wall_s_provider=lambda: 200.0,
        remaining_usd_provider=lambda: 1.50,
    )
    agent_ends: list[AgentEndEvent] = []
    session.subscribe(lambda ev: agent_ends.append(ev) if isinstance(ev, AgentEndEvent) else None)
    try:
        await session.prompt("Write a.txt=42 and b.txt=99.")
    finally:
        await session.dispose()

    # Single AgentEndEvent across Round 1 + R1 repair + Round 2 + R2 repair.
    assert len(agent_ends) == 1
    assert len(r2_prompts) == 1
    assert "at most 2 commands" in r2_prompts[0]
    assert "a.txt must equal 42" in r2_prompts[0]
    assert "b.txt must equal 99" in r2_prompts[0]
    assert saw_r2_budget_refusal is True
    assert r2_repair_steps == COMPLETION_REPAIR_R2_MAX_REQUESTS == 8
    assert session._scoped_request_budgets == []
    assert stream._scoped_request_budgets == []

    tel = session.completion_verification_telemetry
    assert len(tel["verdicts"]) == 2
    assert tel["verdicts"][0]["round"] == 1
    assert tel["verdicts"][0]["repair_requests"] == 2
    assert tel["verdicts"][1]["round"] == 2
    assert tel["verdicts"][1]["trigger_reason"] == "recheck-round-2"
    assert tel["verdicts"][1]["repair_requests"] == 8
    assert tel["verdicts"][1]["repair_budget_hit"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rem_wall", "rem_usd"),
    [
        (89.0, 1.00),  # wall below 90s gate -> skip Round 2
        (200.0, 0.39),  # usd below $0.40 gate -> skip Round 2
    ],
)
async def test_selective_round2_recheck_skips_when_wall_or_usd_below_threshold(
    tmp_path: Path, config_dir: Path, rem_wall: float, rem_usd: float
) -> None:
    del config_dir
    workspace = tmp_path / f"ws_skip_{int(rem_wall)}_{int(rem_usd * 100)}"
    workspace.mkdir()
    parent_step = 0
    verifier_rounds = 0
    # Provide ample budget for Round 1 (>120s, >$0.35), then tighten before Round 2!
    r1_done = False

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal parent_step, verifier_rounds, r1_done
        if is_verifier(request):
            if not any(m.role in ("tool", "toolResult") for m in request.messages):
                verifier_rounds += 1
                return tool_turn("inspect_target", {"command": "ls"})
            r1_done = True
            return text_turn(
                json.dumps(
                    {
                        "requirements": [
                            {
                                "requirement": "item 1",
                                "status": "UNMET",
                                "modality": "text",
                                "evidence_ids": ["inspection-1"],
                                "findings": "bad 1",
                            },
                            {
                                "requirement": "item 2",
                                "status": "UNMET",
                                "modality": "text",
                                "evidence_ids": ["inspection-1"],
                                "findings": "bad 2",
                            },
                        ]
                    }
                )
            )
        parent_step += 1
        if parent_step == 1:
            return _usage_text_turn("Draft.")
        if parent_step == 2:
            # Round-1 repair turn with measurable cache-read share (800 / 1000 = 0.80).
            return _usage_text_turn(
                "Repaired both items.",
                input_tokens=200,
                cache_read_tokens=800,
                cache_write_tokens=0,
            )
        return _usage_text_turn("Turn 2 reply.")

    stream = _ScopedTreeStream(reply)
    session = _make_session(
        tmp_path / f"sess_skip_{int(rem_wall)}_{int(rem_usd * 100)}",
        stream,
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
    )
    session.set_completion_verification("on", effort="medium")
    session.set_completion_verification_context(
        remaining_wall_s_provider=lambda: rem_wall if r1_done else 300.0,
        remaining_usd_provider=lambda: rem_usd if r1_done else 2.0,
    )
    try:
        await session.prompt("Do work.")
        # MAJOR-2 regression: skipping Round 2 after folding Round-1 repair
        # MUST NOT wipe Round-1 repair_requests / repair_cache_read_share in
        # prompt()'s finally or on Turn-2 reset!
        verdicts_after_t1 = session.completion_verification_telemetry["verdicts"]
        assert len(verdicts_after_t1) == 1
        assert verdicts_after_t1[0]["repair_requests"] == 1
        assert verdicts_after_t1[0]["repair_cache_read_share"] == pytest.approx(0.80)

        # Turn 2 reset must also leave Turn 1's finalized verdict telemetry untouched.
        session.set_completion_verification("off")
        await session.prompt("Follow-up turn.")
    finally:
        await session.dispose()

    assert verifier_rounds == 1
    verdicts_final = session.completion_verification_telemetry["verdicts"]
    assert len(verdicts_final) == 1
    assert verdicts_final[0]["repair_requests"] == 1
    assert verdicts_final[0]["repair_cache_read_share"] == pytest.approx(0.80)


@pytest.mark.asyncio
async def test_verdict_cost_usd_sums_openrouter_observe_rows_and_strips_aggregator_prefix(
    tmp_path: Path, config_dir: Path
) -> None:
    """``verify_completion`` sums recorded per-request ``usd_cost`` across
    ``observe()`` rows into ``VerifierVerdict.cost_usd`` (even for unlisted
    OpenRouter models), and ``_verdict_cost_usd`` strips aggregator vendor
    prefixes (e.g. ``openrouter/anthropic/claude-sonnet-4-6``) on cold memos so
    OpenRouter verdicts never report ``cost_usd=None``."""
    del config_dir
    from local_operator.harness.types import ModelSpec
    from local_operator.harness.verifier import VerifierVerdict
    from local_operator.harness.verifier_evidence import VerifierEvidence
    from local_operator.harness.verifier_tools import build_local_verifier_inspector

    workspace = tmp_path / "ws_cost"
    workspace.mkdir()
    (workspace / "out.txt").write_text("ok\n", encoding="utf-8")

    # 1) Multi-request OpenRouter verifier on an unlisted model ID: per-request
    #    observe() usd_cost rows ($0.012 + $0.008) sum to $0.020!
    def reply(request: ChatRequest) -> list[Any]:
        if not any(m.role in ("tool", "toolResult") for m in request.messages):
            return [
                StreamToolCallDelta(index=0, id="or-1", name="inspect_target"),
                StreamToolCallDelta(index=0, argument_delta=json.dumps({"command": "cat out.txt"})),
                StreamEndEvent(
                    stop_reason="toolUse",
                    usage=Usage(
                        provider="openrouter",
                        input_tokens=4_000,
                        output_tokens=200,
                        usd_cost=0.012,
                    ),
                ),
            ]
        return [
            StreamTextDelta(
                delta=json.dumps(
                    {
                        "requirements": [
                            {
                                "requirement": "out.txt ok",
                                "status": "MET",
                                "modality": "text",
                                "evidence_ids": ["inspection-1"],
                                "findings": "Observed ok.",
                            }
                        ]
                    }
                )
            ),
            StreamEndEvent(
                stop_reason="stop",
                usage=Usage(
                    provider="openrouter",
                    input_tokens=4_500,
                    output_tokens=150,
                    usd_cost=0.008,
                ),
            ),
        ]

    or_model = ModelSpec(
        provider="openrouter",
        model_id="openai/gpt-6.2-unlisted-test",
        context_window=200_000,
    )
    stream = _ScopedTreeStream(reply)
    session = Session(
        model=or_model,
        stream_fn=stream,
        tools=_make_workspace_tools(workspace),
        transcript=Transcript(tmp_path / "sess_or_cost"),
        cwd=str(workspace),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        verdict = await session.verify_completion(
            request="Check out.txt",
            claim="Done.",
            artifact_manifest="Files created/modified:\n- out.txt",
            host_tools=[build_local_verifier_inspector(cwd=workspace)],
            typed_evidence=VerifierEvidence(allow_minor_unverified=True),
            limits=CRITIC_V2_LIMITS,
        )
        assert verdict.status == "PASS"
        assert verdict.cost_usd == pytest.approx(0.020)
        assert session._verdict_cost_usd(verdict) == pytest.approx(0.020)

        # 2) Cold-memo fallback when usd_cost is None on hyphen AND dot-versioned
        #    OpenRouter Anthropic slugs (MAJOR-3 regression: 4.6 / 5.5 -> 4-6 / 5-5)!
        for slug in (
            "openrouter/anthropic/claude-sonnet-4-6",
            "openrouter/anthropic/claude-sonnet-4.6",
            "openrouter/anthropic/claude-sonnet-5.5",
        ):
            no_receipt_verdict = VerifierVerdict(
                status="PASS",
                findings="MET: ok",
                ended_by="verdict",
                model=slug,
                usage={
                    "provider": "openrouter",
                    "input_tokens": 10_000,
                    "cache_read_tokens": 2_000,
                    "output_tokens": 1_000,
                },
            )
            fallback_cost = session._verdict_cost_usd(no_receipt_verdict)
            assert fallback_cost is not None and fallback_cost > 0.0, slug

        # 3) Real RequestFinalObservation mid-check failover uses served_provider /
        #    served_model_id (not nonexistent .model / .model_label attributes)!
        from local_operator.session.request_observation import RequestFinalObservation

        class _FailoverObservationStream(_ScopedTreeStream):
            def fork(self, _name: str) -> "_FailoverObservationStream":
                child = _FailoverObservationStream(self.reply, root=self.root)
                child._scoped_request_budgets = list(self._scoped_request_budgets)
                return child

            def __call__(self, request: ChatRequest, signal: Any):
                root = self.root
                root.requests.append(request)
                root.by_job.setdefault(self.job_id, []).append(request)
                events = self.reply(request)
                stream_self = self

                async def wrapped():
                    last_usage: Usage | None = None
                    try:
                        for event in events:
                            if isinstance(event, StreamEndEvent) and event.usage is not None:
                                last_usage = event.usage
                            yield event
                    finally:
                        obs = RequestFinalObservation(
                            request_id=f"obs-{len(root.rows)}",
                            job_id=stream_self.job_id,
                            actor_role=stream_self.actor_role,
                            requested_provider="openrouter",
                            requested_model_id="openai/unlisted-primary",
                            served_provider="anthropic",
                            served_model_id="claude-sonnet-5-5",
                            served_identity_source="usage_stamp",
                            usage=last_usage,
                            usage_reported=last_usage is not None,
                            usage_coverage="reported_final" if last_usage else "missing",
                            outcome="stop",
                            ok=True,
                        )
                        root.rows.append(obs)
                        for observer in list(root.observers):
                            observer(obs)

                return wrapped()

        failover_stream = _FailoverObservationStream(
            lambda _r: _usage_text_turn(
                json.dumps(
                    {
                        "requirements": [
                            {
                                "requirement": "out.txt ok",
                                "status": "MET",
                                "modality": "text",
                                "evidence_ids": ["frame:ok"],
                                "findings": "Verified.",
                            }
                        ]
                    }
                ),
                provider="anthropic",
                input_tokens=10_000,
                output_tokens=1_000,
            )
        )
        fo_session = Session(
            model=or_model,
            stream_fn=failover_stream,
            tools=_make_workspace_tools(workspace),
            transcript=Transcript(tmp_path / "sess_fo_obs"),
            cwd=str(workspace),
            system_blocks_provider=lambda: ["stable"],
        )
        try:
            from local_operator.harness.verifier_evidence import VerifierEvidenceItem

            fo_verdict = await fo_session.verify_completion(
                request="Check out.txt",
                claim="Done.",
                typed_evidence=VerifierEvidence(
                    items=(VerifierEvidenceItem("frame:ok", TextContent(text="ok")),),
                    allow_minor_unverified=True,
                ),
                limits=CRITIC_V2_LIMITS,
            )
            assert fo_verdict.status == "PASS"
            # Priced from RequestFinalObservation.served_provider/served_model_id
            # (anthropic/claude-sonnet-5-5: 10k * $2/M + 1k * $10/M = $0.030)!
            assert fo_verdict.cost_usd == pytest.approx(0.030)
        finally:
            await fo_session.dispose()

        # 4) When verdict.model is None, falls back to self.model_label (not broken _model.label).
        session._model = ModelSpec(
            provider="openrouter",
            model_id="anthropic/claude-sonnet-4-6",
            context_window=200_000,
        )
        unlabeled_verdict = VerifierVerdict(
            status="PASS",
            findings="MET: ok",
            ended_by="verdict",
            model=None,
            usage={
                "provider": "openrouter",
                "input_tokens": 10_000,
                "output_tokens": 1_000,
            },
        )
        inferred_cost = session._verdict_cost_usd(unlabeled_verdict)
        assert inferred_cost is not None and inferred_cost > 0.0
    finally:
        await session.dispose()
