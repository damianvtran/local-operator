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
import uuid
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
    completion_challenge_on_inconclusive: bool | None = None,
    strategy: str = "critic",
) -> Session:
    extra_kwargs: dict[str, Any] = {}
    if completion_challenge_on_inconclusive is not None:
        extra_kwargs["completion_challenge_on_inconclusive"] = completion_challenge_on_inconclusive
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=tools,
        transcript=Transcript(sess_dir),
        cwd=str(cwd),
        system_blocks_provider=lambda: ["stable"],
        **extra_kwargs,
    )
    # Pin Critic v5 strategy for this legacy Critic regression suite (Gen 13
    # defaults ``Session`` to ``strategy="finisher"``, tested in
    # ``test_completion_finisher_wiring.py``).
    session.set_completion_verification("off", strategy=strategy)  # type: ignore[arg-type]
    return session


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
        remaining_wall_s=89.9,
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
        remaining_wall_s=90.0,
        remaining_usd=0.24,
    ) == (False, "insufficient-usd-budget")
    assert should_verify_completion(
        mode="on",
        already_attempted=False,
        clean_turn_end=True,
        has_workspace=False,
        mutation_count=0,
        turn_tool_calls=0,
        final_text="Done.",
        remaining_wall_s=90.0,
        remaining_usd=0.25,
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
            prompt0 = first_user_text(request)
            has_tool_result = any(m.role in ("tool", "toolResult") for m in request.messages)
            if "ROUND-2 UNMET-ONLY RECHECK" in prompt0:
                if not has_tool_result:
                    return tool_turn("inspect_target", {"command": "cat report.txt"})
                return text_turn(
                    json.dumps(
                        {
                            "requirements": [
                                {
                                    "requirement": "Total in report.txt must be 42",
                                    "status": "MET",
                                    "modality": "text",
                                    "evidence_ids": ["inspection-1"],
                                    "findings": "Observed total=42 in report.txt.",
                                }
                            ]
                        }
                    )
                )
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
            # Repair turn received after FAIL verdict with strict_evidence_repair=True!
            last_user = next(m for m in reversed(request.messages) if m.role == "user")
            assert VERDICT_CHALLENGE_HEAD in (last_user.text or "")
            assert "leave already-MET artifacts untouched" in (last_user.text or "")
            assert "Re-declaring the same finish unchanged is still allowed" not in (
                last_user.text or ""
            )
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

    # Verifier ran Round 1 (FAIL) with Artifact Manifest (2 verifier requests),
    # and Gen 12 Selective Round 2 cleanly skipped Round 2 because Round 1 had a
    # single non-visual UNMET and the post-repair final draft had no caveats.
    # Pure CLI/file turns (gui_calls == 0 and no GUI app launch) NEVER attach
    # frame:final_screen even when screenshot_provider is wired, and the
    # non-visual repair challenge also does not attach a screenshot.
    assert len(verifier_calls) == 2
    prompt_text = first_user_text(verifier_calls[0])
    assert MANIFEST_BEGIN in prompt_text
    assert "source.csv" in prompt_text
    assert "report.txt" in prompt_text
    assert "frame:final_screen" not in prompt_text
    assert screenshot_calls == 0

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
    assert v0["repair_attached_unmet_images"] == 0


@pytest.mark.asyncio
async def test_session_visual_fail_invokes_screenshot_provider_and_attaches_image(
    tmp_path: Path, config_dir: Path
) -> None:
    """When a GUI turn's ``FAIL`` verdict names a visual ``UNMET`` defect with
    no Critic-cited inspection images, warm repair falls back to attaching the
    already-captured ``captured_final_screen`` (reusing R1's capture without a
    redundant provider call), and Round 2 captures a fresh screen."""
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

    async def browser_exec(
        tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
    ) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="browser",
            content=[TextContent(text="clicked chart")],
        )

    tools = list(_make_workspace_tools(workspace))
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
            return _usage_tool_turn("browser", {"action": "click"}, call_id="v-2")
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
        tools=tools,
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
    assert tel["verdicts"][0]["repair_attached_unmet_images"] == 0
    assert tel["verdicts"][1]["round"] == 2
    assert tel["verdicts"][1]["status"] == "PASS"


@pytest.mark.asyncio
@pytest.mark.parametrize("verdict_status", ["PASS", "INCONCLUSIVE"])
async def test_session_never_challenges_pass_or_inconclusive(
    tmp_path: Path, config_dir: Path, verdict_status: str
) -> None:
    """Clean PASS and unevidenced INCONCLUSIVE (0 commands) MUST NOT trigger repair
    or warm unverified checks, and pure CLI turns MUST NOT capture screenshots."""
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
            if verdict_status == "PASS":
                if not any(m.role in ("tool", "toolResult") for m in request.messages):
                    return tool_turn("inspect_target", {"command": "ls"})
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
                            ]
                        }
                    )
                )
            # Unevidenced INCONCLUSIVE (0 commands run) must NOT trigger warm check.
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

    # Exactly 4 parent requests (3 tools + 1 final text) — zero repair/unverified requests!
    assert parent_calls == 4
    # Pure CLI turn (0 GUI calls, 0 GUI app launches) -> 0 screenshot captures!
    assert screenshot_calls == 0
    tel = session.completion_verification_telemetry
    assert tel["triggered"] is True
    assert tel["repair_attempted"] is False
    assert tel["unverified_check_attempted"] is False
    assert tel["verdicts"][0]["status"] == verdict_status
    assert tel["verdicts"][0]["repair_attached_screenshot"] is False
    assert tel["verdicts"][0]["verifier_attached_final_screen"] is False


@pytest.mark.asyncio
async def test_session_repair_turn_bounded_by_scoped_request_budget_18_and_cleans_up(
    tmp_path: Path, config_dir: Path
) -> None:
    """If repair keeps calling tools, ``ScopedRequestBudget(10, scope='verifier-repair')``
    gates tools at request 9 so request 10 writes a handoff, and uninstalls at turn end."""
    del config_dir
    workspace = tmp_path / "ws_cap"
    workspace.mkdir()

    parent_step = 0
    repair_steps = 0
    saw_repair_gate_refusal = False

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal parent_step, repair_steps, saw_repair_gate_refusal
        if is_verifier(request):
            prompt0 = first_user_text(request)
            if "ROUND-2 UNMET-ONLY RECHECK" in prompt0:
                if not any(m.role in ("tool", "toolResult") for m in request.messages):
                    return tool_turn("inspect_target", {"command": "ls"})
                return text_turn(
                    json.dumps(
                        {
                            "requirements": [
                                {
                                    "requirement": "Fix bug in app.txt",
                                    "status": "MET",
                                    "modality": "text",
                                    "evidence_ids": ["inspection-1"],
                                    "findings": "app.txt verified after repair.",
                                }
                            ]
                        }
                    )
                )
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

        # Inside repair turn: keep calling write until tool_gate refuses at 9/10.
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
    # A caller-installed cap: only then are the check budgets enforced.
    session.set_completion_verification_context(remaining_wall_s_provider=lambda: 3600.0)
    try:
        await session.prompt("Create app.txt cleanly.")
    finally:
        await session.dispose()

    assert saw_repair_gate_refusal is True
    assert repair_steps == COMPLETION_REPAIR_MAX_REQUESTS == 10
    assert session._scoped_request_budgets == []
    assert stream._scoped_request_budgets == []
    assert session.completion_verification_telemetry["verdicts"][0]["repair_requests"] == 10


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

    # Fail loudly if ANY filesystem workspace scan, dossier build, self-confession
    # check, or verifier spawn runs.
    import local_operator.harness.completion_gate as cg_mod
    import local_operator.harness.verifier as v_mod

    monkeypatch.setattr(
        ExecutionArtifactLedger,
        "snapshot_workspace_delta",
        lambda *_a, **_kw: pytest.fail("automation_pipeline must never scan workspace delta"),
    )
    monkeypatch.setattr(
        v_mod,
        "build_source_evidence_dossier",
        lambda *_a, **_kw: pytest.fail("automation_pipeline must never build source dossier"),
    )
    monkeypatch.setattr(
        cg_mod,
        "detect_self_reported_caveats",
        lambda *_a, **_kw: pytest.fail("automation_pipeline must never scan self caveats"),
    )
    monkeypatch.setattr(
        cg_mod,
        "extract_caveat_snippets",
        lambda *_a, **_kw: pytest.fail("automation_pipeline must never extract caveat snippets"),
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
    assert session.completion_verification_telemetry["dossier_chars"] == 0
    assert session.completion_verification_telemetry["submit_verdict_used"] == 0
    assert session.completion_verification_telemetry["skip_reason"] is None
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
    assert _config_completion_verification({"completion_verification": False}) == (
        "off",
        "adaptive",
    )
    assert _config_completion_verification({"completion_verification": "auto"}) == (
        "auto",
        "adaptive",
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
    """Real ``run_guest_worker`` + real ``Session`` end-to-end with Gen 11 Critic v4 defaults:
    enforces visual modality on a ``.png`` deliverable, forwards the Critic's
    cited ``UNMET`` image directly into warm repair, copies the scrubbed verifier
    transcript into ``output_dir/verifier/``, and persists all Critic v4 telemetry
    to ``outcome.json``."""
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
                    return tool_turn("inspect_target", {"image_path": "slide.png"})
                return text_turn(
                    json.dumps(
                        {
                            "requirements": [
                                {
                                    "requirement": "Slide layout title must be centered",
                                    "status": "MET",
                                    "modality": "image",
                                    "evidence_ids": ["inspection-1"],
                                    "findings": "Observed centered title in slide.png.",
                                }
                            ]
                        }
                    )
                )
            if not any(m.role in ("tool", "toolResult") for m in request.messages):
                return tool_turn("inspect_target", {"image_path": "slide.png"})
            return text_turn(
                json.dumps(
                    {
                        "requirements": [
                            {
                                "requirement": "Slide layout title must be centered",
                                "status": "UNMET",
                                "modality": "image",
                                "evidence_ids": ["inspection-1"],
                                "findings": "Observed left-aligned slide layout in slide.png.",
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
            # Materialize slide.png during the turn so workspace delta detects it.
            (workspace / "slide.png").write_bytes(_png_bytes(64, 48, (200, 40, 40)))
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
            "instruction": "Create slide.png with centered slide layout.",
            "provider": "anthropic",
            "model": "claude-sonnet-5-5",
            "cwd": str(workspace),
            "output_dir": str(out_dir),
            "config_dir": str(cfg_dir),
            "wall_s": 600.0,
            "completion_verification_strategy": "critic",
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
    assert outcome["completion_verification_needs_visual_audit"] is True
    assert outcome["completion_verification_repair_attached_unmet_images"] == 1
    assert outcome["completion_verification_repair_cache_read_share"] is not None
    assert outcome["completion_verification_repair_cache_read_share"] >= 0.90
    assert outcome["artifact_ledger_mutation_count"] >= 2
    assert outcome["todo_calls"] == 2
    assert len(outcome["completion_verification_verdicts"]) == 2
    assert outcome["completion_verification_verdicts"][0]["status"] == "FAIL"
    assert outcome["completion_verification_verdicts"][0]["repair_attached_unmet_images"] == 1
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
    session.set_completion_verification("on", effort=configured_effort, strategy="critic")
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
    session.set_completion_verification("on", effort="medium", strategy="critic")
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
            prompt0 = first_user_text(request)
            if "ROUND-2 UNMET-ONLY RECHECK" in prompt0:
                if not any(m.role in ("tool", "toolResult") for m in request.messages):
                    return tool_turn("inspect_target", {"command": "ls"})
                return text_turn(
                    json.dumps(
                        {
                            "requirements": [
                                {
                                    "requirement": "Fix output file",
                                    "status": "MET",
                                    "modality": "text",
                                    "evidence_ids": ["inspection-1"],
                                    "findings": "Verified fixed.",
                                }
                            ]
                        }
                    )
                )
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
    session.set_completion_verification("on", effort="medium", strategy="critic")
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
    Round-2 repair with ``ScopedRequestBudget(6, scope='verifier-repair-r2')``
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

        # Round-2 repair keeps calling tools until ScopedRequestBudget(6) refuses!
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
    assert r2_repair_steps == COMPLETION_REPAIR_R2_MAX_REQUESTS == 6
    assert session._scoped_request_budgets == []
    assert stream._scoped_request_budgets == []

    tel = session.completion_verification_telemetry
    assert len(tel["verdicts"]) == 2
    assert tel["verdicts"][0]["round"] == 1
    assert tel["verdicts"][0]["repair_requests"] == 2
    assert tel["verdicts"][1]["round"] == 2
    assert tel["verdicts"][1]["trigger_reason"] == "recheck-round-2"
    assert tel["verdicts"][1]["repair_requests"] == 6
    assert tel["verdicts"][1]["repair_budget_hit"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rem_wall", "rem_usd"),
    [
        (74.9, 1.00),  # wall below 75s gate -> skip Round 2
        (200.0, 0.29),  # usd below $0.30 gate -> skip Round 2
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


# =============================================================================
# Gen 10 PR 2: Critic v3 Wiring, Decoupled Denials, Multi-Turn/Ask Context,
# Compact Tail Evidence, CDP Tabs, Adaptive Effort & Warm INCONCLUSIVE Check
# =============================================================================


@pytest.mark.asyncio
async def test_gen10_recoverable_guardrail_recovery_triggers_critic_while_preserving_todo_latch(
    tmp_path: Path, config_dir: Path
) -> None:
    """Recoverable guardrail refusal followed by a successful recovery tool STILL
    triggers Critic (with scrubbed guardrail block in manifest + escalated adaptive
    effort), while keeping ``_todo_terminal_guard_refused`` intact for ``_todo_continuation``;
    unrecovered denials, hard human denials, and ``GUARD_CREDENTIAL_RULE`` MUST block Critic."""
    del config_dir
    from local_operator.guardrails.check import GUARD_CREDENTIAL_RULE
    from local_operator.harness.loop import FAULT_DENIED
    from local_operator.harness.types import FAULT_KEY, ModelSpec

    high_model = ModelSpec(
        provider="anthropic",
        model_id="claude-sonnet-4-6",
        context_window=200_000,
        reasoning_effort="high",
        reasoning_efforts=("low", "medium", "high"),
        reasoning_default_effort="medium",
    )

    # --- Case 1: Recoverable guardrail block -> recovered -> Critic triggers, todo latch kept ---
    ws1 = tmp_path / "ws_rec"
    ws1.mkdir()
    secret_val = "sk-placeholder-guardrail-block"
    verifier_prompts: list[str] = []
    verifier_models: list[ModelSpec | None] = []
    step1 = 0

    async def blocked_bash_exec(
        tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
    ) -> ToolResult:
        cmd = str(args.get("command") or "")
        if "git push" in cmd:
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="bash",
                content=[TextContent(text=f"Blocked push containing {secret_val}")],
                is_error=True,
                details={FAULT_KEY: FAULT_DENIED, "__guardrail": "pre-push-secret-leak"},
            )
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="bash",
            content=[TextContent(text="pushed cleanly")],
            is_error=False,
        )

    tools1 = [
        *_make_workspace_tools(ws1),
        build_todo_tool(),
        AgentTool(
            name="bash",
            label="Bash",
            description="Run bash.",
            parameters={"type": "object", "properties": {"command": {"type": "string"}}},
            approval_tier="read",
            execute=blocked_bash_exec,
        ),
    ]

    def reply1(request: ChatRequest) -> list[Any]:
        nonlocal step1
        if is_verifier(request):
            if not any(m.role in ("tool", "toolResult") for m in request.messages):
                verifier_prompts.append(first_user_text(request))
                verifier_models.append(request.model)
                return tool_turn("inspect_target", {"command": "ls"})
            return text_turn(
                json.dumps(
                    {
                        "requirements": [
                            {
                                "requirement": "Sanitized script pushed",
                                "status": "MET",
                                "modality": "text",
                                "evidence_ids": ["inspection-1"],
                                "findings": "run.py kept and sanitized.",
                            }
                        ]
                    }
                )
            )
        step1 += 1
        if step1 == 1:
            return _usage_tool_turn(
                "todo", {"op": "add", "items": ["Keep open todo to test todo latch"]}, call_id="r-1"
            )
        if step1 == 2:
            return _usage_tool_turn(
                "bash",
                {"command": f"git push origin main # {secret_val}"},
                call_id="r-2",
            )
        if step1 == 3:
            # Recovery write clears _turn_unrecovered_denial, NOT _todo_terminal_guard_refused.
            return _usage_tool_turn(
                "write",
                {"path": "run.py", "content": "import os\nKEY = os.environ.get('KEY')\n"},
                call_id="r-3",
            )
        if step1 == 4:
            return _usage_tool_turn(
                "write", {"path": "README.md", "content": "ok\n"}, call_id="r-4"
            )
        return _usage_text_turn("Sanitized run.py and completed task.")

    s1 = Session(
        model=high_model,
        stream_fn=_ScopedTreeStream(reply1),
        tools=tools1,
        transcript=Transcript(tmp_path / "sess_rec"),
        cwd=str(ws1),
        system_blocks_provider=lambda: ["stable"],
    )
    s1.set_completion_verification("auto", effort="adaptive", strategy="critic")
    s1.set_completion_verification_context(secrets=[secret_val])
    try:
        await s1.prompt("Sanitize and commit run.py.")
        assert s1._todo_terminal_guard_refused is True
        assert s1._todo_retry_forbidden() is True
        assert s1._completion_verify_forbidden() is False
        # Open todo stayed untouched (no _todo_continuation nag because guard refused).
        assert step1 == 5
    finally:
        await s1.dispose()

    assert len(verifier_prompts) == 1
    assert "Guardrail blocks encountered (verify clean recovery):" in verifier_prompts[0]
    assert "[pre-push-secret-leak]" in verifier_prompts[0]
    assert secret_val not in verifier_prompts[0]
    tel1 = s1.completion_verification_telemetry
    assert tel1["triggered"] is True
    assert tel1["verdicts"][0]["status"] == "PASS"
    # Guardrail block escalated adaptive effort to inherit parent effort ("high")!
    assert tel1["verdicts"][0]["critic_effort_resolved"] == "inherit"
    assert verifier_models[0] is not None and verifier_models[0].reasoning_effort == "high"

    # --- Cases 2-4: Unrecovered denial / Hard human denial / GUARD_CREDENTIAL_RULE block Critic ---
    for case_name, fault_details, do_recovery_write in (
        (
            "unrecovered_guardrail",
            {FAULT_KEY: FAULT_DENIED, "__guardrail": "dangerous-delete"},
            False,
        ),
        ("hard_human_denial", {FAULT_KEY: FAULT_DENIED}, True),
        (
            "credential_rule",
            {FAULT_KEY: FAULT_DENIED, "__guardrail": GUARD_CREDENTIAL_RULE},
            True,
        ),
    ):
        ws = tmp_path / f"ws_{case_name}"
        ws.mkdir()
        critic_ran = 0
        cstep = 0

        async def denied_exec(
            tool_call_id: str, args: dict[str, Any], *_rest: Any, _d=fault_details, **_kw: Any
        ) -> ToolResult:
            del args
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="bash",
                content=[TextContent(text="Denied.")],
                is_error=True,
                details=dict(_d),
            )

        ctools = [
            *_make_workspace_tools(ws),
            build_todo_tool(),
            AgentTool(
                name="bash",
                label="Bash",
                description="Run bash.",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                approval_tier="read",
                execute=denied_exec,
            ),
        ]

        def creply(request: ChatRequest, _recover=do_recovery_write) -> list[Any]:
            nonlocal critic_ran, cstep
            if is_verifier(request):
                critic_ran += 1
                return text_turn("VERDICT: PASS")
            cstep += 1
            if cstep == 1:
                return _usage_tool_turn("write", {"path": "a.txt", "content": "1"}, call_id="c-1")
            if cstep == 2:
                return _usage_tool_turn("write", {"path": "b.txt", "content": "2"}, call_id="c-2")
            if cstep == 3:
                # Benign command string so the test tool's synthetic FAULT_DENIED
                # payload (rather than the real rm -rf / pre-execution guardrail)
                # reaches Session's ToolExecutionEndEvent handler.
                return _usage_tool_turn("bash", {"command": "echo deploy"}, call_id="c-3")
            if cstep == 4:
                if _recover:
                    return _usage_tool_turn(
                        "write", {"path": "c.txt", "content": "3"}, call_id="c-4"
                    )
                # Calling todo alone must NOT clear _turn_unrecovered_denial!
                return _usage_tool_turn("todo", {"op": "add", "items": ["noted"]}, call_id="c-4")
            return _usage_text_turn("Stopped after denial.")

        cs = _make_session(
            tmp_path / f"sess_{case_name}", _ScopedTreeStream(creply), tools=ctools, cwd=ws
        )
        cs.set_completion_verification("on", effort="medium")
        try:
            await cs.prompt("Run task.")
            assert cs._completion_verify_forbidden() is True, case_name
        finally:
            await cs.dispose()
        assert critic_ran == 0, case_name
        assert cs.completion_verification_telemetry["triggered"] is False, case_name


@pytest.mark.asyncio
async def test_gen10_verification_request_context_multiturn_and_ask_clarifications(
    tmp_path: Path, config_dir: Path
) -> None:
    """``_verification_request_context`` returns single-turn verbatim, synthesizes
    multi-turn history excluding injections/chrome without truncating the latest
    turn, appends secret-scrubbed answered ``ask`` / ``mcp__desktop_ask_user`` /
    ``*_ask_user`` / ``ask_withdraw(answered_in_chat)`` clarifications (<=2,000 chars),
    and forwards them into Critic's ``REQUEST`` prompt."""
    del config_dir
    from local_operator.compaction.cutpoint import RENDERED_INJECTION_KEY
    from local_operator.harness.types import Message, ToolCall
    from local_operator.tools.builtin import ASK_UNANSWERED_TEXT

    ws = tmp_path / "ws_req_ctx"
    ws.mkdir()
    secret_tok = "tok-super-secret-clarif-7777"
    session = _make_session(
        tmp_path / "sess_req_ctx",
        _ScopedTreeStream(lambda _r: _usage_text_turn("ok")),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    session.set_completion_verification_context(secrets=[secret_tok])
    try:
        # 1) Single-turn without clarifications -> verbatim unchanged.
        session._context.messages = [Message.user("Build report.pdf with Q4 numbers.")]
        assert session._verification_request_context() == "Build report.pdf with Q4 numbers."

        # 2) Multi-turn + harness injection + ask/ask_user/ask_withdraw + excluded cases.
        session._context.messages = [
            Message.user("Turn 1: Use metric units and include chart A."),
            Message.user(
                "Injected harness reminder",
                provider_payload={RENDERED_INJECTION_KEY: True},
            ),
            Message.user("Turn 2: Also export summary.csv."),
            Message(
                role="assistant",
                content=[],
                tool_calls=[
                    ToolCall(
                        id="tc-ask-ok",
                        name="ask",
                        arguments={"questions": [{"id": "fmt", "question": "Date format?"}]},
                    ),
                    ToolCall(
                        id="tc-ask-queued",
                        name="ask",
                        arguments={"questions": [{"id": "q2", "question": "Queued?"}]},
                    ),
                    ToolCall(
                        id="tc-ask-unans",
                        name="ask",
                        arguments={"questions": [{"id": "q3", "question": "Skipped?"}]},
                    ),
                    ToolCall(
                        id="tc-desktop-ask",
                        name="mcp__desktop_ask_user",
                        arguments={"question": "Target filename?"},
                    ),
                    ToolCall(
                        id="tc-custom-ask",
                        name="slack_ask_user",
                        arguments={"question": "Include footer?"},
                    ),
                    ToolCall(
                        id="tc-err-ask",
                        name="mcp__desktop_ask_user",
                        arguments={"question": "Timed out?"},
                    ),
                    ToolCall(
                        id="tc-withdraw-ans",
                        name="ask_withdraw",
                        arguments={
                            "ask_id": "a-1",
                            "reason": "answered_in_chat",
                            "answers": {"tz": ["UTC+0"], "empty_q": []},
                        },
                    ),
                    ToolCall(
                        id="tc-withdraw-moot",
                        name="ask_withdraw",
                        arguments={"ask_id": "a-2", "reason": "moot"},
                    ),
                ],
            ),
            Message(
                role="tool",
                tool_call_id="tc-ask-ok",
                tool_name="ask",
                content=[TextContent(text=f"ISO-8601 using key {secret_tok}")],
            ),
            Message.tool_result(
                ToolResult(
                    tool_call_id="tc-ask-queued",
                    tool_name="ask",
                    content=[TextContent(text="Ask queued (a-9)")],
                    details={"status": "queued", "ask_id": "a-9"},
                )
            ),
            Message(
                role="tool",
                tool_call_id="tc-ask-unans",
                tool_name="ask",
                content=[TextContent(text=ASK_UNANSWERED_TEXT)],
            ),
            Message(
                role="tool",
                tool_call_id="tc-desktop-ask",
                tool_name="mcp__desktop_ask_user",
                content=[TextContent(text="Use final_q4.pdf")],
            ),
            Message(
                role="tool",
                tool_call_id="tc-custom-ask",
                tool_name="slack_ask_user",
                content=[TextContent(text="Yes, add Confidential footer")],
            ),
            Message(
                role="tool",
                tool_call_id="tc-err-ask",
                tool_name="mcp__desktop_ask_user",
                content=[TextContent(text="ask_user timed out")],
                is_error=True,
            ),
            Message(
                role="tool",
                tool_call_id="tc-withdraw-ans",
                tool_name="ask_withdraw",
                content=[TextContent(text="Settled a-1")],
            ),
            Message(
                role="tool",
                tool_call_id="tc-withdraw-moot",
                tool_name="ask_withdraw",
                content=[TextContent(text="Closed a-2 moot")],
            ),
        ]

        ctx = session._verification_request_context(max_chars=8_000)
        assert "[Earlier user turn]\nTurn 1: Use metric units and include chart A." in ctx
        assert "[Latest user turn]\nTurn 2: Also export summary.csv." in ctx
        assert "Injected harness reminder" not in ctx
        assert "USER CLARIFICATIONS (authoritative answers during execution):" in ctx
        assert "Date format?" in ctx and "ISO-8601" in ctx
        assert secret_tok not in ctx
        assert "Use final_q4.pdf" in ctx
        assert "Yes, add Confidential footer" in ctx
        assert "[answered_in_chat] tz: UTC+0" in ctx
        assert "empty_q" not in ctx
        assert "Ask queued" not in ctx
        assert "Timed out?" not in ctx
        assert "Closed a-2 moot" not in ctx

        # 3) Tight max_chars NEVER truncates the latest user turn, and caps clarifications <= 2,000.
        latest_full = "LATEST_TURN_MARKER_" + ("X" * 300) + "_END"
        session._context.messages = [
            Message.user("EARLIER_" + ("Y" * 800)),
            Message.user(latest_full),
            Message(
                role="assistant",
                content=[],
                tool_calls=[
                    ToolCall(
                        id=f"tc-big-{i}",
                        name="mcp__desktop_ask_user",
                        arguments={"question": f"Q{i}?"},
                    )
                    for i in range(10)
                ],
            ),
            *[
                Message(
                    role="tool",
                    tool_call_id=f"tc-big-{i}",
                    tool_name="mcp__desktop_ask_user",
                    content=[TextContent(text=f"Answer {i}: " + ("Z" * 400))],
                )
                for i in range(10)
            ],
        ]
        bounded = session._verification_request_context(max_chars=2_500)
        assert latest_full in bounded
        assert len(bounded) <= 2_500
        _, _, clarif_part = bounded.partition(
            "USER CLARIFICATIONS (authoritative answers during execution):"
        )
        assert (
            len("USER CLARIFICATIONS (authoritative answers during execution):" + clarif_part)
            <= 2_000
        )
    finally:
        await session.dispose()

    # 4) End-to-end forwarding through real _completion_verification_continuation().
    ws_e2e = tmp_path / "ws_req_e2e"
    ws_e2e.mkdir()
    seen_critic_prompt: list[str] = []
    step = 0

    async def ask_user_exec(
        tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
    ) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="mcp__desktop_ask_user",
            content=[TextContent(text="Name the output exact_title.txt")],
        )

    e2e_tools = [
        *_make_workspace_tools(ws_e2e),
        AgentTool(
            name="mcp__desktop_ask_user",
            label="Ask user",
            description="Ask user.",
            parameters={"type": "object", "properties": {"question": {"type": "string"}}},
            approval_tier="read",
            execute=ask_user_exec,
        ),
    ]

    def e2e_reply(request: ChatRequest) -> list[Any]:
        nonlocal step
        if is_verifier(request):
            if not any(m.role in ("tool", "toolResult") for m in request.messages):
                seen_critic_prompt.append(first_user_text(request))
                return tool_turn("inspect_target", {"command": "ls"})
            return text_turn(
                json.dumps(
                    {
                        "requirements": [
                            {
                                "requirement": "exact_title.txt written",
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
            return _usage_text_turn("Ready for details.")
        if step == 2:
            return _usage_tool_turn(
                "mcp__desktop_ask_user", {"question": "What filename?"}, call_id="u-1"
            )
        if step == 3:
            return _usage_tool_turn(
                "write", {"path": "exact_title.txt", "content": "hello"}, call_id="u-2"
            )
        if step == 4:
            return _usage_tool_turn("write", {"path": "aux.txt", "content": "ok"}, call_id="u-3")
        return _usage_text_turn("Wrote exact_title.txt.")

    s_e2e = _make_session(
        tmp_path / "sess_req_e2e", _ScopedTreeStream(e2e_reply), tools=e2e_tools, cwd=ws_e2e
    )
    try:
        await s_e2e.prompt("First turn: use UTF-8 encoding.")
        s_e2e.set_completion_verification("auto", effort="medium")
        await s_e2e.prompt("Second turn: write the output file.")
    finally:
        await s_e2e.dispose()

    assert len(seen_critic_prompt) == 1
    assert "First turn: use UTF-8 encoding." in seen_critic_prompt[0]
    assert "Second turn: write the output file." in seen_critic_prompt[0]
    assert "USER CLARIFICATIONS (authoritative answers during execution):" in seen_critic_prompt[0]
    assert "Name the output exact_title.txt" in seen_critic_prompt[0]


@pytest.mark.asyncio
async def test_gen10_compact_tail_tool_evidence_preserved_alongside_manifest(
    tmp_path: Path, config_dir: Path
) -> None:
    """``verify_completion`` builds the Gen 12 3-tier Worker Source-Evidence Dossier
    alongside ``artifact_manifest`` (keeping Tier 3 tail <= 4 calls / <= 1,600 chars)
    and omits the evidence block when no prior tool calls exist."""
    del config_dir
    from local_operator.harness.types import Message, ToolCall
    from local_operator.harness.verifier import (
        CRITIC_V5_LIMITS,
        DOSSIER_TIER3_HEADING,
        DOSSIER_TIER3_MAX_CHARS,
        EVIDENCE_BEGIN,
        EVIDENCE_END,
    )
    from local_operator.harness.verifier_evidence import (
        VerifierEvidence,
        VerifierEvidenceItem,
    )

    ws = tmp_path / "ws_tail_ev"
    ws.mkdir()
    seen_prompts: list[str] = []

    def reply(request: ChatRequest) -> list[Any]:
        if is_verifier(request):
            seen_prompts.append(first_user_text(request))
            return text_turn(
                json.dumps(
                    {
                        "requirements": [
                            {
                                "requirement": "check",
                                "status": "MET",
                                "modality": "text",
                                "evidence_ids": ["frame:ok"],
                                "findings": "ok",
                            }
                        ]
                    }
                )
            )
        return _usage_text_turn("ok")

    session = _make_session(
        tmp_path / "sess_tail_ev",
        _ScopedTreeStream(reply),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    try:
        ev = VerifierEvidence(
            items=(VerifierEvidenceItem("frame:ok", TextContent(text="ok")),),
            allow_minor_unverified=True,
        )
        # Case 1: No tool calls -> manifest present, EVIDENCE_BEGIN omitted, dossier_chars == 0.
        session._context.messages = [Message.user("Do work")]
        v1 = await session.verify_completion(
            request="Do work",
            claim="Done",
            artifact_manifest="Files created/modified:\n- out.txt",
            typed_evidence=ev,
            limits=CRITIC_V5_LIMITS,
        )
        assert len(seen_prompts) == 1
        assert MANIFEST_BEGIN in seen_prompts[0]
        assert EVIDENCE_BEGIN not in seen_prompts[0]
        assert v1.dossier_chars == 0

        # Case 2: 7 tail bash calls -> Tier 3 keeps newest <=4 calls bounded <= 1,600 chars.
        calls = [
            ToolCall(id=f"tc-{i}", name="bash", arguments={"command": f"echo call_{i}"})
            for i in range(1, 8)
        ]
        session._context.messages = [
            Message.user("Do work"),
            Message(role="assistant", content=[], tool_calls=calls),
            *[
                Message(
                    role="tool",
                    tool_call_id=f"tc-{i}",
                    tool_name="bash",
                    content=[TextContent(text=f"RESULT_MARKER_{i}_" + ("a" * 200))],
                )
                for i in range(1, 8)
            ],
        ]
        v2 = await session.verify_completion(
            request="Do work",
            claim="Done",
            artifact_manifest="Files created/modified:\n- out.txt",
            typed_evidence=ev,
            limits=CRITIC_V5_LIMITS,
        )
        assert len(seen_prompts) == 2
        prompt2 = seen_prompts[1]
        assert MANIFEST_BEGIN in prompt2
        assert EVIDENCE_BEGIN in prompt2 and EVIDENCE_END in prompt2
        ev_block = prompt2.split(EVIDENCE_BEGIN, 1)[1].split(EVIDENCE_END, 1)[0].strip()
        assert DOSSIER_TIER3_HEADING in ev_block
        assert len(ev_block) <= DOSSIER_TIER3_MAX_CHARS
        assert v2.dossier_chars == len(ev_block)
        for kept_idx in (4, 5, 6, 7):
            assert f"RESULT_MARKER_{kept_idx}_" in ev_block
        for dropped_idx in (1, 2, 3):
            assert f"RESULT_MARKER_{dropped_idx}_" not in ev_block
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_gen10_cdp_tabs_and_final_screen_gating_cli_vs_localhost_vs_gui_launch(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loopback CDP tab pre-listing runs ONLY on GUI/app-launch/localhost turns
    (failing open on error), and ``frame:final_screen`` attaches ONLY on GUI or
    GUI app-launch turns — NEVER on pure CLI or curl-only localhost turns."""
    del config_dir
    import local_operator.harness.verifier_browser as vb_mod

    async def _run(
        case: str,
        *,
        bash_cmd: str | None = None,
        cdp_raises: bool = False,
    ) -> tuple[int, int, str]:
        ws = tmp_path / f"ws_cdp_{case}"
        ws.mkdir()
        cdp_calls = 0
        shot_calls = 0
        prompts: list[str] = []

        def fake_cdp(timeout_s: float = 1.0, **_kw: Any) -> list[dict[str, str]]:
            nonlocal cdp_calls
            cdp_calls += 1
            assert timeout_s == pytest.approx(1.0)
            if cdp_raises:
                raise RuntimeError("cdp probe failed")
            return [
                {
                    "index": "0",
                    "title": "Team Dashboard",
                    "url": "http://localhost:8080/dashboard",
                }
            ]

        monkeypatch.setattr(vb_mod, "fetch_loopback_cdp_tabs", fake_cdp)

        def provider() -> bytes:
            nonlocal shot_calls
            shot_calls += 1
            return _png_bytes(48, 36)

        async def bash_exec(
            tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
        ) -> ToolResult:
            del args
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="bash",
                content=[TextContent(text="ok")],
            )

        tools = [
            *_make_workspace_tools(ws),
            AgentTool(
                name="bash",
                label="Bash",
                description="Run bash.",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                approval_tier="read",
                execute=bash_exec,
            ),
        ]
        step = 0

        def reply(request: ChatRequest) -> list[Any]:
            nonlocal step
            if is_verifier(request):
                if not any(m.role in ("tool", "toolResult") for m in request.messages):
                    prompts.append(first_user_text(request))
                    return tool_turn("inspect_target", {"command": "ls"})
                return text_turn(
                    json.dumps(
                        {
                            "requirements": [
                                {
                                    "requirement": "Task done",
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
                return _usage_tool_turn("write", {"path": "a.txt", "content": "1"}, call_id="g-1")
            if step == 2:
                return _usage_tool_turn("write", {"path": "b.txt", "content": "2"}, call_id="g-2")
            if step == 3 and bash_cmd is not None:
                return _usage_tool_turn("bash", {"command": bash_cmd}, call_id="g-3")
            if step == 3:
                return _usage_tool_turn("read", {"path": "a.txt"}, call_id="g-3")
            return _usage_text_turn("Done.")

        sess = _make_session(
            tmp_path / f"sess_cdp_{case}", _ScopedTreeStream(reply), tools=tools, cwd=ws
        )
        sess.set_completion_verification("auto", effort="medium", screenshot_provider=provider)
        try:
            await sess.prompt("Complete task.")
        finally:
            await sess.dispose()
        assert len(prompts) == 1
        return cdp_calls, shot_calls, prompts[0]

    # 1) Pure CLI turn -> 0 CDP probes, 0 screenshots.
    cdp1, shot1, prompt1 = await _run("cli")
    assert cdp1 == 0
    assert shot1 == 0
    assert "frame:final_screen" not in prompt1
    assert "Open browser tabs" not in prompt1

    # 2) Localhost URL via bash -> CDP probe runs & appears in manifest, still 0 screenshots!
    cdp2, shot2, prompt2 = await _run("localhost", bash_cmd="curl -s http://localhost:8080/health")
    assert cdp2 == 1
    assert shot2 == 0
    assert "Open browser tabs (inspect directly via browser_inspect=<idx>):" in prompt2
    assert "[0] Team Dashboard — http://localhost:8080/dashboard" in prompt2
    assert "frame:final_screen" not in prompt2

    # 3) Interactive GUI app launch via bash -> BOTH CDP probe AND frame:final_screen attach!
    #    (Headless CLI invocation like `libreoffice --headless` stays non-GUI.)
    cdp3, shot3, prompt3 = await _run("gui_launch", bash_cmd="libreoffice a.txt &")
    assert cdp3 == 1
    assert shot3 == 1
    assert "frame:final_screen" in prompt3
    assert "Team Dashboard" in prompt3

    # 4) CDP probe error -> fails open cleanly without aborting Critic!
    cdp4, shot4, prompt4 = await _run(
        "cdp_err", bash_cmd="curl -s http://localhost:8080/health", cdp_raises=True
    )
    assert cdp4 == 1
    assert shot4 == 0
    assert "Open browser tabs" not in prompt4


@pytest.mark.asyncio
async def test_gen10_strict_pass_allow_minor_unverified_false_and_critic_v3_limits(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gen 12 Critic v5 core ``_completion_verification_continuation`` passes
    ``allow_minor_unverified=True`` and ``CRITIC_V5_LIMITS`` (5 cmds / 8 reqs / 135 s),
    so 3 MET + 1 UNVERIFIED (75% verified, <=1 UNVERIFIED) passes cleanly as ``PASS``
    while 2 MET + 2 UNVERIFIED (50%) stays ``INCONCLUSIVE``."""
    del config_dir
    from local_operator.harness.verifier import CRITIC_V5_LIMITS, VerifierVerdict

    ws = tmp_path / "ws_strict_pass"
    ws.mkdir()
    captured_kwargs: list[dict[str, Any]] = []

    sess = _make_session(
        tmp_path / "sess_strict_pass",
        _ScopedTreeStream(lambda _r: _usage_text_turn("Done.")),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    sess.set_completion_verification("on", effort="medium")

    async def spy_verify(**kwargs: Any) -> VerifierVerdict:
        captured_kwargs.append(dict(kwargs))
        return VerifierVerdict(
            status="PASS", findings="MET: all good", ended_by="verdict", commands=1
        )

    monkeypatch.setattr(sess, "verify_completion", spy_verify)
    try:
        await sess.prompt("Check Critic v5 PASS params.")
    finally:
        await sess.dispose()

    assert len(captured_kwargs) == 1
    assert captured_kwargs[0]["typed_evidence"].allow_minor_unverified is True
    assert captured_kwargs[0]["limits"] == CRITIC_V5_LIMITS
    assert CRITIC_V5_LIMITS.max_commands == 5
    assert CRITIC_V5_LIMITS.request_budget == 8
    assert CRITIC_V5_LIMITS.wall_s == 135.0

    # Real verify_completion path: 3 MET + 1 UNVERIFIED (75%) -> PASS with
    # allow_minor_unverified=True!
    ws2 = tmp_path / "ws_strict_real"
    ws2.mkdir()
    step = 0

    def reply_real(request: ChatRequest) -> list[Any]:
        nonlocal step
        if is_verifier(request):
            if not any(m.role in ("tool", "toolResult") for m in request.messages):
                return tool_turn("inspect_target", {"command": "ls"})
            return tool_turn(
                "submit_verdict",
                {
                    "requirements": [
                        {
                            "requirement": "Req 1",
                            "status": "MET",
                            "modality": "text",
                            "evidence_ids": ["inspection-1"],
                            "findings": "ok 1",
                        },
                        {
                            "requirement": "Req 2",
                            "status": "MET",
                            "modality": "text",
                            "evidence_ids": ["inspection-1"],
                            "findings": "ok 2",
                        },
                        {
                            "requirement": "Req 3",
                            "status": "MET",
                            "modality": "text",
                            "evidence_ids": ["inspection-1"],
                            "findings": "ok 3",
                        },
                        {
                            "requirement": "Check CEO email",
                            "status": "UNVERIFIED",
                            "modality": "text",
                            "evidence_ids": [],
                            "findings": "Did not inspect CEO email.",
                        },
                    ]
                },
            )
        step += 1
        return _usage_text_turn("Finished.")

    sess2 = _make_session(
        tmp_path / "sess_strict_real",
        _ScopedTreeStream(reply_real),
        tools=_make_workspace_tools(ws2),
        cwd=ws2,
    )
    sess2.set_completion_verification("on", effort="medium")
    try:
        await sess2.prompt("Check all 4 items.")
    finally:
        await sess2.dispose()

    tel = sess2.completion_verification_telemetry
    assert step == 1
    assert tel["verdicts"][0]["status"] == "PASS"
    assert tel["verdicts"][0]["unverified_count"] == 1
    assert tel["verdicts"][0]["submit_verdict_used"] is True
    assert tel["submit_verdict_used"] == 1
    assert tel["verdicts"][0]["challenge_kind"] is None
    assert tel["verdicts"][0]["unverified_check_attempted"] is False

    # Control: 2 MET + 2 UNVERIFIED (50%) STILL fails closed as INCONCLUSIVE!
    ws3 = tmp_path / "ws_low_cov_real"
    ws3.mkdir()

    def reply_low_cov(request: ChatRequest) -> list[Any]:
        if is_verifier(request):
            if not any(m.role in ("tool", "toolResult") for m in request.messages):
                return tool_turn("inspect_target", {"command": "ls"})
            return tool_turn(
                "submit_verdict",
                {
                    "requirements": [
                        {
                            "requirement": "Req 1",
                            "status": "MET",
                            "modality": "text",
                            "evidence_ids": ["inspection-1"],
                            "findings": "ok 1",
                        },
                        {
                            "requirement": "Req 2",
                            "status": "MET",
                            "modality": "text",
                            "evidence_ids": ["inspection-1"],
                            "findings": "ok 2",
                        },
                        {
                            "requirement": "Req 3",
                            "status": "UNVERIFIED",
                            "modality": "text",
                            "evidence_ids": [],
                            "findings": "unchecked 3",
                        },
                        {
                            "requirement": "Req 4",
                            "status": "UNVERIFIED",
                            "modality": "text",
                            "evidence_ids": [],
                            "findings": "unchecked 4",
                        },
                    ]
                },
            )
        return _usage_text_turn("Finished.")

    sess3 = _make_session(
        tmp_path / "sess_low_cov_real",
        _ScopedTreeStream(reply_low_cov),
        tools=_make_workspace_tools(ws3),
        cwd=ws3,
    )
    sess3.set_completion_verification("on", effort="medium")
    try:
        await sess3.prompt("Check all 4 items.")
    finally:
        await sess3.dispose()

    tel3 = sess3.completion_verification_telemetry
    assert tel3["verdicts"][0]["status"] == "INCONCLUSIVE"
    assert tel3["verdicts"][0]["unverified_count"] == 2
    assert tel3["verdicts"][0]["submit_verdict_used"] is True


@pytest.mark.asyncio
async def test_gen10_adaptive_critic_effort_and_explicit_pins(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adaptive Critic effort resolves ``'medium'`` on routine multi-step turns
    regardless of mutation or tool-call volume, and ``None`` (inherit) ONLY on
    anomaly turns (self-reported caveats or guardrail blocks), while explicit
    pins are honored verbatim."""
    del config_dir
    from local_operator.harness.types import ModelSpec
    from local_operator.harness.verifier import VerifierVerdict

    high_model = ModelSpec(
        provider="anthropic",
        model_id="claude-sonnet-4-6",
        context_window=200_000,
        reasoning_effort="high",
        reasoning_efforts=("low", "medium", "high"),
        reasoning_default_effort="medium",
    )

    async def _run_effort_case(
        name: str,
        *,
        configured_effort: str | None,
        writes: int,
        reads: int,
        final_reply: str = "Completed cleanly.",
    ) -> tuple[str | None, str]:
        ws = tmp_path / f"ws_eff_{name}"
        ws.mkdir()
        observed_effort: list[str | None] = []
        step = 0
        total_tools = writes + reads

        def reply(request: ChatRequest) -> list[Any]:
            nonlocal step
            step += 1
            if step <= writes:
                return _usage_tool_turn(
                    "write", {"path": f"f{step}.txt", "content": str(step)}, call_id=f"w-{step}"
                )
            if step <= total_tools:
                return _usage_tool_turn("read", {"path": "f1.txt"}, call_id=f"r-{step}")
            return _usage_text_turn(final_reply)

        sess = Session(
            model=high_model,
            stream_fn=_ScopedTreeStream(reply),
            tools=_make_workspace_tools(ws),
            transcript=Transcript(tmp_path / f"sess_eff_{name}"),
            cwd=str(ws),
            system_blocks_provider=lambda: ["stable"],
        )
        sess.set_completion_verification("on", effort=configured_effort, strategy="critic")

        async def fake_verify(**kwargs: Any) -> VerifierVerdict:
            observed_effort.append(kwargs.get("reasoning_effort"))
            return VerifierVerdict(
                status="PASS", findings="MET: ok", ended_by="verdict", commands=1
            )

        monkeypatch.setattr(sess, "verify_completion", fake_verify)
        try:
            await sess.prompt("Run work.")
        finally:
            await sess.dispose()
        assert len(observed_effort) == 1
        resolved_label = sess.completion_verification_telemetry["verdicts"][0][
            "critic_effort_resolved"
        ]
        return observed_effort[0], resolved_label

    # Simple turn (2 mutations, 3 tools) -> adaptive stays "medium".
    assert await _run_effort_case("simple", configured_effort="adaptive", writes=2, reads=1) == (
        "medium",
        "medium",
    )
    # 8 executed tool calls (2 writes + 6 reads) -> STILL "medium" (not double-counted as 16!).
    assert await _run_effort_case(
        "eight_tools", configured_effort="adaptive", writes=2, reads=6
    ) == (
        "medium",
        "medium",
    )
    # High mutations (>= 5) WITH a post-mutation read check -> adaptive stays "medium".
    assert await _run_effort_case("many_muts", configured_effort="adaptive", writes=5, reads=1) == (
        "medium",
        "medium",
    )
    # Zero post-mutation read checks after mutations -> Gen 11 risk signal escalates to "inherit"!
    assert await _run_effort_case(
        "zero_post_reads", configured_effort="adaptive", writes=5, reads=0
    ) == (
        None,
        "inherit",
    )
    # High tool calls (10 writes + 20 reads = 30 tools) without anomalies -> stays "medium".
    assert await _run_effort_case(
        "many_tools", configured_effort="adaptive", writes=10, reads=20
    ) == (
        "medium",
        "medium",
    )
    # Self-reported caveat -> adaptive escalates to None ("inherit").
    assert await _run_effort_case(
        "caveat",
        configured_effort="adaptive",
        writes=2,
        reads=1,
        final_reply="Done, though I could not verify the final chart layout.",
    ) == (None, "inherit")

    # Explicit pins are honored even on complex or simple turns.
    assert await _run_effort_case("pin_medium", configured_effort="medium", writes=6, reads=0) == (
        "medium",
        "medium",
    )
    assert await _run_effort_case("pin_low", configured_effort="low", writes=6, reads=0) == (
        "low",
        "low",
    )
    assert await _run_effort_case("pin_high", configured_effort="high", writes=1, reads=0) == (
        "high",
        "high",
    )
    assert await _run_effort_case(
        "pin_inherit", configured_effort="inherit", writes=1, reads=0
    ) == (
        None,
        "inherit",
    )


@pytest.mark.asyncio
async def test_gen10_evidenced_inconclusive_warm_check_budget_latch_telemetry_and_negative_guards(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Evidenced Round-1 ``INCONCLUSIVE`` defaults to NO warm parent turn
    (``completion_challenge_on_inconclusive=False``), and when opted in
    (``completion_challenge_on_inconclusive=True``) launches the bounded 8-req
    warm verification-or-fix challenge (``ScopedRequestBudget(8, scope='verifier-unverified')``),
    hard-latches so Round-2 cold Critic recheck NEVER runs, folds ``unverified_check_*``
    telemetry cleanly without touching ``repair_*``, and refuses to trigger on
    ``ended_by != 'verdict'``, ``commands == 0``, 0 ``UNVERIFIED`` items, or low budget."""
    del config_dir
    from local_operator.harness.verifier import VerifierVerdict

    # --- 0) Default (completion_challenge_on_inconclusive=False): NO warm parent turn ---
    ws_def = tmp_path / "ws_unv_default_off"
    ws_def.mkdir()
    def_verify_calls = 0
    def_parent_step = 0

    def reply_default_off(request: ChatRequest) -> list[Any]:
        nonlocal def_parent_step
        def_parent_step += 1
        if def_parent_step == 1:
            return _usage_tool_turn("write", {"path": "a.txt", "content": "v1"}, call_id="d-1")
        if def_parent_step == 2:
            return _usage_tool_turn("write", {"path": "b.txt", "content": "v2"}, call_id="d-2")
        if def_parent_step == 3:
            return _usage_tool_turn("read", {"path": "a.txt"}, call_id="d-3")
        return _usage_text_turn("Finished initial pass.")

    sess_def = _make_session(
        tmp_path / "sess_unv_default_off",
        _ScopedTreeStream(reply_default_off),
        tools=_make_workspace_tools(ws_def),
        cwd=ws_def,
    )
    sess_def.set_completion_verification("auto", effort="adaptive")
    sess_def.set_completion_verification_context(
        remaining_wall_s_provider=lambda: 300.0,
        remaining_usd_provider=lambda: 2.0,
    )

    async def fake_inconclusive_default(**_kw: Any) -> VerifierVerdict:
        nonlocal def_verify_calls
        def_verify_calls += 1
        return VerifierVerdict(
            status="INCONCLUSIVE",
            findings=(
                "MET: a.txt written -- verified\n"
                "MET: b.txt written -- verified\n"
                "UNVERIFIED: Check live dashboard tab -- requires interactive click"
            ),
            ended_by="verdict",
            commands=2,
            requests=3,
        )

    monkeypatch.setattr(sess_def, "verify_completion", fake_inconclusive_default)
    try:
        await sess_def.prompt("Update files and live dashboard.")
    finally:
        await sess_def.dispose()

    assert def_verify_calls == 1
    assert def_parent_step == 4
    def_tel = sess_def.completion_verification_telemetry
    assert def_tel["repair_attempted"] is False
    assert def_tel["unverified_check_attempted"] is False
    assert def_tel["unverified_check_requests"] == 0
    assert def_tel["challenge_kinds"] == []
    assert def_tel["verdicts"][0]["status"] == "INCONCLUSIVE"
    assert def_tel["verdicts"][0]["unverified_count"] == 1
    assert def_tel["verdicts"][0]["challenge_kind"] is None
    assert def_tel["verdicts"][0]["unverified_check_attempted"] is False

    # --- 1) Opt-in (completion_challenge_on_inconclusive=True): 4-req warm check + latch ---
    ws = tmp_path / "ws_unv_happy"
    ws.mkdir()
    verify_calls = 0
    parent_step = 0
    saw_unverified_prompt = False
    saw_unverified_budget_cue = False

    def reply_happy(request: ChatRequest) -> list[Any]:
        nonlocal parent_step, saw_unverified_prompt, saw_unverified_budget_cue
        parent_step += 1
        if parent_step == 1:
            return _usage_tool_turn("write", {"path": "a.txt", "content": "v1"}, call_id="u-1")
        if parent_step == 2:
            return _usage_tool_turn("write", {"path": "b.txt", "content": "v2"}, call_id="u-2")
        if parent_step == 3:
            return _usage_tool_turn("read", {"path": "a.txt"}, call_id="u-3")
        if parent_step == 4:
            return _usage_text_turn("Finished initial pass.")

        # Warm unverified check turns (requests 1..4 under ScopedRequestBudget(4)):
        last_user = next(m for m in reversed(request.messages) if m.role == "user")
        if "This is NOT a failure verdict" in (last_user.text or ""):
            saw_unverified_prompt = True
            assert "Check live dashboard tab" in (last_user.text or "")
            assert "verified 2 requirement(s) as MET" in (last_user.text or "")
        for msg in request.messages:
            if msg.role == "tool" and "Verification check request budget reached (3 of 4" in (
                msg.text or ""
            ):
                saw_unverified_budget_cue = True
                return _usage_text_turn(
                    "Verified live dashboard tab matches spec.",
                    input_tokens=100,
                    cache_read_tokens=900,
                    cache_write_tokens=0,
                )
        # Keep calling read until the 3/4 handoff gate fires.
        return _usage_tool_turn(
            "read",
            {"path": "a.txt"},
            call_id=f"unv-{parent_step}",
            input_tokens=100,
            cache_read_tokens=900,
            cache_write_tokens=0,
        )

    stream = _ScopedTreeStream(reply_happy)
    sess = _make_session(
        tmp_path / "sess_unv_happy",
        stream,
        tools=_make_workspace_tools(ws),
        cwd=ws,
        completion_challenge_on_inconclusive=True,
    )
    sess.set_completion_verification("auto", effort="adaptive")
    sess.set_completion_verification_context(
        remaining_wall_s_provider=lambda: 300.0,
        remaining_usd_provider=lambda: 2.0,
    )

    async def fake_inconclusive(**_kw: Any) -> VerifierVerdict:
        nonlocal verify_calls
        verify_calls += 1
        return VerifierVerdict(
            status="INCONCLUSIVE",
            findings=(
                "MET: a.txt written -- verified\n"
                "MET: b.txt written -- verified\n"
                "UNVERIFIED: Check live dashboard tab -- requires interactive click"
            ),
            ended_by="verdict",
            commands=2,
            requests=3,
        )

    monkeypatch.setattr(sess, "verify_completion", fake_inconclusive)
    try:
        await sess.prompt("Update files and live dashboard.")
    finally:
        await sess.dispose()

    # Hard-latched: Critic ran ONLY ONCE (NO Round-2 cold recheck after INCONCLUSIVE!).
    assert verify_calls == 1
    assert saw_unverified_prompt is True
    assert saw_unverified_budget_cue is True
    # ScopedRequestBudget uninstalled cleanly at turn end.
    assert sess._scoped_request_budgets == []
    assert stream._scoped_request_budgets == []

    tel = sess.completion_verification_telemetry
    assert tel["repair_attempted"] is False
    assert tel["repair_budget_hit"] is False
    assert tel["repair_cache_read_share"] is None
    assert tel["unverified_check_attempted"] is True
    assert tel["unverified_check_budget_hit"] is False
    assert tel["unverified_check_requests"] == 4
    assert tel["unverified_check_cache_read_share"] == pytest.approx(0.9)
    assert tel["challenge_kinds"] == ["inconclusive_verify"]
    assert tel["critic_efforts"] == ["medium"]
    v0 = tel["verdicts"][0]
    assert v0["challenge_kind"] == "inconclusive_verify"
    assert v0["repair_attempted"] is False
    assert v0["unverified_check_attempted"] is True
    assert v0["unverified_check_requests"] == 4
    assert v0["unverified_check_budget_hit"] is False
    assert v0["unverified_check_cache_read_share"] == pytest.approx(0.9)

    # --- 2) Negative guards (with opt-in enabled): INCONCLUSIVE must NOT trigger warm check ---
    neg_cases = [
        ("ended_by_wall", "wall", 2, "UNVERIFIED: item -- gap", 300.0, 2.0),
        ("ended_by_requests", "requests", 2, "UNVERIFIED: item -- gap", 300.0, 2.0),
        ("ended_by_failed", "failed", 2, "UNVERIFIED: item -- gap", 300.0, 2.0),
        ("zero_commands", "verdict", 0, "UNVERIFIED: item -- gap", 300.0, 2.0),
        ("citation_only_no_unverified", "verdict", 2, "MET: a -- missing citation", 300.0, 2.0),
        ("low_wall", "verdict", 2, "UNVERIFIED: item -- gap", 59.0, 2.0),
        ("low_usd", "verdict", 2, "UNVERIFIED: item -- gap", 300.0, 0.24),
    ]
    for case_name, ended_by, cmds, findings, wall_after, usd_after in neg_cases:
        nws = tmp_path / f"ws_unv_neg_{case_name}"
        nws.mkdir()
        p_calls = 0
        verdict_returned = False

        def nreply(request: ChatRequest) -> list[Any]:
            nonlocal p_calls
            p_calls += 1
            return _usage_text_turn("Done.")

        ns = _make_session(
            tmp_path / f"sess_unv_neg_{case_name}",
            _ScopedTreeStream(nreply),
            tools=_make_workspace_tools(nws),
            cwd=nws,
            completion_challenge_on_inconclusive=True,
        )
        ns.set_completion_verification("on", effort="medium")
        ns.set_completion_verification_context(
            remaining_wall_s_provider=lambda _w=wall_after: _w if verdict_returned else 300.0,
            remaining_usd_provider=lambda _u=usd_after: _u if verdict_returned else 2.0,
        )

        async def nverify(
            *, _eb: str = ended_by, _c: int = cmds, _f: str = findings, **_kw: Any
        ) -> VerifierVerdict:
            nonlocal verdict_returned
            verdict_returned = True
            return VerifierVerdict(status="INCONCLUSIVE", findings=_f, ended_by=_eb, commands=_c)

        monkeypatch.setattr(ns, "verify_completion", nverify)
        try:
            await ns.prompt("Run check.")
        finally:
            await ns.dispose()

        assert p_calls == 1, case_name
        ntel = ns.completion_verification_telemetry
        assert ntel["unverified_check_attempted"] is False, case_name
        assert ntel["unverified_check_requests"] == 0, case_name
        assert ntel["challenge_kinds"] == [], case_name


@pytest.mark.asyncio
async def test_gen10_no_workspace_auto_mode_zero_cdp_zero_ledger_zero_aux(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``no_workspace=True`` (``not has_workspace_tools()``) with ``mode='auto'``
    MUST incur zero ledger allocations, zero CDP probes, zero completion verification,
    and ``auxiliary_usage == []``."""
    del config_dir
    import local_operator.harness.verifier_browser as vb_mod

    ws = tmp_path / "ws_noworkspace_auto"
    ws.mkdir()
    cdp_probes = 0

    def forbid_cdp(*_a: Any, **_kw: Any) -> list[dict[str, str]]:
        nonlocal cdp_probes
        cdp_probes += 1
        pytest.fail("no_workspace session must never probe loopback CDP tabs")

    monkeypatch.setattr(vb_mod, "fetch_loopback_cdp_tabs", forbid_cdp)

    async def api_exec(
        tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
    ) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="mcp__api_fetch",
            content=[TextContent(text='{"status": "ok"}')],
        )

    mcp_only_tools = [
        AgentTool(
            name="mcp__api_fetch",
            label="API Fetch",
            description="Fetch API.",
            parameters={"type": "object", "properties": {"id": {"type": "string"}}},
            approval_tier="read",
            execute=api_exec,
        )
    ]

    step = 0

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal step
        step += 1
        if step <= 3:
            return _usage_tool_turn("mcp__api_fetch", {"id": str(step)}, call_id=f"nw-{step}")
        return _usage_text_turn('{"ok": true}')

    sess = _make_session(
        tmp_path / "sess_noworkspace_auto",
        _ScopedTreeStream(reply),
        tools=mcp_only_tools,
        cwd=ws,
    )
    sess.set_completion_verification("auto", effort="adaptive")
    monkeypatch.setattr(
        sess,
        "verify_completion",
        lambda **_kw: pytest.fail("no_workspace auto mode must never call verify_completion"),
    )
    try:
        assert sess.has_workspace_tools() is False
        await sess.prompt("Fetch 3 API records.")
        aux = await sdk.auxiliary_usage(sess)
    finally:
        await sess.dispose()

    assert cdp_probes == 0
    assert aux == []
    assert sess._turn_artifact_ledger is None
    assert sess.completion_verification_telemetry["triggered"] is False
    assert sess.completion_verification_telemetry["artifact_ledger_mutation_count"] == 0


@pytest.mark.asyncio
async def test_gen10_wave1_major1_real_ask_queue_response_messages_answered_late_declined(
    tmp_path: Path, config_dir: Path
) -> None:
    """Wave 1 MAJOR-1 regression: real ``AskQueue._response_message()`` rows put
    rendered text in ``details['text']`` (not ``.text``/``content``) and use
    ``status='late'`` for late replies; ``answered`` + ``late`` MUST surface
    (secret-scrubbed) in ``_verification_request_context()`` while ``declined``
    MUST be excluded."""
    from local_operator.asks.queue import AskQueue
    from local_operator.harness.types import Message

    ws = tmp_path / "ws_ask_resp"
    ws.mkdir()
    secret_val = "sk-placeholder-ask-response"
    session = _make_session(
        tmp_path / "sess_ask_resp",
        _ScopedTreeStream(lambda _r: _usage_text_turn("ok")),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    session.set_completion_verification_context(secrets=[secret_val])
    try:
        queue = AskQueue(
            session,
            config_dir=config_dir,
            session_id=session.session_id,
            cwd=str(ws),
        )
        answered_row = queue._response_message(
            {
                "ask_id": "a-ans1",
                "status": "answered",
                "questions": [{"id": "fmt", "question": "Output format?"}],
                "answers": {"fmt": [f"Use CSV with token {secret_val}"]},
                "answered_at": 1_700_000_001.0,
            }
        )
        late_row = queue._response_message(
            {
                "ask_id": "a-late2",
                "status": "late",
                "questions": [{"id": "region", "question": "Target region?"}],
                "answers": {"region": ["ca-central-1"]},
                "answered_at": 1_700_000_002.0,
            }
        )
        declined_row = queue._response_message(
            {
                "ask_id": "a-dec3",
                "status": "declined",
                "questions": [{"id": "opt", "question": "Optional extra?"}],
                "answers": {},
                "answered_at": 1_700_000_003.0,
            }
        )
        # Sanity-check real AskQueue row contract: text lives in details["text"].
        assert not hasattr(answered_row, "text")
        assert isinstance(answered_row.details, dict)
        assert "Use CSV" in str(answered_row.details.get("text") or "")

        session._context.messages = [
            Message.user("Generate the regional export."),
            answered_row,
            late_row,
            declined_row,
        ]
        ctx = session._verification_request_context(max_chars=8_000)
        assert "USER CLARIFICATIONS (authoritative answers during execution):" in ctx
        assert "Use CSV" in ctx
        assert secret_val not in ctx
        assert "ca-central-1" in ctx
        assert "Optional extra?" not in ctx
        assert "a-dec3" not in ctx
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_gen10_wave1_major2_no_workspace_mode_on_never_probes_cdp_or_advertises_tabs(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 MAJOR-2 regression: when ``has_workspace_tools()`` is ``False`` (or
    ``cwd`` is unset), even ``mode='on'`` after a loopback ``web_fetch`` MUST NOT
    call ``fetch_loopback_cdp_tabs`` or advertise ``browser_inspect`` in the
    manifest."""
    del config_dir
    import local_operator.harness.verifier_browser as vb_mod

    cdp_calls = 0

    def forbid_cdp(*_a: Any, **_kw: Any) -> list[dict[str, str]]:
        nonlocal cdp_calls
        cdp_calls += 1
        pytest.fail("no-workspace / no-cwd session must never probe loopback CDP")

    monkeypatch.setattr(vb_mod, "fetch_loopback_cdp_tabs", forbid_cdp)

    seen_manifest_prompts: list[str] = []

    async def web_fetch_exec(
        tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
    ) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="web_fetch",
            content=[TextContent(text="ok")],
        )

    web_fetch_tool = AgentTool(
        name="web_fetch",
        label="Web Fetch",
        description="Fetch URL.",
        parameters={"type": "object", "properties": {"url": {"type": "string"}}},
        approval_tier="read",
        execute=web_fetch_exec,
    )

    step = 0

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal step
        if is_verifier(request):
            seen_manifest_prompts.append(first_user_text(request))
            return text_turn(
                json.dumps(
                    {
                        "requirements": [
                            {
                                "requirement": "Health checked",
                                "status": "UNVERIFIED",
                                "modality": "text",
                                "evidence_ids": [],
                                "findings": "No workspace inspector.",
                            }
                        ]
                    }
                )
            )
        step += 1
        if step == 1:
            return _usage_tool_turn(
                "web_fetch",
                {"url": "http://127.0.0.1:8080/health"},
                call_id="wf-1",
            )
        return _usage_text_turn("Checked health endpoint.")

    sess = Session(
        model=MODEL,
        stream_fn=_ScopedTreeStream(reply),
        tools=[web_fetch_tool],
        transcript=Transcript(tmp_path / "sess_noworkspace_on"),
        cwd="",
        system_blocks_provider=lambda: ["stable"],
    )
    sess.set_completion_verification("on", effort="medium", strategy="critic")
    try:
        assert sess.has_workspace_tools() is False
        await sess.prompt("Check http://127.0.0.1:8080/health.")
    finally:
        await sess.dispose()

    assert cdp_calls == 0
    assert len(seen_manifest_prompts) >= 1
    for prompt_text in seen_manifest_prompts:
        assert "Open browser tabs" not in prompt_text
        assert "browser_inspect=" not in prompt_text


@pytest.mark.asyncio
async def test_gen10_wave1_minor3_guardrail_target_summary_scrubs_urls_before_160_slice(
    tmp_path: Path, config_dir: Path
) -> None:
    """Wave 1 MINOR-3 regression: ``_guardrail_block_target_summary`` scrubs
    embedded URL userinfo and auth query params BEFORE slicing to 160 chars so a
    token straddling char 160 never leaks a plaintext prefix."""
    del config_dir
    ws = tmp_path / "ws_url_scrub"
    ws.mkdir()
    sess = _make_session(
        tmp_path / "sess_url_scrub",
        _ScopedTreeStream(lambda _r: _usage_text_turn("ok")),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    try:
        # Place ?token=... right around char 150-185 so naive [:160] before URL
        # scrubbing would split the query param and leak a plaintext prefix.
        padding = "a" * 110
        cmd = (
            f"curl https://alice:topsecretpass@api.example.com/{padding}"
            "?token=tok_boundary_leak_99887766&mode=read"
        )
        summary = sess._guardrail_block_target_summary("bash", {"command": cmd}, "")
        assert len(summary) <= 160
        assert "topsecretpass" not in summary
        assert "tok_boundary" not in summary
        assert "99887766" not in summary
        assert "api.example.com" in summary
    finally:
        await sess.dispose()


# ---------------------------------------------------------------------------
# 6. Gen 11 PR 11-D Critic v4 session wiring tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen11_required_modalities_strict_visual_office_cues_html_and_preview_unavailable(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gen 11 Critic v4 visual modality enforcement:
    - Enforces ``required_modalities={'image'}`` on ``STRICT_VISUAL_EXTENSIONS``
      (``.png``, ``.pdf``, ``.pptx``, ``.mp4``, ``.svg``) and visual-cued Office
      deliverables (``.docx``/``.xlsx`` with layout/chart/formatting cues).
    - Does NOT enforce ``'image'`` on ``.html``/``.htm`` without an open screen,
      nor on data-only ``.docx``/``.xlsx`` without visual cues.
    - Gracefully relaxes ``required_modalities={'image'}`` on
      ``PreviewUnavailableError`` through the real ``build_local_verifier_inspector``
      + ``Session.verify_completion`` path.
    """
    del config_dir
    from local_operator.harness.verifier import VerifierVerdict
    from local_operator.harness.verifier_preview import (
        SUPPORTED_PREVIEW_EXTENSIONS,
        PreviewUnavailableError,
    )
    from local_operator.session.session import (
        STRICT_VISUAL_EXTENSIONS,
        VISUAL_CUED_OFFICE_EXTENSIONS,
        _needs_visual_audit,
    )

    # Wave 1 MAJOR-2: BOTH visual extension sets MUST stay strict subsets of
    # verifier_preview.SUPPORTED_PREVIEW_EXTENSIONS so unsupported formats
    # (.tiff/.tif/.key/.html/.htm) can never deadlock render_preview.
    assert STRICT_VISUAL_EXTENSIONS <= SUPPORTED_PREVIEW_EXTENSIONS
    assert VISUAL_CUED_OFFICE_EXTENSIONS <= SUPPORTED_PREVIEW_EXTENSIONS
    for ext in (".png", ".jpg", ".svg", ".pdf", ".pptx", ".ppt", ".odp", ".mp4", ".mov"):
        assert ext in STRICT_VISUAL_EXTENSIONS
    for unsupported in (".html", ".htm", ".tiff", ".tif", ".key"):
        assert unsupported not in STRICT_VISUAL_EXTENSIONS

    assert _needs_visual_audit(["report.html"], request_text="Build visual HTML layout") is False
    assert _needs_visual_audit(["report.htm"], request_text="Render chart HTML") is False
    assert _needs_visual_audit(["scan.tiff"], request_text="Inspect scan.tiff") is False
    assert _needs_visual_audit(["deck.key"], request_text="Inspect deck.key") is False
    assert _needs_visual_audit(["report.html"], request_text="x", has_final_screen=True) is False
    assert (
        _needs_visual_audit(["notes.txt"], request_text="Summarize", has_final_screen=True) is False
    )
    assert _needs_visual_audit(["chart.png"], request_text="x", has_final_screen=True) is True
    assert _needs_visual_audit(["budget.xlsx"], request_text="Sum column B totals") is False
    assert _needs_visual_audit(["budget.xlsx"], request_text="Add Q3 bar chart to sheet") is True
    assert _needs_visual_audit(["memo.docx"], request_text="Fix page layout formatting") is True
    assert _needs_visual_audit(["memo.docx"], request_text="Update paragraph 2 text") is False

    async def _observe_modalities(
        name: str, *, filename: str, prompt_text: str
    ) -> tuple[frozenset[str], bool]:
        ws = tmp_path / f"ws_mod_{name}"
        ws.mkdir()
        captured: list[dict[str, Any]] = []
        step = 0

        def reply(request: ChatRequest) -> list[Any]:
            nonlocal step
            step += 1
            if step == 1:
                return _usage_tool_turn(
                    "write", {"path": filename, "content": "data"}, call_id="m1"
                )
            if step == 2:
                return _usage_tool_turn("read", {"path": filename}, call_id="m2")
            return _usage_text_turn("Done.")

        sess = _make_session(
            tmp_path / f"sess_mod_{name}",
            _ScopedTreeStream(reply),
            tools=_make_workspace_tools(ws),
            cwd=ws,
        )
        sess.set_completion_verification("on", effort="medium")

        async def spy_verify(**kwargs: Any) -> VerifierVerdict:
            captured.append(dict(kwargs))
            return VerifierVerdict(
                status="PASS", findings="MET: ok", ended_by="verdict", commands=1
            )

        monkeypatch.setattr(sess, "verify_completion", spy_verify)
        try:
            await sess.prompt(prompt_text)
        finally:
            await sess.dispose()
        assert len(captured) == 1
        req_mods = captured[0]["typed_evidence"].required_modalities
        needs_vis = sess.completion_verification_telemetry["verdicts"][0]["needs_visual_audit"]
        return req_mods, bool(needs_vis)

    for case_name, fname, req_txt, expected_vis in (
        ("png", "chart.png", "Save chart.png", True),
        ("pdf", "report.pdf", "Generate report.pdf", True),
        ("pptx", "deck.pptx", "Build deck.pptx", True),
        ("mp4", "clip.mp4", "Export clip.mp4", True),
        ("svg", "diagram.svg", "Create diagram.svg", True),
        ("docx_cued", "proposal.docx", "Fix layout and formatting in proposal.docx", True),
        ("xlsx_cued", "sales.xlsx", "Add revenue chart to sales.xlsx", True),
        ("docx_plain", "notes.docx", "Append meeting minutes to notes.docx", False),
        ("xlsx_plain", "totals.xlsx", "Sum column B into totals.xlsx", False),
        ("html_no_cdp", "index.html", "Build interactive index.html page", False),
        ("tiff_unsupported", "scan.tiff", "Save scan.tiff", False),
        ("key_unsupported", "slides.key", "Save slides.key", False),
    ):
        mods, needs_vis = await _observe_modalities(case_name, filename=fname, prompt_text=req_txt)
        assert needs_vis is expected_vis, case_name
        assert mods == (frozenset({"image"}) if expected_vis else frozenset()), case_name

    # Real Session + real build_local_verifier_inspector: PreviewUnavailableError
    # relaxes required_modalities={"image"} on a .pptx deliverable -> PASS!
    import local_operator.harness.verifier_preview as vp_mod

    ws_unavail = tmp_path / "ws_pptx_unavail"
    ws_unavail.mkdir()
    (ws_unavail / "deck.pptx").write_bytes(b"PK\x03\x04fake-pptx")

    def fake_render_unavail(*_a: Any, **_kw: Any) -> Any:
        raise PreviewUnavailableError("soffice not installed on host")

    monkeypatch.setattr(vp_mod, "render_deliverable_preview", fake_render_unavail)

    p_step = 0

    def reply_unavail(request: ChatRequest) -> list[Any]:
        nonlocal p_step
        if is_verifier(request):
            prompt0 = first_user_text(request)
            assert "Required modalities: image" in prompt0
            results = [m for m in request.messages if m.role in ("tool", "toolResult")]
            if not results:
                return [
                    StreamToolCallDelta(index=0, id="vc-1", name="inspect_target"),
                    StreamToolCallDelta(
                        index=0, argument_delta=json.dumps({"render_preview": "deck.pptx"})
                    ),
                    StreamToolCallDelta(index=1, id="vc-2", name="inspect_target"),
                    StreamToolCallDelta(
                        index=1, argument_delta=json.dumps({"command": "ls -la deck.pptx"})
                    ),
                    StreamEndEvent(stop_reason="toolUse"),
                ]
            return text_turn(
                json.dumps(
                    {
                        "requirements": [
                            {
                                "requirement": "deck.pptx exists and verified",
                                "status": "MET",
                                "modality": "text",
                                "evidence_ids": ["inspection-1"],
                                "findings": "Verified deck.pptx via ls after preview unavailable.",
                            }
                        ]
                    }
                )
            )
        p_step += 1
        if p_step == 1:
            return _usage_tool_turn("write", {"path": "deck.pptx", "content": "x"}, call_id="u1")
        if p_step == 2:
            return _usage_tool_turn("read", {"path": "deck.pptx"}, call_id="u2")
        return _usage_text_turn("Created deck.pptx.")

    sess_u = _make_session(
        tmp_path / "sess_pptx_unavail",
        _ScopedTreeStream(reply_unavail),
        tools=_make_workspace_tools(ws_unavail),
        cwd=ws_unavail,
    )
    sess_u.set_completion_verification("on", effort="medium")
    try:
        await sess_u.prompt("Create deck.pptx.")
    finally:
        await sess_u.dispose()

    tel_u = sess_u.completion_verification_telemetry
    assert tel_u["needs_visual_audit"] is True
    assert tel_u["verdicts"][0]["status"] == "PASS"


@pytest.mark.asyncio
async def test_gen11_risk_stratified_critic_effort_all_signals_and_round2_effort(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gen 12 surgical risk-stratified adaptive effort:
    - Routine single-file edits, single visual deliverables, <=2-source edits,
      single unchecked writes, GUI interactions, and open browser tabs stay at
      R1 ``'medium'``.
    - Multi-source multi-deliverable (>=3 sources + >=2 mutated), >=2 mutations
      with zero post-mutation read checks, or guardrail blocks escalate to R1
      ``None`` (``'inherit'``).
    - Round-2 adaptive effort -> ``'low'`` on 1 non-visual UNMET vs ``'medium'``
      on visual or multi-item UNMETs.
    """
    del config_dir
    import local_operator.harness.verifier_browser as vb_mod
    from local_operator.harness.types import ModelSpec
    from local_operator.harness.verifier import VerifierVerdict

    high_model = ModelSpec(
        provider="anthropic",
        model_id="claude-sonnet-4-6",
        context_window=200_000,
        reasoning_effort="high",
        reasoning_efforts=("low", "medium", "high"),
        reasoning_default_effort="medium",
    )

    async def _run_r1_case(
        case: str,
        *,
        actions: list[tuple[str, dict[str, Any]]],
        open_tabs: list[dict[str, str]] | None = None,
        add_guardrail_block: bool = False,
        prompt_text: str = "Complete task.",
    ) -> tuple[str | None, str]:
        ws = tmp_path / f"ws_risk_{case}"
        ws.mkdir()
        (ws / "src1.csv").write_text("a,1\n", encoding="utf-8")
        (ws / "src2.csv").write_text("b,2\n", encoding="utf-8")
        (ws / "src3.csv").write_text("c,3\n", encoding="utf-8")

        if open_tabs is not None:
            monkeypatch.setattr(vb_mod, "fetch_loopback_cdp_tabs", lambda **_kw: list(open_tabs))
        else:
            monkeypatch.setattr(vb_mod, "fetch_loopback_cdp_tabs", lambda **_kw: [])

        async def browser_exec(
            tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
        ) -> ToolResult:
            del args
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="browser",
                content=[TextContent(text="ok")],
            )

        async def bash_exec(
            tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
        ) -> ToolResult:
            del args
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="bash",
                content=[TextContent(text="exit_code: 0")],
            )

        tools = list(_make_workspace_tools(ws))
        tools.extend(
            [
                AgentTool(
                    name="browser",
                    label="Browser",
                    description="Browser.",
                    parameters={"type": "object", "properties": {"action": {"type": "string"}}},
                    approval_tier="read",
                    execute=browser_exec,
                ),
                AgentTool(
                    name="bash",
                    label="Bash",
                    description="Bash.",
                    parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                    approval_tier="read",
                    execute=bash_exec,
                ),
            ]
        )

        step = 0
        observed: list[str | None] = []

        def reply(request: ChatRequest) -> list[Any]:
            nonlocal step
            step += 1
            if step <= len(actions):
                tname, targs = actions[step - 1]
                return _usage_tool_turn(tname, targs, call_id=f"{case}-{step}")
            return _usage_text_turn("Completed cleanly.")

        sess = Session(
            model=high_model,
            stream_fn=_ScopedTreeStream(reply),
            tools=tools,
            transcript=Transcript(tmp_path / f"sess_risk_{case}"),
            cwd=str(ws),
            system_blocks_provider=lambda: ["stable"],
        )
        sess.set_completion_verification("on", effort="adaptive", strategy="critic")

        orig_ensure = sess._ensure_turn_artifact_ledger

        def ensure_with_block() -> Any:
            ledger = orig_ensure()
            if add_guardrail_block and not ledger.guardrail_blocks:
                ledger.record_guardrail_block("secret-guard", "blocked token")
            return ledger

        if add_guardrail_block:
            monkeypatch.setattr(sess, "_ensure_turn_artifact_ledger", ensure_with_block)

        async def spy_verify(**kwargs: Any) -> VerifierVerdict:
            observed.append(kwargs.get("reasoning_effort"))
            return VerifierVerdict(
                status="PASS", findings="MET: ok", ended_by="verdict", commands=1
            )

        monkeypatch.setattr(sess, "verify_completion", spy_verify)
        try:
            await sess.prompt(prompt_text)
        finally:
            await sess.dispose()
        assert len(observed) == 1
        return (
            observed[0],
            sess.completion_verification_telemetry["verdicts"][0]["critic_effort_resolved"],
        )

    # 1) Routine single-file clean claim with post-mutation read check -> "medium".
    assert await _run_r1_case(
        "routine",
        actions=[
            ("read", {"path": "src1.csv"}),
            ("write", {"path": "out.txt", "content": "ok"}),
            ("read", {"path": "out.txt"}),
        ],
    ) == ("medium", "medium")

    # 2) Visual deliverable alone does NOT unconditionally escalate -> "medium".
    assert await _run_r1_case(
        "visual",
        actions=[
            ("write", {"path": "chart.png", "content": "png"}),
            ("read", {"path": "chart.png"}),
        ],
    ) == ("medium", "medium")

    # 3) Multi-source cross-check: 2 sources + 1 mutated stays "medium";
    #    >=3 sources + >=2 mutated escalates -> "inherit".
    assert await _run_r1_case(
        "two_sources_one_mut",
        actions=[
            ("read", {"path": "src1.csv"}),
            ("read", {"path": "src2.csv"}),
            ("write", {"path": "out.txt", "content": "merged"}),
            ("read", {"path": "out.txt"}),
        ],
    ) == ("medium", "medium")
    assert await _run_r1_case(
        "multi_source",
        actions=[
            ("read", {"path": "src1.csv"}),
            ("read", {"path": "src2.csv"}),
            ("read", {"path": "src3.csv"}),
            ("write", {"path": "out1.txt", "content": "merged1"}),
            ("write", {"path": "out2.txt", "content": "merged2"}),
            ("read", {"path": "out1.txt"}),
        ],
    ) == (None, "inherit")

    # 4) Zero post-mutation read checks: 1 write stays "medium"; >=2 writes -> "inherit".
    assert await _run_r1_case(
        "zero_post_read_single",
        actions=[("write", {"path": "out.txt", "content": "unchecked"})],
    ) == ("medium", "medium")
    assert await _run_r1_case(
        "zero_post_read",
        actions=[
            ("write", {"path": "out1.txt", "content": "unchecked1"}),
            ("write", {"path": "out2.txt", "content": "unchecked2"}),
        ],
    ) == (None, "inherit")

    # 5) Complex GUI (>= 6 gui_tool_calls) alone stays "medium".
    assert await _run_r1_case(
        "complex_gui",
        actions=[
            ("write", {"path": "out.txt", "content": "ok"}),
            ("read", {"path": "out.txt"}),
            *[("browser", {"action": "click"}) for _ in range(6)],
        ],
    ) == ("medium", "medium")

    # 6) Open browser tab (open_tab_count > 0 via localhost curl) alone stays "medium".
    assert await _run_r1_case(
        "open_tab",
        actions=[
            ("write", {"path": "out.txt", "content": "ok"}),
            ("read", {"path": "out.txt"}),
            ("bash", {"command": "curl -s http://localhost:3000/status"}),
        ],
        open_tabs=[{"index": "0", "title": "App", "url": "http://localhost:3000"}],
    ) == ("medium", "medium")

    # 7) Guardrail block -> "inherit".
    assert await _run_r1_case(
        "guardrail",
        actions=[
            ("write", {"path": "out.txt", "content": "ok"}),
            ("read", {"path": "out.txt"}),
        ],
        add_guardrail_block=True,
    ) == (None, "inherit")

    # 8) Round-2 adaptive effort under Gen 12 Selective Round 2:
    #    - Clean 1-item non-visual repair SKIPS Round 2;
    #    - 1-item non-visual repair with post-repair caveat fires Round 2 at "low";
    #    - multi-item or visual UNMET fires Round 2 at "medium".
    async def _observe_r2_effort(
        case: str,
        r1_findings: str,
        *,
        repair_reply: str = "Repaired.",
        expect_r2: bool = True,
    ) -> tuple[str | None, str] | None:
        ws = tmp_path / f"ws_r2eff_{case}"
        ws.mkdir()
        efforts: list[str | None] = []
        p_step = 0

        def reply(request: ChatRequest) -> list[Any]:
            nonlocal p_step
            p_step += 1
            if p_step == 1:
                return _usage_tool_turn("write", {"path": "out.txt", "content": "v1"}, call_id="e1")
            if p_step == 2:
                return _usage_tool_turn("read", {"path": "out.txt"}, call_id="e2")
            if p_step == 3:
                return _usage_text_turn("Initial draft.")
            return _usage_text_turn(repair_reply)

        sess = Session(
            model=high_model,
            stream_fn=_ScopedTreeStream(reply),
            tools=_make_workspace_tools(ws),
            transcript=Transcript(tmp_path / f"sess_r2eff_{case}"),
            cwd=str(ws),
            system_blocks_provider=lambda: ["stable"],
        )
        sess.set_completion_verification("on", effort="adaptive", strategy="critic")

        async def spy_verify(**kwargs: Any) -> VerifierVerdict:
            efforts.append(kwargs.get("reasoning_effort"))
            if len(efforts) == 1:
                return VerifierVerdict(
                    status="FAIL", findings=r1_findings, ended_by="verdict", commands=1
                )
            return VerifierVerdict(
                status="PASS", findings="MET: verified", ended_by="verdict", commands=1
            )

        monkeypatch.setattr(sess, "verify_completion", spy_verify)
        try:
            await sess.prompt("Do work.")
        finally:
            await sess.dispose()
        if not expect_r2:
            assert len(efforts) == 1
            return None
        assert len(efforts) == 2
        return (
            efforts[1],
            sess.completion_verification_telemetry["verdicts"][1]["critic_effort_resolved"],
        )

    assert (
        await _observe_r2_effort(
            "single_text_clean_skips",
            "UNMET: total must be 42\nObserved 40.",
            repair_reply="Repaired.",
            expect_r2=False,
        )
        is None
    )
    assert await _observe_r2_effort(
        "single_text_caveat",
        "UNMET: total must be 42\nObserved 40.",
        repair_reply="Repaired, though I could not verify the trailing row.",
    ) == (
        "low",
        "low",
    )
    assert await _observe_r2_effort(
        "multi_text",
        "UNMET: a.txt must be 42\nObserved 0.\nUNMET: b.txt must be 99\nObserved 1.",
    ) == ("medium", "medium")
    assert await _observe_r2_effort(
        "single_visual", "UNMET: chart.png legend overlaps axis\nObserved overlap."
    ) == ("medium", "medium")


@pytest.mark.asyncio
async def test_gen11_unmet_images_forwarding_fallback_strict_repair_and_r2_strategy_change(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gen 11 Critic v4 evidence-carrying strict repair:
    1. Critic-cited ``verdict.unmet_images[:2]`` are forwarded directly into warm
       repair ``Message.user(images=...)`` (recording ``repair_attached_unmet_images``),
       WITHOUT redundantly invoking ``screenshot_provider``.
    2. When ``unmet_images`` is empty on a pure CLI turn, ``screenshot_provider``
       is NOT lazily invoked (no blank-desktop wallpaper attached).
    3. Both R1 and R2 use ``strict_evidence_repair=True`` (no unverified dismissal),
       and R2 ``FAIL`` adds ``is_round_two=True`` strategy-change instructions.
    """
    del config_dir
    import base64

    from local_operator.harness.verifier import VerifierVerdict

    img_a = ImageContent(data=base64.b64encode(_png_bytes(32, 24, (200, 10, 10))).decode())
    img_b = ImageContent(data=base64.b64encode(_png_bytes(32, 24, (10, 200, 10))).decode())
    img_c = ImageContent(data=base64.b64encode(_png_bytes(32, 24, (10, 10, 200))).decode())

    ws = tmp_path / "ws_unmet_fwd"
    ws.mkdir()
    shot_calls = 0
    seen_repair_users: list[Any] = []
    p_step = 0

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal p_step
        p_step += 1
        if p_step == 1:
            return _usage_text_turn("Initial visual draft.")
        last_user = next(m for m in reversed(request.messages) if m.role == "user")
        seen_repair_users.append(last_user)
        if p_step == 2:
            return _usage_text_turn("Attempted Round-1 repair.")
        return _usage_text_turn("Applied Round-2 strategy-change repair.")

    def provider() -> bytes:
        nonlocal shot_calls
        shot_calls += 1
        return _png_bytes(48, 36, (80, 80, 80))

    sess = _make_session(
        tmp_path / "sess_unmet_fwd",
        _ScopedTreeStream(reply),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    sess.set_completion_verification("on", effort="medium", screenshot_provider=provider)

    verify_round = 0

    async def spy_verify(**_kw: Any) -> VerifierVerdict:
        nonlocal verify_round
        verify_round += 1
        if verify_round == 1:
            return VerifierVerdict(
                status="FAIL",
                findings="UNMET: Chart overlap on page 1\nObserved overlap.",
                ended_by="verdict",
                commands=1,
                unmet_images=(img_a, img_b, img_c),  # capped to [:2]
            )
        return VerifierVerdict(
            status="FAIL",
            findings="UNMET: Chart overlap on page 1\nStill clipped after R1.",
            ended_by="verdict",
            commands=1,
            unmet_images=(img_b,),
        )

    monkeypatch.setattr(sess, "verify_completion", spy_verify)
    try:
        await sess.prompt("Build chart.png.")
    finally:
        await sess.dispose()

    assert verify_round == 2
    assert len(seen_repair_users) == 2

    # Round 1 repair: received unmet_images[:2] (img_a, img_b), strict_evidence_repair=True,
    # NOT is_round_two, and R1 did NOT invoke screenshot_provider.
    r1_user = seen_repair_users[0]
    r1_imgs = [b for b in r1_user.content if isinstance(b, ImageContent)]
    assert [img.data for img in r1_imgs] == [img_a.data, img_b.data]
    assert "leave already-MET artifacts untouched" in (r1_user.text or "")
    assert "Re-declaring the same finish unchanged is still allowed" not in (r1_user.text or "")
    assert "Round-1 repair failed to clear" not in (r1_user.text or "")

    # Round 2 repair: received unmet_images (img_b), strict_evidence_repair=True AND
    # is_round_two=True strategy-change directive!
    r2_user = seen_repair_users[1]
    r2_imgs = [b for b in r2_user.content if isinstance(b, ImageContent)]
    assert [img.data for img in r2_imgs] == [img_b.data]
    assert "Round-1 repair failed to clear these remaining defect(s): change strategy now" in (
        r2_user.text or ""
    )
    assert "leave already-MET artifacts untouched" in (r2_user.text or "")
    # screenshot_provider was called once for R2 visual recheck only (0 on R1!).
    assert shot_calls == 1

    tel = sess.completion_verification_telemetry
    assert tel["verdicts"][0]["repair_attached_unmet_images"] == 2
    assert tel["verdicts"][1]["repair_attached_unmet_images"] == 1
    assert tel["repair_attached_unmet_images"] == 3

    # CLI turn with empty unmet_images and visual UNMET must NOT call screenshot_provider lazily.
    ws_cli = tmp_path / "ws_cli_no_lazy"
    ws_cli.mkdir()
    cli_shots = 0
    cli_r1_done = False
    cli_repair_imgs: list[ImageContent] = []
    c_step = 0

    def cli_reply(request: ChatRequest) -> list[Any]:
        nonlocal c_step
        c_step += 1
        if c_step == 1:
            return _usage_text_turn("Saved chart.")
        last_user = next(m for m in reversed(request.messages) if m.role == "user")
        cli_repair_imgs.extend(b for b in last_user.content if isinstance(b, ImageContent))
        return _usage_text_turn("Fixed chart.")

    def cli_provider() -> bytes:
        nonlocal cli_shots
        cli_shots += 1
        return _png_bytes(32, 24)

    sess_cli = _make_session(
        tmp_path / "sess_cli_no_lazy",
        _ScopedTreeStream(cli_reply),
        tools=_make_workspace_tools(ws_cli),
        cwd=ws_cli,
    )
    sess_cli.set_completion_verification("on", effort="medium", screenshot_provider=cli_provider)
    sess_cli.set_completion_verification_context(
        remaining_wall_s_provider=lambda: 60.0 if cli_r1_done else 200.0
    )

    async def spy_cli_verify(**_kw: Any) -> VerifierVerdict:
        nonlocal cli_r1_done
        cli_r1_done = True
        return VerifierVerdict(
            status="FAIL",
            findings="UNMET: Chart title missing on chart.png\nNo title.",
            ended_by="verdict",
            commands=1,
            unmet_images=(),
        )

    monkeypatch.setattr(sess_cli, "verify_completion", spy_cli_verify)
    try:
        await sess_cli.prompt("Generate chart.png.")
    finally:
        await sess_cli.dispose()

    assert cli_shots == 0
    assert cli_repair_imgs == []
    assert (
        sess_cli.completion_verification_telemetry["verdicts"][0]["repair_attached_screenshot"]
        is False
    )
    assert (
        sess_cli.completion_verification_telemetry["verdicts"][0]["repair_attached_unmet_images"]
        == 0
    )


@pytest.mark.asyncio
async def test_gen11_universal_round2_single_non_visual_fail_exhausted_and_thresholds(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gen 12 Selective Round-2 recheck:
    1. Skips Round 2 on a clean 1-item non-visual Round-1 FAIL repair (no caveats).
    2. Fires Round 2 on a 1-item non-visual FAIL when the post-repair final draft
       confesses a caveat, at the exact budget boundary (``remaining_wall_s=75.0``,
       ``remaining_usd=0.30``), with ``CRITIC_V4_RECHECK_LIMITS`` and effort ``'low'``.
    3. Still skips Round 2 when Round-1 repair exhausted its ``ScopedRequestBudget``.
    """
    del config_dir
    from local_operator.harness.verifier import (
        CRITIC_V4_RECHECK_LIMITS,
        VerifierVerdict,
    )

    # 1a) Clean 1-item non-visual repair (no post-repair caveat) -> SKIPS Round 2!
    ws_clean = tmp_path / "ws_sel_r2_clean"
    ws_clean.mkdir()
    c_step = 0
    clean_calls: list[dict[str, Any]] = []

    def reply_clean(request: ChatRequest) -> list[Any]:
        nonlocal c_step
        c_step += 1
        if c_step == 1:
            return _usage_tool_turn("write", {"path": "out.txt", "content": "40"}, call_id="c-1")
        if c_step == 2:
            return _usage_tool_turn("read", {"path": "out.txt"}, call_id="c-2")
        if c_step == 3:
            return _usage_text_turn("Wrote out.txt.")
        return _usage_text_turn("Repaired out.txt to 42.")

    sess_clean = _make_session(
        tmp_path / "sess_sel_r2_clean",
        _ScopedTreeStream(reply_clean),
        tools=_make_workspace_tools(ws_clean),
        cwd=ws_clean,
    )
    sess_clean.set_completion_verification("on", effort="adaptive")
    sess_clean.set_completion_verification_context(
        remaining_wall_s_provider=lambda: 300.0,
        remaining_usd_provider=lambda: 2.0,
    )

    async def spy_clean(**kwargs: Any) -> VerifierVerdict:
        clean_calls.append(dict(kwargs))
        return VerifierVerdict(
            status="FAIL",
            findings="UNMET: out.txt must equal 42\nObserved 40.",
            ended_by="verdict",
            commands=1,
        )

    monkeypatch.setattr(sess_clean, "verify_completion", spy_clean)
    try:
        await sess_clean.prompt("Write 42 to out.txt.")
    finally:
        await sess_clean.dispose()

    assert len(clean_calls) == 1
    assert len(sess_clean.completion_verification_telemetry["verdicts"]) == 1

    # 1b) Exact boundary (75.0s, $0.30) on 1-item non-visual FAIL with post-repair
    #     caveat -> Round 2 fires at 'low' effort with CRITIC_V4_RECHECK_LIMITS!
    ws = tmp_path / "ws_univ_r2"
    ws.mkdir()
    r1_done = False
    p_step = 0
    seen_calls: list[dict[str, Any]] = []

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal p_step
        p_step += 1
        if p_step == 1:
            return _usage_tool_turn("write", {"path": "out.txt", "content": "40"}, call_id="u-1")
        if p_step == 2:
            return _usage_tool_turn("read", {"path": "out.txt"}, call_id="u-2")
        if p_step == 3:
            return _usage_text_turn("Wrote out.txt.")
        return _usage_text_turn("Repaired out.txt, though I could not verify the final checksum.")

    sess = _make_session(
        tmp_path / "sess_univ_r2",
        _ScopedTreeStream(reply),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    sess.set_completion_verification("on", effort="adaptive")
    sess.set_completion_verification_context(
        remaining_wall_s_provider=lambda: 75.0 if r1_done else 300.0,
        remaining_usd_provider=lambda: 0.30 if r1_done else 2.0,
    )

    async def spy_verify(**kwargs: Any) -> VerifierVerdict:
        nonlocal r1_done
        seen_calls.append(dict(kwargs))
        if len(seen_calls) == 1:
            r1_done = True
            return VerifierVerdict(
                status="FAIL",
                findings="UNMET: out.txt must equal 42\nObserved 40.",
                ended_by="verdict",
                commands=1,
            )
        return VerifierVerdict(
            status="PASS",
            findings="MET: out.txt now equals 42",
            ended_by="verdict",
            commands=1,
        )

    monkeypatch.setattr(sess, "verify_completion", spy_verify)
    try:
        await sess.prompt("Write 42 to out.txt.")
    finally:
        await sess.dispose()

    assert len(seen_calls) == 2
    assert seen_calls[1]["limits"] == CRITIC_V4_RECHECK_LIMITS
    assert seen_calls[1]["reasoning_effort"] == "low"
    assert "ROUND-2 UNMET-ONLY RECHECK" in seen_calls[1]["request"]
    tel = sess.completion_verification_telemetry
    assert len(tel["verdicts"]) == 2
    assert tel["verdicts"][1]["round"] == 2
    assert tel["verdicts"][1]["critic_effort_resolved"] == "low"
    assert tel["verdicts"][1]["status"] == "PASS"

    # 2) Repair budget exhausted (ScopedRequestBudgetExceeded) -> skips Round 2!
    ws_ex = tmp_path / "ws_r2_exhausted"
    ws_ex.mkdir()
    ex_verify_calls = 0
    ex_step = 0

    def ex_reply(request: ChatRequest) -> list[Any]:
        nonlocal ex_step
        ex_step += 1
        if ex_step == 1:
            return _usage_text_turn("Draft.")
        # Ignore tool_gate and keep issuing tool calls until hard ScopedRequestBudgetExceeded!
        return _usage_tool_turn(
            "write", {"path": "out.txt", "content": f"{ex_step}"}, call_id=f"x-{ex_step}"
        )

    sess_ex = _make_session(
        tmp_path / "sess_r2_exhausted",
        _ScopedTreeStream(ex_reply),
        tools=_make_workspace_tools(ws_ex),
        cwd=ws_ex,
    )
    sess_ex.set_completion_verification("on", effort="medium")
    sess_ex.set_completion_verification_context(
        remaining_wall_s_provider=lambda: 300.0,
        remaining_usd_provider=lambda: 2.0,
    )

    async def spy_ex_verify(**_kw: Any) -> VerifierVerdict:
        nonlocal ex_verify_calls
        ex_verify_calls += 1
        return VerifierVerdict(
            status="FAIL",
            findings="UNMET: out.txt must equal 42\nObserved 0.",
            ended_by="verdict",
            commands=1,
        )

    monkeypatch.setattr(sess_ex, "verify_completion", spy_ex_verify)
    try:
        await sess_ex.prompt("Write 42 to out.txt.")
    finally:
        await sess_ex.dispose()

    assert ex_verify_calls == 1
    assert sess_ex.completion_verification_telemetry["repair_budget_hit"] is True


@pytest.mark.asyncio
async def test_gen11_wave1_major1_deleted_transient_and_empty_visual_files_skip_image_modality(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 MAJOR-1 regression: deleted, transient, directory, or 0-byte
    visual paths in ``mutated_files`` MUST NOT enforce
    ``required_modalities={'image'}`` (avoiding ``render_preview`` deadlocks)."""
    del config_dir
    from local_operator.harness.verifier import VerifierVerdict
    from local_operator.session.session import _needs_visual_audit

    ws = tmp_path / "ws_deleted_vis"
    ws.mkdir()
    (ws / "empty.png").write_bytes(b"")
    (ws / "dir.png").mkdir()
    (ws / "real.png").write_bytes(_png_bytes(16, 16))
    # Direct helper checks against real workspace cwd.
    assert _needs_visual_audit(["deleted.png"], cwd=ws) is False
    assert _needs_visual_audit(["empty.png"], cwd=ws) is False
    assert _needs_visual_audit(["dir.png"], cwd=ws) is False
    assert _needs_visual_audit(["deleted.docx"], request_text="Fix layout", cwd=ws) is False
    assert _needs_visual_audit(["real.png"], cwd=ws) is True

    # Real Session: write transient tmp.png then delete it before turn end ->
    # ledger.mutated_files records tmp.png, yet required_modalities stays empty!
    async def bash_exec(
        tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
    ) -> ToolResult:
        cmd = str(args.get("command") or "")
        if "rm tmp.png" in cmd:
            (ws / "tmp.png").unlink(missing_ok=True)
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="bash",
            content=[TextContent(text="exit_code: 0")],
        )

    tools = list(_make_workspace_tools(ws))
    tools.append(
        AgentTool(
            name="bash",
            label="Bash",
            description="Bash.",
            parameters={"type": "object", "properties": {"command": {"type": "string"}}},
            approval_tier="read",
            execute=bash_exec,
        )
    )

    step = 0
    captured: list[dict[str, Any]] = []

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal step
        step += 1
        if step == 1:
            return _usage_tool_turn("write", {"path": "tmp.png", "content": "temp"}, call_id="d1")
        if step == 2:
            return _usage_tool_turn("bash", {"command": "rm tmp.png"}, call_id="d2")
        if step == 3:
            return _usage_tool_turn("write", {"path": "out.txt", "content": "done"}, call_id="d3")
        if step == 4:
            return _usage_tool_turn("read", {"path": "out.txt"}, call_id="d4")
        return _usage_text_turn("Removed tmp.png and wrote out.txt.")

    sess = _make_session(
        tmp_path / "sess_deleted_vis",
        _ScopedTreeStream(reply),
        tools=tools,
        cwd=ws,
    )
    sess.set_completion_verification("on", effort="adaptive")

    async def spy_verify(**kwargs: Any) -> VerifierVerdict:
        captured.append(dict(kwargs))
        return VerifierVerdict(status="PASS", findings="MET: ok", ended_by="verdict", commands=1)

    monkeypatch.setattr(sess, "verify_completion", spy_verify)
    try:
        await sess.prompt("Clean up tmp.png and write out.txt.")
    finally:
        await sess.dispose()

    assert len(captured) == 1
    assert not (ws / "tmp.png").exists()
    assert captured[0]["typed_evidence"].required_modalities == frozenset()
    tel = sess.completion_verification_telemetry
    assert tel["needs_visual_audit"] is False
    assert tel["verdicts"][0]["needs_visual_audit"] is False


@pytest.mark.asyncio
async def test_gen11_wave1_major3_minor1_empty_image_filtering_and_cited_image_r2_visual(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 MAJOR-3 + MINOR-1 regressions:
    1. Empty/whitespace ``ImageContent`` payloads in ``verdict.unmet_images``
       and ``captured_final_screen`` are filtered out before ``[:2]`` slicing,
       attachment, and telemetry counting.
    2. A Round-1 ``FAIL`` whose prose has NO visual keywords but cites a valid
       ``unmet_image`` (e.g. a browser screenshot for a price mismatch) sets
       ``is_visual_unmet=True`` so Round 2 preserves ``needs_visual_audit=True``,
       ``required_modalities={'image'}``, and adaptive effort ``'medium'``.
    """
    del config_dir
    import base64

    from local_operator.harness.verifier import VerifierVerdict

    valid_img = ImageContent(data=base64.b64encode(_png_bytes(32, 24, (40, 120, 220))).decode())
    empty_img = ImageContent(data="")
    blank_img = ImageContent(data="   \n ")

    # Case 1: R1 FAIL with non-keyword prose + [empty, blank, valid_img] ->
    # filters empty/blank out, forwards [valid_img], and preserves visual R2!
    ws1 = tmp_path / "ws_m3_cited"
    ws1.mkdir()
    seen_verify: list[dict[str, Any]] = []
    seen_r1_repair_imgs: list[ImageContent] = []
    p1 = 0

    def reply1(request: ChatRequest) -> list[Any]:
        nonlocal p1
        p1 += 1
        if p1 == 1:
            return _usage_tool_turn("write", {"path": "cart.txt", "content": "189"}, call_id="c1")
        if p1 == 2:
            return _usage_tool_turn("read", {"path": "cart.txt"}, call_id="c2")
        if p1 == 3:
            return _usage_text_turn("Completed checkout.")
        last_user = next(m for m in reversed(request.messages) if m.role == "user")
        seen_r1_repair_imgs.extend(b for b in last_user.content if isinstance(b, ImageContent))
        return _usage_text_turn("Updated checkout total to $194.")

    sess1 = _make_session(
        tmp_path / "sess_m3_cited",
        _ScopedTreeStream(reply1),
        tools=_make_workspace_tools(ws1),
        cwd=ws1,
    )
    sess1.set_completion_verification("on", effort="adaptive")

    async def spy_verify1(**kwargs: Any) -> VerifierVerdict:
        seen_verify.append(dict(kwargs))
        if len(seen_verify) == 1:
            return VerifierVerdict(
                status="FAIL",
                # Deliberately ZERO visual keywords in requirement or observation!
                findings="UNMET: Checkout total must be $194\nObserved $189 instead of $194.",
                ended_by="verdict",
                commands=1,
                unmet_images=(empty_img, blank_img, valid_img),
            )
        return VerifierVerdict(
            status="PASS",
            findings="MET: Checkout total is $194",
            ended_by="verdict",
            commands=1,
        )

    monkeypatch.setattr(sess1, "verify_completion", spy_verify1)
    try:
        await sess1.prompt("Complete checkout for $194.")
    finally:
        await sess1.dispose()

    assert len(seen_verify) == 2
    assert [img.data for img in seen_r1_repair_imgs] == [valid_img.data]
    # Round 2 preserved visual modality & "medium" adaptive effort!
    assert seen_verify[1]["typed_evidence"].required_modalities == frozenset({"image"})
    assert seen_verify[1]["reasoning_effort"] == "medium"
    tel1 = sess1.completion_verification_telemetry
    assert tel1["verdicts"][0]["repair_attached_unmet_images"] == 1
    assert tel1["verdicts"][1]["needs_visual_audit"] is True
    assert tel1["verdicts"][1]["critic_effort_resolved"] == "medium"

    # Case 2: All unmet_images empty + empty captured_final_screen on GUI visual FAIL ->
    # neither broken payload is attached to the repair prompt!
    ws2 = tmp_path / "ws_m3_empty_fb"
    ws2.mkdir()
    r2_imgs: list[ImageContent] = []
    p2 = 0
    r2_done = False

    async def browser_exec(
        tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
    ) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="browser",
            content=[TextContent(text="clicked")],
        )

    tools2 = list(_make_workspace_tools(ws2))
    tools2.append(
        AgentTool(
            name="browser",
            label="Browser",
            description="Browser.",
            parameters={"type": "object", "properties": {"action": {"type": "string"}}},
            approval_tier="read",
            execute=browser_exec,
        )
    )

    def reply2(request: ChatRequest) -> list[Any]:
        nonlocal p2
        p2 += 1
        if p2 == 1:
            return _usage_tool_turn("browser", {"action": "click"}, call_id="b1")
        if p2 == 2:
            return _usage_text_turn("Done.")
        last_user = next(m for m in reversed(request.messages) if m.role == "user")
        r2_imgs.extend(b for b in last_user.content if isinstance(b, ImageContent))
        return _usage_text_turn("Fixed.")

    sess2 = _make_session(
        tmp_path / "sess_m3_empty_fb",
        _ScopedTreeStream(reply2),
        tools=tools2,
        cwd=ws2,
    )
    sess2.set_completion_verification(
        "on",
        effort="medium",
        screenshot_provider=lambda: blank_img,
    )
    sess2.set_completion_verification_context(
        remaining_wall_s_provider=lambda: 60.0 if r2_done else 200.0
    )

    async def spy_verify2(**_kw: Any) -> VerifierVerdict:
        nonlocal r2_done
        r2_done = True
        return VerifierVerdict(
            status="FAIL",
            findings="UNMET: Chart overlap on screen\nObserved overlap.",
            ended_by="verdict",
            commands=1,
            unmet_images=(empty_img, blank_img),
        )

    monkeypatch.setattr(sess2, "verify_completion", spy_verify2)
    try:
        await sess2.prompt("Check chart layout.")
    finally:
        await sess2.dispose()

    assert r2_imgs == []
    tel2 = sess2.completion_verification_telemetry
    assert tel2["verdicts"][0]["repair_attached_screenshot"] is False
    assert tel2["verdicts"][0]["repair_attached_unmet_images"] == 0


# ---------------------------------------------------------------------------
# Gen 12 PR 12-A: Step 2.5 zero-cost warm self-confession auto-fix wiring
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen12_self_confession_step25_fires_once_hands_off_to_critic_and_uninstalls_budget(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Step 2.5 fires ONCE on a confessed gap before Step 3 Critic, runs warm
    under ``ScopedRequestBudget(8, scope="self-confession-fix")``, records
    scrubbed telemetry, uninstalls the scoped budget cleanly, and hands the
    updated clean draft to Step 3 inside a single ``AgentEndEvent``."""
    del config_dir
    from local_operator.compaction.cutpoint import RENDERED_INJECTION_KEY
    from local_operator.harness.completion_gate import SELF_CONFESSION_FIX_MAX_REQUESTS
    from local_operator.harness.rows import is_harness_injection
    from local_operator.harness.types import Message
    from local_operator.harness.verifier import VerifierVerdict

    ws = tmp_path / "ws_gen12_confess"
    ws.mkdir()
    secret_tok = "sk-placeholder-self-confession"
    parent_step = 0
    fix_prompt_seen: list[str] = []
    critic_claims: list[str] = []
    agent_ends: list[AgentEndEvent] = []

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal parent_step
        parent_step += 1
        if parent_step == 1:
            return _usage_tool_turn(
                "write",
                {"path": "slide.txt", "content": "draft"},
                call_id="w-1",
            )
        if parent_step == 2:
            # Draft 1 confesses a defect WITH the secret token inside the
            # confessed caveat sentence itself so scrubbing is genuinely tested.
            return _usage_text_turn(
                f"Saved slide.txt. Three things look slightly off on slide 2 (key={secret_tok})."
            )
        if parent_step == 3:
            last_user = next(m for m in reversed(request.messages) if m.role == "user")
            fix_prompt_seen.append(last_user.text or "")
            assert (last_user.provider_payload or {}).get(RENDERED_INJECTION_KEY) is True
            assert is_harness_injection(last_user)
            return _usage_tool_turn(
                "write",
                {"path": "slide.txt", "content": "fixed"},
                call_id="w-2",
            )
        if parent_step == 4:
            return _usage_tool_turn("read", {"path": "slide.txt"}, call_id="r-1")
        return _usage_text_turn("Fixed slide 2 alignment and verified saved output cleanly.")

    stream = _ScopedTreeStream(reply)
    sess = _make_session(
        tmp_path / "sess_gen12_confess",
        stream,
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    sess.set_completion_verification("auto", effort="medium")
    sess.set_completion_verification_context(
        remaining_wall_s_provider=lambda: 300.0,
        remaining_usd_provider=lambda: 2.0,
        secrets=(secret_tok,),
    )
    sess.subscribe(lambda evt: agent_ends.append(evt) if isinstance(evt, AgentEndEvent) else None)

    async def spy_verify(**kwargs: Any) -> VerifierVerdict:
        # Step 2.5's ScopedRequestBudget MUST be uninstalled BEFORE Step 3 runs.
        assert stream._scoped_request_budgets == []
        critic_claims.append(str(kwargs.get("claim") or ""))
        return VerifierVerdict(status="PASS", findings="MET: fixed", ended_by="verdict", commands=1)

    monkeypatch.setattr(sess, "verify_completion", spy_verify)
    try:
        await sess.prompt("Update slide 2.")
    finally:
        await sess.dispose()

    assert SELF_CONFESSION_FIX_MAX_REQUESTS == 8
    assert len(agent_ends) == 1
    assert len(fix_prompt_seen) == 1
    assert "Three things look slightly off on slide 2" in fix_prompt_seen[0]
    assert secret_tok not in fix_prompt_seen[0]
    assert secret_tok[:12] not in fix_prompt_seen[0]
    assert critic_claims == ["Fixed slide 2 alignment and verified saved output cleanly."]
    assert (ws / "slide.txt").read_text(encoding="utf-8") == "fixed"

    tel = sess.completion_verification_telemetry
    assert tel["self_confession_fix_triggered"] is True
    assert len(tel["self_confession_fix_snippets"]) == 1
    assert "Three things look slightly off on slide 2" in tel["self_confession_fix_snippets"][0]
    assert secret_tok not in tel["self_confession_fix_snippets"][0]
    assert secret_tok[:12] not in tel["self_confession_fix_snippets"][0]
    assert tel["self_confession_fix_requests"] == 3
    assert tel["triggered"] is True
    assert len(tel["verdicts"]) == 1
    assert tel["verdicts"][0]["status"] == "PASS"

    # Strict 1/turn latch: if Draft 2 STILL confesses a caveat, Step 2.5 does NOT
    # re-fire a second time in the same turn and hands off directly to Step 3.
    ws_latch = tmp_path / "ws_gen12_latch"
    ws_latch.mkdir()
    latch_step = 0
    latch_verify_claims: list[str] = []

    def reply_latch(request: ChatRequest) -> list[Any]:
        nonlocal latch_step
        del request
        latch_step += 1
        if latch_step == 1:
            return _usage_tool_turn("write", {"path": "out.txt", "content": "v1"}, call_id="l-1")
        if latch_step == 2:
            return _usage_text_turn("The bars still have their Q1 proportions.")
        return _usage_text_turn("Checked again; the bars still have their Q1 proportions.")

    sess_latch = _make_session(
        tmp_path / "sess_gen12_latch",
        _ScopedTreeStream(reply_latch),
        tools=_make_workspace_tools(ws_latch),
        cwd=ws_latch,
    )
    sess_latch.set_completion_verification("on", effort="medium")

    async def spy_verify_latch(**kwargs: Any) -> VerifierVerdict:
        latch_verify_claims.append(str(kwargs.get("claim") or ""))
        return VerifierVerdict(status="PASS", findings="MET: ok", ended_by="verdict", commands=1)

    monkeypatch.setattr(sess_latch, "verify_completion", spy_verify_latch)
    try:
        await sess_latch.prompt("Update chart.")
    finally:
        await sess_latch.dispose()

    assert latch_step == 3
    assert latch_verify_claims == ["Checked again; the bars still have their Q1 proportions."]
    tel_latch = sess_latch.completion_verification_telemetry
    assert tel_latch["self_confession_fix_triggered"] is True
    assert tel_latch["self_confession_fix_requests"] == 1
    assert isinstance(sess_latch._context.messages[-1], Message)


@pytest.mark.asyncio
async def test_gen12_self_confession_step25_skips_clean_off_no_workspace_and_low_budgets(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Step 2.5 short-circuits with zero extra requests on clean drafts,
    ``mode="off"``, ``no_workspace`` (even when ``mode="on"``), and wall/USD
    budgets below ``45.0s`` / ``$0.15`` (or ``NaN``)."""
    del config_dir
    import math

    from local_operator.harness.verifier import VerifierVerdict

    cases = [
        ("clean_draft", "on", True, 300.0, 2.0, "Updated and verified cleanly."),
        ("mode_off", "off", True, 300.0, 2.0, "Three things look slightly off."),
        ("no_workspace_on", "on", False, 300.0, 2.0, "Three things look slightly off."),
        ("low_wall", "on", True, 44.9, 2.0, "Three things look slightly off."),
        ("nan_wall", "on", True, math.nan, 2.0, "Three things look slightly off."),
        ("low_usd", "on", True, 300.0, 0.14, "Three things look slightly off."),
        ("nan_usd", "on", True, 300.0, math.nan, "Three things look slightly off."),
    ]

    for name, mode, has_ws, wall_s, usd, draft in cases:
        ws = tmp_path / f"ws_skip_{name}"
        ws.mkdir()
        parent_calls = 0

        def make_reply(text_out: str, use_tool: bool) -> Any:
            def _reply(request: ChatRequest) -> list[Any]:
                nonlocal parent_calls
                del request
                parent_calls += 1
                if use_tool and parent_calls == 1:
                    return _usage_tool_turn(
                        "write", {"path": "a.txt", "content": "ok"}, call_id="w-0"
                    )
                return _usage_text_turn(text_out)

            return _reply

        async def _mcp_exec(
            tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
        ) -> ToolResult:
            del args
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="mcp__catalog_search",
                content=[TextContent(text="ok")],
            )

        mcp_only_tool = AgentTool(
            name="mcp__catalog_search",
            label="Search",
            description="Search catalog.",
            parameters={"type": "object", "properties": {}},
            approval_tier="read",
            execute=_mcp_exec,
        )
        tools = _make_workspace_tools(ws) if has_ws else [mcp_only_tool]
        sess = _make_session(
            tmp_path / f"sess_skip_{name}",
            _ScopedTreeStream(make_reply(draft, has_ws)),
            tools=tools,
            cwd=ws,
        )
        sess.set_completion_verification(mode, effort="medium")  # type: ignore[arg-type]
        sess.set_completion_verification_context(
            remaining_wall_s_provider=lambda w=wall_s: w,
            remaining_usd_provider=lambda u=usd: u,
        )

        async def _pass_verify(**_kw: Any) -> VerifierVerdict:
            return VerifierVerdict(status="PASS", findings="MET: ok", ended_by="verdict")

        monkeypatch.setattr(sess, "verify_completion", _pass_verify)
        try:
            await sess.prompt("Do work.")
        finally:
            await sess.dispose()

        expected_calls = 2 if has_ws else 1
        assert parent_calls == expected_calls, name
        tel = sess.completion_verification_telemetry
        assert tel["self_confession_fix_triggered"] is False, name
        assert tel["self_confession_fix_snippets"] == [], name
        assert tel["self_confession_fix_requests"] == 0, name


@pytest.mark.asyncio
async def test_gen12_self_confession_step25_enforces_8_request_cap_and_resets_across_turns(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Step 2.5 enforces ``ScopedRequestBudget(8, scope="self-confession-fix")``
    (issuing the ``Self-fix request budget reached`` cue at request 7, stopping
    at 8, uninstalling before Step 3) and resets its per-turn latch cleanly on
    subsequent user turns."""
    del config_dir
    from local_operator.harness.verifier import VerifierVerdict

    ws = tmp_path / "ws_gen12_cap"
    ws.mkdir()
    turn_step = 0
    saw_self_fix_budget_cue = False

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal turn_step, saw_self_fix_budget_cue
        turn_step += 1
        for msg in request.messages:
            if msg.role == "tool" and "Self-fix request budget reached" in (msg.text or ""):
                saw_self_fix_budget_cue = True
        if turn_step == 1:
            return _usage_tool_turn("write", {"path": "x.txt", "content": "0"}, call_id="t1")
        if turn_step == 2:
            return _usage_text_turn("A faint patch of background shows between his legs.")
        # Step 2.5 warm fix requests 1..7 keep calling write; request 7's tool
        # call is refused by the reserved handoff gate -> request 8 concludes!
        if 3 <= turn_step <= 9:
            return _usage_tool_turn(
                "write",
                {"path": "x.txt", "content": f"fix-{turn_step}"},
                call_id=f"fix-{turn_step}",
            )
        if turn_step == 10:
            return _usage_text_turn("Wrapped up fix cleanly within request budget.")
        # Turn 2: fresh turn should re-arm Step 2.5 latch!
        if turn_step == 11:
            return _usage_text_turn("The imported bookmarks won't show up in the Chrome tab.")
        return _usage_text_turn("Reloaded Chrome and verified bookmarks appear cleanly.")

    stream = _ScopedTreeStream(reply)
    sess = _make_session(
        tmp_path / "sess_gen12_cap",
        stream,
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    sess.set_completion_verification("on", effort="medium")
    # A caller-installed cap: only then are the check budgets enforced.
    sess.set_completion_verification_context(remaining_wall_s_provider=lambda: 3600.0)
    verify_calls = 0

    async def spy_verify(**_kw: Any) -> VerifierVerdict:
        nonlocal verify_calls
        verify_calls += 1
        assert stream._scoped_request_budgets == []
        return VerifierVerdict(status="PASS", findings="MET: ok", ended_by="verdict")

    monkeypatch.setattr(sess, "verify_completion", spy_verify)
    try:
        await sess.prompt("Turn 1 task.")
        tel_t1 = sess.completion_verification_telemetry
        assert saw_self_fix_budget_cue is True
        assert tel_t1["self_confession_fix_triggered"] is True
        assert tel_t1["self_confession_fix_requests"] == 8
        assert verify_calls == 1

        # Turn 2: latch must reset cleanly and fire Step 2.5 once more.
        await sess.prompt("Turn 2 task.")
        tel_t2 = sess.completion_verification_telemetry
        assert tel_t2["self_confession_fix_requests"] == 9
        assert len(tel_t2["self_confession_fix_snippets"]) == 2
        assert verify_calls == 2
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_gen12_wave1_blocker1_step25_never_fires_after_step3_or_stacks_budgets(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 BLOCKER-1 regression: once Step 3 Critic has started, repaired,
    or hard-latched (or while any ScopedRequestBudget is active), Step 2.5 MUST
    NOT fire or stack a second budget on top of Step 3's repair budget.

    Covers:
    (a) Clean Draft 1 -> R1 FAIL -> R1 repair yields a caveat draft -> R2 Critic
        runs cleanly with zero budget stacking and passes.
    (b) Clean Draft 1 -> R1 FAIL -> R1 repair clean -> R2 FAIL (hard-latched) ->
        R2 repair yields a caveat draft -> turn terminates without Step 2.5.
    (c) Clean Draft 1 -> R1 INCONCLUSIVE -> verifier-unverified yields a caveat
        draft -> turn terminates without Step 2.5.
    """
    del config_dir
    from local_operator.harness.verifier import VerifierVerdict

    # (a) Clean Draft 1 -> R1 FAIL -> caveat in R1 repair -> R2 Critic runs cleanly.
    ws_a = tmp_path / "ws_b1_a"
    ws_a.mkdir()
    observed_budget_stacks_a: list[list[str]] = []
    verify_calls_a = 0
    step_a = 0

    def reply_a(request: ChatRequest) -> list[Any]:
        nonlocal step_a
        del request
        observed_budget_stacks_a.append(
            [str(getattr(b, "scope", "")) for b in stream_a._scoped_request_budgets]
        )
        step_a += 1
        if step_a == 1:
            return _usage_tool_turn("write", {"path": "out.txt", "content": "v1"}, call_id="a-1")
        if step_a == 2:
            # Clean Draft 1 -> Step 2.5 skips, Step 3 R1 Critic runs!
            return _usage_text_turn("Saved out.txt cleanly.")
        if step_a == 3:
            # R1 repair runs under verifier-repair and emits a caveat draft ->
            # Step 2.5 MUST NOT fire or stack; R2 Critic must run next!
            return _usage_tool_turn("write", {"path": "out.txt", "content": "v2"}, call_id="a-2")
        if step_a == 4:
            return _usage_text_turn("Updated out.txt, though three things look slightly off.")
        return _usage_text_turn("Unexpected extra call.")

    stream_a = _ScopedTreeStream(reply_a)
    sess_a = _make_session(
        tmp_path / "sess_b1_a",
        stream_a,
        tools=_make_workspace_tools(ws_a),
        cwd=ws_a,
    )
    sess_a.set_completion_verification("on", effort="medium")
    sess_a.set_completion_verification_context(
        remaining_wall_s_provider=lambda: 300.0,
        remaining_usd_provider=lambda: 2.0,
    )

    async def spy_verify_a(**_kw: Any) -> VerifierVerdict:
        nonlocal verify_calls_a
        verify_calls_a += 1
        assert stream_a._scoped_request_budgets == []
        if verify_calls_a == 1:
            return VerifierVerdict(
                status="FAIL",
                findings="UNMET: out.txt must contain v2\nObserved v1.",
                ended_by="verdict",
                commands=1,
            )
        return VerifierVerdict(
            status="PASS",
            findings="MET: out.txt contains v2",
            ended_by="verdict",
            commands=1,
        )

    monkeypatch.setattr(sess_a, "verify_completion", spy_verify_a)
    try:
        await sess_a.prompt("Write v2 to out.txt.")
    finally:
        await sess_a.dispose()

    assert verify_calls_a == 2
    assert step_a == 4
    assert all(len(stack) <= 1 for stack in observed_budget_stacks_a), observed_budget_stacks_a
    assert all("self-confession-fix" not in stack for stack in observed_budget_stacks_a)
    tel_a = sess_a.completion_verification_telemetry
    assert tel_a["self_confession_fix_triggered"] is False
    assert tel_a["self_confession_fix_requests"] == 0
    assert tel_a["repair_budget_hit"] is False
    assert len(tel_a["verdicts"]) == 2
    assert tel_a["verdicts"][0]["repair_requests"] == 2
    assert tel_a["verdicts"][1]["status"] == "PASS"

    # (b) Post-R2 hard-latch: caveat in R2 repair MUST NOT trigger Step 2.5.
    ws_b = tmp_path / "ws_b1_b"
    ws_b.mkdir()
    observed_budget_stacks_b: list[list[str]] = []
    verify_calls_b = 0
    step_b = 0

    def reply_b(request: ChatRequest) -> list[Any]:
        nonlocal step_b
        del request
        observed_budget_stacks_b.append(
            [str(getattr(b, "scope", "")) for b in stream_b._scoped_request_budgets]
        )
        step_b += 1
        if step_b == 1:
            return _usage_tool_turn("write", {"path": "out.txt", "content": "v1"}, call_id="b-1")
        if step_b == 2:
            return _usage_text_turn("Saved out.txt cleanly.")
        if step_b == 3:
            return _usage_text_turn("Attempted R1 repair cleanly.")
        if step_b == 4:
            # Post-R2 repair emits a caveat draft while verifier-repair-r2 is active.
            return _usage_text_turn("Tried again, but the chart still looks slightly off.")
        return _usage_text_turn("Unexpected post-hard-latch call.")

    stream_b = _ScopedTreeStream(reply_b)
    sess_b = _make_session(
        tmp_path / "sess_b1_b",
        stream_b,
        tools=_make_workspace_tools(ws_b),
        cwd=ws_b,
    )
    sess_b.set_completion_verification("on", effort="medium")
    sess_b.set_completion_verification_context(
        remaining_wall_s_provider=lambda: 300.0,
        remaining_usd_provider=lambda: 2.0,
    )

    async def spy_verify_b(**_kw: Any) -> VerifierVerdict:
        nonlocal verify_calls_b
        verify_calls_b += 1
        return VerifierVerdict(
            status="FAIL",
            # Two UNMETs ensure Selective Round 2 runs so case (b) exercises the
            # post-R2 hard-latch against a caveat emitted during R2 repair.
            findings=(
                "UNMET: out.txt must equal v3\nObserved v1.\n"
                "UNMET: header must include v3\nObserved missing header."
            ),
            ended_by="verdict",
            commands=1,
        )

    monkeypatch.setattr(sess_b, "verify_completion", spy_verify_b)
    try:
        await sess_b.prompt("Write v3 to out.txt.")
    finally:
        await sess_b.dispose()

    assert verify_calls_b == 2
    assert step_b == 4
    assert all(len(stack) <= 1 for stack in observed_budget_stacks_b), observed_budget_stacks_b
    assert all("self-confession-fix" not in stack for stack in observed_budget_stacks_b)
    tel_b = sess_b.completion_verification_telemetry
    assert tel_b["self_confession_fix_triggered"] is False
    assert tel_b["self_confession_fix_requests"] == 0
    assert tel_b["verdicts"][1]["repair_requests"] == 1
    assert stream_b._scoped_request_budgets == []

    # (c) Post-INCONCLUSIVE check: caveat in verifier-unverified MUST NOT trigger Step 2.5.
    ws_c = tmp_path / "ws_b1_c"
    ws_c.mkdir()
    observed_budget_stacks_c: list[list[str]] = []
    step_c = 0

    def reply_c(request: ChatRequest) -> list[Any]:
        nonlocal step_c
        del request
        observed_budget_stacks_c.append(
            [str(getattr(b, "scope", "")) for b in stream_c._scoped_request_budgets]
        )
        step_c += 1
        if step_c == 1:
            return _usage_tool_turn("write", {"path": "out.txt", "content": "v1"}, call_id="c-1")
        if step_c == 2:
            return _usage_text_turn("Saved out.txt cleanly.")
        return _usage_text_turn("Checked again, though the chart still looks slightly off.")

    stream_c = _ScopedTreeStream(reply_c)
    sess_c = _make_session(
        tmp_path / "sess_b1_c",
        stream_c,
        tools=_make_workspace_tools(ws_c),
        cwd=ws_c,
        completion_challenge_on_inconclusive=True,
    )
    sess_c.set_completion_verification("on", effort="medium")

    async def spy_verify_c(**_kw: Any) -> VerifierVerdict:
        return VerifierVerdict(
            status="INCONCLUSIVE",
            findings="UNVERIFIED: Remote preview\nCould not inspect rendered output.",
            ended_by="verdict",
            commands=1,
        )

    monkeypatch.setattr(sess_c, "verify_completion", spy_verify_c)
    try:
        await sess_c.prompt("Verify out.txt.")
    finally:
        await sess_c.dispose()

    assert step_c == 3
    assert all(len(stack) <= 1 for stack in observed_budget_stacks_c), observed_budget_stacks_c
    assert all("self-confession-fix" not in stack for stack in observed_budget_stacks_c)
    tel_c = sess_c.completion_verification_telemetry
    assert tel_c["self_confession_fix_triggered"] is False
    assert tel_c["self_confession_fix_requests"] == 0
    assert stream_c._scoped_request_budgets == []


@pytest.mark.asyncio
async def test_gen12_wave1_major1_boundary_straddling_secrets_never_leak_prefix(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 MAJOR-1 regression: scrubbing ``final_text`` BEFORE
    ``extract_caveat_snippets`` guarantees that neither a registered secret nor
    an unregistered credential shape straddling char 500 can ever leak a
    partial prefix into telemetry or the warm self-confession fix prompt."""
    del config_dir
    from local_operator.harness.verifier import VerifierVerdict

    registered_secret = "tok_gen12_super_secret_boundary_value_987654321"
    # Unregistered credential shape (Stripe/OpenAI sk-live-... shape).
    # Random per run, so no credential-shaped literal is stored in the repository.
    shape_secret = f"sk-live-{uuid.uuid4().hex}"
    assert len(shape_secret) == 40

    cases = [
        ("shape_at_500", shape_secret, (shape_secret[:8], shape_secret[8:16])),
        ("registered_at_500", registered_secret, (registered_secret[:12], "super_secret")),
    ]
    for case_name, boundary_secret, forbidden_fragments in cases:
        ws = tmp_path / f"ws_m1_{case_name}"
        ws.mkdir()
        lead = f"Three things look slightly off on slide 2 while syncing {registered_secret} "
        # Position ``boundary_secret`` strictly straddling char 500 in the raw draft.
        filler_len = 492 - len(lead) - len(" key=")
        assert filler_len > 0
        draft_with_boundary_secret = f"{lead}{'a' * filler_len} key={boundary_secret} end."
        raw_idx = draft_with_boundary_secret.index(boundary_secret, len(lead))
        assert raw_idx < 500 < raw_idx + len(boundary_secret)

        step = 0
        fix_prompts: list[str] = []

        def make_reply(draft_text: str) -> Any:
            def _reply(request: ChatRequest) -> list[Any]:
                nonlocal step
                step += 1
                if step == 1:
                    return _usage_tool_turn(
                        "write", {"path": "slide.txt", "content": "v1"}, call_id="m1-1"
                    )
                if step == 2:
                    return _usage_text_turn(draft_text)
                last_user = next(m for m in reversed(request.messages) if m.role == "user")
                fix_prompts.append(last_user.text or "")
                return _usage_text_turn("Fixed slide 2 cleanly.")

            return _reply

        sess = _make_session(
            tmp_path / f"sess_m1_{case_name}",
            _ScopedTreeStream(make_reply(draft_with_boundary_secret)),
            tools=_make_workspace_tools(ws),
            cwd=ws,
        )
        sess.set_completion_verification("on", effort="medium")
        sess.set_completion_verification_context(secrets=(registered_secret,))

        async def spy_verify(**_kw: Any) -> VerifierVerdict:
            return VerifierVerdict(status="PASS", findings="MET: ok", ended_by="verdict")

        monkeypatch.setattr(sess, "verify_completion", spy_verify)
        try:
            await sess.prompt("Update slide 2.")
        finally:
            await sess.dispose()

        assert len(fix_prompts) == 1, case_name
        tel = sess.completion_verification_telemetry
        assert tel["self_confession_fix_triggered"] is True, case_name
        assert len(tel["self_confession_fix_snippets"]) == 1, case_name
        snippet = tel["self_confession_fix_snippets"][0]
        prompt = fix_prompts[0]
        for surface in (snippet, prompt):
            assert registered_secret not in surface, case_name
            assert boundary_secret not in surface, case_name
            for frag in forbidden_fragments:
                assert frag not in surface, (case_name, frag, surface)


@pytest.mark.asyncio
async def test_gen12_wave1_major4_budget_exceeded_never_overcounts_past_cap_8(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 MAJOR-4 regression: if Step 2.5 ignores request 7's handoff cue
    and emits a tool call on request 8, attempt 9 raises pre-dispatch
    ``ScopedRequestBudgetExceeded`` (emitting an aborted ``TurnEndEvent`` with
    ``usage=None``). Telemetry MUST report ``self_confession_fix_requests == 8``
    (never 9) and leave zero budgets installed."""
    del config_dir
    from local_operator.harness.completion_gate import SELF_CONFESSION_FIX_MAX_REQUESTS
    from local_operator.harness.verifier import VerifierVerdict

    ws = tmp_path / "ws_m4_cap"
    ws.mkdir()
    step = 0

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal step
        del request
        step += 1
        if step == 1:
            return _usage_tool_turn("write", {"path": "x.txt", "content": "0"}, call_id="m4-1")
        if step == 2:
            return _usage_text_turn("Three things look slightly off on slide 2.")
        # Ignore request 7's handoff cue AND keep issuing tool calls on request 8
        # so attempt 9 hits hard pre-dispatch ScopedRequestBudgetExceeded!
        return _usage_tool_turn(
            "write",
            {"path": "x.txt", "content": f"step-{step}"},
            call_id=f"m4-{step}",
        )

    stream = _ScopedTreeStream(reply)
    sess = _make_session(
        tmp_path / "sess_m4_cap",
        stream,
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    sess.set_completion_verification("on", effort="medium")
    # A caller-installed cap: only then are the check budgets enforced.
    sess.set_completion_verification_context(remaining_wall_s_provider=lambda: 3600.0)

    async def spy_verify(**_kw: Any) -> VerifierVerdict:
        return VerifierVerdict(status="PASS", findings="MET: ok", ended_by="verdict")

    monkeypatch.setattr(sess, "verify_completion", spy_verify)
    try:
        await sess.prompt("Fix slide 2.")
    finally:
        await sess.dispose()

    tel = sess.completion_verification_telemetry
    assert tel["self_confession_fix_triggered"] is True
    assert tel["self_confession_fix_requests"] == SELF_CONFESSION_FIX_MAX_REQUESTS == 8
    assert stream._scoped_request_budgets == []
    assert sess._scoped_request_budgets == []


# ---------------------------------------------------------------------------
# Gen 12 PR 12-C: Critic v5 submit_verdict, stop_when, dossier & gating tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen12_submit_verdict_happy_path_stop_when_zero_extra_request_and_unmet_images(
    tmp_path: Path, config_dir: Path
) -> None:
    """Critic v5 ``submit_verdict`` + ``stop_when``:
    1. Happy path PASS stops immediately after ``submit_verdict`` with ZERO extra
       post-verdict LLM request (2 requests total), charges 0 commands and 0
       ``local_tools``, keeps ``submit_verdict`` out of ``target_tools`` prompt
       instructions while exposing it in the tool list, and records
       ``submit_verdict_used=True``.
    2. FAIL verdict via ``submit_verdict`` citing an image populates
       ``verdict.unmet_images`` via ``cited_unmet_images_from_assessment`` with
       zero extra post-verdict LLM request."""
    del config_dir
    import base64

    from local_operator.harness.verifier import VerifierLimits
    from local_operator.harness.verifier_evidence import (
        SUBMIT_VERDICT_TOOL_NAME,
        VerifierEvidence,
    )

    ws = tmp_path / "ws_sv_happy"
    ws.mkdir()
    img_bad = ImageContent(data=base64.b64encode(_png_bytes(32, 24, (210, 40, 40))).decode())

    async def inspect_exec(
        tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
    ) -> ToolResult:
        if args.get("render_preview"):
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="inspect_target",
                content=[TextContent(text="Rendered chart.png"), img_bad],
            )
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="inspect_target",
            content=[TextContent(text="B2 = 42")],
        )

    inspect_host = AgentTool(
        name="inspect_target",
        label="Inspect",
        description="Inspect target.",
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "render_preview": {"type": "string"},
            },
        },
        approval_tier="read",
        execute=inspect_exec,
    )

    # 1) PASS via submit_verdict -> exact 2 LLM requests (0 post-verdict request!).
    seen_pass_reqs: list[ChatRequest] = []

    def reply_pass(request: ChatRequest) -> list[Any]:
        seen_pass_reqs.append(request)
        if len(seen_pass_reqs) == 1:
            return tool_turn("inspect_target", {"command": "cat out.txt"})
        if len(seen_pass_reqs) == 2:
            return tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "requirements": [
                        {
                            "requirement": "B2 equals 42",
                            "status": "MET",
                            "modality": "text",
                            "evidence_ids": ["inspection-1"],
                            "findings": "Observed B2 = 42.",
                        }
                    ]
                },
            )
        pytest.fail("stop_when must exit immediately after submit_verdict with 0 extra LLM call")

    sess_pass = _make_session(
        tmp_path / "sess_sv_pass",
        _ScopedTreeStream(reply_pass),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    try:
        verdict = await sess_pass.verify_completion(
            request="Set B2 to 42.",
            claim="Done.",
            host_tools=[inspect_host],
            typed_evidence=VerifierEvidence(allow_minor_unverified=True),
            limits=VerifierLimits(
                max_commands=5, local_tool_allowance=0, max_requests=8, wall_s=30
            ),
        )
    finally:
        await sess_pass.dispose()

    assert len(seen_pass_reqs) == 2
    assert verdict.status == "PASS"
    assert verdict.ended_by == "verdict"
    assert verdict.submit_verdict_used is True
    assert verdict.commands == 1
    assert verdict.local_tools == 0
    assert verdict.requests == 2
    # Tool array carries inspect_target + submit_verdict; prompt target_tools
    # names only inspect_target.
    tool_names_offered = {t.name for t in seen_pass_reqs[0].tools}
    assert tool_names_offered == {"inspect_target", SUBMIT_VERDICT_TOOL_NAME}
    prompt0 = first_user_text(seen_pass_reqs[0])
    assert "reached only through inspect_target." in prompt0
    assert "at most 5 commands through inspect_target" in prompt0

    # 2) FAIL via submit_verdict citing sibling text/image -> extracts unmet_images cleanly!
    seen_fail_reqs: list[ChatRequest] = []

    def reply_fail(request: ChatRequest) -> list[Any]:
        seen_fail_reqs.append(request)
        if len(seen_fail_reqs) == 1:
            return tool_turn("inspect_target", {"render_preview": "chart.png"})
        if len(seen_fail_reqs) == 2:
            return tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "requirements": [
                        {
                            "requirement": "Chart title is not clipped",
                            "status": "UNMET",
                            "modality": "image",
                            "evidence_ids": ["inspection-2"],
                            "findings": "Title is clipped at top edge.",
                        }
                    ]
                },
            )
        pytest.fail("stop_when must exit immediately after FAIL submit_verdict")

    sess_fail = _make_session(
        tmp_path / "sess_sv_fail",
        _ScopedTreeStream(reply_fail),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    try:
        v_fail = await sess_fail.verify_completion(
            request="Render chart.png cleanly.",
            claim="Done.",
            host_tools=[inspect_host],
            typed_evidence=VerifierEvidence(
                required_modalities=frozenset({"image"}),
                allow_minor_unverified=True,
            ),
            limits=VerifierLimits(
                max_commands=5, local_tool_allowance=0, max_requests=8, wall_s=30
            ),
        )
    finally:
        await sess_fail.dispose()

    assert len(seen_fail_reqs) == 2
    assert v_fail.status == "FAIL"
    assert v_fail.ended_by == "verdict"
    assert v_fail.submit_verdict_used is True
    assert len(v_fail.unmet_images) == 1
    assert v_fail.unmet_images[0].data == img_bad.data


@pytest.mark.asyncio
async def test_gen12_submit_verdict_allowed_on_cap_requests_plus_one_without_gate_or_overshoot(
    tmp_path: Path, config_dir: Path
) -> None:
    """Calling ``submit_verdict`` alone on ``cap_requests + 1`` is NEVER refused
    by ``tool_gate`` (``request_budget_spent``) and NEVER trips ``overshoot``,
    whereas calling a non-verdict tool on ``cap_requests + 1`` still trips ``overshoot``."""
    del config_dir
    from local_operator.harness.verifier import VerifierLimits
    from local_operator.harness.verifier_evidence import (
        SUBMIT_VERDICT_TOOL_NAME,
        VerifierEvidence,
    )

    ws = tmp_path / "ws_sv_cap"
    ws.mkdir()

    async def inspect_exec(
        tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
    ) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="inspect_target",
            content=[TextContent(text="OK=1")],
        )

    inspect_host = AgentTool(
        name="inspect_target",
        label="Inspect",
        description="Inspect target.",
        parameters={"type": "object", "properties": {"command": {"type": "string"}}},
        approval_tier="read",
        execute=inspect_exec,
    )

    # Limits: cap_requests = 3 (max_commands=1, local_tool_allowance=0).
    # Req 1: inspect_target (cmd 1 of 1)
    # Req 2: inspect_target (refused: command budget used)
    # Req 3 (== cap_requests): inspect_target (refused; state["requests"] >= cap_requests!)
    # Req 4 (== cap_requests + 1): submit_verdict ALONE -> MUST SUCCEED cleanly!
    req_n = 0

    def reply_cap_plus_one(request: ChatRequest) -> list[Any]:
        nonlocal req_n
        del request
        req_n += 1
        if req_n <= 3:
            return tool_turn("inspect_target", {"command": f"echo {req_n}"})
        if req_n == 4:
            return tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "requirements": [
                        {
                            "requirement": "OK equals 1",
                            "status": "MET",
                            "modality": "text",
                            "evidence_ids": ["inspection-1"],
                            "findings": "Observed OK=1.",
                        }
                    ]
                },
            )
        pytest.fail("stop_when must exit immediately after cap_requests + 1 submit_verdict")

    limits = VerifierLimits(max_commands=1, local_tool_allowance=0, max_requests=3, wall_s=30)
    sess = _make_session(
        tmp_path / "sess_sv_cap",
        _ScopedTreeStream(reply_cap_plus_one),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    try:
        verdict = await sess.verify_completion(
            request="Check OK=1",
            claim="Done.",
            host_tools=[inspect_host],
            typed_evidence=VerifierEvidence(allow_minor_unverified=True),
            limits=limits,
        )
    finally:
        await sess.dispose()

    assert req_n == 4
    assert verdict.status == "PASS"
    assert verdict.ended_by == "verdict"
    assert verdict.submit_verdict_used is True
    assert verdict.requests == 4
    assert verdict.commands == 1
    assert "requests" in verdict.caps_hit

    # Negative control: non-verdict tool on cap_requests + 1 STILL trips overshoot -> cancelled!
    ov_n = 0

    def reply_overshoot(request: ChatRequest) -> list[Any]:
        nonlocal ov_n
        del request
        ov_n += 1
        return tool_turn("inspect_target", {"command": f"echo {ov_n}"})

    sess_ov = _make_session(
        tmp_path / "sess_sv_ov",
        _ScopedTreeStream(reply_overshoot),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    try:
        v_ov = await sess_ov.verify_completion(
            request="Check OK=1",
            claim="Done.",
            host_tools=[inspect_host],
            typed_evidence=VerifierEvidence(allow_minor_unverified=True),
            limits=limits,
        )
    finally:
        await sess_ov.dispose()

    assert v_ov.status == "INCONCLUSIVE"
    assert v_ov.ended_by == "requests"
    assert v_ov.submit_verdict_used is False


@pytest.mark.asyncio
async def test_gen12_submit_verdict_parallel_reject_duplicate_noop_and_validation_retry(
    tmp_path: Path, config_dir: Path
) -> None:
    """Critic v5 ``submit_verdict`` real-loop guards:
    1. Parallel ``[inspect_target, submit_verdict]`` in the same assistant message
       rejects ``submit_verdict`` cleanly without stopping; next turn succeeds.
    2. Duplicate standalone ``[submit_verdict, submit_verdict]`` accepts the first
       and treats the second as benign no-op (not parallel rejection).
    3. 1-shot validation retry on bad Evidence ID names valid registry IDs and
       succeeds cleanly on retry.
    4. 1-shot validation retry on missing required ``image`` modality succeeds
       after rendering a preview image on the next turn."""
    del config_dir
    import base64

    from local_operator.harness.verifier import VerifierLimits
    from local_operator.harness.verifier_evidence import (
        SUBMIT_VERDICT_TOOL_NAME,
        VerifierEvidence,
    )

    ws = tmp_path / "ws_sv_guards"
    ws.mkdir()
    img_ok = ImageContent(data=base64.b64encode(_png_bytes(32, 24, (20, 180, 40))).decode())

    async def inspect_exec(
        tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
    ) -> ToolResult:
        if args.get("render_preview"):
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="inspect_target",
                content=[TextContent(text="Rendered ok.png"), img_ok],
            )
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="inspect_target",
            content=[TextContent(text="VAL=42")],
        )

    inspect_host = AgentTool(
        name="inspect_target",
        label="Inspect",
        description="Inspect target.",
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "render_preview": {"type": "string"},
            },
        },
        approval_tier="read",
        execute=inspect_exec,
    )

    def _batched(*calls: tuple[str, dict[str, Any]]) -> list[Any]:
        events: list[Any] = []
        for idx, (name, args) in enumerate(calls):
            events += [
                StreamToolCallDelta(index=idx, id=f"batch-{idx}-{name}", name=name),
                StreamToolCallDelta(index=idx, argument_delta=json.dumps(args)),
            ]
        return [*events, StreamEndEvent(stop_reason="toolUse")]

    valid_payload = {
        "requirements": [
            {
                "requirement": "VAL equals 42",
                "status": "MET",
                "modality": "text",
                "evidence_ids": ["inspection-1"],
                "findings": "Observed VAL=42.",
            }
        ]
    }

    # 1) Parallel inspect_target + submit_verdict rejected cleanly without stopping.
    par_reqs: list[ChatRequest] = []

    def reply_parallel(request: ChatRequest) -> list[Any]:
        par_reqs.append(request)
        if len(par_reqs) == 1:
            return _batched(
                ("inspect_target", {"command": "cat val.txt"}),
                (SUBMIT_VERDICT_TOOL_NAME, valid_payload),
            )
        if len(par_reqs) == 2:
            tool_texts = [
                m.text or "" for m in request.messages if m.role in ("tool", "toolResult")
            ]
            assert any("Call submit_verdict alone in a separate turn" in t for t in tool_texts)
            return tool_turn(SUBMIT_VERDICT_TOOL_NAME, valid_payload)
        pytest.fail("stop_when must exit immediately after standalone submit_verdict")

    sess_par = _make_session(
        tmp_path / "sess_sv_par",
        _ScopedTreeStream(reply_parallel),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    try:
        v_par = await sess_par.verify_completion(
            request="Check VAL=42",
            claim="Done.",
            host_tools=[inspect_host],
            typed_evidence=VerifierEvidence(allow_minor_unverified=True),
            limits=VerifierLimits(
                max_commands=5, local_tool_allowance=0, max_requests=8, wall_s=30
            ),
        )
    finally:
        await sess_par.dispose()

    assert len(par_reqs) == 2
    assert v_par.status == "PASS"
    assert v_par.submit_verdict_used is True

    # 2) Duplicate standalone [submit_verdict, submit_verdict] accepts first + benign no-op second.
    dup_reqs = 0

    def reply_dup(request: ChatRequest) -> list[Any]:
        nonlocal dup_reqs
        del request
        dup_reqs += 1
        if dup_reqs == 1:
            return tool_turn("inspect_target", {"command": "cat val.txt"})
        if dup_reqs == 2:
            return _batched(
                (SUBMIT_VERDICT_TOOL_NAME, valid_payload),
                (
                    SUBMIT_VERDICT_TOOL_NAME,
                    {
                        "requirements": [
                            {
                                "requirement": "Must not overwrite",
                                "status": "UNMET",
                                "modality": "text",
                                "evidence_ids": ["inspection-1"],
                                "findings": "Ignored duplicate.",
                            }
                        ]
                    },
                ),
            )
        pytest.fail("stop_when must exit after duplicate standalone submit_verdict")

    sess_dup = _make_session(
        tmp_path / "sess_sv_dup",
        _ScopedTreeStream(reply_dup),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    try:
        v_dup = await sess_dup.verify_completion(
            request="Check VAL=42",
            claim="Done.",
            host_tools=[inspect_host],
            typed_evidence=VerifierEvidence(allow_minor_unverified=True),
            limits=VerifierLimits(
                max_commands=5, local_tool_allowance=0, max_requests=8, wall_s=30
            ),
        )
    finally:
        await sess_dup.dispose()

    assert dup_reqs == 2
    assert v_dup.status == "PASS"
    assert v_dup.submit_verdict_used is True

    # 3) 1-shot validation retry on bad Evidence ID -> succeeds on retry!
    bad_id_reqs: list[ChatRequest] = []

    def reply_bad_id(request: ChatRequest) -> list[Any]:
        bad_id_reqs.append(request)
        if len(bad_id_reqs) == 1:
            return tool_turn("inspect_target", {"command": "cat val.txt"})
        if len(bad_id_reqs) == 2:
            return tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "requirements": [
                        {
                            "requirement": "VAL equals 42",
                            "status": "MET",
                            "modality": "text",
                            "evidence_ids": ["inspection-99"],
                            "findings": "Observed VAL=42.",
                        }
                    ]
                },
            )
        if len(bad_id_reqs) == 3:
            tool_texts = [
                m.text or "" for m in request.messages if m.role in ("tool", "toolResult")
            ]
            assert any('"inspection-1" (text)' in t for t in tool_texts)
            return tool_turn(SUBMIT_VERDICT_TOOL_NAME, valid_payload)
        pytest.fail("stop_when must exit after retry succeeds")

    sess_bad_id = _make_session(
        tmp_path / "sess_sv_bad_id",
        _ScopedTreeStream(reply_bad_id),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    try:
        v_bad_id = await sess_bad_id.verify_completion(
            request="Check VAL=42",
            claim="Done.",
            host_tools=[inspect_host],
            typed_evidence=VerifierEvidence(allow_minor_unverified=True),
            limits=VerifierLimits(
                max_commands=5, local_tool_allowance=0, max_requests=8, wall_s=30
            ),
        )
    finally:
        await sess_bad_id.dispose()

    assert len(bad_id_reqs) == 3
    assert v_bad_id.status == "PASS"
    assert v_bad_id.submit_verdict_used is True

    # 4) 1-shot validation retry on missing required image modality -> render + retry PASS!
    mod_reqs: list[ChatRequest] = []

    def reply_missing_img(request: ChatRequest) -> list[Any]:
        mod_reqs.append(request)
        if len(mod_reqs) == 1:
            return tool_turn("inspect_target", {"command": "cat val.txt"})
        if len(mod_reqs) == 2:
            return tool_turn(SUBMIT_VERDICT_TOOL_NAME, valid_payload)
        if len(mod_reqs) == 3:
            tool_texts = [
                m.text or "" for m in request.messages if m.role in ("tool", "toolResult")
            ]
            assert any("Missing required modality: image" in t for t in tool_texts)
            return tool_turn("inspect_target", {"render_preview": "ok.png"})
        if len(mod_reqs) == 4:
            return tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "requirements": [
                        {
                            "requirement": "VAL equals 42",
                            "status": "MET",
                            "modality": "text",
                            "evidence_ids": ["inspection-1"],
                            "findings": "Observed VAL=42.",
                        },
                        {
                            "requirement": "Visual chart clean",
                            "status": "MET",
                            "modality": "image",
                            "evidence_ids": ["inspection-3"],
                            "findings": "Observed clean chart.",
                        },
                    ]
                },
            )
        pytest.fail("stop_when must exit after image modality retry succeeds")

    sess_mod = _make_session(
        tmp_path / "sess_sv_mod",
        _ScopedTreeStream(reply_missing_img),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    try:
        v_mod = await sess_mod.verify_completion(
            request="Check VAL=42 and ok.png",
            claim="Done.",
            host_tools=[inspect_host],
            typed_evidence=VerifierEvidence(
                required_modalities=frozenset({"image"}),
                allow_minor_unverified=True,
            ),
            limits=VerifierLimits(
                max_commands=5, local_tool_allowance=0, max_requests=8, wall_s=30
            ),
        )
    finally:
        await sess_mod.dispose()

    assert len(mod_reqs) == 4
    assert v_mod.status == "PASS"
    assert v_mod.submit_verdict_used is True


@pytest.mark.asyncio
async def test_gen12_raw_text_json_fallback_and_format_only_retry_at_zero_rem_commands(
    tmp_path: Path, config_dir: Path
) -> None:
    """When ``rem_commands == 0`` and the verifier emits malformed raw prose,
    ``maybe_follow_up`` STILL allows 1 format-only retry asking to call
    ``submit_verdict`` (or return valid JSON), succeeding via either raw JSON
    fallback (``submit_verdict_used=False``) or ``submit_verdict``
    (``submit_verdict_used=True``)."""
    del config_dir
    from local_operator.harness.verifier import VerifierLimits
    from local_operator.harness.verifier_evidence import (
        SUBMIT_VERDICT_TOOL_NAME,
        VerifierEvidence,
    )

    ws = tmp_path / "ws_fmt_retry"
    ws.mkdir()

    async def inspect_exec(
        tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
    ) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="inspect_target",
            content=[TextContent(text="DATA=99")],
        )

    inspect_host = AgentTool(
        name="inspect_target",
        label="Inspect",
        description="Inspect target.",
        parameters={"type": "object", "properties": {"command": {"type": "string"}}},
        approval_tier="read",
        execute=inspect_exec,
    )

    limits = VerifierLimits(max_commands=1, local_tool_allowance=0, max_requests=3, wall_s=30)
    valid_obj = {
        "requirements": [
            {
                "requirement": "DATA equals 99",
                "status": "MET",
                "modality": "text",
                "evidence_ids": ["inspection-1"],
                "findings": "Observed DATA=99.",
            }
        ]
    }

    for mode in ("raw_json", "submit_verdict"):
        reqs: list[ChatRequest] = []

        def reply(
            request: ChatRequest, _mode: str = mode, _reqs: list[ChatRequest] = reqs
        ) -> list[Any]:
            _reqs.append(request)
            if len(_reqs) == 1:
                return tool_turn("inspect_target", {"command": "cat data.txt"})
            if len(_reqs) == 2:
                # rem_commands == 0 now; emit malformed prose to exercise format-only retry!
                return text_turn("Everything looks great! VERDICT: PASS")
            if len(_reqs) == 3:
                last_user = next(m for m in reversed(request.messages) if m.role == "user")
                assert "Verification format error" in (last_user.text or "")
                assert "submit_verdict" in (last_user.text or "")
                if _mode == "raw_json":
                    return text_turn(json.dumps(valid_obj))
                return tool_turn(SUBMIT_VERDICT_TOOL_NAME, valid_obj)
            pytest.fail(f"Unexpected 4th request in mode={_mode}")

        sess = _make_session(
            tmp_path / f"sess_fmt_{mode}",
            _ScopedTreeStream(reply),
            tools=_make_workspace_tools(ws),
            cwd=ws,
        )
        try:
            v = await sess.verify_completion(
                request="Check DATA=99",
                claim="Done.",
                host_tools=[inspect_host],
                typed_evidence=VerifierEvidence(allow_minor_unverified=True),
                limits=limits,
            )
        finally:
            await sess.dispose()

        assert len(reqs) == 3, mode
        assert v.status == "PASS", mode
        assert v.ended_by == "verdict", mode
        assert v.commands == 1, mode
        assert v.submit_verdict_used is (mode == "submit_verdict"), mode


@pytest.mark.asyncio
async def test_gen12_source_evidence_dossier_wired_with_local_exclusion_and_scrubbing(
    tmp_path: Path, config_dir: Path
) -> None:
    """End-to-end ``_completion_verification_continuation`` -> ``verify_completion``
    wires the 3-tier Worker Source-Evidence Dossier with ``local_source_paths``
    from ``ledger.source_files_read`` excluded from Tier 2/3 and secrets scrubbed,
    recording ``dossier_chars`` in telemetry."""
    del config_dir
    from local_operator.harness.verifier import (
        DOSSIER_TIER1_HEADING,
        DOSSIER_TIER2_HEADING,
        DOSSIER_TIER3_HEADING,
    )
    from local_operator.harness.verifier_evidence import SUBMIT_VERDICT_TOOL_NAME

    ws = tmp_path / "ws_dossier_e2e"
    ws.mkdir()
    secret_val = "sk-gen12-dossier-canary-777888"
    (ws / "source.csv").write_text("LOCAL_CSV_SECRET_BODY_DO_NOT_SPOONFEED=123\n", encoding="utf-8")

    async def ask_exec(tool_call_id: str, args: dict[str, Any], *_r: Any, **_k: Any) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="ask",
            content=[TextContent(text="Use USD currency and round to 2 decimals.")],
        )

    async def web_fetch_exec(
        tool_call_id: str, args: dict[str, Any], *_r: Any, **_k: Any
    ) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="web_fetch",
            content=[TextContent(text=f"FX_USD_RATE=1.00 token={secret_val}")],
        )

    async def bash_exec(tool_call_id: str, args: dict[str, Any], *_r: Any, **_k: Any) -> ToolResult:
        cmd = str(args.get("command") or "")
        if "source.csv" in cmd:
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="bash",
                content=[TextContent(text="BUGGY_LOCAL_PARSE_NEVER_SPOONFEED=999")],
            )
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="bash",
            content=[TextContent(text=f"TAIL_CHECK_OK=yes api={secret_val}")],
        )

    tools = [
        *_make_workspace_tools(ws),
        AgentTool(
            name="ask",
            label="Ask",
            description="Ask user.",
            parameters={"type": "object", "properties": {"question": {"type": "string"}}},
            approval_tier="read",
            execute=ask_exec,
        ),
        AgentTool(
            name="web_fetch",
            label="Web fetch",
            description="Fetch URL.",
            parameters={"type": "object", "properties": {"url": {"type": "string"}}},
            approval_tier="read",
            execute=web_fetch_exec,
        ),
        AgentTool(
            name="bash",
            label="Bash",
            description="Run bash.",
            parameters={"type": "object", "properties": {"command": {"type": "string"}}},
            approval_tier="read",
            execute=bash_exec,
        ),
    ]

    p_step = 0
    verifier_prompts: list[str] = []

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal p_step
        if is_verifier(request):
            if not any(m.role in ("tool", "toolResult") for m in request.messages):
                verifier_prompts.append(first_user_text(request))
                return tool_turn("inspect_target", {"command": "cat out1.txt"})
            return tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "requirements": [
                        {
                            "requirement": "Output matches USD spec",
                            "status": "MET",
                            "modality": "text",
                            "evidence_ids": ["inspection-1"],
                            "findings": "Verified out1.txt.",
                        }
                    ]
                },
            )
        p_step += 1
        if p_step == 1:
            return _usage_tool_turn("ask", {"question": "Which currency?"}, call_id="d-1")
        if p_step == 2:
            return _usage_tool_turn(
                "web_fetch", {"url": "https://fx.example.test/usd"}, call_id="d-2"
            )
        if p_step == 3:
            return _usage_tool_turn("read", {"path": "source.csv"}, call_id="d-3")
        if p_step == 4:
            return _usage_tool_turn("bash", {"command": "cat source.csv"}, call_id="d-4")
        if p_step == 5:
            return _usage_tool_turn(
                "write", {"path": "out1.txt", "content": "USD 123.00"}, call_id="d-5"
            )
        if p_step == 6:
            return _usage_tool_turn("write", {"path": "out2.txt", "content": "done"}, call_id="d-6")
        if p_step == 7:
            return _usage_tool_turn("bash", {"command": "echo verify_tail"}, call_id="d-7")
        return _usage_text_turn("Finished out1.txt and out2.txt.")

    sess = _make_session(
        tmp_path / "sess_dossier_e2e",
        _ScopedTreeStream(reply),
        tools=tools,
        cwd=ws,
    )
    sess.set_completion_verification("auto", effort="medium")
    sess.set_completion_verification_context(secrets=(secret_val,))
    try:
        await sess.prompt("Process source.csv into out1.txt and out2.txt.")
    finally:
        await sess.dispose()

    assert len(verifier_prompts) == 1
    vp = verifier_prompts[0]
    assert DOSSIER_TIER1_HEADING in vp
    assert DOSSIER_TIER2_HEADING in vp
    assert DOSSIER_TIER3_HEADING in vp
    assert "Use USD currency and round to 2 decimals." in vp
    assert "FX_USD_RATE=1.00" in vp
    assert "TAIL_CHECK_OK=yes" in vp
    # Local source reads (both `read` and `bash cat source.csv`) MUST be excluded!
    assert "LOCAL_CSV_SECRET_BODY_DO_NOT_SPOONFEED" not in vp
    assert "BUGGY_LOCAL_PARSE_NEVER_SPOONFEED" not in vp
    # Secret MUST be scrubbed from every tier!
    assert secret_val not in vp

    tel = sess.completion_verification_telemetry
    assert tel["triggered"] is True
    assert tel["skip_reason"] is None
    assert tel["submit_verdict_used"] == 1
    assert tel["dossier_chars"] > 0
    assert tel["verdicts"][0]["submit_verdict_used"] is True
    assert tel["verdicts"][0]["dossier_chars"] == tel["dossier_chars"]


@pytest.mark.asyncio
async def test_gen12_simple_task_skip_gates_and_ambient_final_screen_non_visual_audit(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gen 12 surgical gating in ``_completion_verification_continuation``:
    1. Clean single-file edited+read task (<=8 tool calls) skips Critic ($0) with
       ``skip_reason == 'auto-simple-verified'`` and ZERO ``snapshot_workspace_delta``.
    2. Pure Q&A turn (<6 tool calls, 0 mutations) skips Critic ($0) with
       ``skip_reason == 'auto-simple-qa'`` and ZERO ``snapshot_workspace_delta``.
    3. Single visual deliverable (``chart.png``) does NOT skip (``auto-visual``).
    4. GUI turn attaching ``frame:final_screen`` on non-visual deliverables keeps
       ``needs_visual_audit=False`` and ``required_modalities=frozenset()`` while
       still attaching ``frame:final_screen`` in ``initial_images``."""
    del config_dir
    from local_operator.harness.verifier import VerifierVerdict

    # 1) Simple single-file edited + read task -> auto-simple-verified ($0, 0 delta scans)!
    ws_simple = tmp_path / "ws_simple_skip"
    ws_simple.mkdir()
    step_s = 0

    def reply_simple(request: ChatRequest) -> list[Any]:
        nonlocal step_s
        del request
        step_s += 1
        if step_s == 1:
            return _usage_tool_turn(
                "write", {"path": "notes.txt", "content": "fixed\n"}, call_id="s-1"
            )
        if step_s == 2:
            return _usage_tool_turn("read", {"path": "notes.txt"}, call_id="s-2")
        return _usage_text_turn("Updated notes.txt.")

    sess_simple = _make_session(
        tmp_path / "sess_simple_skip",
        _ScopedTreeStream(reply_simple),
        tools=_make_workspace_tools(ws_simple),
        cwd=ws_simple,
    )
    sess_simple.set_completion_verification("auto", effort="adaptive")
    monkeypatch.setattr(
        sess_simple,
        "verify_completion",
        lambda **_kw: pytest.fail("auto-simple-verified must never call verify_completion"),
    )
    delta_calls = 0
    real_delta = ExecutionArtifactLedger.snapshot_workspace_delta

    def spy_delta(self_ledger: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal delta_calls
        delta_calls += 1
        return real_delta(self_ledger, *args, **kwargs)

    monkeypatch.setattr(ExecutionArtifactLedger, "snapshot_workspace_delta", spy_delta)
    try:
        await sess_simple.prompt("Fix typo in notes.txt.")
    finally:
        await sess_simple.dispose()

    assert delta_calls == 0
    tel_s = sess_simple.completion_verification_telemetry
    assert tel_s["triggered"] is False
    assert tel_s["skip_reason"] == "auto-simple-verified"
    assert tel_s["submit_verdict_used"] == 0
    assert tel_s["dossier_chars"] == 0

    # 2) Pure Q&A turn -> auto-simple-qa ($0, 0 delta scans)!
    ws_qa = tmp_path / "ws_qa_skip"
    ws_qa.mkdir()
    sess_qa = _make_session(
        tmp_path / "sess_qa_skip",
        _ScopedTreeStream(lambda _r: _usage_text_turn("The capital of France is Paris.")),
        tools=_make_workspace_tools(ws_qa),
        cwd=ws_qa,
    )
    sess_qa.set_completion_verification("auto", effort="adaptive")
    monkeypatch.setattr(
        sess_qa,
        "verify_completion",
        lambda **_kw: pytest.fail("auto-simple-qa must never call verify_completion"),
    )
    try:
        await sess_qa.prompt("What is the capital of France?")
    finally:
        await sess_qa.dispose()

    assert delta_calls == 0
    tel_qa = sess_qa.completion_verification_telemetry
    assert tel_qa["triggered"] is False
    assert tel_qa["skip_reason"] == "auto-simple-qa"

    # 3) Single visual deliverable (chart.png) MUST NOT skip -> auto-visual!
    ws_vis = tmp_path / "ws_vis_noskip"
    ws_vis.mkdir()
    step_v = 0
    vis_verify_calls = 0

    def reply_vis(request: ChatRequest) -> list[Any]:
        nonlocal step_v
        del request
        step_v += 1
        if step_v == 1:
            return _usage_tool_turn(
                "write", {"path": "chart.png", "content": "PNGDATA"}, call_id="v-1"
            )
        if step_v == 2:
            return _usage_tool_turn("read", {"path": "chart.png"}, call_id="v-2")
        return _usage_text_turn("Saved chart.png.")

    sess_vis = _make_session(
        tmp_path / "sess_vis_noskip",
        _ScopedTreeStream(reply_vis),
        tools=_make_workspace_tools(ws_vis),
        cwd=ws_vis,
    )
    sess_vis.set_completion_verification("auto", effort="adaptive")

    async def spy_vis_verify(**_kw: Any) -> VerifierVerdict:
        nonlocal vis_verify_calls
        vis_verify_calls += 1
        return VerifierVerdict(
            status="PASS", findings="MET: chart ok", ended_by="verdict", commands=1
        )

    monkeypatch.setattr(sess_vis, "verify_completion", spy_vis_verify)
    try:
        await sess_vis.prompt("Create chart.png.")
    finally:
        await sess_vis.dispose()

    assert vis_verify_calls == 1
    tel_v = sess_vis.completion_verification_telemetry
    assert tel_v["triggered"] is True
    assert tel_v["skip_reason"] is None
    assert tel_v["verdicts"][0]["trigger_reason"] == "auto-visual"

    # 4) GUI turn with screenshot_provider + non-visual mutated files:
    #    frame:final_screen stays attached as initial_images, while
    #    needs_visual_audit is False and required_modalities is empty!
    ws_gui = tmp_path / "ws_gui_ambient"
    ws_gui.mkdir()
    captured_gui: list[dict[str, Any]] = []
    step_g = 0

    async def browser_exec(
        tool_call_id: str, args: dict[str, Any], *_r: Any, **_k: Any
    ) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="browser",
            content=[TextContent(text="clicked")],
        )

    gui_tools = [
        *_make_workspace_tools(ws_gui),
        AgentTool(
            name="browser",
            label="Browser",
            description="Browser action.",
            parameters={"type": "object", "properties": {"action": {"type": "string"}}},
            approval_tier="read",
            execute=browser_exec,
        ),
    ]

    def reply_gui(request: ChatRequest) -> list[Any]:
        nonlocal step_g
        del request
        step_g += 1
        if step_g == 1:
            return _usage_tool_turn("browser", {"action": "click"}, call_id="g-1")
        if step_g == 2:
            return _usage_tool_turn("write", {"path": "notes.txt", "content": "a\n"}, call_id="g-2")
        if step_g == 3:
            return _usage_tool_turn(
                "write", {"path": "summary.txt", "content": "b\n"}, call_id="g-3"
            )
        return _usage_text_turn("Saved notes.txt and summary.txt.")

    sess_gui = _make_session(
        tmp_path / "sess_gui_ambient",
        _ScopedTreeStream(reply_gui),
        tools=gui_tools,
        cwd=ws_gui,
    )
    sess_gui.set_completion_verification(
        "auto",
        effort="adaptive",
        screenshot_provider=lambda: _png_bytes(48, 36),
    )

    async def spy_gui_verify(**kwargs: Any) -> VerifierVerdict:
        captured_gui.append(dict(kwargs))
        return VerifierVerdict(status="PASS", findings="MET: ok", ended_by="verdict", commands=1)

    monkeypatch.setattr(sess_gui, "verify_completion", spy_gui_verify)
    try:
        await sess_gui.prompt("Click and save notes.txt and summary.txt.")
    finally:
        await sess_gui.dispose()

    assert len(captured_gui) == 1
    ev_gui = captured_gui[0]["typed_evidence"]
    assert len(ev_gui.images) == 1  # frame:final_screen IS still attached as initial_images!
    assert ev_gui.required_modalities == frozenset()  # NOT forced to {"image"}!
    tel_g = sess_gui.completion_verification_telemetry
    assert tel_g["needs_visual_audit"] is False
    assert tel_g["verdicts"][0]["needs_visual_audit"] is False
    assert tel_g["verdicts"][0]["verifier_attached_final_screen"] is True


@pytest.mark.asyncio
async def test_gen12_submit_verdict_validation_retry_allowed_at_zero_rem_commands(
    tmp_path: Path, config_dir: Path
) -> None:
    """MAJOR-1 regression: ``can_retry_validation`` allows a 1-shot
    ``submit_verdict`` citation / existing-image retry even when
    ``rem_commands == 0`` as long as request headroom remains and every
    effective required modality is already present in ``typed_evidence.registry``,
    while skipping hopeless retries when a required modality (or any evidence)
    was never captured."""
    del config_dir
    import base64

    from local_operator.harness.verifier import (
        CRITIC_V4_RECHECK_LIMITS,
        CRITIC_V5_LIMITS,
        NOT_DISPATCHED_DETAIL,
        PREVIEW_UNAVAILABLE_DETAIL,
        VerifierLimits,
    )
    from local_operator.harness.verifier_evidence import (
        SUBMIT_VERDICT_TOOL_NAME,
        VerifierEvidence,
        VerifierEvidenceItem,
    )

    ws = tmp_path / "ws_zero_cmd_retry"
    ws.mkdir()
    img = ImageContent(data=base64.b64encode(_png_bytes(16, 12)).decode("ascii"))

    async def inspect_exec(
        tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
    ) -> ToolResult:
        cmd = str(args.get("command") or "")
        if args.get("render_preview") == "missing.pptx":
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="inspect_target",
                content=[TextContent(text="LibreOffice unavailable")],
                is_error=True,
                details={NOT_DISPATCHED_DETAIL: True, PREVIEW_UNAVAILABLE_DETAIL: True},
            )
        if cmd == "fail_cmd":
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="inspect_target",
                content=[TextContent(text="command failed")],
                is_error=True,
            )
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="inspect_target",
            content=[TextContent(text=f"OK:{cmd}")],
        )

    inspect_host = AgentTool(
        name="inspect_target",
        label="Inspect",
        description="Inspect target.",
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "render_preview": {"type": "string"},
            },
        },
        approval_tier="read",
        execute=inspect_exec,
    )

    # 1) Both CRITIC_V5_LIMITS (5/5 cmds, req 6/8 -> 7/8) and
    #    CRITIC_V4_RECHECK_LIMITS (2/2 cmds, req 3/4 -> 4/4): spend all commands,
    #    hit citation typo "inspection-1 (text)" on submit_verdict, get 1 retry,
    #    and succeed on the next turn without burning any commands.
    for case_name, lim in (
        ("critic_v5", CRITIC_V5_LIMITS),
        ("recheck_v4", CRITIC_V4_RECHECK_LIMITS),
    ):
        reqs: list[ChatRequest] = []

        def reply_typo(
            request: ChatRequest,
            _lim: VerifierLimits = lim,
            _reqs: list[ChatRequest] = reqs,
        ) -> list[Any]:
            _reqs.append(request)
            n = len(_reqs)
            if n <= _lim.max_commands:
                return tool_turn("inspect_target", {"command": f"check_{n}"})
            if n == _lim.max_commands + 1:
                return tool_turn(
                    SUBMIT_VERDICT_TOOL_NAME,
                    {
                        "requirements": [
                            {
                                "requirement": "Checks pass",
                                "status": "MET",
                                "modality": "text",
                                "evidence_ids": ["inspection-1 (text)"],
                                "findings": "Observed OK:check_1.",
                            }
                        ]
                    },
                )
            if n == _lim.max_commands + 2:
                tool_texts = [
                    m.text or "" for m in request.messages if m.role in ("tool", "toolResult")
                ]
                assert any('"inspection-1" (text)' in t for t in tool_texts), tool_texts
                return tool_turn(
                    SUBMIT_VERDICT_TOOL_NAME,
                    {
                        "requirements": [
                            {
                                "requirement": "Checks pass",
                                "status": "MET",
                                "modality": "text",
                                "evidence_ids": ["inspection-1"],
                                "findings": "Observed OK:check_1.",
                            }
                        ]
                    },
                )
            pytest.fail(f"Unexpected extra request #{n} for {case_name}")

        sess = _make_session(
            tmp_path / f"sess_retry_{case_name}",
            _ScopedTreeStream(reply_typo),
            tools=_make_workspace_tools(ws),
            cwd=ws,
        )
        try:
            verdict = await sess.verify_completion(
                request="Verify output.",
                claim="Done.",
                host_tools=[inspect_host],
                typed_evidence=VerifierEvidence(allow_minor_unverified=True),
                limits=lim,
            )
        finally:
            await sess.dispose()

        assert verdict.status == "PASS", (case_name, verdict)
        assert verdict.ended_by == "verdict", case_name
        assert verdict.submit_verdict_used is True, case_name
        assert verdict.commands == lim.max_commands, case_name
        assert len(reqs) == lim.max_commands + 2, case_name
        assert verdict.requests == lim.max_commands + 2, case_name

    # 2) Already-captured image in registry at rem_commands == 0: omitting the
    #    required image row on req 3/4 triggers 1 retry so Critic cites the
    #    already-captured image on req 4/4 with 0 extra commands -> PASS.
    img_reqs: list[ChatRequest] = []

    def reply_existing_img(request: ChatRequest) -> list[Any]:
        img_reqs.append(request)
        n = len(img_reqs)
        if n <= 2:
            return tool_turn("inspect_target", {"command": f"img_check_{n}"})
        if n == 3:
            return tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "requirements": [
                        {
                            "requirement": "Text check",
                            "status": "MET",
                            "modality": "text",
                            "evidence_ids": ["inspection-1"],
                            "findings": "Observed OK:img_check_1.",
                        }
                    ]
                },
            )
        if n == 4:
            tool_texts = [
                m.text or "" for m in request.messages if m.role in ("tool", "toolResult")
            ]
            assert any("Missing required modality: image" in t for t in tool_texts)
            assert any('"frame:final_screen" (image)' in t for t in tool_texts)
            return tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "requirements": [
                        {
                            "requirement": "Text check",
                            "status": "MET",
                            "modality": "text",
                            "evidence_ids": ["inspection-1"],
                            "findings": "Observed OK:img_check_1.",
                        },
                        {
                            "requirement": "Visual screen clean",
                            "status": "MET",
                            "modality": "image",
                            "evidence_ids": ["frame:final_screen"],
                            "findings": "Observed clean frame.",
                        },
                    ]
                },
            )
        pytest.fail("stop_when must exit after existing-image retry succeeds")

    sess_img = _make_session(
        tmp_path / "sess_retry_existing_img",
        _ScopedTreeStream(reply_existing_img),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    try:
        v_img = await sess_img.verify_completion(
            request="Verify text and visual screen.",
            claim="Done.",
            host_tools=[inspect_host],
            typed_evidence=VerifierEvidence(
                items=(VerifierEvidenceItem("frame:final_screen", img),),
                required_modalities=frozenset({"image"}),
                allow_minor_unverified=True,
            ),
            limits=CRITIC_V4_RECHECK_LIMITS,
        )
    finally:
        await sess_img.dispose()

    assert v_img.status == "PASS", v_img
    assert v_img.commands == 2
    assert v_img.requests == 4
    assert v_img.submit_verdict_used is True

    # 3) preview_unavailable=True relaxes required "image" at rem_commands == 0,
    #    so a citation typo still gets 1 retry and PASSes.
    unavail_reqs: list[ChatRequest] = []

    def reply_preview_unavail(request: ChatRequest) -> list[Any]:
        unavail_reqs.append(request)
        n = len(unavail_reqs)
        if n == 1:
            return tool_turn("inspect_target", {"render_preview": "missing.pptx"})
        if n in (2, 3):
            return tool_turn("inspect_target", {"command": f"xml_{n}"})
        if n == 4:
            return tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "requirements": [
                        {
                            "requirement": "Slide XML valid",
                            "status": "MET",
                            "modality": "text",
                            "evidence_ids": ["inspection-1 (text)"],
                            "findings": "Observed OK:xml_2.",
                        }
                    ]
                },
            )
        if n == 5:
            return tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "requirements": [
                        {
                            "requirement": "Slide XML valid",
                            "status": "MET",
                            "modality": "text",
                            "evidence_ids": ["inspection-1"],
                            "findings": "Observed OK:xml_2.",
                        }
                    ]
                },
            )
        pytest.fail("stop_when must exit after preview_unavailable retry succeeds")

    sess_unavail = _make_session(
        tmp_path / "sess_retry_preview_unavail",
        _ScopedTreeStream(reply_preview_unavail),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    try:
        v_unavail = await sess_unavail.verify_completion(
            request="Verify slide deck.",
            claim="Done.",
            host_tools=[inspect_host],
            typed_evidence=VerifierEvidence(
                required_modalities=frozenset({"image"}),
                allow_minor_unverified=True,
            ),
            limits=VerifierLimits(
                max_commands=2, local_tool_allowance=0, max_requests=6, wall_s=30
            ),
        )
    finally:
        await sess_unavail.dispose()

    assert v_unavail.status == "PASS", v_unavail
    assert v_unavail.commands == 2
    assert v_unavail.requests == 5
    assert v_unavail.submit_verdict_used is True

    # 4) Negative control: required_modalities={"image"} with NO image captured
    #    and rem_commands == 0 MUST NOT waste request 4/4 (accepts immediately).
    no_img_reqs: list[ChatRequest] = []

    def reply_no_img(request: ChatRequest) -> list[Any]:
        no_img_reqs.append(request)
        n = len(no_img_reqs)
        if n <= 2:
            return tool_turn("inspect_target", {"command": f"text_only_{n}"})
        if n == 3:
            return tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "requirements": [
                        {
                            "requirement": "Text check",
                            "status": "MET",
                            "modality": "text",
                            "evidence_ids": ["inspection-1"],
                            "findings": "Observed OK:text_only_1.",
                        }
                    ]
                },
            )
        pytest.fail("Must not waste request 4 when required image is absent at rem_commands == 0")

    sess_no_img = _make_session(
        tmp_path / "sess_no_hopeless_img_retry",
        _ScopedTreeStream(reply_no_img),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    try:
        v_no_img = await sess_no_img.verify_completion(
            request="Verify visual output.",
            claim="Done.",
            host_tools=[inspect_host],
            typed_evidence=VerifierEvidence(
                required_modalities=frozenset({"image"}),
                allow_minor_unverified=True,
            ),
            limits=CRITIC_V4_RECHECK_LIMITS,
        )
    finally:
        await sess_no_img.dispose()

    assert v_no_img.status == "INCONCLUSIVE", v_no_img
    assert v_no_img.ended_by == "verdict"
    assert v_no_img.submit_verdict_used is True
    assert v_no_img.commands == 2
    assert len(no_img_reqs) == 3

    # 5) Negative control: empty registry (every command errored) at
    #    rem_commands == 0 MUST NOT waste request 4/4.
    empty_reg_reqs: list[ChatRequest] = []

    def reply_empty_reg(request: ChatRequest) -> list[Any]:
        empty_reg_reqs.append(request)
        n = len(empty_reg_reqs)
        if n <= 2:
            return tool_turn("inspect_target", {"command": "fail_cmd"})
        if n == 3:
            return tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "requirements": [
                        {
                            "requirement": "Check",
                            "status": "MET",
                            "modality": "text",
                            "evidence_ids": ["inspection-1"],
                            "findings": "Claimed without valid receipt.",
                        }
                    ]
                },
            )
        pytest.fail("Must not waste request 4 when registry is empty at rem_commands == 0")

    sess_empty = _make_session(
        tmp_path / "sess_empty_reg_no_retry",
        _ScopedTreeStream(reply_empty_reg),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    try:
        v_empty = await sess_empty.verify_completion(
            request="Verify output.",
            claim="Done.",
            host_tools=[inspect_host],
            typed_evidence=VerifierEvidence(allow_minor_unverified=True),
            limits=CRITIC_V4_RECHECK_LIMITS,
        )
    finally:
        await sess_empty.dispose()

    assert v_empty.status == "INCONCLUSIVE", v_empty
    assert v_empty.ended_by == "verdict"
    assert v_empty.submit_verdict_used is True
    assert v_empty.commands == 2
    assert len(empty_reg_reqs) == 3


@pytest.mark.asyncio
async def test_gen12_completion_verification_skip_reason_resets_across_turns(
    tmp_path: Path, config_dir: Path
) -> None:
    """MINOR-2 regression: ``_reset_completion_verification_turn_state()``
    clears ``_completion_verification_skip_reason`` at turn start so Turn 1's
    ``'auto-simple-qa'`` never leaks into Turn 2 when Turn 2 switches to
    ``mode='off'`` or aborts/errors."""
    del config_dir
    ws = tmp_path / "ws_skip_reset"
    ws.mkdir()
    turn_idx = 0

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal turn_idx
        del request
        turn_idx += 1
        if turn_idx == 4:
            raise RuntimeError("simulated provider stream failure")
        return _usage_text_turn(f"Answer #{turn_idx}.")

    sess = _make_session(
        tmp_path / "sess_skip_reset",
        _ScopedTreeStream(reply),
        tools=_make_workspace_tools(ws),
        cwd=ws,
    )
    try:
        # Turn 1: auto mode pure Q&A -> sets skip_reason="auto-simple-qa".
        sess.set_completion_verification("auto", effort="adaptive")
        await sess.prompt("What is 2 + 2?")
        assert sess.completion_verification_telemetry["skip_reason"] == "auto-simple-qa"

        # Turn 2: switch to mode="off" -> skip_reason MUST reset to None.
        sess.set_completion_verification("off")
        await sess.prompt("Now mode is off.")
        assert sess.completion_verification_telemetry["skip_reason"] is None

        # Turn 3: back to auto mode pure Q&A -> sets skip_reason="auto-simple-qa".
        sess.set_completion_verification("auto", effort="adaptive")
        await sess.prompt("What is 3 + 3?")
        assert sess.completion_verification_telemetry["skip_reason"] == "auto-simple-qa"

        # Turn 4: errors mid-turn -> skip_reason MUST already have reset to None.
        try:
            await sess.prompt("Trigger stream error.")
        except RuntimeError:
            pass
        assert sess.completion_verification_telemetry["skip_reason"] is None
    finally:
        await sess.dispose()


def test_gen13_needs_visual_audit_excludes_hidden_dotdirs_and_temp_previews(
    tmp_path: Path,
) -> None:
    """Gen 13 PR 1: hidden dot-directory segments and /tmp / tempdir / scratchpad://
    preview images must not trigger mandatory visual audit unless explicitly named
    in ``request_text``, while genuine user deliverables keep returning True."""
    import tempfile

    from local_operator.session.session import _needs_visual_audit

    ws = tmp_path / "workspace"
    ws.mkdir()

    # Create real non-empty files on disk to prove filtering is not just missing-file skipping.
    dot_chrome = ws / ".config" / "google-chrome" / "Default" / "favicon.png"
    dot_chrome.parent.mkdir(parents=True, exist_ok=True)
    dot_chrome.write_bytes(_png_bytes(16, 16))
    dot_local = ws / ".local" / "share" / "Kingsoft" / "preview.png"
    dot_local.parent.mkdir(parents=True, exist_ok=True)
    dot_local.write_bytes(_png_bytes(16, 16))
    dot_cache = ws / ".cache" / "thumbnails" / "thumb.jpg"
    dot_cache.parent.mkdir(parents=True, exist_ok=True)
    dot_cache.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 32)

    outside_tmp = tmp_path / "contact_sheet_preview.png"
    outside_tmp.write_bytes(_png_bytes(16, 16))

    real_pdf = ws / "deliverables" / "summary.pdf"
    real_pdf.parent.mkdir(parents=True, exist_ok=True)
    real_pdf.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n")

    real_pptx = ws / "deck.pptx"
    real_pptx.write_bytes(b"PK\x03\x04dummy-pptx")

    # Ambient hidden dot-dir paths are excluded unless explicitly named.
    assert _needs_visual_audit([".config/google-chrome/Default/favicon.png"], cwd=ws) is False
    assert _needs_visual_audit([".local/share/Kingsoft/preview.png"], cwd=ws) is False
    assert _needs_visual_audit([".cache/thumbnails/thumb.jpg"], cwd=ws) is False
    assert (
        _needs_visual_audit(
            ["/home/user/.config/libreoffice/4/user/gallery/sg30.png"], request_text="Edit CSV"
        )
        is False
    )

    # /tmp, tempfile.gettempdir(), and scratchpad:// scratch previews are excluded unless named.
    assert _needs_visual_audit(["/tmp/contact_sheet.png"], request_text="Check slides") is False
    assert (
        _needs_visual_audit([str(Path(tempfile.gettempdir()) / "page_1.png")], request_text="Check")
        is False
    )
    assert _needs_visual_audit([str(outside_tmp)], request_text="Verify workbook", cwd=ws) is False
    assert _needs_visual_audit(["scratchpad://preview/slide_1.png"], request_text="Check") is False

    # Substring basename and full-path boundary collisions must NOT opt in a temp/hidden preview.
    assert (
        _needs_visual_audit(["/tmp/chart.png"], request_text="Create my_chart.png in Documents")
        is False
    )
    assert _needs_visual_audit(["/tmp/a.png"], request_text="Inspect /tmp/a.png.bak") is False
    assert _needs_visual_audit(["/tmp/a.png"], request_text="Inspect /var/tmp/a.png") is False
    assert _needs_visual_audit([".config/a.png"], request_text="Check my.config/a.png.bak") is False
    assert _needs_visual_audit(["/tmp/a.png"], request_text="Inspect /tmp/a.png.") is True

    # Explicitly named path or basename in request_text overrides exclusion.
    assert (
        _needs_visual_audit(
            ["/tmp/contact_sheet.png"],
            request_text="Save the rendered grid to /tmp/contact_sheet.png.",
        )
        is True
    )
    assert (
        _needs_visual_audit(
            [str(outside_tmp)],
            request_text="Export contact_sheet_preview.png for review.",
            cwd=ws,
        )
        is True
    )
    assert (
        _needs_visual_audit(
            [".config/google-chrome/Default/favicon.png"],
            request_text="Replace favicon.png in the profile.",
            cwd=ws,
        )
        is True
    )

    # Genuine deliverables (including relative ./ paths and workspaces under a hidden root)
    # continue returning True.
    assert _needs_visual_audit(["deliverables/summary.pdf"], cwd=ws) is True
    assert _needs_visual_audit(["./deck.pptx"], cwd=ws) is True
    assert _needs_visual_audit(["/tmp/preview.png", "deliverables/summary.pdf"], cwd=ws) is True

    worktree_ws = tmp_path / ".worktrees" / "pr1"
    worktree_ws.mkdir(parents=True)
    wt_chart = worktree_ws / "out" / "chart.png"
    wt_chart.parent.mkdir(parents=True)
    wt_chart.write_bytes(_png_bytes(16, 16))
    assert _needs_visual_audit(["out/chart.png"], cwd=worktree_ws) is True
    assert _needs_visual_audit([str(wt_chart)], cwd=worktree_ws) is True
