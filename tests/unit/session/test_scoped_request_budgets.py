"""Focused tests for ScopedRequestBudget, subagent_max_requests, and delegation wording."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from local_operator import sdk
from local_operator.harness.request_admission import (
    RequestAdmissionRefused,
    ScopedRequestBudget,
    ScopedRequestBudgetExceeded,
)
from local_operator.harness.types import (
    AbortSignal,
    AgentTool,
    ChatRequest,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolResult,
    Usage,
)
from local_operator.model.configure import SessionStreamFn
from local_operator.prompts_api import render_template
from local_operator.session.request_observation import RequestFinalObservation
from local_operator.session.session import Session
from local_operator.session.spec import SessionSpec, SessionSpecError
from local_operator.session.transcript import Transcript
from local_operator.tools.builtin import _task_tool_description

MODEL = ModelSpec(
    provider="test",
    model_id="m",
    context_window=100_000,
    reasoning_efforts=("low", "medium", "high"),
    reasoning_effort="high",
)


class ForkableBudgetStream:
    """Minimal forkable stream implementing SessionStreamFn's scoped-budget contract."""

    def __init__(
        self,
        responder: Any,
        *,
        root: "ForkableBudgetStream | None" = None,
        scoped_budgets: list[ScopedRequestBudget] | None = None,
    ) -> None:
        self._responder = responder
        self._observation_root = root or self
        self._request_admission: Any = None
        self._request_handlers: list[Any] = []
        self._scoped_request_budgets: list[ScopedRequestBudget] = list(scoped_budgets or ())
        self.requests: list[ChatRequest] = []
        self.root_admission_calls: list[str] = []
        self.closed = False

    def subscribe_requests(self, handler: Any) -> Any:
        root = self._observation_root
        root._request_handlers.append(handler)

        def unsubscribe() -> None:
            try:
                root._request_handlers.remove(handler)
            except ValueError:
                pass

        return unsubscribe

    def install_request_admission(self, policy: Any) -> Any:
        root = self._observation_root
        if root._request_admission is not None:
            raise RuntimeError("request admission is already installed for this session tree")
        root._request_admission = policy

        def uninstall() -> None:
            root._request_admission = None

        return uninstall

    def install_scoped_request_budget(self, budget: ScopedRequestBudget) -> Any:
        self._scoped_request_budgets.append(budget)
        active = True

        def uninstall() -> None:
            nonlocal active
            if active:
                active = False
                try:
                    self._scoped_request_budgets.remove(budget)
                except ValueError:
                    pass

        return uninstall

    def fork(
        self, session_id: str, *, cache_lineage_id: str | None = None
    ) -> "ForkableBudgetStream":
        del session_id, cache_lineage_id
        child = ForkableBudgetStream(
            self._responder,
            root=self._observation_root,
            scoped_budgets=list(self._scoped_request_budgets),
        )
        child.requests = self.requests
        child.root_admission_calls = self.root_admission_calls
        return child

    async def close(self) -> None:
        self.closed = True

    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        async def gen():
            root = self._observation_root
            root_cleanup = None
            req_id = f"req-{len(self.requests) + 1}"
            if root._request_admission is not None:
                self.root_admission_calls.append(req_id)
                root_cleanup = root._request_admission(req_id)
            scoped_finishes = []
            scoped_rollbacks = []
            try:
                for budget in tuple(self._scoped_request_budgets):
                    finish, rollback = budget.admit(req_id)
                    scoped_finishes.append(finish)
                    scoped_rollbacks.append(rollback)
            except BaseException:
                for rollback in reversed(scoped_rollbacks):
                    rollback()
                if root_cleanup is not None:
                    root_cleanup()
                raise
            try:
                self.requests.append(request)
                for event in self._responder(request):
                    yield event
                obs = RequestFinalObservation(
                    request_id=req_id,
                    requested_provider=request.model.provider,
                    requested_model_id=request.model.model_id,
                    usage=Usage(input_tokens=100, output_tokens=20, usd_cost=0.01),
                    usage_reported=True,
                )
                for handler in list(root._request_handlers):
                    handler(obs)
            finally:
                for finish in reversed(scoped_finishes):
                    finish()
                if root_cleanup is not None:
                    root_cleanup()

        return gen()


def test_session_spec_subagent_max_requests_defaults_validation_and_guards() -> None:
    # Default is None so ordinary interactive / lopdev sessions are untouched.
    assert SessionSpec().subagent_max_requests is None
    assert SessionSpec(subagent_max_requests=40).subagent_max_requests == 40
    assert "subagent_max_requests" not in vars(SessionSpec().to_namespace())

    for bad in (True, False, 0, -1, "40", 3.5):
        with pytest.raises(SessionSpecError, match="subagent_max_requests"):
            SessionSpec(subagent_max_requests=bad)  # type: ignore[arg-type]

    with pytest.raises(SessionSpecError, match="subagent_max_requests"):
        sdk._refuse_attach_extras(SessionSpec(resume="abc123def456", subagent_max_requests=10))
    with pytest.raises(SessionSpecError, match="subagent_max_requests"):
        sdk._refuse_spawn_extras(SessionSpec(subagent_max_requests=10))


def test_delegation_guidance_system_md_and_task_tool_description() -> None:
    rendered = " ".join(render_template("system.md", {"has_subagents": True}).split())
    assert "Fresh `task` children pay context cost" in rendered
    assert "per team policy" in rendered
    assert "one owner per mutable state" in rendered
    assert "batch calls" not in rendered

    desc = _task_tool_description(model_choice=True)
    assert "fresh-context cost" in desc
    assert "team policy" in desc
    for role in ("reviewer", "coder", "architect", "manager", "designer", "scout"):
        assert role in desc


@pytest.mark.asyncio
async def test_session_stream_fn_scoped_budget_composes_under_root_admission_and_rolls_back() -> (
    None
):
    """Real SessionStreamFn.__call__ checks root admission BEFORE scoped budgets
    and rolls back earlier scoped reservations when a later budget refuses."""
    stream = SessionStreamFn.__new__(SessionStreamFn)
    stream._observation_root = None
    stream._request_admission = None
    stream._scoped_request_budgets = []

    root_refused = {"flag": True}

    def root_policy(req_id: str) -> Any:
        if root_refused["flag"]:
            raise RequestAdmissionRefused("usd-cap")
        return None

    uninstall_root = stream.install_request_admission(root_policy)
    outer = ScopedRequestBudget(5, scope="verifier-repair")
    inner = ScopedRequestBudget(1, scope="subagent")
    inner.used = 1  # already exhausted

    uninstall_outer = stream.install_scoped_request_budget(outer)
    uninstall_inner = stream.install_scoped_request_budget(inner)
    req = ChatRequest(model=MODEL, system_blocks=["s"], messages=[])

    # 1) Root refusal fires first — neither scoped budget is charged.
    with pytest.raises(RequestAdmissionRefused, match="usd-cap"):
        async for _ in stream(req, None):
            pass
    assert outer.used == 0 and outer.in_flight == 0

    # 2) Root admits, outer charges, inner refuses -> outer rolls back cleanly.
    root_refused["flag"] = False
    with pytest.raises(ScopedRequestBudgetExceeded) as exc_info:
        async for _ in stream(req, None):
            pass
    assert exc_info.value.scope == "subagent"
    assert outer.used == 0 and outer.in_flight == 0
    assert inner.exhausted is True

    uninstall_inner()
    uninstall_outer()
    uninstall_root()
    assert stream._scoped_request_budgets == []
    assert stream._request_admission is None


@pytest.mark.asyncio
async def test_subagent_max_requests_enforced_with_partial_handoff_and_root_admission_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With root admission already installed, a forked subagent enforces
    ``subagent_max_requests`` without replacing root admission, gates tools for a
    clean handoff or stops with an honest partial handoff, and cleans up on exit."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))

    async def ping_exec(tool_call_id, args, signal=None, on_update=None, context=None):
        del args, signal, on_update, context
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="read",
            content=[TextContent(text="ok")],
        )

    read_tool = AgentTool(name="read", description="read", execute=ping_exec)

    # Case A: max_requests=3 -> request 1 calls tool, request 2 calls tool (refused by
    # reserve gate), request 3 sees refusal cue and returns clean handoff (3 requests).
    seen_cues: list[str] = []

    def respond_reserved(request: ChatRequest) -> list[Any]:
        tool_msgs = [m.text for m in request.messages if m.role == "tool"]
        if any("Subagent request budget reached" in text for text in tool_msgs):
            seen_cues.append(tool_msgs[-1])
            return [
                StreamTextDelta(delta="Final concise handoff within budget."),
                StreamEndEvent(stop_reason="stop"),
            ]
        return [
            StreamToolCallDelta(
                index=0,
                id=f"c-{len(tool_msgs) + 1}",
                name="read",
                argument_delta=json.dumps({"path": str(tmp_path / "x.txt")}),
            ),
            StreamEndEvent(stop_reason="toolUse"),
        ]

    stream_a = ForkableBudgetStream(respond_reserved)
    root_calls: list[str] = []
    stream_a.install_request_admission(lambda req_id: root_calls.append(req_id) or None)
    parent_a = Session(
        model=MODEL,
        stream_fn=stream_a,
        tools=[read_tool],
        transcript=Transcript(tmp_path / "sess_a"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    parent_a.set_subagent_max_requests(3)
    job_id_a = parent_a._launch_subagent(label="bounded-a", prompt="inspect files")
    for _ in range(400):
        job_a = parent_a.jobs.get(job_id_a)
        if job_a is not None and job_a.status in ("completed", "failed"):
            break
        await asyncio.sleep(0.01)
    job_a = parent_a.jobs.get(job_id_a)
    assert job_a is not None and job_a.status == "completed"
    assert job_a.result_text == "Final concise handoff within budget."
    assert len(stream_a.requests) == 3
    assert len(seen_cues) == 1
    # Root admission stayed active and saw all 3 child requests; parent stream unmutated.
    assert len(root_calls) == 3
    assert stream_a._scoped_request_budgets == []
    await parent_a.dispose()

    # Case B: model ignores cue and keeps calling tools -> hard cap stops cleanly
    # at max_requests=2 without crashing, returning an honest partial handoff.
    def respond_runaway(request: ChatRequest) -> list[Any]:
        turn_idx = len([m for m in request.messages if m.role == "assistant"]) + 1
        return [
            StreamTextDelta(delta=f"Step {turn_idx} findings."),
            StreamToolCallDelta(
                index=0,
                id=f"r-{turn_idx}",
                name="read",
                argument_delta=json.dumps({"path": str(tmp_path / "y.txt")}),
            ),
            StreamEndEvent(stop_reason="toolUse"),
        ]

    stream_b = ForkableBudgetStream(respond_runaway)
    parent_b = Session(
        model=MODEL,
        stream_fn=stream_b,
        tools=[read_tool],
        transcript=Transcript(tmp_path / "sess_b"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    parent_b.set_subagent_max_requests(2)
    job_id_b = parent_b._launch_subagent(label="bounded-b", prompt="runaway loop")
    for _ in range(400):
        job_b = parent_b.jobs.get(job_id_b)
        if job_b is not None and job_b.status in ("completed", "failed"):
            break
        await asyncio.sleep(0.01)
    job_b = parent_b.jobs.get(job_id_b)
    assert job_b is not None and job_b.status == "completed", job_b
    assert job_b.error_text is None
    assert len(stream_b.requests) == 2
    assert "Subagent stopped at request budget (2/2 requests)" in (job_b.result_text or "")
    assert "Step 2 findings." in (job_b.result_text or "")
    await parent_b.dispose()


@pytest.mark.asyncio
async def test_scoped_budget_inherited_across_nested_forks_and_cleaned_up_on_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A forked grandchild shares its parent child's ScopedRequestBudget (no fresh
    allowance granted on nested fork), and cancelling a running child cleans up
    its scoped budget registration via dispose hooks."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))

    started = asyncio.Event()
    release = asyncio.Event()

    def slow_respond(request: ChatRequest) -> list[Any]:
        del request
        started.set()
        return [StreamTextDelta(delta="working"), StreamEndEvent(stop_reason="stop")]

    stream = ForkableBudgetStream(slow_respond)
    repair_budget = ScopedRequestBudget(max_requests=2, scope="verifier-repair")
    uninstall_repair = stream.install_scoped_request_budget(repair_budget)

    # Fork a child and then a grandchild while the repair budget is active:
    # both inherit the SAME repair_budget object and charge atomically against it!
    child_stream = stream.fork("child-1")
    grandchild_stream = child_stream.fork("grandchild-1")
    assert repair_budget in child_stream._scoped_request_budgets
    assert repair_budget in grandchild_stream._scoped_request_budgets

    # Charge 1 via parent stream and 1 via grandchild stream -> budget is now at 2/2.
    async for _ in stream(ChatRequest(model=MODEL, messages=[]), None):
        pass
    async for _ in grandchild_stream(ChatRequest(model=MODEL, messages=[]), None):
        pass
    assert repair_budget.used == 2

    # 3rd request from child stream is refused before dispatch!
    with pytest.raises(ScopedRequestBudgetExceeded):
        async for _ in child_stream(ChatRequest(model=MODEL, messages=[]), None):
            pass
    assert repair_budget.exhausted is True
    assert len(stream.requests) == 2

    # Uninstalling removes it cleanly from parent stream without affecting root admission.
    uninstall_repair()
    assert stream._scoped_request_budgets == []

    # Now verify cancellation cleanup on a running budgeted subagent.
    class BlockingStream(ForkableBudgetStream):
        def fork(self, session_id: str, *, cache_lineage_id: str | None = None) -> "BlockingStream":
            del session_id, cache_lineage_id
            child = BlockingStream(
                self._responder,
                root=self._observation_root,
                scoped_budgets=list(self._scoped_request_budgets),
            )
            child.requests = self.requests
            child.root_admission_calls = self.root_admission_calls
            return child

        def __call__(self, request: ChatRequest, signal: AbortSignal | None):
            async def gen():
                started.set()
                await release.wait()
                yield StreamTextDelta(delta="late")
                yield StreamEndEvent(stop_reason="stop")

            return gen()

    block_stream = BlockingStream(lambda _r: [])
    created_children: list[ForkableBudgetStream] = []
    orig_fork = block_stream.fork

    def tracking_fork(session_id: str, *, cache_lineage_id: str | None = None):
        forked = orig_fork(session_id, cache_lineage_id=cache_lineage_id)
        created_children.append(forked)
        return forked

    block_stream.fork = tracking_fork  # type: ignore[method-assign]
    started.clear()
    parent = Session(
        model=MODEL,
        stream_fn=block_stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess_cancel"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    parent.set_subagent_max_requests(5)
    job_id = parent._launch_subagent(label="cancel-me", prompt="wait")
    await asyncio.wait_for(started.wait(), timeout=5)
    assert len(created_children) == 1
    assert len(created_children[0]._scoped_request_budgets) == 1
    assert await parent.jobs.cancel(job_id) is True
    for _ in range(200):
        if not created_children[0]._scoped_request_budgets:
            break
        await asyncio.sleep(0.01)
    # Disposed child cleaned up its scoped budget registration on cancellation.
    assert created_children[0]._scoped_request_budgets == []
    assert block_stream._scoped_request_budgets == []
    await parent.dispose()
