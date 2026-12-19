"""Focused tests for ScopedRequestBudget, subagent_max_requests, and delegation wording."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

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
        self.child_requests: list[ChatRequest] = []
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
        child.child_requests = self.child_requests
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
                if self is not root:
                    self.child_requests.append(request)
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


@pytest.mark.asyncio
async def test_session_set_subagent_max_requests_defaults_clearing_and_validation(
    tmp_path: Path,
) -> None:
    stream = ForkableBudgetStream(lambda _req: [StreamEndEvent(stop_reason="stop")])
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess_subagent_limit"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        # Default is None so ordinary interactive / lopdev sessions are untouched.
        assert session._subagent_max_requests is None

        session.set_subagent_max_requests(40)
        assert session._subagent_max_requests == 40
        session.set_subagent_max_requests(1)
        assert session._subagent_max_requests == 1

        # Passing None clears the cap back to unbounded.
        session.set_subagent_max_requests(None)
        assert session._subagent_max_requests is None

        # Invalid values raise ValueError and preserve the previously configured cap.
        session.set_subagent_max_requests(25)
        for bad in (True, False, 0, -1, "40", 3.5):
            with pytest.raises(ValueError, match="subagent_max_requests"):
                session.set_subagent_max_requests(bad)  # type: ignore[arg-type]
        assert session._subagent_max_requests == 25
    finally:
        await session.dispose()


def test_delegation_guidance_system_md_and_task_tool_description() -> None:
    rendered = " ".join(render_template("system.md", {"has_subagents": True}).split())
    assert "Fresh `task` children pay context cost" in rendered
    assert "keep sequential or single-target work in warm context" in rendered
    assert "2+ independent concurrent workstreams" in rendered
    assert "per team policy" in rendered
    assert "one writer per mutable workspace/file at a time" in rendered
    assert "one owner per mutable state" not in rendered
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
    assert len(stream_a.child_requests) == 3
    assert len(seen_cues) == 1
    # Root admission stayed active and saw all 3 child requests; parent stream unmutated.
    assert len(root_calls) >= 3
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
    assert len(stream_b.child_requests) == 2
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


def test_scoped_budget_uninstall_uses_identity_without_remove(tmp_path: Path) -> None:
    """R1-B1: uninstalling a scoped budget removes only that object by identity."""
    stream = SessionStreamFn.__new__(SessionStreamFn)
    stream._observation_root = None
    stream._request_admission = None
    stream._scoped_request_budgets = []

    class _ValueEqualBudget(ScopedRequestBudget):
        def __eq__(self, other: object) -> bool:
            return isinstance(other, _ValueEqualBudget) and (
                self.max_requests,
                self.scope,
            ) == (other.max_requests, other.scope)

    first = _ValueEqualBudget(5, scope="verifier-repair")
    second = _ValueEqualBudget(5, scope="verifier-repair")

    # 1) Direct SessionStreamFn.install_scoped_request_budget identity uninstall.
    uninstall_s1 = stream.install_scoped_request_budget(first)
    uninstall_s2 = stream.install_scoped_request_budget(second)
    uninstall_s2()
    assert stream._scoped_request_budgets == [first]
    assert stream._scoped_request_budgets[0] is first
    uninstall_s2()  # idempotent
    assert stream._scoped_request_budgets == [first]
    uninstall_s1()
    assert stream._scoped_request_budgets == []

    # 2) Session.install_scoped_request_budget identity uninstall (delegating to stream).
    forkable = ForkableBudgetStream(lambda _r: [])
    session = Session(
        model=MODEL,
        stream_fn=forkable,
        tools=[],
        transcript=Transcript(tmp_path / "sess_ident"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    uninstall_first = session.install_scoped_request_budget(first)
    uninstall_second = session.install_scoped_request_budget(second)
    uninstall_second()
    assert session._scoped_request_budgets == [first]
    assert session._scoped_request_budgets[0] is first
    uninstall_second()  # idempotent
    assert session._scoped_request_budgets == [first]
    uninstall_first()
    assert session._scoped_request_budgets == []
    assert forkable._scoped_request_budgets == []


@pytest.mark.asyncio
async def test_tool_gate_refuses_before_approval_guard_provenance_and_post_hooks(
    tmp_path: Path,
) -> None:
    """R1-M1: ``LoopConfig.tool_gate`` refuses BEFORE approvals, guardrails,
    ``file_provenance``, and ``post_tool_hooks``, returning a synthetic error."""
    from local_operator.harness.loop import AgentLoop, LoopContext
    from local_operator.harness.types import LoopConfig, Message, ToolContext

    executed: list[str] = []
    approvals: list[tuple[str, str]] = []
    provenance_events: list[tuple[str, str]] = []
    post_hooks: list[str] = []

    async def write_exec(tool_call_id, args, signal=None, on_update=None, context=None):
        del args, signal, on_update, context
        executed.append(tool_call_id)
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="write",
            content=[TextContent(text="wrote file")],
        )

    async def request_approval(tool_name: str, summary: str) -> bool:
        approvals.append((tool_name, summary))
        return True

    async def file_provenance(stage: str, obj: Any, payload: Any) -> None:
        del payload
        name = getattr(obj, "name", getattr(obj, "role", type(obj).__name__))
        provenance_events.append((stage, str(name)))

    async def post_tool_hooks(
        tool_name: str, args: Any, call_id: str, result: ToolResult
    ) -> list[str]:
        del args, call_id, result
        post_hooks.append(tool_name)
        return ["hook-note"]

    write_tool = AgentTool(
        name="write",
        description="write a file",
        execute=write_exec,
        approval_tier="write",
    )

    step = {"n": 0}

    def stream(request: ChatRequest, signal: AbortSignal | None):
        del signal
        step["n"] += 1

        async def gen():
            if step["n"] == 1:
                yield StreamToolCallDelta(
                    index=0,
                    id="call-gated-1",
                    name="write",
                    argument_delta=json.dumps({"path": str(tmp_path / "a.txt"), "content": "hi"}),
                )
                yield StreamEndEvent(stop_reason="toolUse")
            else:
                tool_texts = [m.text for m in request.messages if m.role == "tool"]
                assert any("Repair request budget reached" in t for t in tool_texts)
                yield StreamTextDelta(delta="Concise handoff after gate.")
                yield StreamEndEvent(stop_reason="stop")

        return gen()

    context = LoopContext(
        system_blocks=["sys"],
        tools=[write_tool],
        messages=[],
        tool_context=ToolContext(cwd=str(tmp_path), request_approval=request_approval),
    )
    gate_msg = "Repair request budget reached (2 of 3 requests used): stop calling tools."
    config = LoopConfig(
        model=MODEL,
        convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
        stream_fn=stream,
        tool_gate=lambda: gate_msg,
        file_provenance=file_provenance,
        post_tool_hooks=post_tool_hooks,
    )

    events = [
        event async for event in AgentLoop().run([Message.user("update file")], context, config)
    ]
    assert executed == []
    assert approvals == []
    assert post_hooks == []
    assert not any(stage in ("executing", "executed") for stage, _ in provenance_events)

    tool_msgs = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].is_error is True
    assert ((tool_msgs[0].provider_payload or {}).get("details") or {}).get("__synthetic") is True
    assert "Repair request budget reached" in tool_msgs[0].text
    assert any(
        getattr(ev, "type", None) == "agent_end"
        and any(m.text == "Concise handoff after gate." for m in getattr(ev, "messages", ()))
        for ev in events
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("subagent_max", [40, None])
async def test_subagent_exhausting_inherited_outer_budget_preserves_partial_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subagent_max: int | None
) -> None:
    """R1-M2: when a subagent exhausts a tighter inherited outer budget (e.g.
    ``verifier-repair`` cap 2 while ``subagent_max_requests`` is 40 or None),
    partial assistant findings and the budget exhaustion notice are preserved."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))

    async def ping_exec(tool_call_id, args, signal=None, on_update=None, context=None):
        del args, signal, on_update, context
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="read",
            content=[TextContent(text="ok")],
        )

    read_tool = AgentTool(name="read", description="read", execute=ping_exec)

    def respond_runaway(request: ChatRequest) -> list[Any]:
        turn_idx = len([m for m in request.messages if m.role == "assistant"]) + 1
        return [
            StreamTextDelta(delta=f"Step {turn_idx} findings."),
            StreamToolCallDelta(
                index=0,
                id=f"outer-{turn_idx}",
                name="read",
                argument_delta=json.dumps({"path": str(tmp_path / "z.txt")}),
            ),
            StreamEndEvent(stop_reason="toolUse"),
        ]

    stream = ForkableBudgetStream(respond_runaway)
    parent = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[read_tool],
        transcript=Transcript(tmp_path / f"sess_outer_{subagent_max}"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    if subagent_max is not None:
        parent.set_subagent_max_requests(subagent_max)

    repair_budget = ScopedRequestBudget(max_requests=2, scope="verifier-repair")
    uninstall_repair = parent.install_scoped_request_budget(repair_budget)
    try:
        job_id = parent._launch_subagent(label="repair-child", prompt="inspect target")
        for _ in range(400):
            job = parent.jobs.get(job_id)
            if job is not None and job.status in ("completed", "failed"):
                break
            await asyncio.sleep(0.01)
        job = parent.jobs.get(job_id)
        assert job is not None and job.status == "completed", job
        assert job.error_text is None
        assert repair_budget.exhausted is True
        assert len(stream.child_requests) == 2
        assert "Step 2 findings." in (job.result_text or "")
        assert "Subagent stopped at verifier-repair request budget (2/2 requests)" in (
            job.result_text or ""
        )
    finally:
        uninstall_repair()
        await parent.dispose()


def test_scoped_request_budget_verifier_unverified_refusal_message() -> None:
    """Gen 10 ``verifier-unverified`` scope returns a dedicated verification-check handoff cue."""
    budget = ScopedRequestBudget(8, scope="verifier-unverified")
    for idx in range(7):
        assert budget.tool_refusal_message() is None
        finish, _rollback = budget.admit(f"req-{idx + 1}")
        finish()

    # Reserve final handoff triggers at used == max_requests - 1 (7 of 8).
    cue = budget.tool_refusal_message()
    assert cue is not None
    assert "Verification check request budget reached (7 of 8 requests used)" in cue
    assert "stop calling tools" in cue
    assert "unverified items" in cue
    assert "Repair request budget" not in cue
    assert "Subagent request budget" not in cue

    # Final 8th request is still admitted for the summary; 9th raises with exact scope.
    finish, _rollback = budget.admit("req-8")
    finish()
    with pytest.raises(ScopedRequestBudgetExceeded) as exc_info:
        budget.admit("req-9")
    assert exc_info.value.scope == "verifier-unverified"
    assert exc_info.value.used == 8
    assert exc_info.value.limit == 8

    # Small cap (2) does not starve the 1st request; gates only once 2/2 used.
    small = ScopedRequestBudget(2, scope="verifier-unverified")
    f1, _ = small.admit("s1")
    f1()
    assert small.tool_refusal_message() is None
    f2, _ = small.admit("s2")
    f2()
    small_cue = small.tool_refusal_message()
    assert small_cue is not None
    assert "Verification check request budget reached (2 of 2 requests used)" in small_cue

    # Existing repair and subagent scope messages remain intact.
    repair = ScopedRequestBudget(3, scope="verifier-repair")
    repair.used = 2
    assert "Repair request budget reached (2 of 3 requests used)" in (
        repair.tool_refusal_message() or ""
    )
    sub = ScopedRequestBudget(3, scope="subagent")
    sub.used = 2
    assert "Subagent request budget reached (2 of 3 requests used)" in (
        sub.tool_refusal_message() or ""
    )


def test_scoped_request_budget_warm_adversarial_verify_refusal_message() -> None:
    """PR #5328 MAJOR-3 regression: ``warm-adversarial-verify`` emits a parent-turn
    summary cue (never ``Subagent request budget reached``)."""
    budget = ScopedRequestBudget(8, scope="warm-adversarial-verify")
    for idx in range(7):
        assert budget.tool_refusal_message() is None
        finish, _rollback = budget.admit(f"wv-{idx + 1}")
        finish()

    cue = budget.tool_refusal_message()
    assert cue is not None
    assert "Warm adversarial verification request budget reached (7 of 8 requests used)" in cue
    assert "stop calling tools" in cue
    assert "Subagent request budget" not in cue

    finish, _rollback = budget.admit("wv-8")
    finish()
    with pytest.raises(ScopedRequestBudgetExceeded) as exc_info:
        budget.admit("wv-9")
    assert exc_info.value.scope == "warm-adversarial-verify"
    assert exc_info.value.used == 8
    assert exc_info.value.limit == 8
    assert budget.exhausted is True


@pytest.mark.parametrize(
    ("scope", "limit", "expected_prefix"),
    [
        (
            "artifact-integrity-gate",
            12,
            "Artifact integrity repair request budget reached (11 of 12 requests used)",
        ),
        (
            "visual-inspection-gate",
            6,
            "Visual inspection request budget reached (5 of 6 requests used)",
        ),
        (
            "skipped-verification-gate",
            8,
            "Skipped-verification check request budget reached (7 of 8 requests used)",
        ),
    ],
)
def test_scoped_request_budget_parent_gate_refusal_messages(
    scope: str, limit: int, expected_prefix: str
) -> None:
    """Gen 16.1: Step 2.25, Step 2.30, and Step 2.45 scopes emit explicit parent-turn
    refusal messages (never the default ``Subagent request budget reached`` cue)."""
    budget = ScopedRequestBudget(limit, scope=scope)
    for idx in range(limit - 1):
        assert budget.tool_refusal_message() is None
        finish, _rollback = budget.admit(f"{scope}-{idx + 1}")
        finish()

    cue = budget.tool_refusal_message()
    assert cue is not None
    assert expected_prefix in cue
    assert "stop calling tools and present your concise final summary now." in cue
    assert "Subagent request budget" not in cue
    assert budget.tool_calls_refused == 1

    finish, _rollback = budget.admit(f"{scope}-{limit}")
    finish()
    with pytest.raises(ScopedRequestBudgetExceeded) as exc_info:
        budget.admit(f"{scope}-{limit + 1}")
    assert exc_info.value.scope == scope
    assert exc_info.value.used == limit
    assert exc_info.value.limit == limit
    assert budget.exhausted is True
