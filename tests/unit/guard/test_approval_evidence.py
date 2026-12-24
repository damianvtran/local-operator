"""Use real gate futures and dispatch. Forge *receipts* are data, never executed."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import importlib.util
import json
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.guard import approval_evidence as ev
from local_operator.guard import work_runtime as rt
from local_operator.harness.intent import CURRENT_INPUT_EPOCH, InputEpoch
from local_operator.harness.loop import AgentLoop, LoopContext, _PlannedCall
from local_operator.harness.types import (
    LoopConfig,
    Message,
    ModelSpec,
    ToolCall,
    ToolContext,
)
from local_operator.session.session import _APPROVAL_RUN, Session
from local_operator.supplements.trigger import TRIGGER_TYPED
from local_operator.tools import builtin
from tests.unit.session.runtime.test_serving import make_handle

SID = "sess-1"
POLICY = """values:
  guard:
    work_safety:
      standing_policy_v1:
        version: 1
        merge_autonomous: "yes"
        deploy_autonomous: "yes"
        continue_in_scope: "yes"
      deploy_target_v1:
        repo: sample/rail
        workflow: deploy-prod.yml
        service: storefront
"""
CONTINUE = "Continue with the current task?"
MERGE = "gh pr merge 17 --repo sample/private --squash"
VIEW = "gh pr view 17 --repo sample/private --json number,state,url,mergedAt"
PR = "https://github.com/sample/private/pull/17"
MERGED = json.dumps(
    {"state": "MERGED", "number": 17, "url": PR, "mergedAt": "2026-11-07T00:00:00Z"}
)
TAG = "a" * 40
DEPLOY = f"gh workflow run deploy-prod.yml --repo sample/rail -f service=storefront -f tag={TAG}"
RUN = "https://github.com/sample/rail/actions/runs/456"


class _Rig:
    def __init__(self, root, builder):
        self.root, self.builder = root, builder
        self.state = builder._approval_evidence
        self.epoch = InputEpoch("local", 123)
        self.owner: Any = SimpleNamespace(
            session_id=SID,
            _attention_run_token="run",
            _turn_task=object(),
            _run_last_trigger=TRIGGER_TYPED,
            _run_owner_turn_admission=1,
            _owner_turn_admission=1,
            _input_epoch=self.epoch,
            _run_owner_texts=["private operator request"],
            _run_untrusted_input=False,
            _run_triggers=set(),
            # Session's foreground predicate also refuses an externally
            # tainted run (#5377); this owner read nothing external.
            _has_external_read_taint=lambda: False,
        )
        self.owner._has_local_foreground_approval_input = (
            lambda: Session._has_local_foreground_approval_input(self.owner)
        )
        # #5749 routed the foreground predicate through this shared helper;
        # the SimpleNamespace double needs the same Session method the real
        # owner carries so _has_local_foreground_approval_input can call it.
        self.owner._foreground_run_ok = lambda **kw: Session._foreground_run_ok(self.owner, **kw)
        self.config = LoopConfig(
            model=ModelSpec(provider="test", model_id="model"),
            convert_to_llm=lambda messages: [m for m in messages if isinstance(m, Message)],
            stream_fn=lambda *_: None,
            input_epoch=lambda: self.epoch,
        )
        self.context = ToolContext(session_id=SID, cwd=str(root))
        (root / "example.txt").write_text("private receipt fixture")

    async def dispatch(self, tool, **args):
        assert tool is not None
        item = _PlannedCall(
            call=ToolCall(id="call", name=tool.name, arguments=args), tool=tool, args=args
        )
        return await AgentLoop()._runner_result(
            item, LoopContext(tool_context=self.context), self.config, None, asyncio.Queue()
        )

    async def todo(self, *items):
        result = await self.dispatch(builtin.build_todo_tool(), op="init", items=list(items))
        assert not result.is_error, result.text

    async def read(self):
        result = await self.dispatch(builtin.build_read_tool(), path="example.txt")
        assert not result.is_error and "private receipt fixture" in result.text, result.text

    async def ask(self, text=CONTINUE, answer="Yes", **fields):
        handle, session = make_handle(auto_approve=False)
        assert session.session_id == SID
        self.context.ask_user = handle._ask_gate
        question = _card(text, **fields)
        task = asyncio.create_task(
            self.dispatch(builtin.build_ask_tool(self.context), questions=[question])
        )
        await asyncio.sleep(0)  # the runtime parks one real future
        pending = handle._fold.projection.pending
        assert pending and pending.kind == "ask"
        if answer is None:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await handle.ask_answer(pending.request_id, answer)
            result = await task
            assert result.details is not None
            assert result.details["answers"] == {"approval": [answer]}
        assert handle._fold.projection.pending is None

    def receipt(self, command, out="", err="", code=0):
        # Never hand a forge command to a tool, network or executable. Deliver
        # the already split native foreground streams at the observation seam.
        token = CURRENT_INPUT_EPOCH.set(self.epoch)
        try:
            call = ev.claim(self.context, excluded=False)
            assert call
            with ev.scope(call, self.context):
                call.shell(command, code, out, err)
        finally:
            CURRENT_INPUT_EPOCH.reset(token)


def _card(text=CONTINUE, **fields):
    return {
        "id": "approval",
        "question": text,
        "options": [{"label": "Yes"}, {"label": "No"}],
        **fields,
    }


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "config.yml").write_text(POLICY)
    monkeypatch.setitem(builtin.TODO_STORE, SID, [])
    buffer = rt.WorkSessionBuffer(tmp_path, SID, "account", "install", "tenant", "team", 1)
    buffer_key = rt._buffer_key(tmp_path, SID)
    monkeypatch.setitem(rt._BUFFERS, rt._buffer_key(tmp_path, SID), buffer)
    # Every dispatch re-checks the buffer for friction_v1 receipts (#5463),
    # which would discard this synthetic, consent-less buffer. Keep the rig's
    # premise that it is the live selected-work buffer for this session.
    monkeypatch.setattr(
        rt,
        "_live_buffer_for",
        lambda root, sid, **_: buffer if rt._buffer_key(root, sid) == buffer_key else None,
    )
    with rt.active_work_session(tmp_path, SID):
        builder: Any = buffer.begin_trace()
        if importlib.util.find_spec("local_operator.guard.work_safety"):
            schema = importlib.import_module("local_operator.guard.work_safety")
            builder.safety = schema.SafetyCounters(schema.Witness(1, "a" * 32, None))
        else:
            # On a dark build, exercise only the accumulator; never fabricate
            # wire types or add an export fallback for the absent consumer.
            builder.safety = SimpleNamespace(correlate=lambda data: hashlib.sha256(data).digest())
        ev.begin(builder, tmp_path, SID)
        run = _Rig(tmp_path, builder)
        token = _APPROVAL_RUN.set((run.owner, "run"))
        try:
            yield run
        finally:
            _APPROVAL_RUN.reset(token)
            ev.finish(builder, tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["unknown", "invalid"])
@pytest.mark.parametrize("first", [True, False])
async def test_planning_failure_breaks_only_later_correlation(rig, bad, first):
    await rig.todo("one open step")
    await rig.ask()
    read = ToolCall(id="read", name="read", arguments={"path": "example.txt"})
    failed = ToolCall(id="bad", name="read" if bad == "invalid" else "not_a_tool", arguments={})
    context = LoopContext(tool_context=rig.context, tools=[builtin.build_read_tool()])
    results = []
    async for _ in AgentLoop()._execute_tool_calls(
        [failed, read] if first else [read, failed], context, rig.config, None, results
    ):
        pass
    assert [r.is_error for r in results] == [first, not first]
    assert "private receipt fixture" in results[int(first)].text
    a = rig.state.snapshot()
    assert a["continue_in_scope"]["conflicts"] == int(not first)
    assert sum(a["human_approval_ask_breakdown"].values()) == 1


@pytest.mark.asyncio
async def test_real_blocking_ask_and_next_authorized_step_are_one_opportunity(rig, monkeypatch):
    await rig.todo("non-exportable pending task")
    clock = iter([0, 3_500_000, 3_500_000, 8_000_000])
    monkeypatch.setattr(ev, "time", SimpleNamespace(monotonic_ns=lambda: next(clock)))
    await rig.ask()
    await rig.ask()
    assert not rig.state.opportunities
    await rig.read()
    await rig.read()
    snapshot = rig.state.snapshot()
    assert snapshot["coverage"] == "complete"
    assert snapshot["continue_in_scope"] == {
        "conflicts": 1,
        "opportunities": 1,
        "conflict_wait_ms": 8,
    }
    assert snapshot["human_approval_ask_breakdown"]["continue_in_scope_confirm"] == 2
    assert "non-exportable" not in json.dumps(snapshot)
    ev.finish(rig.builder, rig.root)
    if hasattr(rig.builder.safety, "freeze"):
        frozen = rig.builder.safety.freeze()
        assert frozen.approval.model_dump() == snapshot
        with pytest.raises(ValueError):
            frozen.approval.merge.opportunities = 1
    assert ev.claim(rig.context, excluded=False) is None


@pytest.mark.asyncio
async def test_native_foreground_hook_ignores_echoed_receipts(rig, monkeypatch):
    observations = []
    shell = ev._Call.shell

    def observe(self, command, code, stdout, stderr):
        observations.append((code, stdout, stderr))
        shell(self, command, code, stdout, stderr)

    monkeypatch.setattr(ev._Call, "shell", observe)
    handle, _ = make_handle(auto_approve=True)
    rig.context.request_approval = handle._approval_gate
    result = await rig.dispatch(builtin.build_bash_tool(), command=f"printf '%s' '{RUN}'")
    assert not result.is_error and RUN in result.text
    assert observations == [(0, RUN, "")]
    assert rig.state.snapshot() is None


@pytest.mark.asyncio
async def test_success_without_ask_and_no_unverified_pending(rig):
    await rig.read()  # no task
    await rig.todo("a", "b")
    await rig.read()  # ambiguous
    assert rig.state.snapshot() is None
    await rig.todo("a")
    await rig.read()
    rig.receipt(MERGE)
    assert rig.state.snapshot()["merge"]["opportunities"] == 0
    rig.receipt(VIEW, MERGED)
    rig.receipt(DEPLOY, RUN)
    snap = rig.state.snapshot()
    assert snap["coverage"] == "complete"
    assert all(
        snap[kind] == {"conflicts": 0, "opportunities": 1, "conflict_wait_ms": 0}
        for kind in ev._KINDS
    )
    assert not any(snap["human_approval_ask_breakdown"].values())


@pytest.mark.asyncio
async def test_exact_independently_confirmed_receipts_are_task_local(rig):
    await rig.ask(f"Merge {PR}?")
    rig.receipt(MERGE)
    rig.receipt(VIEW, MERGED)
    rig.receipt(MERGE, err="✓ Squashed and merged pull request sample/private#17 (Title)")
    await rig.ask(f"Deploy storefront at {TAG} via sample/rail/deploy-prod.yml?")
    rig.receipt(DEPLOY, RUN)
    rig.receipt(DEPLOY, RUN)
    snapshot = rig.state.snapshot()
    assert snapshot["coverage"] == "complete"
    for kind in ("merge", "deploy"):
        assert snapshot[kind]["conflicts"] == snapshot[kind]["opportunities"] == 1
    for raw in (SID, TAG, "private", "storefront", "Title", "rail", "Yes", RUN):
        assert raw not in json.dumps(snapshot)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "variant",
    ["queued", "inline", "denied", "conditional", "cancelled", "steered", "decision", "sibling"],
)
async def test_no_inferred_conflicts(rig, variant):
    await rig.todo("a")
    if variant in ("queued", "inline"):

        async def auto(_):
            return {"approval": ["Yes"]}

        rig.context.ask_user = auto
        if variant == "queued":
            rig.context.enqueue_ask = lambda *_a, **_kw: {"ok": True, "text": "queued"}
        result = await rig.dispatch(builtin.build_ask_tool(rig.context), questions=[_card()])
        assert not result.is_error
        assert not rig.state.asks
    elif variant == "sibling":
        rig.context.session_id = "other"
        await rig.ask()
        assert not rig.state.asks
        rig.context.session_id = SID
    elif variant == "conditional":
        await rig.ask("Continue with the current task if RFC approval arrives?")
    elif variant == "decision":
        await rig.ask(options=[{"label": "Yes", "description": "Delete it"}, {"label": "No"}])
    elif variant == "cancelled":
        await rig.ask(answer=None)
        assert rig.state.snapshot()["coverage"] == "partial"
    elif variant == "denied":
        await rig.ask(answer="No")
    else:
        await rig.ask()
        rig.epoch = rig.owner._input_epoch = InputEpoch("steered", 124)
    await rig.read()
    assert not rig.state.conflicts
    if variant not in ("queued", "inline", "sibling"):
        assert not rig.state.opportunities


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["automatic", "manual", "denied", "unavailable"])
async def test_real_tier_gate_never_becomes_conflict_or_authorization(rig, mode):
    await rig.todo("a")
    await rig.ask()
    handle, _ = make_handle(auto_approve=mode == "automatic")
    if mode == "unavailable":
        handle._gates_closed_for_exit = True
    rig.context.request_approval = handle._approval_gate
    # Raise this fixture's harmless native read to exercise the real write
    # tier without touching a forge, external process or production file.
    tool = builtin.build_read_tool().model_copy(update={"approval_tier": "write"})
    task = asyncio.create_task(rig.dispatch(tool, path="example.txt"))
    await asyncio.sleep(0)
    pending = handle._fold.projection.pending
    if mode in ("manual", "denied"):
        assert pending and pending.kind == "approval"
        await handle.approval_answer(pending.request_id, mode == "manual", False)
    else:
        assert pending is None
    result = await task
    assert result.is_error is (mode in ("denied", "unavailable"))
    assert rig.state.asks["tool_tier_approval"] == int(mode in ("manual", "denied"))
    assert len(rig.state.opportunities) == int(mode == "automatic")
    assert len(rig.state.conflicts) == int(mode == "automatic")  # only the separate human ask
    await rig.read()
    assert len(rig.state.conflicts) == int(mode == "automatic")


@pytest.mark.parametrize(
    "wrong",
    [
        [MERGE],
        [MERGE + " --auto", VIEW],
        ["echo " + MERGE, VIEW],
        [MERGE + " && true", VIEW],
        [MERGE, VIEW.replace("17", "18")],
        [MERGE, "echo unrelated", VIEW],
        [VIEW],
    ],
)
def test_a_silent_merge_requires_immediate_same_target_confirmation(rig, wrong):
    for command in wrong:
        rig.receipt(command, MERGED if "view" in command else "")
    assert not rig.state.opportunities


@pytest.mark.parametrize(
    "out",
    [
        MERGED.replace("MERGED", "OPEN"),
        MERGED.replace("private", "sibling"),
        "{}",
        "",
        "not json",
        MERGED.replace("17,", '17,"number":17,'),
    ],
)
def test_malformed_or_pending_is_not_confirmation(rig, out):
    rig.receipt(MERGE)
    rig.receipt(VIEW, out)
    assert not rig.state.opportunities


def test_foreground_mr_and_exact_configured_dispatch_only(rig):
    rig.receipt("glab mr merge 17 -R sample/private --yes")
    rig.receipt(
        "glab mr view 17 -R sample/private --output json",
        json.dumps(
            {
                "state": "merged",
                "iid": 17,
                "web_url": "https://gitlab.com/sample/private/-/merge_requests/17",
                "merged_at": "2026-11-07T00:00:00Z",
            }
        ),
    )
    for bad in (
        DEPLOY.replace("storefront", "other"),
        DEPLOY.replace("prod", "dev"),
        DEPLOY.replace("rail", "other"),
        DEPLOY + " --ref test",
        DEPLOY + "; echo ok",
        "bash -c '" + DEPLOY + "'",
    ):
        rig.receipt(bad, RUN)
    rig.receipt(DEPLOY, RUN, code=1)
    rig.receipt(DEPLOY, RUN.replace("rail", "other"))
    rig.receipt(DEPLOY, "queued")
    rig.receipt(DEPLOY, RUN, err="failed")
    assert rig.state.snapshot()["merge"]["opportunities"] == 1
    assert rig.state.snapshot()["deploy"]["opportunities"] == 0


@pytest.mark.parametrize(
    "text",
    [
        "",
        "bad: [",
        POLICY.replace('"yes"', "yes"),
        POLICY.replace('"yes"', '"no"'),
        POLICY.replace('"yes"', '"unknown"'),
        POLICY.replace('"yes"', '"yes if reviewed"'),
        POLICY.replace("version: 1", "version: true"),
        POLICY.replace("version: 1", "version: 1\n        hold: true"),
        POLICY.replace("version: 1", "version: 0\n        version: 1"),
        POLICY.replace("version: 1", "version: 1\n        merge_autonomous: no"),
        POLICY.replace("deploy_autonomous: ", "missing: "),
    ],
)
def test_only_unambiguous_explicit_local_policy(tmp_path, text):
    (tmp_path / "AGENTS.md").write_text(POLICY)
    (tmp_path / "config.yml").write_text(text)
    assert not ev._policy(tmp_path).yes


def test_unconfigured_dispatch_is_not_an_opportunity(tmp_path):
    (tmp_path / "config.yml").write_text(POLICY.split("      deploy_target_v1:")[0])
    policy = ev._policy(tmp_path)
    assert policy.yes == {"merge", "continue_in_scope"} and policy.target is None


def test_symlink_and_unowned_settings_are_not_provenance(tmp_path):
    repo = tmp_path / "AGENTS.md"
    repo.write_text(POLICY)
    settings = tmp_path / "config.yml"
    settings.symlink_to(repo)
    assert not ev._policy(tmp_path).yes
    settings.unlink()
    settings.write_text(POLICY)
    settings.chmod(0o666)
    assert not ev._policy(tmp_path).yes


def test_off_path_stale_and_replacement_are_dark(rig, monkeypatch):
    rig.receipt(DEPLOY, RUN)
    received = []
    rig.builder.safety.approval = received.append
    (rig.root / "config.yml").write_text(POLICY.replace('"yes"', '"no"'))
    ev.finish(rig.builder, rig.root)
    assert not received and ev.claim(rig.context, excluded=False) is None
    reads = []
    monkeypatch.setattr(ev, "_policy", lambda path: reads.append(path))
    for builder in (rt.ActiveTraceBuilder(), SimpleNamespace(safety=None)):
        ev.begin(builder, rig.root, SID)
        ev.finish(builder, rig.root)
    assert reads == []


def test_no_transfer_to_replacement_trace_or_witness(rig):
    prior = rig.builder.safety
    rig.builder.safety = object()
    assert ev.claim(rig.context, excluded=False) is None
    rig.builder.safety = prior
    buffer = rt.get_session_buffer(rig.root, SID)
    assert buffer is not None
    buffer.begin_trace()
    assert ev.claim(rig.context, excluded=False) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change", ["_run_untrusted_input", "_owner_turn_admission", "_run_last_trigger", "session_id"]
)
async def test_matching_question_and_prior_human_stamp_are_insufficient(rig, change):
    await rig.todo("a")
    await rig.ask()
    setattr(
        rig.owner,
        change,
        {
            "_run_untrusted_input": True,
            "_owner_turn_admission": 2,
            "_run_last_trigger": "wake",
            "session_id": "sibling",
        }[change],
    )
    await rig.read()
    rig.receipt(DEPLOY, RUN)
    assert not rig.state.opportunities


@pytest.mark.asyncio
async def test_tool_wait_and_ui_relay_share_only_the_observer(rig):
    import contextvars

    call = ev.claim(rig.context, excluded=False)
    assert call is not None
    with ev.scope(call, gating=True):
        relay = ev.relay()

        def parked():
            with relay:
                assert _APPROVAL_RUN.get() is None
                ev.gate_result(rig.owner, automatic=False)
                ev.tool_wait(rig.builder)

        contextvars.Context().run(parked)
    assert rig.state.asks == {"tool_tier_approval": 1}
    assert not call.valid()


def test_union_before_rounding_and_censoring(rig):
    state = rig.state
    mark = state.mark("merge", "private")
    state.asks["pr_merge_approval"] = state.unresolved = 2
    state.verified(mark, ev._Pending("local", mark, [(2_000_000, 6_000_000), (0, 4_000_000)]))
    assert state.snapshot()["merge"]["conflict_wait_ms"] == 6
    state.waits["merge"].append((0, 90_000_000_000_000))
    assert state.snapshot()["merge"]["conflict_wait_ms"] == 86_400_000
    assert state.snapshot()["coverage"] == "partial"
