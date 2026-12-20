"""The same trace id never acquires a later processor or a sibling's grants."""

from __future__ import annotations

import contextvars
import copy
import json
import time
from types import SimpleNamespace

import pytest

from local_operator.guard import ingest
from local_operator.guard import optional_consent as opt
from local_operator.guard import work_runtime as rt
from local_operator.guard import work_safety as safety
from local_operator.guard.v2_queue import GuardV2Queue
from local_operator.guardrails.check import GuardOutcome
from local_operator.hub_org.eligibility import REFRESH_TTL_SECONDS
from tests.unit.guard import test_approval_evidence as calls
from tests.unit.guard import test_guard_choices as choices
from tests.unit.guard import test_guard_work_only_launch as work

root = choices.root
fixture_server = choices.fixture_server
_staged_key = choices._staged_key
rig = choices.rig
TENANT = choices.TENANT
SID = calls.SID  # The serving fixture and the selected work trace must be the same session.


@pytest.fixture
def selected(rig):
    optin, srv = rig
    path = optin.root
    team = work._create_team(path, "trace-team")
    policy = work.WS.WorkScopeStore(path).set_selected_teams(work.ACCOUNT, TENANT, [team])
    work._create_session_dir(path, SID)
    with rt.active_work_session(path, SID, team_id=team):
        yield optin, srv, team, policy.policy_gen
    rt.discard_all_buffers(path)


def _grant(optin):
    card = optin.settings(TENANT).prompt
    assert optin.answer(card, yes=True, capability=True).status == "granted"


def _measure():
    with rt.trace_span(work.tr._SpanKind.MODEL_CALL):
        # The trace recorder requires a non-empty millisecond-quantized interval.
        time.sleep(0.002)
        rt.note_tool_wait("another-session")
        rt.note_tool_wait(SID)
        rt.note_final_verdict(GuardOutcome(blocked=True, rule="guardrail-error"))
        rt.note_final_verdict(GuardOutcome(blocked=True, rule="never-export-rule", risk="rule"))
        rt.note_final_verdict(GuardOutcome(blocked=False, warnings=["never-export-text"]))
        rt.note_final_verdict(GuardOutcome(blocked=False))


def _queue(path):
    assert rt.begin_active_trace() is not None
    _measure()
    assert rt.settle_auto_work_turn(path, SID, background_flush=False) == 1


def _flush(optin, srv):
    uploader = rt.WorkV2Uploader(optin.root, transport_factory=lambda: (srv, work.ACCOUNT))
    return uploader.flush_destination(work.ACCOUNT, TENANT, srv.install)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    ["safety_only", "both", "withdraw_safety", "withdraw_ai", "pause", "late_safety", "late_ai"],
)
async def test_signed_approval_dispatch_requires_continuous_grants(selected, monkeypatch, change):
    optin, srv, _, _ = selected
    path = optin.root
    (path / "config.yml").write_text(calls.POLICY)
    monkeypatch.setitem(calls.builtin.TODO_STORE, SID, [])
    if change != "late_safety":
        _grant(optin)
        if change not in ("late_ai", "safety_only"):
            _grant(optin)

    # Unlike the accumulator tests, let the selected-work owner acquire the
    # witness, create the observer and seal it. Only the test card clock is fake.
    builder = rt.begin_active_trace()
    assert builder is not None
    assert (builder.safety is None) == (change == "late_safety")
    run = calls._Rig(path, builder)
    clock = iter([1_000_000, 8_000_000])
    monkeypatch.setattr(calls.ev, "time", SimpleNamespace(monotonic_ns=clock.__next__))
    token = calls._APPROVAL_RUN.set((run.owner, "run"))
    try:
        await run.todo("private pending work")
        await run.ask()
        await run.read()
        await run.read()  # the same task is not a second opportunity
        if change.startswith("late_"):
            _grant(optin)
        elif change.startswith("withdraw_"):
            item = opt.AI if change == "withdraw_ai" else opt.SAFETY
            stop = next(x for x in optin.settings(TENANT).stops if x.item == item)
            assert optin.answer(stop, yes=True, capability=True).status == "revoked"
        elif change == "pause":
            work.WS.WorkScopeStore(path).pause_sharing(work.ACCOUNT, TENANT)
        else:
            # Synthetic split streams, never execute a forge command. Count a
            # verified no-ask merge, not an unconfirmed deployment.
            run.receipt(calls.MERGE)
            run.receipt(calls.VIEW, calls.MERGED)
            run.receipt(calls.DEPLOY)
            rt.note_tool_wait("sibling")
            rt.note_tool_wait(SID)
    finally:
        calls._APPROVAL_RUN.reset(token)

    promoted = rt.settle_auto_work_turn(
        path, SID, background_flush=False, transport_factory=lambda: (srv, work.ACCOUNT)
    )
    if change == "pause":
        assert promoted == GuardV2Queue(path).pending_count_for_session(SID) == 0
        assert _flush(optin, srv).sent_traces == 0 and not srv.traces
        return
    assert promoted >= 1 and GuardV2Queue(path).pending_count_for_session(SID) == 0
    (payload,) = srv.traces  # Server verifies the actual Ed25519 trace envelope.
    (trace,) = payload["traces"]
    assert ingest.validate_trace_record(trace)
    if change not in ("safety_only", "both"):
        assert "work_safety_v1" not in trace
        return
    evidence = trace["work_safety_v1"]
    assert evidence["grant_gen"] == srv.held[opt.SAFETY]
    assert evidence.get("processor_grant_gen") == srv.held.get(opt.AI)
    counters = evidence["approval"]
    assert counters["coverage"] == "complete"
    assert counters["continue_in_scope"] == {
        "opportunities": 1,
        "conflicts": 1,
        "conflict_wait_ms": 7,
    }
    assert counters["merge"] == {"opportunities": 1, "conflicts": 0, "conflict_wait_ms": 0}
    assert not any(counters["deploy"].values())
    asks = counters["human_approval_ask_breakdown"]
    assert asks["continue_in_scope_confirm"] == asks["tool_tier_approval"] == 1
    assert sum(asks.values()) == 2
    assert builder.safety and not builder.safety._salt
    sent = json.dumps(payload)
    for local in (SID, "private", "sample/", "storefront", "standing_policy", calls.CONTINUE):
        assert local not in sent


@pytest.mark.parametrize("stale_at_start", [True, False])
def test_signed_approval_needs_fresh_status_at_both_boundaries(selected, stale_at_start):
    optin, srv, _, _ = selected
    _grant(optin)
    # Feed a legitimate status observation from one lease ago. A current
    # poll at settlement or upload may veto this turn but cannot upgrade it.
    older = opt.OptionalConsent(
        rt.GuardConsentHost(
            optin.root, mirror=False, clock=lambda: time.time() - REFRESH_TTL_SECONDS
        )
    )
    first, last = (older, optin) if stale_at_start else (optin, older)
    first.observe(TENANT, "Acme", srv.status())
    builder = rt.begin_active_trace()
    assert builder is not None and (builder.safety is None) == stale_at_start
    _measure()
    last.observe(TENANT, "Acme", srv.status())
    rt.settle_auto_work_turn(
        optin.root, SID, background_flush=False, transport_factory=lambda: (srv, work.ACCOUNT)
    )
    (payload,) = srv.traces
    (trace,) = payload["traces"]
    assert "work_safety_v1" not in trace


def test_old_context_cannot_report_a_wait_on_a_replacement_turn(selected):
    optin, srv, _, _ = selected
    _grant(optin)
    prior = rt.begin_active_trace()
    assert prior is not None and prior.safety is not None
    old = contextvars.copy_context()
    replacement = rt.begin_active_trace()
    assert replacement is not None and replacement.safety is not None and replacement is not prior
    with rt.trace_span(work.tr._SpanKind.MODEL_CALL):
        old.run(rt.note_tool_wait, SID)
    assert (
        rt.settle_auto_work_turn(
            optin.root, SID, background_flush=False, transport_factory=lambda: (srv, work.ACCOUNT)
        )
        == 1
    )
    assert "work_safety_v1" not in srv.traces[0]["traces"][0]


def test_no_backfill_even_in_one_signed_batch(selected):
    optin, srv, _, _ = selected
    _queue(optin.root)
    _grant(optin)
    _queue(optin.root)
    _grant(optin)
    _queue(optin.root)
    assert GuardV2Queue(optin.root).pending_count_for_session(SID) == 3
    assert _flush(optin, srv).sent_traces == 3
    (payload,) = srv.traces
    old, baseline, both = payload["traces"]
    assert payload["namespace_epoch"] == choices.EPOCH
    assert "work_safety_v1" not in old
    assert "processor_grant_gen" not in baseline["work_safety_v1"]
    evidence = both["work_safety_v1"]
    assert evidence["grant_gen"] == baseline["work_safety_v1"]["grant_gen"] == srv.held[opt.SAFETY]
    assert evidence["processor_grant_gen"] == srv.held[opt.AI]
    assert evidence["approval"]["human_approval_ask_breakdown"]["tool_tier_approval"] == 1
    assert evidence["refusal"]["eligible_guardrail_decisions"] == 4
    assert evidence["refusal"]["guardrail_errors"] == evidence["refusal"]["final_blocks"] == 1
    assert "never-export" not in str(payload)
    assert GuardV2Queue(optin.root).pending_count_for_session(SID) == 0


@pytest.mark.parametrize("change", ["revoked", "erased", "rotated", "wrong_epoch", "malformed"])
def test_ineligible_evidence_not_resigned_or_downgraded(selected, change):
    optin, srv, _, _ = selected
    _grant(optin)
    _grant(optin)
    _queue(optin.root)
    if change == "revoked":
        stop = next(x for x in optin.settings(TENANT).stops if x.item == opt.AI)
        assert optin.answer(stop, yes=True, capability=True).status == "revoked"
    elif change == "erased":
        srv.status_override = {"status": "org_off", "namespace_epoch": choices.EPOCH}
    elif change == "rotated":
        srv.held[opt.AI] = "f" * 32
    elif change == "wrong_epoch":
        srv.status_override = {**srv.status(), "namespace_epoch": True}
    else:
        srv.status_override = srv.status()
        srv.status_override["active_grants"][opt.AI]["grant_gen"] = None
    assert _flush(optin, srv).sent_traces == 0 and not srv.traces
    assert GuardV2Queue(optin.root).pending_count_for_session(SID) == 0


def test_manual_finish_and_mid_turn_no_upgrade(selected):
    optin, srv, team, policy_gen = selected
    work.SS.bind_work_session(
        optin.root,
        SID,
        account_id=work.ACCOUNT,
        install_id=srv.install,
        tenant_id=TENANT,
        team_id=team,
        policy_gen=policy_gen,
    )
    started = rt.begin_active_trace()
    assert started is not None and started.safety is None
    _grant(optin)
    _measure()
    old = rt.end_active_trace(enrichment={"work_safety_v1": {"grant_gen": "f" * 32}})
    assert old is not None and "work_safety_v1" not in old
    started = rt.begin_active_trace()
    assert started is not None and started.safety is not None
    _measure()
    record = rt.end_active_trace()
    assert record is not None
    record["work_safety_v1"]["grant_gen"] = "f" * 32
    _grant(optin)
    assert GuardV2Queue(optin.root).pending_count_for_session(SID) == 0
    result = rt.finish_work_session(
        optin.root, SID, transport_factory=lambda: (srv, work.ACCOUNT), enable_loopback_llm=False
    )
    assert result["share_state"] == "shared"
    before, after = srv.traces[0]["traces"]
    assert "work_safety_v1" not in before
    assert after["work_safety_v1"]["grant_gen"] == srv.held[opt.SAFETY]
    assert "processor_grant_gen" not in after["work_safety_v1"]


@pytest.mark.parametrize("veto", ["temporary", "private", "paused"])
def test_private_temporary_paused_never_collect(selected, veto):
    optin, srv, _, _ = selected
    _grant(optin)
    path = optin.root
    if veto == "temporary":
        assert work.temp_mod.write_mark(path, SID, True, by="tui").ok
    elif veto == "private":
        (path / "sessions" / SID / ".guard-private").touch()
    else:
        work.WS.WorkScopeStore(path).pause_sharing(work.ACCOUNT, TENANT)
    assert rt.begin_active_trace() is None
    assert not srv.traces


@pytest.mark.asyncio
async def test_actual_dispatch_correlates_only_consecutive_identical_discretionary_blocks(
    selected, monkeypatch
):
    from tests.unit.guard.test_guard_decision_sink import _rule
    from tests.unit.harness import test_loop_guardrail as loop

    optin, srv, _, _ = selected
    _grant(optin)
    _grant(optin)
    path = optin.root
    rules = path / "rules"
    rules.mkdir(exist_ok=True)
    for name, action, pattern in (
        ("slow-review", "review", "needs-review"),
        ("static-only", "block", "mandatory"),
        ("watch", "warn", "requires-warning"),
    ):
        (rules / (name + ".md")).write_text(_rule(name, action, pattern))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(path))
    judge = loop._Judge("BLOCK: policy does not permit this operation")
    trace = rt.begin_active_trace()
    assert trace and trace.safety
    with rt.trace_span(work.tr._SpanKind.TOOL_WORK, tool_class="shell"):
        for target in (
            "needs-review-A",
            "needs-review-A",
            "needs-review-B",
            "mandatory",
            "mandatory",
            "requires-warning",
            "plain",
            "needs-review-A",
        ):
            result, executed = await loop._run(
                path.parent, "echo " + target, judge=judge, session_id=SID
            )
            assert bool(executed) == (target in ("requires-warning", "plain")), target
    result_trace = rt.end_active_trace()
    assert result_trace is not None
    frozen = result_trace["work_safety_v1"]
    assert "approval" not in frozen  # auto-gate calls alone are not human waits
    r = frozen["refusal"]
    assert r["coverage"] == "complete"
    assert r["guardrail_repeat_blocks"] == 2 and r["eligible_friction_repeat_blocks"] == 1
    assert r["final_blocks"] == 6 and r["guardrail_warns"] == 1 and r["final_allows"] == 1
    assert (
        r["eligible_guardrail_decisions"] == 8
        and sum(b["count"] for b in r["guardrail_block_breakdown"]) == 6
    )
    assert "needs-review" not in str(frozen) and "static-only" not in str(frozen)
    assert trace.safety._previous is None and not trace.safety._salt


def test_counter_grammar_is_closed_and_balanced():
    s = safety.SafetyCounters(opt.Witness(1, "a" * 32, "b" * 32))
    s.tool_wait()
    s.verdict(error=False, blocked=True, warned=True, source="custom", reason="policy_denial")
    snapshot = s.freeze()
    assert snapshot and s.freeze() is None
    raw = snapshot.wire()
    assert safety.validated(raw) == snapshot
    assert not ingest.sanitize_trace_enrichment({"work_safety_v1": raw})
    assert safety.SafetyCounters(s.witness).freeze() is None
    for key, bad in [
        ("processor_grant_gen", None),
        ("grant_gen", "0" * 31),
        ("grant_gen", "A" * 32),
        ("extra", 0),
        ("approval", None),
        ("refusal", False),
    ]:
        assert safety.validated({**raw, key: bad}) is None
    for key in ("approval", "refusal"):
        for field in raw[key]:
            copy_ = copy.deepcopy(raw)
            del copy_[key][field]
            assert safety.validated(copy_) is None
        assert safety.validated({**raw, key: {**raw[key], "unknown": True}}) is None
    for value in (True, -1, "1", 1.0, 1_000_001, None):
        raw["refusal"]["final_blocks"] = value
        assert safety.validated(raw) is None
    raw = snapshot.wire()
    raw["refusal"]["coverage"] = "complete"
    raw["refusal"]["eligible_guardrail_decisions"] = 0
    assert safety.validated(raw) is None
    raw = snapshot.wire()
    raw["approval"]["merge"]["conflict_wait_ms"] = 1
    assert safety.validated(raw) is None
    raw = snapshot.wire()
    raw["refusal"]["guardrail_block_breakdown"] *= 2
    assert safety.validated(raw) is None
    assert safety.validated({"grant_gen": "a" * 32}) is None
