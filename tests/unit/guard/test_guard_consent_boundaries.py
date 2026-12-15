"""Real dispatch and signed settlement with disposable, per-test member state."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from local_operator.guard import consent_op
from local_operator.guard import optional_consent as opt
from local_operator.guard import work_runtime as rt
from tests.unit.guard import test_approval_evidence as calls
from tests.unit.guard import test_guard_consent_desktop as desktop
from tests.unit.guard import test_guard_safety as signed
from tests.unit.guard.test_guard_decision_sink import _rule
from tests.unit.harness import test_loop_guardrail as runner

root = signed.root
fixture_server = signed.fixture_server
_staged_key = signed._staged_key
rig = signed.rig
selected = signed.selected
TENANT, SID = signed.TENANT, signed.SID


def _review_fixture(optin, monkeypatch):
    path = optin.root
    (path / "rules").mkdir(exist_ok=True)
    (path / "rules" / "choice.md").write_text(_rule("choice", "review", "review-sample"))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(path))
    return path.parent


@pytest.mark.asyncio
@pytest.mark.parametrize("initial", [False, True])
async def test_replaced_review_does_not_migrate(selected, monkeypatch, initial):
    optin, server, _, _ = selected
    cwd = _review_fixture(optin, monkeypatch)
    entered, resume = asyncio.Event(), asyncio.Event()

    async def judge(*_):
        entered.set()
        await resume.wait()
        return "BLOCK"

    if initial:
        signed._grant(optin)
        signed._grant(optin)
    first = rt.begin_active_trace()
    assert first and bool(first.safety) == initial
    pending = asyncio.create_task(
        runner._run(cwd, "echo review-sample", judge=judge, session_id=SID)
    )
    try:
        await entered.wait()
        assert rt.end_active_trace() is not None
        if not initial:
            signed._grant(optin)
            signed._grant(optin)
        replacement = rt.begin_active_trace()
        assert replacement and replacement.safety and replacement is not first
    finally:
        resume.set()
        _, ran = await pending
    assert not ran
    with rt.trace_span(signed.work.tr._SpanKind.TOOL_WORK, tool_class="shell"):
        _, ran = await runner._run(cwd, "echo normal", judge=judge, session_id=SID)
        assert ran
    assert rt.settle_auto_work_turn(
        optin.root,
        SID,
        background_flush=False,
        transport_factory=lambda: (server, signed.work.ACCOUNT),
    )
    (batch,) = server.traces
    old, new = batch["traces"]
    # Neither turn completed a measurement on the old builder.
    assert "work_safety_v1" not in old
    r = new["work_safety_v1"]["refusal"]
    assert (r["final_blocks"], r["final_allows"]) == (0, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("outage", [True, False])
async def test_review_outage_is_not_friction(selected, monkeypatch, outage):
    optin, server, _, _ = selected
    cwd = _review_fixture(optin, monkeypatch)
    signed._grant(optin)
    signed._grant(optin)

    async def judge(*_):
        if outage:
            raise ConnectionError("private fixture error")
        return "BLOCK"

    builder = rt.begin_active_trace()
    assert builder and builder.safety
    with rt.trace_span(signed.work.tr._SpanKind.TOOL_WORK, tool_class="shell"):
        for _ in range(4):
            result, ran = await runner._run(cwd, "echo review-sample", judge=judge, session_id=SID)
            assert not ran and "private fixture error" not in str(result)
    assert rt.settle_auto_work_turn(
        optin.root,
        SID,
        background_flush=False,
        transport_factory=lambda: (server, signed.work.ACCOUNT),
    )
    (batch,) = server.traces
    (trace,) = batch["traces"]
    assert "private fixture error" not in str(trace)
    r = trace["work_safety_v1"]["refusal"]
    assert r["eligible_friction_repeat_blocks"] == (0 if outage else 3)


@pytest.mark.asyncio
async def test_applied_card_cannot_be_skipped_after_refresh(selected, monkeypatch):
    optin, server, _, _ = selected
    async with desktop._http(optin.root, monkeypatch) as client:
        for purpose in (opt.SAFETY, opt.AI):
            row = optin.settings(TENANT).prompt
            assert row.item == purpose
            typed = (await desktop._row(client, row.approval_id))["typed_approval"]
            path = f"/v1/desktop/approvals/{row.approval_id}"
            ack = {k: typed[k] for k in ("request_digest", "disclosure_digest")}
            ack["operation"] = "guard_consent"
            res = await client.post(path + "/approve-operation", json=ack)
            assert res.status_code == 200 and res.json()["result"]["applied"]["ok"]
            assert consent_op.mirror_state(optin.root, row.approval_id) == "approved"
            late = await client.post(path + "/deny")
            assert late.status_code == 409
            assert consent_op.mirror_state(optin.root, row.approval_id) == "approved"
            assert purpose in server.held
            assert purpose in [x.item for x in optin.settings(TENANT).stops]


@pytest.mark.parametrize("active", [False, True])
def test_typed_stop_rejects_base_terms_even_when_retired(selected, active):
    optin, server, _, _ = selected
    signed._grant(optin)
    status = server.status()
    card = status["withdrawals"][opt.KEYS[opt.SAFETY]]
    card["rendered_terms_digest"] = signed.choices.c.base_terms_digest_v1(
        TENANT, card["collection_rev"], card["scopes"]
    )
    if not active:
        status["active_grants"] = {}
    optin.observe(TENANT, "Acme", status)
    assert not optin.settings(TENANT).stops
    assert optin.settings(TENANT).authority is None


def test_old_processor_entry_cannot_upgrade_a_safety_only_turn(selected):
    optin, server, _, _ = selected
    signed._grant(optin)
    status = server.status()
    status["offers"].clear()
    status["active_grants"][opt.AI] = {"grant_gen": "f" * 32}
    optin.observe(TENANT, "Acme", status)
    assert optin.settings(TENANT).authority == opt.Witness(
        signed.choices.EPOCH, server.held[opt.SAFETY], None
    )
    signed._queue(optin.root)
    assert signed._flush(optin, server).sent_traces == 1
    evidence = server.traces[0]["traces"][0]["work_safety_v1"]
    assert "processor_grant_gen" not in evidence


@pytest.mark.parametrize("purpose", [opt.SAFETY, opt.AI])
def test_remote_stop_narrows_next_turn(selected, purpose):
    optin, server, _, _ = selected
    signed._grant(optin)
    signed._grant(optin)
    signed._queue(optin.root)
    original = optin._read(TENANT)
    del server.held[purpose]
    assert signed._flush(optin, server).sent_traces == 0
    assert not server.traces
    # Reopen the store, without a checkpoint: nothing can restore the lost
    # generation, add a new one or turn the flush into six more hours.
    reopened = opt.OptionalConsent(rt.GuardConsentHost(optin.root, mirror=False))
    current = reopened._read(TENANT)
    assert current and original and current["changed"] == original["changed"]
    expected = (
        opt.Witness(signed.choices.EPOCH, server.held[opt.SAFETY], None)
        if purpose == opt.AI
        else None
    )
    assert reopened.collection_witness(signed.work.ACCOUNT, TENANT, server.install) == expected
    rt.discard_all_buffers(optin.root)
    signed._queue(optin.root)
    assert signed._flush(optin, server).sent_traces == 1
    (batch,) = server.traces
    (trace,) = batch["traces"]
    if purpose == opt.AI:
        evidence = trace["work_safety_v1"]
        assert evidence["grant_gen"] == server.held[opt.SAFETY]
        assert "processor_grant_gen" not in evidence
    else:
        assert "work_safety_v1" not in trace


def test_old_status_cannot_overwrite_reopt_or_add_authority(selected):
    optin, server, _, _ = selected
    signed._grant(optin)
    stamp = optin.lease_stamp(signed.work.ACCOUNT, TENANT, server.install)
    safety_only = server.status()
    signed._grant(optin)
    both = optin.settings(TENANT).authority
    assert both.processor
    optin.narrow_collection(TENANT, stamp, safety_only)
    assert optin.settings(TENANT).authority == both
    stamp = optin.lease_stamp(signed.work.ACCOUNT, TENANT, server.install)
    optin.narrow_collection(TENANT, stamp, {**safety_only, "namespace_epoch": True})
    assert optin.settings(TENANT).authority == both
    optin.narrow_collection(TENANT, stamp, safety_only)
    optin.narrow_collection(TENANT, stamp, server.status())
    assert optin.settings(TENANT).authority == opt.Witness(both.epoch, both.safety, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("read_first", [True, False])
async def test_pause_union_is_independent_of_step_order(selected, monkeypatch, read_first):
    optin, server, _, _ = selected
    signed._grant(optin)
    signed._grant(optin)
    (optin.root / "config.yml").write_text(calls.POLICY)
    monkeypatch.setitem(calls.builtin.TODO_STORE, SID, [])
    run = calls._Rig(optin.root, rt.begin_active_trace())
    clock = iter([0, 3_500_000, 5_000_000, 9_500_000])
    monkeypatch.setattr(calls.ev, "time", SimpleNamespace(monotonic_ns=clock.__next__))
    token = calls._APPROVAL_RUN.set((run.owner, "run"))
    try:
        await run.todo("sample")
        if read_first:
            await run.read()
        for _ in range(2):
            await run.ask()
            await run.read()
            await run.read()
    finally:
        calls._APPROVAL_RUN.reset(token)
    # A typed choice owns both purposes; the compatibility tracker must
    # not also record either real ask or emit a second approval partition.
    buf = rt.get_session_buffer(optin.root, SID)
    assert buf and not buf.approval_tracker.has_observation
    assert rt.settle_auto_work_turn(
        optin.root,
        SID,
        background_flush=False,
        transport_factory=lambda: (server, signed.work.ACCOUNT),
    )
    (batch,) = server.traces
    (trace,) = batch["traces"]
    a = trace["work_safety_v1"]["approval"]
    assert a["continue_in_scope"] == {"opportunities": 1, "conflicts": 1, "conflict_wait_ms": 8}
    assert a["human_approval_ask_breakdown"]["continue_in_scope_confirm"] == 2
