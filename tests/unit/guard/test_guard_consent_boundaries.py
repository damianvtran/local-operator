"""Real dispatch and signed settlement with disposable, per-test member state."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from local_operator.guard import consent_op
from local_operator.guard import optional_consent as opt
from local_operator.guard import work_runtime as rt
from local_operator.hub_org.eligibility import REFRESH_TTL_SECONDS
from tests.unit.guard import test_approval_evidence as calls
from tests.unit.guard import test_guard_consent_desktop as desktop
from tests.unit.guard import test_guard_desktop_routes as routes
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

    calls = []

    async def judge(*_):
        calls.append(1)
        if outage:
            raise ConnectionError("private fixture error")
        return "BLOCK"

    builder = rt.begin_active_trace()
    assert builder and builder.safety
    with rt.trace_span(signed.work.tr._SpanKind.TOOL_WORK, tool_class="shell"):
        for _ in range(4):
            result, ran = await runner._run(cwd, "echo review-sample", judge=judge, session_id=SID)
            assert not ran and "private fixture error" not in str(result)
    # #5077: a failed review call is asked exactly once (never re-asked).
    assert len(calls) == 4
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


def _next_turn(optin, server, expected):
    rt.discard_all_buffers(optin.root)
    reopened = opt.OptionalConsent(rt.GuardConsentHost(optin.root, mirror=False))
    assert reopened.collection_witness(signed.work.ACCOUNT, TENANT, server.install) == expected
    builder = rt.begin_active_trace()
    assert builder and bool(builder.safety) == bool(expected)
    signed._measure()
    assert (
        rt.settle_auto_work_turn(
            optin.root,
            SID,
            background_flush=False,
            transport_factory=lambda: (server, signed.work.ACCOUNT),
        )
        == 1
    )
    (batch,) = server.traces
    (trace,) = batch["traces"]
    if expected is None:
        assert "work_safety_v1" not in trace
    else:
        evidence = trace["work_safety_v1"]
        assert evidence["grant_gen"] == expected.safety
        assert evidence.get("processor_grant_gen") == expected.processor


@pytest.mark.parametrize("first", [opt.AI, opt.SAFETY])
def test_overlapping_stops_intersect_the_same_decision(selected, monkeypatch, first):
    optin, server, _, _ = selected
    signed._grant(optin)
    signed._grant(optin)
    original = optin._read(TENANT)
    stamp = optin.lease_stamp(signed.work.ACCOUNT, TENANT, server.install)
    peer = opt.OptionalConsent(rt.GuardConsentHost(optin.root, mirror=False))
    del server.held[opt.AI]
    ai_stopped = server.status()
    del server.held[opt.SAFETY]
    safety_stopped = server.status()
    early, late = (ai_stopped, safety_stopped) if first == opt.AI else (safety_stopped, ai_stopped)
    witness = opt.witness
    completed = []

    def overlap(status, epoch):
        # Deliver the other flush after this one read the original lease but
        # before it can apply the remote witness. No timing or thread sleeps.
        if status is late and not completed:
            peer.narrow_collection(TENANT, stamp, early)
            completed.append(peer.settings(TENANT).authority)
        return witness(status, epoch)

    monkeypatch.setattr(opt, "witness", overlap)
    optin.narrow_collection(TENANT, stamp, late)
    assert len(completed) == 1 and bool(completed[0]) == (first == opt.AI)
    current = peer._read(TENANT)
    assert current is not None and original is not None
    assert current["changed"] == original["changed"] and current["stamp"] == stamp
    assert not peer.settings(TENANT).stops
    _next_turn(optin, server, None)


def _read_status(optin, server, source):
    if source == "checkpoint":
        signed.choices.c.check_point(
            optin.root, boundary="tick", typed_choices=True, transport_factory=lambda: server
        )
    else:
        optin.refresh(TENANT, "Acme", review=True)


@pytest.mark.parametrize("source", ["checkpoint", "refresh"])
@pytest.mark.parametrize("during", ["narrow", "stop", "renew"])
def test_delayed_status_preserves_newer_lease(selected, monkeypatch, source, during):
    optin, server, _, _ = selected
    signed._grant(optin)
    signed._grant(optin)
    optin.observe(TENANT, "Acme", server.status())
    original = optin._read(TENANT)
    read = server.guard_status
    newer = []

    def delayed(*args, **kwargs):
        reply = read(*args, **kwargs)
        monkeypatch.setattr(server, "guard_status", read)
        if during == "narrow":
            del server.held[opt.AI]
            optin.narrow_collection(TENANT, original["stamp"], server.status())
        elif during == "stop":
            stop = next(x for x in optin.settings(TENANT).stops if x.item == opt.SAFETY)
            assert optin.answer(stop, yes=True, capability=True).status == "revoked"
        else:
            # Identical snapshot and decision, but a different lease lifetime.
            optin.refresh(TENANT, "Acme")
        newer.append(optin._read(TENANT))
        return reply

    monkeypatch.setattr(server, "guard_status", delayed)
    _read_status(optin, server, source)
    (winner,) = newer
    if during == "renew":
        assert winner["stamp"] == original["stamp"] and winner["changed"] > original["changed"]
    elif during == "narrow":
        assert winner["changed"] == original["changed"] and winner["stamp"] == original["stamp"]
    assert optin._read(TENANT) == winner
    expected = opt.witness(server.status(), signed.choices.EPOCH)
    _next_turn(optin, server, expected)


def test_stale_completion_cannot_renew_an_identical_snapshot(selected):
    optin, server, _, _ = selected
    signed._grant(optin)
    stale = optin._read(TENANT)["stamp"]
    signed._grant(optin)
    winner = optin._read(TENANT)
    optin.refresh(TENANT, "Acme Team", stamp=stale)
    assert optin._read(TENANT) == winner
    _next_turn(optin, server, opt.witness(server.status(), signed.choices.EPOCH))


@pytest.mark.parametrize("during", ["narrow", "renew"])
def test_stale_member_claim_cannot_replace_a_newer_lease(selected, monkeypatch, during):
    optin, server, _, _ = selected
    signed._grant(optin)
    signed._grant(optin)
    stop = next(x for x in optin.settings(TENANT).stops if x.item == opt.AI)
    peer = opt.OptionalConsent(rt.GuardConsentHost(optin.root, mirror=False))
    read = optin._read
    winner = []

    def race(tenant):
        old = read(tenant)
        monkeypatch.setattr(optin, "_read", read)
        if during == "renew":
            peer.observe(tenant, stop.org_display_name, server.status())
            renewed = peer._read(tenant)
            assert renewed and renewed["stamp"] == old["stamp"]
            assert renewed["snapshot"] == old["snapshot"] and renewed["changed"] > old["changed"]
        else:
            del server.held[opt.AI]
            peer.narrow_collection(tenant, old["stamp"], server.status())
        winner.append(peer._read(tenant))
        return old

    monkeypatch.setattr(optin, "_read", race)
    assert optin.answer(stop, yes=True, capability=True).status == "refused"
    assert [read(TENANT)] == winner
    _next_turn(optin, server, opt.witness(server.status(), signed.choices.EPOCH))


@pytest.mark.parametrize("source", ["checkpoint", "refresh"])
def test_absent_before_read_does_not_mean_any_version(root, fixture_server, monkeypatch, source):
    optin, server = signed.choices._enroll(root, fixture_server, monkeypatch, offers=False)
    assert not optin.managed(TENANT)
    read = server.guard_status

    def delayed(*args, **kwargs):
        reply = read(*args, **kwargs)
        monkeypatch.setattr(server, "guard_status", read)
        optin.refresh(TENANT, "Acme")
        signed._grant(optin)
        return reply

    monkeypatch.setattr(server, "guard_status", delayed)
    _read_status(optin, server, source)
    assert opt.SAFETY in server.held
    reopened = opt.OptionalConsent(rt.GuardConsentHost(root, mirror=False))
    assert reopened.settings(TENANT).authority == opt.witness(server.status(), signed.choices.EPOCH)


def test_stale_wider_reply_cannot_change_the_remaining_stop(selected):
    optin, server, _, _ = selected
    signed._grant(optin)
    signed._grant(optin)
    stamp = optin.lease_stamp(signed.work.ACCOUNT, TENANT, server.install)
    dual = server.status()
    del server.held[opt.SAFETY]
    optin.narrow_collection(TENANT, stamp, server.status())
    (processor,) = optin.settings(TENANT).stops
    assert processor.item == opt.AI and opt.SAFETY not in processor.scopes
    optin.narrow_collection(TENANT, stamp, dual)
    assert optin.settings(TENANT).stops == (processor,)


def test_desktop_standalone_stop_cannot_grant_or_stop_the_processor(selected):
    optin, server, _, _ = selected
    for _ in range(2):
        grant = optin.settings(TENANT).prompt
        result = optin.answer(grant, yes=True, capability=False, source="desktop")
        assert result.status == "refused"
        signed._grant(optin)
    processor = next(x for x in optin.settings(TENANT).stops if x.item == opt.AI)
    result = optin.answer(processor, yes=True, capability=False, source="desktop")
    assert result.status == "refused" and len(server.grants) == 3


@pytest.fixture
def legacy_safety(root, fixture_server, monkeypatch):  # noqa: F811
    optin, server = signed.choices._enroll(root, fixture_server, monkeypatch, offers=False)
    server.held[opt.SAFETY] = "d" * 32
    optin.host.sync_optional_status(TENANT, server.status(), namespace_epoch=signed.choices.EPOCH)
    assert optin.host.active_optional_grant(TENANT) == server.held[opt.SAFETY]
    return optin, server


def test_delayed_adoption_cannot_undo_a_completed_legacy_stop(legacy_safety, monkeypatch):
    optin, server = legacy_safety
    read = server.guard_status

    def delayed(*args, **kwargs):
        reply = read(*args, **kwargs)
        monkeypatch.setattr(server, "guard_status", read)
        assert optin.host.withdraw_optional(TENANT, opt.SAFETY).status == "revoked"
        return reply

    monkeypatch.setattr(server, "guard_status", delayed)
    _read_status(optin, server, "checkpoint")
    assert not server.held and not optin.host.optional_withdraw_pending(TENANT)
    assert optin.settings(TENANT).authority is None


@pytest.mark.asyncio
async def test_desktop_adopts_existing_safety_without_a_parallel_retry(legacy_safety, monkeypatch):
    optin, server = legacy_safety
    root, host = optin.root, optin.host
    optin.refresh(TENANT, "Acme")
    assert host.active_optional_grant(TENANT) is None
    # A legacy control displayed before adoption may finish after the handoff.
    assert host.withdraw_optional(TENANT, opt.SAFETY).status == "refused"
    assert not host.optional_withdraw_pending(TENANT)
    async with routes._http(root, monkeypatch) as client:
        (org,) = routes._body(await client.get(routes.BASE))["orgs"]
        assert org["work_safety_active"] and org["can_withdraw_work_safety"]
        response = await client.post(f"{routes.BASE}/orgs/{TENANT}/withdraw-safety")
        assert response.status_code == 200 and routes._body(response)["status"] == "revoked"
        (after,) = routes._body(await client.get(routes.BASE))["orgs"]
        assert after["state"] == "sharing" and not after["work_safety_active"]
        assert not server.held and not host.optional_withdraw_pending(TENANT)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["safety", "dual", "ai_stopped", "failed", "offline"])
async def test_desktop_stops_only_the_typed_safety_choice(selected, monkeypatch, mode):
    optin, server, _, _ = selected
    base = optin.host.consent(TENANT)
    signed._grant(optin)
    if mode != "safety":
        signed._grant(optin)
    if mode == "ai_stopped":
        stamp = optin.lease_stamp(signed.work.ACCOUNT, TENANT, server.install)
        del server.held[opt.AI]
        optin.narrow_collection(TENANT, stamp, server.status())
    before = dict(server.held)
    path = f"{routes.BASE}/orgs/{TENANT}/withdraw-safety"
    async with routes._http(optin.root, monkeypatch, can_answer=mode != "dual") as client:
        (org,) = routes._body(await client.get(routes.BASE))["orgs"]

        def unavailable(*args, **kwargs):
            raise ConnectionError("private fixture details")

        grants = len(server.grants)
        # Keep the failure in force through the status read, then go back
        # online for the retry without restoring a conditionally bound method.
        with monkeypatch.context() as outage:
            if mode in ("failed", "offline"):
                method = "guard_grant" if mode == "failed" else "guard_status"
                outage.setattr(server, method, unavailable)
            response = await client.post(path)
            assert org["work_safety_active"] and org["can_withdraw_work_safety"], (
                response.status_code,
                response.text,
            )
            (after,) = routes._body(await client.get(routes.BASE))["orgs"]
        assert optin.host.consent(TENANT) == base and after["state"] == "sharing"
        assert not optin.host.optional_withdraw_pending(TENANT)
        if mode in ("failed", "offline"):
            assert response.status_code == 409 and routes._code(response) == "guard_withdraw_failed"
            assert "withdraw_pending" not in response.text
            assert "private fixture details" not in response.text and server.held == before
            # R6/M1: an unconfirmed stop, even offline, still reads as active
            # with its Stop offered; nothing resumes behind a false "off".
            assert after["work_safety_active"] and after["can_withdraw_work_safety"]
            retry = await client.post(path)
            assert retry.status_code == 200 and routes._body(retry)["status"] == "revoked"
            assert opt.SAFETY not in server.held and len(server.grants) == grants + 1
            (done,) = routes._body(await client.get(routes.BASE))["orgs"]
            assert not done["work_safety_active"] and not done["can_withdraw_work_safety"]
            return
        assert response.status_code == 200 and routes._body(response)["status"] == "revoked"
        assert routes._body(response)["org"] == after
        assert not after["work_safety_active"] and not after["can_withdraw_work_safety"]
        del before[opt.SAFETY]
        assert server.held == before
        assert {x.item for x in optin.settings(TENANT).stops} == set(before)
        assert (await client.post(path)).status_code == 409
    _next_turn(optin, server, None)


@pytest.mark.asyncio
async def test_offline_stop_does_not_renew_expired_collection(selected, monkeypatch):
    optin, server, _, _ = selected
    signed._grant(optin)
    signed._grant(optin)
    observed = time.time() - REFRESH_TTL_SECONDS - 15
    older = opt.OptionalConsent(
        rt.GuardConsentHost(optin.root, mirror=False, clock=lambda: observed)
    )
    older.observe(TENANT, "Acme", server.status())
    prior = optin._read(TENANT)
    account = signed.work.ACCOUNT
    assert optin.collection_witness(account, TENANT, server.install) is None
    grants = len(server.grants)
    path = f"{routes.BASE}/orgs/{TENANT}/withdraw-safety"

    def offline(*args, **kwargs):
        raise ConnectionError("offline")

    async with routes._http(optin.root, monkeypatch) as client:
        with monkeypatch.context() as outage:
            outage.setattr(server, "guard_status", offline)
            failed = await client.post(path)
            assert failed.status_code == 409 and routes._code(failed) == "guard_withdraw_failed"
            (org,) = routes._body(await client.get(routes.BASE))["orgs"]
            assert org["work_safety_active"] and org["can_withdraw_work_safety"]
            assert len(server.grants) == grants
            reopened = opt.OptionalConsent(rt.GuardConsentHost(optin.root, mirror=False))
            pending = reopened._read(TENANT)
            assert pending and pending["stamp"] != prior["stamp"]
            assert pending["snapshot"] == prior["snapshot"]
            assert pending["changed"] == prior["changed"] == observed
            assert reopened.collection_witness(account, TENANT, server.install) is None
            builder = rt.begin_active_trace()
            assert builder and builder.safety is None
            signed._measure()

        # Reconnection at settlement must not add the optional partition retroactively.
        assert rt.settle_auto_work_turn(
            optin.root, SID, background_flush=False, transport_factory=lambda: (server, account)
        )
        (batch,) = server.traces
        (trace,) = batch["traces"]
        assert "work_safety_v1" not in trace
        retry = await client.post(path)
        assert retry.status_code == 200 and routes._body(retry)["status"] == "revoked"
        assert len(server.grants) == grants + 1 and set(server.held) == {opt.AI}


@pytest.mark.asyncio
async def test_concurrent_desktop_safety_stops_report_one_revoke(selected, monkeypatch):
    """m1: a double click stops once; the twin says "not active", not a failure."""
    optin, server, _, _ = selected
    signed._grant(optin)
    path = f"{routes.BASE}/orgs/{TENANT}/withdraw-safety"
    grants = len(server.grants)
    async with routes._http(optin.root, monkeypatch, can_answer=True) as client:
        first, second = await asyncio.gather(client.post(path), client.post(path))
    codes = sorted(
        (r.status_code, routes._body(r)["status"] if r.status_code == 200 else routes._code(r))
        for r in (first, second)
    )
    assert codes == [(200, "revoked"), (409, "guard_work_safety_not_active")]
    assert opt.SAFETY not in server.held and len(server.grants) == grants + 1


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
