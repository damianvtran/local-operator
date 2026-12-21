"""The automatic producer owns a turn until SQLite has acknowledged its IDs."""

from __future__ import annotations

import datetime as dt
from contextlib import closing
from dataclasses import replace

import pytest

from local_operator.guard import activity as act
from local_operator.guard import decisions as gd
from local_operator.guard import v2_queue as queue
from local_operator.guard import work_runtime as rt
from tests.unit.guard import test_guard_safety as signed
from tests.unit.guard.test_guard_q1q4_insights import _sample_trace

root = signed.root
fixture_server = signed.fixture_server
_staged_key = signed._staged_key
rig = signed.rig
selected = signed.selected
SID = signed.SID


def _decision():
    return gd.GuardDecisionRecord(gd.OUTCOME_BLOCK, gd.RULE_CLASS_DANGEROUS_DELETE, "shell")


def test_rollback_retries_original_turn_without_borrowing_later_metadata(selected, monkeypatch):
    optin, server, _, _ = selected
    path = optin.root
    db = queue.GuardV2Queue(path)
    flushed = []
    monkeypatch.setattr(rt, "trigger_background_v2_flush", lambda *_a, **_kw: flushed.append(1))
    first = rt.begin_active_trace()
    assert first is not None
    signed._measure()
    buf = rt.get_session_buffer(path, SID)
    assert buf is not None
    decision = _decision()
    assert buf.add_decision(decision, context={"model_id": "gemini-4-neon"})
    # The first INSERT succeeds, then the second aborts the entire transaction.
    with closing(db._connect()) as conn:
        conn.execute(
            "CREATE TRIGGER fail_trace BEFORE INSERT ON queued_records WHEN NEW.family = 'traces' "
            "BEGIN SELECT RAISE(ABORT, 'private fixture error'); END"
        )
    assert (
        rt.settle_auto_work_turn(
            path, SID, enrichment={"model_id": "claude-opus-4-6", "input_tokens": 13}
        )
        == 0
    )
    assert db.pending_count() == 0 and not flushed
    with closing(db._connect()) as conn:
        conn.execute("DROP TRIGGER fail_trace")
    second = rt.begin_active_trace()
    assert second is not None
    signed._measure()
    assert (
        rt.settle_auto_work_turn(
            path, SID, enrichment={"model_id": "gemini-2.5-pro", "effort": "high"}
        )
        == 3
    )
    assert flushed == [1]
    dest = signed.work.ACCOUNT, signed.TENANT, server.install
    (row,) = db.pending_for_destination(*dest, queue.FAMILY_DECISIONS)
    assert row.record_id == decision.record_id and row.body["model_id"] == "gemini-4-neon"
    old, new = db.pending_for_destination(*dest, queue.FAMILY_TRACES)
    assert old.record_id == first.trace_id and old.body["model_id"] == "claude-opus-4-6"
    assert old.body["input_tokens"] == 13 and "effort" not in old.body
    assert new.record_id == second.trace_id and new.body["model_id"] == "gemini-2.5-pro"
    assert new.body["effort"] == "high" and "guardrail_blocks" not in new.body
    assert rt.settle_auto_work_turn(path, SID) == 0
    assert buf.promotion_failures == 1


@pytest.fixture
def auto(tmp_path, monkeypatch):
    # A synthetic selection avoids network or credential work for the failure matrix.
    (tmp_path / "sessions" / SID).mkdir(parents=True)
    dest = rt.AutoWorkDestination(
        "account",
        "install",
        "tenant",
        "team",
        "",
        1,
        frozenset({*queue.V2_BATCH_FAMILIES, "trace_detail"}),
        (1, 0, 1, 10.0),
    )
    monkeypatch.setattr(rt, "resolve_auto_work_destination", lambda *_: dest)
    monkeypatch.setattr(rt, "trigger_background_v2_flush", lambda *_a, **_kw: None)
    with rt.active_work_session(tmp_path, SID, team_id=dest.team_id):
        buf = rt._live_buffer_for(tmp_path, SID)
        assert buf is not None
        yield buf, dest, queue.GuardV2Queue(tmp_path)
    rt.discard_all_buffers(tmp_path)


def test_partial_cap_acknowledges_pending_and_sent_duplicates_without_using_slots(
    auto, monkeypatch
):
    buf, dest, db = auto
    path = buf.config_dir
    ids = dest.account_id, dest.tenant_id, dest.install_id
    first, second = _decision(), _decision()
    monkeypatch.setattr(queue, "MAX_PENDING_PER_DEST", 1)
    monkeypatch.setattr(rt, "_MAX_BUFFER_DECISIONS", 2)
    assert buf.add_decision(first) and buf.add_decision(second)
    assert rt.settle_auto_work_turn(path, SID) == 1
    (row,) = db.pending_for_destination(*ids, queue.FAMILY_DECISIONS)
    assert row.record_id == first.record_id and buf.promotion_failures == 1
    # Full queue: forget the replay but retain the deferred second ID.
    assert buf.add_decision(first) and not buf.add_decision(_decision())
    assert rt.settle_auto_work_turn(path, SID) == 0
    assert buf.add_decision(first)
    assert db.mark_sent([row.id]) == 1
    assert rt.settle_auto_work_turn(path, SID) == 1
    (other,) = db.pending_for_destination(*ids, queue.FAMILY_DECISIONS)
    assert other.record_id == second.record_id
    assert db.delete_rows([row.id, other.id]) == 2
    assert rt.settle_auto_work_turn(path, SID) == db.pending_count() == 0


@pytest.mark.parametrize("full", [None, "DECISIONS", "TASKS", "REVIEWS", "TRACES"])
def test_expired_retry_cannot_reenter_queue_or_block_fresh_turn(auto, monkeypatch, full):
    buf, dest, db = auto
    today = dt.datetime.now(dt.UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    start = today - dt.timedelta(days=queue.V2_TTL_DAYS + 1)
    if full:
        monkeypatch.setattr(rt, f"_MAX_BUFFER_{full}", 1)

    def collect(day, trace_id):
        decision = replace(_decision(), day=day)
        task = act.TaskTimeRecord(act.WORKFLOW_GENERAL, act.TERMINAL_DROPPED, None, day=day)
        review = act.ReviewCycleRecord("merged", "2", day=day)
        assert buf.add_decision(decision, context={"model_id": "gemini-4-neon"})
        assert buf.add_task_time(task)
        assert buf.add_review_cycle(review)
        assert buf.add_trace(_sample_trace({"trace_id": trace_id, "day": day}))
        return decision.record_id

    old = collect(start.date().isoformat(), "a" * 32)
    with monkeypatch.context() as patch:
        patch.setattr(queue, "MAX_PENDING_PER_DEST", 0)
        assert rt.settle_auto_work_turn(buf.config_dir, SID, clock=start.timestamp) == 0
    assert old in buf._pending.contexts
    fresh = collect(today.date().isoformat(), "b" * 32)
    assert rt.settle_auto_work_turn(buf.config_dir, SID, clock=today.timestamp) == 4
    assert not buf._pending.contexts and db.pending_count() == 4
    ids = dest.account_id, dest.tenant_id, dest.install_id
    for family in (*queue.V2_BATCH_FAMILIES, queue.FAMILY_TRACES):
        (row,) = db.pending_for_destination(*ids, family)
        assert row.body["day"] == today.date().isoformat()
        if family == queue.FAMILY_DECISIONS:
            assert row.record_id == fresh


def test_retry_keeps_inclusive_utc_cutoff(auto, monkeypatch):
    buf, dest, db = auto
    start = dt.datetime(2026, 12, 30, tzinfo=dt.UTC)
    decision = replace(_decision(), day=start.date().isoformat())
    assert buf.add_decision(decision, context={"model_id": "gemini-4-neon"})
    with monkeypatch.context() as patch:
        patch.setattr(queue, "MAX_PENDING_PER_DEST", 0)
        assert rt.settle_auto_work_turn(buf.config_dir, SID, clock=start.timestamp) == 0
    edge = start + dt.timedelta(days=queue.V2_TTL_DAYS, hours=23, minutes=59, seconds=59)
    assert rt.settle_auto_work_turn(buf.config_dir, SID, clock=edge.timestamp) == 1
    (row,) = db.pending_for_destination(
        dest.account_id, dest.tenant_id, dest.install_id, queue.FAMILY_DECISIONS
    )
    assert row.record_id == decision.record_id and row.body["model_id"] == "gemini-4-neon"


def test_serialization_failure_preserves_context_but_invalid_records_cannot_poison_retry(
    auto, monkeypatch, caplog
):
    buf, dest, db = auto
    decision = _decision()
    task = act.TaskTimeRecord(act.WORKFLOW_GENERAL, act.TERMINAL_DROPPED, None)
    review = act.ReviewCycleRecord("merged", "2")
    assert buf.add_decision(decision)
    assert buf.add_decision(replace(decision, record_id="f" * 32, day="20261201"))
    assert buf.add_task_time(task) and buf.add_task_time(replace(task, record_id="invalid"))
    assert buf.add_review_cycle(review)
    assert buf.add_trace(_sample_trace({"day": decision.day}))

    def fail(*_args, **_kwargs):
        raise RuntimeError("never log payload details")

    with monkeypatch.context() as patch:
        patch.setattr(rt, "_serialize_buffer_records", fail)
        assert rt.settle_auto_work_turn(buf.config_dir, SID, enrichment={"surface": "cli"}) == 0
    assert not db.exists() and buf.promotion_failures == 1
    assert "never log payload details" not in caplog.text
    assert (
        rt.settle_auto_work_turn(
            buf.config_dir, SID, enrichment={"model_id": "claude-opus-4-6", "surface": "tui"}
        )
        == 4
    )
    ids = dest.account_id, dest.tenant_id, dest.install_id
    (dec,) = db.pending_for_destination(*ids, queue.FAMILY_DECISIONS)
    assert dec.record_id == decision.record_id and "model_id" not in dec.body
    (trace,) = db.pending_for_destination(*ids, queue.FAMILY_TRACES)
    assert trace.body["surface"] == "cli" and "model_id" not in trace.body
    assert db.pending_for_destination(*ids, queue.FAMILY_TASK_TIME)[0].record_id == task.record_id
    assert (
        db.pending_for_destination(*ids, queue.FAMILY_REVIEW_CYCLES)[0].record_id
        == review.record_id
    )
    assert rt.settle_auto_work_turn(buf.config_dir, SID) == 0 and buf.promotion_failures == 1


@pytest.mark.parametrize(
    "change",
    [
        "abort",
        "clear",
        "revoke",
        "team_id",
        "account_id",
        "install_id",
        "tenant_id",
        "policy_gen",
        "epoch",
        "revocation_gen",
    ],
)
def test_backlog_cannot_cross_a_veto_or_rebinding(auto, monkeypatch, change):
    buf, dest, db = auto
    path = buf.config_dir
    assert buf.add_decision(_decision())
    with monkeypatch.context() as patch:
        patch.setattr(queue, "MAX_PENDING_PER_DEST", 0)
        assert rt.settle_auto_work_turn(path, SID) == 0 and buf.promotion_failures == 1
    if change == "clear":
        buf.clear()
    elif change == "abort":
        assert rt.settle_auto_work_turn(path, SID, settled_normally=False) == 0
    else:
        if change == "revoke":
            replacement = None
        elif change in ("epoch", "revocation_gen"):
            binding = (2, 0, 1, 10.0) if change == "epoch" else (1, 1, 1, 10.0)
            replacement = replace(dest, consent_binding=binding)
        else:
            replacement = replace(dest, **{change: 2 if change == "policy_gen" else "other"})
        with monkeypatch.context() as patch:
            patch.setattr(rt, "resolve_auto_work_destination", lambda *_: replacement)
            assert rt.settle_auto_work_turn(path, SID) == 0
    # Restoring the original attachment must not resurrect the old record.
    assert rt.settle_auto_work_turn(path, SID) == db.pending_count() == 0


def test_private_marker_clears_failed_work(selected, monkeypatch):
    optin, _, _, _ = selected
    path = optin.root
    buf = rt._live_buffer_for(path, SID)
    assert buf is not None and buf.add_decision(_decision())
    with monkeypatch.context() as patch:
        patch.setattr(queue, "MAX_PENDING_PER_DEST", 0)
        assert rt.settle_auto_work_turn(path, SID) == 0 and buf.promotion_failures == 1
    assert signed.work.SS.mark_session_private(path, SID)
    assert rt.settle_auto_work_turn(path, SID) == 0 and rt.get_session_buffer(path, SID) is None
    assert queue.GuardV2Queue(path).pending_count() == 0


@pytest.fixture
def safety_trace(monkeypatch):
    safety, processor = "a" * 32, "b" * 32
    evidence = rt.SafetyCounters(rt.Witness(1, safety, processor))
    evidence.tool_wait()
    snapshot = evidence.freeze()
    assert snapshot is not None
    monkeypatch.setattr(rt, "_live_safety_witnesses", lambda *a, **kw: (safety, processor, 1))
    return _sample_trace(
        {"day": dt.datetime.now(dt.UTC).date().isoformat(), "work_safety_v1": snapshot.wire()}
    )


@pytest.mark.parametrize("device", [False, True])
def test_optional_withdrawal_strips_pending_evidence_before_retry(
    auto, monkeypatch, safety_trace, device
):
    buf, dest, db = auto
    assert buf.add_trace(safety_trace)
    with monkeypatch.context() as patch:
        patch.setattr(queue, "MAX_PENDING_PER_DEST", 0)
        assert rt.settle_auto_work_turn(buf.config_dir, SID) == 0
    trace_id = safety_trace["trace_id"]
    rt.GuardConsentHost._strip_local_work_safety(buf.config_dir, "another-tenant")
    assert db.exists() and "work_safety_v1" in buf._pending.traces[trace_id]

    # SQLite can still be failing when the user withdraws. RAM cleanup must not depend on it.
    def unavailable(*_args):
        raise OSError("database unavailable")

    monkeypatch.setattr(queue.GuardV2Queue, "strip_all_work_safety", unavailable)
    monkeypatch.setattr(queue.GuardV2Queue, "strip_work_safety_for_tenant", unavailable)
    if device:
        rt.GuardConsentHost._strip_all_local_work_safety(buf.config_dir)
    else:
        rt.GuardConsentHost._strip_local_work_safety(buf.config_dir, dest.tenant_id)
    assert "work_safety_v1" not in buf._pending.traces[trace_id]
    assert rt.settle_auto_work_turn(buf.config_dir, SID) == 1
    (row,) = db.pending_for_destination(
        dest.account_id, dest.tenant_id, dest.install_id, queue.FAMILY_TRACES
    )
    assert row.record_id == trace_id and "work_safety_v1" not in row.body


def test_narrowed_scopes_and_stripped_witnesses_cannot_return_after_another_failure(
    auto, monkeypatch, safety_trace
):
    buf, dest, db = auto
    safety = safety_trace["work_safety_v1"]["grant_gen"]
    assert buf.add_trace(safety_trace)
    assert buf.add_decision(_decision())
    with monkeypatch.context() as patch:
        patch.setattr(queue, "MAX_PENDING_PER_DEST", 0)
        assert rt.settle_auto_work_turn(buf.config_dir, SID) == 0
        narrower = replace(dest, live_scopes=frozenset({"trace_detail"}))
        patch.setattr(rt, "resolve_auto_work_destination", lambda *_: narrower)
        patch.setattr(rt, "_live_safety_witnesses", lambda *a, **kw: (safety, None, 1))
        assert rt.settle_auto_work_turn(buf.config_dir, SID) == 0
    assert rt.settle_auto_work_turn(buf.config_dir, SID) == db.pending_count() == 1
    (trace,) = db.pending_for_destination(
        dest.account_id, dest.tenant_id, dest.install_id, queue.FAMILY_TRACES
    )
    assert "work_safety_v1" not in trace.body
