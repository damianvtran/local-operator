"""Approval gate registry, multi-gate queue wire contract, and out-of-order answering."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from local_operator.harness.approval import (
    ACCOUNT_PROFILE_GATE,
    COMMUNITY_POST_GATE,
    CREDENTIAL_DELETE_GATE,
    GATE_SPECS,
    GOOGLE_WORKSPACE_CONSENT_GATE,
    GUARD_CONSENT_GATE,
    LOCATION_CONSENT_GATE,
    MUSIC_UPLOAD_GATE,
    PLUGIN_SEND_CONFIRM_GATE,
    VAULT_SHARE_GATE,
    ApprovalGateSpec,
    approval_gate_spec,
    never_auto_approved,
)
from local_operator.mobile.projection import ProjectionFold
from local_operator.mobile.tui_handle import TuiSessionHandle
from local_operator.mobile.types import (
    PendingRequest,
    SessionProjection,
    SessionRecord,
    _projection_from_json,
    approval_pending_request,
    stamp_gate_payload,
)
from local_operator.session.attached import AttachedSession, _pending_request
from local_operator.session.errors import (
    ApprovalDetailReviewRequired,
    OperatorAuthorityRequired,
)
from local_operator.session.frontend_state import (
    _MODEL_CATALOGUE_LINE_LIMIT,
    _SHAREABLE_STATE_FIELDS,
    PENDING_GATES_WIRE_CAP,
    FrontendSessionState,
    FrontendStateStore,
    FrontendSync,
    PendingGateState,
    _frame_line_bytes,
    bound_pending_gate_rows,
    sync_wire_payload,
)
from local_operator.session.runtime.server import RuntimeServer
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.tui.widgets.approval import ApprovalPrompt, approval_question

# ---------------------------------------------------------------------------
# 1. Canonical ApprovalGateSpec registry & TUI parity
# ---------------------------------------------------------------------------


def test_gate_specs_registry_covers_all_registered_gates_and_derives_never_auto_approved() -> None:
    expected = {
        ACCOUNT_PROFILE_GATE: ApprovalGateSpec(
            name=ACCOUNT_PROFILE_GATE,
            person_only=True,
            plain_text_detail=False,
            detail_review=False,
            one_shot=False,
            profile_card=True,
        ),
        COMMUNITY_POST_GATE: ApprovalGateSpec(
            name=COMMUNITY_POST_GATE,
            person_only=True,
            plain_text_detail=True,
            detail_review=True,
            one_shot=False,
            profile_card=False,
        ),
        CREDENTIAL_DELETE_GATE: ApprovalGateSpec(
            name=CREDENTIAL_DELETE_GATE,
            person_only=True,
            plain_text_detail=True,
            detail_review=True,
            one_shot=False,
            profile_card=False,
        ),
        GOOGLE_WORKSPACE_CONSENT_GATE: ApprovalGateSpec(
            name=GOOGLE_WORKSPACE_CONSENT_GATE,
            person_only=True,
            plain_text_detail=True,
            detail_review=True,
            one_shot=False,
            profile_card=False,
        ),
        VAULT_SHARE_GATE: ApprovalGateSpec(
            name=VAULT_SHARE_GATE,
            person_only=True,
            plain_text_detail=True,
            detail_review=False,
            one_shot=False,
            profile_card=False,
        ),
        PLUGIN_SEND_CONFIRM_GATE: ApprovalGateSpec(
            name=PLUGIN_SEND_CONFIRM_GATE,
            person_only=True,
            plain_text_detail=True,
            detail_review=False,
            one_shot=False,
            profile_card=False,
        ),
        GUARD_CONSENT_GATE: ApprovalGateSpec(
            name=GUARD_CONSENT_GATE,
            person_only=True,
            plain_text_detail=False,
            detail_review=False,
            one_shot=False,
            profile_card=False,
        ),
        LOCATION_CONSENT_GATE: ApprovalGateSpec(
            name=LOCATION_CONSENT_GATE,
            person_only=True,
            plain_text_detail=True,
            detail_review=True,
            one_shot=True,
            profile_card=False,
        ),
        MUSIC_UPLOAD_GATE: ApprovalGateSpec(
            name=MUSIC_UPLOAD_GATE,
            person_only=False,
            plain_text_detail=True,
            detail_review=True,
            one_shot=True,
            profile_card=False,
        ),
    }
    assert set(GATE_SPECS) == set(expected)
    for name, spec in expected.items():
        assert GATE_SPECS[name] == spec
        assert approval_gate_spec(name) == spec
        assert never_auto_approved(name) is spec.person_only

    ordinary = approval_gate_spec("bash")
    assert ordinary == ApprovalGateSpec(name="bash")
    assert never_auto_approved("bash") is False

    # Mapping is immutable so no runtime path can drift the table in place.
    with pytest.raises(TypeError):
        GATE_SPECS["bash"] = ordinary  # type: ignore[index]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_name",
    [
        ACCOUNT_PROFILE_GATE,
        COMMUNITY_POST_GATE,
        CREDENTIAL_DELETE_GATE,
        GOOGLE_WORKSPACE_CONSENT_GATE,
        VAULT_SHARE_GATE,
        PLUGIN_SEND_CONFIRM_GATE,
        GUARD_CONSENT_GATE,
        MUSIC_UPLOAD_GATE,
        "bash",
    ],
)
async def test_tui_approval_prompt_and_question_follow_gate_spec(tool_name: str) -> None:
    spec = approval_gate_spec(tool_name)
    question = approval_question(tool_name, "line one\nline two")
    prompt = ApprovalPrompt(tool_name, "line one\nline two")
    expected_one_shot = spec.person_only or spec.one_shot
    assert prompt._profile_save is expected_one_shot
    assert prompt._detail_requires_review is spec.detail_review
    assert len(question.options) == (2 if expected_one_shot else 3)


# ---------------------------------------------------------------------------
# 2. ProjectionFold multi-gate FIFO, latch_pending, and wire round-trip
# ---------------------------------------------------------------------------


def test_projection_fold_pending_requests_fifo_out_of_order_pop_and_latch() -> None:
    fold = ProjectionFold(SessionProjection(session_id="s1", pid=0))
    notice = "This conversation holds Team Bridge content."

    r1 = approval_pending_request("r1", "bash", "run: ls")
    r2 = approval_pending_request("r2", ACCOUNT_PROFILE_GATE, "agent: reviewer\nfield: model")
    r3 = approval_pending_request(
        "r3",
        COMMUNITY_POST_GATE,
        f"{notice}\nPost body",
        bridge_latched=True,
        bridge_notice=notice,
    )
    fold.push_pending(r1)
    fold.push_pending(r2)
    fold.push_pending(r3)

    assert [req.request_id for req in fold.pending_requests()] == ["r1", "r2", "r3"]
    assert fold.projection.pending is not None and fold.projection.pending.request_id == "r1"
    assert fold.projection.pending_count == 3

    # Re-latching stamps bridge_notice and prefixes detail on previously-clean
    # cards, preserves inherent person_only, and never double-prefixes detail.
    assert fold.latch_pending(notice) is True
    latched_r1, latched_r2, latched_r3 = fold.pending_requests()
    assert latched_r1.bridge_latched is True
    assert latched_r1.bridge_notice == notice
    assert latched_r1.person_only is False
    assert latched_r1.detail == f"{notice}\nrun: ls"

    assert latched_r2.bridge_latched is True
    assert latched_r2.bridge_notice == notice
    assert latched_r2.person_only is True
    assert latched_r2.detail == f"{notice}\nagent: reviewer\nfield: model"

    assert latched_r3.detail == f"{notice}\nPost body"
    assert latched_r3.bridge_notice == notice
    # Idempotent once all queued approvals are already latched with bridge_notice.
    assert fold.latch_pending(notice) is False

    # Already-prefixed detail on an unlatched card must not be double-prefixed.
    r4 = PendingRequest(
        request_id="r4",
        kind="approval",
        title="write",
        detail=f"{notice}\n/tmp/a.txt",
        bridge_latched=False,
    )
    fold.push_pending(r4)
    assert fold.latch_pending(notice) is True
    latched_r4 = fold.pending_requests()[-1]
    assert latched_r4.detail == f"{notice}\n/tmp/a.txt"
    assert latched_r4.bridge_notice == notice

    # Already-latched older caller missing bridge_notice (with and without S-46
    # detail prefix, and with exact notice detail) gets backfilled cleanly.
    r5 = PendingRequest(
        request_id="r5",
        kind="approval",
        title="bash",
        detail="run: echo hi",
        bridge_latched=True,
        bridge_notice="",
    )
    r6 = PendingRequest(
        request_id="r6",
        kind="approval",
        title="bash",
        detail=f"{notice}\nrun: echo already",
        bridge_latched=True,
        bridge_notice="",
    )
    r7 = PendingRequest(
        request_id="r7",
        kind="approval",
        title="bash",
        detail=notice,
        bridge_latched=True,
        bridge_notice="",
    )
    fold.push_pending(r5)
    fold.push_pending(r6)
    fold.push_pending(r7)
    assert fold.latch_pending(notice) is True
    by_id = {req.request_id: req for req in fold.pending_requests()}
    assert by_id["r5"].bridge_notice == notice
    assert by_id["r5"].detail == f"{notice}\nrun: echo hi"
    assert by_id["r6"].bridge_notice == notice
    assert by_id["r6"].detail == f"{notice}\nrun: echo already"
    assert by_id["r7"].bridge_notice == notice
    assert by_id["r7"].detail == notice
    assert fold.latch_pending(notice) is False

    # Out-of-order pop removes middle card without disturbing head or tail order.
    assert fold.pop_pending("r2") is True
    assert [req.request_id for req in fold.pending_requests()] == [
        "r1",
        "r3",
        "r4",
        "r5",
        "r6",
        "r7",
    ]
    assert fold.projection.pending is not None and fold.projection.pending.request_id == "r1"
    assert fold.projection.pending_count == 6


def test_projection_fold_pending_requests_excludes_queued_ask_mirror() -> None:
    fold = ProjectionFold(SessionProjection(session_id="s1", pid=0), queued_engine=True)
    fold.set_asks(
        [
            {
                "ask_id": "a-0001",
                "status": "open",
                "questions": [
                    {
                        "id": "q1",
                        "question": "Pick one?",
                        "options": [{"label": "yes", "description": ""}],
                    }
                ],
            }
        ],
        1,
    )
    assert fold.projection.pending is not None
    assert fold.projection.pending.kind == "ask"
    assert fold.projection.pending.request_id == "a-0001.0"
    assert fold.pending_requests() == ()
    assert fold.projection.pending_count == 0


def test_pending_request_json_roundtrip_and_old_payload_defaults() -> None:
    req = approval_pending_request(
        "r1",
        COMMUNITY_POST_GATE,
        "Hello community",
        taint_raised=True,
        bridge_latched=True,
        bridge_notice="Bridge notice",
    )
    proj = SessionProjection(session_id="s1", pid=0, pending=req, pending_count=1)
    record = SessionRecord(
        pid=0,
        kind="daemon",
        session_id="s1",
        conversation_name="",
        cwd="/tmp",
        model_label="",
        control_port=0,
        control_key="",
    )
    rebuilt = _projection_from_json(proj.to_json(), record)
    assert rebuilt.pending is not None
    assert rebuilt.pending.person_only is True
    assert rebuilt.pending.plain_text_detail is True
    assert rebuilt.pending.detail_review_required is True
    assert rebuilt.pending.bridge_notice == "Bridge notice"
    assert rebuilt.pending.detail == "Bridge notice\nHello community"

    # Older producer payload lacking all 4 new keys still deserializes cleanly.
    old_data = proj.to_json()
    for key in ("person_only", "plain_text_detail", "detail_review_required", "bridge_notice"):
        old_data["pending"].pop(key, None)
    old_rebuilt = _projection_from_json(old_data, record)
    assert old_rebuilt.pending is not None
    assert old_rebuilt.pending.person_only is False
    assert old_rebuilt.pending.plain_text_detail is False
    assert old_rebuilt.pending.detail_review_required is False
    assert old_rebuilt.pending.bridge_notice == ""


def test_pending_request_to_json_emits_descriptors_sparsely() -> None:
    descriptor_keys = (
        "person_only",
        "plain_text_detail",
        "detail_review_required",
        "bridge_notice",
    )

    # Ask cards and ordinary tool approvals omit all four default-false/empty keys.
    ask_payload = PendingRequest(request_id="ask-1", kind="ask", title="Choose?").to_json()
    bash_payload = approval_pending_request("bash-1", "bash", "ls").to_json()
    for payload in (ask_payload, bash_payload):
        for key in descriptor_keys:
            assert key not in payload

    # Gate-specific truthy descriptors are emitted while falsy siblings stay omitted.
    profile_payload = approval_pending_request(
        "prof-1", ACCOUNT_PROFILE_GATE, "agent: coder"
    ).to_json()
    assert profile_payload["person_only"] is True
    assert "plain_text_detail" not in profile_payload
    assert "detail_review_required" not in profile_payload
    assert "bridge_notice" not in profile_payload

    music_payload = approval_pending_request("mus-1", MUSIC_UPLOAD_GATE, "upload clip").to_json()
    assert "person_only" not in music_payload
    assert music_payload["plain_text_detail"] is True
    assert music_payload["detail_review_required"] is True
    assert "bridge_notice" not in music_payload

    # All four keys are emitted when truthy/non-empty.
    community_payload = approval_pending_request(
        "comm-1",
        COMMUNITY_POST_GATE,
        "Post body",
        bridge_latched=True,
        bridge_notice="Bridge notice",
    ).to_json()
    assert community_payload["person_only"] is True
    assert community_payload["plain_text_detail"] is True
    assert community_payload["detail_review_required"] is True
    assert community_payload["bridge_notice"] == "Bridge notice"

    # stamp_gate_payload still populates PendingGateState defaults so repeat
    # mutations of an unchanged gate deduplicate cleanly.
    store = FrontendStateStore(FrontendSessionState(session_id="s-sparse", epoch="e1"))
    gate_row = _gate_dict("g-sparse", title="bash", detail="ls")
    assert store.mutate(pending_gate=gate_row, pending_gates=[gate_row]) is not None
    assert store.mutate(pending_gate=gate_row, pending_gates=[gate_row]) is None


# ---------------------------------------------------------------------------
# 3. FrontendStateStore serialization, bounds, yield, and checkpoint
# ---------------------------------------------------------------------------


def _gate_dict(request_id: str, *, title: str = "bash", detail: str = "run") -> dict[str, Any]:
    return stamp_gate_payload(
        approval_pending_request(request_id, title, detail),
        approval_mode="ask",
        approval_provenance="global",
        approval_global_mode="ask",
        session_name="work",
    )


def test_frontend_state_pending_gates_serialization_and_property() -> None:
    assert "pending_gates" not in _SHAREABLE_STATE_FIELDS

    # Old producer / unpublished state omits all three keys on serialization.
    unpublished = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="e1"))
    assert unpublished.pending_gates is None
    dumped = unpublished.state.model_dump(mode="json")
    assert "pending_gates" not in dumped
    assert "pending_gates_total" not in dumped
    assert "pending_gates_truncated" not in dumped

    # Live-but-empty queue preserves pending_gates=[] and pending_gates_total=0,
    # while omitting pending_gates_truncated when None.
    unpublished.mutate(pending_gates=[], pending_gates_total=0, pending_gates_truncated=None)
    assert unpublished.pending_gates == ()
    dumped_empty = unpublished.state.model_dump(mode="json")
    assert dumped_empty["pending_gates"] == []
    assert dumped_empty["pending_gates_total"] == 0
    assert "pending_gates_truncated" not in dumped_empty

    # Snapshot wire path keeps empty list intact as capability proxy.
    wire = sync_wire_payload(FrontendSync(epoch="e1", sequence=1, snapshot=unpublished.state))
    assert wire["snapshot"]["pending_gates"] == []
    assert wire["snapshot"]["pending_gates_total"] == 0
    assert "pending_gates_truncated" not in wire["snapshot"]


def test_pending_gates_wire_bounds_count_and_tail_budget_on_delta_and_snapshot() -> None:
    # 1. Oversized head survives whole and never spends the tail text budget.
    head = _gate_dict("g-head", title=COMMUNITY_POST_GATE, detail="H" * 15_000)
    tail1 = _gate_dict("g-t1", detail="T" * 100)
    tail2 = _gate_dict("g-t2", detail="U" * 7_000)
    kept, dropped = bound_pending_gate_rows([head, tail1, tail2], cap=20, budget=6_000)
    assert dropped is True
    assert [row["request_id"] for row in kept] == ["g-head", "g-t1"]
    assert kept[0]["detail"] == "H" * 15_000  # never clipped

    # 2. Count cap (25 -> 20) bounds both mutate deltas and sync_wire_payload snapshots,
    # while keeping all 25 rows in the owner's normalized store and clearing
    # pending_gates_truncated on a follower once the queue shrinks back under cap.
    owner = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="e1"))
    follower = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="e1"))
    twenty_five = [_gate_dict(f"g-{i:02d}", detail=f"cmd {i}") for i in range(25)]

    update = owner.mutate(
        pending_gate=twenty_five[0],
        pending_gates=twenty_five,
        pending_gates_total=25,
        pending_gates_truncated=None,
    )
    assert update is not None
    assert owner.pending_gates is not None and len(owner.pending_gates) == 25
    assert len(update.changes["pending_gates"]) == PENDING_GATES_WIRE_CAP
    assert update.changes["pending_gates_total"] == 25
    assert update.changes["pending_gates_truncated"] is True

    follower.apply_update(update)
    assert follower.pending_gates is not None and len(follower.pending_gates) == 20
    assert follower.state.pending_gates_total == 25
    assert follower.state.pending_gates_truncated is True

    # Attach snapshot applies the exact same cap from the full owner state.
    snap_wire = sync_wire_payload(
        FrontendSync(epoch="e1", sequence=owner.state.sequence, snapshot=owner.state)
    )
    assert len(snap_wire["snapshot"]["pending_gates"]) == PENDING_GATES_WIRE_CAP
    assert snap_wire["snapshot"]["pending_gates_total"] == 25
    assert snap_wire["snapshot"]["pending_gates_truncated"] is True

    # Shrinking to 15 clears pending_gates_truncated on the follower.
    fifteen = twenty_five[:15]
    update2 = owner.mutate(
        pending_gate=fifteen[0],
        pending_gates=fifteen,
        pending_gates_total=15,
        pending_gates_truncated=None,
    )
    assert update2 is not None
    assert len(update2.changes["pending_gates"]) == 15
    assert update2.changes["pending_gates_truncated"] is None
    follower.apply_update(update2)
    assert follower.pending_gates is not None and len(follower.pending_gates) == 15
    assert follower.state.pending_gates_total == 15
    assert follower.state.pending_gates_truncated is None


def test_follower_reserialization_and_mutate_preserve_pending_gates_truncated() -> None:
    from local_operator.server.utils.desktop_sessions import (
        _wire_state_of,
        _WireCapture,
    )

    # Case 1: 25 queued gates (count-capped to 20) re-serialized from a follower
    # store via sync_wire_payload(..., desktop=True) and DesktopSessions._wire_state_of.
    owner = FrontendStateStore(FrontendSessionState(session_id="s-count", epoch="e1"))
    follower = FrontendStateStore(FrontendSessionState(session_id="s-count", epoch="e1"))
    twenty_five = [_gate_dict(f"g-{i:02d}", detail=f"cmd {i}") for i in range(25)]

    update = owner.mutate(
        pending_gate=twenty_five[0],
        pending_gates=twenty_five,
        pending_gates_total=25,
        pending_gates_truncated=None,
    )
    assert update is not None
    follower.apply_update(update)
    assert follower.pending_gates is not None and len(follower.pending_gates) == 20
    assert follower.state.pending_gates_total == 25
    assert follower.state.pending_gates_truncated is True

    sync_payload = sync_wire_payload(
        FrontendSync(epoch="e1", sequence=follower.state.sequence, snapshot=follower.state),
        desktop=True,
    )
    assert len(sync_payload["snapshot"]["pending_gates"]) == PENDING_GATES_WIRE_CAP
    assert sync_payload["snapshot"]["pending_gates_total"] == 25
    assert sync_payload["snapshot"]["pending_gates_truncated"] is True

    desktop_payload = _wire_state_of(_WireCapture(reference=follower.state, attention={}))
    assert len(desktop_payload["snapshot"]["pending_gates"]) == PENDING_GATES_WIRE_CAP
    assert desktop_payload["snapshot"]["pending_gates_total"] == 25
    assert desktop_payload["snapshot"]["pending_gates_truncated"] is True

    # Case 2: 3 queued gates with 4,000-char tails (text-budget truncated to 2)
    # re-serialized from a follower store preserves pending_gates_truncated=True.
    owner_text = FrontendStateStore(FrontendSessionState(session_id="s-text", epoch="e2"))
    follower_text = FrontendStateStore(FrontendSessionState(session_id="s-text", epoch="e2"))
    three_large = [
        _gate_dict("gt-0", detail="A" * 4_000),
        _gate_dict("gt-1", detail="B" * 4_000),
        _gate_dict("gt-2", detail="C" * 4_000),
    ]
    text_update = owner_text.mutate(
        pending_gate=three_large[0],
        pending_gates=three_large,
        pending_gates_total=3,
        pending_gates_truncated=None,
    )
    assert text_update is not None
    assert len(text_update.changes["pending_gates"]) == 2
    assert text_update.changes["pending_gates_total"] == 3
    assert text_update.changes["pending_gates_truncated"] is True

    follower_text.apply_update(text_update)
    assert follower_text.pending_gates is not None and len(follower_text.pending_gates) == 2
    assert follower_text.state.pending_gates_total == 3
    assert follower_text.state.pending_gates_truncated is True

    text_sync_payload = sync_wire_payload(
        FrontendSync(
            epoch="e2", sequence=follower_text.state.sequence, snapshot=follower_text.state
        ),
        desktop=True,
    )
    assert len(text_sync_payload["snapshot"]["pending_gates"]) == 2
    assert text_sync_payload["snapshot"]["pending_gates_total"] == 3
    assert text_sync_payload["snapshot"]["pending_gates_truncated"] is True

    text_desktop_payload = _wire_state_of(_WireCapture(reference=follower_text.state, attention={}))
    assert len(text_desktop_payload["snapshot"]["pending_gates"]) == 2
    assert text_desktop_payload["snapshot"]["pending_gates_total"] == 3
    assert text_desktop_payload["snapshot"]["pending_gates_truncated"] is True

    # Case 3: follower/relay mutate() with a pre-bounded list alongside
    # pending_gates_total > len(kept) or pending_gates_truncated=True preserves
    # pending_gates_truncated=True on initial and subsequent updates, and clears
    # it once the queue is no longer truncated.
    relay = FrontendStateStore(FrontendSessionState(session_id="s-relay", epoch="e3"))
    prebounded_two = three_large[:2]
    relay_u1 = relay.mutate(
        pending_gate=prebounded_two[0],
        pending_gates=prebounded_two,
        pending_gates_total=3,
        pending_gates_truncated=True,
    )
    assert relay_u1 is not None
    assert len(relay_u1.changes["pending_gates"]) == 2
    assert relay_u1.changes["pending_gates_total"] == 3
    assert relay_u1.changes["pending_gates_truncated"] is True

    # Updating rows while total/truncated stay unchanged must not drop the flag.
    updated_two = [_gate_dict("gt-0", detail="A2" * 2_000), prebounded_two[1]]
    relay_u2 = relay.mutate(
        pending_gate=updated_two[0],
        pending_gates=updated_two,
        pending_gates_total=3,
        pending_gates_truncated=True,
    )
    assert relay_u2 is not None
    assert len(relay_u2.changes["pending_gates"]) == 2
    assert relay_u2.changes["pending_gates_truncated"] is True

    # Pre-bounded list with total > len(kept) even without explicit flag sets True.
    relay_total_only = FrontendStateStore(FrontendSessionState(session_id="s-total", epoch="e4"))
    relay_u3 = relay_total_only.mutate(
        pending_gate=prebounded_two[0],
        pending_gates=prebounded_two,
        pending_gates_total=3,
    )
    assert relay_u3 is not None
    assert relay_u3.changes["pending_gates_truncated"] is True
    snap_total_only = sync_wire_payload(
        FrontendSync(
            epoch="e4", sequence=relay_total_only.state.sequence, snapshot=relay_total_only.state
        ),
        desktop=True,
    )
    assert snap_total_only["snapshot"]["pending_gates_truncated"] is True

    # Clearing back to untruncated emits None on delta and omits on snapshot.
    relay_u4 = relay.mutate(
        pending_gate=updated_two[0],
        pending_gates=updated_two,
        pending_gates_total=2,
        pending_gates_truncated=None,
    )
    assert relay_u4 is not None
    assert relay_u4.changes["pending_gates_truncated"] is None
    snap_cleared = sync_wire_payload(
        FrontendSync(epoch="e3", sequence=relay.state.sequence, snapshot=relay.state),
        desktop=True,
    )
    assert "pending_gates_truncated" not in snap_cleared["snapshot"]


def test_sync_wire_payload_yields_pending_gates_before_asks_and_keeps_pending_gate_head() -> None:
    # Build a frame whose baseline (with asks + pending_gate, without
    # pending_gates) sits just under _MODEL_CATALOGUE_LINE_LIMIT so adding
    # pending_gates pushes it over, proving pending_gates yields BEFORE asks
    # while pending_gate head never yields.
    head_gate = _gate_dict("g-0", detail="head detail " * 20)
    tail_gates = [_gate_dict(f"g-{i}", detail="d" * 200) for i in range(1, 15)]
    ask_row = {
        "ask_id": "a-0001",
        "status": "open",
        "questions": [{"id": "q1", "question": "Still here?", "options": []}],
    }
    baseline_state = FrontendSessionState(
        session_id="s1",
        epoch="e1",
        goal="",
        pending_gate=PendingGateState.model_validate(head_gate),
        asks=[ask_row],  # type: ignore[list-item]
        asks_open=1,
    )
    baseline_bytes = _frame_line_bytes(
        sync_wire_payload(FrontendSync(epoch="e1", sequence=1, snapshot=baseline_state))
    )
    head_only_state = baseline_state.model_copy(
        update={
            "pending_gates": [PendingGateState.model_validate(head_gate)],
            "pending_gates_total": 15,
            "pending_gates_truncated": True,
        }
    )
    head_only_bytes = _frame_line_bytes(
        sync_wire_payload(FrontendSync(epoch="e1", sequence=1, snapshot=head_only_state))
    )
    head_row_cost = head_only_bytes - baseline_bytes
    assert head_row_cost > 100

    # Step 1: room for [head] (truncated) + asks, NOT for all 15 rows -> drops tail only.
    step1_goal_len = _MODEL_CATALOGUE_LINE_LIMIT - head_only_bytes - 200
    step1_state = baseline_state.model_copy(
        update={
            "goal": "g" * step1_goal_len,
            "pending_gates": [PendingGateState.model_validate(g) for g in [head_gate, *tail_gates]],
            "pending_gates_total": 15,
        }
    )
    step1_wire = sync_wire_payload(FrontendSync(epoch="e1", sequence=1, snapshot=step1_state))
    assert _frame_line_bytes(step1_wire) <= _MODEL_CATALOGUE_LINE_LIMIT
    step1_snap = step1_wire["snapshot"]
    assert step1_snap["pending_gate"]["request_id"] == "g-0"
    assert len(step1_snap["pending_gates"]) == 1
    assert step1_snap["pending_gates"][0]["request_id"] == "g-0"
    assert step1_snap["pending_gates_total"] == 15
    assert step1_snap["pending_gates_truncated"] is True
    assert step1_snap.get("asks") is not None and len(step1_snap["asks"]) == 1
    assert step1_snap.get("asks_open") == 1

    # Step 2: room for baseline (asks + pending_gate), NOT for even [head] in
    # pending_gates -> drops pending_gates/total/truncated completely while asks
    # and pending_gate head BOTH survive intact!
    step2_goal_len = _MODEL_CATALOGUE_LINE_LIMIT - baseline_bytes - 50
    step2_state = step1_state.model_copy(update={"goal": "g" * step2_goal_len})
    step2_wire = sync_wire_payload(FrontendSync(epoch="e1", sequence=2, snapshot=step2_state))
    assert _frame_line_bytes(step2_wire) <= _MODEL_CATALOGUE_LINE_LIMIT
    step2_snap = step2_wire["snapshot"]
    assert step2_snap["pending_gate"]["request_id"] == "g-0"
    assert "pending_gates" not in step2_snap
    assert "pending_gates_total" not in step2_snap
    assert "pending_gates_truncated" not in step2_snap
    assert step2_snap.get("asks") is not None and len(step2_snap["asks"]) == 1
    assert step2_snap.get("asks_open") == 1


@pytest.mark.asyncio
async def test_checkpoint_omits_pending_gates_fields() -> None:
    store = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="e1"))
    gate = _gate_dict("g1")
    store.mutate(pending_gate=gate, pending_gates=[gate], pending_gates_total=1)
    captured: list[dict[str, Any]] = []

    class _Transcript:
        async def append_custom(
            self, _custom_type: str, details: dict[str, Any], *, preserve_mtime: bool = False
        ) -> None:
            del preserve_mtime
            captured.append(details)

    await store.checkpoint(_Transcript())
    assert len(captured) == 1
    saved = captured[0]["state"]
    assert "pending_gates" not in saved
    assert "pending_gates_total" not in saved
    assert "pending_gates_truncated" not in saved


# ---------------------------------------------------------------------------
# 4. ServingSessionHandle multi-gate publication & non-head resolution
# ---------------------------------------------------------------------------


class _FakeServingSession:
    def __init__(self, session_id: str = "sess-1") -> None:
        self.session_id = session_id
        self.conversation_name = "Deploy Prep"
        self.cwd = "/tmp"
        self.is_streaming = False
        self.bridge_latched = False
        self.bridge_taint_latch = SimpleNamespace(on_latched=[], kind="team_bridge")
        self._frontend_state_store = FrontendStateStore(
            FrontendSessionState(session_id=session_id, epoch="ep-1")
        )
        self._approval_handler: Any = None
        self._ask_handler: Any = None

    def set_approval_handler(self, handler: Any) -> None:
        self._approval_handler = handler

    def set_ask_handler(self, handler: Any) -> None:
        self._ask_handler = handler

    def subscribe(self, _cb: Any) -> Any:
        return lambda: None

    def history(self) -> list[Any]:
        return []

    def ask_queue(self) -> Any:
        return None


@pytest.mark.asyncio
async def test_serving_handle_publishes_full_queue_and_answers_non_head_gate() -> None:
    loop = asyncio.get_running_loop()
    session = _FakeServingSession()
    handle = ServingSessionHandle.__new__(ServingSessionHandle)
    handle._session = session  # type: ignore[assignment]
    handle._loop = loop
    handle._projection = SessionProjection(session_id=session.session_id, pid=0)
    handle._fold = ProjectionFold(handle._projection, queued_engine=True)
    handle._pending_futures = {}
    handle._pending_question_ids = {}
    handle._settled_futures = {}
    handle._active_gate_items = {}
    handle._gates_closed_for_exit = False
    handle._auto_approve = False
    handle._explicit_approvals_mode = "ask"
    handle._default_approvals_mode = "auto"
    handle._approval_pinned = False
    handle._on_projection = None
    handle._configured_approval_mode = lambda: "auto"  # type: ignore[method-assign]
    handle._notifiable_session_name = lambda: "Deploy Prep"  # type: ignore[method-assign]
    handle._publish_busy = lambda: None  # type: ignore[method-assign]
    handle._announce_pending = lambda *_a, **_kw: None  # type: ignore[method-assign]
    handle._announce_settled = lambda *_a, **_kw: None  # type: ignore[method-assign]
    handle._raise_gate_item = AsyncMock()  # type: ignore[method-assign]
    handle._clear_gate_item = AsyncMock()  # type: ignore[method-assign]
    handle._gate_timeout_s = lambda: 30.0  # type: ignore[method-assign]
    handle._refresh_ask_projection = lambda: None  # type: ignore[method-assign]
    handle._install_gates()

    gate = handle._approval_gate
    t1 = asyncio.create_task(gate("bash", "run: ls"))
    t2 = asyncio.create_task(
        gate(ACCOUNT_PROFILE_GATE, "agent: reviewer\nfield: model", bridge_latched=True)
    )
    t3 = asyncio.create_task(gate(COMMUNITY_POST_GATE, "Post text for community"))
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    store = session._frontend_state_store
    gates = store.pending_gates
    assert gates is not None and len(gates) == 3
    assert store.state.pending_gates_total == 3
    assert store.state.pending_gates_truncated is None
    assert store.pending_gate is not None
    assert gates[0].request_id == store.pending_gate.request_id

    g1, g2, g3 = gates
    for row in gates:
        assert row.session_name == "Deploy Prep"
        assert row.approval_mode == "ask"
        assert row.approval_provenance == "session"
        assert row.approval_global_mode == "auto"

    assert g1.title == "bash"
    assert g1.person_only is False
    assert g1.bridge_latched is False
    assert g1.bridge_notice == ""

    assert g2.title == ACCOUNT_PROFILE_GATE
    assert g2.person_only is True
    assert g2.bridge_latched is True
    assert g2.bridge_notice != ""
    assert g2.detail.startswith(f"{g2.bridge_notice}\n")
    assert g2.detail.endswith("agent: reviewer\nfield: model")

    assert g3.title == COMMUNITY_POST_GATE
    assert g3.person_only is True
    assert g3.plain_text_detail is True
    assert g3.detail_review_required is True

    # Answer the NON-HEAD second gate directly by request_id.
    assert await handle.approval_answer(g2.request_id, True, False) == "approved"
    assert await t2 is True
    await asyncio.sleep(0)

    remaining = store.pending_gates
    assert remaining is not None
    assert [row.request_id for row in remaining] == [g1.request_id, g3.request_id]
    assert store.state.pending_gates_total == 2
    assert store.pending_gate is not None and store.pending_gate.request_id == g1.request_id

    # Clean up remaining tasks.
    assert await handle.approval_answer(g1.request_id, False, False) == "denied"
    assert await handle.approval_answer(g3.request_id, True, False) == "approved"
    assert await t1 is False
    assert await t3 is True
    await asyncio.sleep(0)
    assert store.pending_gates == ()
    assert store.state.pending_gates_total == 0
    assert store.pending_gate is None


def test_serving_handle_excludes_mirrored_ask_from_pending_gates() -> None:
    session = _FakeServingSession()
    handle = ServingSessionHandle.__new__(ServingSessionHandle)
    handle._session = session  # type: ignore[assignment]
    handle._projection = SessionProjection(session_id=session.session_id, pid=0)
    handle._fold = ProjectionFold(handle._projection, queued_engine=True)
    handle._auto_approve = False
    handle._explicit_approvals_mode = None
    handle._default_approvals_mode = "ask"
    handle._approval_pinned = False
    handle._configured_approval_mode = lambda: "ask"  # type: ignore[method-assign]
    handle._notifiable_session_name = lambda: "Deploy Prep"  # type: ignore[method-assign]
    handle._refresh_ask_projection = lambda: None  # type: ignore[method-assign]

    handle._fold.set_asks(
        [
            {
                "ask_id": "a-beef",
                "status": "open",
                "questions": [{"id": "q1", "question": "Proceed?", "options": []}],
            }
        ],
        1,
    )
    handle._publish_pending_gate()
    store = session._frontend_state_store
    assert store.pending_gate is not None
    assert store.pending_gate.kind == "ask"
    assert store.pending_gate.request_id == "a-beef.0"
    assert store.pending_gates == ()
    assert store.state.pending_gates_total == 0
    assert store.state.pending_gates_truncated is None


# ---------------------------------------------------------------------------
# 5. AttachedSession out-of-order answering, retry-settled, and fallback
# ---------------------------------------------------------------------------


def _attached_facade(state: FrontendSessionState, client: Any) -> AttachedSession:
    facade = AttachedSession.__new__(AttachedSession)
    facade._frontend_store = FrontendStateStore(state)
    facade._client = client
    return facade


@pytest.mark.asyncio
async def test_attached_session_answers_non_head_gate_and_handles_retry_settled() -> None:
    from local_operator.mobile.attach_client import OwnerAckTimeout

    g1 = PendingGateState.model_validate(_gate_dict("r1", title="bash", detail="cmd 1"))
    g2 = PendingGateState.model_validate(
        _gate_dict("r2", title=CREDENTIAL_DELETE_GATE, detail="delete KEY")
    )
    state = FrontendSessionState(
        session_id="s1",
        epoch="e1",
        pending_gate=g1,
        pending_gates=[g1, g2],
        pending_gates_total=2,
    )

    calls: list[tuple[str, bool]] = []

    class _Client:
        connected = True

        async def approval_answer(
            self, request_id: str, approved: bool, *, deadline_s: float | None = None
        ) -> str:
            del deadline_s
            calls.append((request_id, approved))
            return "approved" if approved else "denied"

    facade = _attached_facade(state, _Client())
    assert facade.pending_gates is not None
    assert [g.request_id for g in facade.pending_gates] == ["r1", "r2"]

    # Non-head answer routes straight to client.
    assert await facade.answer_gate("r2", approved=True) == "approved"
    assert calls == [("r2", True)]

    # Retry-settled on non-head gate: OwnerAckTimeout fires after owner already
    # dropped r2 from pending_gates while r1 stayed head!
    class _TimeoutThenSettledClient:
        connected = True

        async def approval_answer(
            self, request_id: str, approved: bool, *, deadline_s: float | None = None
        ) -> str:
            del approved, deadline_s
            assert facade._frontend_store is not None
            facade._frontend_store.mutate(
                pending_gate=g1,
                pending_gates=[g1],
                pending_gates_total=1,
            )
            raise OwnerAckTimeout("lost ack")

    facade._client = _TimeoutThenSettledClient()  # type: ignore[assignment]
    assert await facade.answer_gate("r2", approved=False) == "denied"


@pytest.mark.asyncio
async def test_attached_session_old_owner_fallback_legacy_mirror_and_refusals() -> None:
    from local_operator.mobile.attach_client import OwnerAckTimeout

    # Old owner (pending_gates is None) answers head and rejects unknown id.
    head = PendingGateState.model_validate(_gate_dict("r-old"))
    client = SimpleNamespace(
        connected=True,
        approval_answer=AsyncMock(return_value="approved"),
        ask_answer=AsyncMock(return_value="answered"),
    )
    old_facade = _attached_facade(
        FrontendSessionState(session_id="s1", epoch="e1", pending_gate=head),
        client,
    )
    assert old_facade.pending_gates is None
    assert await old_facade.answer_gate("r-old", approved=True) == "approved"
    with pytest.raises(ValueError, match="no longer pending"):
        await old_facade.answer_gate("r-other", approved=True)

    # Legacy queued-ask mirror fronted while pending_gates == [] remains answerable.
    mirror = PendingGateState(request_id="a-0001.0", kind="ask", title="Pick?", question_index=0)
    mirror_facade = _attached_facade(
        FrontendSessionState(
            session_id="s1",
            epoch="e1",
            pending_gate=mirror,
            pending_gates=[],
            pending_gates_total=0,
        ),
        client,
    )
    assert await mirror_facade.answer_gate("a-0001.0", value="yes", question_index=0) == "answered"

    # ApprovalDetailReviewRequired & OperatorAuthorityRequired on retry never turn
    # into a settled receipt.
    g1 = PendingGateState.model_validate(_gate_dict("r1"))
    g2 = PendingGateState.model_validate(_gate_dict("r2", title=COMMUNITY_POST_GATE))
    for exc_cls in (ApprovalDetailReviewRequired, OperatorAuthorityRequired):
        attempts = {"n": 0}

        async def _flaky(
            request_id: str,
            approved: bool,
            *,
            deadline_s: float | None = None,
            _cls: type[Exception] = exc_cls,
            _attempts: dict[str, int] = attempts,
        ) -> str:
            del request_id, approved, deadline_s
            _attempts["n"] += 1
            if _attempts["n"] == 1:
                raise OwnerAckTimeout("first ack lost")
            raise _cls()

        refusal_facade = _attached_facade(
            FrontendSessionState(
                session_id="s1",
                epoch="e1",
                pending_gate=g1,
                pending_gates=[g1, g2],
                pending_gates_total=2,
            ),
            SimpleNamespace(connected=True, approval_answer=_flaky),
        )
        with pytest.raises(exc_cls):
            await refusal_facade.answer_gate("r2", approved=True)


@pytest.mark.asyncio
async def test_attached_session_minimal_store_double_without_pending_gates() -> None:
    """Minimal store doubles exposing only ``pending_gate`` still answer via ``answer_gate``."""

    class _MinimalStore:
        def __init__(self, gate: PendingGateState | None) -> None:
            self.gate = gate

        @property
        def pending_gate(self) -> PendingGateState | None:
            return self.gate

    gate = PendingGateState.model_validate(_gate_dict("r-minimal"))
    client = SimpleNamespace(
        connected=True,
        approval_answer=AsyncMock(return_value="approved"),
    )
    facade = AttachedSession.__new__(AttachedSession)
    facade._frontend_store = _MinimalStore(gate)  # type: ignore[assignment]
    facade._client = client  # type: ignore[assignment]

    assert facade.pending_gates is None
    assert await facade.answer_gate("r-minimal", approved=True) == "approved"
    client.approval_answer.assert_awaited_once()
    with pytest.raises(ValueError, match="no longer pending"):
        await facade.answer_gate("r-other", approved=True)


def test_attached_pending_request_roundtrips_new_descriptors() -> None:
    gate = PendingGateState.model_validate(
        stamp_gate_payload(
            approval_pending_request(
                "r9",
                GOOGLE_WORKSPACE_CONSENT_GATE,
                "Scopes disclosure",
                bridge_latched=True,
                bridge_notice="Bridge warning",
            )
        )
    )
    rebuilt = _pending_request(gate)
    assert rebuilt is not None
    assert rebuilt.person_only is True
    assert rebuilt.plain_text_detail is True
    assert rebuilt.detail_review_required is True
    assert rebuilt.bridge_notice == "Bridge warning"

    # Legacy duck-typed state without new attributes defaults cleanly.
    legacy = SimpleNamespace(
        request_id="r0",
        kind="approval",
        title="bash",
        detail="ls",
        options=[],
        secret=False,
        question_index=0,
        question_total=1,
    )
    rebuilt_legacy = _pending_request(legacy)
    assert rebuilt_legacy is not None
    assert rebuilt_legacy.person_only is False
    assert rebuilt_legacy.plain_text_detail is False
    assert rebuilt_legacy.detail_review_required is False
    assert rebuilt_legacy.bridge_notice == ""


# ---------------------------------------------------------------------------
# 6. TuiSessionHandle & RuntimeServer.set_pending publisher parity
# ---------------------------------------------------------------------------


def test_tui_session_handle_stamps_descriptors_and_publishes_pending_gates() -> None:
    store = FrontendStateStore(FrontendSessionState(session_id="s-tui", epoch="e-tui"))
    session = SimpleNamespace(
        session_id="s-tui",
        _frontend_state_store=store,
        bridge_latched=True,
        bridge_taint_latch=SimpleNamespace(kind="team_bridge"),
    )
    app = SimpleNamespace(
        _approval_policy_view=lambda: SimpleNamespace(mode="ask", provenance="session"),
        _approvals_default_auto=True,
    )
    handle = TuiSessionHandle.__new__(TuiSessionHandle)
    handle._app = app  # type: ignore[assignment]
    handle._session = lambda: session  # type: ignore[method-assign]
    handle._projection = SessionProjection(session_id="s-tui", pid=0)
    handle._fold = ProjectionFold(handle._projection, queued_engine=True)

    # Latched account profile save carries inherent person_only=True + bridge_notice.
    card = SimpleNamespace(
        tool_name=ACCOUNT_PROFILE_GATE,
        description="agent: coder\nchange: tools",
        taint_raised=False,
        bridge_latched=True,
    )
    handle._project_approval(card, "req-prof")
    assert store.pending_gates is not None and len(store.pending_gates) == 1
    assert store.state.pending_gates_total == 1
    row = store.pending_gates[0]
    assert row.request_id == "req-prof"
    assert row.person_only is True
    assert row.bridge_latched is True
    assert row.bridge_notice != ""
    assert row.detail.startswith(f"{row.bridge_notice}\n")
    assert row.approval_mode == "ask"
    assert row.approval_provenance == "session"
    assert row.approval_global_mode == "auto"

    # Latched ordinary tool carries inherent person_only=False + bridge_latched=True.
    bash_card = SimpleNamespace(
        tool_name="bash",
        description="run: pwd",
        taint_raised=True,
        bridge_latched=True,
    )
    handle._project_approval(bash_card, "req-bash")
    assert store.pending_gates is not None and len(store.pending_gates) == 1
    bash_row = store.pending_gates[0]
    assert bash_row.person_only is False
    assert bash_row.bridge_latched is True
    assert bash_row.bridge_notice != ""

    # Clearing when a queued ask is mirrored leaves pending_gates == [].
    handle._fold.set_asks(
        [
            {
                "ask_id": "a-0099",
                "status": "open",
                "questions": [{"id": "q1", "question": "Continue?", "options": []}],
            }
        ],
        1,
    )
    handle._publish_pending_gate(None)
    assert store.pending_gate is not None and store.pending_gate.request_id == "a-0099.0"
    assert store.pending_gates == ()
    assert store.state.pending_gates_total == 0

    # Live blocking ask picker (non-mirror id) IS included in pending_gates.
    live_ask = PendingRequest(request_id="deadbeef12345678", kind="ask", title="Live picker?")
    handle._publish_pending_gate(live_ask)
    assert store.pending_gates is not None and len(store.pending_gates) == 1
    assert store.pending_gates[0].request_id == "deadbeef12345678"
    assert store.state.pending_gates_total == 1


def test_runtime_server_set_pending_publishes_pending_gates_and_descriptors() -> None:
    store = FrontendStateStore(FrontendSessionState(session_id="s-srv", epoch="e-srv"))
    handle = SimpleNamespace(
        _frontend=store,
        _notifiable_session_name=lambda: "Server Session",
    )
    fold = ProjectionFold(SessionProjection(session_id="s-srv", pid=0))
    server = RuntimeServer.__new__(RuntimeServer)
    server._handle = handle  # type: ignore[assignment]
    server._ensure_projection_sink = lambda: fold  # type: ignore[method-assign]
    server._schedule_push = lambda: None  # type: ignore[method-assign]

    # Raw PendingRequest still gets canonical descriptors stamped on publish.
    server.set_pending(
        PendingRequest(
            request_id="r-music",
            kind="approval",
            title=MUSIC_UPLOAD_GATE,
            detail="Clip upload terms",
        )
    )
    assert store.pending_gates is not None and len(store.pending_gates) == 1
    row = store.pending_gates[0]
    assert row.request_id == "r-music"
    assert row.session_name == "Server Session"
    assert row.person_only is False
    assert row.plain_text_detail is True
    assert row.detail_review_required is True
    assert store.state.pending_gates_total == 1

    # Clearing publishes empty list, not None.
    server.set_pending(None)
    assert store.pending_gate is None
    assert store.pending_gates == ()
    assert store.state.pending_gates_total == 0


@pytest.mark.asyncio
async def test_real_socket_multi_gate_queue_and_non_head_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real-path proof: ServingSessionHandle -> RuntimeServer -> AttachedSession over loopback."""
    from local_operator.harness.approval import (
        mint_operator_cap,
        remember_operator_cap,
        reset_operator_caps_for_tests,
    )
    from local_operator.session.runtime import registry
    from local_operator.session.transcript import Transcript
    from tests.unit.session.runtime.test_serving import FakeSession

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    cap = mint_operator_cap()
    session = FakeSession()
    session.session_id = "s-live-q"
    session_dir = tmp_path / "sessions" / session.session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    session.transcript = Transcript(session_dir)
    store = FrontendStateStore(
        FrontendSessionState(session_id=session.session_id, epoch="e-live-q")
    )
    setattr(session, "_frontend_state_store", store)
    setattr(session, "subscribe_frontend", lambda on_update, **_kwargs: store.subscribe(on_update))
    setattr(session, "bridge_latched", True)
    handle = ServingSessionHandle(
        session,
        asyncio.get_running_loop(),
        cwd=str(tmp_path),
        auto_approve=False,
        config_dir=tmp_path,
    )
    server = RuntimeServer(
        handle,
        kind="daemon",
        projection_sink=handle._fold,
        operator_cap=cap,
    )
    server.start()
    remote: AttachedSession | None = None
    gate1_task: asyncio.Task[bool] | None = None
    gate2_task: asyncio.Task[bool] | None = None
    try:
        record = None
        for _ in range(100):
            found = registry.scan(tmp_path)
            if found and found[0][1] == "live":
                record = found[0][0]
                break
            await asyncio.sleep(0.02)
        assert record is not None
        remember_operator_cap(record.pid, cap)

        async def _never_take_over(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("unexpected takeover")

        remote = await AttachedSession.connect(
            record,
            session.session_id,
            config_dir=tmp_path,
            takeover_factory=_never_take_over,
        )
        # Fresh live owner immediately advertises pending_gates capability as empty tuple.
        assert remote.pending_gates == ()
        assert remote.frontend_state.pending_gates_total == 0

        gate1_task = asyncio.create_task(
            handle._approval_gate(ACCOUNT_PROFILE_GATE, "agent: coder\nchange: description")
        )
        gate2_task = asyncio.create_task(
            handle._approval_gate("bash", "run: ls", taint_raised=True, bridge_latched=True)
        )
        for _ in range(100):
            gates = remote.pending_gates
            if gates is not None and len(gates) == 2:
                break
            await asyncio.sleep(0.02)
        gates = remote.pending_gates
        assert gates is not None and len(gates) == 2
        g1, g2 = gates
        assert remote.pending_gate is not None
        assert remote.pending_gate.request_id == g1.request_id
        # g1: account profile save under bridge latch keeps inherent
        # person_only=True + bridge_notice
        assert g1.title == ACCOUNT_PROFILE_GATE
        assert g1.person_only is True
        assert g1.bridge_latched is True
        assert g1.bridge_notice != ""
        assert g1.detail.startswith(f"{g1.bridge_notice}\n")
        assert g1.detail.endswith("agent: coder\nchange: description")
        # g2: ordinary tool under bridge latch keeps inherent
        # person_only=False + bridge_latched=True
        assert g2.title == "bash"
        assert g2.person_only is False
        assert g2.bridge_latched is True
        assert g2.bridge_notice != ""

        # Answer NON-HEAD gate g2 first over the real socket!
        receipt2 = await remote.answer_gate(g2.request_id, approved=True)
        assert receipt2 == "approved"
        assert await asyncio.wait_for(gate2_task, timeout=5) is True
        assert not gate1_task.done()

        for _ in range(100):
            gates = remote.pending_gates
            if gates is not None and len(gates) == 1:
                break
            await asyncio.sleep(0.02)
        assert remote.pending_gates is not None
        assert [g.request_id for g in remote.pending_gates] == [g1.request_id]
        assert remote.pending_gate is not None
        assert remote.pending_gate.request_id == g1.request_id

        # Now answer head gate g1.
        receipt1 = await remote.answer_gate(g1.request_id, approved=False)
        assert receipt1 == "denied"
        assert await asyncio.wait_for(gate1_task, timeout=5) is False

        for _ in range(100):
            if remote.pending_gates == ():
                break
            await asyncio.sleep(0.02)
        assert remote.pending_gates == ()
        assert remote.pending_gate is None
    finally:
        for task in (gate1_task, gate2_task):
            if task is not None and not task.done():
                task.cancel()
        if remote is not None:
            await remote.dispose()
        server.close()
        await handle.dispose()
        reset_operator_caps_for_tests()
