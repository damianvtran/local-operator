"""Attach frames must fit the control socket, however busy the session is.

The runtime's reader drops any line past ``server._MAX_LINE_BYTES`` (1 MiB),
and a job's retained trajectory is bounded in COUNT (``TRAJECTORY_CAP`` = 500
events) but not in BYTES — each event holds a whole tool result. Ten children
at the cap serialize to ~3.1 MB, so before trajectories were taken out of the
snapshot the first frame of a busy session could not be sent at all and the
session simply could not be attached to: 12 of 17 sessions on the reference
machine failed exactly this way.

These are hard size assertions rather than "it worked" assertions, because the
failure they guard is silent. For a ``frontend_update`` a dropped line leaves
that reader short one delta and nothing says so. For the canonical
``frontend_sync`` it is not a dropped line at all: that family bypasses the
relay fit pass (``server._enqueue_client_frame`` routes only
``frontend_update``/``event`` through it), so an oversized one is answered with
an ``error`` frame and then a disconnect at ERROR, with no re-send — and the
connect-time PUSH form leaves the client refusing every delta as a sequence gap
and going cold. Either way nobody gets a usable terminal.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import logging
import random
import re
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Coroutine, Sequence, cast

import pytest

from local_operator.harness.jobs import AsyncJob
from local_operator.harness.types import (
    AgentStartEvent,
    ImageContent,
    ModelSpec,
    TextContent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolResult,
    Usage,
)
from local_operator.media import sniff_image
from local_operator.mobile.attach_client import (
    _FRAME_ENCODING_SLACK_BYTES,
    _MIN_VIABLE_IMAGE_BUDGET_BYTES,
    _READ_LIMIT_BYTES,
    AttachClient,
    OversizedRequest,
    _frame_overhead_bytes,
    _megabytes,
    _RefitReport,
    _text_is_the_bulk_refusal,
)
from local_operator.mobile.types import SessionProjection, SubagentRow
from local_operator.session.attached import AttachedSession
from local_operator.session.attention import (
    REASON_WIRE_CHARS,
    AttentionStore,
    provisional_anchor,
)
from local_operator.session.frontend_state import (
    _DERIVED_STATE_LABELS,
    _MODEL_CATALOGUE_LINE_LIMIT,
    _SHAREABLE_STATE_FIELDS,
    LIVE_EVENT_BLOCK_ELIDED_PLACEHOLDER,
    LIVE_EVENT_END_ROWS_MAX,
    LIVE_EVENT_TEXT_FLOOR_CHARS,
    LIVE_EVENT_TEXT_FRAME_BUDGET_CHARS,
    MODEL_CATALOGUE_FLOOR_ROWS,
    SPEND_CHANNEL_ROW_CAP,
    USAGE_COMPONENT_CAP,
    FrontendModelSpec,
    FrontendSessionState,
    FrontendSpendChannels,
    FrontendStateStore,
    FrontendSync,
    FrontendUpdate,
    FrontendUsage,
    JobState,
    McpServerState,
    PendingAskState,
    PendingGateState,
    TodoItemState,
    TodoPhaseState,
    _bound_goal_record_in_place,
    _folded_components,
    _released_row,
    _usage_with_decode_window,
    _with_lineage,
    filter_update_trajectories,
    oversized_frame_report,
    sync_wire_payload,
)
from local_operator.session.goal import GOAL_HISTORY_MAX, GOAL_HISTORY_TEXT_CHARS
from local_operator.session.goal_loop import (
    LOOP_GOAL_CHARS,
    LOOP_REASON_CHARS,
    MAX_LOOP_ITERATIONS,
)
from local_operator.session.history_window import DisplayHistoryWindow
from local_operator.session.runtime import registry
from local_operator.session.runtime.server import (
    _MAX_LINE_BYTES,
    _SWITCH_SLASH_COMMANDS,
    RuntimeServer,
    fit_frame_for_wire,
)
from local_operator.session.runtime.serving import SETTINGS_RESULT_MESSAGE_CHARS
from local_operator.tui.costs import job_cost
from tests.unit.session.runtime.test_server import FakeHandle


#: A populated ``spend_channels`` the size a busy session produces: one row per
#: serving identity plus one per metered channel, with the LAST row deliberately
#: left unstated so the grouping's knowledge rule is exercised by the same
#: fixture the cap test uses. The additive ``breakdown``/``vocabulary`` sections
#: (design §4/§5) ride it too, derived from the same rows a producer would have
#: folded into them — the frame arms must measure the whole object, not a
#: v1-shaped subset the next producer change would silently outgrow.
def _busy_spend_channels(row_count: int = 40) -> FrontendSpendChannels:
    rows = [
        {
            "channel": "inference" if index % 2 == 0 else "search",
            "provider": f"provider-{index}",
            "model": f"model-{index:02d}",
            "label": f"provider-{index}/model-{index:02d}",
            "units": float(index + 1),
            "unit": "calls" if index % 2 == 0 else "searches",
            "amount_micro": None if index == row_count - 1 else (index + 1) * 1_000,
            "knowledge": "exact" if index != row_count - 1 else "unknown",
            "basis": ["not_tracked"] if index % 2 == 0 else ["estimated"],
            "price_versions": [] if index % 2 == 0 else ["client-search-table-2026-09"],
        }
        for index in range(row_count)
    ]
    channel_micro = {
        channel: sum(
            row["amount_micro"]
            for row in rows
            if row["channel"] == channel and row["amount_micro"] is not None
        )
        for channel in ("inference", "search")
    }
    total_micro = sum(channel_micro.values())
    return FrontendSpendChannels.model_validate(
        {
            "version": 1,
            "tracked": True,
            "total_micro": total_micro,
            "knowledge": "partial",
            "by_basis": {
                "billed": 0,
                "subscription_api_equivalent": 0,
                "estimated": channel_micro["search"],
                "not_tracked_micro": channel_micro["inference"],
                "not_tracked_calls": 1,
            },
            "by_funding": {
                "api_key": channel_micro["search"],
                "not_tracked": channel_micro["inference"],
            },
            "tools": {"amount_micro": channel_micro["search"], "knowledge": "partial"},
            "rows": rows,
            "children": {"total_micro": 0, "knowledge": "exact"},
            # The breakdown reconciles to the same ``total_micro`` the rows
            # state (no children: no subagents entry), and the vocabulary
            # covers exactly the ids and bases the object carries.
            "breakdown": {
                "by_agent": [
                    {
                        "id": "parent",
                        "label": "Parent agent",
                        "amount_micro": total_micro,
                        "knowledge": "partial",
                        "unstated_records": 1,
                        "bases": ["estimated", "not_tracked"],
                    }
                ],
                "by_source": [
                    {
                        "id": "inference",
                        "label": "Inference",
                        "amount_micro": channel_micro["inference"],
                        "knowledge": "exact",
                        "unstated_records": 0,
                        "bases": ["not_tracked"],
                    },
                    {
                        "id": "search",
                        "label": "Search",
                        "amount_micro": channel_micro["search"],
                        "knowledge": "partial",
                        "unstated_records": 1,
                        "bases": ["estimated"],
                    },
                ],
            },
            "vocabulary": {
                "channels": {
                    "inference": {"label": "Inference"},
                    "search": {"label": "Search"},
                },
                "bases": {
                    "estimated": {
                        "label": "estimated",
                        "source_class": "paygo",
                        "marker": "estimated",
                    },
                    "not_tracked": {
                        "label": "not tracked",
                        "source_class": "unknown",
                        "marker": "not tracked",
                    },
                },
            },
        }
    )


#: The settled stamp the released arm builds its rows with. Any value in the
#: past works (`_released_predicate` is never consulted on this path — the arm
#: projects the rows directly); it is a named constant only so the arm reads as
#: "a settled child" rather than as a magic float.
_RELEASED_ARM_SETTLED_AT = 1_700_000_000.0

#: The excess over the socket line the released arm already carries at the
#: guard's own 200-row worst case, which is a PRE-EXISTING property of that
#: fixture and not of the release path. Measured on this head: the released
#: projection and the same roster projected by the production builder
#: (`JobState.from_job` + `_with_lineage`) both serialize to 1,050,626 B, so
#: releasedness adds NOTHING; the excess is that `_jobs` hand-builds its rows
#: with `direct_cost`/`direct_cost_knowledge` unset while every row the
#: production builder emits carries a float and a token (~17 B/row = 3,400 B
#: across the roster), against 1,208 B of residual catalogue travel. Charging
#: ONLY those two fields on the fixture's own rows measures 1,050,600 B.
#:
#: It bounds the arm rather than blessing the state: making the fixture charge
#: its accounting turns the MEMBER arm red too, and paying for the difference is
#: a ceiling decision (which bytes give way), not an elision one. Re-derive both
#: figures before moving this — the arm's assertion message prints the total.
#:
#: "Bounds" here means a ZERO-SLACK EQUALITY on today's numbers, not headroom to
#: spend (QA round 3, Q7): raising this constant to clear a red IS the ceiling
#: decision above, not a way to make the guard pass — report the byte.
#:
#: RAISED BY 95 B for the judged-goal record, from 2,050 to 2,145, and that is
#: the whole of this feature's ceiling spend. MEASURED on this head by
#: serializing the arm's own frame twice — once as the new fixture leaves it and
#: once with the four goal keys removed from the snapshot — with the second
#: reading 1,050,626 B, the exact figure this comment already documented for
#: today's head. So the delta is 95 B and it is ADDITIVE here: the released arm's
#: catalogue is already pinned at ``MODEL_CATALOGUE_FLOOR_ROWS`` (the frame is
#: over the line even at the floor), so nothing else can absorb the bytes. On the
#: member arm, where the catalogue still has rows to give, the same 95 B is spent
#: by the residual budget instead.
#:
#: The 95 B is the record's KEY SKELETON at the guard's worst case, and the
#: breakdown is the whole of it: ``goal_status`` 23 B ("done") + ``goal_judge``
#: 20 B (yielded to null) + ``goal_history`` 20 B (yielded to the empty list) +
#: ``goal_history_truncated`` 32 B (set, so the empty list cannot read as "no
#: completed goals"). Nothing here is padding: the four keys serialize on every
#: frame because this model dumps every field (no ``exclude_defaults`` anywhere
#: in ``sync_wire_payload``), and an ordinary session with no settled goal pays
#: 92 B of the same skeleton at its defaults.
#:
#: What the bound deliberately does NOT pay for is the record's PAYLOAD on a full
#: frame. Keeping the judge's four keys with its reason clipped to 200 characters
#: measured 362 B in total — 287 B of it the judge — to render one tooltip line on
#: a frame that already has none to give, which is why
#: ``_bound_goal_record_in_place`` yields the whole payload rather than a clipped
#: share of it. A plan drafted before the code quoted +74 B for this spend; the
#: measured skeleton is 95 B because the ``goal_judge`` KEY itself costs 20 B and
#: cannot be dropped while the field exists on the model. The measured frame is
#: the authority; raise this number only with a fresh measurement.
#:
#: RAISED BY 16 B for §14's ``notify`` (origin-aware notifications), from 2,145
#: to 2,161, and that is the whole of this feature's ceiling spend. MEASURED
#: by serializing the arm's own frame twice — once as the shipped fixture
#: leaves it, and once with ``notify`` dropped from the attention state — with
#: the second reading exactly the total this comment's 2,145 already stood for
#: (1,048,576 + 2,145). So the delta is 16 B and it is ADDITIVE here: the
#: released arm's catalogue is already pinned at
#: ``MODEL_CATALOGUE_FLOOR_ROWS`` (the frame is over the line even at the
#: floor), so nothing else can absorb the bytes.
#:
#: The 16 B is the serialized key in full — ``"notify": true`` and the
#: separator that leaves with it — a fixed-width bool that cannot grow with the
#: session (``true``/``false`` differ by one byte; nothing else rides the
#: field). Its size-policy review is the comment on the key-set assertion
#: above.
#:
#: RAISED BY 16 B for slice 4's monitors snapshot key (design §12), from 2,161
#: to 2,177, and that is the whole of that slice's spend on this arm. MEASURED
#: on this head by the arm's own arithmetic rather than restated: the released
#: frame serialized at 1,050,732 B — 21 B UNDER the 1,048,576 + 2,177 this
#: constant reserves, because the fixture below pays TWO charges out of one
#: free-text pool (origin/main's 127 B title-filler charge AND the effort
#: field's 323 B goal-filler charge), so this head's worst case sits below the
#: line origin/main's fixture reached exactly. The CONSTANT is unchanged: 2,177
#: is the reserved excess and the assertion below is a CEILING, so the 21 B is
#: headroom against the next field that legitimately needs it, not a licence
#: to spend it. The 16 B is the serialized key in full — ``"monitors": []`` and
#: the separator that leaves with it — a fixed-width EMPTY list: the
#: charged-list treatment is the ``populated`` entry's, and nothing about it
#: grows with the session. It is ADDITIVE here for the same reason as
#: ``notify``: the released arm's catalogue is already pinned at
#: ``MODEL_CATALOGUE_FLOOR_ROWS``, so nothing else can absorb the bytes.
_RELEASED_ARM_PRE_EXISTING_EXCESS_BYTES = 2_177

#: No comms node: these released children have no lineage, which is the smaller
#: of the two shapes `_with_lineage` can produce and the only one this arm needs
#: — only the released projection's byte cost is under test here.
_NO_LINEAGE = SimpleNamespace(node=lambda _job_id: None)

#: A tool result big enough to be realistic. The point of the cap is that ONE
#: event carries an unbounded payload, so a small filler would test the row
#: count rather than the thing that overflows.
_RESULT_CHARS = 400

#: One payload object per shape, shared BY VALUE across fixture rows.
#:
#: These are immutable ``str``, so a shared leaf aliases no state: every event
#: dict, result dict, content list and block dict is still built per row. That
#: is what makes the sharing safe here — nothing in this file asserts on
#: identity (``grep -c 'id('`` is 0, and the only ``is`` comparisons are
#: ``is None`` on unrelated fields), so no test can distinguish two equal
#: strings from one. The production boundary rebinds rather than mutates any
#: payload leaf (``frontend_state._bound_live_result_in_place`` assigns and
#: rebinds), which a ``str`` cannot be edited through in any case.
#:
#: Rebuilding them per row instead cost ~1.47 MB per event — 882 MB across the
#: 600-event heavy seed, and ~1.5 GB across the 1,000-event all-fields guard —
#: retained by whichever xdist worker draws these tests, for no assertion.
#:
#: Keep them ``str`` and keep them constant. A case that needs a different
#: width must build its own string locally; ``_payload_event``/``_payload_jobs``
#: stay parameterised precisely because their callers pass six different widths.
_IMAGE_B64 = "A" * 1_400_000
_DETAILS_BLOB = "D" * 50_000
_SEED_TEXT = "R" * 20_000
_ALL_FIELDS_TEXT = "e" * 60_000
_RESULT_TEXT = "x" * _RESULT_CHARS


def _catalogue_row(index: int) -> dict[str, Any]:
    """One catalogue row exactly as ``refresh_model_catalogue`` builds it.

    Every key that method emits, with values the length real ones have
    (aggregator selectors are long: ``anthropic/claude-sonnet-4.5``). A row
    trimmed to the three interesting keys serializes at a quarter of the real
    weight, which is how this guard previously certified a frame that could not
    actually be sent.
    """
    return {
        "provider": "openrouter",
        "model_id": f"anthropic/claude-model-variant-{index}",
        "label": f"Claude Model Variant {index}",
        "context_window": 200_000,
        "default_context_window": 200_000,
        "max_context_window": 1_000_000,
        "input_price": 3.0,
        "output_price": 15.0,
        "connected": True,
        "aggregated": True,
        "routed": False,
    }


def _goal_history_row(index: int) -> dict[str, Any]:
    """One settled goal at the WIDEST shape the record can hold.

    Built from the record's own bounds rather than from numbers typed here, so a
    later change to ``GOAL_HISTORY_TEXT_CHARS`` or to the reason clip moves this
    fixture with it: the point of the row is that the entry cap alone does not
    bound the frame, and a row authored at a comfortable width would prove
    nothing about the bound that does.
    """
    return {
        "id": f"{index:032x}",
        "text": "g" * GOAL_HISTORY_TEXT_CHARS,
        "status": "done",
        "created_at": "2026-09-22T00:00:00Z",
        "settled_at": "2026-09-22T00:00:01Z",
        "reason": "r" * LOOP_REASON_CHARS,
    }


def _event(index: int) -> dict[str, Any]:
    return {
        "type": "tool_execution_end",
        "generation": 1,
        "tool_call_id": f"call_{index:06d}",
        "tool_name": "bash",
        "intent": "Checking something moderately descriptive here",
        "result": {"content": [{"type": "text", "text": _RESULT_TEXT}]},
        "_traj_seq": index,
    }


def _row_only_event(index: int) -> dict[str, Any]:
    """A retained trajectory row with no payload: it counts, and costs nothing.

    The attach frame never carries a trajectory row's CONTENT -- the dump omits
    the window and ``sync_wire_payload`` strips it again -- only the row COUNT
    (``trajectory_length``). A fixture that needs a deep roster's *count* (the
    all-year guard's 200 x 500) therefore pays for 100,000 full ``_event``
    payloads it never measures, frozen and thawed once per store it builds.
    That was a large share of the ~30 min the all-year guard spent on CI shard
    0 (2026-11-19). ``test_the_all_year_fixture_compaction_is_wire_identical``
    pins that this row and ``_event`` produce the same frame byte-for-byte, so
    a future wire field derived from row content fails there instead of
    letting the guard certify a lighter roster.
    """
    return {"type": "tool_execution_end", "_traj_seq": index}


def _jobs(
    count: int,
    rows: int,
    *,
    start: int = 0,
    event: Callable[[int], dict[str, Any]] = _event,
) -> list[JobState]:
    return [
        JobState(
            id=f"job{index}",
            type="task",
            label=f"child {index}",
            status="running",
            trajectory=[event(row) for row in range(start, start + rows)],
        )
        for index in range(count)
    ]


def _compact_receipts(receipts: list[Usage], *, children: int) -> list[Usage]:
    """The same wire fold from a few receipts instead of ``len(receipts)``.

    ``_folded_components`` is a LEFT fold over each serving identity, so folding
    ``[fold(receipts[:-k]), *receipts[-k:]]`` repeats exactly the float
    additions folding the whole list does: the folded row (token sums AND the
    summed ``usd_cost`` repr) is byte-identical. What the fixture stops paying
    for is ~80,000 ``Usage`` objects copied through every store the all-year
    guard builds -- the cost that stalled CI shard 0 (2026-11-19, job
    135411289526, ``[None-priced]`` still running at the 240 s stall timer).

    ``k`` is DERIVED, not picked: enough unfolded receipts that, with the wire
    fold deleted, ``children`` rows of them alone exceed the socket line. The
    frame's residual consumers (the model catalogue, the diagnostic receipt
    tail) shrink to absorb a smaller excess, so a token ``k`` such as 1 lets a
    fold-less wire pass the guard (measured: k=1 passed ``[None-none]`` with
    the fold mutated out). Sized off the line itself, no residual can hide it.
    """
    receipt_bytes = len(json.dumps(receipts[-1].model_dump(mode="json")))
    unfolded = min(len(receipts), _MAX_LINE_BYTES // (children * receipt_bytes) + 1)
    head, tail = receipts[:-unfolded], receipts[-unfolded:]
    return [*_folded_components(head), *tail]


def _line_bytes(frame: dict[str, Any]) -> int:
    """Exactly what the socket writes: one JSON line plus its delimiter."""
    return len(json.dumps(frame).encode()) + 1


async def _record(root: Path):  # noqa: ANN202
    for _ in range(100):
        rows = registry.scan(root)
        if rows and rows[0][1] == "live":
            return rows[0][0]
        await asyncio.sleep(0.02)
    raise AssertionError("record did not publish")


async def _never():
    raise AssertionError("takeover was not expected")


async def _dial_daemon(record):  # noqa: ANN001, ANN202
    """Open + auth a DAEMON connection: the client that RENDERS a projection.

    WHY THIS FILE DIALS ONE. A full-TUI attach no longer receives a projection at
    all — its welcome is the identity-only ``welcome`` frame
    (``RuntimeServer._slim_welcome_frame``) — so a welcome-size case driven
    through ``AttachedSession.connect`` would be asserting about a payload the
    operator's terminal never gets. The daemon is the client that does render one,
    and it is the one the ceiling's substitution exists for.

    The reader's limit is the ceiling's own: past it, ``readline`` raises exactly
    as the daemon's control reader does, so an unfitted frame cannot pass here by
    being read anyway.
    """
    reader, writer = await asyncio.open_connection(
        "127.0.0.1", record.control_port, limit=_MAX_LINE_BYTES + 1
    )
    writer.write(json.dumps({"key": record.control_key}).encode() + b"\n")
    await writer.drain()
    return reader, writer


def test_ten_jobs_at_the_cap_overflow_the_line_limit_without_the_fix() -> None:
    """The regression this guards is real, not hypothetical.

    Asserting the UNFIXED size keeps the other tests meaningful: if a future
    change made trajectories small enough to fit anyway, the fix's own tests
    would pass for the wrong reason and this one would fail loudly instead.
    """
    store = FrontendStateStore(
        FrontendSessionState(session_id="s1", epoch="e1", jobs=_jobs(10, 500))
    )
    subscription = store.subscribe(lambda _update: None)
    naive = _line_bytes({"op": "frontend_sync", "data": subscription.sync.model_dump(mode="json")})
    assert naive > _MAX_LINE_BYTES, (
        "the fixture no longer reproduces the oversized frame; "
        f"{naive} bytes is under the {_MAX_LINE_BYTES} limit"
    )


def test_sync_for_ten_jobs_at_the_cap_fits_the_line_limit() -> None:
    store = FrontendStateStore(
        FrontendSessionState(session_id="s1", epoch="e1", jobs=_jobs(10, 500))
    )
    subscription = store.subscribe(lambda _update: None)
    frame = {"op": "frontend_sync", "data": sync_wire_payload(subscription.sync)}
    assert _line_bytes(frame) < _MAX_LINE_BYTES

    jobs = frame["data"]["snapshot"]["jobs"]
    assert len(jobs) == 10
    # The rows are gone but the COUNT survives, which is what lets the viewer
    # say "loading 500 events" instead of rendering the child as empty.
    assert all(job["trajectory"] == [] for job in jobs)
    assert [job["trajectory_length"] for job in jobs] == [500] * 10


def test_delta_burst_across_unwatched_jobs_fits_the_line_limit() -> None:
    """The snapshot is only half the budget; a mid-turn burst is the other.

    Ten children each appending 200 events in one tick overflows the limit as
    surely as the snapshot did, and a viewer reading ONE child's page must not
    pay for the other nine.
    """
    store = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="e1", jobs=_jobs(10, 0)))
    store.subscribe(lambda _update: None)
    update = store.mutate(jobs=_jobs(10, 200))
    assert update is not None
    payload = update.model_dump(mode="json")

    unfiltered = _line_bytes({"op": "frontend_update", "data": payload})
    assert unfiltered > _MAX_LINE_BYTES, "the burst fixture no longer overflows"

    watching_one = filter_update_trajectories(payload, {"job3"}.__contains__)
    assert _line_bytes({"op": "frontend_update", "data": watching_one}) < _MAX_LINE_BYTES
    assert list(watching_one["job_trajectory_appends"]) == ["job3"]

    watching_none = filter_update_trajectories(payload, lambda _job_id: False)
    assert _line_bytes({"op": "frontend_update", "data": watching_none}) < _MAX_LINE_BYTES
    assert watching_none["job_trajectory_appends"] == {}
    # Row counts still ride the roster, so a page opened later knows what to
    # fetch rather than resuming from a hole.
    assert [job["trajectory_length"] for job in watching_none["job_deltas"]["upserted"]] == [
        200
    ] * 10


def test_unfiltered_update_is_returned_unchanged_when_nothing_needs_dropping() -> None:
    """The common delta carries no trajectories and must not pay for a copy."""
    payload = {"epoch": "e1", "sequence": 3, "changes": {"streaming": True}}
    assert filter_update_trajectories(payload, lambda _job_id: False) is payload


# ---------------------------------------------------------------------------
# The CLASS, not the next instance.
#
# Trajectories were the first unbounded per-turn list to overflow this frame.
# ``usage_components`` was the second, and it shipped a release in which the
# reference machine's largest sessions could not be attached to at all. The
# tests below are written against the SHAPE — "an attach frame stays under the
# cap however long the conversation ran and however many children it launched"
# — so a third such field fails CI here rather than in a user's terminal.
# ---------------------------------------------------------------------------


#: The serving identity folding keys on. Both fields must match for two
#: receipts to fold together.
_PROVIDER = "anthropic"
_MODEL_ID = "claude-opus-4-8-20260101"


def _priced_spec() -> ModelSpec:
    """A spec the cost table can price, so receipts actually accrue.

    ``accrue_usage`` only appends to ``usage_components`` when it can put a
    number on the call; an unpriceable model records PARTIAL knowledge and
    appends nothing, which would make the cap assertions below pass trivially.
    """
    return ModelSpec(
        provider="anthropic",
        model_id="claude-opus-4-8-20260101",
        display_name="Opus",
        context_window=1_000_000,
        max_output_tokens=64_000,
    )


def _receipt(index: int) -> Usage:
    """One provider receipt, the size the real ones are.

    Real receipts carry the serving identity and a per-call price, which is
    what makes them ~275 bytes each rather than a handful. A tiny filler would
    test the row count instead of the thing that overflows.
    """
    return Usage(
        input_tokens=12_000 + index,
        output_tokens=800 + index,
        cache_read_tokens=9_000,
        cache_write_tokens=1_200,
        context_tokens=180_000 + index,
        usd_cost=0.0123,
        provider="anthropic",
        model_id="claude-opus-4-8-20260101",
    )


def test_a_long_conversations_receipts_are_capped_at_accumulation() -> None:
    """The list must not grow without bound as turns accumulate.

    Asserted on the STORE rather than on a byte size: the property that makes
    the frame fit is that the list stops growing, and a byte assertion would
    pass for the wrong reason the day a receipt gets smaller.
    """
    store = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="e1"))
    session = SimpleNamespace(effective_model=_priced_spec())
    for index in range(USAGE_COMPONENT_CAP * 3):
        store.accrue_usage(session, _receipt(index))

    components = store.state.usage_components
    assert len(components) == USAGE_COMPONENT_CAP
    # Newest-wins, oldest evicted — the same discipline AsyncJob.trajectory
    # uses. The most recent receipts are the ones a mixed-provider aggregate
    # needs, so keeping the head instead would keep the useless half.
    assert components[-1].input_tokens == 12_000 + (USAGE_COMPONENT_CAP * 3 - 1)


def test_capping_receipts_cannot_move_a_number_the_ui_paints() -> None:
    """The cap is only safe because the painted figures are running totals.

    ``cumulative_parent_cost`` accrues per call and is never re-derived by
    summing ``usage_components``. If that ever changed, this fails and the cap
    has to grow a running aggregate beside the bounded tail.
    """
    store = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="e1"))
    session = SimpleNamespace(effective_model=_priced_spec())
    for index in range(USAGE_COMPONENT_CAP * 2):
        store.accrue_usage(session, _receipt(index))

    state = store.state
    # Every receipt carried a provider-reported price, so the lifetime cost is
    # the full count's worth even though only the tail survives.
    assert len(state.usage_components) == USAGE_COMPONENT_CAP
    assert state.cumulative_parent_cost == pytest.approx(0.0123 * USAGE_COMPONENT_CAP * 2)
    # Occupancy is a LEVEL, not a sum, and comes from the newest receipt.
    assert state.context_tokens == 180_000 + (USAGE_COMPONENT_CAP * 2 - 1)


def test_a_restored_fat_checkpoint_is_capped_on_the_way_in() -> None:
    """Every transcript written before the cap still carries the fat list.

    This is the case the operator's machine is actually in: 4,910 sessions
    whose newest checkpoint holds thousands of receipts. Without capping on
    RESTORE, the first resume of such a session rebuilds the oversized state in
    memory and re-emits exactly the frame that could not be sent.
    """

    class _Transcript:
        def latest_custom(self, _custom_type: str) -> dict[str, Any]:
            fat = FrontendSessionState(
                session_id="s1",
                epoch="old",
                usage_components=[
                    FrontendUsage.model_validate(_receipt(index).model_dump(mode="json"))
                    for index in range(2_685)
                ],
            )
            return {"state": fat.model_dump(mode="json")}

    session = SimpleNamespace(session_id="s1", _transcript=_Transcript())
    store = FrontendStateStore.from_checkpoint(session)

    assert len(store.state.usage_components) == USAGE_COMPONENT_CAP
    frame = {
        "op": "frontend_sync",
        "data": sync_wire_payload(store.subscribe(lambda _u: None).sync),
    }
    assert _line_bytes(frame) < _MAX_LINE_BYTES


#: Every collection-typed field on ``FrontendSessionState``, with the reason it
#: cannot blow the frame. A field NOT in here fails
#: ``test_every_collection_field_is_classified`` the moment it is added, which is
#: what makes the guard cover fields nobody thought to write a fixture for.
#:
#: "bounded" fields are bounded by something that is not conversation length or
#: child count — config, the code, the user's own hand, or an explicit fold.
_BOUNDED_COLLECTION_FIELDS = {
    # One replacement snapshot, never a per-turn receipt/history collection:
    # bounded conversation/token/anchor/kind plus a two-integer SQLite watermark.
    "attention": "latest outcome, one retained human reply and read watermark, not history",
    # At most ONE pending location consent card per session, replaced whole on
    # publish and cleared to None on settle/expiry (broker._prompt_snapshot).
    # Fixed 12-key shape: constant kind/origin/status/prompt literals, two
    # 13-digit ms timestamps, closed precision ("precise"/"approximate") and
    # target_surface ("web"/"mobile"/"desktop") tokens, fixed 23-char
    # request_id ("lr_"+20 hex) and 64-char nonce (token_hex(32)), plus
    # session_id and target_device_id (browserId UUID / install id). Zero
    # free-text query/label strings; cannot grow with conversation length or
    # child count. Marginal _line_bytes cost at widest shape (16-char
    # session_id, 64-char device id) measured at 471 B, paid from filler below.
    "location_prompt": "one fixed-shape pending location card dict, cleared on settle",
    "context_breakdown": "one entry per tool; bounded by the tool inventory",
    # Issue #2014: three short identifiers (speaker / team / role_of_speaker),
    # REBUILT from the session on every refresh rather than appended to. It can
    # therefore neither grow with conversation length nor accumulate across
    # turns, and its size is fixed by the name rules the values come from (a
    # no-space role or team slug), not by what the user typed into the chat.
    "effective_identity": "one speaker/team/role triple, replaced every refresh",
    # The chosen level a fallback is not honouring: five short strings
    # (two level words, two selectors, one sentence), REBUILT from the two model
    # specs on every refresh rather than appended to. It cannot grow with
    # conversation length or child count, and neither selector can be longer
    # than a published model id.
    "effort_displacement": "five short strings, replaced every refresh",
    "child_costs": "one float per job; O(1) bytes each",
    # At most four fixed basis keys, independent of conversation or child count.
    "subagent_basis_micro": "one micro-USD integer per fixed payment basis",
    "subagent_funding_micro": "at most three billed refinements, independent of child count",
    "queued_steering": "drains every turn",
    # Was "explicitly bounded by _fold_live_event", which stopped being true the
    # moment a `tool_execution_end` began RETAINING its row instead of erasing
    # it (so a viewer reconnecting mid-turn can settle a card for work that
    # finished while it was away). The fold self-bounded only because completed
    # calls left nothing behind; with the end retained the field accumulates one
    # full tool result per call and measured 2 MB on a 1 MiB frame. Now bounded
    # at the WIRE like `model_catalogue`: oldest ends evicted past
    # LIVE_EVENT_END_ROWS_MAX, remaining result text clipped to a shared frame
    # budget. Every retained row keeps the identity and outcome a card needs.
    "live_events": "clipped at the wire: end rows capped newest-first, result text budgeted",
    "todos": "the user's own list, written by hand",
    # One entry per call executing AT ONCE, and a call's entry is popped by its
    # own `tool_execution_end` while the whole map is cleared at both ends of
    # the turn. The live population is therefore bounded by the parallel slot
    # count (`max_parallel_tools`, 8 by default) and cannot grow with
    # conversation length, turn count or child count — which is the property
    # this side of the line is for. Its values are `float`s and its keys are
    # call ids, so even a whole turn's worth is a few hundred bytes.
    "live_tool_started_at": "one float per call executing now; popped on end, cleared per turn",
    "wakes": "the user's own schedules",
    # The monitor twin: armed by hand, and the scheduler refuses the ninth arm
    # (``monitors.settings.max_monitors``, 8 by default) — so the list cannot
    # grow with conversation length or child count, which is the property this
    # side of the line is for.
    "monitors": "the user's own watches; per-session cap refuses past max_monitors (8)",
    "mcp_servers": "one row per configured server",
    "slash_capabilities": "one row per SLASH_COMMANDS entry",
    # Was described here as "bounded by the provider", which was not a bound at
    # all: nothing in this process capped it, and a real provider's list is
    # large enough to overflow the socket line on its own. Now bounded at the
    # wire by a RESIDUAL budget, with `model_catalogue_truncated` telling the
    # reader when the list it received is a prefix.
    "model_catalogue": "clipped at the wire to the frame's remaining bytes; truncation flagged",
    # A FIXED four-key mapping (state/run/verdict/reason), REPLACED on every
    # judge transition rather than appended to: a hundred-turn goal and a
    # one-turn goal serialize the same shape. Its one free-text value is clipped
    # where the model's answer enters the state (LOOP_REASON_CHARS, at the
    # parse), and when the frame it would ride is over the line the whole mapping
    # is YIELDED to None by `_bound_goal_record_in_place` — the key skeleton is
    # 20 B and the four keys with a clipped reason are 287 B, for a value the
    # next frame rebuilds. Typed `dict[str, Any] | None` on the model ON PURPOSE,
    # because the annotation is what makes the class guard see it.
    "goal_judge": "fixed four-key judge state; clipped at the parse and yielded at the wire",
    # One startup report from the MCP wiring pass, not an accumulator: it is
    # REPLACED on each wiring round rather than appended to, and its size is a
    # function of how many servers are configured.
    "mcp_startup": "one MCP wiring report; replaced, never appended",
    # A FIXED set of five scalar keys (status/completed/goal/iterations/reason),
    # REPLACED on each publish rather than appended to, so it does not grow with
    # iteration count: a 100-iteration loop and a 1-iteration loop serialize the
    # same shape, only `completed` differs. BOTH free-text values are clipped
    # where they enter the state: the judge's `reason` at LOOP_REASON_CHARS in
    # `_parse_loop_verdict`, and the user's `goal` at LOOP_GOAL_CHARS in
    # `GoalLoop.start`.
    "loop": "five scalar keys, replaced per publish; both free-text values clipped at entry",
    # PR #3697: the latest settings outcome PER KIND. One slot per switch kind
    # (``_SWITCH_SLASH_COMMANDS``: model/effort/fast), OVERWRITTEN by
    # ``ServingSessionHandle._publish_settings_result`` (``per_kind[kind] =
    # result``), never appended — so three entries at most, however many
    # switches a session makes. Each entry is four scalars whose one free-text
    # value is clipped at that publish (SETTINGS_RESULT_MESSAGE_CHARS); the
    # ``populated`` entry below charges all three kinds at that clip.
    "settings_results": "one overwritten slot per switch kind (3); message clipped at publish",
}


def _busy_peer_cycle_display(
    *, output_text: str | None = None, session_id: str = "frame-session", epoch: str = "frame-epoch"
) -> dict[str, Any]:
    """Produce the real HOT_RECORDS cap, each near its UTF-8 record-byte cap.

    Multibyte synthetic child output exposes the difference between the archive
    bound and JSON's escaped wire bytes. No raw incoming/root body is duplicated
    and no hand-built invalid proof is used to make the frame guard look busy.
    """
    from local_operator.harness.peer_cycle_display import (
        HOT_RECORDS,
        MAX_RECORD_BYTES,
        DisplayCycleAccumulator,
    )
    from local_operator.harness.types import (
        Message,
        MessageEndEvent,
        PeerMessageDeliveredEvent,
        ToolCall,
    )

    near_limit = output_text is None
    if output_text is None:
        output_text = "界" * 18_000
    records = []
    for number in range(HOT_RECORDS):
        root = f"frame-root-{number}"
        send = root + ":" + "a" * 32
        quiet = root + ":" + "b" * 32
        fold = DisplayCycleAccumulator(session_id, epoch, lambda text: text)
        fold.observe(
            PeerMessageDeliveredEvent(message_id=f"frame-peer-{number}", body="incoming", sender={})
        )
        fold.observe(
            MessageEndEvent(
                message=Message(
                    id=f"frame-parent-{number}",
                    role="assistant",
                    tool_calls=[ToolCall(id=root, name="eval", arguments={"code": "opaque"})],
                )
            )
        )
        fold.observe(
            ToolExecutionStartEvent(tool_name="eval", tool_call_id=root, args={"code": "opaque"})
        )
        fold.observe(
            ToolExecutionStartEvent(tool_name="send", tool_call_id=send, args={"message": "reply"})
        )
        fold.observe(
            ToolExecutionEndEvent(
                tool_name="send",
                tool_call_id=send,
                is_error=False,
                result=ToolResult(
                    tool_name="send", tool_call_id=send, content=[TextContent(text=output_text)]
                ),
            )
        )
        fold.observe(ToolExecutionStartEvent(tool_name="no_reply", tool_call_id=quiet, args={}))
        fold.observe(
            ToolExecutionEndEvent(
                tool_name="no_reply",
                tool_call_id=quiet,
                is_error=False,
                result=ToolResult(
                    tool_name="no_reply", tool_call_id=quiet, details={"__quiet_turn": True}
                ),
            )
        )
        fold.observe(
            ToolExecutionEndEvent(
                tool_name="eval",
                tool_call_id=root,
                is_error=False,
                result=ToolResult(
                    tool_name="eval", tool_call_id=root, details={"kernel_generation": "opaque"}
                ),
            )
        )
        assert len(fold.records) == 1
        record = fold.records[0]
        record_bytes = len(json.dumps(record, ensure_ascii=False).encode())
        assert record_bytes <= MAX_RECORD_BYTES
        if near_limit:
            assert record_bytes > MAX_RECORD_BYTES - 12_000
        records.append(record)
    return {"refs": [record["id"] for record in records], "records": records}


def test_peer_cycle_hot_proof_is_byte_bounded_on_snapshot_and_delta_without_mutating_source() -> (
    None
):
    from local_operator.session.frontend_state import (
        PEER_CYCLE_DISPLAY_WIRE_BUDGET_BYTES,
    )

    proof = _busy_peer_cycle_display()
    original = json.loads(json.dumps(proof))
    store = FrontendStateStore(
        FrontendSessionState(session_id="frame-session", epoch="frame-epoch")
    )
    update = store.mutate(peer_cycle_display=proof)
    assert update is not None
    marker = {
        "refs": proof["refs"],
        "records": [],
        "status": "metadata_budget",
        "remaining": proof["refs"],
    }
    assert update.changes["peer_cycle_display"] == marker
    assert len(json.dumps(marker).encode()) <= PEER_CYCLE_DISPLAY_WIRE_BUDGET_BYTES
    # Budget exhaustion must never fabricate HARD-refusal IDs: a consumer treats
    # `unavailable` as revocation of a previously validated same-owner graph, so
    # a byte cap that filled that field would silently drop a loaded proof.
    assert "unavailable" not in marker
    assert marker["remaining"] == marker["refs"]
    subscription = store.subscribe(lambda _update: None)
    assert subscription.sync.snapshot.peer_cycle_display == original
    wire = sync_wire_payload(subscription.sync)
    assert wire["snapshot"]["peer_cycle_display"] == marker
    assert subscription.sync.snapshot.peer_cycle_display == original
    assert proof == original
    assert _line_bytes({"op": "frontend_sync", "data": wire}) <= _MAX_LINE_BYTES


def test_small_complete_peer_cycle_hot_proof_is_not_replaced_by_an_unavailable_marker() -> None:
    from local_operator.session.frontend_state import (
        PEER_CYCLE_DISPLAY_WIRE_BUDGET_BYTES,
    )

    proof = _busy_peer_cycle_display(output_text="sent")
    assert len(json.dumps(proof).encode()) <= PEER_CYCLE_DISPLAY_WIRE_BUDGET_BYTES
    store = FrontendStateStore(
        FrontendSessionState(session_id="frame-session", epoch="frame-epoch")
    )
    update = store.mutate(peer_cycle_display=proof)
    assert update is not None
    assert update.changes["peer_cycle_display"] == proof
    wire = sync_wire_payload(store.subscribe(lambda _update: None).sync)
    assert wire["snapshot"]["peer_cycle_display"] == proof


#: Fields that grow with use and are therefore bounded HERE, by this module.
#: Each must be exercised by the class guard below.
_CAPPED_COLLECTION_FIELDS = {
    # HOT_RECORDS × archive bytes is not a wire bound (escaping can multiply
    # child output). Snapshot/delta copies cap the complete payload at 64 KiB;
    # an overcrowded snapshot yields this optional accelerator, never raw rows.
    "peer_cycle_display": (
        "64-KiB aggregate wire budget; metadata-budget ID list / crowded-frame yield"
    ),
    "usage_components": "capped at accumulation (USAGE_COMPONENT_CAP)",
    # Capped at the WIRE by `_bound_asks_in_place`: the fold bounds the row
    # COUNT (PROJECTION_CAP, 20) and this bounds the BYTES, because a
    # question, its option labels and their consequence lines are
    # model-authored free text. Twenty rows of the widest shape measured
    # ~28 KB against a frame with ~110 B of slack at this head -- a field
    # that could put the attach frame through the socket line without any
    # of it being wrong on its own. Nothing inside a row is ever cut: an ask
    # is answered whole, so the bound drops whole tail rows past a text
    # budget, and the frame-level yield drops whole rows in steps (tail rows,
    # then the head) and the asks_open tally only when even that cannot pay.
    "asks": (
        "whole tail rows dropped past a text budget, and the list graduated at "
        "the frame (tail rows, then the head, the asks_open tally only last) "
        "(_bound_asks_in_place / _yield_asks_when_the_frame_has_no_room)"
    ),
    "pending_gates": (
        "capped at PENDING_GATES_WIRE_CAP and tail text budget without clipping "
        "row details, and yielded ahead of asks when a full attach frame has no "
        "room while pending_gate head still rides "
        "(_bound_pending_gates_in_place / _yield_pending_gates_when_the_frame_has_no_room)"
    ),
    "jobs": "trajectories stripped, receipts folded, free text clipped on the wire",
    # Swept at the RECORD (GOAL_HISTORY_MAX, newest-first) and yielded at the
    # WIRE: the whole list is dropped and `goal_history_truncated` set when the
    # frame it would ride is over the line. An entry cap alone is not a wire
    # bound — the mistake `model_catalogue`'s entry records — because the frame
    # this field rides is the socket's, not the record's.
    "goal_history": "capped at the record (GOAL_HISTORY_MAX) and yielded at the wire",
}


#: Every free-text field on ``JobState``, with what bounds it ON THE WIRE.
#:
#: The state-level table above cannot see these. ``jobs`` is one entry there, so
#: a new field on the ROW model is invisible to ``_collection_fields()`` no
#: matter how much it costs — and a row field is multiplied by roster depth,
#: which is the more dangerous of the two shapes.
#:
#: That blindness shipped a regression. ``launch_message_id`` was added to
#: ``JobState`` as a per-row scalar bounded by nothing; at 46.7 B on every task
#: child it cut the maximum attachable roster from 812 rows to 769 against a
#: guard that passes with 3,316 bytes to spare, and no assertion here could
#: fail (review round 1 blocker). Scalars are listed as well as collections
#: because that regression WAS a scalar: "collection" is not the property that
#: makes a row field dangerous, being per-row is.
_BOUNDED_JOB_FIELDS = {
    # Identity and O(1) scalars: bounded by their own shape, not by use.
    "id": "one job id",
    "type": "one of a fixed set of job types",
    "status": "one of a fixed set of statuses",
    "queued": "bool",
    "label": "the caller's short label",
    "agent": "one role name",
    "intent": "one short intent line",
    "model_label": "one model identity",
    "context_window": "int",
    "direct_cost": "float",
    "direct_cost_knowledge": "enum",
    "start_time": "float",
    "started_at": "float",
    "settled_at": "float",
    "trajectory_length": "int",
    "output_seq": "int",
    "restored": "bool",
    "roster_released": "bool",
    "parent_job_id": "one job id",
    "session_id": "one session id",
    "session_dir": "one filesystem path",
    "agent_role": "one role name",
    "effort": "one tier name",
    "output_tail": "bounded by the job runner's own tail buffer",
    "latest_details": "one progress payload, replaced not appended",
    "usage": "folded by _fold_job_usage_in_place",
    "attempt_aliases": "one id per collapsed resume attempt",
    "cut_off_cause": "one cause token from the cut-off vocabulary",
    "requested_model_label": (
        "one model selector stamped at registration; omitted on the wire when "
        "unset (see _elide_row_facts_in_place), never growing with use"
    ),
    # The subagent composer's live facts (docs/SUBAGENT_COMPOSER.md §3.5),
    # stamped by ``_with_lineage`` from comms. Three fixed-width bools and one
    # small int: none can grow with conversation length or child count — a
    # bool is 4-5 B whatever the session did, and ``queued_steers`` counts the
    # child's bounded steering queue, not its history. MEASURED on this head:
    # +79 B per row with the wire's separators (3,051 -> 3,122 B compact; the
    # PR body's 77 B/row = +3,850 B on a 50-row roster, 3.96 % of
    # ``_MAX_LINE_BYTES``). At the all-year guard's worst case (200 released
    # rows) ``jobs`` grew 624,693 -> 640,493 B and the residual budget paid for
    # it (``usage_components`` 48,504 -> 33,024 B), so the released arm moved
    # only 1,048,240 -> 1,048,560 B — still 16 B UNDER the 1 MiB line and
    # 2,193 B under the ceiling, so ``_RELEASED_ARM_PRE_EXISTING_EXCESS_BYTES``
    # is NOT re-derived (it is a ceiling; the comment on it forbids spending
    # headroom). The 320 B that did not yield is the next editor's problem to
    # know about: a frame-level field over +16 B now crosses the line into the
    # pre-existing allowance.
    "streaming": "bool",
    "queued_steers": "int: the child's bounded steering queue depth, not a history",
    "input_ready": "bool",
    "paused": "bool",
}

#: Row fields bounded by THIS module, each of which the frame guard must
#: populate at its worst case.
_CAPPED_JOB_FIELDS = {
    "trajectory": "stripped entirely on the wire",
    "todos": "nulled on the wire; fetched per job",
    "descendant_usage": "folded by _fold_job_usage_in_place",
    "result_text": "clipped to JOB_RESULT_WIRE_CHARS and the frame text share",
    "prompt": "clipped to JOB_PROMPT_WIRE_CHARS and the frame text share",
    "error_text": "clipped to JOB_ERROR_WIRE_CHARS and the frame text share",
    "launch_prompts": "per-entry, per-row and roster-shared budgets",
    "launch_message_id": "omitted when derivable from the job id",
}


def _collection_fields() -> set[str]:
    """Collection-typed fields on the state model, read from the model itself."""
    fields: set[str] = set()
    for name, field in FrontendSessionState.model_fields.items():
        annotation = str(field.annotation)
        if "list[" in annotation or "dict[" in annotation:
            fields.add(name)
    return fields


def _job_fields() -> set[str]:
    """Every field on the ROW model, read from the model itself.

    Not filtered to collections, unlike :func:`_collection_fields`: the
    regression this exists to catch was a per-row STRING. What makes a row field
    dangerous is that the frame pays for it once per child.
    """
    return set(JobState.model_fields)


def test_every_collection_field_is_classified() -> None:
    """A NEW unbounded field must not be able to slip past the class guard.

    The previous version of the guard was a hand-built fixture that populated
    ten fields by name, so a field added later defaulted to empty, contributed
    zero bytes, and passed blind — it re-caught the two fields already known
    rather than closing the shape (review round 1, C3).

    Driving the classification off ``model_fields`` inverts that: adding a
    collection field to ``FrontendSessionState`` fails HERE until someone
    states which side of the line it is on, and if it is capped it must also
    be exercised by the frame guard below.
    """
    classified = set(_BOUNDED_COLLECTION_FIELDS) | set(_CAPPED_COLLECTION_FIELDS)
    unclassified = _collection_fields() - classified
    assert not unclassified, (
        f"unclassified collection field(s) on FrontendSessionState: {sorted(unclassified)}. "
        "Every collection field must be listed in _BOUNDED_COLLECTION_FIELDS (with the "
        "reason it cannot grow with conversation length or child count) or in "
        "_CAPPED_COLLECTION_FIELDS (and exercised by the frame guard). This is the "
        "check that stops the next unbounded field reaching a user's terminal."
    )
    # The reverse direction: a field removed from the model must not leave a
    # stale entry here implying coverage that no longer exists.
    stale = classified - _collection_fields()
    assert not stale, f"stale entries for fields that no longer exist: {sorted(stale)}"


def test_shareable_state_fields_are_real_and_immutable() -> None:
    """The copy-free allow-list must name real fields that cannot be mutated.

    ``read_field`` hands out the store's OWN object, so the allow-list is the
    entire safety argument. Round 2 found it asserting neither half: it listed
    ``conversation_name`` (the field is ``conversation_title``), which passed
    the ``KeyError`` gate and then raised ``AttributeError`` from ``getattr``
    on a per-frame path, and it admitted ``selected_model``/``effective_model``
    /``last_usage`` — non-frozen models whose instance a caller could rewrite,
    removing an invariant ``state`` provides by copying.

    Driven off ``model_fields`` and the annotation, in the same shape as the
    collection-field guard above: a renamed field fails here rather than at a
    user's terminal, and a field whose type becomes mutable cannot re-enter the
    set without someone stating why sharing it is safe.
    """
    immutable = (str, bool, int, float)

    unknown = _SHAREABLE_STATE_FIELDS - set(FrontendSessionState.model_fields)
    assert not unknown, (
        f"copy-free field(s) that do not exist on FrontendSessionState: {sorted(unknown)}. "
        "`read_field` checks membership BEFORE `getattr`, so a name that is not a real "
        "field passes the guard and then raises AttributeError on a per-frame path."
    )

    mutable: list[str] = []
    for name in sorted(_SHAREABLE_STATE_FIELDS):
        annotation = FrontendSessionState.model_fields[name].annotation
        types = {
            arg for arg in getattr(annotation, "__args__", (annotation,)) if arg is not type(None)
        }
        if not types or not all(isinstance(t, type) and issubclass(t, immutable) for t in types):
            mutable.append(name)
    assert not mutable, (
        f"copy-free field(s) whose value is not deeply immutable: {mutable}. "
        "`read_field` shares the store's own object, so anything a caller can mutate "
        "in place — a model, a dict, a list — must read through `state` instead and "
        "pay for its deep copy."
    )


def test_the_released_flag_never_reaches_the_wire() -> None:
    """`roster_released` reaches no wire frame, and this is what says so.

    QA ROUND 1 (Q1), closed by eliding the key at BOTH wire boundaries rather
    than by lowering a cap or re-tuning the instrument. Setting it on the
    calibrated ``ran_all_year`` fixture's 200 rows took the attach frame from
    1,048,408 to **1,052,200** bytes: +5,000 GROSS (200 x 25.0), of which the
    catalogue's 1,208 B of travel absorbs all but the NET +3,792 — the two
    numbers are different quantities and only the net is an endpoint of this
    frame. Either way it was over the 1 MiB line, so about seven rows of that
    shape were the whole margin. The fixture could
    not express the shape itself: its rows are ``status="running"``, and
    `retention_expired` refuses a running row before it looks at the clock, so
    the roster window can never release one. The released arm of
    ``test_the_attach_frame_fits_for_a_session_that_ran_all_year`` is what
    measures that shape now.

    This pins the decision's two checkable halves:

    * the key is ABSENT from every serialized row, member or released. Nothing
      in the tree reads it off the wire, and 25 B/row against 168 B of slack is
      a trade nothing pays for. A bounded per-row WIDTH pin lived here before
      this and is deliberately gone rather than kept: a `<= 32 B` bound passes
      vacuously once the key costs 0, so re-introducing the serialization would
      slip through it while this assertion fails. That is the falsifier for the
      elision, and the reason it is stated here rather than assumed. When a real
      wire consumer lands, reach for a STATE-level enumeration (measured at the
      guard's 200 released rows: bit string 221 B, hex-packed 71 B, id list
      1,912 B — 9.6 B/row — a FAIL), never a per-row key: see
      ``_elide_row_facts_in_place``; and
    * that releasing a row does NOT shrink it on the ATTACH path. It is tempting
      to argue the per-row flag pays for itself by shedding the retained window,
      and it does not: `sync_wire_payload` already elides the window from this
      path (the fixture's rows ship `trajectory_length` with an empty
      `trajectory`), so on the attach frame the released projection is at least
      as large as the member projection of the same job.

    Both are asserted against the real wire, so the next person to touch
    `_released_row`, the frame's caps or the elision sees the cost here.
    """
    job = AsyncJob(
        id="job0",
        type="task",
        label="child 0",
        status="completed",
        start_time=1_699_000_000.0,
        settled_at=1_700_000_000.0,
        trajectory=[_event(row) for row in range(500)],
        result_text="r" * 40_000,
    )

    def wire_frame(row: JobState) -> dict[str, Any]:
        store = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="e1", jobs=[row]))
        return {
            "op": "frontend_sync",
            "data": sync_wire_payload(store.subscribe(lambda _u: None).sync),
        }

    member = JobState.from_job(job)
    released = _with_lineage(_released_row(job), _NO_LINEAGE)

    for name, row in (("member", member), ("released", released)):
        serialized = wire_frame(row)["data"]["snapshot"]["jobs"]
        assert len(serialized) == 1, "the fixture stopped serializing exactly one row"
        assert "roster_released" not in serialized[0], (
            f"the {name} row serialized `roster_released`. The flag reaches no "
            "wire frame (QA round 1, Q1): nothing reads it off the wire, and 25 B/row "
            "does not fit the attach ceiling's 168 B of slack. If a wire consumer "
            "has landed, re-derive the wire form as a STATE-level enumeration "
            "rather than re-adding this key — see `_elide_row_facts_in_place`."
        )

    assert _line_bytes(wire_frame(released)) >= _line_bytes(wire_frame(member)), (
        "the released projection is now smaller than the member projection on the "
        "attach path, which would mean the window is no longer elided here — that "
        "is a change to this test's premise, and the right response is to "
        "re-derive the premise rather than to relax the assertion."
    )


def test_every_job_row_field_is_classified() -> None:
    """The same closure for the ROW model, which the state-level guard cannot see.

    ``_collection_fields`` reads ``FrontendSessionState``, where the entire
    roster is one entry (``jobs``). A field added to ``JobState`` is therefore
    invisible to it however much the frame pays for it — and a row field is
    multiplied by roster depth, so it is the more dangerous of the two shapes.

    That gap shipped a measured regression: ``launch_message_id`` went on as a
    per-row scalar bounded by nothing, cost 46.7 B on every task child, and cut
    the maximum attachable roster from 812 rows to 769 while every assertion in
    this file stayed green (review round 1 blocker). Adding a field to
    ``JobState`` now fails HERE until someone states which side of the line it
    is on.
    """
    classified = set(_BOUNDED_JOB_FIELDS) | set(_CAPPED_JOB_FIELDS)
    unclassified = _job_fields() - classified
    assert not unclassified, (
        f"unclassified field(s) on JobState: {sorted(unclassified)}. Every row field must "
        "be listed in _BOUNDED_JOB_FIELDS (with the reason it cannot grow with "
        "conversation length or child count) or in _CAPPED_JOB_FIELDS (and exercised by "
        "the frame guard). The roster is paid for ONCE PER CHILD, so an unbounded row "
        "field costs the attach ceiling far faster than a state-level one."
    )
    stale = classified - _job_fields()
    assert not stale, f"stale entries for row fields that no longer exist: {sorted(stale)}"


def test_the_all_year_fixture_compaction_is_wire_identical() -> None:
    """The all-year guard's cheap roster must put the SAME bytes on the wire.

    That guard has ~0 B of slack, so a fixture that serializes even a few bytes
    lighter certifies a shape lighter than the one it claims. It builds its 200
    children from ``_row_only_event`` rows and ``_compact_receipts`` (the
    fixture used to cost ~30 min of CI shard 0); this pins both substitutions
    against the full-payload originals on a small roster, through both the
    member and the released projection (the released one re-derives
    ``trajectory_length`` from the window, so it is the path a content-derived
    field would surface on first).
    """
    receipts = [_receipt(index) for index in range(400)]

    def roster(event: Callable[[int], dict[str, Any]], components: list[Usage]) -> list[JobState]:
        return [
            job.model_copy(
                update={"usage": Usage(input_tokens=1_000, cost_components=list(components))}
            )
            for job in _jobs(3, 500, event=event)
        ]

    def wire(rows: list[JobState]) -> tuple[str, str]:
        settled = [
            row.model_copy(update={"status": "completed", "settled_at": _RELEASED_ARM_SETTLED_AT})
            for row in rows
        ]
        frames = []
        for projected in (
            rows,
            [_with_lineage(_released_row(row), _NO_LINEAGE) for row in settled],
        ):
            store = FrontendStateStore(
                FrontendSessionState(session_id="s1", epoch="e1", jobs=projected)
            )
            frames.append(json.dumps(sync_wire_payload(store.subscribe(lambda _u: None).sync)))
        return frames[0], frames[1]

    full = wire(roster(_event, receipts))
    cheap = wire(roster(_row_only_event, _compact_receipts(receipts, children=200)))
    assert cheap == full, (
        "the all-year guard's compacted roster no longer serializes like the full one: "
        "a wire field now depends on trajectory row content or on the receipt count. "
        "Rebuild the guard's fixture rather than letting it certify a lighter frame."
    )
    # Not vacuous: the released projection really carries the 500-row count.
    assert '"trajectory_length": 500' in full[1]


@pytest.fixture(scope="module")
def _all_year_base_fixture(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Build the heavy 100k-event base all-year session state ONCE per module.

    ``test_the_attach_frame_fits_for_a_session_that_ran_all_year`` runs a 3×3
    parametrize over ``(cache_reported, long_context)``. Only ``jobs[*].usage``
    and ``usage_components`` vary across those 9 variants; rebuilding the 200
    jobs × 500 trajectory events (100k events), 2,000 ``live_events``, 5,000
    ``model_catalogue`` rows, and validating the full ``FrontendSessionState``
    nine times dominated this file (~500s of 581s CI CPU). Sharing the immutable
    base state and updating only ``jobs`` and ``usage_components`` via
    ``model_copy(update=...)`` exercises the exact same wire payloads ~6–8x faster.
    """
    base_jobs = [
        job.model_copy(
            update={
                # Unbounded in BYTES: whole child outputs. This is what pushed
                # the roster over the limit at ~130 rows (C4).
                "result_text": "r" * 40_000,
                "prompt": "p" * 40_000,
                "error_text": "e" * 40_000,
                # The PER-ROW launch identity and its collapsed-attempt map,
                # which the state-level classifier structurally cannot reach.
                # Unbounded these cost 9,290 B (identity alone) and 29,758 B
                # (both) across these 200 rows, either of which overflows a
                # frame that passed with 3,316 B to spare — the round-1 blocker.
                #
                # The identity is deliberately NOT the derivable
                # ``subagent-launch:<job id>``: elision would drop it and the
                # guard would measure nothing. Every real producer emits the
                # derivable form (verified across launch, #314 resume-fold and
                # the persist/restore round trip), so this is the worst case
                # that cannot be elided away, held against the wire's own bounds.
                #
                # These two are what the OTHER maxed fields have to leave room
                # for. Their aggregate is capped
                # (JOB_LAUNCH_IDS_FRAME_BUDGET_CHARS +
                # JOB_LAUNCH_PROMPTS_FRAME_BUDGET_CHARS ≈ 26 KB however deep the
                # roster), so the per-row text below is trimmed by that much to
                # keep the fixture's total at the same worst case it has always
                # asserted rather than a strictly larger one.
                "launch_message_id": f"subagent-launch:resumed-{index:04d}",
                # Twelve collapsed attempts of 4 KB each: past both the per-row
                # entry cap and the roster-shared budget, so most rows here land
                # on the elided and dropped tiers, which is the shape a deep
                # roster actually puts on the wire.
                "launch_prompts": {
                    f"subagent-launch:attempt-{index:04d}-{attempt}": "L" * 4_000
                    for attempt in range(12)
                },
            }
        )
        # 500 rows per child for `trajectory_length`'s width; their payload
        # never reaches the wire (see `_row_only_event`).
        for index, job in enumerate(_jobs(200, 500, event=_row_only_event))
    ]
    # Exercise the real authority's complete snapshot: a read watermark, an
    # unread human reply and a later automated outcome. Seed only the empty
    # store's counter to charge full-width SQLite integers without a long history.
    attention_dir = tmp_path_factory.mktemp("all-year-attention")
    attention_store = AttentionStore(attention_dir / "attention.db")
    max_int = 2**63 - 1
    with contextlib.closing(attention_store._connect()) as conn, conn:
        conn.execute(
            "INSERT INTO sqlite_sequence(name, seq) VALUES ('completions', ?)", (max_int - 3,)
        )
    read_token = str(uuid.uuid4())
    attention_store.publish("session/s1", read_token, "old-result", "complete")
    attention_store.acknowledge("session/s1", read_token)
    # A direct error's completion-<UUID> anchor costs more than a successful
    # reply's message id, even accounting for the shorter kind string.
    reply_token = str(uuid.uuid4())
    attention_store.publish(
        "session/s1",
        reply_token,
        provisional_anchor(reply_token),
        "error",
        human_at_ms=max_int,
    )
    latest_token = str(uuid.uuid4())
    attention = attention_store.publish(
        "session/s1",
        latest_token,
        provisional_anchor(latest_token),
        "error",
        reason="R" * 5_000,
        cause="runtime-killed",
        origin="job_result",
    )
    assert set(attention) == {
        "conversation_id",
        "completion_token",
        "anchor_id",
        "kind",
        "unseen",
        "revision",
        "reason",
        "cause",
        # Exactly one target, not a second reason or an array of replies.
        "human_unread",
        # §14's ``notify``: ONE BOOL per conversation. O(1) bytes — "true" /
        # "false", 4-5 on the wire — fixed width, unable to grow with the
        # session, so the store's string caps (which bound ``reason`` and
        # ``cause``) are unaffected. That is the whole size policy: there is no
        # string here to cap.
        "notify",
        # ADR 0009's routing facts. The STORE carries them; the attach frame
        # does NOT (``FrontendSessionState._attention_wire`` drops them, and
        # the frame assertion below pins that), because every routing reader
        # queries ``attention.db`` itself and ``origin`` is an uncapped string
        # replayed from the transcript. Their size policy is "not on the wire".
        "origin",
        "needs_user",
    }
    assert attention["human_unread"] == {
        "sequence": max_int - 1,
        "completion_token": reply_token,
        "anchor_id": provisional_anchor(reply_token),
        "kind": "error",
        "at_ms": max_int,
    }
    # Published at the store's own cap: the field is one string per
    # conversation, and the ceiling this fixture exists to police is why it is
    # capped rather than passed through.
    assert len(attention["reason"]) == REASON_WIRE_CHARS
    assert attention["cause"] == "runtime-killed"
    assert attention["completion_token"] == latest_token
    assert attention["unseen"] and attention["revision"] == [max_int, max_int - 2]

    base_usage_components = [
        FrontendUsage.model_validate(_receipt(index).model_dump(mode="json"))
        for index in range(5_000)
    ]

    # Every collection field, filled past anything a real session reaches.
    populated: dict[str, Any] = {
        "attention": attention,
        "jobs": base_jobs,
        "usage_components": base_usage_components,
        "child_costs": {f"job{index}": 1.25 for index in range(2_000)},
        "subagent_funding_micro": {"api_key": 700000, "usage_based": 80000, "extra_credits": 10000},
        "subagent_basis_micro": {
            "billed": 790000,
            "subscription_api_equivalent": 11620000,
            "estimated": 10000,
            "not_tracked": 10000,
        },
        "context_breakdown": {f"tool_{index}": 1_000 for index in range(2_000)},
        # Issue #2014: the identity triple at its WIDEST honest shape. The keys
        # are fixed by the contract and the values are names, so this is three
        # fields of a slug-sized string rather than a sample of a range — a
        # sample here would understate nothing, which is why the entry is the
        # worst case the field can hold rather than a round number.
        "effective_identity": {
            "speaker": "a-reviewer-role-name-at-its-longest-allowed-length",
            "team": "a-team-name-at-its-longest-allowed-length-here",
            "role_of_speaker": "manager",
        },
        "effort_displacement": {
            "chosen": "minimal",
            "effective": "xhigh",
            "selected": "openrouter/anthropic/claude-sonnet-5-5",
            "serving": "openrouter/anthropic/claude-sonnet-5-5",
            "note": (
                "Effort: xhigh on openrouter/anthropic/claude-sonnet-5-5; "
                "minimal resumes on openrouter/anthropic/claude-sonnet-5-5."
            ),
        },
        "queued_steering": [{"id": str(index), "text": "q" * 200} for index in range(200)],
        # COMPLETED TOOL CALLS, not `message_update` rows. The old fixture used
        # 200 `message_update`s, which `_fold_live_event` dedupes to a single
        # row by phase — so it could never exercise the shape that actually
        # accumulates, and the whole suite passed while `live_events` was
        # contributing 2 MB to a 1 MiB frame. A retained `tool_execution_end`
        # is the row that grows one-per-call with a full tool result attached;
        # this fixture is what makes `assert_frame_fits` able to see it.
        #
        # Each row carries all THREE payload shapes a real turn produces, because
        # a bound written against one of them silently misses the others. The
        # first cut of this bound clipped `content[].text` and let both of the
        # rest through: an image block keeps its base64 under `data` (one
        # permitted image is ~1.4 MB encoded, over the whole line limit by
        # itself) and `details` carries the MCP bridge's `server_result` dump
        # (50 calls measured 2.6 MB). A fixture that only holds text can only
        # ever catch the bug that was already fixed.
        "live_events": [
            row
            for index in range(1_000)
            for row in (
                {
                    "type": "tool_execution_start",
                    "tool_call_id": f"call-{index}",
                    "tool_name": "read",
                },
                {
                    "type": "tool_execution_end",
                    "tool_call_id": f"call-{index}",
                    "tool_name": "read",
                    "is_error": False,
                    # The clock the fold stamps onto a retained end, copied
                    # verbatim from the start that row replaced — the same value
                    # `live_tool_started_at` carries below, and as wide as a real
                    # one gets (an 18-character epoch: `time.time()` at 1.789e9
                    # needs ten integer digits and, because the value is
                    # microsecond-quantised, up to seven fractional ones). The
                    # width is charged at its MAXIMUM rather than at a typical
                    # sample, because this fixture is the calibration the text
                    # budget below is derived from. It is charged against the
                    # line HERE, with every other field at its own maximum,
                    # rather than reasoned about; the marginal cost is measured
                    # by `test_the_seed_stamp_costs_a_bounded_sliver_of_the_line`.
                    "started_at_epoch": 1_789_696_914.5158982,
                    "result": {
                        "tool_call_id": f"call-{index}",
                        "tool_name": "read",
                        "content": [
                            {"type": "text", "text": _ALL_FIELDS_TEXT},
                            {
                                "type": "image",
                                "data": _IMAGE_B64,
                                "mime_type": "image/png",
                            },
                        ],
                        "details": {"server_result": {"blob": _DETAILS_BLOB}},
                        "is_error": False,
                    },
                },
            )
        ],
        "todos": [
            TodoPhaseState(
                name=f"phase {index}",
                items=[TodoItemState(text="t" * 200, status="pending")],
            )
            for index in range(200)
        ],
        "wakes": [],
        # The monitor twin, charged exactly as ``wakes`` is (design §12's
        # parity standard): the KEY is present so the coverage check above can
        # see the field at all, and it holds nothing. A charged list does not
        # fit this arm — eight rows at their realistic cap weight (name at
        # ``MAX_MONITOR_NAME_CHARS``, a 300-char read-only command in
        # ``arguments``) serialized 6,812 B, and charged the member arm read
        # 1,054,139 B: over the line by 5,563 even after the catalogue yielded
        # the whole 1,208 B it held above ``MODEL_CATALOGUE_FLOOR_ROWS``.
        # Spending the difference is a ceiling decision about which shipped
        # field gives way, reported on the slice's PR rather than taken here.
        # The field's own bound (≤ 8/session) is the classifier's claim above.
        "monitors": [],
        # AT the bound rather than past it, unlike the fields above, because
        # this one's bound is a real ceiling for the DEFAULT configuration
        # rather than a clip: the map holds one entry per call executing AT
        # ONCE, and calls beyond that wait for a slot. That ceiling is
        # `Guardrails.max_parallel_tools`, whose field is `ge=1` with no upper
        # bound (`harness/types.py`), so a host that raises it publishes
        # proportionally more (~43 B per entry, so even 1,000 concurrent calls
        # is ~43 KB of the line's 1 MiB). 8 is the default a producer actually
        # runs with and the fixture is deliberately conservative about id
        # width, so this populates the shipped ceiling rather than a hard
        # maximum — say "the default" rather than "the largest possible" when
        # describing it. Ids are the width a provider actually issues rather
        # than `call-0`.
        "live_tool_started_at": {f"call_{index:024d}": 1_789_696_914.5158982 for index in range(8)},
        "mcp_servers": [
            McpServerState(name=f"server-{index}", status="connected") for index in range(200)
        ],
        "mcp_startup": {f"server-{index}": {"error": "e" * 200} for index in range(200)},
        # A loop at the iteration ceiling with its judge reason at the clip.
        # Filled at the BOUND rather than past it, because that is the largest
        # value the producer can actually publish: the key set is fixed and
        # `_parse_loop_verdict` clips the one free-text value, so a bigger
        # fixture here would assert against a state the runtime cannot reach.
        "loop": {
            "status": "running",
            "completed": MAX_LOOP_ITERATIONS,
            "iterations": MAX_LOOP_ITERATIONS,
            "goal": "g" * LOOP_GOAL_CHARS,
            "reason": "r" * LOOP_REASON_CHARS,
        },
        # The judged-goal record, populated PAST what a frame can carry. The
        # entry cap alone does not bound these bytes, which is why the wire bound
        # exists and why this fixture is what proves it actually runs — the
        # `model_catalogue` precedent above: "longer than the budget can hold
        # rather than tuned to sit under it". `goal_status` is a closed scalar
        # and `run` is a two-digit counter, so what rides here is the widest
        # each can be rather than a comfortable sample.
        "goal_status": "done",
        "goal_judge": {
            "state": "continuing",
            "run": 99,
            "verdict": "continue",
            "reason": "r" * LOOP_REASON_CHARS,
        },
        "goal_history": [_goal_history_row(index) for index in range(GOAL_HISTORY_MAX)],
        "goal_history_truncated": True,
        "slash_capabilities": [],
        # PRODUCTION-SHAPED rows, and far more of them than any provider lists.
        # The old fixture used a 3-key, 63 B row while `refresh_model_catalogue`
        # builds an 11-key, ~267 B one — understating a real row 4.24x, so the
        # guard measured a catalogue a quarter of its true weight and passed a
        # frame the socket could not carry. The count is past the ~1,410 one QA
        # backend published because this field takes a RESIDUAL wire budget
        # (`MODEL_CATALOGUE_FLOOR_ROWS`): the assertion below is that the frame
        # fits HOWEVER long the owner's list is, so the fixture has to be longer
        # than the budget can hold rather than tuned to sit under it.
        "model_catalogue": [_catalogue_row(index) for index in range(5_000)],
        # ONE ROW PER CAP SLOT, at the widest shape the fold permits: the ask
        # fold caps the list at PROJECTION_CAP (20) and each row carries its
        # questions with their full option text (a surface that cannot see the
        # options cannot draw a picker). The count is the cap rather than a
        # round number so the fixture measures the WORST case the field can
        # reach, not a sample of it.
        "asks": [
            {
                "ask_id": f"a-{index:04x}",
                "created_at": 1_700_000_000_000,
                "expires_at": 1_700_003_600_000,
                "timeout_s": 3600,
                "urgent": False,
                "status": "open",
                "delivered": False,
                "questions": [
                    {
                        "id": f"q{question}",
                        "question": "question text " * 8,
                        "options": [{"label": "an option label", "description": "why"}],
                        "multi": False,
                        "secret": False,
                        "persist": False,
                        "recommended": None,
                    }
                    for question in range(4)
                ],
            }
            for index in range(20)
        ],
        "asks_open": 20,
        "pending_gates": [
            {
                "request_id": f"gate-{index:04x}",
                "kind": "approval",
                "title": "bash",
                "detail": "run command " * 16,
                "options": [],
                "secret": False,
                "question_index": 0,
                "question_total": 1,
                "session_name": "busy-session",
                "approval_mode": "ask",
                "approval_provenance": "session",
                "approval_global_mode": "auto",
                "taint_raised": False,
                "bridge_latched": False,
                "person_only": False,
                "plain_text_detail": False,
                "detail_review_required": False,
                "bridge_notice": "",
            }
            for index in range(20)
        ],
        "pending_gates_total": 20,
        "peer_cycle_display": _busy_peer_cycle_display(session_id="s1", epoch="e1"),
        # The single pending remote location card at its widest producer shape
        # (broker._prompt_snapshot: fixed literals, closed tokens, hex ids).
        "location_prompt": {
            "request_id": "lr_" + "0" * 20,
            "session_id": "0123456789abcdef",
            "kind": "fix",
            "nonce": "a" * 64,
            "created_at_ms": 1_799_000_000_000,
            "expires_at_ms": 1_799_000_060_000,
            "precision": "approximate",
            "origin": "device_gps",
            "target_surface": "desktop",
            "target_device_id": "d_" + "0" * 62,
            "status": "pending",
            "prompt": "Share your location with Local Operator?",
        },
        # Every switch kind refused at the publish clip, with a UUID-width
        # request id and the longest refusal code: the field's widest shape.
        "settings_results": {
            kind: {
                "request_id": f"{kind}-" + "0" * 32,
                "ok": False,
                "code": "model_unknown",
                "message": "r" * SETTINGS_RESULT_MESSAGE_CHARS,
            }
            for kind in sorted(_SWITCH_SLASH_COMMANDS)
        },
    }
    missing = _collection_fields() - set(populated)
    assert not missing, (
        f"collection field(s) not exercised by the class guard: {sorted(missing)}. "
        "Add them to `populated` so this assertion actually covers them."
    )
    base_state = FrontendSessionState(
        session_id="s1",
        epoch="e1",
        # 500 -> 323 for issue #2014, and the arithmetic is the whole point:
        # ``effective_identity`` is a fixed-shape state field (three short
        # identifiers, replaced on every refresh) and it is charged HERE rather
        # than by raising ``_RELEASED_ARM_PRE_EXISTING_EXCESS_BYTES``.
        #
        # Both figures, because they are not the same measurement: the arm's own
        # CI arithmetic shows 177 B of new excess (1,050,930 - 1,050,753), while
        # the same field serialized on a bare frame through the real
        # ``sync_wire_payload`` measures 151 B (key, separators and value, with
        # this fixture's widest slug pair). The trim takes the LARGER of the
        # two, so the arm's total lands at or under the worst case it has always
        # asserted instead of a strictly larger one — the property the ``jobs``
        # fixture's own comment states for its per-row text.
        #
        # Prefer this direction over raising the constant: that number's comment
        # says raising it IS the ceiling decision a human owns, and this change
        # is not a capability anyone asked for — the guard's worst-case TOTAL is
        # what must not grow. The field's own size-policy review is its entry in
        # ``_BOUNDED_COLLECTION_FIELDS``. Re-derive both figures before moving
        # either number.
        # THREE fixed charges are paid out of the same free-text pool, from the
        # same base (title 323, goal 2,000), and each is paid in the space its
        # own change added to:
        #
        # 1. Payment-basis buckets charge 127 B: bare sync 1,586 - 1,459 B, and
        #    released excess 2,304 - 2,177 B, measured with all four populated
        #    keys. Paid from title filler (323 - 127 = 196).
        # 2. `effort_displacement` charges 323 B (QA round 1 of the effort
        #    persistence change): the new field's widest honest shape measures
        #    323 bytes including its key and separator. Paid from free-text
        #    goal space (2,000 - 323 = 1,677).
        #
        # 3. `settings_results` charges 1,258 B (PR #3697): all three switch
        #    kinds refused at SETTINGS_RESULT_MESSAGE_CHARS, measured as the
        #    real `sync_wire_payload` frame with the field populated minus the
        #    same frame with its default `{}` (2,812 - 1,554 B). Paid from
        #    free-text goal space (1,677 - 1,258 = 419).
        #
        # 4. `location_prompt` charges 471 B: real `sync_wire_payload` frame
        #    with the widest populated card above minus the same frame with
        #    `None` (2,144 - 1,673 B). Paid from title and goal filler (96 from
        #    title -> 100, 375 from goal -> 44; free pool 615 -> 144 B).
        #
        # All four preserve the instrument's TOTAL and its existing excess
        # allowance rather than increasing a wire cap to hide the cost. The
        # charges are additive because the bytes they occupy are additive, so
        # taking each from the pool is the only way the worst-case TOTAL stays
        # where it has always been: leaving any charge out would leave its
        # field unbudgeted.
        conversation_title="a" * 100,
        goal="g" * 44,
        cwd="/" + "d" * 500,
        **populated,
    )
    return {
        "base_jobs": base_jobs,
        "attention": attention,
        "base_usage_components": base_usage_components,
        "populated": populated,
        "base_state": base_state,
        "busy_spend_channels": _busy_spend_channels(),
    }


@pytest.mark.parametrize("long_context", ["none", "priced", "unpriced"])
@pytest.mark.parametrize("cache_reported", [None, True, False])
def test_the_attach_frame_fits_for_a_session_that_ran_all_year(
    _all_year_base_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    cache_reported: bool | None,
    long_context: str,
) -> None:
    """The full frame accommodates both live cache evidence and pricing tiers."""
    if cache_reported is not None:
        import httpx

        from local_operator.harness.types import ChatRequest, Message, StreamUsageEvent
        from local_operator.providers.clients import OpenAICompatClient

        async def receive() -> Usage:
            usage: dict[str, Any] = {"prompt_tokens": 30000, "completion_tokens": 10}
            if cache_reported:
                usage["prompt_tokens_details"] = {"cached_tokens": 0}
            payload = f'data: {json.dumps({"choices": [], "usage": usage})}\n\ndata: [DONE]\n\n'
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(lambda req: httpx.Response(200, text=payload))
            ) as http:
                client = OpenAICompatClient("https://openrouter.ai/api/v1", http_client=http)
                req = ChatRequest(
                    model=ModelSpec(provider="openrouter", model_id="synthetic"),
                    messages=[Message.user("synthetic")],
                )
                events = [event async for event in client.stream(req, "synthetic")]
            return next(event.usage for event in events if isinstance(event, StreamUsageEvent))

        observed = asyncio.run(receive())
        assert observed._cache_read_reported is cache_reported
        original_receipt = _receipt

        def populated_receipt(index: int) -> Usage:
            receipt = original_receipt(index)
            receipt._cache_read_reported = observed._cache_read_reported
            return receipt

        monkeypatch.setitem(globals(), "_receipt", populated_receipt)
    if long_context != "none":
        previous = _receipt

        def tier_receipt(index: int) -> Usage:
            return previous(index).model_copy(
                update={
                    "openai_long_context": True,
                    # Unknown is the longer wire value; the unpriced case
                    # must prove the worst populated tier fits as well.
                    "openai_service_tier": "unknown" if long_context == "unpriced" else "fast",
                    "usd_cost": None if long_context == "unpriced" else 0.0123,
                }
            )

        monkeypatch.setitem(globals(), "_receipt", tier_receipt)
    # 400 receipts per child, folded by serving identity on the wire. Built ONCE
    # and handed to every row in the compacted form `_compact_receipts` proves
    # wire-identical (asserted here, per variant, because the receipt shape is
    # what the parametrisation changes).
    receipts = [_receipt(index) for index in range(400)]
    compact = _compact_receipts(receipts, children=200)
    assert [row.model_dump(mode="json") for row in _folded_components(compact)] == [
        row.model_dump(mode="json") for row in _folded_components(receipts)
    ], "the compacted receipts no longer fold to the 400-receipt row; rebuild the fixture"
    base_jobs: list[JobState] = _all_year_base_fixture["base_jobs"]
    attention: dict[str, Any] = _all_year_base_fixture["attention"]
    populated: dict[str, Any] = _all_year_base_fixture["populated"]
    base_usage_components: list[FrontendUsage] = _all_year_base_fixture["base_usage_components"]
    base_state: FrontendSessionState = _all_year_base_fixture["base_state"]

    job_usage = Usage(input_tokens=1_000, cost_components=compact)
    jobs = [job.model_copy(update={"usage": job_usage}) for job in base_jobs]
    if long_context == "none":
        usage_components = base_usage_components
    else:
        usage_update = {
            "openai_long_context": True,
            "openai_service_tier": "unknown" if long_context == "unpriced" else "fast",
            "usd_cost": None if long_context == "unpriced" else 0.0123,
        }
        usage_components = [
            entry.model_copy(update=usage_update) for entry in base_usage_components
        ]
    # Prove the reused ``base_usage_components`` shortcut stays wire-identical
    # to running the patched ``_receipt(0).model_dump(mode="json")`` through
    # ``FrontendUsage.model_validate`` for every parametrised variant.
    sample_usage = FrontendUsage.model_validate(_receipt(0).model_dump(mode="json"))
    assert sample_usage.model_dump(mode="json") == usage_components[0].model_dump(mode="json"), (
        "reused usage_components drifted from patched _receipt(0).model_dump(mode='json'); "
        "rebuild usage_components through _receipt for this variant"
    )
    state = base_state.model_copy(
        update={
            "jobs": jobs,
            "usage_components": usage_components,
        }
    )
    store = FrontendStateStore(state)
    frame = {
        "op": "frontend_sync",
        "data": sync_wire_payload(store.subscribe(lambda _u: None).sync),
    }

    # The frame carries the store's state minus ADR 0009's routing facts
    # (spelled literally, not via the module constant, so emptying that
    # constant fails here instead of passing tautologically).
    assert frame["data"]["snapshot"]["attention"] == {
        key: value for key, value in attention.items() if key not in {"origin", "needs_user"}
    }
    assert not {"origin", "needs_user"} & set(frame["data"]["snapshot"]["attention"])
    # The settings outcomes ride the frame whole, so the size below charges them.
    assert frame["data"]["snapshot"]["settings_results"] == populated["settings_results"]
    # The all-year frame already spends its line budget. Complete proof stays
    # in the store/archive, while its optional hot wire copy cannot break attach.
    assert "peer_cycle_display" not in frame["data"]["snapshot"]
    assert state.peer_cycle_display == populated["peer_cycle_display"]
    size = _line_bytes(frame)
    # The record YIELDED on this frame rather than being counted on to fit, which
    # is what makes the assertion below a measurement of the BOUNDED shape: the
    # entry cap alone could not have brought these bytes under the line, and a
    # fixture that only proved the frame fits would not notice the wire bound
    # being deleted.
    snapshot = frame["data"]["snapshot"]
    if long_context != "none":
        # The fixture deliberately restores a pre-cap 5,000-receipt state.
        # The projection caps that tail without mutating its source.
        assert len(state.usage_components) == 5_000
        assert 0 < len(snapshot["usage_components"]) <= 200
        assert state.usage_components[-1].openai_long_context is True
        assert snapshot["usage_components"][-1]["openai_long_context"] is True
        expected_tier = "unknown" if long_context == "unpriced" else "fast"
        assert state.usage_components[-1].openai_service_tier == expected_tier
        assert snapshot["usage_components"][-1]["openai_service_tier"] == expected_tier
    assert snapshot["goal_history"] == [], (
        "the wire bound did not run on a frame this size, so this guard is "
        "measuring the unbounded shape (see _bound_goal_record_in_place)"
    )
    assert snapshot["goal_history_truncated"] is True
    assert snapshot["goal_judge"] is None
    assert size < _MAX_LINE_BYTES, (
        f"the attach frame is {size:,} bytes, over the {_MAX_LINE_BYTES:,} limit. "
        "Some field in FrontendSessionState grows without bound and is not "
        "capped at accumulation or stripped in sync_wire_payload. "
        f"{oversized_frame_report(frame, _MAX_LINE_BYTES)}"
    )

    # ------------------------------------------------------------------
    # THE RELEASED ARM (QA round 1, Q1). Everything above is one half of the
    # ceiling: rows that are still roster MEMBERS. A released row is a different
    # shape — it has shed the retained window and its output tail — and it was
    # invisible here for as long as it existed, because every row in `jobs` is
    # `status="running"` and `retention_expired` refuses a running row before it
    # looks at the clock, so no row this fixture can build is ever releasable.
    # That blindness is what let a per-row flag the class guard never measured
    # sit over the line with every shipped test green.
    #
    # A SECOND ARM OF THIS TEST rather than a sibling test, deliberately: the
    # worst case IS this fixture, so a sibling would rebuild ~1 MB of `populated`
    # (1,000 live_events, a 5,000-row catalogue) to arrive at the same state and
    # cost a second full fixture on a host running ~25 sessions. This arm adds
    # `sync_wire_payload` passes over the same objects, and it cannot drift from
    # the member arm because it reads the same `populated` dict.
    #
    # The rows go through the REAL release path (`_released_row` +
    # `_with_lineage`) rather than being hand-stamped with the flag, so what the
    # socket would actually carry for a long session's roster is what gets
    # measured. They are settled — as every releasable row must be — so
    # `settled_at` rides them, which is the wider of the two shapes a released
    # row can take.
    settled = [
        job.model_copy(update={"status": "completed", "settled_at": _RELEASED_ARM_SETTLED_AT})
        for job in jobs
    ]
    released_rows = [_with_lineage(_released_row(job), _NO_LINEAGE) for job in settled]
    released_store = FrontendStateStore(state.model_copy(update={"jobs": released_rows}))
    released_frame = {
        "op": "frontend_sync",
        "data": sync_wire_payload(released_store.subscribe(lambda _u: None).sync),
    }
    released_size = _line_bytes(released_frame)

    # The rows really are the released projection. Without this the arm could
    # silently become a second copy of the member arm and guard nothing, which is
    # the exact failure mode it exists to close.
    assert all(row.roster_released for row in released_rows), (
        "the released arm's rows are not marked released, so this arm measures the "
        "member shape a second time and guards nothing (QA round 1, Q1)."
    )

    # THE INVARIANT THIS ARM OWNS: releasing a row must not make the frame
    # heavier than the same roster projected as members. This is the property the
    # per-row key broke and the elision restores — with `roster_released`
    # serialized the released arm is 5,000 bytes (200 x 25.0) heavier than this
    # baseline and this assertion fails, which is the falsifier quoted on the PR.
    #
    # The baseline is `JobState.from_job` + `_with_lineage`, NOT the member arm
    # above, and that is the point of the comparison: `jobs` is hand-built
    # (`_jobs`) and carries `direct_cost: null` / `direct_cost_knowledge: null`,
    # while every row the production builder emits carries a float and a token.
    # Charging the fixture's own rows ONLY those two fields measures 1,050,600 B
    # — 2,024 over the line — on a tree this PR's code does not touch
    # (`JobState.from_job`, `sync_wire_payload` and
    # `_bound_model_catalogue_in_place` are all unchanged by it). So the residual
    # is PRE-EXISTING and belongs to the fixture rather than to the release path:
    # both projections measure 1,050,626 B, i.e. releasing adds nothing.
    #
    # Recorded rather than fixed HERE: making the fixture charge its own
    # accounting turns the MEMBER arm red as well, and paying for the difference
    # means either lowering a shipped cap or re-calibrating a certified
    # instrument — a ceiling decision, not an elision one. It is reported on the
    # PR; `_RELEASED_ARM_PRE_EXISTING_EXCESS_BYTES` carries the residual so it
    # cannot grow unnoticed in the meantime.
    #
    # AND THE RESIDUAL IS AN UNDER-CHARGE, not merely a rounding (QA round 2, Q6):
    # the fixture charges 17 B less per row than the production builder, so the
    # guard's 168 B of slack certifies a roster shape roughly 2 KB LIGHTER than a
    # real one. The bounding constant stays where it is and the fixture is NOT
    # charged: doing so is the ceiling decision described above, and the excess is
    # confirmed pre-existing (released − member-projection = 0 B, so it is not a
    # property of releasing).
    #
    # ZERO SLACK, NOT HEADROOM (QA round 3, Q7). "Bounds" above means an exact
    # EQUALITY on today's numbers, not room to spend: 1,050,626 − 1,048,576 =
    # 2,050 exactly, so the assertion below has no headroom at all. The next
    # editor who legitimately changes a field meets a RED GUARD AT +1 B, and
    # raising this constant to clear that red IS the ceiling decision this block
    # defers to a human (which bytes give way) — it is not a way to make the
    # guard pass. Report the extra byte; do not raise the number.
    #
    # The baseline must be read from the FIXTURE'S OWN rows (`settled`), not from
    # `store.state.jobs`: `JobState.from_job` drops a frozen window —
    # `_is_retained_row` refuses the `_FrozenMapping` a canonically-frozen window
    # holds, so the derived `trajectory_length` follows it to 0 and the baseline
    # measures 400 B LIGHT (200 x 2 digits). A lighter baseline makes the
    # invariant below pass for the wrong reason (QA round 2, Q5).
    member_rows = [_with_lineage(JobState.from_job(job), _NO_LINEAGE) for job in settled]
    member_store = FrontendStateStore(state.model_copy(update={"jobs": member_rows}))
    member_frame = {
        "op": "frontend_sync",
        "data": sync_wire_payload(member_store.subscribe(lambda _u: None).sync),
    }
    member_size = _line_bytes(member_frame)
    assert released_size <= member_size, (
        f"a roster of {len(released_rows)} released rows is {released_size - member_size:,} "
        "bytes heavier on the attach frame than the same roster projected as members. "
        "Releasing a row keeps the same fields and the same accounting, so this means the "
        "released shape has grown a per-row cost of its own — the shape `roster_released` "
        "was, and the reason it is elided at both wire boundaries (QA round 1, Q1). "
        "`_elide_row_facts_in_place` carries the measurement and the deferred wire form."
    )
    assert released_size <= _MAX_LINE_BYTES + _RELEASED_ARM_PRE_EXISTING_EXCESS_BYTES, (
        f"the released arm is {released_size - _MAX_LINE_BYTES:,} bytes over the "
        f"{_MAX_LINE_BYTES:,}-byte line, past the "
        f"{_RELEASED_ARM_PRE_EXISTING_EXCESS_BYTES:,} bytes of pre-existing excess this "
        "fixture already carries (accounting the production builder charges and the "
        "fixture does not — see the comment above), so something NEW is spending per-row "
        f"bytes at the guard's worst case. "
        f"{oversized_frame_report(released_frame, _MAX_LINE_BYTES)}"
    )

    # THE CHANNEL OBJECT'S OWN ARM (round-1 remediation). Exactly the shape the
    # additive ``spend_channels`` field rides in production — a busy roster AND
    # a populated money table — must not be able to push the frame past the
    # same allowance. The object YIELDS here rather than shrinking to fit: the
    # frame is over the socket line before the object is even counted, so the
    # only honest options are "give way" or "send a line the reader drops", and
    # giving way costs nothing durable — the next money event or refresh
    # republishes it from the store (see
    # ``_yield_spend_channels_when_the_frame_has_no_room``). Without the yield
    # the object's rows ride a frame that cannot be sent at all, which is the
    # failure this arm exists to catch. The fixture carries the ADDITIVE
    # ``breakdown``/``vocabulary`` sections too (see ``_busy_spend_channels``),
    # so the yield is exercised against the whole object, not a v1-shaped
    # subset the next producer change could outgrow while this guard stayed
    # green; the post-yield residual is unchanged BY CONSTRUCTION — the key is
    # popped whole before it is measured — and the arm's bound is what proves
    # that it did not move.
    channels_store = FrontendStateStore(
        state.model_copy(update={"spend_channels": _all_year_base_fixture["busy_spend_channels"]})
    )
    channels_frame = {
        "op": "frontend_sync",
        "data": sync_wire_payload(channels_store.subscribe(lambda _u: None).sync),
    }
    channels_size = _line_bytes(channels_frame)
    assert channels_frame["data"]["snapshot"].get("spend_channels") is None, (
        "a populated spend_channels rode a frame that is already over the socket line; "
        "the last-resort yield did not fire, so the frame cannot be sent and the whole "
        "attach fails (see _yield_spend_channels_when_the_frame_has_no_room)."
    )
    assert channels_size <= _MAX_LINE_BYTES + _RELEASED_ARM_PRE_EXISTING_EXCESS_BYTES, (
        f"the populated-channel arm is {channels_size - _MAX_LINE_BYTES:,} bytes over "
        f"the {_MAX_LINE_BYTES:,}-byte line, past the fixture's own "
        f"{_RELEASED_ARM_PRE_EXISTING_EXCESS_BYTES:,} bytes of pre-existing excess. "
        f"{oversized_frame_report(channels_frame, _MAX_LINE_BYTES)}"
    )


@pytest.mark.parametrize(
    "provider,model_id",
    [
        # BOTH wire shapes, deliberately. The first version of this test used
        # only Anthropic — the one wire where `_cache_tokens_are_inside_input`
        # is False and the `max(0, input - read - write)` subtraction never
        # runs — so it could not fail on any of the four divergences review
        # round 1 found (C1). OpenAI-shaped is where that subtraction is live.
        ("anthropic", "claude-opus-4-8-20260101"),
        ("openai", "gpt-5.6-sol"),
    ],
)
def test_folding_a_jobs_receipts_does_not_change_what_it_cost(provider: str, model_id: str) -> None:
    """The per-job list is priced, so it is folded rather than capped.

    ``job_cost`` sums ``usage.cost_components``: dropping a row there would
    undercount a child's spend, which is a wrong number on screen rather than
    a large frame. Folding must therefore reproduce per-receipt pricing
    exactly — see `_folded_components` for the two operations that do not
    commute with summation and how each is handled.

    Measured against the reference machine's real roster: 14 jobs, 104
    components folding to 1, worst cost difference $0.00.
    """
    reported = [
        Usage(
            input_tokens=1_000,
            output_tokens=100,
            cache_read_tokens=400,
            usd_cost=0.25,
            provider=provider,
            model_id=model_id,
        )
        for _ in range(40)
    ]
    # No usd_cost: priced from tokens at the model's rate, which only folds
    # correctly if the tokens are summed rather than the prices.
    estimated = [
        Usage(
            input_tokens=2_000,
            output_tokens=300,
            cache_read_tokens=800,
            cache_write_tokens=100,
            provider=provider,
            model_id=model_id,
        )
        for _ in range(40)
    ]
    usage = Usage(input_tokens=1, cost_components=[*reported, *estimated])
    label = f"{provider}/{model_id}"

    before = job_cost(SimpleNamespace(usage=usage, model_label=label), default_model_label=label)
    folded = usage.model_copy(update={"cost_components": _folded_components(usage.cost_components)})
    after = job_cost(SimpleNamespace(usage=folded, model_label=label), default_model_label=label)

    assert before is not None
    assert after == pytest.approx(before)
    # Bounded by DISTINCT IDENTITIES (reported and estimated are two buckets),
    # not by call count — which is what makes it survive a deep roster.
    assert len(folded.cost_components) == 2


def test_an_oversized_frame_is_reported_with_the_field_responsible() -> None:
    """The diagnosis, not just the refusal.

    An oversized frame used to present as a slow owner: unreadable line, dead
    pump, 15 s timeout, silent degrade. The report is what makes the next
    occurrence one log line to find instead of a profiling session, so it must
    name the offending field rather than only the size.
    """
    fits = {"op": "frontend_sync", "data": {"snapshot": {"todos": []}}}
    assert oversized_frame_report(fits, _MAX_LINE_BYTES) is None

    huge = {
        "op": "frontend_sync",
        "data": {"snapshot": {"usage_components": ["x" * 40] * 40_000, "cwd": "/tmp"}},
    }
    report = oversized_frame_report(huge, _MAX_LINE_BYTES)
    assert report is not None
    assert "usage_components" in report
    assert "n=40000" in report
    assert "1,048,576" in report


@pytest.mark.asyncio
async def test_attach_succeeds_against_a_session_that_exceeded_the_old_limit(
    tmp_path: Path, monkeypatch
) -> None:
    """The end-to-end claim: this session could not be attached to before.

    Drives the real ``RuntimeServer`` over a real socket with a roster whose
    naive snapshot is ~3 MB, then fetches one child's window on demand and
    checks the rows arrive intact.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = FakeHandle()
    handle._frontend.mutate(jobs=_jobs(10, 500))
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    remote = None
    try:
        record = await _record(tmp_path)
        remote = await AttachedSession.connect(
            record, "s1", config_dir=tmp_path, takeover_factory=_never
        )
        # Attach itself is the assertion: an oversized frame never arrives, so
        # before the fix this connect timed out waiting for the sync.
        assert len(remote.frontend_state.jobs) == 10
        job = remote.jobs.get("job4")
        assert job is not None
        assert list(job.trajectory) == []
        assert job.trajectory_length == 500

        assert await remote.load_job_trajectory("job4") is True
        loaded = remote.jobs.get("job4")
        assert loaded is not None
        assert len(loaded.trajectory) == 500
        assert loaded.trajectory[0]["tool_call_id"] == "call_000000"
        assert loaded.trajectory[-1]["tool_call_id"] == "call_000499"
        # One page cannot carry 500 rows; the loader must have paged.
        pages = [call for call in handle.calls if call[0] == "job_trajectory"]
        assert len(pages) > 1
        # Unopened children stay unfetched: the whole point is that a viewer
        # pays for the page it is reading and nothing else.
        unopened = remote.jobs.get("job5")
        assert unopened is not None
        assert list(unopened.trajectory) == []
        assert unopened.trajectory_length == 500
    finally:
        if remote is not None:
            await remote.dispose()
        registrant.close()


# ---------------------------------------------------------------------------
# The WELCOME projection: the one frame with a SOFT cap and no check downstream.
#
# Everything above bounds what a session SHOULD send. This block covers the
# family that could not: ``cap_projection_frame`` spends its text tiers and
# returns the over-limit dict anyway, and ``_send_to`` used to write it raw. A
# wide enough sibling group therefore produced a line no viewer could read, and
# the session could not be opened at all (production: 113 frames over the hard
# limit for one session, max 1,254,516 B, five sidebar latches).
# ---------------------------------------------------------------------------

#: Production-shaped job ids: 12 hex chars, as ``uuid4().hex[:12]`` builds them.
#: The LENGTH is load-bearing, not decoration. ``peer_ids`` costs ~16 bytes per
#: sibling id on the wire, so a 256-wide group of THIS shape crosses the 1 MiB
#: limit while the same group with ``child-0``-style ids lands ~100 KB lower and
#: never crosses it — a fixture that quietly stopped reproducing the failing
#: frame would make the tests below pass for the wrong reason.
_SIBLING_ID_HEX = 12


def _wide_roster_projection(width: int) -> SessionProjection:
    """A flat sibling group folded by the REAL roster path.

    Built through ``SubagentComms`` + ``ProjectionFold`` rather than by hand:
    ``peer_ids`` is assigned by the fold from the comms registry, so hand-built
    rows would carry empty lists and a fixture that no longer reproduces the
    O(n^2) term at all.

    256 parallel eval children with ``parent_job_id: null`` is the production
    shape — each row lists the other 255 ids, measured at 1,044,480 B of a
    1,254,249-byte frame.
    """
    from local_operator.harness.comms import SubagentComms
    from local_operator.mobile.projection import ProjectionFold
    from local_operator.session.session import Session

    session = SimpleNamespace(jobs=SimpleNamespace(get=lambda job_id: None))
    comms = SubagentComms(cast(Session, cast(Any, session)))
    for index in range(width):
        comms.record_launch(
            f"{index:0{_SIBLING_ID_HEX}x}",
            f"osworld-eval-{index}",
            prompt="Analyse the episode and click the correct element " * 4,
        )
    fold = ProjectionFold(SessionProjection(session_id="s1", pid=1))
    fold.set_subagent_details(comms)
    projection = fold.projection
    # Realistic outcome text: the shape that measured multi-MB payloads on the
    # real session, so the fixture's non-derived part has production weight and
    # the derived term has to fight for its share of the limit.
    for row in projection.subagents:
        row.result_text = "observed the agent fail to click the correct element " * 4
        row.elapsed_s = 12.5
    return projection


def _derived_graph_bytes(rows: Sequence[SubagentRow]) -> int:
    """What the O(n^2) roster term costs on the wire, exactly as serialized."""
    return sum(len(json.dumps(row.peer_ids).encode()) for row in rows)


@pytest.mark.asyncio
async def test_a_flat_sibling_group_is_no_longer_an_unopenable_session(
    tmp_path: Path, monkeypatch
) -> None:
    """The end-to-end claim: this session could not be attached to at all.

    The welcome ``projection`` frame was the one family with a SOFT cap — it
    spent its text tiers and returned the over-limit dict anyway — and nothing
    downstream checked it, so this roster wrote a line past the limit. The
    client's ``readline`` raised over it, its pump died, and every retry died
    the same way; the operator's report was "it keeps timing out no matter how
    much I switch back and forth".

    Driven against the REAL server over a REAL socket through the REAL
    ``AttachedSession.connect`` — the sidebar's own attach path — with every
    frame the server is about to write recorded, so "no unreadable frame" is
    asserted on what actually left the handoff point rather than on a size
    computed here. The roster's own assertions are read off a DAEMON dial: a
    full-TUI attach is no longer handed a projection to be fatal, so the client
    that renders one is the one this case can still be about.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = FakeHandle()
    handle._projection = _wide_roster_projection(256)

    # The fixture must still reproduce the fatal frame. Two structural facts do
    # it: the whole frame is over the limit before any text is counted, and the
    # derived graph ALONE is ~1 MB — no text tier could have rescued it, which
    # is why the tier that sheds the graph is the fix. (Measured on the pre-fix
    # tree for this shape: naive 1,351,271 B, and 1,178,727 B after every text
    # tier, against a 1,048,576 B limit.)
    naive = _line_bytes({"op": "projection", "data": handle._projection.to_json()})
    derived = _derived_graph_bytes(handle._projection.subagents)
    assert naive > _MAX_LINE_BYTES, (
        f"the fixture no longer reproduces the unreadable welcome: {naive:,} B is "
        f"inside the {_MAX_LINE_BYTES:,} B limit"
    )
    assert derived > 1_000_000, (
        "the fixture no longer reproduces WHY this was fatal: without an O(n^2) "
        f"derived graph ({derived:,} B here) the text tiers could have fitted it"
    )

    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    written: list[dict[str, Any]] = []
    original_send = registrant._send_to

    async def recording_send(conn, frame):  # noqa: ANN001, ANN202
        written.append(frame)
        return await original_send(conn, frame)

    registrant._send_to = recording_send  # type: ignore[assignment]
    viewer = None
    daemon_writer = None
    try:
        record = await _record(tmp_path)
        viewer = await AttachedSession.connect(
            record, "s1", config_dir=tmp_path, takeover_factory=_never
        )
        # The attach IS the assertion: before the fix this raised "owner sent a
        # frame too large to read" on every attempt.
        assert not viewer.is_cold

        oversize = [
            (frame.get("op"), _line_bytes(frame))
            for frame in written
            if _line_bytes(frame) > _MAX_LINE_BYTES
        ]
        assert not oversize, f"the owner offered the wire an unreadable frame: {oversize}"

        # AND THE ATTACH CANNOT MEET THIS FRAME AT ALL ANY MORE: its welcome is
        # identity-only, so there is no roster on it to be unfittable. That is the
        # other half of the fix, and it is why the case below is driven through
        # the DAEMON — the client that does render a projection, and the one the
        # ceiling's own case is about.
        attach_welcome = next(frame for frame in written if frame.get("op") == "welcome")
        assert attach_welcome["data"]["subagents"] == []

        # The roster survived as a roster — the shed tier, not the identity-row
        # tier, is what should have fitted this frame, and every row keeps the
        # parent edge the shed fields are derived from.
        daemon_reader, daemon_writer = await _dial_daemon(record)
        welcome = json.loads(await asyncio.wait_for(daemon_reader.readline(), timeout=5))
        assert welcome["op"] == "projection", welcome
        assert (
            _line_bytes(welcome) <= _MAX_LINE_BYTES
        ), "the daemon was handed a welcome its own reader cannot read"
        rows = welcome["data"]["subagents"]
        assert len(rows) == 256
        assert all(row.get("peer_ids") == [] for row in rows)
        assert all("parent_job_id" in row for row in rows)
        assert all(row["label"] for row in rows)
    finally:
        if viewer is not None:
            await viewer.dispose()
        if daemon_writer is not None:
            daemon_writer.close()
        registrant.close()


@pytest.mark.asyncio
async def test_a_genuinely_unfittable_welcome_still_opens_the_session(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """The ceiling's own case, driven through the real attach.

    A roster whose IDENTITY rows are still over the line limit is unfittable by
    every tier — the labels are what is left once the derived graph is shed — so
    the cap does exactly what its warning says and returns an over-limit frame.
    That is the case the ceiling exists for: the welcome is replaced by the
    identity-only projection, whose whole job is the client's identity check,
    and the canonical state rides the ``frontend_sync`` that follows on the same
    connection. The session stays OPENABLE instead of dying on a line nobody can
    read.

    Driven through ``AttachedSession.connect`` rather than a synthetic peer, because
    a substitute that cannot satisfy the client's own identity check would not be
    worth having — and, since a full-TUI attach now receives no projection at all,
    the substitution itself is observed on the DAEMON, which is the client that
    renders one (``_dial_daemon``).
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = FakeHandle()
    projection = _wide_roster_projection(256)
    projection.conversation_name = "osworld"
    for row in projection.subagents:
        # Identity rows keep their LABEL: a label this size is what makes the
        # frame unfittable after every tier has fired.
        row.label = "osworld-eval-" + "x" * 4_600
    handle._projection = projection

    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    substitutions: list[dict[str, Any]] = []
    original_readable = registrant._readable_frame

    def recording_readable(conn, frame, size):  # noqa: ANN001, ANN202
        """Record what the ceiling decided to substitute, if anything."""
        replacement, close_reason = original_readable(conn, frame, size)
        if replacement is not None:
            substitutions.append(replacement)
        return replacement, close_reason

    registrant._readable_frame = recording_readable  # type: ignore[assignment]
    viewer = None
    daemon_writer = None
    try:
        # The precondition, asserted rather than assumed: this roster is over the
        # line limit even after EVERY cap tier, which is what makes the welcome
        # unrunnable (the tier-6 identity rows below are what the cap returns).
        from local_operator.mobile.projection import cap_projection_frame

        capped, degraded = cap_projection_frame(projection)
        assert degraded is True
        assert (
            _line_bytes({"op": "projection", "data": capped}) > _MAX_LINE_BYTES
        ), "the fixture must be unfittable after every tier, including the shed"
        assert all("label" in row for row in capped["subagents"])

        record = await _record(tmp_path)
        with caplog.at_level(logging.ERROR, logger="local_operator.session.runtime.server"):
            viewer = await AttachedSession.connect(
                record, "s1", config_dir=tmp_path, takeover_factory=_never
            )
        # THE ATTACH NO LONGER MEETS THIS FRAME AT ALL, so the ceiling has nothing
        # to do for it: its welcome is the identity-only payload already, and a
        # session that cannot be handed an unfittable projection cannot be killed
        # by one. That is a second half of the fix, and it is why the assertion
        # below moves to the client that DOES render a projection.
        assert not viewer.is_cold
        assert substitutions == [], (
            "the attach was handed a projection for the ceiling to substitute — its "
            "welcome is supposed to carry no payload at all"
        )

        with caplog.at_level(logging.ERROR, logger="local_operator.session.runtime.server"):
            daemon_reader, daemon_writer = await _dial_daemon(record)
            welcome = json.loads(await asyncio.wait_for(daemon_reader.readline(), timeout=5))
        # The client read a frame it could parse and identify, so the substitute
        # reached the wire; the identity-only payload is what it was.
        assert substitutions, "the ceiling never ran on the welcome"
        assert (
            welcome == substitutions[0]
        ), "the frame the ceiling decided on is not the frame the peer read"
        assert welcome["op"] == "projection"
        assert welcome["data"]["session_id"] == "s1"
        assert welcome["data"]["conversation_name"] == "osworld"
        assert welcome["data"]["kind"] == "tui"
        assert welcome["data"]["subagents"] == []
        assert welcome["data"]["transcript"] == []
        assert welcome["data"]["pending"] is None
        assert (
            _line_bytes(welcome) <= _MAX_LINE_BYTES
        ), "the substitute itself is unreadable, which is the defect it exists to fix"
        # The WELCOME branch is the one that ran: a repaint would have been
        # dropped instead (see the family test), and its log line says so.
        assert "refusing to write an unreadable projection" in caplog.text
        assert "unreadable projection repaint" not in caplog.text
    finally:
        if viewer is not None:
            await viewer.dispose()
        if daemon_writer is not None:
            daemon_writer.close()
        registrant.close()


@pytest.mark.asyncio
async def test_the_send_ceiling_never_writes_an_unreadable_frame(
    tmp_path: Path, monkeypatch
) -> None:
    """``_send_to`` is the single choke point, so the limit is enforced THERE.

    A cap that is a contract for one family, plus a downstream check for two
    others, still leaves the next unbounded field free to kill the socket — and
    the failure presents as a slow owner rather than a bug, which is what made
    the original defect expensive. So this feeds a synthetic ~2 MiB frame of
    every family through the real ``_send_to`` over a real socket and asserts on
    the WIRE, read with a bare reader: whatever the server decided to send, no
    line may exceed the limit, and each family's decision is the documented one.

    Nothing here depends on a roster shape or a session snapshot: this is the
    regression guard that survives whatever grows next.
    """
    from local_operator.session.runtime.server import _MAX_LINE_BYTES as limit

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = FakeHandle()
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    reader = writer = None
    try:
        record = await _record(tmp_path)
        # A reader limit far above the server's, so a line the peer could not
        # read is still readable HERE and can be asserted on instead of
        # raising inside the test.
        reader, writer = await asyncio.open_connection(
            "127.0.0.1", record.control_port, limit=8 * limit
        )
        writer.write(json.dumps({"key": record.control_key, "client": "daemon"}).encode() + b"\n")
        await writer.drain()
        runtime_loop = registrant._loop
        assert runtime_loop is not None

        async def _send(frame: dict[str, Any]) -> None:
            # ``start()`` hosts the runtime on its own thread, so the test hops
            # to that loop the way every other caller of a server coroutine
            # does.
            await asyncio.wrap_future(
                asyncio.run_coroutine_threadsafe(registrant._send_to(conn, frame), runtime_loop)
            )

        async def _read_line() -> dict[str, Any] | None:
            raw = await asyncio.wait_for(reader.readline(), timeout=5)
            if not raw:
                return None
            assert len(raw) <= limit, (
                f"the owner wrote a {len(raw):,}-byte line; the peer's readline raises "
                f"past {limit:,} B, and the raise killed its pump"
            )
            return json.loads(raw.decode())

        welcome = await _read_line()
        assert welcome is not None and welcome.get("op") in ("projection", "welcome")
        # The welcome above is the proof the connection is REGISTERED; taking
        # the server-side handle before it would race the auth frame.
        conn = next(iter(registrant._clients.values()))

        filler = "x" * (limit + 1_000_000)

        # 1. A reply: somebody is waiting for it, so it arrives as the error
        #    frame that names the oversize instead of as silence.
        await _send({"op": "result", "req": 77, "data": {"blob": filler}})
        line = await _read_line()
        assert line is not None and line.get("op") == "error"
        assert line.get("req") == 77
        assert "socket line limit" in str(line.get("message"))

        # 2. Relay traffic: degraded by its own belt at enqueue, degraded again
        #    here if a future caller bypasses it.
        await _send(
            {
                "op": "frontend_update",
                "data": {"epoch": "e", "sequence": 1, "changes": {"cwd": filler}},
            }
        )
        line = await _read_line()
        assert line is not None and line.get("op") == "frontend_update"
        assert line["data"].get("degraded") is True

        # 3. ``event`` is the family the module docstring records as the one
        #    that killed a socket outright (1,129,319 bytes from ONE 1 MB
        #    transcript row), and its stand-in must still be a VALID frame of
        #    its own op: ``deserialize_event`` requires a ``type``.
        await _send({"op": "event", "data": {"type": "tool_execution_end", "result": filler}})
        line = await _read_line()
        assert line is not None and line.get("op") == "event"
        assert line["data"].get("type") == "notice"

        # 4. A MID-STREAM repaint that cannot fit is dropped, never blanked: no
        #    canonical sync follows a repaint, so an identity-only payload would
        #    replace the phone's good state with an empty session and leave the
        #    daemon's version fence as the only thing standing in the way. (The
        #    WELCOME case is the one that DOES blank, and it is driven through
        #    ``AttachedSession.connect`` in the test below.) The ordering here is
        #    the assertion: the next frame the peer sees is the marker, so the
        #    repaint produced NO line at all.
        await _send({"op": "projection", "data": {"session_id": "s1", "subagents": [filler]}})
        await _send({"op": "result", "req": 91, "data": {"ok": True}})
        line = await _read_line()
        assert line is not None and line.get("op") == "result"
        assert line.get("req") == 91

        # 5. An op with no readable substitute is dropped (never written raw),
        #    and the connection survives it.
        await _send({"op": "mystery_op", "data": {"blob": filler}})
        await _send({"op": "result", "req": 92, "data": {"ok": True}})
        line = await _read_line()
        assert line is not None and line.get("op") == "result"
        assert line.get("req") == 92

        # 6. The connect-time ``frontend_sync`` PUSH has no ``req``, so there is
        #    nobody to answer — and a viewer left waiting on a base that never
        #    comes reports the owner as unresponsive 15 s later, which is the
        #    misdiagnosis this class of bug is made of. So it closes: the peer
        #    fails at once, and the ERROR log carries the field-level diagnosis.
        await _send(
            {"op": "frontend_sync", "data": {"epoch": "e", "sequence": 0, "snapshot": filler}}
        )
        line = await _read_line()
        assert line is not None and line.get("op") == "error"
        assert (
            await _read_line() is None
        ), "the connection must end rather than leave the viewer waiting out its sync envelope"
    finally:
        if writer is not None:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
        registrant.close()


@pytest.mark.parametrize("invalidate", ["", "epoch", "removed", "identity"])
@pytest.mark.asyncio
async def test_watched_todo_fetch_cannot_roll_back_newer_state(tmp_path, monkeypatch, invalidate):
    import threading

    entered, release = threading.Event(), threading.Event()

    def plan(text):  # noqa: ANN001, ANN202
        return [{"name": "Work", "items": [{"text": text, "status": "pending", "reason": ""}]}]

    class DetailHandle(FakeHandle):
        async def job_trajectory(self, job_id, offset, limit):  # noqa: ANN001, ANN202
            page = await super().job_trajectory(job_id, offset, limit)
            snapshot = self._frontend.state
            job = next(row for row in snapshot.jobs if row.id == job_id)
            page.update(
                detail_job_id=job_id,
                detail_session_id=job.session_id,
                detail_epoch=snapshot.epoch,
                detail_sequence=snapshot.sequence,
                todos=job.model_dump(mode="json")["todos"],
            )
            entered.set()
            await asyncio.to_thread(release.wait, 10)
            return page

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = DetailHandle()
    jobs = [
        row.model_copy(update={"session_id": f"child-{i}", "todos": plan("Earlier")})
        for i, row in enumerate(_jobs(2, 1))
    ]
    handle._frontend.mutate(jobs=jobs)
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    remote = None
    try:
        remote = await AttachedSession.connect(
            await _record(tmp_path), "s1", config_dir=tmp_path, takeover_factory=_never
        )

        def todos_for(job_id: str):  # noqa: ANN202
            assert remote is not None
            job = remote.jobs.get(job_id)
            assert job is not None
            return job.todos

        assert todos_for("job0") is None
        loading = asyncio.create_task(remote.load_job_trajectory("job0"))
        assert await asyncio.to_thread(entered.wait, 10)
        changed = asyncio.Event()
        subscription = remote.subscribe_frontend(lambda _: changed.set())
        try:
            updated = [job.model_copy(update={"todos": plan("Newer")}) for job in jobs]
            handle._frontend.mutate(jobs=updated)
            await asyncio.wait_for(changed.wait(), 10)
            assert todos_for("job0") == plan("Newer")
            assert todos_for("job1") is None
            state = remote.frontend_state
            if invalidate == "epoch":
                remote._install_frontend(state.model_copy(update={"epoch": "new-owner"}))
            elif invalidate == "removed":
                remote._install_frontend(state.model_copy(update={"jobs": []}))
            elif invalidate == "identity":
                remote._install_frontend(
                    state.model_copy(
                        update={
                            "jobs": [
                                row.model_copy(update={"session_id": "resumed-child"})
                                for row in state.jobs
                            ]
                        }
                    )
                )
            release.set()
            assert await loading is (not bool(invalidate))
            if not invalidate:
                assert todos_for("job0") == plan("Newer")
                changed.clear()
                handle._frontend.mutate(jobs=[job.model_copy(update={"todos": []}) for job in jobs])
                await asyncio.wait_for(changed.wait(), 10)
                assert todos_for("job0") == []
        finally:
            subscription.unsubscribe()
    finally:
        release.set()
        if remote is not None:
            await remote.dispose()
        registrant.close()


@pytest.mark.asyncio
async def test_live_appends_reach_only_the_watched_job(tmp_path: Path, monkeypatch) -> None:
    """``watch_job`` is what makes the delta stream affordable."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = FakeHandle()
    handle._frontend.mutate(jobs=_jobs(2, 1))
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    remote = None
    try:
        record = await _record(tmp_path)
        remote = await AttachedSession.connect(
            record, "s1", config_dir=tmp_path, takeover_factory=_never
        )
        assert await remote.load_job_trajectory("job0") is True

        handle._frontend.mutate(jobs=_jobs(2, 4))
        for _ in range(100):
            watched = remote.jobs.get("job0")
            if watched is not None and len(watched.trajectory) == 4:
                break
            await asyncio.sleep(0.02)

        watched = remote.jobs.get("job0")
        assert watched is not None
        assert len(watched.trajectory) == 4, "appends for the open page must arrive"
        unwatched = remote.jobs.get("job1")
        assert unwatched is not None
        assert list(unwatched.trajectory) == [], "an unopened page must cost nothing"
        # The count still tells the truth for the job nobody is watching.
        assert unwatched.trajectory_length == 4
    finally:
        if remote is not None:
            await remote.dispose()
        registrant.close()


@pytest.mark.asyncio
async def test_the_turn_end_checkpoint_does_not_grow_with_the_conversation() -> None:
    """The transcript pays for this row once per turn, forever.

    The attach frame is only half the budget the unbounded lists blew. The
    same state is appended to the transcript at EVERY turn end, so a list that
    grows with conversation length is re-serialized in full on every turn:
    quadratic. On the reference machine those rows were 64.3% of a 103 MB
    transcript, and ``usage_components`` alone was 48.2% of the whole file.

    Asserted as a RATIO between an early and a late checkpoint rather than as
    an absolute size, so the test states the property (the row stops growing)
    instead of pinning a byte count that legitimate new fields would break.
    """

    class _Transcript:
        def __init__(self) -> None:
            self.rows: list[int] = []

        async def append_custom(
            self, _custom_type: str, details: dict[str, Any], *, preserve_mtime: bool = False
        ) -> None:
            # ``preserve_mtime`` mirrors the real writer: ``checkpoint`` forwards
            # the bookkeeping request (the closing row passes it), so a double
            # without the keyword fails on the parameter rather than on the size
            # this test is about.
            assert preserve_mtime is False, "a turn-end checkpoint is not bookkeeping-exempt"
            self.rows.append(len(json.dumps(details).encode()))

    store = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="e1"))
    session = SimpleNamespace(effective_model=_priced_spec())
    transcript = _Transcript()

    for turn in range(40):
        for call in range(20):
            store.accrue_usage(session, _receipt(turn * 20 + call))
        await store.checkpoint(transcript)

    # Compared between two points that are BOTH past the cap's saturation
    # point, because the row legitimately grows while the bounded tail is
    # still filling. What must not happen is continued growth after that.
    settled, late = transcript.rows[19], transcript.rows[-1]
    assert late <= settled * 1.05, (
        f"the checkpoint grew from {settled:,} to {late:,} bytes between turn 20 "
        "and turn 40; something in the durable state accumulates with "
        "conversation length and is re-written in full on every turn"
    )


def test_the_roster_text_budget_is_shared_rather_than_per_row() -> None:
    """A per-row cap alone moves the threshold; a shared budget closes it.

    The defect this guards (review round 1, C4) is that ``jobs`` grew the frame
    linearly with roster depth — ~130 settled children with 4 KB of text each
    overflowed the limit with no receipt involved. Capping each row's text is
    not sufficient on its own: it lowers the constant and leaves the growth.

    Asserted as the STRUCTURAL property rather than a byte count: doubling the
    roster must not double the text on the wire. Rows are never dropped, so
    every child is still described.
    """

    def _text_bytes(count: int) -> tuple[int, int]:
        jobs = [
            job.model_copy(update={"result_text": "r" * 8_000, "prompt": "p" * 8_000})
            for job in _jobs(count, 0)
        ]
        store = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="e1", jobs=jobs))
        rows = sync_wire_payload(store.subscribe(lambda _u: None).sync)["snapshot"]["jobs"]
        text = sum(len(row.get("result_text") or "") + len(row.get("prompt") or "") for row in rows)
        return len(rows), text

    shallow_rows, shallow_text = _text_bytes(20)
    deep_rows, deep_text = _text_bytes(200)

    # Every child is present at both depths: a dropped row would read as a
    # child that never ran, which the reader cannot tell from the truth.
    assert shallow_rows == 20
    assert deep_rows == 200

    # PER-ROW text must SHRINK as the roster deepens — that is the shared
    # budget working. Without it each row keeps its full per-field cap and the
    # per-row figure is flat while the total climbs linearly.
    assert deep_text / deep_rows < shallow_text / shallow_rows / 2, (
        f"per-row text was {shallow_text / shallow_rows:,.0f} chars at 20 rows and "
        f"{deep_text / deep_rows:,.0f} at 200; the budget is not being shared"
    )

    # The residual is stated rather than hidden: because rows are never dropped
    # and each keeps a legible floor, total text still rises with depth, just
    # far below linear. 10x the roster costs well under 10x the text.
    assert deep_text < shallow_text * 10 * 0.5, (
        f"text grew from {shallow_text:,} to {deep_text:,} chars over a 10x deeper "
        "roster; that is close enough to linear that the budget is not binding"
    )


@pytest.mark.parametrize(
    "case,provider,rows",
    [
        # The four divergences review round 1 reproduced (C1). Each one made
        # the folded total differ from the per-receipt total, and none could
        # be caught by a single-identity Anthropic fixture.
        (
            "negative usd_cost is rejected by _usage_cost, so it must not fold "
            "into the reported bucket",
            "anthropic",
            [{"usd_cost": 0.30}, {"usd_cost": -1.0}],
        ),
        (
            "non-finite usd_cost (json Infinity is wire-reachable) likewise",
            "anthropic",
            [{"usd_cost": 0.30}, {"usd_cost": float("inf")}],
        ),
        (
            "a negative token count ('-1 for unknown') is floored per receipt, "
            "and max(0,a)+max(0,b) != max(0,a+b)",
            "anthropic",
            [{"input_tokens": 1_000}, {"input_tokens": -1}],
        ),
        (
            "openai-shaped, cache_read > input on ONE receipt: the per-receipt "
            "subtraction floors at zero and does not commute",
            "openai",
            [
                {"input_tokens": 1_000, "cache_read_tokens": 200},
                {"input_tokens": 50, "cache_read_tokens": 900},
            ],
        ),
    ],
)
def test_folding_malformed_receipts_still_prices_identically(
    case: str, provider: str, rows: list[dict[str, Any]]
) -> None:
    """Folding must agree with per-receipt pricing on MALFORMED input too.

    `clients.py` sanitises negatives and non-finites at the wire, so these
    shapes need a malformed stored checkpoint or a non-wire producer rather
    than a live provider response — but the checkpoint on disk is exactly an
    untrusted stored input, and "lossless" was stated unconditionally. These
    are the cases that falsified it.
    """
    model_id = "claude-opus-4-8-20260101" if provider == "anthropic" else "gpt-5.6-sol"
    components = [
        Usage(output_tokens=100, provider=provider, model_id=model_id, **row) for row in rows
    ]
    label = f"{provider}/{model_id}"

    def _price(items: list[Usage]) -> float | None:
        total = 0.0
        for item in items:
            one = job_cost(
                SimpleNamespace(usage=item, model_label=label), default_model_label=label
            )
            if one is None:
                return None
            total += one
        return total

    before = _price(components)
    after = _price(list(_folded_components(components)))
    assert before is not None and after is not None
    assert after == pytest.approx(before, abs=1e-9), case


@pytest.mark.asyncio
async def test_an_unreadable_frame_fails_fast_instead_of_waiting_out_the_timeout(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """The user must not sit through 15 s of silence for a frame we cannot read.

    Making the pump honest internally was only half the fix: `_await_frontend`
    still waited out its full 15 s timeout, because nothing failed the pending
    future when the connection died (UX round 1, U2). The oversized frame is
    known unreadable within milliseconds, so the wait must end then — and the
    reason must be the one the pump produced, not a generic timeout, or the
    copy that explains what happened never reaches a surface (design round 1,
    D5).

    Driven against the REAL server over a REAL socket with a genuinely
    oversized frame, because the bug is in how the two halves interact.

    REWRITTEN when ``_send_to`` grew its ceiling. The owner no longer writes the
    unreadable line at all, so the client's ``OVERSIZED_FRAME_REASON`` is not
    reachable here any more — and an unfittable connect-time ``frontend_sync``
    has no ``req``, so there is no requester to answer with an error frame
    either. The server therefore closes, and the peer's reason is its own
    disconnect (``attach_client``'s pump default). Both properties this test
    exists for still hold: the wait ends at once, and it does NOT end in the
    15 s "owner did not send its state" misdiagnosis that made a hard bug look
    like a slow owner. The field-level diagnosis moved to the server's ERROR
    log, so this asserts that line too — losing the copy without gaining the
    log line would be a net loss of diagnosis, which is what the rewrite must
    not become.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = FakeHandle()
    # Defeat the wire bounds deliberately: an extra field the stripper does not
    # know about, carrying more than the line limit. This is the shape of the
    # NEXT unbounded field, which is exactly what must not hang.
    handle._frontend.mutate(cwd="x" * (_MAX_LINE_BYTES + 1024))
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    try:
        record = await _record(tmp_path)
        started = asyncio.get_running_loop().time()
        with caplog.at_level(logging.ERROR, logger="local_operator.session.runtime.server"):
            with pytest.raises(ConnectionError) as caught:
                await AttachedSession.connect(
                    record, "s1", config_dir=tmp_path, takeover_factory=_never
                )
        elapsed = asyncio.get_running_loop().time() - started

        # The 15 s sync timeout is the backstop for a silent owner, not the
        # budget for a failure we already detected. Generous bound: the claim
        # is "does not wait out the timeout", not a performance figure.
        assert elapsed < 5.0, (
            f"an unreadable frame took {elapsed:.1f}s to report; the connection died "
            "immediately and the wait should have ended with it"
        )
        # The owner refuses the frame, so this side never sees an overrun — and
        # what it does see must be the disconnect, not the owner blamed for
        # being slow.
        assert str(caught.value) == "owner exited", (
            f"the failure reported {caught.value!r}; the owner closed the connection "
            "rather than write an unreadable frame, and that is what the viewer "
            "must report"
        )
        # The diagnosis the client can no longer produce.
        logged = caplog.text
        assert "frontend_sync does not fit" in logged
        assert "cwd=1,049" in logged, "the ERROR must name the field that grew"
        assert f"{_MAX_LINE_BYTES:,}-byte socket line limit" in logged
    finally:
        registrant.close()


def test_the_loop_goal_is_clipped_where_it_enters_the_state() -> None:
    """`goal` is bounded by the producer, not merely by the fixture above.

    The frame guard asserted against a 2,000-char goal while nothing enforced
    2,000: `GoalLoop.start` took the slash argument verbatim, bounded only by
    the desktop route's `max_length=200_000`. The guard was therefore testing a
    limit that did not exist, and an oversized attach frame is a DROPPED LINE --
    a session that cannot be attached to (review round 2, MINOR-1).
    """
    import asyncio

    from local_operator.session.goal_loop import GoalLoop

    async def start_a_huge_goal() -> dict[str, object]:
        async def never_runs(_text: str) -> str:
            # The loop is cancelled before a turn completes; this exists to
            # satisfy the judge signature, not to be called.
            raise AssertionError("the loop should not reach its judge")

        loop = GoalLoop(
            prompt=lambda _text: asyncio.sleep(0),
            judge=never_runs,
            abort=lambda: None,
            changed=lambda _state: None,
        )
        # The largest value the ROUTE accepts, which is what the producer must
        # defend against -- two orders of magnitude past the guard's fixture.
        state = loop.start("G" * 200_000, "")
        await loop.cancel()
        return state

    state = asyncio.run(start_a_huge_goal())
    assert len(str(state["goal"])) == LOOP_GOAL_CHARS


def _catalogue_frame(rows: int, jobs: int = 0) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(frame, snapshot)`` for a session offering ``rows`` models."""
    state = FrontendSessionState(
        session_id="s1",
        epoch="e1",
        jobs=_jobs(jobs, 50) if jobs else [],
        model_catalogue=[_catalogue_row(index) for index in range(rows)],
    )
    store = FrontendStateStore(state)
    payload = sync_wire_payload(store.subscribe(lambda _u: None).sync)
    return {"op": "frontend_sync", "data": payload}, payload["snapshot"]


def test_a_real_providers_catalogue_rides_the_wire_whole() -> None:
    """The bound must not cost the picker models a provider actually lists.

    The reason this file's guard cannot be satisfied with a flat cap. Sizing a
    constant cap against the 200-child worst case below yields ~241 rows, which
    would hide two thirds of a real provider's list to make a fixture pass —
    the same defect as trimming the fixture, one level down. So the budget is
    residual, and this is the half that keeps it honest: an ordinary session
    (the deepest roster observed on the reference machine is 19) sends every
    row, flag clear, at both a real provider's ~600 and the 1,410 one QA
    backend published.
    """
    for rows in (600, 1_410):
        frame, snapshot = _catalogue_frame(rows, jobs=19)
        assert len(snapshot["model_catalogue"]) == rows, rows
        assert snapshot["model_catalogue_truncated"] is False, rows
        assert _line_bytes(frame) < _MAX_LINE_BYTES, rows


def test_a_catalogue_too_large_for_the_frame_is_clipped_and_says_so() -> None:
    """Clipping is bounded, ordered, and never silent.

    A short list that claims to be complete is the failure the flag exists for:
    the picker would say "these are your models" while omitting hundreds, and
    the user would conclude a model they can really switch to does not exist.
    """
    frame, snapshot = _catalogue_frame(5_000, jobs=200)
    kept = snapshot["model_catalogue"]
    assert _line_bytes(frame) < _MAX_LINE_BYTES
    assert len(kept) < 5_000
    assert snapshot["model_catalogue_truncated"] is True
    # A PREFIX in the owner's order, not an arbitrary slice: that order is the
    # one the picker renders, so the rows kept are the most relevant ones.
    assert kept == [_catalogue_row(index) for index in range(len(kept))]
    # Never emptied. An empty picker claims the session can switch to nothing,
    # which is the same undetectable lie as a silently short list.
    assert len(kept) >= MODEL_CATALOGUE_FLOOR_ROWS


def test_a_clipped_catalogue_still_fits_the_rpc_reply_envelope() -> None:
    """The clipper's budget must cover the envelope the RPC reply adds.

    The binary search measures the payload through one mirror of the wire, but
    a ``frontend_sync`` RPC replies in ``{"op": "result", "req": <seq>,
    "data": ...}`` — a few bytes larger than the push frame the mirror
    described. When the search parked the line within that delta of the cap,
    the real reply measured over it and the handler degraded a perfectly good
    display page to ``full_required`` to pay for bytes the envelope — not the
    page — had added; the follower then strict-replayed and a cursor its local
    journal lacked turned the degrade into an error. Pinned by measuring the
    clipped payload in the reply envelope itself, with a ``req`` no attach
    will outgrow.
    """
    _frame, snapshot = _catalogue_frame(5_000, jobs=200)
    assert snapshot["model_catalogue_truncated"] is True
    # The REAL reply shape: the RPC returns the whole clipped payload, so the
    # envelope is measured around exactly what the handler serializes back.
    payload = _frame["data"]
    reply = {"op": "result", "req": 9_999_999_999, "data": payload}
    assert len(json.dumps(reply).encode()) + 1 < _MAX_LINE_BYTES


def test_an_untruncated_catalogue_leaves_the_flag_alone() -> None:
    """The flag describes the list that SHIPPED, so it stays false when whole."""
    _frame, snapshot = _catalogue_frame(10)
    assert snapshot["model_catalogue"] and snapshot["model_catalogue_truncated"] is False


def test_an_oversized_frame_does_not_call_a_complete_catalogue_partial() -> None:
    """An oversized frame is not evidence that the catalogue was clipped.

    When the overflow comes from other fields and the catalogue already sits at
    or below :data:`MODEL_CATALOGUE_FLOOR_ROWS`, the search keeps every row. The
    flag is set before the search so each measurement pays for the key that
    ships, so without withdrawing it the reader would be told models are missing
    when none are -- the same lie as a silently short list, inverted, sending
    the user hunting for a model that was never omitted.
    """
    # The overflow has to come from a field the wire does NOT budget, or the
    # branch under test is never entered: the roster is text-budgeted, so even
    # 800 jobs reach only ~519 KB. Todos are unbounded, which is also how a
    # real session gets here.
    state = FrontendSessionState(
        session_id="s1",
        epoch="e1",
        todos=[
            TodoPhaseState(
                name="p" * 200,
                items=[TodoItemState(text="t" * 300) for _ in range(6)],
            )
            for _ in range(600)
        ],
        model_catalogue=[_catalogue_row(index) for index in range(MODEL_CATALOGUE_FLOOR_ROWS)],
    )
    store = FrontendStateStore(state)
    payload = sync_wire_payload(store.subscribe(lambda _update: None).sync)
    snapshot = payload["snapshot"]

    # The fixture must actually overflow, or this test proves nothing.
    frame_bytes = len(json.dumps({"op": "frontend_sync", "data": payload}).encode()) + 1
    assert frame_bytes > _MODEL_CATALOGUE_LINE_LIMIT, frame_bytes

    assert len(snapshot["model_catalogue"]) == MODEL_CATALOGUE_FLOOR_ROWS
    assert snapshot.get("model_catalogue_truncated", False) is False


def test_the_catalogue_budget_tracks_the_socket_line_limit() -> None:
    """The mirrored limit must equal the reader's, or the budget is fiction.

    ``frontend_state`` cannot import ``runtime.server`` (server imports it), so
    the limit is mirrored. This is the pin that keeps the copy honest.
    """
    assert _MODEL_CATALOGUE_LINE_LIMIT == _MAX_LINE_BYTES


def test_the_client_read_limit_tracks_the_socket_line_limit() -> None:
    """The reader's limit must equal the writer's, or one side is wrong.

    Same pin as the catalogue budget above, for the third copy of this value.
    ``attach_client`` declares its own ``_READ_LIMIT_BYTES`` because the
    transport is deliberately import-light, so nothing but this assertion keeps
    the two honest. Drift IS caught today, but only incidentally, by e2e tests
    whose failure message never names the cause: a client limit BELOW the
    server's turns a legal frame into "owner sent a frame too large to read",
    and one ABOVE it means the guard this module tests stops matching what the
    reader will actually refuse.
    """
    assert _READ_LIMIT_BYTES == _MAX_LINE_BYTES


@pytest.mark.asyncio
async def test_attach_succeeds_against_an_owner_offering_thousands_of_models(
    tmp_path: Path, monkeypatch
) -> None:
    """End to end over a real socket: a huge catalogue attaches, and says it clipped.

    The serialization tests above measure the frame; this one proves the claim
    that matters — that a viewer can actually CONNECT to an owner whose model
    catalogue would otherwise overflow the control socket's line. Before the
    wire bound this frame was silently dropped by the reader, so the connect
    timed out and degraded to a cold session (the failure mode
    ``oversized_frame_report`` exists to explain).
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = FakeHandle()
    handle._frontend.mutate(
        jobs=_jobs(200, 500),
        model_catalogue=[_catalogue_row(index) for index in range(5_000)],
    )
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    remote = None
    try:
        record = await _record(tmp_path)
        remote = await AttachedSession.connect(
            record, "s1", config_dir=tmp_path, takeover_factory=_never
        )
        # The attach completing at all is the assertion.
        catalogue = remote.frontend_state.model_catalogue
        assert 0 < len(catalogue) < 5_000
        assert remote.frontend_state.model_catalogue_truncated is True
        # The rows that survived are usable, in the owner's own order.
        assert catalogue[0] == _catalogue_row(0)
        assert remote.runtime_model_catalogue()[0]["model_id"] == _catalogue_row(0)["model_id"]
    finally:
        if remote is not None:
            await remote.dispose()
        registrant.close()


@pytest.mark.asyncio
async def test_an_oversized_delta_keeps_the_socket_and_the_follower_resyncs(
    tmp_path: Path, monkeypatch
) -> None:
    """End to end over a REAL socket: the connection survives AND state recovers.

    The serialization tests above prove the frame validates. This one proves the
    two claims that actually matter to the operator, neither of which a shape
    assertion can reach:

    1. The socket stays up. Before the fix the follower's ``model_validate``
       raised, the pump's catch-all named it ``owner frame could not be
       applied`` and dropped the connection — the reported failure.
    2. The follower ends up with the owner's CANONICAL state, not silently
       stale state. The degraded frame consumed a sequence, so the gap check
       stays satisfied forever; without a forced re-snapshot the viewer would
       keep a title from before the shed delta and never learn otherwise. That
       is the difference between a fixed bug and a hidden one.

    The fixture degrades a DELTA while leaving the snapshot small — a huge
    catalogue mutation is 1.5 MB on the wire and re-syncs to ~1.2 KB — which is
    the real shape: the snapshot the recovery rides on has to fit.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = FakeHandle()
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    remote = None
    try:
        record = await _record(tmp_path)
        remote = await AttachedSession.connect(
            record, "s1", config_dir=tmp_path, takeover_factory=_never
        )
        _assert_reachable(remote)
        assert remote.frontend_state.conversation_title == "fake"

        # One mutation whose DELTA cannot ride the wire. `conversation_title`
        # rides along in the same delta: it is the field whose loss proves the
        # follower would otherwise be stale, because it survives into the
        # snapshot while the catalogue is what made the frame oversized.
        handle._frontend.mutate(
            model_catalogue=[_catalogue_row(index) for index in range(5_000)],
            conversation_title="after the degrade",
        )

        # The owner's delta really was over the limit, so this test cannot pass
        # by the frame simply fitting.
        assert (
            _line_bytes(
                {
                    "op": "frontend_update",
                    "data": {
                        "epoch": handle._frontend.state.epoch,
                        "sequence": handle._frontend.state.sequence,
                        "changes": {
                            "model_catalogue": [_catalogue_row(index) for index in range(5_000)],
                            "conversation_title": "after the degrade",
                        },
                    },
                }
            )
            > _MAX_LINE_BYTES
        )

        # Wait on the RESULT, never on the clock: the recovery is an async task
        # the frame scheduled, so poll the property it repairs.
        for _ in range(200):
            if remote.frontend_state.conversation_title == "after the degrade":
                break
            await asyncio.sleep(0.02)

        # 1. The connection is still up. This is the regression assertion.
        client = remote._client
        assert client is not None and client.connected, "the degraded delta killed the socket"

        # 2. Canonical state matches the OWNER, rather than being stale at the
        #    pre-degrade value while the sequence marches on.
        owner = handle._frontend.state
        assert remote.frontend_state.conversation_title == owner.conversation_title
        assert remote.frontend_state.sequence == owner.sequence
        # The catalogue came back too (clipped by the wire budget, as ever), so
        # the recovery restored the shed body rather than only the scalar.
        assert remote.frontend_state.model_catalogue
        assert remote.frontend_state.model_catalogue[0] == _catalogue_row(0)

        # And the stream is still LIVE after recovery: a later ordinary delta
        # applies on top, proving the sequence cursor was not left desynced.
        handle._frontend.mutate(conversation_title="still live")
        for _ in range(200):
            if remote.frontend_state.conversation_title == "still live":
                break
            await asyncio.sleep(0.02)
        assert remote.frontend_state.conversation_title == "still live"
        assert client.connected
    finally:
        if remote is not None:
            await remote.dispose()
        registrant.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("delay", [0.0, 0.05])
async def test_a_burst_of_degraded_deltas_coalesces_into_one_resync(
    tmp_path: Path, monkeypatch, delay: float
) -> None:
    """Frames arriving DURING a refresh fold into it rather than each buying one.

    The frame that degrades is by definition a frame the session is big enough
    to produce repeatedly — the operator hit this with nine subagents running —
    so answering a 1.5 MB frame with a sync RPC per frame while a refresh is
    already running would make the overload worse.

    THE BOUND IS IN-FLIGHT COALESCING, NOT A RATE LIMIT, and this test says so
    because an earlier version of it did not: it asserted ``syncs <= 3`` while
    emitting all 20 mutations without awaiting, which pins only the unpaced
    regime. QA swept the spacing and found 1 sync back to back but 20 syncs at
    50 ms apart. That is correct — a frame arriving after a snapshot completed
    shed state that snapshot did not cover, so it genuinely owes another sync —
    and the paced case is asserted below so the claim and the code agree.

    What must hold at EVERY spacing is that the invalidation does not exceed the
    work: ``_display_revision`` is a TUI cache key, so a bump per frame rather
    than per reload moves the refresh storm from the RPC layer into the
    presentation layer, where this test would not have seen it.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = FakeHandle()
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    remote = None
    try:
        record = await _record(tmp_path)
        remote = await AttachedSession.connect(
            record, "s1", config_dir=tmp_path, takeover_factory=_never
        )
        _assert_reachable(remote)
        client = remote._client
        assert client is not None

        syncs = 0
        original = client.frontend_sync

        async def counting_sync() -> Any:
            nonlocal syncs
            syncs += 1
            return await original()

        monkeypatch.setattr(client, "frontend_sync", counting_sync)
        assert client.frontend_sync is counting_sync, "the sync counter did not land"

        # ``_load_frontend_history`` is where a reload actually happens, and it
        # owns the one legitimate ``_display_revision`` bump. Counting it is
        # what lets the invalidation assertion below mean "per reload" rather
        # than "a number that looked small in the unpaced case".
        loads = 0
        original_load = remote._load_frontend_history

        async def counting_load(frontend: Any) -> None:
            nonlocal loads
            loads += 1
            return await original_load(frontend)

        monkeypatch.setattr(remote, "_load_frontend_history", counting_load)
        assert remote._load_frontend_history is counting_load, "the load counter did not land"

        revision_before = remote.display_history_revision

        # Every delta must be GENUINELY oversized, so the catalogue has to
        # DIFFER each time: re-sending an identical list produces no field diff
        # and a small delta, which would let this pass for free.
        rounds = 20
        oversized = 0
        for index in range(rounds):
            update = handle._frontend.mutate(
                model_catalogue=[_catalogue_row(row + index * 10_000) for row in range(5_000)],
                conversation_title=f"title-{index}",
            )
            assert update is not None
            if (
                _line_bytes({"op": "frontend_update", "data": update.model_dump(mode="json")})
                > _MAX_LINE_BYTES
            ):
                oversized += 1
            if delay:
                await asyncio.sleep(delay)
        # The fixture has to keep producing frames the wire cannot carry, or
        # every assertion below passes for free against ordinary deltas.
        assert oversized == rounds, f"only {oversized}/{rounds} frames were oversized"

        for _ in range(400):
            if (
                remote.frontend_state.conversation_title == f"title-{rounds - 1}"
                and not remote._frontend_resync_pending
            ):
                break
            await asyncio.sleep(0.02)

        # Converged on the owner's latest, not on some intermediate the
        # coalescing happened to stop at. True at BOTH spacings.
        owner = handle._frontend.state
        assert remote.frontend_state.conversation_title == owner.conversation_title
        assert remote.frontend_state.sequence == owner.sequence
        assert client.connected

        # THE INVALIDATION MUST TRACK THE WORK, NOT THE FRAMES. This is the
        # assertion the previous version lacked: the RPCs coalesced while
        # ``_display_revision`` was bumped once per degraded frame, so the TUI
        # dropped its cached sidebar presentation ~20x per burst for a single
        # reload. Tying it to ``loads`` rather than to a constant keeps it
        # honest at any spacing, since the sync count itself is legitimately
        # scheduling dependent.
        assert remote.display_history_revision - revision_before == loads, (
            f"{rounds} degraded frames bumped the display revision "
            f"{remote.display_history_revision - revision_before} times "
            f"for {loads} history reloads"
        )
        assert 0 < syncs <= rounds
        assert loads == syncs
        if not delay:
            # Back to back, the in-flight slot is what does the work: the whole
            # burst folds into a single pass.
            assert syncs <= 3, f"{rounds} unpaced degraded frames caused {syncs} round trips"
    finally:
        if remote is not None:
            await remote.dispose()
        registrant.close()


class _WindowedHandle(FakeHandle):
    """A ``FakeHandle`` whose followers negotiate the WINDOWED history path.

    The plain double offers no ``history_page``, so ``RuntimeServer`` never
    advertises ``display-history-window-v1`` and every follower built on it
    lands in ``_display_window_supported=False`` — the legacy/full-replay case.
    That left the MODERN viewer, which is what the TUI actually builds, with no
    coverage of the degrade path at all, and the two are not interchangeable
    here: ``_invalidate_display_history`` returns early for the legacy follower
    while ``_display_invalidated`` latches for the windowed one, so the blast
    radius of a failed re-sync differs by viewer.

    THE WINDOW IS CAPTURED FROM A REAL ``Transcript``, NOT SYNTHESISED, and the
    reason is a fixture defect worth naming (review round 2, Q). The first
    version hardcoded ``history_generation=1`` against a snapshot carrying 0.
    ``_load_frontend_history`` takes ``_loaded_history_generation`` from the
    WINDOW, so that follower was permanently invalidated: every ordinary delta
    re-entered ``_invalidate_display_history`` and started a fresh refresh,
    which serviced any orphaned re-sync debt AS A SIDE EFFECT. The regression
    guard for a blocker therefore could not fail — measured green on the
    pre-fix tree, which has no retry mechanism at all.

    That species of fixture defect is immune to the usual defences: the
    instrument is live, the mutation lands, and going green on both trees reads
    as "already fixed" rather than "my fixture is curing the bug". The defence
    is a precondition on the precondition — assert the starting state is one
    PRODUCTION CAN REACH, not merely that it was set. ``_assert_reachable``
    below is that assertion, and this handle earns it by serving
    ``display_window(...)``, the exact function ``Session.history_page`` calls,
    over a real transcript. Real rows also make paging genuine (the surfaced
    symptom was "Could not load earlier messages") rather than a window whose
    empty message list makes every paging assertion vacuous.
    """

    #: Enough rows to exceed ``DISPLAY_HISTORY_MESSAGES`` (120), so the first
    #: window is a real PAGE with a ``before_token`` behind it rather than the
    #: whole history — the shape the TUI actually pages through.
    _ROWS = 270

    def __init__(self, directory: Path) -> None:
        super().__init__()
        from local_operator.session.transcript import Transcript

        self.transcript = Transcript(directory)
        self.page_calls: list[str] = []

    async def seed(self) -> None:
        """Commit real rows and point the snapshot cursor at the last of them.

        Separate from ``__init__`` because ``append_messages`` is async. The
        cursor must equal the window's ``through_id`` or the follower refuses
        the window and silently falls back to the legacy path.
        """
        from local_operator.harness.types import Message

        await self.transcript.append_messages(
            [Message.user(f"row {index}") for index in range(self._ROWS)]
        )
        entries = self.transcript.entries()
        assert len(entries) == self._ROWS, "the transcript did not take the rows"
        self._frontend.mutate(history_cursor=entries[-1].id)

    def _window(self, before: str | None = None, anchor: str = "") -> DisplayHistoryWindow:
        from local_operator.session.history_window import display_window

        state = self._frontend.state
        return display_window(
            self.transcript,
            conversation_id=state.session_id,
            owner_epoch=state.epoch,
            through_id=state.history_cursor,
            before=before,
            anchor=anchor,
        )

    def subscribe_frontend(self, on_update, *, display_window=False):  # noqa: ANN001, ANN202
        subscription = self._frontend.subscribe(on_update)
        if display_window:
            subscription.sync.display_history = self._window()
        return subscription

    async def history_page(self, before: str, anchor: str = "") -> dict[str, Any]:
        # Presence of this method is what makes the server advertise the
        # windowed capability. Recorded so a paging assertion can prove the RPC
        # was actually served rather than answered from the resident window.
        self.page_calls.append(before)
        return self._window(before=before, anchor=anchor).model_dump(mode="json")


async def _windowed_handle(tmp_path: Path) -> _WindowedHandle:
    """A seeded windowed handle whose window is canaried before any test uses it.

    A window that came back empty, or as ``reset``, would make every paging and
    staleness assertion downstream pass vacuously.
    """
    handle = _WindowedHandle(tmp_path / "transcript")
    await handle.seed()
    probe = handle._window()
    assert probe.status == "ok", f"window status {probe.status}"
    assert probe.total_message_count == _WindowedHandle._ROWS
    assert probe.messages, "the window carries no rows — the instrument is dead"
    assert probe.before_token, "the window has no before_token — paging is unreachable"
    return handle


def _assert_reachable(remote: AttachedSession) -> None:
    """Refuse a fixture whose starting state PRODUCTION CANNOT REACH.

    Review round 2, Q. A fixture pairing a window generation with a disagreeing
    snapshot generation leaves the follower permanently invalidated, so ordinary
    deltas keep restarting refreshes that repair the very defect the test exists
    to catch — an instrument that does not merely fail to observe but
    ACCIDENTALLY REPAIRS. A real owner serves both numbers from the same
    ``Transcript._history_generation``, so they agree at connect by
    construction; anything else is a state that exists only in the harness.

    Asserted after connect on every follower these tests build, legacy included,
    so the pairing cannot silently drift again.
    """
    snapshot_generation = remote._read_state_field("history_generation")
    assert snapshot_generation == remote._loaded_history_generation, (
        "unreachable fixture: the follower is permanently invalidated, so ordinary "
        f"deltas will repair the staleness under test (snapshot {snapshot_generation} "
        f"!= loaded {remote._loaded_history_generation})"
    )
    assert remote.display_history_current, "unreachable fixture: invalidated at connect"


@pytest.mark.asyncio
async def test_a_windowed_follower_also_resyncs_after_a_degraded_delta(
    tmp_path: Path, monkeypatch
) -> None:
    """The modern windowed viewer must recover too, not just the legacy one.

    Every other test here runs against a handle with no ``history_page``, so
    the follower negotiates full replay. The TUI negotiates the WINDOW, and the
    two paths differ exactly where this fix lives: ``_invalidate_display_history``
    is a no-op for the legacy follower and latches ``_display_invalidated`` for
    the windowed one. A fix proven only on the legacy path is proven on the
    viewer the operator was least likely to be running.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = await _windowed_handle(tmp_path)
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    remote = None
    try:
        record = await _record(tmp_path)
        assert "display-history-window-v1" in record.capabilities
        remote = await AttachedSession.connect(
            record,
            "s1",
            config_dir=tmp_path,
            takeover_factory=_never,
            display_window=True,
        )
        # The whole point of this test: without this the run silently repeats
        # the legacy-path coverage the other tests already have.
        assert remote._display_window_supported, "the follower did not take the windowed path"
        _assert_reachable(remote)
        # Real rows arrived, so the window under test is the paging shape the
        # TUI builds rather than an empty envelope that satisfies the validator.
        assert remote.display_history_window()
        assert remote.history_before_token

        handle._frontend.mutate(
            model_catalogue=[_catalogue_row(index) for index in range(5_000)],
            conversation_title="after the degrade",
        )

        for _ in range(400):
            if remote.frontend_state.conversation_title == "after the degrade":
                break
            await asyncio.sleep(0.02)

        client = remote._client
        assert client is not None and client.connected, "the degraded delta killed the socket"
        owner = handle._frontend.state
        assert remote.frontend_state.conversation_title == owner.conversation_title
        assert remote.frontend_state.sequence == owner.sequence
        assert remote.frontend_state.model_catalogue
    finally:
        if remote is not None:
            await remote.dispose()
        registrant.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("windowed", [False, True])
async def test_a_failed_resync_is_retried_rather_than_left_permanently_stale(
    tmp_path: Path, monkeypatch, windowed: bool
) -> None:
    """A live socket showing WRONG data is worse than a dead one.

    THE BUG THIS PINS (review round 1, B1). ``_frontend_resync_pending`` is
    cleared before the capture and ``_refresh_display_history`` re-raises on
    failure, so the first version of this fix dropped the debt on the floor: one
    transient ``frontend_sync`` failure left the follower stale FOREVER behind a
    gap check that agreed with the owner at every later sequence. Measured on
    that tree: socket alive, sequence 11/11, follower still showing its
    pre-degrade title through ten subsequent healthy deltas.

    Recovery cannot ride on ``ensure_display_current`` either — that is a TUI
    navigation hook the CLI, the session factory and the desktop bridge never
    call — so the retry has to be the transport's own.

    Run on BOTH follower shapes because the failure's blast radius depends on
    which one the viewer negotiated.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = await _windowed_handle(tmp_path) if windowed else FakeHandle()
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    remote = None
    try:
        record = await _record(tmp_path)
        remote = await AttachedSession.connect(
            record,
            "s1",
            config_dir=tmp_path,
            takeover_factory=_never,
            display_window=windowed,
        )
        assert remote._display_window_supported is windowed
        # The windowed leg used to run on a fixture whose window/snapshot
        # generations disagreed, which permanently invalidated the follower and
        # made every ordinary delta below restart a refresh that repaired the
        # staleness under test. This assertion is what keeps this test able to
        # FAIL (review round 2, Q).
        _assert_reachable(remote)
        client = remote._client
        assert client is not None

        failures = 0
        original = client.frontend_sync

        async def failing_sync() -> Any:
            nonlocal failures
            failures += 1
            raise ConnectionError("injected sync failure")

        monkeypatch.setattr(client, "frontend_sync", failing_sync)
        # ASSERT THE INJECTION LANDED. A harness that silently fails to patch
        # turns this test into a green run of the unmodified path.
        assert client.frontend_sync is failing_sync

        handle._frontend.mutate(
            model_catalogue=[_catalogue_row(index) for index in range(5_000)],
            conversation_title="after the degrade",
        )

        for _ in range(400):
            if failures:
                break
            await asyncio.sleep(0.02)
        # The failure must actually have FIRED, or the retry below proves
        # nothing about the failure path.
        assert failures >= 1, "the injected sync failure never fired"

        # Restore a working owner: the retry, not another degraded frame, is
        # what has to repair this. Ordinary deltas on OTHER fields keep flowing
        # so a follower that merely applies them still fails the assertion.
        monkeypatch.setattr(client, "frontend_sync", original)
        for index in range(10):
            handle._frontend.mutate(cwd=f"/tmp/normal-{index}")
            await asyncio.sleep(0.02)

        # Wait for the END STATE, never for a clock: the retry is a backoff task
        # and the last ordinary delta can still be in flight behind it, so a
        # poll on the title alone reads a moment mid-recovery.
        for _ in range(600):
            if (
                remote.frontend_state.conversation_title == "after the degrade"
                and remote.frontend_state.sequence == handle._frontend.state.sequence
                and not remote._frontend_resync_pending
                and remote._degraded_resync_retry_task is None
            ):
                break
            await asyncio.sleep(0.02)

        owner = handle._frontend.state
        assert client.connected, "the retry cost the socket"
        assert remote.frontend_state.conversation_title == owner.conversation_title, (
            "the follower is permanently stale behind a satisfied gap check: "
            f"{remote.frontend_state.conversation_title!r} != {owner.conversation_title!r}"
        )
        assert remote.frontend_state.sequence == owner.sequence
        assert remote.frontend_state.cwd == "/tmp/normal-9"
        # The debt is settled rather than merely quiet, and no backoff timer is
        # left running behind it.
        assert not remote._frontend_resync_pending
        assert remote._degraded_resync_retry_task is None

        # And the stream is still LIVE after the retry, which is what proves the
        # recovery did not leave the sequence cursor desynced.
        handle._frontend.mutate(conversation_title="after the retry")
        for _ in range(400):
            if remote.frontend_state.conversation_title == "after the retry":
                break
            await asyncio.sleep(0.02)
        assert remote.frontend_state.conversation_title == "after the retry"
        assert client.connected
    finally:
        if remote is not None:
            await remote.dispose()
        registrant.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("windowed", [False, True])
async def test_a_degrade_folded_into_an_in_flight_refresh_is_still_retried(
    tmp_path: Path, monkeypatch, windowed: bool
) -> None:
    """The debt survives being handed to a refresh THIS PATH DID NOT START.

    THE BUG THIS PINS (review round 2, B2). ``_resync_after_degraded_delta``
    delegates to an already-running refresh instead of starting its own, and the
    retry used to be attached only to the task the degrade path created. A
    refresh started by ``_invalidate_display_history`` carried a LOG-ONLY
    callback, so a degraded frame arriving during it handed its debt to a task
    that re-armed nothing and scheduled no retry — the round-1 defect, one route
    over, with a live socket, a satisfied gap check and permanently stale
    canonical fields. Reachable in production from a ``history_generation`` move
    and from ``CompactionEndEvent``, which is exactly what a long busy session
    (the session shape that emits oversized deltas) does.

    A cached task holding a FAILURE is not a cache, it is a latch. The fix is
    that the retry belongs to the SLOT: whatever fills ``_display_refresh_task``
    carries the debt-aware callback.

    THE TRAP THIS TEST AVOIDS. Pre-populating the slot with an already-completed
    task would take the same early return and pass without ever exercising the
    failure path. So the refresh here is held open on a real gate, the test
    asserts it was genuinely IN FLIGHT when the degrade folded into it, and
    asserts it then genuinely FAILED.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = await _windowed_handle(tmp_path) if windowed else FakeHandle()
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    remote = None
    try:
        record = await _record(tmp_path)
        remote = await AttachedSession.connect(
            record,
            "s1",
            config_dir=tmp_path,
            takeover_factory=_never,
            display_window=windowed,
        )
        assert remote._display_window_supported is windowed
        _assert_reachable(remote)
        client = remote._client
        assert client is not None

        original = client.frontend_sync
        entered = asyncio.Event()
        release = asyncio.Event()
        failures = 0

        async def blocking_failing_sync() -> Any:
            nonlocal failures
            failures += 1
            entered.set()
            # Hold the pass open so the degraded frame below lands while it is
            # genuinely running, which is the whole reachability condition.
            await release.wait()
            raise ConnectionError("injected sync failure")

        monkeypatch.setattr(client, "frontend_sync", blocking_failing_sync)
        assert client.frontend_sync is blocking_failing_sync

        # Start a refresh through the OTHER door — the one whose callback used
        # to only log. The legacy follower's ``_invalidate_display_history``
        # returns early by design, so the flag is lifted just long enough to
        # fill the slot: the point of the legacy leg is the DELEGATION branch in
        # ``_resync_after_degraded_delta``, which is shape-independent.
        supported = remote._display_window_supported
        remote._display_window_supported = True
        remote._invalidate_display_history()
        remote._display_window_supported = supported
        await asyncio.wait_for(entered.wait(), timeout=5)

        in_flight = remote._display_refresh_task
        assert in_flight is not None and not in_flight.done(), (
            "the refresh was not in flight, so this run never reaches the delegating "
            "branch this test exists for"
        )

        handle._frontend.mutate(
            model_catalogue=[_catalogue_row(index) for index in range(5_000)],
            conversation_title="after the degrade",
        )
        # A frame arriving mid-pass is BUFFERED, not applied — that is how it
        # reaches the delegating branch. It is replayed by the failure path
        # below, at which point the failing task still occupies the slot, so
        # ``_resync_after_degraded_delta`` hands it the debt and returns. Waiting
        # on the buffer (never on the clock) is what makes the ordering certain
        # rather than assumed.
        for _ in range(400):
            buffered = remote._pending_frontend_updates
            if buffered and any(frame.get("degraded") for frame in buffered):
                break
            await asyncio.sleep(0.02)
        buffered = remote._pending_frontend_updates
        assert buffered and any(frame.get("degraded") for frame in buffered), (
            "the degraded frame never reached the in-flight pass's buffer, so this run "
            "does not exercise the delegating branch this test exists for"
        )
        assert not in_flight.done(), "the pass finished early; the fold never happened"

        release.set()
        await asyncio.gather(in_flight, return_exceptions=True)
        # It genuinely FAILED. A pass that succeeded would settle the debt by
        # doing the work, proving nothing about the failure path.
        assert failures >= 1
        assert in_flight.done() and in_flight.exception() is not None
        # The debt landed on a task THIS PATH DID NOT START and which has now
        # failed: the slot still holds it, so the degrade path took its early
        # return rather than starting a pass of its own. That is the exact state
        # in which the debt used to be orphaned — `pending=True retry=None`.
        assert remote._display_refresh_task is in_flight, (
            "the degrade started its own pass, so the delegating branch — where the "
            "debt was orphaned — was never exercised"
        )
        assert remote._frontend_resync_pending, "the degraded frame never registered a debt"
        assert remote._degraded_resync_retry_task is not None, (
            "the debt was orphaned: the in-flight pass failed with a re-sync owed and "
            "armed no retry"
        )

        # Restore a healthy owner. Nothing else touches the follower: no further
        # deltas, so only the retry can repair this.
        monkeypatch.setattr(client, "frontend_sync", original)

        for _ in range(600):
            if (
                remote.frontend_state.conversation_title == "after the degrade"
                and not remote._frontend_resync_pending
                and remote._degraded_resync_retry_task is None
            ):
                break
            await asyncio.sleep(0.02)

        owner = handle._frontend.state
        assert client.connected, "the retry cost the socket"
        assert remote.frontend_state.conversation_title == owner.conversation_title, (
            "the debt was orphaned in the in-flight refresh: the follower is permanently "
            f"stale at {remote.frontend_state.conversation_title!r}"
        )
        assert remote.frontend_state.sequence == owner.sequence
        # The shed BODY came back, not just the scalar that also rides the
        # ordinary stream — a title alone is a way to misread a stale follower
        # as converged.
        assert remote.frontend_state.model_catalogue
        assert not remote._frontend_resync_pending
        assert remote._degraded_resync_retry_task is None

        # Navigation is usable again rather than latched on a stored error.
        await remote.ensure_display_current()
        if isinstance(handle, _WindowedHandle):
            # The surfaced symptom was "Could not load earlier messages": prove
            # real paging still works, over real transcript rows.
            served = len(handle.page_calls)
            assert remote.history_before_token
            rows = await remote.load_older_display_page()
            assert rows, "paging returned nothing after the recovery"
            assert len(handle.page_calls) > served, "the page was not served by the owner"
    finally:
        if remote is not None:
            await remote.dispose()
        registrant.close()


def _publish_quiescent_history_takeover(handle: FakeHandle) -> None:
    """Advance THIS fake owner's authoritative generation before publishing it.

    The quiescent takeover is a generation-only simulation: real270 transcript
    rows must survive unchanged. Transcript has no semantic generation-only API;
    compaction/prune add records or change the replay, so neither models this
    fixture transition. Mirror its in-memory owner generation/cache boundary
    here, then publish that same value. Advertising frontend1 with window0
    previously made the fixture demand a generation its owner could never serve.

    Deliberately NOT a global _WindowedHandle response override: other tests
    must retain their genuine compaction/stale-token generations. The real
    display_window function still reads the transcript and mints its own tokens.
    """
    assert isinstance(handle, _WindowedHandle), "takeover requires a real window owner"
    generation = handle.transcript._history_generation + 1
    assert generation == handle._frontend.state.history_generation + 1
    handle.transcript._history_generation = generation
    handle.transcript._display_window_cache = None
    handle._frontend.mutate(history_generation=generation, cwd="/tmp/generation-moved")


@pytest.mark.asyncio
async def test_quiescent_takeover_keeps_owner_generation_and_content_coherent(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    # Real transcript append I/O, deliberately limited to one owned worker.
    # This test opens no server/socket and the pool is joined before returning.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="quiescent-transcript") as io:
        asyncio.get_running_loop().set_default_executor(io)
        handle = await _windowed_handle(tmp_path)
        before_window = handle._window()
        before_entries = list(handle.transcript.entries())
        before_bytes = handle.transcript.path.read_bytes()
        assert before_window.history_generation == handle._frontend.state.history_generation == 0
        assert before_window.total_message_count == len(before_entries) == 270
        _publish_quiescent_history_takeover(handle)
        after_window = handle._window()
        content_unchanged = (
            list(handle.transcript.entries()) == before_entries
            and handle.transcript.path.read_bytes() == before_bytes
            and after_window.messages == before_window.messages
        )
        print(
            "QUIESCENT_TAKEOVER_COHERENCE "
            f"front={handle._frontend.state.history_generation} "
            f"window={after_window.history_generation} rows={after_window.total_message_count} "
            f"content_unchanged={content_unchanged}",
            flush=True,
        )
        assert handle._frontend.state.history_generation == 1, "takeover bump was lost"
        assert after_window.history_generation == handle._frontend.state.history_generation
        assert after_window.total_message_count == 270
        assert content_unchanged, "a generation-only takeover rewrote the real transcript"


class _HeldResyncRetry:
    """An instance-owned backoff whose entry/expiry are explicit test events."""

    def __init__(self, retry: Callable[[float], Awaitable[None]], delay: float) -> None:
        self.retry = retry
        self.configured_delay = delay
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.finished = asyncio.Event()
        self.cancelled = False
        self.expired = False

    async def run(self) -> None:
        self.entered.set()
        try:
            await self.release.wait()
            # Exercise the REAL expiry/debt/slot logic, without a wall-clock
            # backoff. No shared asyncio.sleep patch can freeze client loops.
            await self.retry(0.0)
            self.expired = True
        except asyncio.CancelledError:
            self.cancelled = True
        finally:
            self.finished.set()


class _ObservedRefresh:
    def __init__(self, task: asyncio.Task[None]) -> None:
        self.task = task
        self.callbacks_finished = asyncio.Event()
        # Registered AFTER the real slot filler's debt-aware callback. This
        # event proves its publication decision ran, not just that sync failed.
        task.add_done_callback(lambda _done: self.callbacks_finished.set())


class _QuiescentRecoveryGate:
    """Observe real slot callbacks and hold retry backoff on ONE follower only.

    The old test polled a failure count set BEFORE finished() published a retry,
    then peeked a handle that expiry could already clear. Neither proves the
    intended takeover interleave. A synchronous retry factory publishes a ticket
    during the actual callback; entered latches task startup, and release alone
    admits expiry. The public protocol still runs, including the original
    integration test's quiet/title/catalogue/debt checks.
    """

    def __init__(self, remote: AttachedSession, monkeypatch: pytest.MonkeyPatch) -> None:
        self.refreshes: asyncio.Queue[_ObservedRefresh] = asyncio.Queue()
        self.retries: asyncio.Queue[_HeldResyncRetry] = asyncio.Queue()
        real_retry = remote._retry_degraded_resync
        real_start = remote._start_display_refresh

        def retry(delay: float) -> Coroutine[Any, Any, None]:
            ticket = _HeldResyncRetry(real_retry, delay)
            self.retries.put_nowait(ticket)
            return ticket.run()

        def start(*, prior_delay: float) -> None:
            real_start(prior_delay=prior_delay)
            task = remote._display_refresh_task
            assert task is not None
            self.observe(task)

        monkeypatch.setattr(remote, "_retry_degraded_resync", retry)
        monkeypatch.setattr(remote, "_start_display_refresh", start)

    def observe(self, task: asyncio.Task[None]) -> _ObservedRefresh:
        receipt = _ObservedRefresh(task)
        self.refreshes.put_nowait(receipt)
        return receipt

    async def next_refresh(self, *, timeout: float = 8.0) -> _ObservedRefresh:
        # A deadlock backstop, not a performance assertion; the prior setup
        # loop already allowed400*0.02s. Publication cannot be lost between ticks.
        return await asyncio.wait_for(self.refreshes.get(), timeout=timeout)

    async def after_failure(self, refresh: _ObservedRefresh) -> _HeldResyncRetry:
        await asyncio.wait_for(refresh.callbacks_finished.wait(), timeout=8.0)
        assert not refresh.task.cancelled() and refresh.task.exception() is not None
        assert not self.retries.empty(), "failed takeover orphaned recovery debt"
        ticket = self.retries.get_nowait()
        await asyncio.wait_for(ticket.entered.wait(), timeout=8.0)
        return ticket


async def _drive_quiescent_retry_order(
    monkeypatch: pytest.MonkeyPatch, order: str, *, callbackless_takeover: bool = False
) -> None:
    """Pure callback contract, NOT a substitute for the5000-row socket test."""
    baseline = set(asyncio.all_tasks())
    # Deliberately partial protocol fixture, not a constructed client/store.
    # Only real callback/expiry methods and the public state getter run here;
    # the socket integration below still uses a fully connected session.
    remote: Any = object.__new__(AttachedSession)
    remote._disposed = False
    remote._client = SimpleNamespace(connected=True)
    remote._frontend_resync_pending = True
    remote._display_refresh_task = None
    remote._degraded_resync_retry_task = None
    remote._display_window_supported = True
    remote._display_invalidated = False
    remote._display_revision = 0
    state = SimpleNamespace(conversation_title="stale", model_catalogue=[])
    # Match the real public getter before any task runs. A prior exploration
    # incorrectly seeded _frontend_state and failed here, not in product logic.
    remote._frontend_store = SimpleNamespace(state=state)
    assert remote.frontend_state is state
    failures_entered = [asyncio.Event(), asyncio.Event()]
    finish_failure = [asyncio.Event(), asyncio.Event()]
    attempts = 0

    async def refresh() -> None:
        nonlocal attempts
        index = attempts
        attempts += 1
        if index < 2:
            failures_entered[index].set()
            await finish_failure[index].wait()
            raise ConnectionError("synthetic sync failure")
        state.conversation_title = "recovered"
        state.model_catalogue = ["synthetic-row"]
        remote._frontend_resync_pending = False

    monkeypatch.setattr(remote, "_refresh_display_history", refresh)
    gate = _QuiescentRecoveryGate(remote, monkeypatch)
    try:
        remote._start_display_refresh(prior_delay=0.0)
        first = await gate.next_refresh()
        await failures_entered[0].wait()
        assert remote._degraded_resync_retry_task is None  # controlled pre-publication
        finish_failure[0].set()
        retry = await gate.after_failure(first)
        if callbackless_takeover:
            # Exact old slot-filler defect: real refresh, no debt-aware callback.
            task = asyncio.create_task(refresh())
            remote._display_refresh_task = task
            gate.observe(task)
        else:
            remote._invalidate_display_history()
        second = await gate.next_refresh()
        assert second.task is not first.task
        await failures_entered[1].wait()
        if order == "expiry_before_callback":
            retry.release.set()
            await retry.finished.wait()
            assert retry.expired and remote._degraded_resync_retry_task is None
        finish_failure[1].set()
        replacement = await gate.after_failure(second)
        if order == "callback_before_expiry":
            await retry.finished.wait()
            assert retry.cancelled
        replacement.release.set()
        recovered = await gate.next_refresh()
        await recovered.task
        await recovered.callbacks_finished.wait()
        assert attempts == 3
        assert remote.frontend_state.conversation_title == "recovered"
        assert remote.frontend_state.model_catalogue
        assert not remote._frontend_resync_pending
        assert remote._degraded_resync_retry_task is None
    finally:
        owned = set(asyncio.all_tasks()) - baseline
        for task in owned:
            task.cancel()
        await asyncio.gather(*owned, return_exceptions=True)
        assert not (set(asyncio.all_tasks()) - baseline)


@pytest.mark.asyncio
@pytest.mark.parametrize("order", ["callback_before_expiry", "expiry_before_callback"])
async def test_quiescent_retry_survives_both_callback_expiry_orders(monkeypatch, order):
    await _drive_quiescent_retry_order(monkeypatch, order)


@pytest.mark.asyncio
async def test_quiescent_retry_guard_rejects_a_callbackless_takeover(monkeypatch):
    with pytest.raises(AssertionError, match="failed takeover orphaned recovery debt"):
        await _drive_quiescent_retry_order(
            monkeypatch, "expiry_before_callback", callbackless_takeover=True
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("windowed", [False, True])
async def test_a_quiescent_follower_recovers_without_waiting_for_more_traffic(
    tmp_path: Path, monkeypatch, windowed: bool
) -> None:
    """Recovery must not depend on a delta that may never come.

    THE FINDING THIS PINS (QA round 2, Q3) — the same mechanism as B2 seen from
    its second face. When the debt was orphaned in a refresh started by the
    other path, a follower still LOOKED like it recovered as long as traffic
    kept arriving: ``_display_invalidated`` stayed latched, so the next delta of
    any kind restarted a pass that serviced the orphan as a side effect. A
    genuinely quiet session had nothing to ride on and stayed stale — measured
    at 45 s of quiescence with 0 of 5000 catalogue rows on a live socket at
    sequence 3/3.

    So this test sends NO traffic after the failure, and asserts the owner
    stayed quiet. The retry timer is the only thing that can repair it, which is
    the property Q3 asks for.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = await _windowed_handle(tmp_path) if windowed else FakeHandle()
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    remote = None
    try:
        record = await _record(tmp_path)
        remote = await AttachedSession.connect(
            record,
            "s1",
            config_dir=tmp_path,
            takeover_factory=_never,
            display_window=windowed,
        )
        assert remote._display_window_supported is windowed
        _assert_reachable(remote)
        # Settle any connect-time display pass before arming failure observers;
        # the test must start from an idle slot, not inherit an unobserved task.
        await remote.ensure_display_current()
        client = remote._client
        assert client is not None

        original = client.frontend_sync
        gate = _QuiescentRecoveryGate(remote, monkeypatch)

        async def failing_sync() -> Any:
            raise ConnectionError("injected sync failure")

        monkeypatch.setattr(client, "frontend_sync", failing_sync)
        assert client.frontend_sync is failing_sync

        handle._frontend.mutate(
            model_catalogue=[_catalogue_row(index) for index in range(5_000)],
            conversation_title="after the degrade",
        )
        async with asyncio.timeout(8.0):
            first = await gate.next_refresh()
            retry = await gate.after_failure(first)
        # Backoff is now entered and HELD, after the actual failure callback
        # published it. A failure counter or transient handle cannot prove this.
        if windowed:
            # Only the windowed follower can be interleaved with:
            # ``_invalidate_display_history`` early-returns for the legacy one,
            # so the generation move is a no-op there and asserting a takeover
            # would be asserting against a path that does not exist. The legacy
            # leg below still proves quiescent recovery, just from the simpler
            # state where the retry is the only actor.
            _publish_quiescent_history_takeover(handle)
            async with asyncio.timeout(8.0):
                takeover = await gate.next_refresh()
                assert takeover.task is not first.task, "generation move did not take over the slot"
                replacement = await gate.after_failure(takeover)
                await retry.finished.wait()
                assert retry.cancelled, "takeover callback did not supersede the old backoff"
                retry = replacement

        monkeypatch.setattr(client, "frontend_sync", original)
        # Deliberately no mutations from here on. The owner is quiet, which is
        # the condition under which the orphaned debt was never serviced.
        quiet_sequence = handle._frontend.state.sequence
        retry.release.set()
        # One total12s hang guard, matching the prior600*0.02 quiet window;
        # publication, completion and callback observation share it.
        async with asyncio.timeout(12.0):
            recovered = await gate.next_refresh(timeout=12.0)
            await recovered.task
            await recovered.callbacks_finished.wait()

        assert handle._frontend.state.sequence == quiet_sequence, (
            "the owner emitted deltas during the quiet window, so this run cannot "
            "distinguish the retry from a delta-driven refresh"
        )
        assert client.connected
        assert remote.frontend_state.conversation_title == "after the degrade"
        assert remote.frontend_state.model_catalogue, "the shed body never came back"
        assert not remote._frontend_resync_pending
        assert remote._degraded_resync_retry_task is None
    finally:
        if remote is not None:
            await remote.dispose()
        registrant.close()


@pytest.mark.asyncio
async def test_a_display_refresh_failure_still_reports_when_nothing_canonical_is_owed(
    tmp_path: Path, monkeypatch
) -> None:
    """Fixing a raise must not remove it: ``ensure_display_current`` still raises.

    Moving the retry onto the slot made ``_invalidate_display_history`` share
    the degrade path's failure callback, so the risk is the mirror of B2 — a
    display-drift failure quietly retried into silence instead of reported to
    navigation, which is how stale rows get painted. It must still surface (the
    fence stays closed, the error reaches the caller) when NO canonical re-sync
    is owed and the owner is genuinely unreachable, and it must still be a
    reporting surface rather than a retrying one.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = await _windowed_handle(tmp_path)
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    remote = None
    try:
        record = await _record(tmp_path)
        remote = await AttachedSession.connect(
            record, "s1", config_dir=tmp_path, takeover_factory=_never, display_window=True
        )
        assert remote._display_window_supported
        _assert_reachable(remote)
        client = remote._client
        assert client is not None

        # A healthy owner with nothing owed RETURNS. Without this the raise
        # below would pass for the wrong reason.
        await remote.ensure_display_current()

        failures = 0
        original = client.frontend_sync

        async def failing_sync() -> Any:
            nonlocal failures
            failures += 1
            raise ConnectionError("injected sync failure")

        monkeypatch.setattr(client, "frontend_sync", failing_sync)
        remote._invalidate_display_history()
        task = remote._display_refresh_task
        assert task is not None
        await asyncio.gather(task, return_exceptions=True)
        assert failures >= 1, "the injected sync failure never fired"

        # No canonical debt was ever armed, so this is pure display drift.
        assert not remote._frontend_resync_pending
        # No retry timer either: this surface reports, and one timer per failed
        # navigation would be an RPC stream the operator never asked for.
        assert remote._degraded_resync_retry_task is None
        assert not remote.display_history_current, "the invalidation fence was left open"
        with pytest.raises(ConnectionError):
            await remote.ensure_display_current()

        # The raise is the CONTRACT here, so it must survive the owner coming
        # back: `ensure_display_current` awaits the stored task first, so this
        # surface stays latched on the failed pass until something invalidates
        # again. That is pre-existing behaviour on the display-drift path —
        # unchanged by moving the retry onto the slot — and it is what makes the
        # canonical debt's own retry necessary rather than optional.
        monkeypatch.setattr(client, "frontend_sync", original)
        with pytest.raises(ConnectionError):
            await remote.ensure_display_current()
        # A fresh invalidation is the documented way out, and it works.
        remote._invalidate_display_history()
        refreshed = remote._display_refresh_task
        assert refreshed is not None and refreshed is not task
        await refreshed
        assert remote.display_history_current
    finally:
        if remote is not None:
            await remote.dispose()
        registrant.close()


def test_a_malformed_non_degraded_update_is_refused_rather_than_silently_applied():
    """Relaxing ``changes`` must not extend past the frame that needs it.

    THE FINDING THIS PINS (review round 1, M2). ``changes`` was made optional
    for every update, and the model allows extras — so a frame that misspelled
    the key validated as an empty change set, applied as "nothing moved",
    consumed a sequence and kept the gap check happy with no log and no
    ``degraded`` flag. That is the same silent drift the degraded frame causes,
    reintroduced from a different cause: a loud failure traded for a quiet one.

    Refusing the frame is not the same as tearing down the socket over a
    degraded one — the degrade path labels its own frames, so what is rejected
    here is a frame claiming to be a complete delta while carrying no body,
    which no correct owner emits.
    """
    from pydantic import ValidationError

    # The reviewer's exact frame.
    with pytest.raises(ValidationError, match="only a degraded frame may shed its body"):
        FrontendUpdate.model_validate(
            {"epoch": "e1", "sequence": 6, "chnages": {"streaming": True}}
        )

    # And the same shape with the key simply absent.
    with pytest.raises(ValidationError, match="only a degraded frame may shed its body"):
        FrontendUpdate.model_validate({"epoch": "e1", "sequence": 6})

    # A DEGRADED frame may still omit it — the fix must survive its own guard.
    degraded = FrontendUpdate.model_validate(
        {"epoch": "e1", "sequence": 6, "degraded": True, "degraded_reason": "too large"}
    )
    assert degraded.changes == {}

    # An EXPLICIT empty change set is still legal: "nothing moved" is a
    # different statement from "the body was shed", which is why the flag
    # exists rather than being inferred from emptiness.
    empty = FrontendUpdate.model_validate({"epoch": "e1", "sequence": 6, "changes": {}})
    assert empty.changes == {}
    assert empty.degraded is False

    # An ordinary delta is untouched.
    ordinary = FrontendUpdate.model_validate(
        {"epoch": "e1", "sequence": 7, "changes": {"conversation_title": "t"}}
    )
    assert ordinary.changes == {"conversation_title": "t"}
    assert ordinary.degraded is False


def test_a_refused_update_never_reaches_the_store_or_consumes_a_sequence():
    """The refusal's POINT is that no sequence is spent on a frame nobody read.

    A silently-applied malformed frame is worse than a rejected one precisely
    because it advances the cursor: the follower then agrees with the owner
    about sequencing forever while disagreeing about content. The receiver
    refuses the frame instead, which the transport already recovers from by
    re-syncing.
    """
    from pydantic import ValidationError

    store = FrontendStateStore(
        FrontendSessionState(session_id="s1", epoch="e1", conversation_title="before")
    )
    start = store.state.sequence

    with pytest.raises(ValidationError):
        store.apply_update(
            FrontendUpdate.model_validate(
                {"epoch": "e1", "sequence": start + 1, "chnages": {"conversation_title": "typo"}}
            )
        )

    assert store.state.sequence == start
    assert store.state.conversation_title == "before"


def _oversized_event_frame() -> dict[str, Any]:
    """An ``event`` frame the size the operator's real transcript produced.

    A single 1,039,374-byte transcript row serialized to a 1,129,319-byte
    ``event`` frame — past the 1 MiB line limit both sides enforce.
    """
    from local_operator.session.runtime.server import _MAX_LINE_BYTES

    return {
        "op": "event",
        "data": {
            "type": "message_update",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "x" * (_MAX_LINE_BYTES + 80_000)}],
            },
            "delta": "x",
        },
    }


def _live_end(call_id: str, *, text: str) -> dict[str, Any]:
    return {
        "type": "tool_execution_end",
        "tool_call_id": call_id,
        "tool_name": "read",
        "is_error": False,
        "result": {
            "tool_call_id": call_id,
            "tool_name": "read",
            "content": [{"type": "text", "text": text}],
            "is_error": False,
        },
    }


def test_oversized_event_frame_degrades_instead_of_killing_the_socket():
    """``event`` is guarded the way ``frontend_sync`` already was.

    An oversized line makes the client's ``readline`` raise
    ``LimitOverrunError``, and the overrun does NOT consume the buffer, so every
    later read re-raises: the pump dies and the viewer paints "owner sent a
    frame too large to read". Degrading one delta is safe — the viewer recovers
    through ``frontend_sync`` plus durable history — while killing the socket
    is not.
    """
    from local_operator.session.attached import deserialize_event
    from local_operator.session.runtime.server import (
        _MAX_LINE_BYTES,
        relay_frame_or_degraded,
    )

    frame = _oversized_event_frame()
    assert len(json.dumps(frame).encode()) + 1 > _MAX_LINE_BYTES

    sendable = relay_frame_or_degraded(frame, _MAX_LINE_BYTES)

    # It now fits, so the client can read it...
    assert len(json.dumps(sendable).encode()) + 1 <= _MAX_LINE_BYTES
    assert sendable["op"] == "event"
    # ...and it is still a VALID event: the client deserializes every relayed
    # payload, and a bare marker would raise there and be silently swallowed.
    event = deserialize_event(sendable["data"])
    assert event.type == "notice"
    # What turns a passive notice into an ACTIONABLE one. The viewer that
    # receives this keeps painting the last delta otherwise, because the frame
    # that would have moved it was the one shed — the turn never settles and
    # the composer waits on an acknowledgement carried by the same stream.
    # ``paused`` clears on the next complete frame (a ``frontend_sync`` or any
    # non-degraded ``frontend_update``); no new op is needed for the clear.
    assert sendable["data"]["paused"] is True
    assert sendable["data"]["action"] == "reload"


def test_oversized_frontend_update_keeps_its_sequence():
    """Canonical deltas are not replacement-safe, so the placeholder is not one.

    The client closes the connection on an ``epoch``/``sequence`` gap by design.
    A placeholder that dropped those fields would trip that check and kill the
    connection this guard exists to save, so only the oversized BODY is shed.
    """
    from local_operator.session.runtime.server import (
        _MAX_LINE_BYTES,
        relay_frame_or_degraded,
    )

    frame = {
        "op": "frontend_update",
        "data": {
            "epoch": "epoch-1",
            "sequence": 42,
            "snapshot": {"jobs": "y" * (_MAX_LINE_BYTES + 10_000)},
        },
    }

    sendable = relay_frame_or_degraded(frame, _MAX_LINE_BYTES)

    assert len(json.dumps(sendable).encode()) + 1 <= _MAX_LINE_BYTES
    assert sendable["data"]["epoch"] == "epoch-1"
    assert sendable["data"]["sequence"] == 42
    assert sendable["data"]["degraded"] is True
    assert sendable["data"]["paused"] is True


def test_a_degraded_frontend_update_still_validates_as_one():
    """The degrade path's own frame must satisfy the model the follower parses.

    THE BUG THIS PINS. ``changes`` was a REQUIRED field, so the stand-in built
    by ``relay_frame_or_degraded`` — which sheds the body and keeps only
    sequencing — raised ``ValidationError`` inside the follower's
    ``_on_frontend_update``. ``AttachClient._pump``'s catch-all turned that into
    ``owner frame could not be applied: ...`` and tore the socket down, so the
    guard written specifically to avoid killing the connection killed it one
    layer further down. The operator saw exactly this string.
    """
    from local_operator.session.runtime.server import (
        _MAX_LINE_BYTES,
        relay_frame_or_degraded,
    )

    frame = {
        "op": "frontend_update",
        "data": {
            "epoch": "epoch-1",
            "sequence": 42,
            "changes": {"cwd": "y" * (_MAX_LINE_BYTES + 10)},
        },
    }

    sendable = relay_frame_or_degraded(frame, _MAX_LINE_BYTES)

    # The exact call the follower makes. Before the fix this raised.
    update = FrontendUpdate.model_validate(sendable["data"])
    assert update.degraded is True
    assert update.degraded_reason
    # Empty rather than absent, so `payload["changes"]` readers keep working.
    assert update.changes == {}
    assert update.model_dump(mode="json")["changes"] == {}


def test_a_degraded_delta_advances_the_sequence_without_touching_fields():
    """Applying a shed body as an empty change set would be a silent corruption.

    The owner consumed the sequence, so it must advance here or every later
    delta is refused as a gap. But the fields the frame carried are UNKNOWN,
    not unchanged — writing an empty change set over canonical state and
    calling it applied is what leaves a follower permanently, quietly wrong.
    """
    store = FrontendStateStore(
        FrontendSessionState(session_id="s1", epoch="e1", conversation_title="before")
    )
    seen: list[FrontendUpdate] = []
    store.subscribe(seen.append)
    start = store.state.sequence

    state = store.apply_update(
        FrontendUpdate(
            epoch="e1",
            sequence=start + 1,
            degraded=True,
            degraded_reason="too large",
        )
    )

    assert state.sequence == start + 1
    assert state.conversation_title == "before"
    # Published, so an in-process subscriber and the resync path agree that a
    # delta was shed rather than one of them believing state is complete.
    assert [u.degraded for u in seen] == [True]


def test_ordinary_relay_frames_pass_through_untouched():
    """The guard is on the hot path, so the common case must not rewrite."""
    from local_operator.session.runtime.server import (
        _MAX_LINE_BYTES,
        relay_frame_or_degraded,
    )

    frame = {"op": "event", "data": {"type": "notice", "text": "hello", "kind": "note"}}
    assert relay_frame_or_degraded(frame, _MAX_LINE_BYTES) is frame


@pytest.mark.asyncio
async def test_compaction_never_assembles_an_unreadable_frame() -> None:
    """Merging individually-legal frames must not produce an oversized one.

    The guard runs at ``_enqueue_client_frame``, but ``_compact_event_queue``
    runs AFTER it and is the one operation that makes a frame bigger than
    anything the guard was shown: it concatenates ``delta`` fields and
    re-queues the result, which ``_send_to`` then writes with no size re-check.
    Measured on the real path, 20 frames of 908,157 B — every one legal on its
    own — merged to 1,060,157 B and killed a real pump with the precise failure
    the relay guard exists to prevent.

    The merge is refused rather than degraded because refusing is lossless:
    both frames are individually sendable.
    """
    from local_operator.session.runtime.server import _EVENT_QUEUE_MAX

    conn = SimpleNamespace(event_queue=asyncio.Queue(maxsize=_EVENT_QUEUE_MAX))

    # Ordinary streaming shape: a near-limit accumulated message with small
    # deltas, which is exactly the burst compaction exists to absorb.
    chunk = "z" * 1024
    # Near the limit but under it: a long assistant message still streaming.
    # Each frame is legal; 64 concatenated deltas are what push the merge over.
    accumulated = "y" * 1_020_000
    for _ in range(_EVENT_QUEUE_MAX):
        conn.event_queue.put_nowait(
            {
                "op": "event",
                "data": {
                    "type": "message_update",
                    "message": {"id": "m1", "role": "assistant", "text": accumulated},
                    "delta": chunk,
                },
            }
        )

    # Precondition: every input frame is individually legal, so the guard at
    # the chokepoint passes all of them and cannot be what saves us here.
    for frame in list(conn.event_queue._queue):
        assert len(json.dumps(frame).encode()) + 1 <= _MAX_LINE_BYTES

    before = "".join(str(f["data"]["delta"]) for f in list(conn.event_queue._queue))

    server = RuntimeServer.__new__(RuntimeServer)
    server._compact_event_queue(cast(Any, conn))

    # Whatever came out, every frame must be readable by the client.
    out = list(conn.event_queue._queue)
    assert out, "compaction must not empty the queue"
    for frame in out:
        size = len(json.dumps(frame).encode()) + 1
        assert size <= _MAX_LINE_BYTES, f"compaction emitted an unreadable {size}-byte frame"

    # LOSSLESSNESS is the property that makes refusing (rather than degrading)
    # defensible, and without this assertion the test above still passes
    # against a compaction that keeps the first frame and discards 63 deltas.
    # The delta stream is append-only, so concatenating it must be unchanged.
    assert "".join(str(f["data"]["delta"]) for f in out) == before


def _live_start(call_id: str) -> dict[str, Any]:
    return {"type": "tool_execution_start", "tool_call_id": call_id, "tool_name": "read"}


def _bounded_live_events(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run rows through the real wire boundary and hand back what survived."""
    state = FrontendSessionState(session_id="s1", epoch="e1", live_events=rows)
    payload = sync_wire_payload(
        FrontendSync(epoch=state.epoch, sequence=state.sequence, snapshot=state, live_cursor=None)
    )
    return payload["snapshot"]["live_events"]


def test_a_retained_tool_end_keeps_what_settles_the_card() -> None:
    """Truncation may take the payload, never the identity or the outcome.

    The seed exists so a viewer that reconnects mid-turn can settle a card for
    a call that finished while it was away. A bound that dropped ``is_error``
    or the id would leave the card live and hand it back to the retirement
    pass as ``⊘ interrupted`` — the artefact the retention removes.
    """
    survivors = _bounded_live_events([_live_start("c1"), _live_end("c1", text="R" * 500_000)])

    ends = [row for row in survivors if row["type"] == "tool_execution_end"]
    assert len(ends) == 1
    assert ends[0]["tool_call_id"] == "c1"
    assert ends[0]["is_error"] is False
    text = ends[0]["result"]["content"][0]["text"]
    assert text.endswith("…"), "a clipped preview must be marked as clipped"
    # A lone row gets the WHOLE frame budget; the floor is the guarantee for a
    # turn of many calls, not a ceiling for one.
    assert len(text) <= LIVE_EVENT_TEXT_FRAME_BUDGET_CHARS + 1
    assert text.startswith("RRR"), "the surviving preview must be the head of the result"


def test_the_text_floor_holds_when_a_turn_has_very_many_calls() -> None:
    """Every retained end stays legible however many calls the turn ran.

    A share divided by call count alone would shrink to nothing on a long
    turn, leaving cards that settle with an empty result. The floor is what
    keeps a clipped card readable rather than merely present.
    """
    rows: list[dict[str, Any]] = []
    for index in range(LIVE_EVENT_END_ROWS_MAX):
        rows.append(_live_end(f"c{index}", text="y" * 50_000))

    survivors = _bounded_live_events(rows)
    lengths = [len(row["result"]["content"][0]["text"]) for row in survivors]

    assert len(lengths) == LIVE_EVENT_END_ROWS_MAX
    assert min(lengths) >= LIVE_EVENT_TEXT_FLOOR_CHARS


def test_an_evicted_tool_end_takes_its_start_with_it() -> None:
    """Never leave a start whose end was dropped: that is a stranded spinner.

    Evicting the end alone would leave a card the viewer paints live and can
    never settle, which is the same ``⊘ interrupted`` outcome by another route.
    A start with NO end is a call still running and must always survive.
    """
    rows: list[dict[str, Any]] = []
    for index in range(LIVE_EVENT_END_ROWS_MAX + 50):
        rows.append(_live_start(f"done-{index}"))
        rows.append(_live_end(f"done-{index}", text="x" * 100))
    rows.append(_live_start("still-running"))

    survivors = _bounded_live_events(rows)
    ends = {row["tool_call_id"] for row in survivors if row["type"] == "tool_execution_end"}
    starts = {row["tool_call_id"] for row in survivors if row["type"] == "tool_execution_start"}

    assert len(ends) == LIVE_EVENT_END_ROWS_MAX
    # Newest kept: those are the cards most likely still on screen unsettled.
    assert "done-149" in ends and "done-0" not in ends
    # No start outlives its own end...
    assert starts - ends == {"still-running"}
    # ...and the call that never ended keeps its card.
    assert "still-running" in starts


#: The epoch a stamped seed end carries, as the fold copies it from the call's
#: own start. EIGHTEEN characters, which is the widest ``time.time()`` takes at
#: this magnitude and a width it commonly does take — ten integer digits plus
#: seven fractional ones, because the value is microsecond-quantised and a
#: float64 near 1.79e9 needs that seventh digit to round-trip. The width is the
#: point of the measurement below, so it is charged at the maximum the producer
#: can emit rather than at a shorter sample.
_STAMPED_EPOCH = 1_789_696_914.5158982

#: How many settled calls the measurement below folds, deliberately past the row
#: cap: what survives bounding is the charge the stamp is paid for.
_STAMPED_CALLS = 600


def _seed_sync_line(rows: list[dict[str, Any]]) -> int:
    """``_bounded_live_events`` plus the line: what the socket would write."""
    state = FrontendSessionState(session_id="s1", epoch="e1", live_events=rows)
    payload = sync_wire_payload(
        FrontendSync(epoch=state.epoch, sequence=state.sequence, snapshot=state, live_cursor=None)
    )
    return _line_bytes({"op": "frontend_sync", "data": payload})


def _fold_stamped_seed(count: int) -> list[dict[str, Any]]:
    """The seed ``count`` settled calls leave behind, folded the way the runtime folds.

    Mid-turn (``is_streaming``), because ``observe_event`` refreshes from the
    session at every ``tool_execution_end`` and a session with no turn in flight
    publishes no seed at all — which would leave every assertion below vacuous.
    """
    session = SimpleNamespace(
        effective_model=ModelSpec(
            provider="openai",
            model_id="gpt-5.6-sol",
            display_name="GPT 5.6 Solid",
            context_window=1_000_000,
            max_output_tokens=128_000,
            supports_images=True,
            supports_tools=True,
        ),
        is_streaming=True,
    )
    store = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="e1"))
    store.observe_event(session, AgentStartEvent(generation=1))
    for index in range(count):
        store.observe_event(
            session,
            ToolExecutionStartEvent(
                tool_call_id=f"call-{index}",
                tool_name="read",
                args={},
                started_at_epoch=_STAMPED_EPOCH + index,
            ),
        )
        store.observe_event(
            session,
            ToolExecutionEndEvent(
                tool_call_id=f"call-{index}",
                tool_name="read",
                result=ToolResult(
                    tool_call_id=f"call-{index}",
                    tool_name="read",
                    content=[TextContent(text=_SEED_TEXT)],
                ),
            ),
        )
    return list(store.state.live_events)


def test_the_seed_stamp_costs_a_bounded_sliver_of_the_line() -> None:
    """What the stamp costs, MEASURED on the wire rather than reasoned about.

    The stamp is one key per retained end, on a field already bounded to
    ``LIVE_EVENT_END_ROWS_MAX`` rows whose worst case is a large share of the
    socket's 1,048,576-byte line — the class guard above is what holds that field
    against every other field at maximum. "It must be small" is therefore not the
    claim worth making; the NUMBER is what decides whether the frame still fits,
    so the seed is serialized through the real boundary twice, once as the store
    holds it and once with that one key taken back off, and the difference is
    asserted.

    The rows are the FOLD's own, not written here by hand. A hand-built stamped
    row measures ``json.dumps`` and would pass on a build whose end arm never
    stamps at all — which is the whole change — so the measurement has to arrive
    the way the key arrives in production: on the end arm of
    ``_fold_live_event``, read from the anchor its start left. Each variant folds
    its own store, because the wire bound clips the snapshot it is given in
    place and a second pass over the same rows would measure clipped ones.
    """
    stamped = _seed_sync_line(_fold_stamped_seed(_STAMPED_CALLS))
    plain = _seed_sync_line(
        [
            {key: value for key, value in row.items() if key != "started_at_epoch"}
            for row in _fold_stamped_seed(_STAMPED_CALLS)
        ]
    )
    delta = stamped - plain

    # One key per SURVIVING row: the cap holds the seed at 100 regardless of how
    # long the turn ran, so the charge is bounded by the row count and does not
    # track the conversation. Under 1% of the line is the "far inside" claim
    # stated as a number rather than as confidence.
    assert 0 < delta < _MAX_LINE_BYTES // 100, f"the stamp added {delta:,} B to the seed line"
    assert (
        delta / LIVE_EVENT_END_ROWS_MAX < 50
    ), f"{delta / LIVE_EVENT_END_ROWS_MAX:.1f} B a row is not a sliver"
    # And the stamped line itself is still inside the socket's limit.
    assert stamped < _MAX_LINE_BYTES, f"a stamped seed line is {stamped:,} B"


@pytest.mark.asyncio
async def test_attach_succeeds_mid_turn_against_an_owner_with_a_heavy_seed(
    tmp_path: Path, monkeypatch
) -> None:
    """End to end over a real socket: a heavy in-flight seed still attaches.

    The serialization tests above measure the frame; this one proves the claim
    that matters. A viewer reconnecting into a long turn is the exact case the
    retained ``tool_execution_end`` was added for, so it is the case that must
    not be broken by the retention's own weight: without the wire bound this
    ``frontend_sync`` runs to megabytes, the reader refuses the line, and the
    connect degrades to the cold session the whole PR exists to prevent.

    The surviving seed is asserted to be USABLE, not merely present — each end
    keeps the id and outcome ``on_tool_ended`` needs to settle its card.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = FakeHandle()
    seed: list[dict[str, Any]] = []
    for index in range(600):
        seed.append(_live_start(f"call-{index}"))
        # Every payload shape a real turn produces, not just text: an image
        # block alone is over the line limit, and `details` is what the MCP
        # bridge fills. A seed of pure text cannot prove the socket survives.
        end = _live_end(f"call-{index}", text=_SEED_TEXT)
        end["result"]["content"].append(
            {"type": "image", "data": _IMAGE_B64, "mime_type": "image/png"}
        )
        end["result"]["details"] = {"server_result": {"blob": _DETAILS_BLOB}}
        seed.append(end)
    handle._frontend.mutate(jobs=_jobs(200, 500), live_events=seed)

    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    remote = None
    try:
        record = await _record(tmp_path)
        remote = await AttachedSession.connect(
            record, "s1", config_dir=tmp_path, takeover_factory=_never
        )
        # Connecting at all is the assertion the bound exists to protect.
        live = remote.frontend_state.live_events
        ends = [row for row in live if row.get("type") == "tool_execution_end"]
        assert 0 < len(ends) <= LIVE_EVENT_END_ROWS_MAX
        # Newest survive: those are the cards still unsettled on screen.
        assert ends[-1]["tool_call_id"] == "call-599"
        # And every survivor can still settle its card.
        assert all(row["tool_call_id"] and "is_error" in row for row in ends)
    finally:
        if remote is not None:
            await remote.dispose()
        registrant.close()


def _live_image_end(call_id: str, *, b64: str) -> dict[str, Any]:
    """A completed `read` of a PNG — the shape with no ``text`` key at all."""
    return {
        "type": "tool_execution_end",
        "tool_call_id": call_id,
        "tool_name": "read",
        "is_error": False,
        "result": {
            "tool_call_id": call_id,
            "tool_name": "read",
            "content": [{"type": "image", "data": b64, "mime_type": "image/png"}],
            "is_error": False,
        },
    }


def test_an_image_result_cannot_ride_the_seed_verbatim() -> None:
    """A block with no ``text`` key must still be bounded.

    ``ImageContent`` carries base64 under ``data``. One permitted image is
    ~1.4 MB encoded — larger than the whole socket line limit on its own — so
    a bound that inspects ``text`` does not merely clip it badly, it never
    sees it. The row survives (it is what settles the card) and the block is
    replaced by a marker rather than deleted, so the card does not read as a
    tool that returned nothing.
    """
    survivors = _bounded_live_events([_live_image_end("img", b64="A" * 1_400_000)])

    end = survivors[0]
    assert end["tool_call_id"] == "img" and end["is_error"] is False
    block = end["result"]["content"][0]
    assert LIVE_EVENT_BLOCK_ELIDED_PLACEHOLDER in block["text"]
    assert "A" * 1_000 not in json.dumps(end), "the base64 payload must not reach the wire"
    assert len(json.dumps(end)) < LIVE_EVENT_TEXT_FRAME_BUDGET_CHARS


def test_fat_result_details_cannot_ride_the_seed_verbatim() -> None:
    """``result.details`` is bounded too — the MCP bridge fills it.

    ``details`` holds the bridge's whole ``server_result`` dump and is not
    rendered on the card, so it is the cheapest thing to shed and the first
    thing dropped. 50 such calls measured 2.6 MB before this.
    """
    row = _live_end("mcp", text="ok")
    row["result"]["details"] = {"server_result": {"blob": "D" * 500_000}}

    end = _bounded_live_events([row])[0]

    assert end["result"]["details"] is None
    assert "D" * 1_000 not in json.dumps(end)
    # The card still settles and still shows what the tool said.
    assert end["result"]["content"][0]["text"] == "ok"


def test_a_small_ordinary_result_is_left_exactly_alone() -> None:
    """The bound is a ceiling, not a rewrite: the common row must be untouched.

    Worth asserting because every other test here drives the clipping paths;
    without this, a bound that mangled ordinary results would look correct.
    """
    row = _live_end("ok", text="3 files changed")
    row["result"]["details"] = {"added": 3, "removed": 1}

    end = _bounded_live_events([row])[0]

    assert end["result"]["content"][0]["text"] == "3 files changed"
    assert end["result"]["details"] == {"added": 3, "removed": 1}


def test_the_headline_of_a_clipped_result_survives_beside_an_image() -> None:
    """A mixed result keeps its text preview AND settles, in one row.

    The realistic shape after a browser screenshot or an image ``read``: text
    the user wants to read, plus a payload that cannot ride. Both paths run on
    the same row here, which is what the round-3 defect got wrong.
    """
    row = _live_end("mixed", text="HEADLINE. " + "z" * 300_000)
    row["result"]["content"].append(
        {"type": "image", "data": "B" * 1_400_000, "mime_type": "image/png"}
    )
    row["result"]["details"] = {"server_result": {"blob": "D" * 200_000}}

    end = _bounded_live_events([row])[0]
    text_block, image_block = end["result"]["content"]

    assert text_block["text"].startswith("HEADLINE. ")
    assert text_block["text"].endswith("…")
    assert LIVE_EVENT_BLOCK_ELIDED_PLACEHOLDER in image_block["text"]
    assert end["result"]["details"] is None
    assert len(json.dumps(end)) < LIVE_EVENT_TEXT_FRAME_BUDGET_CHARS + 1_000


def test_block_count_is_bounded_the_way_block_size_is() -> None:
    """Many blocks in one result must not multiply the row's share.

    The floor is a promise that the CARD stays legible, so it is spent once
    per row. Granted per block it becomes an entitlement instead of a ceiling:
    N blocks cost N x floor and the row has no bound at all. That regression
    was introduced once by moving the floor one loop level inward during a
    rewrite, and it measured 1,102,743 B at the 100-row cap against a
    1,048,576-byte limit while the per-row form stayed flat.

    Pinned here because ``content`` is typed ``list[dict[str, Any]]`` and this
    module deliberately does not enumerate what rides in it — a producer that
    starts emitting many blocks is a change in DATA, which no test of block
    SIZE would catch.
    """
    row = _live_end("many", text="a" * 5_000)
    row["result"]["content"] = [{"type": "text", "text": "a" * 5_000} for _ in range(200)]

    end = _bounded_live_events([row])[0]
    cost = len(json.dumps(end))

    # The whole row lands within one share plus its own envelope — NOT within
    # 200 shares. The exact ceiling is not the assertion; not scaling with
    # block count is.
    assert cost < LIVE_EVENT_TEXT_FRAME_BUDGET_CHARS * 2
    # The TEXT the row carries is one share's worth in total, spent in order
    # until it runs out. Asserting the sum rather than any per-block length is
    # the point: the defect was that each block could re-claim the floor, so
    # the total is what distinguishes a shared ceiling from N entitlements.
    total_text = sum(len(block.get("text") or "") for block in end["result"]["content"])
    assert total_text <= LIVE_EVENT_TEXT_FRAME_BUDGET_CHARS
    # Blocks past the budget are clipped to nothing rather than each keeping a
    # floor's worth. Under the per-block floor all 200 sat at or above it.
    starved = [
        block
        for block in end["result"]["content"]
        if len(block.get("text") or "") < LIVE_EVENT_TEXT_FLOOR_CHARS
    ]
    assert len(starved) > 150, "the floor was granted per block, not per row"
    # ...and the row still settles its card.
    assert end["tool_call_id"] == "many" and end["is_error"] is False


def test_the_row_cost_of_many_blocks_does_not_grow_with_their_number() -> None:
    """The structural invariant behind the test above, stated as a comparison.

    A ceiling that holds at 10 blocks and quietly scales at 2,000 is the
    defect this pins; comparing the two is what distinguishes a real bound
    from a number that merely happened to fit.
    """
    costs = []
    for count in (10, 2_000):
        row = _live_end(f"n{count}", text="a" * 5_000)
        row["result"]["content"] = [{"type": "text", "text": "a" * 5_000} for _ in range(count)]
        costs.append(len(json.dumps(_bounded_live_events([row])[0])))

    ten, many = costs
    # 200x the blocks must not mean anything like 200x the bytes. Only the
    # extra blocks' fixed envelopes may grow; their TEXT comes out of the one
    # shared budget, so the ratio stays near 1 rather than tracking the count.
    # Under the per-block floor this grew without limit, which is why the
    # COMPARISON is the assertion and neither number alone would serve.
    assert many < ten * 3, f"row cost scaled with block count: {ten} -> {many}"


def test_the_elided_marker_separates_itself_from_a_caption() -> None:
    """The marker must not run into the text of the block before it.

    ``ToolResult.text`` joins content blocks with ``""``, so a caption
    followed by a shed image rendered as
    ``screenshot of the page[dropped from the reconnect snapshot…]`` — the
    marker read as part of what the tool said (round-4 Q4-2, caught in a
    rendered frame). Asserted through the real ``ToolResult.text`` rather
    than on the block dict, because the join is where the defect lived.
    """
    row = _live_end("shot", text="screenshot of the page")
    row["result"]["content"].append(
        {"type": "image", "data": "A" * 1_400_000, "mime_type": "image/png"}
    )

    end = _bounded_live_events([row])[0]
    rendered = ToolResult.model_validate(end["result"]).text

    assert "page\n[dropped" in rendered
    assert "page[dropped" not in rendered


def test_a_lone_elided_marker_does_not_open_with_a_blank_line() -> None:
    """The separator is conditional: nothing before it means nothing to separate.

    An unconditional leading newline would open the card with an empty row
    for the common single-image result, trading one cosmetic defect for
    another.
    """
    end = _bounded_live_events([_live_image_end("img", b64="A" * 1_400_000)])[0]
    rendered = ToolResult.model_validate(end["result"]).text

    assert rendered == LIVE_EVENT_BLOCK_ELIDED_PLACEHOLDER
    assert not rendered.startswith("\n")


def test_derived_state_labels_are_real_and_immutable() -> None:
    """The copy-free LABEL list must name real properties returning fresh strings.

    The sibling of ``test_shareable_state_fields_are_real_and_immutable`` for
    ``read_label``, and it exists because that guard cannot see these: it is
    driven off ``model_fields``, and a derived label is a PROPERTY, so a label
    added to ``_DERIVED_STATE_LABELS`` is invisible to every assertion above.

    Two properties are checked, and both are the safety argument rather than
    tidiness. A name that is not a real property would pass the membership gate
    and then raise ``AttributeError`` on a per-frame path — the exact shape
    round 2 caught in the field allow-list (``conversation_name`` for
    ``conversation_title``). And a property returning one of the state's OWN
    objects would share it with none of the field allow-list's scrutiny, which
    is precisely what keeping the specs off that list exists to prevent.
    """
    unknown = [
        name for name in sorted(_DERIVED_STATE_LABELS) if not hasattr(FrontendSessionState, name)
    ]
    assert not unknown, (
        f"copy-free label(s) that are not properties of FrontendSessionState: {unknown}. "
        "`read_label` checks membership BEFORE `getattr`, so a name that is not real "
        "passes the guard and then raises AttributeError on a per-frame path."
    )

    for name in sorted(_DERIVED_STATE_LABELS):
        attribute = getattr(FrontendSessionState, name)
        assert isinstance(attribute, property), (
            f"{name!r} is not a derived property. `read_label` exists for values COMPUTED "
            "per read; a stored field belongs in _SHAREABLE_STATE_FIELDS, where the "
            "immutability guard can see it."
        )

    # A fresh value per read is what makes sharing safe here: the caller holds
    # a string the property just built, never the spec it was built from.
    state = FrontendSessionState(
        session_id="s1",
        epoch="e1",
        selected_model=FrontendModelSpec(provider="openai", model_id="gpt-4o"),
        effective_model=FrontendModelSpec(provider="anthropic", model_id="claude"),
    )
    store = FrontendStateStore(state)
    for name in sorted(_DERIVED_STATE_LABELS):
        value = store.read_label(name)
        assert isinstance(value, str), f"{name!r} must return a str, got {type(value)!r}"


def test_read_label_refuses_a_name_that_is_not_a_derived_label() -> None:
    """The gate is enforced, not documented — including against real properties.

    ``FrontendSessionState`` has other properties, and a future one could
    return a mutable object. Membership rather than "is it a property" is what
    keeps such a value off this path by default.
    """
    store = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="e1"))

    with pytest.raises(KeyError):
        store.read_label("jobs")
    with pytest.raises(KeyError):
        store.read_label("selected_model")
    with pytest.raises(KeyError):
        store.read_label("not_a_property_at_all")


def test_read_label_refuses_a_label_that_is_not_a_str() -> None:
    """An allow-listed name whose value is not a `str` must FAIL, not stringify.

    Review round 1 (MINOR): the boundary used to read
    ``return str(getattr(...))``, so a label property whose return type drifted
    — a tuple-shaped label rendering ``(a, b)`` — passed silently. The
    coercion could never share state (``str()`` always builds fresh); what it
    hid was the CONTRACT: a non-str is exactly the shape the allow-list's
    closure test exists to catch, and the boundary is where a drift it missed
    has to stop. Now a `TypeError`, the label sibling of ``read_field``'s
    ``KeyError`` on a non-allowlisted name.

    Reached by swapping the store's state for one whose label is not a str,
    which exercises the boundary directly without mutating the pydantic model
    class behind it.
    """
    store = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="e1"))
    store._state = SimpleNamespace(model_label=("openai", "gpt-4o"))  # type: ignore[assignment]

    with pytest.raises(TypeError):
        store.read_label("model_label")

    # The boundary still serves a genuine str from a genuine state.
    store._state = FrontendSessionState(
        session_id="s1",
        epoch="e1",
        selected_model=FrontendModelSpec(provider="openai", model_id="gpt-4o"),
    )
    assert store.read_label("model_label") == "openai/gpt-4o"


def _spec_state() -> FrontendSessionState:
    """A state carrying both specs, a roster and a usage row."""
    return FrontendSessionState(
        session_id="s1",
        epoch="e1",
        conversation_title="a named conversation",
        goal="ship it",
        active_agent="coder",
        active_team="lopdev",
        history_generation=4,
        selected_model=FrontendModelSpec(provider="openai", model_id="gpt-4o"),
        effective_model=FrontendModelSpec(provider="anthropic", model_id="claude"),
        last_usage=FrontendUsage(input_tokens=10, output_tokens=5),
        jobs=[JobState(id="j1", type="task", status="running")],
    )


def _remote_with_state(tmp_path: Path, state: FrontendSessionState) -> AttachedSession:
    """A viewer bound to a REAL store, with no socket.

    The accessors under test read only the store, so a live connection would
    add a fixture without adding coverage.
    """
    remote = AttachedSession(config_dir=tmp_path, session_id="s1", takeover_factory=_never)
    remote._frontend_store = FrontendStateStore(state)
    return remote


def test_copy_free_accessors_return_what_the_clone_returned(tmp_path: Path) -> None:
    """Converting an accessor to the copy-free path must not change its answer.

    The whole value of the conversion is that it is invisible to callers: the
    band paints the same string, the refresh compares the same epoch. Asserted
    against ``frontend_state`` — the clone the accessors used to read — so this
    is a direct equivalence rather than a restatement of the new code.
    """
    state = _spec_state()
    remote = _remote_with_state(tmp_path, state)
    snapshot = remote.frontend_state

    assert remote.model_label == snapshot.model_label == "openai/gpt-4o"
    assert remote.effective_model_label == snapshot.effective_model_label == "anthropic/claude"
    assert remote.goal == snapshot.goal == "ship it"
    assert remote.conversation_name == snapshot.conversation_title == "a named conversation"
    assert remote.active_agent == snapshot.active_agent == "coder"
    assert remote.active_team_name == snapshot.active_team == "lopdev"
    assert remote.epoch == snapshot.epoch == "e1"
    assert remote._read_state_field("history_generation") == snapshot.history_generation == 4


def test_copy_free_accessors_cannot_corrupt_the_store(tmp_path: Path) -> None:
    """A caller mutating a returned value must not reach canonical state.

    This is the invariant the whole-state clone provided and the reason the
    allow-list is a safety argument rather than a convenience list. Every
    converted accessor returns either an immutable scalar or a freshly built
    string, so the mutation a caller CAN perform is rebinding its own local
    name — which is asserted here by re-reading the store afterwards.
    """
    remote = _remote_with_state(tmp_path, _spec_state())

    label = remote.model_label
    label += "/tampered"
    effective = remote.effective_model_label
    effective += "/tampered"
    goal = remote.goal
    goal += " and then some"

    assert remote.model_label == "openai/gpt-4o"
    assert remote.effective_model_label == "anthropic/claude"
    assert remote.goal == "ship it"

    # The specs themselves must never leave the store through a label read: a
    # label that handed back the spec's own string would still be safe (str is
    # immutable), but a label read must not be a route to the OBJECT.
    store = remote._frontend_store
    assert store is not None
    canonical = store._state.selected_model
    assert canonical is not None
    assert canonical.model_id == "gpt-4o"


def test_model_and_usage_accessors_still_deep_copy(tmp_path: Path) -> None:
    """The accessors NOT converted must keep the clone that protects them.

    ``model``/``effective_model`` hand out a non-frozen ``ModelSpec`` and
    ``restored_usage`` a ``Usage`` the harness accumulates in place with ``+=``
    (``harness/jobs.py``, ``harness/subagent.py``). Sharing either instance is
    the invariant loss review round 2 (Q6/F4) rejected, so these must remain on
    the copying path even though their sibling label accessors no longer are.

    Asserted by MUTATING what they return and re-reading the store, which fails
    on a shared instance and passes on a copy — the property itself rather than
    the implementation detail that currently provides it.
    """
    remote = _remote_with_state(tmp_path, _spec_state())
    store = remote._frontend_store
    assert store is not None

    spec = remote.model
    spec.model_id = "tampered"
    assert store._state.selected_model is not None
    assert store._state.selected_model.model_id == "gpt-4o"
    assert remote.model.model_id == "gpt-4o"

    effective = remote.effective_model
    effective.model_id = "tampered"
    assert store._state.effective_model is not None
    assert store._state.effective_model.model_id == "claude"

    usage = remote.restored_usage()
    assert usage is not None
    usage.input_tokens += 1_000_000
    canonical_usage = store._state.last_usage
    assert canonical_usage is not None
    assert canonical_usage.input_tokens == 10

    # And the label accessors keep reporting canonical state after all of that,
    # which is the pairing that matters: the fast path must not be a way to
    # observe a corruption the slow path prevented.
    assert remote.model_label == "openai/gpt-4o"
    assert remote.effective_model_label == "anthropic/claude"


# ---------------------------------------------------------------------------
# The INBOUND twin: a frame the CLIENT sends that the owner cannot read.
#
# Everything above guards frames travelling owner -> viewer. The same 1 MiB
# line limit applies to the other direction and had no protection at all: the
# runtime's reader loop called `readline()` OUTSIDE the `try` that catches
# `ValueError`, so an over-limit inbound line escaped through the reader task
# and the `finally` dropped the connection. One pasted screenshot over ~780 KB
# of source was enough, which the operator experienced as "sending a message
# with an image exits lop and I have to run `lop --resume`".
# ---------------------------------------------------------------------------


def _png_bytes(width: int, height: int) -> bytes:
    """A PNG of CONTINUOUS-TONE content, which is what makes it a real fixture.

    The content matters more than the size here. Pure noise and a flat fill are
    both pathological for the ladder under test — noise defeats every codec and
    a flat fill compresses to nothing, so either one tests the fixture rather
    than the refit. Blurred noise behaves the way a photograph or a screenshot
    does: PNG stores it badly (no flat runs to pack) and JPEG stores it well,
    which is the whole premise of preferring a re-encode over lost pixels.
    """
    Image = pytest.importorskip("PIL.Image")
    ImageFilter = pytest.importorskip("PIL.ImageFilter")
    rng = random.Random(width * height)
    coarse = Image.frombytes(
        "RGB",
        (width // 4, height // 4),
        bytes(rng.getrandbits(8) for _ in range((width // 4) * (height // 4) * 3)),
    )
    image = coarse.resize((width, height), Image.BILINEAR).filter(ImageFilter.GaussianBlur(1.2))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _wire_image(width: int, height: int) -> dict[str, str]:
    return {
        "mime_type": "image/png",
        "data_b64": base64.b64encode(_png_bytes(width, height)).decode("ascii"),
    }


class _ImageRecordingHandle(FakeHandle):
    """A handle that KEEPS the images it was given.

    ``FakeHandle`` records only the text, and the whole question here is what
    pixels survived the wire — so a test asserting on its calls could not tell
    a delivered image from a dropped one.
    """

    def __init__(self) -> None:
        super().__init__()
        self.received: list[tuple[str, list[Any]]] = []

    async def prompt(self, text, images=None, command_id=None):  # noqa: ANN001, ANN202
        self.received.append((text, list(images or [])))
        return await super().prompt(text, images, command_id)

    async def steer(self, text, images=None):  # noqa: ANN001, ANN202
        self.received.append((f"steer:{text}", list(images or [])))
        return await super().steer(text, images)

    async def slash_images(self, command, args, images):  # noqa: ANN001, ANN202
        self.received.append((f"slash:{command}", list(images or [])))
        return "slash ok"


def test_an_oversized_prompt_frame_is_the_shape_that_killed_the_session() -> None:
    """The regression is real: an ordinary pasted screenshot overflows the line.

    The sibling of ``test_ten_jobs_at_the_cap_overflow_the_line_limit_without_
    the_fix`` for the inbound direction. Asserting the UNGUARDED size keeps the
    tests below honest — if images ever got small enough to fit anyway, those
    would pass for the wrong reason and this one would fail loudly instead.
    """
    image = _wire_image(1400, 1400)
    naive = _line_bytes(
        {
            "op": "prompt",
            "req": 1,
            "command_id": str(uuid.uuid4()),
            "text": "what does this show?",
            "images": [image],
        }
    )
    assert naive > _MAX_LINE_BYTES, (
        "the fixture no longer reproduces the oversized inbound frame; "
        f"{naive} bytes is under the {_MAX_LINE_BYTES} limit"
    )


@pytest.mark.asyncio
async def test_an_oversized_inbound_frame_does_not_kill_the_session(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """THE BUG, end to end: the connection must survive a frame it cannot read.

    Driven against the REAL ``RuntimeServer`` over a REAL socket with a
    deliberately unguarded write, which is what an OLD client (or any peer that
    is not ``AttachClient``) does. Before the fix the reader loop's
    ``readline`` raised ``ValueError`` past the ``ConnectionResetError`` handler
    and the ``finally`` dropped the client — the session death the operator hit.

    The assertion that matters is the SECOND message: surviving the bad frame is
    only useful if the session is still usable afterwards, and that is precisely
    what the operator lost.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = _ImageRecordingHandle()
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    writer = None
    try:
        record = await _record(tmp_path)
        reader, writer = await asyncio.open_connection(
            "127.0.0.1", record.control_port, limit=_MAX_LINE_BYTES
        )
        writer.write(json.dumps({"key": record.control_key, "client": "attach"}).encode() + b"\n")
        await writer.drain()
        welcome = json.loads((await asyncio.wait_for(reader.readline(), timeout=5)).decode())
        assert welcome.get("op") in ("projection", "welcome")

        # Unguarded on purpose: this is the frame the fixed client would never
        # send and an older one still does.
        oversized = {
            "op": "prompt",
            "req": 1,
            "command_id": str(uuid.uuid4()),
            "text": "here is a screenshot",
            "images": [{"mime_type": "image/png", "data_b64": "A" * (_MAX_LINE_BYTES + 350_000)}],
        }
        assert _line_bytes(oversized) > _MAX_LINE_BYTES
        with caplog.at_level(logging.ERROR, logger="local_operator.session.runtime.server"):
            writer.write(json.dumps(oversized).encode() + b"\n")
            await writer.drain()

            # THE NEXT MESSAGE, which is the whole point. On the pre-fix tree
            # the socket is already gone and this ack never arrives.
            follow_up = {
                "op": "prompt",
                "req": 2,
                "command_id": str(uuid.uuid4()),
                "text": "the next message",
            }
            writer.write(json.dumps(follow_up).encode() + b"\n")
            await writer.drain()
            reply = None
            deadline = asyncio.get_running_loop().time() + 10
            while asyncio.get_running_loop().time() < deadline:
                line = await asyncio.wait_for(reader.readline(), timeout=10)
                assert line, "the runtime closed the connection; the oversized frame killed it"
                frame = json.loads(line.decode())
                if frame.get("req") == 2:
                    reply = frame
                    break
            assert reply is not None, "the follow-up was never answered"
            assert reply.get("op") == "ack", f"the follow-up was refused: {reply}"

        # The oversized frame was DISCARDED, not delivered half-parsed.
        assert [text for text, _ in handle.received] == ["the next message"]
        # And it was reported loudly enough to find, naming the limit.
        logged = "\n".join(record.getMessage() for record in caplog.records)
        assert "line limit" in logged, f"the discard was not reported: {logged!r}"
        assert str(_MAX_LINE_BYTES) in logged
    finally:
        if writer is not None:
            writer.close()
        registrant.close()


@pytest.mark.asyncio
async def test_a_large_pasted_image_is_refitted_and_actually_arrives(
    tmp_path: Path, monkeypatch
) -> None:
    """The product half: an ordinary paste must SEND, not be refused.

    The operator pastes screenshots routinely, and the sizes that overflow the
    frame are ordinary — one composer-bounded render measured 1.23 MB of base64
    on this machine. So the client refits rather than rejecting, and the
    assertion is that the image genuinely reaches the owner: a guard that
    silently dropped the attachment would pass a "did not crash" test while
    losing the user's work.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = _ImageRecordingHandle()
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    client = AttachClient(lambda _projection: None, lambda _reason: None)
    try:
        record = await _record(tmp_path)
        await client.connect(record, "s1")
        image = _wire_image(1400, 1400)
        assert _line_bytes({"op": "prompt", "images": [image]}) > _MAX_LINE_BYTES

        detail = await client.prompt("what does this show?", images=[image])
        assert detail == "prompt ok"
        assert client.connected, "the send severed the connection"

        text, delivered = handle.received[-1]
        assert text == "what does this show?"
        assert len(delivered) == 1, "the attachment was dropped instead of resized"
        arrived = delivered[0]
        payload = getattr(arrived, "data", None) or arrived.get("data_b64")
        # It really is an image, and it really is smaller than the budget.
        decoded = base64.b64decode(payload)
        info = sniff_image(decoded)
        assert info is not None, "what arrived is not a decodable image"
        assert len(payload) < _MAX_LINE_BYTES

        # The session keeps working afterwards, which is the operator's actual
        # complaint — the send used to be the thing that ended it.
        assert await client.prompt("and a follow-up") == "prompt ok"
        assert client.connected
    finally:
        client.close()
        registrant.close()


@pytest.mark.asyncio
async def test_the_refit_log_names_the_payload_and_the_frame_as_what_they_are(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """QA round 3, Q1: the one fix in the round-2 delta that had no test.

    The refit log line carries TWO quantities, and round 2 fixed the second
    one reporting the first: the clause reading ``to N bytes of image payload``
    said ``refitted_size`` — the WHOLE frame, the user's text included — which
    understated-by-conflation was harmless beside a fixed 64 KiB reserve and
    became a 3.25x-16.75x overstatement of the attachments once up to 1 MiB of
    text sat inside the number. Every other fix in that delta gained a test
    that goes red when reverted; this one did not, so the conflation could
    silently return. This pins the logged payload figure against the bytes
    the owner actually received — exact, not approximate, because both sides
    of the comparison are measured on the same send.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = _ImageRecordingHandle()
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    client = AttachClient(lambda _projection: None, lambda _reason: None)
    # Substantial text is the regime the old conflation overstated: the frame
    # figure must dwarf the payload figure, or the assertion below could pass
    # with the two quantities swapped back together.
    text = "context: " + ("the model must read this. " * 12_000)
    try:
        record = await _record(tmp_path)
        await client.connect(record, "s1")
        image = _wire_image(1400, 1400)
        assert _line_bytes({"op": "prompt", "text": text, "images": [image]}) > _MAX_LINE_BYTES

        with caplog.at_level(logging.WARNING, logger="local_operator.mobile.attach_client"):
            assert await client.prompt(text, images=[image]) == "prompt ok"
        assert client.connected, "the send severed the connection"
    finally:
        client.close()
        registrant.close()

    refit = [record for record in caplog.records if "bytes of image payload" in record.getMessage()]
    assert len(refit) == 1, f"expected one refit line, got {len(refit)}"
    logged = refit[0].getMessage()
    match = re.search(
        r"resized \d+ image\(s\) to (\d+) bytes of image payload and the frame "
        r"is now (\d+) bytes",
        logged,
    )
    assert match is not None, f"the refit line does not carry both figures: {logged!r}"
    logged_payload, logged_frame = (int(match.group(1)), int(match.group(2)))

    _prompt_text, delivered = handle.received[-1]
    assert len(delivered) == 1, "the attachment was dropped instead of resized"
    payload = getattr(delivered[0], "data", None) or delivered[0].get("data_b64")
    assert isinstance(payload, str) and payload, "no image payload reached the owner"
    assert logged_payload == len(payload), (
        f"the log's image-payload figure is {logged_payload:,} bytes but what "
        f"arrived is {len(payload):,} — the line is reporting the frame again"
    )
    assert logged_frame > logged_payload, (
        "the frame and payload figures agree, so the two quantities the line "
        "exists to distinguish have collapsed back into one"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["prompt", "steer", "slash"])
async def test_every_image_bearing_op_is_guarded_not_just_prompt(
    tmp_path: Path, monkeypatch, op: str
) -> None:
    """``steer`` and ``slash`` carry images too, on the same socket.

    Guarding ``prompt`` alone would leave two live routes to the same session
    death: steering mid-turn with a pasted image, and a slash command that
    takes attachments (``slash_images``). Parametrized rather than copied so a
    FOURTH image-bearing op cannot quietly skip the guard — it shares the one
    seam in ``_request_frame``.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = _ImageRecordingHandle()
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    client = AttachClient(lambda _projection: None, lambda _reason: None)
    try:
        record = await _record(tmp_path)
        await client.connect(record, "s1")
        images = [_wire_image(1400, 1400)]
        assert _line_bytes({"op": op, "images": images}) > _MAX_LINE_BYTES

        if op == "prompt":
            await client.prompt("look", images=images)
        elif op == "steer":
            await client.steer("look", images=images)
        else:
            await client.slash("compact", "", images=images)

        assert client.connected, f"{op} with an oversized image severed the connection"
        _text, delivered = handle.received[-1]
        assert len(delivered) == 1, f"{op} lost its attachment"
    finally:
        client.close()
        registrant.close()


@pytest.mark.asyncio
async def test_several_images_share_one_frame_budget(tmp_path: Path, monkeypatch) -> None:
    """N images must fit TOGETHER, not each against the whole limit.

    The subtle way to get this wrong: refit every image against the full 1 MiB
    and each one passes while the frame still overflows. Two composer-bounded
    screenshots already serialize past the limit on this machine, so the
    multi-image case is the ordinary one rather than an edge.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = _ImageRecordingHandle()
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    client = AttachClient(lambda _projection: None, lambda _reason: None)
    try:
        record = await _record(tmp_path)
        await client.connect(record, "s1")
        images = [_wire_image(900 + index * 60, 900) for index in range(4)]

        assert await client.prompt("compare these", images=images) == "prompt ok"
        assert client.connected

        _text, delivered = handle.received[-1]
        assert len(delivered) == 4, "an attachment was dropped rather than resized"
        rebuilt = [
            {
                "mime_type": getattr(image, "mime_type", None) or image.get("mime_type"),
                "data_b64": getattr(image, "data", None) or image.get("data_b64"),
            }
            for image in delivered
        ]
        # The FRAME is what had to fit, so that is what is measured.
        assert _line_bytes({"op": "prompt", "req": 1, "images": rebuilt}) <= _MAX_LINE_BYTES
    finally:
        client.close()
        registrant.close()


@pytest.mark.asyncio
async def test_an_unsendable_message_is_refused_by_name_not_silently_lost(
    tmp_path: Path, monkeypatch
) -> None:
    """A refusal must reach the USER, and must not take the session with it.

    The user's composer content is their work: the two ways to get this wrong
    are to drop it silently and to kill the connection reporting it. So the
    refusal is an exception the TUI turns into a notice (and a restored draft),
    the wording names what to do, and the session is still usable after it.

    Two shapes, because they need different sentences: prose over the limit
    (nothing to resize) and an attachment that is not a decodable image at all
    — telling someone to shrink bytes that were never an image sends them off
    fixing the wrong thing.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = _ImageRecordingHandle()
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    client = AttachClient(lambda _projection: None, lambda _reason: None)
    try:
        record = await _record(tmp_path)
        await client.connect(record, "s1")

        with pytest.raises(OversizedRequest) as prose:
            await client.prompt("x" * (_MAX_LINE_BYTES + 200_000))
        assert "shorten" in str(prose.value), str(prose.value)
        # The LIMIT, in the same scale as the size beside it. Asserted as "the
        # sentence carries the ceiling" rather than against a raw byte count:
        # both figures print as MB now, because a refusal that quotes
        # `1,341,208 bytes` against an image refusal quoting MB makes the user
        # compare two scales to understand one failure (design round 1, D1).
        assert _megabytes(_MAX_LINE_BYTES) in str(prose.value), "the refusal hides the actual limit"
        assert client.connected, "reporting the refusal killed the connection"

        junk = {
            "mime_type": "image/png",
            "data_b64": base64.b64encode(b"\x00" * (_MAX_LINE_BYTES + 200_000)).decode("ascii"),
        }
        with pytest.raises(OversizedRequest) as unreadable:
            await client.prompt("look at this", images=[junk])
        # Named by POSITION so it points at a specific composer chip, and NOT
        # described as merely "too large", which would be the wrong remedy.
        assert "image 1" in str(unreadable.value), str(unreadable.value)
        assert "not a readable image" in str(unreadable.value), str(unreadable.value)
        assert client.connected

        # Nothing was delivered, and the session still works.
        assert handle.received == []
        assert await client.prompt("a normal message") == "prompt ok"
    finally:
        client.close()
        registrant.close()


@pytest.mark.asyncio
async def test_an_unreadable_attachment_keeps_its_own_sentence_when_the_text_is_the_bulk(
    tmp_path: Path, monkeypatch
) -> None:
    """Review round 3, NIT-1: two failures, two remedies, and the rewrite must
    not collapse them.

    When the text has eaten the frame's budget, :func:`fit_request_frame`
    re-blames a SIZE failure on the text — the copy call review round 2
    (MAJOR-4) argued for, because a per-image share rounding to ``0.0 MB``
    points at a screenshot when only shortening the prompt can help.

    That rewrite used to catch the UNREADABLE refusal too, since it is also an
    ``OversizedRequest``. So a corrupt attachment on a text-heavy frame told
    the user to "shorten the text or send the images on their own" — advice
    that cannot work, because those bytes are not an image at any size and no
    amount of shortening makes them one. The remedy there is always "remove
    it", whatever the budget looks like, which is why the refusal got its own
    class (``UnreadableImageRequest``) rather than a message check.

    The sibling test above covers the same junk payload with a ROOMY budget;
    this one is the text-dominated budget, the only regime where the rewrite
    runs. Both must produce the same sentence.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = _ImageRecordingHandle()
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    client = AttachClient(lambda _projection: None, lambda _reason: None)
    try:
        record = await _record(tmp_path)
        await client.connect(record, "s1")

        # THE FIXTURE MUST REACH THE REWRITE, or this asserts nothing: the
        # text has to leave less than `_MIN_VIABLE_IMAGE_BUDGET_BYTES` for the
        # images, which is the only condition under which the text-blaming
        # sentence is selected at all.
        text = "x" * 1_015_000
        junk = {
            "mime_type": "image/png",
            "data_b64": base64.b64encode(b"\x00" * 40_000).decode("ascii"),
        }
        probe = {"op": "prompt", "req": 1, "text": text, "images": [junk]}
        assert (
            len(json.dumps(probe).encode()) + 1 > _READ_LIMIT_BYTES
        ), "the fixture no longer crosses the line limit, so the refit never runs"
        overhead = _frame_overhead_bytes(probe)
        budget = _READ_LIMIT_BYTES - overhead - _FRAME_ENCODING_SLACK_BYTES
        assert 0 < budget < _MIN_VIABLE_IMAGE_BUDGET_BYTES, (
            f"the fixture leaves {budget} bytes for its images; the rewrite "
            "under test only runs below the text-is-the-bulk gate"
        )

        with pytest.raises(OversizedRequest) as refusal:
            await client.prompt(text, images=[junk])
        sentence = str(refusal.value)
        assert "not a readable image" in sentence, (
            f"the unreadable attachment was re-blamed on the text, sending the "
            f"user off shortening a prompt that was never the problem: {sentence}"
        )
        assert "image 1" in sentence, f"the refusal does not name the chip: {sentence}"
        assert "text alone fills" not in sentence, f"the text rewrite replaced it: {sentence}"
        assert client.connected, "reporting the refusal killed the connection"
        assert handle.received == []

        # And the session still works afterwards.
        assert await client.prompt("a normal message") == "prompt ok"
    finally:
        client.close()
        registrant.close()


def test_a_refused_request_leaves_nothing_pending() -> None:
    """A refusal must not park a future nobody will ever resolve.

    Found while testing the refusal path: the request id was registered in
    ``_pending`` BEFORE the fit could raise, so a refused send left a future
    that nothing completes. It sat until teardown, took the disconnect's
    ``ConnectionError``, and logged "exception was never retrieved" for a
    refusal the caller had already handled cleanly.
    """

    async def scenario() -> int:
        client = AttachClient(lambda _projection: None, lambda _reason: None)
        client._connected = True
        # A writer that would FAIL the test by being used: a refused request
        # must never reach the socket at all.
        client._writer = cast(Any, SimpleNamespace(write=_forbidden_write, drain=None))
        with pytest.raises(OversizedRequest):
            await client.prompt("x" * (_MAX_LINE_BYTES + 200_000))
        return len(client._pending)

    assert asyncio.run(scenario()) == 0


def _forbidden_write(_payload: bytes) -> None:
    raise AssertionError("a refused request must not be written to the socket")


def test_the_refit_prefers_the_codec_over_the_users_pixels() -> None:
    """Fidelity means legible text, and pixels carry that while the codec does not.

    The ladder's first rung re-encodes at UNCHANGED dimensions, so an ordinary
    screenshot clears the budget with every pixel intact. Asserted as a
    property rather than against a byte count: the claim is "it did not have to
    downscale", which is what the user would notice.
    """
    from local_operator.imaging import refit_image_to_budget

    source = _png_bytes(1200, 800)
    data_b64 = base64.b64encode(source).decode("ascii")
    # A budget the PNG cannot meet, so the refit genuinely has to do something.
    budget = len(data_b64) // 2
    result = refit_image_to_budget(data_b64, "image/png", budget)
    assert result is not None, "an ordinary screenshot must not be refused"
    refitted_b64, _mime = result
    assert len(refitted_b64) <= budget
    info = sniff_image(base64.b64decode(refitted_b64))
    assert info is not None
    assert (info.width, info.height) == (1200, 800), (
        "the refit gave up pixels when a re-encode would have been enough; "
        f"it delivered {info.width}x{info.height}"
    )


def test_the_every_rung_jpeg_rule_has_its_own_test() -> None:
    """A 1400x1400 continuous-tone frame against 240 KB must FIT, not be refused.

    The self-reported defect this pins: the JPEG re-encode was applied only to
    the no-resize rung, so every descending rung handed back a PNG of content
    PNG cannot compress, the ladder ran out of rungs, and the image was refused
    while the real remedy had never been tried below full size.

    Its own test, named for the claim. The regression was previously caught only
    as a side effect of ``test_several_images_share_one_frame_budget``, whose
    stated subject is the shared budget — so a legitimate refactor of the budget
    split could rewrite that test and silently drop coverage of this rule
    (review round 1, NIT-1). Asserted as a PROPERTY (it fits at all) rather than
    against a byte count or a specific rung, so the ladder stays free to change.
    """
    from local_operator.imaging import refit_image_to_budget

    data_b64 = base64.b64encode(_png_bytes(1400, 1400)).decode("ascii")
    result = refit_image_to_budget(data_b64, "image/png", 240 * 1024)

    assert result is not None, (
        "a 1400x1400 frame against a 240 KB budget was refused; the JPEG "
        "re-encode is not being applied at every rung"
    )
    refitted_b64, mime = result
    assert len(refitted_b64) <= 240 * 1024
    assert mime == "image/jpeg", f"the descending rung returned {mime}, not a re-encode"


@pytest.mark.asyncio
async def test_a_long_prompt_beside_a_screenshot_still_sends(tmp_path: Path, monkeypatch) -> None:
    """The PR's OWN headline repro: a big screenshot over ~780 KB of source.

    The image budget used to be ``limit - 64 KiB``, a constant, while the text
    it had to cover is bounded only by ``MAX_CLIPBOARD_TEXT_BYTES`` (1 MiB). Any
    prompt past ~64 KiB therefore had its images fitted against room that was
    never available, the post-refit re-measure caught the overflow, and the
    whole message was refused — including the exact "one pasted screenshot over
    ~780 KB of source" this module's docstring names as the bug being fixed
    (review round 1, MAJOR-1).

    Parametrized over the text sizes that used to fail, because the threshold is
    what regressed: 32 KiB passed before this fix and everything above it did
    not.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = _ImageRecordingHandle()
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    client = AttachClient(lambda _projection: None, lambda _reason: None)
    try:
        record = await _record(tmp_path)
        await client.connect(record, "s1")
        image = _wire_image(1672, 941)

        for text_bytes in (100 * 1024, 300 * 1024, 780 * 1024):
            prompt = "x" * text_bytes
            assert await client.prompt(prompt, images=[image]) == "prompt ok", (
                f"a {text_bytes // 1024} KiB prompt beside a screenshot was refused; "
                "the image budget is not being measured against the real text"
            )
            delivered_text, delivered = handle.received[-1]
            assert delivered_text == prompt, "the text was altered to make it fit"
            assert len(delivered) == 1, "the attachment was dropped rather than resized"
        assert client.connected
    finally:
        client.close()
        registrant.close()


@pytest.mark.asyncio
async def test_a_small_image_hands_its_unused_budget_to_a_large_one(
    tmp_path: Path, monkeypatch
) -> None:
    """An icon must not reserve the same share as a screenshot and waste it.

    A flat ``budget // len(images)`` split gave a 32x32 icon the same share as a
    1600x1000 screenshot, and the icon handed nothing back: the screenshot lost
    half its pixels while most of the frame went unspent (review round 1,
    MINOR-2). Asserted against the SHARE the flat split would have imposed
    rather than a fixed size, so the test states the property — the big image
    got more than an equal share — instead of pinning today's ladder rung.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = _ImageRecordingHandle()
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    client = AttachClient(lambda _projection: None, lambda _reason: None)
    try:
        record = await _record(tmp_path)
        await client.connect(record, "s1")

        assert (
            await client.prompt(
                "what is this", images=[_wire_image(32, 32), _wire_image(1600, 1000)]
            )
            == "prompt ok"
        )
        _text, delivered = handle.received[-1]
        assert len(delivered) == 2

        payloads = [getattr(image, "data", None) or image.get("data_b64") for image in delivered]
        flat_share = (_MAX_LINE_BYTES - len("what is this")) // 2
        assert len(payloads[0]) < flat_share // 4, "the icon grew to fill its share"
        assert len(payloads[1]) > flat_share, (
            "the screenshot was held to an equal share while the icon's went "
            f"unspent: it got {len(payloads[1])} of a {flat_share} flat share"
        )
    finally:
        client.close()
        registrant.close()


@pytest.mark.asyncio
async def test_a_refusal_quotes_the_marker_the_user_can_see(tmp_path: Path, monkeypatch) -> None:
    """ "image 3" must name the chip on screen, not the wire position.

    Marker numbers do not renumber when an attachment is deleted, so after three
    pastes and two backspaces the survivor's chip reads ``[Image #3]`` while its
    wire position is 1 — and the refusal said "image 1", pointing at a chip that
    is not on the user's screen (design round 1, D4).

    Also pins the two numbers the sentence carries (design round 1, D1): the
    IMAGE's size rather than its base64 (which inflates by 4/3 and overstated a
    2.4 MB file as 3.2 MB), and the ceiling that actually applied, without which
    the user cannot tell whether cropping would help.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    registrant = RuntimeServer(_ImageRecordingHandle(), kind="tui")
    registrant.start()
    client = AttachClient(lambda _projection: None, lambda _reason: None)
    try:
        record = await _record(tmp_path)
        await client.connect(record, "s1")
        # THIRTY-TWO attachments, not the sixteen this test was written with.
        # The smallest-first reclaim (review round 1, MINOR-2) raised capacity,
        # so the old fixture REFITS successfully at this head and a test built
        # on it asserts nothing about a refusal at all (QA round 2). The
        # `pytest.raises` below is what keeps that honest.
        images = [{**_wire_image(1024, 1024), "marker": 20 + index} for index in range(32)]

        with pytest.raises(OversizedRequest) as refusal:
            await client.prompt("compare these", images=images)

        message = str(refusal.value)
        named = re.search(r"image (\d+)", message)
        assert named is not None, f"the refusal named no image at all: {message}"
        quoted = int(named.group(1))
        assert quoted >= 20, (
            "the refusal quoted a wire position rather than the block's marker: " f"{message}"
        )
        assert "per-image budget" in message, f"the refusal hides the ceiling: {message}"
        assert "32 attachments" in message, f"the refusal hides the share's cause: {message}"
        assert client.connected
    finally:
        client.close()
        registrant.close()


def test_the_composer_stamps_the_chip_number_onto_every_image_it_sends() -> None:
    """The PRODUCER half of the refusal's marker, pinned from a real draft.

    ``_refit_images`` prefers ``image["marker"]`` and falls back to the wire
    position. That lookup shipped in round 1 with NOTHING populating it:
    ``ImageContent`` had no marker field and ``_image_to_wire`` emitted only
    ``data_b64``/``mime_type``, so every refusal still quoted the position and
    the fix was the old behaviour under a new name (design round 2, D8).

    Starting from a DRAFT rather than a wire dict is the whole point. The
    round-1 test hand-injected ``"marker"`` into its blocks, which pins the
    lookup and can never see the producer go missing; this walks
    ``resolve_markers`` -> ``_image_to_wire``, so deleting either end fails it.

    The gap is what makes it a real test: marker numbers do not renumber on
    delete, so a draft that lost ``#2`` sends chips 1 and 3 from wire positions
    0 and 1.
    """
    from local_operator.session.attached import _image_to_wire
    from local_operator.tui.widgets.editor import Attachment, resolve_markers

    def _attachment(index: int) -> Attachment:
        payload = base64.b64encode(f"png{index}".encode()).decode()
        return Attachment(
            ImageContent(data=payload, mime_type="image/png"),
            f"[Image #{index}]",
        )

    # Three pastes, then the middle chip deleted: the draft cites #1 and #3.
    attachments = {1: _attachment(1), 2: _attachment(2), 3: _attachment(3)}
    text = "compare [Image #1] and [Image #3]"

    images = resolve_markers(text, attachments)
    assert [image.marker for image in images] == [1, 3], (
        "resolve_markers did not carry the chip number onto the images it "
        f"resolved: {[image.marker for image in images]}"
    )

    blocks = [_image_to_wire(image) for image in images]
    assert [block.get("marker") for block in blocks] == [
        1,
        3,
    ], f"_image_to_wire dropped the marker on the way to the socket: {blocks}"
    # The gap is real: wire position 1 is the chip labelled #3.
    assert blocks[1]["marker"] == 3

    # A producer with no chips to name leaves the key OFF rather than sending
    # null, so the position fallback stays in charge for the phone relay.
    bare = _image_to_wire(ImageContent(data="AAAA", mime_type="image/png"))
    assert "marker" not in bare, f"a marker-less image put a key on the wire: {bare}"


def test_the_marker_never_reaches_a_provider_or_a_transcript() -> None:
    """``marker`` is presentation state, and must not become conversation content.

    It rides ``ImageContent`` so the transport can name a chip, which puts it
    one field away from every provider payload, transcript row and context
    hash. ``exclude=True`` is what keeps it out; this pins that, because a
    later change dropping the flag would silently start writing composer state
    into persisted history and into the bytes sent to a model.
    """
    image = ImageContent(data="AAAA", mime_type="image/png", marker=7)

    assert image.marker == 7, "the field must be readable in-process"
    assert "marker" not in image.model_dump()
    assert "marker" not in image.model_dump(exclude_defaults=True)
    assert "marker" not in image.model_dump(mode="json")
    assert "marker" not in image.model_dump_json()


@pytest.mark.asyncio
async def test_a_refit_that_could_fit_is_never_refused_for_being_predicted_to_fail(
    tmp_path: Path, monkeypatch
) -> None:
    """The small-budget branch picks a SENTENCE; it must not veto the send.

    An earlier version short-circuited to a refusal whenever the text left less
    than ``_MIN_VIABLE_IMAGE_BUDGET_BYTES`` for the images, justified as a
    guarantee that the refit would fail anyway. That premise holds for
    continuous-tone photographs and is false for flat screenshots and line art,
    which compress to a fraction of it — so messages the refit would have sent
    were refused unsent (review round 2, MAJOR-4), the same defect MAJOR-1
    filed against the old fixed reserve, one layer up.

    A flat image is the fixture precisely because it is the shape the constant
    mispredicts.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    registrant = RuntimeServer(_ImageRecordingHandle(), kind="tui")
    registrant.start()
    client = AttachClient(lambda _projection: None, lambda _reason: None)
    try:
        record = await _record(tmp_path)
        await client.connect(record, "s1")

        # A SMOOTH GRADIENT: heavy as PNG on the wire, so the frame really
        # crosses the limit, but it re-encodes to a fraction of the budget the
        # gate predicted it could not meet. That combination is the whole
        # finding — a flat screenshot is small enough that the frame never
        # crosses at all and the early return, not the gate, decides.
        Image = pytest.importorskip("PIL.Image")
        canvas = Image.new("RGB", (3000, 2000))
        pixels = canvas.load()
        for y in range(canvas.height):
            for x in range(canvas.width):
                pixels[x, y] = (
                    (x * 255) // canvas.width,
                    (y * 255) // canvas.height,
                    ((x + y) * 255) // (canvas.width + canvas.height),
                )
        buffer = io.BytesIO()
        canvas.save(buffer, format="PNG")
        gradient = {
            "mime_type": "image/png",
            "data_b64": base64.b64encode(buffer.getvalue()).decode("ascii"),
        }

        # THE FIXTURE MUST REACH THE BRANCH, or this asserts nothing. A mutation
        # run caught exactly that: an earlier fixture never crossed the limit,
        # so `fit_request_frame` returned at its first length check and the test
        # passed with the defect restored.
        text = "x" * 1_015_000
        frame = {
            "op": "prompt",
            "req": 1,
            "command_id": "00000000-0000-4000-8000-000000000000",
            "text": text,
            "images": [gradient],
        }
        assert (
            len(json.dumps(frame).encode()) + 1 > _READ_LIMIT_BYTES
        ), "the fixture no longer exceeds the line limit, so the refit never runs"
        overhead = _frame_overhead_bytes(frame)
        budget = _READ_LIMIT_BYTES - overhead - _FRAME_ENCODING_SLACK_BYTES
        assert 0 < budget < 32 * 1024, (
            f"the fixture leaves {budget} bytes for its images; the branch under "
            "test only runs for a positive budget under the gate"
        )

        assert await client.prompt(text, images=[gradient]) == "prompt ok"
        assert client.connected

        # THE OTHER DIRECTION: when the text genuinely leaves no room and the
        # refit really cannot fit the image, the refusal still fires and still
        # blames the text rather than the attachment.
        heavy = _wire_image(1400, 1400)
        with pytest.raises(OversizedRequest) as refusal:
            await client.prompt("x" * 1_045_000, images=[heavy])
        assert "text alone fills" in str(
            refusal.value
        ), f"a text-dominated refusal blamed the attachment: {refusal.value}"
        assert client.connected
    finally:
        client.close()
        registrant.close()


@contextlib.contextmanager
def _refit_report(entries: tuple[_RefitReport, ...]):
    """Publish ``entries`` as the current task's refit report, then clear it.

    ``_report_wire_refit_for`` CONSUMES the report, so a test that set the
    ContextVar and left it would leak into the next one; the reset token is
    what keeps these independent of ordering.
    """
    from local_operator.mobile.attach_client import _REFIT_REPORT

    token = _REFIT_REPORT.set(entries)
    try:
        yield
    finally:
        _REFIT_REPORT.reset(token)


def test_the_refit_caption_saturates_on_a_mixed_aspect_paste() -> None:
    """The caption's cost is bounded by SHAPES, not by the attachment count.

    ``_report_wire_refit_for`` used to join one ``#N WxH -> WxH`` clause per
    downscaled image, in ``_refit_images``' internal smallest-first walk. The
    rung that earns a caption is by construction the many-attachment case, so
    the row a user actually got was three lines of 28 at 100x30 and **five of
    20 at 60x22** — a quarter of a narrow viewport spent on a ``note`` about a
    message that was delivered fine — enumerated in an order the user cannot
    see, with six of eight clauses the identical string (design round 2, D9;
    QA round 2, Q5).

    The honest bound is RUNGS x ASPECT RATIOS, not rungs alone. A rung caps
    the LONG edge and the refit preserves aspect ratio, so grouping on the
    exact delivered ``WxH`` splits once per distinct shape in the paste — and
    this test's earlier version built every fixture as a SQUARE, which
    collapsed ``(w, h)`` onto the rung count by construction and passed
    vacuously against a docstring promising "one row at 100 cols for ANY
    number of attachments" (review round 3, MAJOR-5). Re-fixtured with the
    aspect mix an operator actually pastes, that claim failed at every count
    above two.

    What this asserts is the property that survives, and it is the one that
    distinguishes the count form from the per-image enumeration D9 killed:
    given a fixed set of delivered SHAPES, the clause count does not grow
    with the attachment count. The fixture cycles ten real delivered sizes,
    so at 300 attachments the row is the same length as at 10 — where the
    enumeration form would have 300 clauses. Through the real fitter the
    clause count moves within a measured envelope rather than holding exactly
    (4-9 clauses over n=10..30 on a five-aspect paste, because which rung a
    shape lands on tracks the per-image budget); ``_report_wire_refit_for``'s
    docstring carries those figures and the row budget they imply.
    """
    from local_operator.tui.app import OperatorApp

    def caption(entries: list[Any]) -> str:
        captured: list[str] = []
        source = cast(Any, SimpleNamespace())
        app = cast(Any, OperatorApp.__new__(OperatorApp))
        app._notice_for = lambda _source, text, _kind: captured.append(text)
        with _refit_report(tuple(entries)):
            OperatorApp._report_wire_refit_for(app, source)
        return captured[0] if captured else ""

    # Delivered sizes the ladder really produces for composer-bounded source
    # shapes — 16:9 window captures, 9:19.5 phone shots, squares, 3:2 and 4:3
    # photos. NINE of them, because that is the most the real fitter produced
    # over a five-aspect paste swept from n=10 to 30 (measured: 4-9 clauses,
    # 97-168 characters). A fixture wider than reality would make the row
    # budget below a guess rather than a measurement.
    mixed_delivered = (
        (768, 432),
        (512, 288),
        (354, 768),
        (236, 512),
        (768, 768),
        (512, 512),
        (768, 512),
        (512, 342),
        (512, 384),
    )

    def entry(index: int, size: tuple[int, int]) -> _RefitReport:
        width, height = size
        # The composer-bounded source that produced this delivered size: the
        # same aspect at the 1024px ingest edge, so every entry really lost
        # pixels (a paste is bounded BEFORE the transport refit sees it).
        if width >= height:
            source_width, source_height = 1024, round(height * 1024 / width)
        else:
            source_width, source_height = round(width * 1024 / height), 1024
        return _RefitReport(
            marker=index + 1,
            width=width,
            height=height,
            source_width=source_width,
            source_height=source_height,
        )

    # SATURATION: past the point where every shape in the mix has appeared,
    # adding attachments — a hundred, three hundred — adds no clause and keeps
    # the row inside the measured budget.
    for count in (10, 24, 60, 300):
        entries = [entry(i, mixed_delivered[i % len(mixed_delivered)]) for i in range(count)]
        row = caption(entries)
        assert row.startswith(
            f"{count} image"
        ), f"the caption does not lead with the count it is claiming: {row!r}"
        clauses = row.split(": ", 1)[1].split(", ")
        assert len(clauses) == len(mixed_delivered), (
            f"{count} attachments produced {len(clauses)} clauses where the mix "
            f"has {len(mixed_delivered)} shapes — the caption is grouping by "
            f"something other than the delivered size, or growing again: {row!r}"
        )
        # THE CLAIM GUARD, in the idiom `test_ten_jobs_at_the_cap_overflow_the_
        # line_limit_without_the_fix` sets: assert the shape that DISPROVES the
        # old docstring, so "bounded by the ladder's rungs" can never silently
        # return. A composer-bounded paste reaches three rungs (768/512/384 —
        # never the 1024 one, because the ingest bound already applied), and
        # this paste produces nine clauses from them (review round 3, MAJOR-5).
        from local_operator.imaging import IMAGE_WIRE_REFIT_EDGES

        reachable_rungs = sum(
            1 for edge in IMAGE_WIRE_REFIT_EDGES if edge is not None and edge < 1024
        )
        assert len(clauses) > reachable_rungs, (
            f"{len(clauses)} clauses from {reachable_rungs} reachable rungs no "
            "longer exceeds the rung count, so this fixture has stopped being "
            "the mixed-aspect paste it exists to be"
        )
        # A CHARACTER-COUNT PROXY for the rendered row count, not the row count
        # itself: the notice's own glyph and spine indent cost a couple of
        # columns this does not model, and the authority on real geometry is
        # the rendered frames in the design and QA rounds. The budget is the
        # measured envelope — the real fitter over a five-aspect paste swept
        # n=10..30 topped out at 9 clauses and 168 characters, 2 rows at 100
        # cols and 3 at 60, and this fixture reproduces that shape at 167-178
        # characters — so the headroom is measurement, not luck.
        assert len(row) <= 2 * 98, (
            f"the caption is {len(row)} characters at {count} attachments, past "
            f"the measured 2-row budget at 100 columns: {row!r}"
        )
        assert len(row) <= 4 * 58, (
            f"the caption is {len(row)} characters at {count} attachments, past "
            f"the measured 4-row budget at 60 columns: {row!r}"
        )

    # THE COMMON PASTE is a run of same-shape screenshots, and it stays ONE
    # row at 100 cols at any count — the single-shape collapse QA measured to
    # 300 attachments, which the mixed fixtures above must not be read as
    # replacing.
    for count in (2, 8, 300):
        entries = [
            entry(i, (512, 288) if i % 2 else (768, 432))  # one shape, two rungs
            for i in range(count)
        ]
        row = caption(entries)
        clauses = row.split(": ", 1)[1].split(", ")
        assert len(clauses) == 2, f"one shape reached {len(clauses)} rungs: {row!r}"
        assert len(row) < 98, f"a single-shape paste wraps at 100 columns: {row!r}"

    # NO GLYPH ON THIS ROW AT ALL (design round 3, D14 — round 2's D10 had it
    # bound to the count). The chips carry their own ``↓`` for the INGEST
    # bound, and a caption ``↓`` for the TRANSPORT refit put two shrink counts
    # within one glyph of each other on a partial refit.
    #
    # Asserted on the BARE arrow, not on ``RESIZED_MARK`` (which is ``" ↓"``,
    # space included): the finding is that this row shares no glyph with the
    # chips, so any spelling of the arrow is a regression. Pinning the exact
    # constant would let a space-less one back in — a canary caught precisely
    # that, a mutation restoring ``\u2193`` without the leading space sailing
    # through an assertion written against ``RESIZED_MARK``.
    from local_operator.tui.widgets.editor import RESIZED_MARK

    row = caption(
        [
            entry(0, (512, 512)),
            entry(1, (384, 384)),
        ]
    )
    assert RESIZED_MARK.strip() not in row, f"the resize glyph is back on the caption: {row!r}"

    # IN THE USER'S ORDER: groups appear by their lowest chip number, not in
    # the refit's internal smallest-first walk.
    row = caption(
        [
            entry(8, (384, 384)),
            entry(1, (512, 512)),
        ]
    )
    assert row.index("512x512") < row.index(
        "384x384"
    ), f"the caption enumerates in the refit's order rather than the user's: {row!r}"


def test_the_size_scale_never_prints_a_smaller_number_in_a_bigger_unit() -> None:
    """``_megabytes`` must not move DOWN as the byte count goes up.

    The switch used to be keyed on the rounded MB figure, which put the
    boundary mid-KB: ``104,857`` printed ``102 KB`` and ``104,858`` printed
    ``0.1 MB``, so a one-byte step showed a smaller number in a larger unit and
    a user comparing two refusals a minute apart read them backwards (review
    round 2, NIT-2). Round 3 added the same guard one scale DOWN: below a full
    KB the raw byte count prints, because ``1023 B`` reading ``0 KB`` repeats
    the "did not fit in nothing" defect on the per-image share path the split
    can genuinely reach (review round 3, NIT-2).
    """

    def as_bytes(rendered: str) -> float:
        figure, unit = rendered.split()
        return float(figure) * 1024 ** {"B": 0, "KB": 1, "MB": 2}[unit]

    previous = -1.0
    for size in range(0, 3 * 1024 * 1024, 311):
        current = as_bytes(_megabytes(size))
        assert current >= previous, (
            f"{size} bytes rendered as {_megabytes(size)}, which is smaller than "
            "the figure printed for fewer bytes"
        )
        previous = current

    # The boundaries are whole units, so both sides of each read as the same
    # quantity.
    assert _megabytes(1023) == "1023 B"
    assert _megabytes(1024) == "1 KB"
    assert _megabytes(1024 * 1024 - 1) == "1024 KB"
    assert _megabytes(1024 * 1024) == "1.0 MB"


def test_the_text_bulk_refusal_compares_like_with_like() -> None:
    """Design round 3, D17: the two figures the sentence compares share a unit.

    "fills 1000 KB of the 1.0 MB limit" asked the user to convert units
    mid-sentence between exactly the two figures the sentence exists to
    compare. The text figure now renders in the limit's scale — MB — which is
    safe ONLY because of where this sentence fires: the budget precondition
    (under `_MIN_VIABLE_IMAGE_BUDGET_BYTES`, asserted below rather than
    assumed) puts the overhead within a few KB of the whole limit, so its MB
    figure can never round below 0.9 and the ``0.0 MB`` class `_megabytes`
    exists to avoid is unreachable here. The ROOM figure keeps `_megabytes`'
    own scale because it is genuinely small — KB is the honest unit for a few
    KB, and "no room" already covers a sub-KB remainder.
    """

    def figures(overhead: int, budget: int) -> tuple[str, str]:
        sentence = str(_text_is_the_bulk_refusal(overhead, budget))
        text_figure = sentence.split(" fills ", 1)[1].split(" of the", 1)[0]
        limit_figure = sentence.split("the ", 1)[1].split(" limit", 1)[0]
        return text_figure, limit_figure

    # The reachable band for this sentence, both edges: a budget just under
    # the gate with the text a hair under the limit, and one past it.
    for overhead, budget in ((1_000_000, 30_000), (1_011_713, 1_023), (1_100_000, 0)):
        assert budget < _MIN_VIABLE_IMAGE_BUDGET_BYTES, (
            f"the fixture ({overhead:,} overhead, {budget:,} budget) is not in "
            "the band this sentence fires in, so the 0.9-MB-floor argument "
            "does not hold for it"
        )
        text_figure, limit_figure = figures(overhead, budget)
        both_mb = text_figure.endswith("MB") and limit_figure.endswith("MB")
        assert both_mb, f"the compared figures mix units: {text_figure!r} vs {limit_figure!r}"


@pytest.mark.asyncio
async def test_only_a_downscale_is_reported_to_the_user(tmp_path: Path, monkeypatch) -> None:
    """A codec swap keeps every pixel and must stay silent; a downscale must not.

    The product call design round 1 (D2) argued rather than deferred: because the
    composer bounds every paste to 1024px, the common rung is a re-encode at
    unchanged dimensions, and a notice on that would be pure noise on a routine
    gesture. Losing pixels is different in kind — measured at ~40% edge energy —
    so that rung, and only that rung, is surfaced.

    Asserted on ``downscaled``, which is the predicate the transcript row is
    gated on, and measured from the DELIVERED bytes on both sides so a rung
    change cannot make the two cases agree by accident.
    """
    from local_operator.mobile.attach_client import taken_refit_report

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    registrant = RuntimeServer(_ImageRecordingHandle(), kind="tui")
    registrant.start()
    client = AttachClient(lambda _projection: None, lambda _reason: None)
    try:
        record = await _record(tmp_path)
        await client.connect(record, "s1")

        # Two composer-bounded screenshots: over the limit together, but the
        # codec alone closes the gap, so every pixel survives.
        await client.prompt("look", images=[_wire_image(1024, 576) for _ in range(2)])
        codec_only = taken_refit_report()
        assert not [entry for entry in codec_only if entry.downscaled], (
            "a codec-only refit was reported as a downscale; the transcript "
            f"would put a notice on a routine paste: {codec_only}"
        )

        # Far past what the codec can absorb, so pixels genuinely go.
        await client.prompt("look", images=[_wire_image(1400, 1400) for _ in range(8)])
        downscaled = [entry for entry in taken_refit_report() if entry.downscaled]
        assert downscaled, "pixels were lost and nothing was reported"
        for entry in downscaled:
            assert entry.width * entry.height < entry.source_width * entry.source_height
            assert entry.marker >= 1

        # CONSUMED, not merely read: a stale report would caption the next,
        # untouched message with this one's resize.
        assert taken_refit_report() == ()
    finally:
        client.close()
        registrant.close()


@pytest.mark.asyncio
async def test_a_junk_scalar_frame_does_not_kill_the_connection(
    tmp_path: Path, monkeypatch
) -> None:
    """A frame that parses as a bare JSON scalar must be dropped, not fatal.

    ``json.loads`` succeeds on any scalar, so a discarded oversized line whose
    surviving tail happens to read ``12345``/``null``/``true``/``"s"``/``[1,2]``
    reached ``_on_request`` and hit ``.get`` on an int/None/bool/str/list. The
    resulting ``AttributeError`` escaped the reader loop's
    ``ConnectionResetError``/``BrokenPipeError`` handler and the ``finally``
    dropped the client — the exact session death this module exists to prevent,
    made reachable by the new discard path (review round 1, MAJOR-2).

    Driven over a REAL socket, and the assertion is not merely "still
    connected": the NEXT message must be DELIVERED, which is what the operator
    actually lost.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    (tmp_path / "sessions" / "s1").mkdir(parents=True)
    handle = _ImageRecordingHandle()
    registrant = RuntimeServer(handle, kind="tui")
    registrant.start()
    client = AttachClient(lambda _projection: None, lambda _reason: None)
    try:
        record = await _record(tmp_path)
        await client.connect(record, "s1")
        assert client._writer is not None

        for raw in ("12345", "null", "true", '"str"', "[1,2]"):
            # The fixture only tests what it claims if it really is a non-dict.
            assert not isinstance(json.loads(raw), dict), f"{raw} is not a scalar frame"
            client._writer.write(raw.encode() + b"\n")
            await client._writer.drain()

            assert (
                await client.prompt(f"after {raw}") == "prompt ok"
            ), f"a {raw} frame killed the connection; the next message was lost"
            assert handle.received[-1][0] == f"after {raw}"
            assert client.connected
    finally:
        client.close()
        registrant.close()


# ---------------------------------------------------------------------------
# The live wire's fit pass: oversized frames are REFIT, and the guard becomes
# the last resort rather than the normal path.
#
# The durable transcript solved this shape long ago — a block over
# ``_ATTACHMENT_FLOOR_BYTES`` moves into the content-addressed store and the row
# carries ``{"attachment": <digest>, "mime_type": ...}``, which every frontend
# already resolves. The live event stream was the one route still shipping the
# base64, and the guard answered it by shedding the WHOLE frame, event included.
# ---------------------------------------------------------------------------


def _wire_image_b64(size: int = 400_000) -> str:
    """A deterministic inline payload shaped like a page render's base64."""
    return base64.b64encode(bytes(range(256)) * (size // 256)).decode("ascii")


def _wire_image_row(*, images: int, role: str = "tool") -> dict[str, Any]:
    """One message row carrying ``images`` inline image blocks."""
    content: list[dict[str, Any]] = [{"type": "text", "text": "PAGE"}]
    content += [
        {"type": "image", "data": _wire_image_b64(), "mime_type": "image/png"}
        for _ in range(images)
    ]
    message = {"id": "m1", "role": role, "content": content}
    if role == "tool":
        message["tool_call_id"] = "call_image"
    return message


def _wire_image_frame(*, images: int, rows: int = 1, role: str = "tool") -> dict[str, Any]:
    messages = [_wire_image_row(images=images, role=role) for _ in range(rows)]
    data: dict[str, Any] = {"type": "history_delta", "messages": messages}
    if rows == 1:
        data = {"type": "message_start", "message": messages[0]}
    return {"op": "event", "data": data}


def test_a_user_message_with_three_images_is_referenced_too() -> None:
    """The pass is generic over content blocks, not a tool-result special case.

    A user row's images ride the same event grade — mobile's multi-attachment
    prompt path depends on it — so a pass that only knew about
    ``result.content`` would leave the operator's own pasted pages oversized.
    """
    from local_operator.session.runtime.server import (
        _MAX_LINE_BYTES,
        fit_frame_for_wire,
    )

    frame = _wire_image_frame(images=3, role="user")
    assert _line_bytes(frame) > _MAX_LINE_BYTES

    fitted = fit_frame_for_wire(frame, _MAX_LINE_BYTES)

    assert _line_bytes(fitted) <= _MAX_LINE_BYTES
    assert fitted["data"]["type"] == "message_start"
    images = [block for block in fitted["data"]["message"]["content"] if block["type"] == "image"]
    assert len(images) == 3
    assert all("data" not in block and block["attachment"] for block in images)


def test_the_notice_is_no_longer_emitted_for_an_image_oversize(caplog: Any) -> None:
    """The operator-visible banner is what the guard says; it must not be said.

    This is the assertion the operator's screenshot turns into: no ``notice``
    event, and no ERROR naming the socket limit — because an image oversize is
    now a payload the wire can carry rather than an alarm.
    """
    from local_operator.session.runtime.server import (
        _MAX_LINE_BYTES,
        fit_frame_for_wire,
    )

    frame = _wire_image_frame(images=3, rows=2)
    assert _line_bytes(frame) > _MAX_LINE_BYTES

    with caplog.at_level(logging.INFO):
        sendable = fit_frame_for_wire(frame, _MAX_LINE_BYTES)

    assert sendable["data"]["type"] != "notice"
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]
    # And the fit is announced at INFO with its size and image count, because a
    # silent rewrite of what the wire carries is exactly what nobody can debug.
    infos = [record.getMessage() for record in caplog.records if record.levelno == logging.INFO]
    assert any("attachment store" in line and "image payload(s)" in line for line in infos), infos


def test_the_guard_still_degrades_a_genuinely_unfittable_frame() -> None:
    """The guard keeps its authority: only unfittable frames reach it.

    Two shapes that no refit can help — a pure-text oversize with no payload to
    move, and a canonical delta whose body is one enormous string. Both must
    still come back as the honest stand-in, with the sequencing fields the
    client's gap check depends on.
    """
    from local_operator.session.runtime.server import (
        _MAX_LINE_BYTES,
        fit_frame_for_wire,
    )

    text_frame = _oversized_event_frame()
    assert _line_bytes(text_frame) > _MAX_LINE_BYTES
    sendable = fit_frame_for_wire(text_frame, _MAX_LINE_BYTES)
    assert sendable["op"] == "event"
    assert sendable["data"]["type"] == "notice"
    assert _line_bytes(sendable) <= _MAX_LINE_BYTES

    update = {
        "op": "frontend_update",
        "data": {
            "epoch": "e1",
            "sequence": 7,
            "changes": {"cwd": "y" * (_MAX_LINE_BYTES + 10)},
        },
    }
    assert _line_bytes(update) > _MAX_LINE_BYTES
    sendable_update = fit_frame_for_wire(update, _MAX_LINE_BYTES)
    assert sendable_update["data"]["degraded"] is True
    assert sendable_update["data"]["epoch"] == "e1"
    assert sendable_update["data"]["sequence"] == 7
    FrontendUpdate.model_validate(sendable_update["data"])


def test_a_fitting_frame_is_returned_unchanged() -> None:
    """The common path stays one measure and NO allocation.

    ``is`` rather than equality: a refit that copied every ordinary frame would
    put an allocation on the hot path for nothing, and the identity is also what
    tells the caller the frame it handed in is what the wire will carry.
    """
    from local_operator.session.runtime.server import (
        _MAX_LINE_BYTES,
        fit_frame_for_wire,
    )

    frame = {"op": "event", "data": {"type": "notice", "text": "hello", "kind": "info"}}
    assert fit_frame_for_wire(frame, _MAX_LINE_BYTES) is frame


def test_a_fitting_frame_keeps_its_encoded_payload_for_the_send(
    monkeypatch: Any,
) -> None:
    """The fit pass encodes the frame; ``_send_to`` must not encode it again."""
    import local_operator.session.runtime.server as server_module

    server_module._WIRE_PAYLOAD_CACHE.clear()
    frame = {"op": "event", "data": {"type": "notice", "text": "x" * 4096}}
    real_dumps = server_module.json.dumps
    calls: list[Any] = []

    def counting_dumps(value: Any, *args: Any, **kwargs: Any) -> Any:
        if value is frame:
            calls.append(value)
        return real_dumps(value, *args, **kwargs)

    monkeypatch.setattr(server_module.json, "dumps", counting_dumps)
    try:
        assert server_module.fit_frame_for_wire(frame, server_module._MAX_LINE_BYTES) is frame
        assert len(calls) == 1
        assert server_module._cached_wire_payload(frame) == real_dumps(frame).encode()
        assert len(calls) == 1, "_cached_wire_payload re-encoded the fitted frame"
        assert server_module._cached_wire_payload({"op": "event", "data": {}}) is None
    finally:
        server_module._WIRE_PAYLOAD_CACHE.clear()


def test_the_fitted_payload_cache_is_bounded() -> None:
    import local_operator.session.runtime.server as server_module

    server_module._WIRE_PAYLOAD_CACHE.clear()
    try:
        for index in range(server_module._WIRE_PAYLOAD_CACHE_MAX + 4):
            frame = {"op": "event", "data": {"index": index}}
            server_module.fit_frame_for_wire(frame, server_module._MAX_LINE_BYTES)
        assert len(server_module._WIRE_PAYLOAD_CACHE) == server_module._WIRE_PAYLOAD_CACHE_MAX
    finally:
        server_module._WIRE_PAYLOAD_CACHE.clear()


def test_a_store_write_failure_falls_back_to_the_notice(monkeypatch: Any) -> None:
    """A store that cannot be written must never produce a PARTIAL reference.

    ``AttachmentStore.put`` returns ``None`` for a read-only home, a full disk
    or undecodable input. The frame then keeps its inline payloads and the guard
    degrades it honestly; the one outcome that must never happen is a reference
    whose digest resolves to nothing, which renders as an unavailable image on
    every client at once.
    """
    from local_operator.session.attachments import AttachmentStore
    from local_operator.session.runtime.server import (
        _MAX_LINE_BYTES,
        fit_frame_for_wire,
    )
    from local_operator.session.transcript import ATTACHMENT_KEY

    monkeypatch.setattr(AttachmentStore, "put", lambda self, data, mime: None)
    frame = _wire_image_frame(images=3, rows=2)
    assert _line_bytes(frame) > _MAX_LINE_BYTES

    sendable = fit_frame_for_wire(frame, _MAX_LINE_BYTES)

    assert sendable["data"]["type"] == "notice"
    assert ATTACHMENT_KEY not in json.dumps(sendable)


def test_the_reference_key_is_the_durable_key() -> None:
    """One key, so a viewer and a resume cannot disagree about what it means.

    Restating the key in the transport would be the drift #694 was: the durable
    path and the live path resolving the same concept under two spellings, with
    one of them silently ignored by pydantic.
    """
    from local_operator.session.runtime.server import (
        _MAX_LINE_BYTES,
        fit_frame_for_wire,
    )
    from local_operator.session.transcript import ATTACHMENT_KEY

    frame = _wire_image_frame(images=3, role="user")
    fitted = fit_frame_for_wire(frame, _MAX_LINE_BYTES)

    images = [block for block in fitted["data"]["message"]["content"] if block["type"] == "image"]
    assert images
    for block in images:
        assert set(block) == {"type", ATTACHMENT_KEY, "mime_type"}


def test_referencing_keeps_the_frame_under_the_cap_for_the_worst_case() -> None:
    """Twelve images in one event: the reference pass scales, the guard does not.

    The residual shape the operator hit is a frame that grows with the payload
    it carries. References are constant-size, so the fitted frame is smaller by
    the payload's whole cost rather than by a fixed allowance.
    """
    from local_operator.session.runtime.server import (
        _MAX_LINE_BYTES,
        fit_frame_for_wire,
    )

    frame = _wire_image_frame(images=12)
    assert _line_bytes(frame) > 4 * _MAX_LINE_BYTES

    fitted = fit_frame_for_wire(frame, _MAX_LINE_BYTES)

    assert _line_bytes(fitted) < 64 * 1024, _line_bytes(fitted)
    assert fitted["data"]["type"] == "message_start"


def test_the_live_delta_bounds_a_job_rows_free_text() -> None:
    """A bound at the snapshot boundary alone leaks on every later delta.

    ``sync_wire_payload`` clipped a job row's ``result_text``/``prompt``/
    ``error_text``; ``FrontendStateStore.mutate``'s jobs path re-serializes the
    same rows by its own route and applied only the launch-prompt budgets. A
    child whose result was a whole transcript page therefore rode out unbounded
    on every live delta while its reconnecting snapshot was clipped — one row is
    enough to put a delta over the socket line on its own.
    """
    from local_operator.session.frontend_state import (
        JOB_PROMPT_WIRE_CHARS,
        JOB_RESULT_WIRE_CHARS,
        FrontendSessionState,
        FrontendStateStore,
    )

    store = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="e1"))
    update = store.mutate(
        jobs=[
            JobState(
                id="j1",
                type="task",
                status="running",
                label="child",
                result_text="R" * 500_000,
                prompt="P" * 300_000,
                error_text="E" * 100_000,
            )
        ]
    )

    assert update is not None
    row = update.job_deltas["upserted"][0]
    assert len(row["result_text"]) <= JOB_RESULT_WIRE_CHARS + 1
    assert len(row["prompt"]) <= JOB_PROMPT_WIRE_CHARS + 1
    assert row["result_text"].endswith("…"), "a clipped preview must read as clipped"


def _receipt_laden_jobs(count: int) -> list[JobState]:
    """The attach guard's worst-case row, rebuilt for the DELTA route.

    Mirrors the row surgery ``test_the_attach_frame_fits_for_a_session_that_ran_all_year``
    applies to ``_jobs(200, 500)`` -- 400 receipts, huge free text, a
    non-derivable launch id and twelve collapsed attempts -- with the
    trajectory left empty because the delta's trajectory half is
    ``job_trajectory_appends``, bounded on its own route by
    ``filter_update_trajectories``. Kept local rather than shared so each
    guard's fixture stays visible and independently tunable; the two must
    agree on the SHAPE they exercise, not on a mutable common object.
    """
    return [
        job.model_copy(
            update={
                "usage": Usage(
                    input_tokens=1_000,
                    cost_components=[_receipt(index) for index in range(400)],
                ),
                "result_text": "r" * 40_000,
                "prompt": "p" * 40_000,
                "error_text": "e" * 40_000,
                "launch_message_id": f"subagent-launch:resumed-{index:04d}",
                "launch_prompts": {
                    f"subagent-launch:attempt-{index:04d}-{attempt}": "L" * 4_000
                    for attempt in range(12)
                },
            }
        )
        for index, job in enumerate(_jobs(count, 0))
    ]


def test_the_live_delta_folds_a_job_rows_receipts() -> None:
    """A fold applied only at the snapshot boundary leaks on every later delta.

    ``sync_wire_payload`` folds each row's ``cost_components`` and
    ``descendant_usage``, and the durable checkpoint folds them too;
    ``FrontendStateStore.mutate``'s jobs path re-serializes the same rows by its
    own route and did not. Measured live (session d81d04d3, 2026-09-26): 98
    child sessions' ~18.5k provider calls rode the UNFOLDED delta, and with a
    224-row roster ``changes.jobs`` serialized at 4.3 MB -- every frame over
    the 1 MiB socket line, so the runtime degraded each one and the viewer
    re-synced from the snapshot in a loop, holding no live state at all.
    """
    receipts = [_receipt(index) for index in range(400)]
    descendants = [
        FrontendUsage.model_validate(_receipt(index).model_dump(mode="json")) for index in range(40)
    ]
    store = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="e1"))
    update = store.mutate(
        jobs=[
            JobState(
                id="j1",
                type="task",
                status="completed",
                label="child",
                usage=Usage(input_tokens=1_000, cost_components=receipts),
                descendant_usage=descendants,
            )
        ]
    )

    assert update is not None
    row = update.job_deltas["upserted"][0]
    components = row["usage"]["cost_components"]
    assert len(components) == 1, (
        "the delta must fold the row's receipts exactly as the snapshot does; "
        f"got {len(components)} components"
    )
    # Folding is lossless for tokens and money (``_folded_components``): the one
    # surviving receipt carries the summed counters.
    assert components[0]["input_tokens"] == sum(receipt.input_tokens for receipt in receipts)
    assert len(row["descendant_usage"]) == 1
    assert row["descendant_usage"][0]["input_tokens"] == sum(
        component.input_tokens for component in descendants
    )


def test_the_live_delta_fits_for_a_session_that_ran_all_year(monkeypatch: Any) -> None:
    """The DELTA twin of the attach class guard, over the production pipeline.

    The attach guard measures ``frontend_sync``; the live route re-serializes
    the same rows through ``mutate``, and that is the frame the operator's
    session actually degraded (4.3 MB of receipts per delta, one degradation
    per second at the peak). This walks the production order -- store update,
    the server's per-connection trajectory filter, the fit pass, then the
    guard -- and FALSIFIES itself in the same cell: with the receipts fold
    neutralized the same update must overflow the line, so the cell cannot
    pass for a state the fold never touched.
    """
    import local_operator.session.frontend_state as frontend_state_module

    store = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="e1"))
    update = store.mutate(jobs=_receipt_laden_jobs(200))
    assert update is not None
    data = filter_update_trajectories(
        update.model_dump(mode="json"),
        lambda _job_id: False,
        line_limit_bytes=_MAX_LINE_BYTES,
    )
    fitted = fit_frame_for_wire({"op": "frontend_update", "data": data}, _MAX_LINE_BYTES)
    size = _line_bytes(fitted)
    # ``FrontendUpdate`` always carries the ``degraded`` marker, so the honest
    # read is its VALUE: False (the frame fit) vs True (the stand-in the relay
    # substitutes).
    assert not fitted.get("data", {}).get("degraded"), (
        f"the live delta degraded at {size:,} bytes; "
        f"{oversized_frame_report(fitted, _MAX_LINE_BYTES)}"
    )
    assert size <= _MAX_LINE_BYTES

    # THE FALSIFIER: the same roster, the fold neutralized. The unfolded frame
    # overflowed the operator's line in production; if this stops overflowing,
    # the fixture no longer reproduces the condition and the cell above is
    # certifying nothing.
    monkeypatch.setattr(frontend_state_module, "_fold_job_usage_in_place", lambda _job: None)
    store2 = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="e1"))
    update2 = store2.mutate(jobs=_receipt_laden_jobs(200))
    assert update2 is not None
    raw = {"op": "frontend_update", "data": update2.model_dump(mode="json")}
    assert _line_bytes(raw) > _MAX_LINE_BYTES, (
        "the falsifier needs the unfolded frame to overflow; it no longer does, "
        "so the fixture stopped reproducing the operator's condition"
    )


def test_an_oversized_text_tool_end_is_bounded_without_losing_the_event(caplog: Any) -> None:
    """A payload no reference can carry: shed the payload, keep the EVENT.

    The operator's invisible failure was the card that never settled, and the
    event is what settles it — so a tool result larger than the whole line is
    bounded in place rather than degraded away. ``LIVE_EVENT_BLOCK_ELIDED_
    PLACEHOLDER`` is the marker the in-flight seed already uses for the same
    row, so a live card and a reconnected card elide identically.

    The INFO line is asserted too: the shed stage runs on frames carrying no
    image payload at all, and "0 image payload(s) moved" in the one log line an
    operator can find reads as a bug in the fit rather than as the stage that
    did the work.
    """
    from local_operator.session.runtime.server import (
        _MAX_LINE_BYTES,
        fit_frame_for_wire,
    )

    frame = {"op": "event", "data": _live_end("call_text", text="x" * (2 * _MAX_LINE_BYTES))}
    assert _line_bytes(frame) > _MAX_LINE_BYTES

    with caplog.at_level(logging.INFO):
        fitted = fit_frame_for_wire(frame, _MAX_LINE_BYTES)

    assert _line_bytes(fitted) <= _MAX_LINE_BYTES
    assert fitted["data"]["type"] == "tool_execution_end"
    assert fitted["data"]["tool_call_id"] == "call_text"
    bounded = fitted["data"]["result"]["content"][0]["text"]
    assert bounded != "x" * (2 * _MAX_LINE_BYTES)
    assert bounded.endswith("…"), "a clipped preview must read as clipped"
    fits = [record.getMessage() for record in caplog.records if record.levelno == logging.INFO]
    assert not [line for line in fits if "0 image payload(s)" in line], fits
    assert any("tool result payload(s) bounded" in line for line in fits), fits


def _payload_free_tool_end(target_bytes: int) -> dict[str, Any]:
    """A tool end whose PAYLOAD-FREE form measures ``target_bytes``.

    ``_shed_tool_result_payloads`` measures the frame with every result payload
    blanked, so the band this fixture needs is a band of EMPTIED sizes.
    """

    def build(filler: int) -> dict[str, Any]:
        return {
            "op": "event",
            "data": {
                "type": "tool_execution_end",
                "tool_call_id": "call_text",
                "tool_name": "read",
                "is_error": False,
                "note": "y" * filler,
                "result": {
                    "tool_call_id": "call_text",
                    "tool_name": "read",
                    "content": [],
                    "details": None,
                    "is_error": False,
                },
            },
        }

    filler = target_bytes
    for _ in range(80):
        size = _line_bytes(build(filler))
        if size == target_bytes:
            break
        filler += target_bytes - size
    return build(filler)


def test_the_emptied_card_is_preferred_over_degrading_the_delta() -> None:
    """A frame inside the reserve band must settle its card, not lose the event.

    The residual share is only affordable when the payload-free frame is more
    than ``_FIT_SHED_RESERVE_BYTES`` under the line. Below that the bounded form
    cannot be bought — but the EMPTIED form fits by construction, and returning
    the original instead degraded a delta that had a settled card available
    (`degraded: True` on a canonical delta costs the viewer a full re-sync).
    Reproduced before the fix: emptied forms at 1,045,314 / 1,046,314 /
    1,047,814 B all fitted, yet the fit returned a 178-byte ``notice``.
    """
    from local_operator.session.runtime.server import (
        _FIT_SHED_RESERVE_BYTES,
        _MAX_LINE_BYTES,
        fit_frame_for_wire,
    )

    target = _MAX_LINE_BYTES - _FIT_SHED_RESERVE_BYTES + 1_000
    frame = _payload_free_tool_end(target)
    assert _line_bytes(frame) == target, "the fixture is not in the band it claims"
    frame["data"]["result"]["content"] = [{"type": "text", "text": "x" * (2 * _MAX_LINE_BYTES)}]
    assert _line_bytes(frame) > _MAX_LINE_BYTES

    fitted = fit_frame_for_wire(frame, _MAX_LINE_BYTES)

    assert _line_bytes(fitted) <= _MAX_LINE_BYTES
    assert fitted["data"]["type"] == "tool_execution_end", fitted["data"]
    assert fitted["data"]["tool_call_id"] == "call_text"
    # The settled card the emptied form gives the viewer.
    assert fitted["data"]["result"]["content"] == []


def test_an_oversized_relay_frame_names_the_field_that_grew(caplog) -> None:
    """The warning must answer "which field", not only "how big".

    One machine accumulated 44,681 of these lines naming a cause zero times,
    because the per-frame relay warning printed the op and the byte count while
    the attribution helper — which existed all along for the connect-time
    ``frontend_sync`` report — was never called from it. A size that says
    "4,726,970 bytes" and nothing else cannot be acted on; the reduction it was
    supposed to aim could not start.

    Also pinned here: the ranking (biggest first) and the honest empty case. A
    frame whose payload this code does not understand must NOT claim an
    attribution it does not have, because a wrong field name is worse than none.
    """
    from local_operator.session.runtime.server import (
        _MAX_LINE_BYTES,
        relay_frame_or_degraded,
    )

    logger_name = "local_operator.session.runtime.server"
    filler = "x" * (_MAX_LINE_BYTES + 1)

    # A relayed update's payload is `changes`, not the sync's `snapshot`: reading
    # only `snapshot` is precisely why this warning named nothing.
    update = {
        "op": "frontend_update",
        "data": {
            "epoch": "e",
            "sequence": 1,
            "changes": {"cwd": filler, "attention": "small"},
        },
    }
    with caplog.at_level(logging.ERROR, logger=logger_name):
        replaced = relay_frame_or_degraded(update, _MAX_LINE_BYTES)
    assert replaced is not update
    # `%d`, not a thousands-separated figure: this message is grepped, and the
    # existing lines in the operator's log read «1048576-byte».
    assert "1048576-byte socket line limit" in caplog.text
    assert "largest fields:" in caplog.text, "the warning must name a field"
    assert "cwd=" in caplog.text
    # Ranked by size, so the culprit leads the list rather than the alphabet.
    assert caplog.text.index("cwd=") < caplog.text.index("attention=")

    # The sync shape still attributes through its own map.
    caplog.clear()
    sync = {
        "op": "frontend_sync",
        "data": {"epoch": "e", "snapshot": {"transcript": filler, "cwd": "/tmp"}},
    }
    with caplog.at_level(logging.ERROR, logger=logger_name):
        relay_frame_or_degraded(sync, _MAX_LINE_BYTES)
    assert "transcript=" in caplog.text

    # And an unrecognised payload still names its biggest key, rather than
    # falling silent: `data` is the map, so every key of it is a candidate.
    caplog.clear()
    unknown = {"op": "frontend_update", "data": {"epoch": "e", "sequence": 2, "blob": filler}}
    with caplog.at_level(logging.ERROR, logger=logger_name):
        relay_frame_or_degraded(unknown, _MAX_LINE_BYTES)
    assert "blob=" in caplog.text

    # The shape the log actually showed: the bulk is a SIBLING of `changes`, and
    # a helper that ranked only the wrapper's children named `jobs` — a 588 B
    # bystander — for a 2.9 MB frame. A wrong field name is worse than none, so
    # the sibling must outrank it here.
    caplog.clear()
    real = {
        "op": "frontend_update",
        "data": {
            "epoch": "e",
            "sequence": 3,
            "changes": {"jobs": {"n": 1}},
            "job_trajectory_appends": {"job-1": [{"text": filler}]},
        },
    }
    with caplog.at_level(logging.ERROR, logger=logger_name):
        relay_frame_or_degraded(real, _MAX_LINE_BYTES)
    assert "job_trajectory_appends=" in caplog.text
    assert caplog.text.index("job_trajectory_appends=") < caplog.text.index("jobs=")

    # Nothing to attribute: the warning says so by omission, not by inventing a
    # field name.
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger=logger_name):
        relay_frame_or_degraded({"op": "event", "data": None, "padding": filler}, _MAX_LINE_BYTES)
    assert "socket line limit" in caplog.text
    assert "largest fields:" not in caplog.text


def test_a_field_named_in_both_a_wrapper_and_a_sibling_keeps_the_larger(caplog) -> None:
    """A key collision must not silently drop the entry that made the frame big.

    ``largest_frame_fields`` unwraps ``changes``/``snapshot`` so their children are
    ranked as peers of every other field of ``data``. That trade is the whole
    point (the bulk of a real oversized frame sits in ``job_trajectory_appends``, a
    SIBLING of ``changes``), but it means a key can appear twice. First-writer-wins
    would then name the smaller of the two and point a fix at the wrong field,
    which is the failure this helper exists to prevent.
    """
    from local_operator.session.runtime.server import relay_frame_or_degraded

    filler = "x" * (1 << 20)
    frame = {
        "op": "frontend_update",
        "data": {
            "changes": {"blob": "small"},
            "blob": filler,
        },
    }
    with caplog.at_level(logging.ERROR, logger="local_operator.session.runtime.server"):
        relay_frame_or_degraded(frame, _MAX_LINE_BYTES)
    assert f"blob={len(json.dumps(filler).encode()):,}B" in caplog.text, caplog.text
    assert "blob=" + f"{len(json.dumps('small').encode()):,}B" not in caplog.text


def _payload_event(index: int, *, payload_chars: int) -> dict[str, Any]:
    return {
        "type": "tool_execution_end",
        "tool_call_id": f"call_{index:06d}",
        "tool_name": "read",
        "result": {"content": [{"type": "text", "text": "p" * payload_chars}]},
        "_traj_seq": index,
    }


def _payload_jobs(count: int, rows: int, *, payload_chars: int) -> list[JobState]:
    return [
        JobState(
            id=f"job{index}",
            type="task",
            label=f"child {index}",
            status="running",
            trajectory=[_payload_event(row, payload_chars=payload_chars) for row in range(rows)],
        )
        for index in range(count)
    ]


def _delta_payload(jobs: list[JobState]) -> dict[str, Any]:
    """Drive the real producer, so these tests measure what the runtime ships."""
    store = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="e1"))
    store.subscribe(lambda _update: None)
    store.mutate(jobs=[])
    update = store.mutate(jobs=jobs)
    assert update is not None
    return update.model_dump(mode="json")


def test_a_watched_jobs_burst_is_trimmed_to_the_budget_and_marked_for_reset() -> None:
    """A WATCHED job's own burst is what produced the 44,681 oversized frames.

    The scope filter is what the delta stream had, and it cannot bound this: the
    page the viewer is reading is exactly the page whose rows are allowed
    through. Bounding them is only half the fix — appends EXTEND the viewer's
    local list, so a short suffix would leave a hole in the middle of a
    transcript it believes is complete, which is why dropping any row must carry
    the replacement marker that resets the list to what actually rides.
    """
    from local_operator.session.frontend_state import (
        JOB_TRAJECTORY_FRAME_BUDGET_BYTES,
        _live_row_cost,
    )

    # Rows at the producer's 8 KiB tool-text cap: the shape that measured a
    # 4,390,839-byte frame for 500 of them on the operator's machine.
    payload = _delta_payload(_payload_jobs(1, 200, payload_chars=8_192))
    original = payload["job_trajectory_appends"]["job0"]
    assert len(original) == 200, "the fixture stopped producing a full burst"

    filtered = filter_update_trajectories(
        payload, {"job0"}.__contains__, line_limit_bytes=_MAX_LINE_BYTES
    )
    kept = filtered["job_trajectory_appends"]["job0"]

    assert _line_bytes({"op": "frontend_update", "data": filtered}) < _MAX_LINE_BYTES
    assert 0 < len(kept) < len(original), (len(kept), len(original))
    # Newest rows only, and whole rows: nothing is silently clipped.
    assert kept == original[len(original) - len(kept) :]
    assert all(row in original for row in kept)
    assert sum(_live_row_cost(row) for row in kept) <= JOB_TRAJECTORY_FRAME_BUDGET_BYTES
    # Without this marker the viewer would keep the rows it had and append a
    # suffix to them, i.e. show a transcript with its middle missing.
    assert "job0" in filtered["job_trajectory_replacements"]


def test_an_under_budget_watched_delta_is_returned_unchanged() -> None:
    """The bound must not cost a copy or a marker on the common delta."""
    payload = _delta_payload(_payload_jobs(1, 3, payload_chars=512))
    assert (
        filter_update_trajectories(payload, {"job0"}.__contains__, line_limit_bytes=_MAX_LINE_BYTES)
        is payload
    )


def test_one_oversize_row_rides_when_the_line_can_carry_it() -> None:
    """A single 342 KB tool result fits a 1 MiB line.

    The first cut of the budget measured only itself, so a row bigger than it
    shipped an EMPTY window for that job — hiding an event the socket could have
    carried (measured against the real producer: frame 343,489 B before and
    after, and an emptied one in between). The ceiling is the room left under the
    caller's line limit, measured against the rest of the frame.
    """
    payload = _delta_payload(_payload_jobs(1, 1, payload_chars=342_517))
    original = payload["job_trajectory_appends"]["job0"]
    filtered = filter_update_trajectories(
        payload, {"job0"}.__contains__, line_limit_bytes=_MAX_LINE_BYTES
    )
    assert filtered["job_trajectory_appends"]["job0"] == original
    assert _line_bytes({"op": "frontend_update", "data": filtered}) < _MAX_LINE_BYTES


def test_a_row_larger_than_the_whole_line_is_replaced_by_an_empty_window() -> None:
    """Past the line limit there is nowhere for a row to ride, and clipping it
    would render a cut transcript as a complete one. The viewer resets and
    fetches the page on demand instead."""
    payload = _delta_payload(_payload_jobs(1, 1, payload_chars=1_500_000))
    filtered = filter_update_trajectories(
        payload, {"job0"}.__contains__, line_limit_bytes=_MAX_LINE_BYTES
    )
    assert filtered["job_trajectory_appends"]["job0"] == []
    assert "job0" in filtered["job_trajectory_replacements"]


def test_an_unwatched_burst_cannot_starve_a_watched_sibling_of_budget() -> None:
    """The budget is spent on what this connection actually receives, so a
    watched job's rows must survive an unwatched sibling's flood untouched."""
    payload = _delta_payload(
        _payload_jobs(1, 3, payload_chars=512)
        + [
            JobState(
                id="job-big",
                type="task",
                label="noisy child",
                status="running",
                trajectory=[_payload_event(row, payload_chars=8_192) for row in range(200)],
            )
        ]
    )
    filtered = filter_update_trajectories(
        payload, {"job0"}.__contains__, line_limit_bytes=_MAX_LINE_BYTES
    )
    assert len(filtered["job_trajectory_appends"]["job0"]) == len(
        payload["job_trajectory_appends"]["job0"]
    )
    assert "job-big" not in filtered["job_trajectory_appends"]
    # Scope-dropping needs no replacement marker: the viewer never had those rows.
    assert "job-big" not in filtered["job_trajectory_replacements"]


def _bulk_frame(*, others_chars: int, row_chars: int, rows: int = 2, todos_chars: int = 0):
    """A hand-built payload whose non-trajectory bulk is controllable.

    ``others_chars`` stands in for a roster-heavy frame: on a real one that bulk is
    the job summaries and usage components, which is exactly the case where the
    room left under the line limit is SMALLER than the appends' soft budget.
    """
    payload: dict[str, Any] = {
        "epoch": "e1",
        "sequence": 7,
        "changes": {"jobs": [{"id": "job0", "label": "child"}], "bulk": "z" * others_chars},
        "job_trajectory_appends": {
            "job0": [_payload_event(index, payload_chars=row_chars) for index in range(rows)]
        },
        "job_trajectory_replacements": [],
    }
    if todos_chars:
        # Spread across jobs, because the producer caps todo payload at 128 KiB
        # per changed job — a single 680 KB entry is not a shape it can emit.
        payload["job_todo_updates"] = {
            f"job{index}": [{"text": "t" * todos_chars}] for index in range(6)
        }
    return payload


def test_a_near_limit_frame_drops_rows_the_room_cannot_hold() -> None:
    """The room must bind when it is SMALLER than the soft budget, not only when it
    is larger.

    Measured by review at the previous head: 800,014 B of non-trajectory payload
    plus one 250 KB newest row shipped a 1,050,435-byte frame under a
    1,048,576-byte limit — over the line, i.e. degraded, when dropping the row
    would have fitted. The soft budget cannot be the floor here: a frame with
    little room left must ship fewer rows, not overflow.
    """
    payload = _bulk_frame(others_chars=800_000, row_chars=250_000)
    filtered = filter_update_trajectories(
        payload, {"job0"}.__contains__, line_limit_bytes=_MAX_LINE_BYTES
    )
    assert _line_bytes({"op": "frontend_update", "data": filtered}) < _MAX_LINE_BYTES
    assert filtered["job_trajectory_appends"]["job0"] == []
    assert "job0" in filtered["job_trajectory_replacements"]


def test_todos_count_against_the_room_the_appends_may_spend() -> None:
    """``job_todo_updates`` rides the same frame and is bounded nowhere, so it has
    to be measured as part of the rest of the payload: excluding it would overstate
    the room by exactly the todo payload — a bound that does not count what ships,
    which is the failure this whole area exists to stop."""
    rows = 24
    without = _bulk_frame(others_chars=200_000, row_chars=24_000, rows=rows)
    with_todos = _bulk_frame(others_chars=200_000, row_chars=24_000, rows=rows, todos_chars=110_000)

    kept_without = filter_update_trajectories(
        without, {"job0"}.__contains__, line_limit_bytes=_MAX_LINE_BYTES
    )["job_trajectory_appends"]["job0"]
    filtered_with = filter_update_trajectories(
        with_todos, {"job0"}.__contains__, line_limit_bytes=_MAX_LINE_BYTES
    )
    kept_with = filtered_with["job_trajectory_appends"]["job0"]

    assert len(kept_with) < len(kept_without)
    assert _line_bytes({"op": "frontend_update", "data": filtered_with}) < _MAX_LINE_BYTES


def test_a_deep_roster_charges_for_its_own_keys_and_markers() -> None:
    """The appends object's keys and the marker list ride the same JSON as the rows.

    QA measured the onset on a real deep-roster delta: 200 jobs with 24 KB rows each
    shipped 1,050,111 B — 1,535 B over the line — because those keys (2,799 B) and
    markers (2,398 B) were unbudgeted, and the wire pass then repaired the frame by
    EMPTYING the kept rows' payloads (840,000 → 0 characters of transcript), which is
    the silent cut this module exists to prevent. Both are charged before any row
    spends room now, so the frame fits with the rows intact.
    """
    jobs, rows_per_job, row_chars = 200, 4, 24_000
    # Ids the length the runtime actually mints (``uuid4().hex[:12]``): the charge
    # under test is per job, so a shorter synthetic id would not reach the band
    # this test exists for (measured by review: 8-char ids made the pre-fix head
    # fit at 223 B under the line, i.e. this test would not have discriminated).
    appends = {
        f"{index:012x}": [
            _payload_event(row, payload_chars=row_chars) for row in range(rows_per_job)
        ]
        for index in range(jobs)
    }
    payload = {
        "epoch": "e1",
        "sequence": 9,
        "changes": {"jobs": [{"id": job_id} for job_id in appends]},
        "job_trajectory_appends": appends,
        "job_trajectory_replacements": [],
    }
    filtered = filter_update_trajectories(
        payload, appends.__contains__, line_limit_bytes=_MAX_LINE_BYTES
    )
    shipped = _line_bytes({"op": "frontend_update", "data": filtered})
    assert shipped < _MAX_LINE_BYTES, shipped
    kept = sum(len(rows) for rows in filtered["job_trajectory_appends"].values())
    assert kept > 0, "the bound emptied every job's rows to fit a frame the keys cost"
    assert len(filtered["job_trajectory_replacements"]) == jobs


def test_the_goal_record_yields_only_when_the_frame_is_over_the_line() -> None:
    """The wire bound, exercised directly, on both sides of its threshold.

    The class guard above proves the frame FITS with the record populated past
    what it can carry; this pins the two halves that make that true, because a
    bound that always fired would pass that guard by throwing the history away on
    every session and nobody's test would notice.

    Dropping the history is what the flag has to accompany — the same lie
    `model_catalogue_truncated` exists to prevent: a reader that receives an
    empty list must be able to tell "nothing settled" from "yielded to fit".
    """

    def _record() -> dict[str, Any]:
        return {
            "goal_status": "active",
            "goal_judge": {
                "state": "continuing",
                "run": 3,
                "verdict": "continue",
                "reason": "r" * LOOP_REASON_CHARS,
            },
            "goal_history": [_goal_history_row(index) for index in range(GOAL_HISTORY_MAX)],
        }

    small = {"op": "frontend_sync", "data": {"snapshot": _record()}}
    _bound_goal_record_in_place(small, small["data"]["snapshot"])
    snapshot = small["data"]["snapshot"]
    # Under the line NOTHING yields, including the full-length reason: the entry
    # clip is the record's own bound and survives here.
    assert len(snapshot["goal_history"]) == GOAL_HISTORY_MAX
    assert "goal_history_truncated" not in snapshot
    assert len(snapshot["goal_judge"]["reason"]) == LOOP_REASON_CHARS
    assert snapshot["goal_status"] == "active"

    over = _record()
    over["filler"] = "x" * (_MODEL_CATALOGUE_LINE_LIMIT + 1)
    big = {"op": "frontend_sync", "data": {"snapshot": over}}
    _bound_goal_record_in_place(big, big["data"]["snapshot"])
    # Over it: the record becomes its KEY SKELETON — the list goes with the flag
    # set, and the judge yields entirely rather than keeping four keys (287 B) to
    # render one tooltip line on a frame that has none to give — while the ACTIVE
    # goal and its state, the two things on this frame a user is looking at, are
    # untouched.
    assert big["data"]["snapshot"]["goal_history"] == []
    assert big["data"]["snapshot"]["goal_history_truncated"] is True
    assert big["data"]["snapshot"]["goal_judge"] is None
    assert big["data"]["snapshot"]["goal_status"] == "active"


def test_the_decode_window_reaches_the_frame_once_and_only_once():
    """The band's window must cost ONE materialised object, not 201.

    Three shapes for this were priced and two were falsified by measurement
    (design §9.3): declaring the pair on the base ``Usage`` cost 9,648 B through
    the 200-cap ``usage_components`` list, and stamping the relayed object after
    the stream loop cost 7,800 B through 200 job ROWS. Both were the same mistake
    — a pydantic FIELD is in the schema of every value sharing it.

    The shipped shape carries the window in a PRIVATE attribute (free: pydantic
    keeps it out of ``model_dump``) and materialises it on the frame's
    ``last_usage`` value alone. This asserts that end to end, on the worst-case
    roster shape, with the pair STAMPED ON EVERY OBJECT — which is the part the
    earlier claims skipped: the omission rule drops only UNSET values, and an
    eligible call's window is set by definition, so a guard whose rows are
    unstamped measures the without-column and stays green through a 201x cost.
    """
    receipts = []
    for index in range(200):
        receipt = _receipt(index)
        receipt._decode_window = (1_234_567, 240)
        receipts.append(receipt)
    rows = []
    for index in range(200):
        usage = Usage(input_tokens=1_000, output_tokens=240, cost_components=receipts)
        usage._decode_window = (1_234_567, 240)
        rows.append(
            JobState(
                id=f"job-{index}",
                type="task",
                label=f"child {index}",
                status="completed",
                start_time=1_699_000_000.0,
                settled_at=1_700_000_000.0,
                usage=usage,
            )
        )
    last = Usage(input_tokens=100, output_tokens=240)
    last._decode_window = (1_234_567, 240)

    # ``last_usage`` goes in as a WIRE payload, the way the store builds it: the
    # validator is what materialises the private window, so handing it the live
    # object would test the fixture rather than the frame.
    store = FrontendStateStore(
        FrontendSessionState(
            session_id="s1",
            epoch="e1",
            jobs=rows,
            last_usage=FrontendUsage.model_validate(_usage_with_decode_window(last)),
            usage_components=receipts,
        )
    )
    frame = sync_wire_payload(store.subscribe(lambda _u: None).sync)
    text = json.dumps(frame)

    # The private channel itself is FREE, at full depth: 201 stamped objects.
    stamped = 201
    assert stamped == len(rows) + 1, "the fixture must stamp every row's usage"
    # And only the last_usage value materialises it: one occurrence of each key.
    assert text.count('"decode_us"') == 1, (
        f"the decode window reaches the frame {text.count('\"decode_us\"')} times; "
        "it must be materialised on last_usage alone (design §9.3)"
    )
    assert text.count('"decode_tokens"') == 1
    assert frame["snapshot"]["last_usage"]["decode_us"] == 1_234_567
    # The roster rows must NOT carry it, which is what the private attribute buys.
    assert all(
        "decode_us" not in row["usage"] for row in frame["snapshot"]["jobs"] if row.get("usage")
    )


def test_spend_channel_rows_are_capped_and_the_remainder_is_grouped() -> None:
    """The object's row list is a wire bound, and the overflow is GROUPED.

    The attach frame's slack is ~24 bytes, so the row list — the one part of
    ``spend_channels`` that scales with the session's own history — may not
    ride uncapped. Rows past ``SPEND_CHANNEL_ROW_CAP`` collapse into ONE
    ``other`` row that keeps their summed money and their worst knowledge, so
    the table's parts still sum to the total and no row claims exactness over
    an unstated remainder. Measured through the REAL ``sync_wire_payload``, so
    deleting the bound fails here rather than only changing a table's length.
    """
    state = FrontendSessionState(session_id="s1", epoch="e1", spend_channels=_busy_spend_channels())
    frame = {
        "op": "frontend_sync",
        "data": sync_wire_payload(FrontendStateStore(state).subscribe(lambda _u: None).sync),
    }
    rows = frame["data"]["snapshot"]["spend_channels"]["rows"]
    assert len(rows) == SPEND_CHANNEL_ROW_CAP + 1, (
        f"the row cap did not run: {len(rows)} rows rode the frame. "
        "See _cap_spend_channel_rows_in_place."
    )
    aggregate = rows[-1]
    assert aggregate["channel"] == "other"
    assert aggregate["label"].startswith("other channels ("), aggregate
    assert (
        aggregate["knowledge"] == "partial"
    ), "one dropped row has no stated amount, so the aggregate may not read exact"
    # NAMED CHANNELS WIN THE BUDGET (review round 2, m2). The fixture
    # alternates inference/search, so all twelve kept rows are the head of the
    # SEARCH rows — no metered channel is pushed behind inference filler — and
    # the kept rows are exactly the first twelve named rows in wire order.
    kept = [row["channel"] for row in rows[:SPEND_CHANNEL_ROW_CAP]]
    assert kept == ["search"] * SPEND_CHANNEL_ROW_CAP, kept
    expected = [row for row in _busy_spend_channels().rows if row.channel == "search"][
        :SPEND_CHANNEL_ROW_CAP
    ]
    assert [row["model"] for row in rows[:SPEND_CHANNEL_ROW_CAP]] == [row.model for row in expected]
    kept_models = {row.model for row in expected}
    dropped = [row for row in _busy_spend_channels().rows if row.model not in kept_models]
    assert aggregate["amount_micro"] == sum(
        int(row.amount_micro) for row in dropped if row.amount_micro is not None
    ), "the grouped row must keep the dropped rows' stated money"
    # With the additive sections the frame measures 5,793 B — the object is
    # 4,314 B of nothing else, and the sections are 754 B of IT (breakdown 452
    # + vocabulary 271), so the growth this bound must absorb stays O(1) at the
    # row cap rather than tracking the session. That is ~180x under the
    # 1,048,576-byte line: what keeps this frame sendable is the ROW CAP this
    # test is about, not leftover slack. MEASURED on this head.
    assert _line_bytes(frame) < _MAX_LINE_BYTES


def test_the_row_cap_prefers_named_channels_over_inference_filler() -> None:
    """m2, the shape the alternating fixture cannot see.

    A session with many serving identities (up to 32 inference rows of ONE
    channel) and a handful of metered channels: the plain first-twelve cap
    folded every image/tts/search row into ``other channels`` and the panel
    could not name a single one. Named channels claim the budget first;
    inference takes the remainder; wire order survives.
    """
    rows: list[dict[str, Any]] = []
    for index in range(20):
        rows.append(
            {
                "channel": "inference",
                "provider": f"provider-{index}",
                "model": f"model-{index:02d}",
                "label": f"provider-{index}/model-{index:02d}",
                "units": 1.0,
                "unit": "calls",
                "amount_micro": 1_000,
                "knowledge": "exact",
                "basis": ["billed"],
                "price_versions": ["v1"],
            }
        )
    for channel in ("image", "tts", "search"):
        rows.append(
            {
                "channel": channel,
                "provider": "radient",
                "model": "",
                "label": "",
                "units": 1.0,
                "unit": "calls",
                "amount_micro": 5_000,
                "knowledge": "exact",
                "basis": ["billed"],
                "price_versions": ["v1"],
            }
        )
    channels = FrontendSpendChannels.model_validate(
        {
            "version": 1,
            "tracked": True,
            "total_micro": sum(int(row["amount_micro"]) for row in rows),
            "knowledge": "exact",
            "by_basis": {
                "billed": sum(int(row["amount_micro"]) for row in rows),
                "subscription_api_equivalent": 0,
                "estimated": 0,
                "not_tracked_micro": 0,
                "not_tracked_calls": 0,
            },
            "rows": rows,
            "children": {"total_micro": 0, "knowledge": "exact"},
        }
    )
    state = FrontendSessionState(session_id="s1", epoch="e1", spend_channels=channels)
    frame = {
        "op": "frontend_sync",
        "data": sync_wire_payload(FrontendStateStore(state).subscribe(lambda _u: None).sync),
    }
    wire_rows = frame["data"]["snapshot"]["spend_channels"]["rows"]
    assert len(wire_rows) == SPEND_CHANNEL_ROW_CAP + 1
    kept_channels = [row["channel"] for row in wire_rows[:SPEND_CHANNEL_ROW_CAP]]
    for named in ("image", "tts", "search"):
        assert named in kept_channels, f"{named} was folded behind inference filler"
    assert kept_channels.count("inference") == SPEND_CHANNEL_ROW_CAP - 3
    assert wire_rows[-1]["channel"] == "other"


def test_the_delta_route_caps_spend_channel_rows_too() -> None:
    """Q8: the refresh route is a SECOND wire boundary and carries the cap.

    The cap exists on the attach snapshot and on the delta route (``mutate``);
    QA round 2 falsified the delta by neutralising the cap there only — both
    snapshot tests still passed while the delta shipped all 40 rows, 10,254 B.
    This asserts the emitted CHANGE itself is capped, so that route can never
    regress silently.
    """
    store = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="e1"))
    update = store.mutate(spend_channels=_busy_spend_channels())
    assert update is not None
    changes = update.changes["spend_channels"]
    rows = changes["rows"]
    assert len(rows) == SPEND_CHANNEL_ROW_CAP + 1, (
        f"the delta carried {len(rows)} rows past the cap; the refresh route needs "
        "the same bound as the snapshot (see _cap_spend_channel_rows_in_place)"
    )
    assert rows[-1]["channel"] == "other"


def test_peer_cycle_budget_marker_withholds_without_revoking_loaded_proof() -> None:
    """The budget marker must never read as a hard refusal of loaded proof.

    `unavailable` is the consumer's REVOCATION vocabulary: a UI that sees a
    previously validated same-owner record ID there drops the loaded graph and
    its physical rows. Exhausting a byte budget is withholding, not
    refutation, so the marker carries IDs as `remaining` only.
    """
    from local_operator.session.frontend_state import (
        PEER_CYCLE_DISPLAY_WIRE_BUDGET_BYTES,
        _bound_peer_cycle_display_in_place,
    )

    proof = _busy_peer_cycle_display()
    fields = {"peer_cycle_display": proof}
    _bound_peer_cycle_display_in_place(fields)
    marker = fields["peer_cycle_display"]
    assert "unavailable" not in marker
    assert marker["remaining"] == proof["refs"]
    assert marker["status"] == "metadata_budget"
    assert len(json.dumps(marker).encode()) <= PEER_CYCLE_DISPLAY_WIRE_BUDGET_BYTES

    # A genuine hard-refusal envelope is NOT reinterpreted by this bound: only
    # a dict that carries an oversized hot payload is rewritten at all.
    refusal = {"records": [], "unavailable": ["conflicted-id"]}
    untouched = {"peer_cycle_display": dict(refusal)}
    _bound_peer_cycle_display_in_place(untouched)
    assert untouched["peer_cycle_display"] == refusal


def test_the_live_refresh_keeps_adr_0009_routing_facts_off_the_attach_frame() -> None:
    """``mutate`` — the publisher's live refresh — strips ``origin``/``needs_user`` too.

    Review round 3, R3-1: construction ran the model's attention validator, but
    ``refresh_from_session(initial=False)`` goes through ``mutate``, whose
    per-field ``TypeAdapter`` and ``model_copy`` install never do. So after the
    first live attention change the uncapped ``origin`` rode the stored state,
    the update frame and every later attach snapshot. Pins all three, with the
    4000-character origin the reviewer's repro used, and that a change confined
    to the omitted keys is no change on the wire.
    """
    store = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="e1"))
    updates: list[FrontendUpdate] = []
    store.subscribe(updates.append)
    raw = {"unseen": True, "completion_token": "t", "origin": "o" * 4000, "needs_user": True}

    update = store.mutate(attention=dict(raw))

    projected = {"unseen": True, "completion_token": "t"}
    assert store.state.attention == projected
    assert update is not None
    assert update.changes["attention"] == projected
    assert [u.changes["attention"] for u in updates] == [projected]
    snapshot = sync_wire_payload(store.subscribe(lambda _u: None).sync)["snapshot"]
    assert snapshot["attention"] == projected
    assert "o" * 4000 not in json.dumps(snapshot)

    # Only the routing facts moved: nothing the frame carries changed.
    assert store.mutate(attention={**raw, "origin": "phone", "needs_user": False}) is None


# ---------------------------------------------------------------------------
# One measurement decides the residual attach bounds (audit 2026-12-23)
# ---------------------------------------------------------------------------
#
# ``sync_wire_payload`` used to re-serialise the whole ~1-MiB payload for every
# conditional bound: the goal record, the model catalogue, the peer-cycle
# whole-frame yield, the channels/usage/gates/asks yields. Each is a no-op
# under the line, so an ordinary fitting frame paid up to seven full
# ``json.dumps`` calls just to learn it fits. The tests below pin the
# single-measurement fit path structurally and pin that the measurement that
# gates the residual bounds happens AFTER the per-job pass (which can grow a
# frame via the ellipsis expansion) rather than before it.


#: One ask row, the shape the attach snapshot carries; it rides an ordinary
#: frame and is the first residual field to give way when the frame is full.
_SMALL_ASK = {
    "ask_id": "a-0001",
    "created_at": 1_700_000_000_000,
    "expires_at": 1_700_003_600_000,
    "timeout_s": 3600,
    "urgent": False,
    "status": "open",
    "delivered": False,
    "questions": [
        {
            "id": "q0",
            "question": "what now?",
            "options": [{"label": "yes", "description": "do it"}],
            "multi": False,
            "secret": False,
            "persist": False,
            "recommended": None,
        }
    ],
}


#: One plain approval gate, the shape the attach snapshot carries.
_SMALL_GATE = {
    "request_id": "gate-0001",
    "kind": "approval",
    "title": "bash",
    "detail": "run it",
    "question_index": 0,
    "question_total": 1,
}


def _full_fitting_sync_state() -> FrontendSessionState:
    """A compact snapshot with every conditionally-bounded field populated.

    Deliberately has NO goal record: the goal bound is the one conditional
    bound before the per-job pass and is measured separately when present.
    Every other residual bound has its field here, so a fit path that still
    re-measured per bound would be caught by the call count.
    """
    return FrontendSessionState(
        session_id="s1",
        epoch="e1",
        conversation_title="full frame",
        goal="ship it",
        goal_status="active",
        active_agent="coder",
        active_team="lopdev",
        selected_model=FrontendModelSpec(provider="openai", model_id="gpt-4o"),
        effective_model=FrontendModelSpec(provider="anthropic", model_id="claude"),
        last_usage=FrontendUsage(input_tokens=10, output_tokens=5),
        usage_components=[
            FrontendUsage.model_validate(_receipt(index).model_dump(mode="json"))
            for index in range(3)
        ],
        live_events=[
            {"type": "tool_execution_start", "tool_call_id": "call-1", "tool_name": "read"}
        ],
        jobs=[
            JobState(
                id="j1",
                type="task",
                label="child",
                status="running",
                prompt="do the thing",
                result_text="done",
                launch_message_id="subagent-launch:resumed-1",
                launch_prompts={"subagent-launch:attempt-1": "go"},
            )
        ],
        model_catalogue=[_catalogue_row(index) for index in range(3)],
        peer_cycle_display=_busy_peer_cycle_display(output_text="sent"),
        spend_channels=_busy_spend_channels(3),
        pending_gates=[PendingGateState.model_validate(_SMALL_GATE)],
        pending_gates_total=1,
        asks=[PendingAskState.model_validate(_SMALL_ASK)],
        asks_open=1,
        todos=[TodoPhaseState(name="phase", items=[TodoItemState(text="t", status="pending")])],
        mcp_servers=[McpServerState(name="srv", status="connected")],
    )


def _sync_measurements(
    monkeypatch: pytest.MonkeyPatch, state: FrontendSessionState
) -> tuple[dict[str, Any], list[int]]:
    """``sync_wire_payload(state)`` with every ``_frame_line_bytes`` call recorded."""
    import local_operator.session.frontend_state as frontend_state_module

    sizes: list[int] = []
    real = frontend_state_module._frame_line_bytes

    def counting(payload: dict[str, Any]) -> int:
        size = real(payload)
        sizes.append(size)
        return size

    monkeypatch.setattr(frontend_state_module, "_frame_line_bytes", counting)
    try:
        payload = sync_wire_payload(FrontendStateStore(state).subscribe(lambda _update: None).sync)
    finally:
        monkeypatch.setattr(frontend_state_module, "_frame_line_bytes", real)
    return payload, sizes


def test_a_fitting_full_sync_frame_is_measured_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A comfortably fitting frame skips full ``json.dumps`` via the upper-bound estimator.

    The conservative upper bound proves this multi-field snapshot is well under
    ``_MODEL_CATALOGUE_LINE_LIMIT``, so ``_frame_line_bytes`` is skipped
    completely (zero full-payload serialisations) while keeping every field.
    """
    import local_operator.session.frontend_state as frontend_state_module

    payload, sizes = _sync_measurements(monkeypatch, _full_fitting_sync_state())
    assert len(sizes) == 0, f"fit path should skip _frame_line_bytes via upper bound: {sizes}"
    assert (
        frontend_state_module._frame_line_bytes(payload)
        <= frontend_state_module._MODEL_CATALOGUE_LINE_LIMIT
    )
    assert _line_bytes({"op": "frontend_sync", "data": payload}) <= _MAX_LINE_BYTES

    snapshot = payload["snapshot"]
    # None of the conditional bounds fired: every field they would yield stays.
    assert len(snapshot["model_catalogue"]) == 3
    assert snapshot["model_catalogue_truncated"] is False
    assert snapshot["asks_open"] == 1
    assert len(snapshot["asks"]) == 1
    assert snapshot["pending_gates_total"] == 1
    assert snapshot["peer_cycle_display"] is not None
    assert snapshot["spend_channels"] is not None
    assert len(snapshot["usage_components"]) == 3


def test_a_fitting_goal_record_costs_one_pre_job_measurement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A comfortably fitting goal-carrying frame skips full ``json.dumps`` too."""
    import local_operator.session.frontend_state as frontend_state_module

    state = _full_fitting_sync_state().model_copy(
        update={
            "goal_history": [_goal_history_row(0)],
            "goal_judge": {
                "state": "continuing",
                "run": 3,
                "verdict": "continue",
                "reason": "r" * 40,
            },
        }
    )
    payload, sizes = _sync_measurements(monkeypatch, state)
    assert len(sizes) == 0, f"goal-carrying fit path should skip _frame_line_bytes: {sizes}"
    assert (
        frontend_state_module._frame_line_bytes(payload)
        <= frontend_state_module._MODEL_CATALOGUE_LINE_LIMIT
    )
    snapshot = payload["snapshot"]
    assert len(snapshot["goal_history"]) == 1
    assert snapshot["goal_judge"] is not None
    assert not snapshot.get("goal_history_truncated")


def _growing_job_sync_state(*, grow: bool) -> FrontendSessionState:
    """A goal-carrying frame whose per-job pass can only GROW it by clipping.

    Every clip is 1 character past its wire cap, and ``value[:limit] + "\u2026"``
    serialises the ellipsis as six wire bytes under the default
    ``ensure_ascii`` — one more than the ASCII character it replaced. Eight
    clipped launch prompts plus the three clipped job text fields grow the
    frame by 55 bytes, while eliding the empty row facts removes 26: a net
    growth through the per-job pass.
    """
    from local_operator.session.frontend_state import (
        JOB_ERROR_WIRE_CHARS,
        JOB_LAUNCH_PROMPT_WIRE_CHARS,
        JOB_PROMPT_WIRE_CHARS,
        JOB_RESULT_WIRE_CHARS,
    )

    bump = int(grow)
    return FrontendSessionState(
        session_id="s1",
        epoch="e1",
        cwd="/tmp",
        goal_judge={
            "state": "continuing",
            "run": 1,
            "verdict": "continue",
            "reason": "r",
        },
        jobs=[
            JobState(
                id="j1",
                type="task",
                label="child",
                status="running",
                result_text="x" * (JOB_RESULT_WIRE_CHARS + bump),
                prompt="p" * (JOB_PROMPT_WIRE_CHARS + bump),
                error_text="e" * (JOB_ERROR_WIRE_CHARS + bump),
                launch_message_id="subagent-launch:resumed-1",
                launch_prompts={
                    f"attempt-{index}": "q" * (JOB_LAUNCH_PROMPT_WIRE_CHARS + bump)
                    for index in range(8)
                },
                requested_model_label="openai/gpt-4o",
                cut_off_cause="max_steps",
            )
        ],
        asks=[PendingAskState.model_validate(_SMALL_ASK)],
        asks_open=1,
    )


def test_a_frame_that_fits_before_the_job_pass_is_re_measured_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The per-job pass can grow a frame, so the fit verdict must be post-jobs.

    The control frame's caps are exactly met (nothing is clipped, the pass
    only elides empties and shrinks); the growing frame is one character over
    every cap. The line is set from the measured control size so the growing
    frame FITS before the pass and is OVER after it. If the residual bounds
    were skipped on the pre-pass measurement, ``asks`` would stay on a frame
    the socket cannot carry; the post-pass measurement must yield it instead.
    """
    import local_operator.session.frontend_state as frontend_state_module

    with monkeypatch.context() as probe_ctx:
        # Force the pre-jobs exact measurement so we obtain the control frame's
        # pre-job-pass wire length directly.
        probe_ctx.setattr(frontend_state_module, "_MODEL_CATALOGUE_LINE_LIMIT", 1)
        _, base_sizes = _sync_measurements(probe_ctx, _growing_job_sync_state(grow=False))
    limit = base_sizes[0] + 20
    monkeypatch.setattr(frontend_state_module, "_MODEL_CATALOGUE_LINE_LIMIT", limit)

    control_payload, control_sizes = _sync_measurements(
        monkeypatch, _growing_job_sync_state(grow=False)
    )
    assert control_sizes[0] <= limit
    assert control_sizes[1] <= limit
    assert control_payload["snapshot"]["asks"] is not None

    grown_payload, grown_sizes = _sync_measurements(monkeypatch, _growing_job_sync_state(grow=True))
    assert grown_sizes[0] <= limit < grown_sizes[1], (
        "fixture no longer straddles the line around the per-job pass: "
        f"pre-jobs {grown_sizes[0]}, post-jobs {grown_sizes[1]}, limit {limit}"
    )
    # The pre-jobs measurement fit, so the goal record (the only pre-job
    # conditional bound) stayed; the post-jobs overflow ran the residual asks
    # yield, which is what the old single pre-jobs check would have skipped.
    assert grown_payload["snapshot"]["goal_judge"] is not None
    assert grown_payload["snapshot"].get("asks") is None


def test_frame_line_measurements_count_escaped_wire_bytes() -> None:
    """Dropping ``.encode()`` from the length helpers must not undercount UTF-8.

    ``json.dumps`` escapes non-ASCII to ``\\uXXXX`` under its default
    ``ensure_ascii=True``, so the string's LENGTH is the byte count the socket
    writes — the invariant the helpers rely on. A frame carrying multibyte
    text is the falsifier: its character length is NOT its wire length.
    """
    from local_operator.session.frontend_state import _frame_line_bytes
    from local_operator.session.runtime.server import (
        _frame_line_bytes as runtime_line_bytes,
    )

    frame = {"op": "event", "data": {"text": "\u754c\u2026\u00e9"}}
    encoded = json.dumps(frame).encode()
    expected = len(encoded) + 1
    assert len(json.dumps(frame)) < expected, "the fixture must be non-ASCII to falsify"

    assert runtime_line_bytes(frame) == expected
    assert runtime_line_bytes(frame, payload=encoded) == expected

    payload = {"snapshot": {"conversation_title": "\u754c\u2026\u00e9"}}
    assert _frame_line_bytes(payload) == (
        len(json.dumps({"op": "result", "req": 9_999_999_999, "data": payload}).encode()) + 1
    )
    report = oversized_frame_report(frame, expected - 1)
    assert report is not None and f"{expected:,} bytes" in report
